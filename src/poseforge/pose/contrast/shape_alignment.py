"""Shape-weighted synthetic<->real feature alignment for contrastive training.

The cross-domain alignment term nudges the encoder toward synthetic/real
invariance using the offline shape matches (see ``shape_matching`` and
scripts_on_cluster/shape_cross_domain): for each real frame, its pooled feature
is pulled toward the pooled features of the synthetic frames it shape-matches,
weighted by shape similarity. It is a SOFT regularizer, not a hard pseudo-label:
weak matches contribute little and the supervised/contrastive losses stay
dominant, so features do not collapse to silhouette-only cues.

Because a real frame's matched synthetic frames are almost never in the current
synthetic mini-batch, we keep a momentum feature bank (MoCo-style): one slot per
synthetic frame in the descriptor bank, refreshed whenever that frame is
encoded. The real alignment term reads the bank; it never backpropagates into
the bank entries (they are treated as targets), only into the real features.

Plugs into contrast/pipeline.py: see scripts_on_cluster/shape_cross_domain/README.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ShapeAlignmentConfig:
    weight: float = 0.1
    """Loss multiplier (lambda). Keep small so alignment regularizes rather than
    dominates the supervised/contrastive objective."""
    bank_momentum: float = 0.9
    """EMA momentum for synthetic feature-bank updates (new = m*old + (1-m)*fresh)."""
    min_match_similarity: float = 0.25
    """Shape-match cosine below this is treated as no match (weight 0)."""
    similarity_temperature: float = 0.1
    """Temperature for the softmax that turns the k match similarities into
    per-target weights; lower -> concentrate on the single best match."""
    min_real_weight_sum: float = 1e-3
    """Real frames whose matches are all weak/stale contribute nothing."""


class SyntheticFeatureBank:
    """Momentum bank of pooled synthetic features, indexed by global frame id.

    Mirrors the row order of ``synthetic_descriptor_bank.npz`` (Stage A): global
    id == descriptor row == bank slot, so the real h5's
    ``shape_match_synthetic_index`` indexes straight into this bank.
    """

    def __init__(self, n_synthetic: int, feature_dim: int, momentum: float, device):
        self.features = torch.zeros(n_synthetic, feature_dim, device=device)
        self.initialized = torch.zeros(n_synthetic, dtype=torch.bool, device=device)
        self.momentum = momentum

    @torch.no_grad()
    def update(self, global_ids: torch.Tensor, pooled_features: torch.Tensor) -> None:
        """Refresh the slots for the synthetic frames in the current batch.

        Args:
            global_ids: (n,) long, bank rows for the encoded synthetic frames.
            pooled_features: (n, feature_dim); detached internally.
        """
        pooled_features = F.normalize(pooled_features.detach(), dim=-1)
        already = self.initialized[global_ids]
        updated = self.features[global_ids].clone()
        updated[already] = F.normalize(
            self.momentum * updated[already] + (1.0 - self.momentum) * pooled_features[already],
            dim=-1,
        )
        updated[~already] = pooled_features[~already]
        self.features[global_ids] = updated
        self.initialized[global_ids] = True


def shape_alignment_loss(
    real_pooled_features: torch.Tensor,
    match_indices: torch.Tensor,
    match_similarities: torch.Tensor,
    feature_bank: SyntheticFeatureBank,
    config: ShapeAlignmentConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pull each real feature toward its shape-matched synthetic bank features.

    Args:
        real_pooled_features: (n_real, feature_dim), requires grad.
        match_indices: (n_real, k) long, bank rows of the top-k synthetic matches.
        match_similarities: (n_real, k) float, cosine similarities (high->low).
        feature_bank: the synthetic momentum bank.
        config: alignment configuration.

    Returns:
        (loss, metrics). ``loss`` is a scalar (0 if no real frame has a usable
        match this step). ``metrics`` reports the fraction of real frames that
        contributed and the mean alignment cosine, for monitoring.
    """
    device = real_pooled_features.device
    real_features = F.normalize(real_pooled_features, dim=-1)

    bank_features = feature_bank.features[match_indices]        # (n_real, k, d)
    bank_ready = feature_bank.initialized[match_indices]        # (n_real, k)

    usable = bank_ready & (match_similarities >= config.min_match_similarity)
    weights = torch.softmax(match_similarities / config.similarity_temperature, dim=1)
    weights = weights * usable.float()
    weight_sum = weights.sum(dim=1)                             # (n_real,)

    active = weight_sum >= config.min_real_weight_sum
    if not torch.any(active):
        return torch.zeros((), device=device), {"active_fraction": 0.0, "mean_cosine": 0.0}

    normalized_weights = weights[active] / weight_sum[active, None]
    target = (normalized_weights[..., None] * bank_features[active]).sum(dim=1)
    target = F.normalize(target, dim=-1)

    cosine = (real_features[active] * target).sum(dim=-1)       # (n_active,)
    loss = config.weight * (1.0 - cosine).mean()
    metrics = {
        "active_fraction": float(active.float().mean()),
        "mean_cosine": float(cosine.mean().detach()),
    }
    return loss, metrics
