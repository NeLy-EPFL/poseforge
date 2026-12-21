"""Silhouette-anchored contrastive alignment on the x-y keypoint maps.

Output-space counterpart of :mod:`poseforge.pose.contrast.shape_alignment`:
instead of pulling pooled encoder features together, this operates on the
model's predicted x-y keypoint heatmaps. For each unlabeled real frame it reads
the offline top-k silhouette matches and asks the real frame's predicted
keypoint map to be MORE similar -- cosine of the per-keypoint spatial
probability maps -- to its best-matching synthetic frame's GROUND-TRUTH pose
than to the other synthetic poses in the current batch. That is an InfoNCE at
the output rather than the feature level, with the positive defined by the
silhouette match and the negatives taken from the in-batch synthetic poses
("the loose matches in the batch").

Only the x-y maps are constrained: silhouette matching is depth-blind, so depth
is left entirely to the supervised synthetic loss.

The matched synthetic pose is read from a :class:`SyntheticKeypointBank`: a bank
of synthetic ground-truth keypoint coordinates indexed by the same global id as
the offline descriptor bank, filled lazily from the synthetic training stream.
The coordinates are constant ground truth, so -- unlike the momentum feature
bank in the contrastive pretraining -- no EMA is needed; a slot is simply
written the first time its frame is seen.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from poseforge.pose.keypoints3d.model import Pose2p5DLoss


class SyntheticKeypointBank:
    """Bank of synthetic ground-truth x-y keypoints, indexed by global frame id.

    Row order mirrors ``synthetic_descriptor_bank.npz`` (Stage A): global id ==
    descriptor row == bank slot, so a real frame's ``shape_match_synthetic_index``
    indexes straight into this bank. Coordinates are stored in INPUT-IMAGE pixel
    space; they are ground truth, so a slot is written once and then left alone.
    """

    def __init__(self, n_synthetic: int, n_keypoints: int, device):
        self.keypoints_xy = torch.zeros(n_synthetic, n_keypoints, 2, device=device)
        self.initialized = torch.zeros(n_synthetic, dtype=torch.bool, device=device)

    @torch.no_grad()
    def update(self, global_ids: torch.Tensor, keypoints_xy: torch.Tensor) -> None:
        """Fill the slots for the synthetic frames in the current batch.

        Only still-empty slots are written (the ground truth never changes, so a
        repeated frame -- e.g. another style variant -- is a no-op).

        Args:
            global_ids: (n,) long, bank rows for the synthetic frames.
            keypoints_xy: (n, n_keypoints, 2), input-image pixel space.
        """
        fresh = ~self.initialized[global_ids]
        if torch.any(fresh):
            rows = global_ids[fresh]
            self.keypoints_xy[rows] = keypoints_xy[fresh].detach().float()
            self.initialized[rows] = True


def _keypoints_to_probability_maps(
    keypoints_xy_heatmap: torch.Tensor, out_dim: tuple[int, int], sigma: float
) -> torch.Tensor:
    """Render keypoints (in heatmap pixel space) to normalized Gaussian maps,
    flattened over space and L2-normalized per keypoint so a dot product is a
    cosine. Returns (n, n_keypoints, n_rows * n_cols)."""
    gaussians = Pose2p5DLoss._expand_xy_labels_to_gaussian_heatmaps(
        keypoints_xy_heatmap, out_dim, sigma
    )  # (n, K, H, W), each keypoint map integrates to 1
    n, n_keypoints = gaussians.shape[:2]
    return F.normalize(gaussians.reshape(n, n_keypoints, -1), dim=-1)


def keypoint_map_alignment_loss(
    real_xy_heatmaps: torch.Tensor,
    real_match_indices: torch.Tensor,
    real_match_similarities: torch.Tensor,
    synthetic_batch_keypoints_xy: torch.Tensor,
    keypoint_bank: SyntheticKeypointBank,
    *,
    scale_xy: tuple[float, float],
    heatmap_sigma: float,
    weight: float,
    infonce_temperature: float,
    min_match_similarity: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Keypoint-map InfoNCE pulling each real frame's predicted x-y map toward
    its best silhouette match's GT pose and away from the in-batch synthetic
    poses.

    Args:
        real_xy_heatmaps: (n_real, n_keypoints, H, W) predicted x-y heatmap
            LOGITS from the model's forward on the real frames.
        real_match_indices: (n_real, k) long, bank rows of the top-k silhouette
            matches, highest similarity first.
        real_match_similarities: (n_real, k) float, silhouette cosines (desc).
        synthetic_batch_keypoints_xy: (n_syn, n_keypoints, 2) ground-truth
            keypoints of the current synthetic batch, in input-image pixel space
            -- the in-batch negatives.
        keypoint_bank: bank of synthetic GT keypoints (input-image pixel space).
        scale_xy: (x_scale, y_scale) mapping input-image pixels to heatmap
            pixels, i.e. (n_cols / input_width, n_rows / input_height).
        heatmap_sigma: Gaussian sigma (heatmap px) for the target maps; pass the
            supervised target's sigma so the maps are comparable.
        weight: loss multiplier (lambda).
        infonce_temperature: softmax temperature over the candidate poses.
        min_match_similarity: best-match cosine below which a real frame sits out.

    Returns:
        (loss, metrics). ``loss`` is a scalar (0, with a live gradient path, when
        no real frame has a usable match this step). ``metrics`` reports the
        fraction of real frames that contributed and the mean positive/negative
        cosine, for monitoring.
    """
    device = real_xy_heatmaps.device
    n_real, n_keypoints, n_rows, n_cols = real_xy_heatmaps.shape
    out_dim = (n_rows, n_cols)
    scale = torch.tensor(scale_xy, device=device, dtype=torch.float32)

    zero_loss = (real_xy_heatmaps.sum() * 0.0, {
        "active_fraction": 0.0,
        "positive_cosine": 0.0,
        "negative_cosine": 0.0,
    })

    # Predicted real maps -> per-keypoint spatial probability, L2-normalized.
    real_probs = F.softmax(
        real_xy_heatmaps.reshape(n_real, n_keypoints, -1).float(), dim=-1
    )
    real_probs = F.normalize(real_probs, dim=-1)  # (n_real, K, HW)

    # Best silhouette match per real frame -> positive GT pose from the bank.
    best_index = real_match_indices[:, 0]
    best_similarity = real_match_similarities[:, 0]
    bank_ready = keypoint_bank.initialized[best_index]
    positive_xy_heatmap = keypoint_bank.keypoints_xy[best_index] * scale  # (n_real, K, 2)
    positive_in_frame = (
        (positive_xy_heatmap[..., 0] >= 0)
        & (positive_xy_heatmap[..., 0] <= n_cols - 1)
        & (positive_xy_heatmap[..., 1] >= 0)
        & (positive_xy_heatmap[..., 1] <= n_rows - 1)
    ).any(dim=1)  # keep a real frame if its match has at least one in-frame keypoint
    active = bank_ready & positive_in_frame & (best_similarity >= min_match_similarity)
    if not torch.any(active):
        return zero_loss

    positive_maps = _keypoints_to_probability_maps(
        positive_xy_heatmap, out_dim, heatmap_sigma
    )  # (n_real, K, HW)

    # In-batch synthetic GT poses -> shared negatives (rendered once).
    negative_maps = _keypoints_to_probability_maps(
        synthetic_batch_keypoints_xy * scale, out_dim, heatmap_sigma
    )  # (n_syn, K, HW)

    # Mean-over-keypoints cosine between each real map and each candidate pose.
    positive_cosine = (real_probs * positive_maps).sum(-1).mean(1)  # (n_real,)
    negative_cosine = torch.einsum(
        "rkh,ckh->rc", real_probs, negative_maps
    ) / n_keypoints  # (n_real, n_syn)

    logits = torch.cat([positive_cosine[:, None], negative_cosine], dim=1)
    logits = logits / max(1e-6, infonce_temperature)
    targets = torch.zeros(n_real, dtype=torch.long, device=device)
    per_real = F.cross_entropy(logits, targets, reduction="none")  # (n_real,)

    frame_weight = best_similarity.clamp(0.0, 1.0) * active.to(per_real.dtype)
    loss = weight * (frame_weight * per_real).sum() / frame_weight.sum().clamp_min(1e-6)

    metrics = {
        "active_fraction": float(active.float().mean()),
        "positive_cosine": float(positive_cosine[active].mean().detach()),
        "negative_cosine": float(negative_cosine[active].mean().detach()),
    }
    return loss, metrics
