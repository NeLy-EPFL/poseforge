"""Domain-adversarial feature alignment for cross-domain contrastive pretraining.

A small domain discriminator tries to tell real (fly camera) pooled features
apart from synthetic (style-transfer "fake") pooled features. A gradient-reversal
layer sits between the encoder features and the discriminator, so minimizing the
discriminator's classification loss simultaneously trains the encoder to produce
features whose *domain* cannot be recovered -- i.e. domain-invariant features
(Ganin & Lempitsky, "Domain-Adversarial Training of Neural Networks", 2015).

This is a marginal, distribution-level alignment: unlike the shape-match pull in
``shape_alignment.py`` (which pulls each real frame toward synthetic frames of the
*same pose*), the adversarial term only asks that the two domains' feature
*distributions* overlap, regardless of pose. The two are complementary and are
meant to run together. The discriminator reuses the pooled features already
computed by the main synthetic forward and the real forward, so it adds a tiny
MLP's worth of memory and no extra encoder pass.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as functional


class _GradientReversalFunction(torch.autograd.Function):
    """Identity on the forward pass; negates and scales the gradient on the
    backward pass. ``reversal_strength`` controls how hard the encoder is pushed
    to fool the discriminator."""

    @staticmethod
    def forward(context, input_features, reversal_strength):
        context.reversal_strength = reversal_strength
        # view_as returns a fresh node so the reversal is a distinct graph edge.
        return input_features.view_as(input_features)

    @staticmethod
    def backward(context, output_gradient):
        return output_gradient.neg() * context.reversal_strength, None


def reverse_gradient(
    input_features: torch.Tensor, reversal_strength: float
) -> torch.Tensor:
    """Apply the gradient-reversal layer with the given strength."""
    return _GradientReversalFunction.apply(input_features, reversal_strength)


def gradient_reversal_schedule(
    progress: float, reversal_strength_max: float, ramp_steepness: float
) -> float:
    """DANN gradient-reversal schedule: ramp the reversal strength from 0 up to
    ``reversal_strength_max`` over training so the adversary does not dominate
    while the encoder features are still essentially random.

    Args:
        progress: training progress in [0, 1] (global step / total steps).
        reversal_strength_max: the asymptotic gradient-reversal strength.
        ramp_steepness: steepness of the sigmoid ramp.
    """
    progress = min(max(progress, 0.0), 1.0)
    return reversal_strength_max * (
        2.0 / (1.0 + math.exp(-ramp_steepness * progress)) - 1.0
    )


class DomainDiscriminator(nn.Module):
    """Small MLP that classifies a pooled feature as synthetic (0) or real (1)."""

    def __init__(self, feature_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def domain_adversarial_loss(
    synthetic_pooled_features: torch.Tensor,
    real_pooled_features: torch.Tensor,
    discriminator: DomainDiscriminator,
    reversal_strength: float,
    weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Domain-adversarial alignment loss on pooled encoder features.

    The synthetic and real features are concatenated, passed through the
    gradient-reversal layer and then the discriminator. Minimizing the binary
    cross-entropy trains the discriminator to separate the domains while the
    reversed gradient trains the encoder to make them inseparable. The two
    domains are balanced so the (usually larger) synthetic batch cannot dominate
    the discriminator through class priors alone.

    Args:
        synthetic_pooled_features: (n_synthetic, feature_dim), requires grad.
        real_pooled_features: (n_real, feature_dim), requires grad.
        discriminator: the domain discriminator module.
        reversal_strength: gradient-reversal strength (lambda) for this step.
        weight: loss multiplier; keep small so InfoNCE stays dominant.

    Returns:
        (loss, metrics). ``metrics`` reports the balanced discriminator accuracy
        (0.5 = perfectly fooled, i.e. the domains are aligned) for monitoring.
    """
    n_synthetic = synthetic_pooled_features.shape[0]
    n_real = real_pooled_features.shape[0]
    features = torch.cat([synthetic_pooled_features, real_pooled_features], dim=0)
    # Synthetic -> 0, real -> 1.
    domain_labels = torch.cat(
        [
            torch.zeros(n_synthetic, device=features.device),
            torch.ones(n_real, device=features.device),
        ]
    )
    reversed_features = reverse_gradient(features, reversal_strength)
    logits = discriminator(reversed_features)

    per_sample_loss = functional.binary_cross_entropy_with_logits(
        logits, domain_labels, reduction="none"
    )
    synthetic_loss = per_sample_loss[:n_synthetic].mean()
    real_loss = per_sample_loss[n_synthetic:].mean()
    loss = weight * 0.5 * (synthetic_loss + real_loss)

    with torch.no_grad():
        predictions = (logits > 0.0).float()
        synthetic_accuracy = (predictions[:n_synthetic] == 0).float().mean()
        real_accuracy = (predictions[n_synthetic:] == 1).float().mean()
        balanced_accuracy = float(0.5 * (synthetic_accuracy + real_accuracy))
    return loss, {
        "loss": float(loss.detach()),
        "disc_accuracy": balanced_accuracy,
    }
