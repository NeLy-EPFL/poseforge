"""Cross-style consistency loss for sim-to-real pose/segmentation training.

The idea: instead of a standalone contrastive (InfoNCE) pretraining stage that
shapes a global descriptor the downstream heads never use, enforce style
invariance directly on the *dense head outputs* during supervised training.

Every frame in an atomic batch is present as ``n_variants`` style-transferred
copies that share the exact same crop, so they are pixel-aligned. A
well-behaved model should therefore produce the *same* per-keypoint heatmap,
the same depth distribution, and the same per-pixel class distribution for all
variants of a frame. This module measures the disagreement between those
distributions and returns it as a loss term. Minimizing it pushes the shared
backbone toward features that are invariant to style while the supervised loss
keeps those features informative (so no anti-collapse machinery is needed).

Disagreement is measured with the generalized Jensen-Shannon divergence across
the variant axis:

    mean_distribution = mean_over_variants(variant_distribution)
    divergence        = mean_over_variants( KL(variant_distribution
                                               || mean_distribution) )

This is symmetric, non-negative, and zero exactly when all variants agree. It
costs O(n_variants) rather than the O(n_variants^2) of all-pairs comparison,
and reduces to the ordinary symmetric comparison when n_variants == 2.

All math is done in float32 regardless of autocast, because KL divergence on
near-degenerate float16 distributions is numerically unstable.
"""

import torch


def _generalized_jensen_shannon_divergence(
    log_probabilities: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Generalized JSD across the variant axis.

    Args:
        log_probabilities: Tensor of shape (n_variants, n_elements,
            distribution_size) holding log-probabilities already normalized
            over the last (distribution) axis.
        eps: Small constant added before the log of the mean distribution for
            numerical stability.

    Returns:
        Scalar tensor: the divergence averaged over variants and elements.
    """
    probabilities = log_probabilities.exp()  # (n_variants, n_elements, distribution_size)
    mean_probabilities = probabilities.mean(dim=0)  # (n_elements, distribution_size)
    log_mean_probabilities = (mean_probabilities + eps).log()
    # KL(variant || mean), summed over the distribution axis -> (n_variants, n_elements)
    per_element_divergence = (
        probabilities * (log_probabilities - log_mean_probabilities.unsqueeze(0))
    ).sum(dim=-1)
    return per_element_divergence.mean()


def _variant_distribution_divergence(
    logits: torch.Tensor, n_variants: int, distribution_dim: int, eps: float
) -> torch.Tensor:
    """Softmax ``logits`` over ``distribution_dim`` and return the generalized
    JSD across variants.

    ``logits`` has a leading batch axis of size ``n_variants * n_frames`` laid
    out in variant-major order (the layout produced by
    ``atomic_batches_to_simple_batch``), so element ``v * n_frames + m`` is
    variant ``v`` of frame ``m``. This function regroups that axis into
    ``(n_variants, n_frames, ...)``, normalizes over the distribution axis, and
    flattens every non-variant, non-distribution axis into the "element" axis
    expected by ``_generalized_jensen_shannon_divergence``.
    """
    logits = logits.float()
    batch_size = logits.shape[0]
    if batch_size % n_variants != 0:
        raise ValueError(
            f"Leading batch size {batch_size} is not divisible by n_variants "
            f"{n_variants}; cannot regroup variants."
        )
    n_frames = batch_size // n_variants

    # Normalize over the distribution axis (still in the flat (V*M, ...) layout).
    log_probabilities = torch.log_softmax(logits, dim=distribution_dim)

    # Move the distribution axis to the end, then regroup the batch axis into
    # (n_variants, n_frames) and flatten everything between into one axis.
    log_probabilities = log_probabilities.movedim(distribution_dim, -1)
    distribution_size = log_probabilities.shape[-1]
    log_probabilities = log_probabilities.reshape(
        n_variants, n_frames, -1, distribution_size
    )
    log_probabilities = log_probabilities.reshape(n_variants, -1, distribution_size)
    return _generalized_jensen_shannon_divergence(log_probabilities, eps=eps)


def cross_style_consistency_loss(
    *,
    n_variants: int,
    xy_heatmaps: torch.Tensor | None = None,
    depth_logits: torch.Tensor | None = None,
    segmentation_logits: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Cross-style consistency loss over the pose and segmentation head outputs.

    Each supplied tensor must have a leading batch axis of size
    ``n_variants * n_frames`` in variant-major order (the layout produced by
    ``atomic_batches_to_simple_batch``). The three outputs are treated as
    distributions over, respectively, the spatial heatmap (per keypoint), the
    depth bins (per keypoint), and the class channels (per pixel).

    Args:
        n_variants: Number of style variants per frame. Must be >= 2 for the
            term to be meaningful; when < 2 all components are zero.
        xy_heatmaps: Pose x-y heatmaps of shape
            (n_variants * n_frames, n_keypoints, heatmap_height, heatmap_width),
            or None to skip.
        depth_logits: Pose depth logits of shape
            (n_variants * n_frames, n_keypoints, n_depth_bins), or None to skip.
        segmentation_logits: Body-segmentation logits of shape
            (n_variants * n_frames, n_classes, height, width), or None to skip.
        eps: Numerical-stability constant.

    Returns:
        Dict with keys ``consistency/xy_heatmaps``, ``consistency/depth``,
        ``consistency/segmentation`` (only for the supplied outputs) and
        ``consistency/total_loss`` (the mean of the supplied components). All
        values are scalar tensors on the inputs' device. ``total_loss`` is a
        differentiable zero when nothing is supplied or ``n_variants < 2``.
    """
    reference_tensor = next(
        (
            tensor
            for tensor in (xy_heatmaps, depth_logits, segmentation_logits)
            if tensor is not None
        ),
        None,
    )
    if reference_tensor is None:
        raise ValueError("At least one of the head outputs must be provided.")

    def zero() -> torch.Tensor:
        return reference_tensor.new_zeros((), dtype=torch.float32)

    components: dict[str, torch.Tensor] = {}
    if n_variants >= 2:
        if xy_heatmaps is not None:
            # Distribution over the flattened spatial map per keypoint.
            n_batch, n_keypoints, heatmap_height, heatmap_width = xy_heatmaps.shape
            flat_heatmaps = xy_heatmaps.reshape(
                n_batch, n_keypoints, heatmap_height * heatmap_width
            )
            components["consistency/xy_heatmaps"] = _variant_distribution_divergence(
                flat_heatmaps, n_variants=n_variants, distribution_dim=2, eps=eps
            )
        if depth_logits is not None:
            # Distribution over depth bins per keypoint.
            components["consistency/depth"] = _variant_distribution_divergence(
                depth_logits, n_variants=n_variants, distribution_dim=2, eps=eps
            )
        if segmentation_logits is not None:
            # Distribution over classes per pixel.
            components["consistency/segmentation"] = _variant_distribution_divergence(
                segmentation_logits, n_variants=n_variants, distribution_dim=1, eps=eps
            )
    else:
        if xy_heatmaps is not None:
            components["consistency/xy_heatmaps"] = zero()
        if depth_logits is not None:
            components["consistency/depth"] = zero()
        if segmentation_logits is not None:
            components["consistency/segmentation"] = zero()

    total_loss = sum(components.values()) / len(components)
    components["consistency/total_loss"] = total_loss
    return components
