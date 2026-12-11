"""Shape-based cross-domain pose matching.

The fly silhouette is an appearance-invariant pose descriptor computable on both
synthetic and real images, so shape overlap gives a pose-similarity signal that
bridges the synthetic->real domain gap with no manual pairing. This module turns
a binary silhouette into a canonical leg descriptor and matches real frames to
synthetic frames by cosine similarity.

Design decisions (validated on the aymanns2022 test split; see the benchmark):
  * Descriptor = the BODY-REMOVED leg map. Removing the (bilaterally symmetric,
    pose-invariant) body blob is the single biggest accuracy lever: it lifts
    Spearman agreement with a depth reference from 0.80 -> 0.86 and drops a
    pose/mirror self-similarity from 0.91 -> 0.39. Explicit left/right or
    front/mid/hind channel splits add nothing, because a 2D spatial map already
    encodes leg position -- so we keep the simplest one-channel descriptor.
  * Body alignment = center on the body-core centroid, normalize by body-core
    AREA (not full silhouette, so leg extension does not bias scale), and rotate
    the body axis to vertical with a clamped correction (frames are already
    ~registered, head up). This makes matching translation/scale/small-rotation
    invariant.
  * Accurate mask provenance only: synthetic silhouettes come from the integer
    ``body_seg_maps`` (``> 0``) stored in the atomic-batch h5, real silhouettes
    from the dataset's binary ``*_mask`` -- never the RGB segmentation render,
    which has colour-encoding errors.

The descriptor is network-independent, so matching is a one-time offline
preprocessing step (see scripts_on_cluster/shape_cross_domain). Matching itself
is a single matmul (cosine of L2-normalized descriptors), so it is cheap; at
scale, keep only the top-k synthetic matches per real frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import cv2


@dataclass(frozen=True)
class ShapeMatchingConfig:
    canvas_size: int = 256
    # Target body-core area (px) in the canonical frame; sets the common scale.
    target_core_area: float = 110.0 ** 2
    # Ellipse diameter (at the mask's native resolution) whose opening removes the
    # thin legs but keeps the body core. Legs are ~15-25 px wide at 912; 41 clears
    # them while preserving the ~200 px body.
    leg_open_kernel_native: int = 41
    # Ellipse diameter (at canvas resolution) to re-derive the body core post-warp.
    core_open_kernel_canvas: int = 25
    # Gaussian blur (canvas px) applied to the leg map so correlation tolerates
    # small residual misalignment.
    leg_blur_sigma: float = 2.0
    # Per-edge downsample of the leg map that becomes the descriptor vector.
    descriptor_size: int = 48
    # Clamp on the body-axis rotation correction (deg); frames are ~registered.
    rotation_refine_max_deg: float = 25.0


def _largest_component(binary: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if n <= 1:
        return binary.astype(np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def canonical_leg_map(full_mask: np.ndarray, config: ShapeMatchingConfig) -> np.ndarray:
    """Body-aligned, scale-normalized, blurred leg map on a fixed canvas.

    Args:
        full_mask: binary silhouette of one fly (any resolution). For synthetic
            frames pass ``body_seg_maps > 0``; for real frames pass the dataset's
            binary ``*_mask``.
        config: matching configuration.

    Returns:
        float32 (canvas_size, canvas_size) leg map in a canonical body frame.

    Raises:
        ValueError: if the silhouette has no body core (empty / spurious mask).
    """
    mask = (full_mask > 0).astype(np.uint8)
    canvas = config.canvas_size

    body_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.leg_open_kernel_native, config.leg_open_kernel_native)
    )
    core = _largest_component(cv2.morphologyEx(mask, cv2.MORPH_OPEN, body_kernel))

    moments = cv2.moments(core, binaryImage=True)
    if moments["m00"] <= 0:
        raise ValueError("Silhouette has no body core after opening.")
    centroid_x = moments["m10"] / moments["m00"]
    centroid_y = moments["m01"] / moments["m00"]
    core_area = moments["m00"]
    normalized_mu20 = moments["mu20"] / moments["m00"]
    normalized_mu02 = moments["mu02"] / moments["m00"]
    normalized_mu11 = moments["mu11"] / moments["m00"]
    axis_angle = 0.5 * np.arctan2(2.0 * normalized_mu11, normalized_mu20 - normalized_mu02)

    angle_from_vertical = (np.degrees(axis_angle) - 90.0 + 90.0) % 180.0 - 90.0
    rotate_degrees = float(np.clip(
        angle_from_vertical, -config.rotation_refine_max_deg, config.rotation_refine_max_deg
    ))
    scale = float(np.sqrt(config.target_core_area / max(core_area, 1.0)))

    affine = cv2.getRotationMatrix2D((centroid_x, centroid_y), rotate_degrees, scale)
    affine[0, 2] += canvas / 2.0 - centroid_x
    affine[1, 2] += canvas / 2.0 - centroid_y

    canonical_mask = cv2.warpAffine(
        mask.astype(np.float32), affine, (canvas, canvas), flags=cv2.INTER_AREA
    )
    canonical_mask = (canonical_mask > 0.5).astype(np.float32)

    core_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.core_open_kernel_canvas, config.core_open_kernel_canvas)
    )
    canonical_core = cv2.morphologyEx(
        canonical_mask.astype(np.uint8), cv2.MORPH_OPEN, core_kernel
    ).astype(np.float32)
    legs = np.clip(canonical_mask - canonical_core, 0.0, 1.0)
    return cv2.GaussianBlur(legs, (0, 0), config.leg_blur_sigma)


def leg_map_to_descriptor(leg_map: np.ndarray, config: ShapeMatchingConfig) -> np.ndarray:
    """Downsample, flatten, mean-center and L2-normalize a leg map into a vector.

    L2-normalized vectors make cosine similarity a single dot product, so a whole
    real x synthetic similarity block is one matmul.
    """
    small = cv2.resize(
        leg_map, (config.descriptor_size, config.descriptor_size), interpolation=cv2.INTER_AREA
    )
    vector = small.ravel().astype(np.float32)
    vector -= vector.mean()
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector /= norm
    return vector


def descriptor_from_mask(full_mask: np.ndarray, config: ShapeMatchingConfig) -> np.ndarray:
    """Convenience: binary silhouette -> descriptor vector."""
    return leg_map_to_descriptor(canonical_leg_map(full_mask, config), config)


def top_k_matches(
    real_descriptors: np.ndarray,
    synthetic_descriptors: np.ndarray,
    k: int,
    synthetic_block_size: int = 20000,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k synthetic matches per real descriptor, by cosine similarity.

    Streams synthetic descriptors in blocks so the full ``n_real x n_synthetic``
    score matrix is never materialized (40 GB at 100k x 100k). Each block is one
    matmul; only the running top-k per real row is kept.

    Args:
        real_descriptors: (n_real, d), L2-normalized.
        synthetic_descriptors: (n_synthetic, d), L2-normalized.
        k: matches to keep per real frame.
        synthetic_block_size: synthetic rows scored per matmul.

    Returns:
        (match_indices, match_similarities), each (n_real, k); indices into
        ``synthetic_descriptors``, similarities in [-1, 1], sorted high->low.
    """
    n_real = real_descriptors.shape[0]
    n_synthetic = synthetic_descriptors.shape[0]
    k = min(k, n_synthetic)

    best_similarities = np.full((n_real, k), -np.inf, dtype=np.float32)
    best_indices = np.zeros((n_real, k), dtype=np.int64)

    for block_start in range(0, n_synthetic, synthetic_block_size):
        block_end = min(block_start + synthetic_block_size, n_synthetic)
        block_scores = real_descriptors @ synthetic_descriptors[block_start:block_end].T

        # Merge this block's top-k with the running top-k.
        block_width = block_end - block_start
        local_k = min(k, block_width)
        local_top = np.argpartition(-block_scores, local_k - 1, axis=1)[:, :local_k]
        local_scores = np.take_along_axis(block_scores, local_top, axis=1)
        local_indices = local_top + block_start

        merged_scores = np.concatenate([best_similarities, local_scores], axis=1)
        merged_indices = np.concatenate([best_indices, local_indices], axis=1)
        keep = np.argpartition(-merged_scores, k - 1, axis=1)[:, :k]
        best_similarities = np.take_along_axis(merged_scores, keep, axis=1)
        best_indices = np.take_along_axis(merged_indices, keep, axis=1)

    order = np.argsort(-best_similarities, axis=1)
    best_similarities = np.take_along_axis(best_similarities, order, axis=1)
    best_indices = np.take_along_axis(best_indices, order, axis=1)
    return best_indices, best_similarities
