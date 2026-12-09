"""Mask-aware tiled style transfer with the per-body-part models.

The six per-body-part CUT generators (``head``, ``thorax``, ``abdomen``,
``wings``, ``legs_femurtibia``, ``legs_tibiatarsus``) each stylize one body
part. To stylize a whole frame they are composited by routing every pixel to the
model that owns its segmentation label, blended across part boundaries so there
is no hard anatomical seam (the exact risk the E3 README flags).

At inference the input is a synthetic NeuroMechFly render, so the segmentation is
*exact* and free -- no predicted mask. Routing by segment label:

* head / thorax / abdomen / wings -> their own model, by body-part group;
* leg pixels split **by segment**: coxa / trochanterfemur / tibia ->
  ``legs_femurtibia``; tarsus1-5 -> ``legs_tibiatarsus``;
* **background** (and ground plane) -> ``legs_tibiatarsus``.

Cost. The compositing itself is negligible numpy. The GPU cost is the number of
model x tile forward passes. In the default mask-aware mode each model only runs
on the tiles overlapping its (dilated) ownership region; the background model
(``legs_tibiatarsus``) owns the background and therefore runs over essentially
the whole frame, while the other five are restricted to their part -- about 2x a
single full-frame model, versus ~6x for running all six full-frame. The simple
full-frame mode is kept (``restrict_to_region=False``) as a correctness
reference.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from poseforge.style_transfer.cut_inference import InferencePipeline

# The tile helpers and InferencePipeline (which pull in torch / cut / pvio) are
# imported lazily inside the functions that need them, so the pure routing /
# weighting helpers in this module stay importable without the GPU stack.


# The six model keys, in a fixed order. The background model owns everything not
# claimed by another part, so it is listed last (lowest routing priority).
MODEL_ORDER: tuple[str, ...] = (
    "head",
    "thorax",
    "abdomen",
    "wings",
    "legs_femurtibia",
    "legs_tibiatarsus",
)

# The model that owns background / ground-plane pixels (and anything unrouted).
BACKGROUND_MODEL: str = "legs_tibiatarsus"

_NON_FLY_GEOM_NAMES = frozenset({"Background", "ground_plane"})


def _model_of_geom(geom_name: str) -> str:
    """Return the per-body-part MODEL that should stylize one segmentation geom.

    Like ``extract_dataset._bodypart_of_geom`` but with the legs split by segment
    into the two leg-joint models, and background routed to the background model
    instead of being dropped. Raises on an unrecognised fly geom so a relabelled
    rebuild fails loudly rather than mis-routing.
    """
    if geom_name in _NON_FLY_GEOM_NAMES:
        return BACKGROUND_MODEL
    base = geom_name.split("/", 1)[1] if "/" in geom_name else geom_name
    if base in ("c_head", "c_rostrum", "c_haustellum", "l_eye", "r_eye") or base.endswith(
        ("_pedicel", "_funiculus", "_arista")
    ):
        return "head"
    if base == "c_thorax" or base.endswith("_haltere"):
        return "thorax"
    if base.startswith("c_abdomen"):
        return "abdomen"
    if base.endswith("_wing"):
        return "wings"
    if base.endswith(("_coxa", "_trochanterfemur", "_tibia")):
        return "legs_femurtibia"
    if re.fullmatch(r".*_tarsus\d", base):
        return "legs_tibiatarsus"
    raise ValueError(
        f"Segmentation geom {geom_name!r} is not routed to any body-part model; "
        "extend _model_of_geom() to cover it."
    )


def resolve_model_label_groups(
    name_to_label: dict[str, int],
) -> dict[str, list[int]]:
    """Map each model key to the segmentation label ids it owns.

    Built from geom NAMES (not fixed integer ranges), so a relabelled rebuild
    cannot silently misroute. Background / ground-plane labels are assigned to
    :data:`BACKGROUND_MODEL`. Every label present is routed to exactly one model.
    """
    groups: dict[str, list[int]] = {model: [] for model in MODEL_ORDER}
    for name, label in name_to_label.items():
        groups[_model_of_geom(name)].append(int(label))
    return {model: sorted(labels) for model, labels in groups.items()}


def routing_index_map(
    label_map: np.ndarray, model_label_groups: dict[str, list[int]]
) -> np.ndarray:
    """Turn an (H, W) segmentation-label image into an (H, W) model-index map.

    Each pixel holds the index (into :data:`MODEL_ORDER`) of the model that owns
    its label. Any label not present in ``model_label_groups`` (unexpected id) is
    routed to the background model so no pixel is left unstylized.
    """
    model_index = {model: index for index, model in enumerate(MODEL_ORDER)}
    routing = np.full(
        label_map.shape, model_index[BACKGROUND_MODEL], dtype=np.int32
    )
    for model, labels in model_label_groups.items():
        if not labels:
            continue
        routing[np.isin(label_map, labels)] = model_index[model]
    return routing


def build_soft_weight_maps(
    routing_index: np.ndarray, feather_px: float
) -> np.ndarray:
    """Feathered partition-of-unity weights per model from a hard routing map.

    Each model's binary ownership map is Gaussian-blurred (sigma ``feather_px``)
    and the stack is normalized to sum to one per pixel, giving a smooth blend
    across part boundaries instead of a hard seam. Returns ``(num_models, H, W)``
    float32 weights in model order; a model that owns no pixel gets an all-zero
    map.
    """
    import cv2

    num_models = len(MODEL_ORDER)
    height, width = routing_index.shape
    weights = np.zeros((num_models, height, width), dtype=np.float32)
    for index in range(num_models):
        ownership = (routing_index == index).astype(np.float32)
        if ownership.max() == 0.0:
            continue
        if feather_px > 0:
            weights[index] = cv2.GaussianBlur(
                ownership, ksize=(0, 0), sigmaX=float(feather_px), sigmaY=float(feather_px)
            )
        else:
            weights[index] = ownership

    total = weights.sum(axis=0, keepdims=True)
    # Where the blur left no support (only possible with feather_px == 0 and a
    # pixel owned by no model, which cannot happen) fall back to uniform.
    total = np.where(total > 1e-8, total, 1.0)
    return weights / total


def _stylize_on_specs(
    inference_pipeline: InferencePipeline,
    frame: np.ndarray,
    specs: list[tuple[int, int, int, int]],
    tile_weight_map: np.ndarray,
    patch_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one generator over a chosen subset of tiles; blend into full-frame buffers.

    Mirrors the blend in :func:`tiled_inference.stylize_frame_tiled` but over an
    explicit ``specs`` subset, so a model can be run on only the tiles that cover
    its region. Returns ``(out_sum, out_count)`` over the whole frame (zero where
    no tile of this model contributed).
    """
    from PIL import Image
    from torchvision.transforms.functional import to_pil_image

    from poseforge.style_transfer.tiled_inference import _extract_mirrored_tile

    height, width, _ = frame.shape
    tile_size = inference_pipeline.image_side_length

    out_sum: np.ndarray | None = None
    out_count = np.zeros((height, width, 1), dtype=np.float32)
    if not specs:
        return (
            np.zeros((height, width, inference_pipeline.output_nc), dtype=np.float32),
            out_count,
        )

    patches: list[Image.Image] = [
        to_pil_image(_extract_mirrored_tile(frame, y, x, tile_size))
        for y, x, _patch_h, _patch_w in specs
    ]

    for start in range(0, len(specs), patch_batch_size):
        batch_specs = specs[start : start + patch_batch_size]
        batch_out = inference_pipeline.infer(patches[start : start + patch_batch_size])
        if out_sum is None:
            out_sum = np.zeros((height, width, batch_out.shape[-1]), dtype=np.float32)
        for j, (y, x, _patch_h, _patch_w) in enumerate(batch_specs):
            out_patch = batch_out[j].astype(np.float32)
            y0, x0 = max(0, y), max(0, x)
            y1, x1 = min(height, y + tile_size), min(width, x + tile_size)
            tile_y0, tile_x0 = y0 - y, x0 - x
            tile_y1, tile_x1 = tile_y0 + (y1 - y0), tile_x0 + (x1 - x0)
            tile_weights = tile_weight_map[tile_y0:tile_y1, tile_x0:tile_x1]
            out_sum[y0:y1, x0:x1] += out_patch[tile_y0:tile_y1, tile_x0:tile_x1] * tile_weights
            out_count[y0:y1, x0:x1] += tile_weights

    assert out_sum is not None
    return out_sum, out_count


def _specs_for_region(
    specs: list[tuple[int, int, int, int]],
    region_mask: np.ndarray,
    tile_size: int,
) -> list[tuple[int, int, int, int]]:
    """Keep only tiles whose in-frame footprint intersects a (boolean) region."""
    height, width = region_mask.shape
    kept: list[tuple[int, int, int, int]] = []
    for spec in specs:
        y, x, _patch_h, _patch_w = spec
        y0, x0 = max(0, y), max(0, x)
        y1, x1 = min(height, y + tile_size), min(width, x + tile_size)
        if y1 <= y0 or x1 <= x0:
            continue
        if region_mask[y0:y1, x0:x1].any():
            kept.append(spec)
    return kept


def composite_bodypart_frame_tiled(
    pipelines_by_model: dict[str, InferencePipeline],
    frame: np.ndarray,
    label_map: np.ndarray,
    model_label_groups: dict[str, list[int]],
    patch_batch_size: int,
    weight_type: str = "cosine",
    feather_px: float = 12.0,
    restrict_to_region: bool = True,
    y_phase: int = 0,
    x_phase: int = 0,
) -> np.ndarray:
    """Stylize a full frame by compositing the per-body-part models by segment map.

    Args:
        pipelines_by_model: One loaded :class:`InferencePipeline` per model key in
            :data:`MODEL_ORDER` (all sharing the same ``image_side_length``).
        frame: ``(H, W, 3)`` uint8 input render.
        label_map: ``(H, W)`` integer segmentation labels aligned to ``frame``.
        model_label_groups: Model key -> owned label ids
            (:func:`resolve_model_label_groups`).
        patch_batch_size: Tiles per generator forward pass.
        weight_type: Within-tile overlap blend window (as in tiled_inference).
        feather_px: Gaussian sigma for cross-model boundary feathering.
        restrict_to_region: If True (default, ~2x cost), each model runs only on
            tiles overlapping its dilated region. If False (~6x), every model runs
            over the whole frame -- a correctness reference.
        y_phase, x_phase: Tile-grid phase shifts (for seam randomization).

    Returns:
        ``(H, W, 3)`` uint8 stylized frame.
    """
    import cv2

    from poseforge.style_transfer.tiled_inference import (
        _make_tile_weight_map,
        _normalize_weight_type,
        _tile_specs,
    )

    if frame.ndim != 3:
        raise ValueError(f"Expected (H, W, 3) frame, got {frame.shape}")
    if frame.shape[:2] != label_map.shape:
        raise ValueError(
            f"frame {frame.shape[:2]} and label_map {label_map.shape} differ in size"
        )

    height, width, _ = frame.shape
    weight_type = _normalize_weight_type(weight_type)

    # Validate the pipelines and get the shared tile size.
    missing = [model for model in MODEL_ORDER if model not in pipelines_by_model]
    if missing:
        raise ValueError(f"Missing pipelines for models: {missing}")
    tile_size = pipelines_by_model[MODEL_ORDER[0]].image_side_length

    specs = _tile_specs(height, width, tile_size, y_phase=y_phase, x_phase=x_phase)
    tile_weight_map = _make_tile_weight_map(tile_size, tile_size, weight_type)

    routing = routing_index_map(label_map, model_label_groups)
    soft_weights = build_soft_weight_maps(routing, feather_px)

    # Dilate each model's support so its tiles also cover the feather band where
    # its weight bleeds past the hard region boundary.
    dilate_radius = int(np.ceil(feather_px)) + 1
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilate_radius + 1, 2 * dilate_radius + 1)
    )

    numerator = np.zeros((height, width, 3), dtype=np.float32)
    denominator = np.zeros((height, width, 1), dtype=np.float32)

    for index, model in enumerate(MODEL_ORDER):
        model_weight = soft_weights[index]
        if model_weight.max() <= 0.0:
            continue

        if restrict_to_region:
            support = (model_weight > 1e-4).astype(np.uint8)
            support = cv2.dilate(support, dilate_kernel)
            model_specs = _specs_for_region(specs, support.astype(bool), tile_size)
        else:
            model_specs = specs

        out_sum, out_count = _stylize_on_specs(
            pipelines_by_model[model],
            frame,
            model_specs,
            tile_weight_map,
            patch_batch_size,
        )
        model_output = np.zeros_like(out_sum)
        covered = out_count > 0
        np.divide(out_sum, out_count, out=model_output, where=covered)

        weight = model_weight[..., None]
        # Only credit this model where it actually produced output.
        weight = weight * covered.astype(np.float32)
        numerator += model_output * weight
        denominator += weight

    output = np.zeros((height, width, 3), dtype=np.float32)
    valid = denominator > 0
    np.divide(numerator, denominator, out=output, where=valid)
    return output.clip(0, 255).astype(np.uint8)
