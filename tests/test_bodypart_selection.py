"""Pure-logic tests for the per-body-part selection and tiled-inference helpers.

These cover the parts that need neither a GPU, the CUT fork, nor the dataset:
the silhouette metric, the KID estimator, and the segmentation-label routing /
boundary-weighting used by the mask-aware tiled inference.
"""

import numpy as np
import pytest

from poseforge.style_transfer.bodypart_selection import (
    compute_kid,
    silhouette_scores,
)
from poseforge.style_transfer.bodypart_tiled_inference import (
    BACKGROUND_MODEL,
    MODEL_ORDER,
    _model_of_geom,
    _specs_for_region,
    build_soft_weight_maps,
    resolve_model_label_groups,
    routing_index_map,
)
from poseforge.style_transfer.scripts.extract_dataset import (
    CANONICAL_SEGMENTATION_LABELS,
)


# --------------------------------------------------------------------------- #
# Silhouette metric
# --------------------------------------------------------------------------- #


def test_silhouette_identical_masks_score_one():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:8, 2:8] = 255
    scores = silhouette_scores(mask, mask)
    assert scores["iou"] == pytest.approx(1.0)
    assert scores["dice"] == pytest.approx(1.0)


def test_silhouette_disjoint_masks_score_zero():
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[:5] = True
    b[5:] = True
    scores = silhouette_scores(a, b)
    assert scores["iou"] == pytest.approx(0.0)
    assert scores["dice"] == pytest.approx(0.0)


def test_silhouette_half_overlap_known_value():
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[:, :6] = True  # 60 px
    b[:, 4:] = True  # 60 px, overlap columns 4,5 -> 20 px
    scores = silhouette_scores(a, b)
    # intersection 20, union 100 -> IoU 0.2; Dice 2*20/120 = 1/3.
    assert scores["iou"] == pytest.approx(0.2)
    assert scores["dice"] == pytest.approx(1.0 / 3.0)


def test_silhouette_both_empty_is_one():
    empty = np.zeros((4, 4), dtype=bool)
    scores = silhouette_scores(empty, empty)
    assert scores["iou"] == pytest.approx(1.0)
    assert scores["dice"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# KID
# --------------------------------------------------------------------------- #


def test_kid_same_distribution_near_zero():
    # Two INDEPENDENT draws from the same distribution (not the same samples --
    # feeding identical samples would leak high self-similarity pairs into the
    # cross term). KID should be ~0 for a well-matched generator.
    rng = np.random.RandomState(0)
    real = rng.randn(200, 32).astype(np.float32)
    fake = rng.randn(200, 32).astype(np.float32)
    result = compute_kid(real, fake, subset_size=50, num_subsets=100)
    assert abs(result["kid_mean"]) < 0.05


def test_kid_separated_distributions_positive():
    rng = np.random.RandomState(0)
    real = rng.randn(80, 32).astype(np.float32)
    fake = rng.randn(80, 32).astype(np.float32) + 5.0
    result = compute_kid(real, fake, subset_size=20, num_subsets=50)
    assert result["kid_mean"] > 0.1


def test_kid_too_few_samples_is_nan():
    features = np.zeros((1, 8), dtype=np.float32)
    result = compute_kid(features, features, subset_size=20)
    assert np.isnan(result["kid_mean"])


# --------------------------------------------------------------------------- #
# Segmentation-label routing
# --------------------------------------------------------------------------- #


def test_model_of_geom_routes_legs_by_segment():
    assert _model_of_geom("nmf/lf_coxa") == "legs_femurtibia"
    assert _model_of_geom("nmf/lf_trochanterfemur") == "legs_femurtibia"
    assert _model_of_geom("nmf/lf_tibia") == "legs_femurtibia"
    assert _model_of_geom("nmf/lf_tarsus1") == "legs_tibiatarsus"
    assert _model_of_geom("nmf/rh_tarsus5") == "legs_tibiatarsus"


def test_model_of_geom_core_parts_and_background():
    assert _model_of_geom("nmf/c_head") == "head"
    assert _model_of_geom("nmf/l_arista") == "head"
    assert _model_of_geom("nmf/c_thorax") == "thorax"
    assert _model_of_geom("nmf/l_haltere") == "thorax"
    assert _model_of_geom("nmf/c_abdomen3") == "abdomen"
    assert _model_of_geom("nmf/l_wing") == "wings"
    assert _model_of_geom("Background") == BACKGROUND_MODEL
    assert _model_of_geom("ground_plane") == BACKGROUND_MODEL


def test_resolve_model_label_groups_partitions_all_labels():
    groups = resolve_model_label_groups(CANONICAL_SEGMENTATION_LABELS)
    assert set(groups) == set(MODEL_ORDER)
    # Every canonical label is routed to exactly one model.
    routed = [label for labels in groups.values() for label in labels]
    assert sorted(routed) == sorted(CANONICAL_SEGMENTATION_LABELS.values())
    assert len(routed) == len(set(routed))
    # Background (0) and ground_plane (1) go to the background model.
    assert 0 in groups[BACKGROUND_MODEL]
    assert 1 in groups[BACKGROUND_MODEL]
    # tibia is a femurtibia label; tarsus1 is a tibiatarsus label.
    assert CANONICAL_SEGMENTATION_LABELS["nmf/lf_tibia"] in groups["legs_femurtibia"]
    assert (
        CANONICAL_SEGMENTATION_LABELS["nmf/lf_tarsus1"] in groups["legs_tibiatarsus"]
    )


def test_routing_index_map_and_soft_weights_partition_of_unity():
    groups = resolve_model_label_groups(CANONICAL_SEGMENTATION_LABELS)
    label_map = np.zeros((16, 16), dtype=np.int32)
    label_map[:8, :8] = CANONICAL_SEGMENTATION_LABELS["nmf/c_head"]
    label_map[:8, 8:] = CANONICAL_SEGMENTATION_LABELS["nmf/lf_tarsus1"]
    # rest stays background (0) -> background model.

    routing = routing_index_map(label_map, groups)
    head_index = MODEL_ORDER.index("head")
    assert (routing[:8, :8] == head_index).all()

    weights = build_soft_weight_maps(routing, feather_px=3.0)
    assert weights.shape == (len(MODEL_ORDER), 16, 16)
    # Partition of unity: weights sum to 1 at every pixel.
    assert np.allclose(weights.sum(axis=0), 1.0, atol=1e-5)
    assert weights.min() >= 0.0


def test_specs_for_region_selects_intersecting_tiles():
    # Two 4x4 tiles side by side on an 8x4 frame; region only in the left tile.
    specs = [(0, 0, 4, 4), (0, 4, 4, 4)]
    region = np.zeros((4, 8), dtype=bool)
    region[1:3, 1:3] = True
    kept = _specs_for_region(specs, region, tile_size=4)
    assert kept == [(0, 0, 4, 4)]


# --------------------------------------------------------------------------- #
# End-to-end compositing geometry (with an identity stand-in generator)
# --------------------------------------------------------------------------- #


class _IdentityPipeline:
    """Stand-in InferencePipeline whose 'stylization' returns the tile unchanged.

    If the tiling, within-tile blending and cross-model compositing are all
    correct, compositing identity models must reconstruct the input frame.
    """

    def __init__(self, tile_size: int) -> None:
        self.image_side_length = tile_size
        self.output_nc = 3

    def infer(self, patches):
        return np.stack([np.asarray(patch, dtype=np.uint8) for patch in patches], axis=0)


def test_composite_identity_models_reconstruct_frame():
    from poseforge.style_transfer.bodypart_tiled_inference import (
        composite_bodypart_frame_tiled,
    )

    tile_size = 8
    rng = np.random.RandomState(0)
    frame = rng.randint(0, 256, size=(24, 24, 3), dtype=np.uint8)

    # Half the frame is "head", half is background -> background model.
    head_label = CANONICAL_SEGMENTATION_LABELS["nmf/c_head"]
    label_map = np.zeros((24, 24), dtype=np.int32)
    label_map[:, :12] = head_label

    groups = resolve_model_label_groups(CANONICAL_SEGMENTATION_LABELS)
    pipelines = {model: _IdentityPipeline(tile_size) for model in MODEL_ORDER}

    output = composite_bodypart_frame_tiled(
        pipelines_by_model=pipelines,
        frame=frame,
        label_map=label_map,
        model_label_groups=groups,
        patch_batch_size=16,
        weight_type="cosine",
        feather_px=4.0,
        restrict_to_region=True,
    )
    # Identity models + partition-of-unity blend must return the frame (±rounding).
    assert output.shape == frame.shape
    assert np.abs(output.astype(int) - frame.astype(int)).max() <= 1


def test_composite_full_frame_matches_restricted_for_identity():
    from poseforge.style_transfer.bodypart_tiled_inference import (
        composite_bodypart_frame_tiled,
    )

    tile_size = 8
    rng = np.random.RandomState(1)
    frame = rng.randint(0, 256, size=(24, 24, 3), dtype=np.uint8)
    label_map = np.zeros((24, 24), dtype=np.int32)
    label_map[6:18, 6:18] = CANONICAL_SEGMENTATION_LABELS["nmf/l_wing"]
    groups = resolve_model_label_groups(CANONICAL_SEGMENTATION_LABELS)
    pipelines = {model: _IdentityPipeline(tile_size) for model in MODEL_ORDER}

    kwargs = dict(
        pipelines_by_model=pipelines,
        frame=frame,
        label_map=label_map,
        model_label_groups=groups,
        patch_batch_size=16,
        weight_type="cosine",
        feather_px=3.0,
    )
    restricted = composite_bodypart_frame_tiled(restrict_to_region=True, **kwargs)
    full = composite_bodypart_frame_tiled(restrict_to_region=False, **kwargs)
    # Restricting tiles to each model's region must not change the identity result.
    assert np.abs(restricted.astype(int) - full.astype(int)).max() <= 1
