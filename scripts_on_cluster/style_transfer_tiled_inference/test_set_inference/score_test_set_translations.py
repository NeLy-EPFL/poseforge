"""Score every checkpoint's translated TEST SET and rank the checkpoints.

This is the scoring counterpart of ``run_multiprior_tiled_inference_test_set.py``.
That runner wrote, per checkpoint, a folder of lossless PNGs::

    test_set_inference_translated/translated_<model>_epoch<epoch>/<stem>.png

one per held-out test frame. This script reads those folders and computes, per
checkpoint, two complementary unsupervised quality axes (validated earlier on
simulation subsegments), then ranks the checkpoints by sum-of-positions.

Two axes -- deliberately NOT content/pose fidelity (that axis rewarded a barely
translated, still-synthetic look, so it was dropped):

  (1) REALISM -- DINOv2 Kernel Inception Distance (KID) vs the real test set
      (``testB``). Each frame is bounding-box-cropped to its fly (scale
      normalized) and resized to 224. Two KID flavours:
        kid_cls  = KID on the CLS token      -> whole-fly appearance realism.
        kid_fine = KID on the top-K thin-structure patch tokens (legs/bristles
                   made first class via a self-saliency top-hat, computed
                   identically on real and generated crops).
      Lower KID = more realistic.

  (2) LEG INTEGRITY -- a cheap, network-free pose guard, referenced to the
      simulation's own segmentation buffer (``testA_segmentation``), paired to
      each translated frame BY STEM (same filename). "Legs expected" = the thin
      appendages left after a morphological opening removes the fly body from
      the segmentation mask. The output "has a leg" where its white top-hat
      (bright thin structure) rises above the background noise floor. Score =
      centerline recall of the expected legs, multiplied by a fog-specificity
      guard ``(1 - false_cover)`` that collapses when the output hazes a bright
      halo into the near-field background (a common degenerate CUT failure).
      Higher leg_integrity = fewer missing legs, less fog. Not a pose prior: it
      only checks that thin structures exist where the sim says legs are, never
      that they bend a particular way.

RANKING -- sum-of-positions (Borda) over {kid_fine, kid_cls, leg_integrity}:
each checkpoint gets its rank (1 = best) on each axis; the axis ranks are summed;
lowest cumulative sum = best overall. Robust to the different units/scales of KID
vs leg_integrity, and to outliers, in a way a raw weighted average is not.

Resolution independence: the leg-metric morphology was tuned at ~912 px frames.
This script detects the actual frame height and scales every pixel constant from
that reference, so it is correct whatever resolution the test set was extracted
at.

Parallel on the cluster: for a big campaign, run this as a Slurm array of GPU
shards (``--num-shards N --shard-index i``). Each shard scores a disjoint strided
slice of the checkpoints and writes ONE JSON per checkpoint into a shared
``per_checkpoint/`` dir, skipping any that already exist -- so it is resume-safe
and never overwrites a finished score. A final ``--reduce-only`` pass aggregates
those JSONs into the ranking. ``--num-shards 1`` (the default) scores everything
in one job, then reduces.

Run ON THE CLUSTER (poseforge env, GPU). DINOv2 weights are fetched via
torch.hub the first time -- warm that cache ON THE LOGIN NODE first (compute
nodes have no internet); see the scoring README.
"""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import tyro
from PIL import Image

warnings.filterwarnings("ignore")

# --- fixed hyperparameters (validated on the subsegment prototype) -----------
RESIZE_SIDE = 224  # DINOv2 input side
PATCH_SIDE = 14  # DINOv2 patch size
GRID_SIDE = RESIZE_SIDE // PATCH_SIDE  # 16 x 16 patch grid
TOP_K_SALIENT_PATCHES = 64  # thin-structure patch tokens kept per crop
REFERENCE_FRAME_SIDE = 912.0  # the resolution the leg metric was tuned at
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STANDARD_DEVIATION = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
KID_POLYNOMIAL_DEGREE = 3
KID_SCALE = 1000.0  # report KID * 1000, like the prototype
SMALL_PATCH_CLEANUP = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


# -----------------------------------------------------------------------------
# Resolution-scaled morphology kernels.
# -----------------------------------------------------------------------------
def _odd(value: int) -> int:
    """Nearest odd integer >= 3 (structuring elements want an odd side)."""
    value = max(3, int(round(value)))
    return value if value % 2 == 1 else value + 1


class LegMetricKernels:
    """Pixel constants of the leg metric, scaled from a detected frame height.

    All of these were hand-tuned at REFERENCE_FRAME_SIDE (~912 px). Scaling them
    linearly with the frame height keeps the metric meaningful at any resolution.
    """

    def __init__(self, frame_height: int):
        scale = frame_height / REFERENCE_FRAME_SIDE
        # Opening this big removes the compact fly body, leaving thin appendages.
        self.body_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (_odd(35 * scale), _odd(35 * scale))
        )
        # White top-hat that lights up bright thin structures (legs) full frame.
        top_hat_side = _odd(9 * scale)
        self.thin_structure_top_hat = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (top_hat_side, top_hat_side)
        )
        # Output<->expected leg tolerance (dilation of the coverage map).
        self.leg_tolerance_pixels = max(1, int(round(4 * scale)))
        # Near-field background ring (fog specificity control), in pixels.
        self.ring_inner_pixels = 10.0 * scale
        self.ring_outer_pixels = 45.0 * scale


# -----------------------------------------------------------------------------
# Image IO.
# -----------------------------------------------------------------------------
def read_image_grayscale(path: Path) -> np.ndarray:
    """Load any image as a uint8 grayscale array."""
    return np.array(Image.open(path).convert("L"))


def bounding_box_crop_and_resize(
    grayscale: np.ndarray, fly_mask: np.ndarray, margin_fraction: float = 0.10
) -> np.ndarray:
    """Crop to the fly bounding box (+margin), pad to square, resize to 224.

    The fly mask drives the bounding box so the fly fills the crop at a
    consistent scale across checkpoints and resolutions.
    """
    rows, columns = np.where(fly_mask)
    if len(columns) < 20:
        return cv2.resize(grayscale, (RESIZE_SIDE, RESIZE_SIDE))
    x_min, x_max = columns.min(), columns.max()
    y_min, y_max = rows.min(), rows.max()
    width, height = x_max - x_min, y_max - y_min
    margin = int(margin_fraction * max(width, height))
    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)
    x_max = min(grayscale.shape[1], x_max + margin)
    y_max = min(grayscale.shape[0], y_max + margin)
    crop = grayscale[y_min:y_max, x_min:x_max]
    side = max(crop.shape)
    square = np.zeros((side, side), np.uint8)
    offset_y = (side - crop.shape[0]) // 2
    offset_x = (side - crop.shape[1]) // 2
    square[offset_y : offset_y + crop.shape[0], offset_x : offset_x + crop.shape[1]] = crop
    return cv2.resize(square, (RESIZE_SIDE, RESIZE_SIDE))


# -----------------------------------------------------------------------------
# Leg-integrity metric (network-free, segmentation-referenced).
# -----------------------------------------------------------------------------
def fly_mask_from_segmentation(segmentation_grayscale: np.ndarray) -> np.ndarray:
    """Full fly silhouette from the segmentation buffer (0 = background)."""
    return segmentation_grayscale > 0


def legs_expected(segmentation_grayscale: np.ndarray, kernels: LegMetricKernels) -> np.ndarray:
    """Thin appendages = fly minus (morphological opening that removes the body)."""
    fly = fly_mask_from_segmentation(segmentation_grayscale).astype(np.uint8)
    body_removed = cv2.morphologyEx(fly, cv2.MORPH_OPEN, kernels.body_open)
    legs = fly & (1 - body_removed)
    return cv2.morphologyEx(legs, cv2.MORPH_OPEN, SMALL_PATCH_CLEANUP).astype(bool)


def output_leg_coverage(
    output_grayscale: np.ndarray, fly_region: np.ndarray, kernels: LegMetricKernels
) -> np.ndarray:
    """Where the output renders a bright thin structure, above the bg noise floor."""
    top_hat = cv2.morphologyEx(
        output_grayscale, cv2.MORPH_TOPHAT, kernels.thin_structure_top_hat
    ).astype(np.float32)
    background_response = top_hat[~fly_region]
    robust_sigma = 1.4826 * np.median(
        np.abs(background_response - np.median(background_response))
    ) + 1e-6
    threshold = max(4.0 * robust_sigma, 2.0)
    coverage = top_hat > threshold
    tolerance = kernels.leg_tolerance_pixels
    return cv2.dilate(
        coverage.astype(np.uint8), np.ones((tolerance, tolerance), np.uint8), iterations=1
    ).astype(bool)


def leg_centerlines(legs: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Distance-transform centerline per leg component (~1-2 px ridge).

    So a crisp thin leg is not penalized for being narrower than the filled
    segmentation mask. Returns (centerline_mask, num_components, labels).
    """
    distance = cv2.distanceTransform(legs.astype(np.uint8), cv2.DIST_L2, 3)
    num_components, labels = cv2.connectedComponents(legs.astype(np.uint8))
    centerline = np.zeros(legs.shape, bool)
    for component_index in range(1, num_components):
        component = labels == component_index
        if component.sum() < 80:
            continue
        centerline |= component & (distance >= 0.6 * distance[component].max())
    return centerline, num_components, labels


def leg_integrity_for_frame(
    segmentation_grayscale: np.ndarray,
    output_grayscale: np.ndarray,
    kernels: LegMetricKernels,
) -> dict | None:
    """One frame's leg-integrity score and the pieces needed to visualize it.

    Returns None when the segmentation has essentially no legs to judge.
    """
    legs = legs_expected(segmentation_grayscale, kernels)
    if legs.sum() < 50:
        return None
    fly = fly_mask_from_segmentation(segmentation_grayscale)
    fly_region = cv2.dilate(fly.astype(np.uint8), kernels.body_open, iterations=1).astype(bool)
    coverage = output_leg_coverage(output_grayscale, fly_region, kernels)
    centerline, _, _ = leg_centerlines(legs)
    completeness = (centerline & coverage).sum() / max(centerline.sum(), 1)

    # Fog specificity: a halo/fog also "covers" the near-field background ring.
    distance_from_fly = cv2.distanceTransform(
        (1 - fly.astype(np.uint8)), cv2.DIST_L2, 3
    )
    control_ring = (distance_from_fly > kernels.ring_inner_pixels) & (
        distance_from_fly <= kernels.ring_outer_pixels
    )
    false_cover = float(coverage[control_ring].mean()) if control_ring.sum() > 0 else 0.0

    leg_integrity = completeness * (1.0 - false_cover)
    holes = centerline & ~coverage
    return dict(
        leg_integrity=float(leg_integrity),
        completeness=float(completeness),
        false_cover=float(false_cover),
        legs=legs,
        holes=holes,
    )


# -----------------------------------------------------------------------------
# DINOv2 realism (KID).
# -----------------------------------------------------------------------------
def load_backbone(backbone_name: str, device: str) -> torch.nn.Module:
    return (
        torch.hub.load("facebookresearch/dinov2", backbone_name, trust_repo=True)
        .eval()
        .to(device)
    )


def patch_saliency(crop_grayscale_224: np.ndarray) -> np.ndarray:
    """Per-patch thin-structure saliency on a 224 crop (fixed-size top-hat)."""
    fixed_top_hat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    top_hat = cv2.morphologyEx(
        crop_grayscale_224, cv2.MORPH_TOPHAT, fixed_top_hat
    ).astype(np.float32)
    return top_hat.reshape(GRID_SIDE, PATCH_SIDE, GRID_SIDE, PATCH_SIDE).mean(axis=(1, 3)).reshape(-1)


@torch.no_grad()
def dino_features(
    model: torch.nn.Module, crops_224: list[np.ndarray], device: str, batch_size: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """CLS tokens and top-K salient patch tokens for a list of 224 crops."""
    cls_tokens_all, fine_tokens_all = [], []
    for start in range(0, len(crops_224), batch_size):
        batch = crops_224[start : start + batch_size]
        tensor = torch.stack(
            [torch.from_numpy(crop.astype(np.float32) / 255.0) for crop in batch]
        ).unsqueeze(1).repeat(1, 3, 1, 1)
        tensor = ((tensor - IMAGENET_MEAN) / IMAGENET_STANDARD_DEVIATION).to(device)
        features = model.forward_features(tensor)
        cls_tokens_all.append(features["x_norm_clstoken"].float().cpu().numpy())
        patch_tokens = features["x_norm_patchtokens"].float().cpu().numpy()
        for within_batch, crop in enumerate(batch):
            keep = np.argsort(patch_saliency(crop))[-TOP_K_SALIENT_PATCHES:]
            fine_tokens_all.append(patch_tokens[within_batch][keep])
    return np.concatenate(cls_tokens_all), np.concatenate(fine_tokens_all, axis=0)


def _polynomial_kernel(features_a: np.ndarray, features_b: np.ndarray) -> np.ndarray:
    dimension = features_a.shape[1]
    return (features_a @ features_b.T / dimension + 1.0) ** KID_POLYNOMIAL_DEGREE


def kernel_inception_distance(
    real_features: np.ndarray,
    generated_features: np.ndarray,
    subset_size: int,
    num_subsets: int = 50,
    seed: int = 0,
) -> float:
    """Unbiased polynomial-kernel KID, averaged over random subsets, * 1000."""
    generator = np.random.default_rng(seed)
    subset = min(subset_size, len(real_features), len(generated_features))
    estimates = []
    for _ in range(num_subsets):
        real = real_features[generator.choice(len(real_features), subset, replace=False)]
        generated = generated_features[
            generator.choice(len(generated_features), subset, replace=False)
        ]
        kernel_real = _polynomial_kernel(real, real)
        kernel_generated = _polynomial_kernel(generated, generated)
        kernel_cross = _polynomial_kernel(real, generated)
        np.fill_diagonal(kernel_real, 0)
        np.fill_diagonal(kernel_generated, 0)
        estimates.append(
            kernel_real.sum() / (subset * (subset - 1))
            + kernel_generated.sum() / (subset * (subset - 1))
            - 2 * kernel_cross.mean()
        )
    return float(np.mean(estimates) * KID_SCALE)


# -----------------------------------------------------------------------------
# Real reference crops (testB).
# -----------------------------------------------------------------------------
def real_reference_crops(real_image_dir: Path, real_mask_dir: Path | None) -> list[np.ndarray]:
    crops = []
    image_paths = sorted(
        path
        for path in real_image_dir.iterdir()
        if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    for image_path in image_paths:
        grayscale = read_image_grayscale(image_path)
        mask = None
        if real_mask_dir is not None:
            mask_path = real_mask_dir / (image_path.stem + ".png")
            if mask_path.exists():
                candidate = read_image_grayscale(mask_path) > 127
                if candidate.shape == grayscale.shape:
                    mask = candidate
        if mask is None:
            mask = grayscale > 40  # fly is bright on a dark background
        crops.append(bounding_box_crop_and_resize(grayscale, mask))
    return crops


# -----------------------------------------------------------------------------
# Checkpoint folder discovery.
# -----------------------------------------------------------------------------
def parse_translated_folder_name(folder_name: str) -> tuple[str, int] | None:
    """``translated_<condition>_epoch<epoch>`` -> (condition, epoch)."""
    prefix = "translated_"
    marker = "_epoch"
    if not folder_name.startswith(prefix) or marker not in folder_name:
        return None
    remainder = folder_name[len(prefix) :]
    condition, _, epoch_text = remainder.rpartition(marker)
    try:
        return condition, int(epoch_text)
    except ValueError:
        return None


# -----------------------------------------------------------------------------
# Per-checkpoint scoring.
# -----------------------------------------------------------------------------
def checkpoint_metrics_path(metrics_out_dir: Path, condition: str, epoch: int) -> Path:
    return metrics_out_dir / f"{condition}_epoch{epoch}.json"


def score_one_checkpoint(
    folder: Path,
    segmentation_dir: Path,
    model: torch.nn.Module,
    device: str,
    real_cls: np.ndarray,
    real_fine: np.ndarray,
    cls_subset_size: int,
    fine_subset_size: int,
    dino_batch_size: int,
    seed: int,
    kernels_holder: list,
) -> dict | None:
    """Metrics for one ``translated_*`` folder, or None if nothing to score.

    ``kernels_holder`` is a one-element list caching the resolution-scaled leg
    kernels across checkpoints within a run (all frames share a resolution).
    """
    condition, epoch = parse_translated_folder_name(folder.name)
    translated_paths = sorted(folder.glob("*.png"))
    if not translated_paths:
        return None

    leg_scores: list[float] = []
    output_crops: list[np.ndarray] = []
    missing_segmentation = 0
    for translated_path in translated_paths:
        segmentation_path = segmentation_dir / (translated_path.stem + ".png")
        if not segmentation_path.exists():
            missing_segmentation += 1
            continue
        output_grayscale = read_image_grayscale(translated_path)
        segmentation_grayscale = read_image_grayscale(segmentation_path)
        if segmentation_grayscale.shape != output_grayscale.shape:
            segmentation_grayscale = cv2.resize(
                segmentation_grayscale,
                (output_grayscale.shape[1], output_grayscale.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        if kernels_holder[0] is None:
            kernels_holder[0] = LegMetricKernels(output_grayscale.shape[0])
            print(
                f"  leg-metric kernels scaled for {output_grayscale.shape[0]} px frames "
                f"(body_open={kernels_holder[0].body_open.shape[0]}px)"
            )
        leg = leg_integrity_for_frame(segmentation_grayscale, output_grayscale, kernels_holder[0])
        if leg is not None:
            leg_scores.append(leg["leg_integrity"])
        fly_mask = fly_mask_from_segmentation(segmentation_grayscale)
        output_crops.append(bounding_box_crop_and_resize(output_grayscale, fly_mask))

    if not output_crops:
        return None

    output_cls, output_fine = dino_features(model, output_crops, device, batch_size=dino_batch_size)
    kid_cls = kernel_inception_distance(real_cls, output_cls, cls_subset_size, seed=seed)
    kid_fine = kernel_inception_distance(
        real_fine, output_fine, min(fine_subset_size, len(output_fine)), seed=seed
    )
    return dict(
        condition=condition,
        epoch=epoch,
        leg_integrity=float(np.mean(leg_scores)) if leg_scores else float("nan"),
        kid_cls=kid_cls,
        kid_fine=kid_fine,
        num_frames=len(output_crops),
        num_leg_frames=len(leg_scores),
        missing_segmentation=missing_segmentation,
    )


# -----------------------------------------------------------------------------
# Main driver: shard-aware scoring, then (optionally) reduce to a ranking.
# -----------------------------------------------------------------------------
def score_test_set_translations(
    translated_basedir: Path,
    segmentation_dir: Path | None = None,
    real_image_dir: Path | None = None,
    real_mask_dir: Path | None = None,
    output_dir: Path | None = None,
    metrics_out_dir: Path | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    write_ranking: bool = True,
    reduce_only: bool = False,
    backbone: str = "dinov2_vitl14_reg",
    device: str = "cuda",
    dino_batch_size: int = 64,
    cls_subset_size: int = 50,
    fine_subset_size: int = 500,
    make_plots: bool = True,
    seed: int = 0,
) -> None:
    """Score ``translated_*`` folders and rank the checkpoints.

    Parallelism: each worker scores a disjoint STRIDED shard
    (``folders[shard_index::num_shards]``, which interleaves heavy allpriors and
    light imageonly checkpoints across shards) and writes ONE small JSON per
    checkpoint into ``metrics_out_dir``; existing JSONs are skipped, so a
    re-run fills only the gaps. The ranking is a separate REDUCE pass over those
    JSONs (``--reduce-only``), so it sees every shard's results.

    Single-GPU use still works: leave ``num_shards=1`` and ``write_ranking`` on,
    and this scores everything then reduces in one go.

    ``segmentation_dir`` holds the test-set ``testA_segmentation`` masks (paired
    to each translated frame by stem); ``real_image_dir`` is the real test set
    ``testB`` for the realism KID. Both are required unless ``--reduce-only``.
    """
    translated_basedir = Path(translated_basedir)
    output_dir = Path(output_dir) if output_dir is not None else translated_basedir / "scoring"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_out_dir = (
        Path(metrics_out_dir) if metrics_out_dir is not None else output_dir / "per_checkpoint"
    )
    metrics_out_dir.mkdir(parents=True, exist_ok=True)

    if reduce_only:
        reduce_from_metrics_dir(metrics_out_dir, output_dir, make_plots=make_plots)
        return

    if segmentation_dir is None or real_image_dir is None:
        raise SystemExit(
            "Pass --segmentation-dir (testA_segmentation) and --real-image-dir "
            "(testB). They cannot be inferred from the translated-output path."
        )
    segmentation_dir = Path(segmentation_dir)
    real_image_dir = Path(real_image_dir)
    real_mask_dir = Path(real_mask_dir) if real_mask_dir is not None else None
    for required in (translated_basedir, segmentation_dir, real_image_dir):
        if not required.is_dir():
            raise SystemExit(f"Not a directory: {required}")

    np.random.seed(seed)
    torch.manual_seed(seed)

    checkpoint_folders = sorted(
        folder
        for folder in translated_basedir.iterdir()
        if folder.is_dir() and parse_translated_folder_name(folder.name) is not None
    )
    if not checkpoint_folders:
        raise SystemExit(
            f"No translated_* folders under {translated_basedir}. "
            "Has the test-set inference run?"
        )
    shard = checkpoint_folders[shard_index::num_shards]
    print(f"device={device} backbone={backbone} batch={dino_batch_size}")
    print(f"translated : {translated_basedir}")
    print(f"output     : {output_dir}")
    print(f"per-ckpt   : {metrics_out_dir}")
    print(
        f"shard {shard_index}/{num_shards}: {len(shard)} of {len(checkpoint_folders)} "
        "checkpoint folder(s)"
    )

    model = load_backbone(backbone, device)
    print("Computing real-reference DINOv2 features (testB) ...")
    real_crops = real_reference_crops(real_image_dir, real_mask_dir)
    if not real_crops:
        raise SystemExit(f"No real images found under {real_image_dir}")
    real_cls, real_fine = dino_features(model, real_crops, device, batch_size=dino_batch_size)
    print(f"  real crops: {len(real_crops)}")

    kernels_holder: list = [None]
    scored = skipped = empty = 0
    for folder in shard:
        condition, epoch = parse_translated_folder_name(folder.name)
        out_path = checkpoint_metrics_path(metrics_out_dir, condition, epoch)
        if out_path.exists():
            skipped += 1
            continue
        result = score_one_checkpoint(
            folder, segmentation_dir, model, device, real_cls, real_fine,
            cls_subset_size, fine_subset_size, dino_batch_size, seed, kernels_holder,
        )
        if result is None:
            empty += 1
            print(f"  [skip] {folder.name}: no paired frames")
            continue
        # Atomic write so a killed job never leaves a half-written JSON behind.
        temporary = out_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(out_path)
        scored += 1
        note = (
            f" (missing seg: {result['missing_segmentation']})"
            if result["missing_segmentation"]
            else ""
        )
        print(
            f"  {condition:28s} ep{epoch:<4d} legInt={result['leg_integrity']:.3f} "
            f"KIDfine={result['kid_fine']:8.1f} KIDcls={result['kid_cls']:8.1f}{note}"
        )

    print(f"\nShard {shard_index}/{num_shards} done: scored {scored}, skipped {skipped}, empty {empty}.")
    if write_ranking:
        reduce_from_metrics_dir(metrics_out_dir, output_dir, make_plots=make_plots)


def reduce_from_metrics_dir(
    metrics_out_dir: Path, output_dir: Path, make_plots: bool = True
) -> None:
    """Aggregate all per-checkpoint JSONs into metrics.json + the ranking."""
    metrics_out_dir = Path(metrics_out_dir)
    metric_keys = (
        "leg_integrity",
        "kid_cls",
        "kid_fine",
        "num_frames",
        "num_leg_frames",
        "missing_segmentation",
    )
    metrics: dict[tuple[str, int], dict] = {}
    for json_path in sorted(metrics_out_dir.glob("*.json")):
        record = json.loads(json_path.read_text())
        metrics[(record["condition"], int(record["epoch"]))] = {
            key: record[key] for key in metric_keys
        }
    if not metrics:
        raise SystemExit(
            f"No per-checkpoint metrics under {metrics_out_dir}. Run the scoring "
            "shards first."
        )
    print(f"Reducing {len(metrics)} per-checkpoint metric file(s).")

    metrics_path = output_dir / "metrics.json"
    json.dump(
        {f"{condition}|{epoch}": values for (condition, epoch), values in metrics.items()},
        metrics_path.open("w"),
        indent=2,
    )
    ranking = rank_by_sum_of_positions(metrics)
    ranking_path = output_dir / "ranking.json"
    json.dump(ranking, ranking_path.open("w"), indent=2)
    write_ranking_csv(ranking, output_dir / "ranking.csv")
    if make_plots:
        try:
            write_plots(metrics, output_dir)
        except Exception as error:  # plotting is a nicety, never fail the reduce
            print(f"  [warn] plotting skipped: {error}")
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved ranking -> {ranking_path} (+ ranking.csv)")


def rank_by_sum_of_positions(metrics: dict[tuple[str, int], dict]) -> list[dict]:
    """Borda sum-of-positions over {kid_fine, kid_cls, leg_integrity}."""
    keys = list(metrics)

    def positions(metric_name: str, higher_is_better: bool) -> np.ndarray:
        values = np.array([metrics[key][metric_name] for key in keys], float)
        order = np.argsort(-values if higher_is_better else values)
        rank_positions = np.empty(len(keys), int)
        for rank, index in enumerate(order, 1):
            rank_positions[index] = rank
        return rank_positions

    position_fine = positions("kid_fine", higher_is_better=False)
    position_cls = positions("kid_cls", higher_is_better=False)
    position_legs = positions("leg_integrity", higher_is_better=True)
    total_positions = position_fine + position_cls + position_legs
    order = np.argsort(total_positions)

    print("\n===== RANKING (sum of positions over fine-KID, whole-fly-KID, leg integrity; lowest = best) =====")
    print(
        f"{'#':3s} {'condition':28s} {'ep':>5s} {'pFine':>5s} {'pCls':>5s} {'pLeg':>5s} "
        f"{'SUM':>5s} {'KIDfine':>9s} {'KIDcls':>9s} {'legInt':>7s}"
    )
    rows = []
    for rank, index in enumerate(order, 1):
        key = keys[index]
        values = metrics[key]
        print(
            f"{rank:<3d} {key[0]:28s} {key[1]:>5d} {position_fine[index]:>5d} "
            f"{position_cls[index]:>5d} {position_legs[index]:>5d} {total_positions[index]:>5d} "
            f"{values['kid_fine']:>9.1f} {values['kid_cls']:>9.1f} {values['leg_integrity']:>7.3f}"
        )
        rows.append(
            dict(
                rank=rank,
                condition=key[0],
                epoch=key[1],
                sum_positions=int(total_positions[index]),
                position_fine=int(position_fine[index]),
                position_cls=int(position_cls[index]),
                position_legs=int(position_legs[index]),
                **values,
            )
        )
    return rows


def write_ranking_csv(ranking: list[dict], csv_path: Path) -> None:
    columns = [
        "rank",
        "condition",
        "epoch",
        "sum_positions",
        "position_fine",
        "position_cls",
        "position_legs",
        "kid_fine",
        "kid_cls",
        "leg_integrity",
        "num_frames",
        "num_leg_frames",
    ]
    lines = [",".join(columns)]
    for row in ranking:
        lines.append(",".join(str(row.get(column, "")) for column in columns))
    csv_path.write_text("\n".join(lines) + "\n")


def write_plots(
    metrics: dict[tuple[str, int], dict],
    output_dir: Path,
) -> None:
    """Per-condition curves vs epoch and a realism-vs-legs Pareto.

    (Per-frame montages are the job of the interactive selection page --
    ``selection_viewer/`` -- which reads the same ranking.json.)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = sorted({condition for condition, _ in metrics})
    colors = dict(zip(conditions, plt.cm.tab10(np.linspace(0, 1, max(len(conditions), 1)))))

    curve_specs = [
        ("leg_integrity", "leg integrity (higher = better)"),
        ("kid_fine", "fine-feature KID (lower = better)"),
        ("kid_cls", "whole-fly KID (lower = better)"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for axis, (metric_name, title) in zip(axes, curve_specs):
        for condition in conditions:
            points = sorted(
                (epoch, values[metric_name])
                for (cond, epoch), values in metrics.items()
                if cond == condition
            )
            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                "-o",
                markersize=4,
                color=colors[condition],
                label=condition,
            )
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    figure.suptitle("Test-set metrics vs training epoch", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_dir / "curves.png", dpi=130)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    for condition in conditions:
        items = [(epoch, values) for (cond, epoch), values in metrics.items() if cond == condition]
        axis.scatter(
            [values["kid_fine"] for _, values in items],
            [values["leg_integrity"] for _, values in items],
            s=45,
            color=colors[condition],
            label=condition,
        )
        for epoch, values in items:
            axis.annotate(
                str(epoch), (values["kid_fine"], values["leg_integrity"]), fontsize=6, alpha=0.7
            )
    axis.invert_xaxis()
    axis.set_xlabel("fine-feature KID (realism; right = better)")
    axis.set_ylabel("leg integrity (fewer holes = higher)")
    axis.set_title("Pareto: realism vs leg integrity (top-right = best)")
    axis.legend(fontsize=7)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "pareto.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    tyro.cli(score_test_set_translations)
