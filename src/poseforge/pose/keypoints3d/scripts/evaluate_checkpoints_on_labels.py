"""Score every keypoint checkpoint against a small target-domain label set.

This is the second half of the "select a model on the data it will actually be
deployed on" workflow. The first half is :mod:`poseforge.pose.keypoint_labeller`,
which produces a handful of hand-labelled frames (e.g. ~20 real Spotlight frames
from ``.../testB``) as an ``.npz`` with:

    frame_names    (N,)        str
    keypoint_names (K,)        str   -- the 32 canonical keypoints, in order
    coordinates    (N, K, 2)   float -- x=column, y=row, full-resolution pixels,
                                        NaN where a keypoint was not placed
    visible        (N, K)      bool  -- True where a keypoint was placed

Given that label file and a set of checkpoints, this script:

    1. Loads each checkpoint's pipeline (reusing the exact loading / inference /
       full-resolution scaling path of ``run_video_inference.py`` and
       ``compare_checkpoints_grid.py``), reads its ``excluded_keypoint_indices``
       and re-expands its predictions back to the full 32-keypoint layout so they
       align with the labels by index.
    2. Runs inference on the labelled frames (loaded straight from disk as
       full-resolution images -- no video needed).
    3. Computes, per checkpoint, per-keypoint **median** pixel error and
       **PCK@threshold** over only the visible, predicted keypoints (occluded
       keypoints are never scored), plus overall median/mean error.
    4. Ranks the checkpoints and writes ``comparison.csv``,
       ``per_keypoint_median_error.csv`` and a ``ranking.png`` bar chart.
    5. For the top-ranked checkpoint(s), renders a worst-frames montage (GT lime
       vs predicted red, yellow links) so the numbers can be eyeballed -- because
       a median that looks good but hides a few catastrophic frames should lose.

Because the label set is small, treat the ranking as a guide, not gospel: look at
the top *cluster*, and break ties on the montages. Scoring many checkpoints on
few frames means the single best number is optimistically biased.

Run this where the checkpoints and a GPU live (the ``poseforge`` env). Example:

    python src/poseforge/pose/keypoints3d/scripts/evaluate_checkpoints_on_labels.py \
        --labels ./testB_keypoint_labels.npz \
        --output-dir ./testB_checkpoint_eval \
        "/path/to/campaign/*/checkpoints/epoch*_step*.model.pth"
"""

from __future__ import annotations

import argparse
import csv
import glob
import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render montages/charts to files, no display needed
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from poseforge.pose.keypoints3d import config as keypoints3d_config  # noqa: E402
from poseforge.pose.keypoints3d import (  # noqa: E402
    Pose2p5DModel,
    Pose2p5DPipeline,
)

try:
    import cv2  # noqa: E402
except ImportError as error:  # pragma: no cover
    raise SystemExit(
        "This script needs OpenCV (cv2) for image reading/resizing, to match "
        "the inference preprocessing used elsewhere in the codebase."
    ) from error


logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

GROUND_TRUTH_COLOR = "lime"
PREDICTION_COLOR = "red"
LINK_COLOR = "yellow"


# ---------------------------------------------------------------------------
# Model loading. Inlined from run_video_inference on purpose: importing that
# module pulls in poseforge.neuromechfly.constants -> flygym -> mediapy, none of
# which this eval needs, and mediapy fails to import in some envs. Keeping the
# import surface to the pose model classes alone avoids that whole chain.
# ---------------------------------------------------------------------------
def _resolve_model_dir(checkpoint_path: Path) -> Path:
    """Infer the run directory from ``<run_dir>/checkpoints/<checkpoint_file>``."""
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if checkpoint_path.parent.name != "checkpoints":
        raise ValueError(
            "Expected '<run_dir>/checkpoints/*.model.pth', got: "
            f"{checkpoint_path}"
        )
    return checkpoint_path.parent.parent


def _load_pipeline(
    model_dir: Path, checkpoint_path: Path, device: str
) -> tuple[Pose2p5DPipeline, tuple[int, int]]:
    """Build the architecture, load weights, return the pipeline + image size."""
    arch_config_path = model_dir / "configs" / "model_architecture_config.yaml"
    if not arch_config_path.is_file():
        arch_config_path = model_dir / "model_architecture_config.yaml"
    if not arch_config_path.is_file():
        raise FileNotFoundError(
            f"Architecture config not found in {model_dir}/configs/ or {model_dir}/"
        )

    data_config_path = model_dir / "configs" / "data_config.yaml"
    if not data_config_path.is_file():
        data_config_path = model_dir / "data_config.yaml"
    if not data_config_path.is_file():
        raise FileNotFoundError(
            f"Data config not found in {model_dir}/configs/ or {model_dir}/"
        )

    with open(data_config_path, "r") as handle:
        data_config = yaml.safe_load(handle)
    image_size = tuple(data_config.get("input_image_size", (256, 256)))

    arch_config = keypoints3d_config.ModelArchitectureConfig.load(arch_config_path)
    model = Pose2p5DModel.create_architecture_from_config(arch_config)
    model.load_weights_from_config(
        keypoints3d_config.ModelWeightsConfig(model_weights=str(checkpoint_path))
    )
    pipeline = Pose2p5DPipeline(model, device=device, use_float16=True)
    return pipeline, image_size


# ---------------------------------------------------------------------------
# Label and checkpoint loading
# ---------------------------------------------------------------------------
def load_labels(labels_path: Path) -> dict:
    """Load the labeller's ``.npz`` (or its ``.json`` sibling) into arrays."""
    if labels_path.suffix == ".json":
        import json

        payload = json.loads(labels_path.read_text())
        keypoint_names = list(payload["keypoint_names"])
        frame_names = list(payload["frame_order"])
        num_frames = len(frame_names)
        num_keypoints = len(keypoint_names)
        coordinates = np.full((num_frames, num_keypoints, 2), np.nan, dtype=float)
        visible = np.zeros((num_frames, num_keypoints), dtype=bool)
        for frame_index, frame in enumerate(frame_names):
            frame_labels = payload["frames"].get(frame, {})
            for keypoint_index, keypoint_name in enumerate(keypoint_names):
                record = frame_labels.get(keypoint_name)
                if record is not None and record["visible"]:
                    coordinates[frame_index, keypoint_index] = (
                        record["x"],
                        record["y"],
                    )
                    visible[frame_index, keypoint_index] = True
        image_dir = payload.get("image_dir")
    else:
        data = np.load(labels_path, allow_pickle=True)
        frame_names = [str(name) for name in data["frame_names"]]
        keypoint_names = [str(name) for name in data["keypoint_names"]]
        coordinates = np.asarray(data["coordinates"], dtype=float)
        visible = np.asarray(data["visible"], dtype=bool)
        image_dir = None

    return {
        "frame_names": frame_names,
        "keypoint_names": keypoint_names,
        "coordinates": coordinates,
        "visible": visible,
        "image_dir": image_dir,
    }


def resolve_checkpoints(patterns: list[str]) -> list[Path]:
    """Expand the given paths/globs into a sorted, de-duplicated list."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        matches = [Path(match) for match in glob.glob(pattern)]
        if not matches and Path(pattern).is_file():
            matches = [Path(pattern)]
        if not matches:
            logger.warning("No checkpoint matched: %s", pattern)
        for match in sorted(matches):
            resolved_path = match.expanduser().resolve()
            if resolved_path not in seen:
                seen.add(resolved_path)
                resolved.append(resolved_path)
    return resolved


def read_excluded_keypoint_indices(model_dir: Path) -> tuple[int, ...]:
    """Read ``excluded_keypoint_indices`` from a run's architecture config."""
    architecture_config_path = model_dir / "configs" / "model_architecture_config.yaml"
    if not architecture_config_path.is_file():
        architecture_config_path = model_dir / "model_architecture_config.yaml"
    architecture_config = keypoints3d_config.ModelArchitectureConfig.load(
        architecture_config_path
    )
    return tuple(architecture_config.excluded_keypoint_indices)


def checkpoint_label(checkpoint_path: Path) -> str:
    """Human-readable, reasonably unique label for a checkpoint."""
    import re

    run_name = _resolve_model_dir(checkpoint_path).name
    match = re.search(r"epoch(\d+)_step(\d+)", checkpoint_path.name)
    if match:
        return f"{run_name}|e{match.group(1)}s{match.group(2)}"
    return f"{run_name}|{checkpoint_path.stem}"


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def load_frames(image_dir: Path, frame_names: list[str]) -> list[np.ndarray]:
    """Load the labelled frames once, full-resolution RGB uint8."""
    frames = []
    for frame_name in frame_names:
        path = image_dir / frame_name
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read frame: {path}")
        frames.append(image[:, :, ::-1].copy())  # BGR -> RGB
    return frames


def predict_full_keypoints(
    pipeline,
    image_size: tuple[int, int],
    frames_rgb: list[np.ndarray],
    excluded_keypoint_indices: tuple[int, ...],
    total_keypoints: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return ``(predictions, confidences)``.

    ``predictions`` has shape ``(N, total_keypoints, 2)`` and ``confidences``
    has shape ``(N, total_keypoints)``. Predictions are scaled back to each
    frame's full resolution, and both arrays are re-expanded from the
    checkpoint's kept-keypoint subset to the full canonical layout (excluded
    keypoints are left as NaN), so the result aligns with the labels by index.
    The confidence is the model's per-keypoint ``conf_xy`` output; it is left as
    NaN for any checkpoint whose model does not expose that head.
    """
    target_height, target_width = image_size  # data config stores (height, width)
    kept_indices = [
        index
        for index in range(total_keypoints)
        if index not in set(excluded_keypoint_indices)
    ]

    num_frames = len(frames_rgb)
    full_predictions = np.full((num_frames, total_keypoints, 2), np.nan, dtype=float)
    full_confidences = np.full((num_frames, total_keypoints), np.nan, dtype=float)

    for start in range(0, num_frames, batch_size):
        chunk = frames_rgb[start : start + batch_size]
        original_sizes = [(frame.shape[1], frame.shape[0]) for frame in chunk]  # (w, h)
        batch = np.stack(
            [cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA) for frame in chunk],
            axis=0,
        )
        batch_float = batch.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        tensor = torch.from_numpy(batch_float)
        with torch.no_grad():
            prediction = pipeline.inference(tensor)
        predicted_xy = prediction["pred_xy"].cpu().numpy().copy()  # (N, n_kept, 2)

        if predicted_xy.shape[1] != len(kept_indices):
            raise ValueError(
                f"Checkpoint predicts {predicted_xy.shape[1]} keypoints but its "
                f"config implies {len(kept_indices)} kept of {total_keypoints}."
            )

        # Per-keypoint confidence (``conf_xy``) is optional: fall back to NaN when
        # a checkpoint's model does not expose the head.
        confidence_tensor = prediction.get("conf_xy")
        if confidence_tensor is None:
            predicted_confidence = None
        else:
            predicted_confidence = (
                np.asarray(confidence_tensor.cpu().numpy())
                .reshape(len(original_sizes), -1)
            )  # (N, n_kept)

        for local_index, (original_width, original_height) in enumerate(
            original_sizes
        ):
            scale_x = original_width / target_width
            scale_y = original_height / target_height
            frame_index = start + local_index
            for kept_position, canonical_index in enumerate(kept_indices):
                full_predictions[frame_index, canonical_index, 0] = (
                    predicted_xy[local_index, kept_position, 0] * scale_x
                )
                full_predictions[frame_index, canonical_index, 1] = (
                    predicted_xy[local_index, kept_position, 1] * scale_y
                )
                if predicted_confidence is not None:
                    full_confidences[frame_index, canonical_index] = (
                        predicted_confidence[local_index, kept_position]
                    )
    return full_predictions, full_confidences


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_errors(
    ground_truth: np.ndarray, predictions: np.ndarray, scoreable: np.ndarray
) -> np.ndarray:
    """Per-(frame, keypoint) Euclidean error, NaN where not scoreable."""
    error = np.full(ground_truth.shape[:2], np.nan, dtype=float)
    difference = predictions - ground_truth
    distance = np.sqrt((difference**2).sum(axis=-1))
    error[scoreable] = distance[scoreable]
    return error


def summarise(error: np.ndarray, pck_thresholds: list[float]) -> dict:
    """Overall median/mean error and PCK over all scoreable keypoints."""
    flat = error[~np.isnan(error)]
    summary = {
        "n_scored": int(flat.size),
        "median_error_px": float(np.median(flat)) if flat.size else float("nan"),
        "mean_error_px": float(np.mean(flat)) if flat.size else float("nan"),
    }
    for threshold in pck_thresholds:
        key = f"pck@{threshold:g}px"
        summary[key] = (
            float(np.mean(flat <= threshold)) if flat.size else float("nan")
        )
    return summary


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def write_comparison_csv(
    output_dir: Path,
    rows: list[dict],
    pck_thresholds: list[float],
    rank_by: str,
) -> None:
    fieldnames = (
        ["rank", "label", "checkpoint", "n_predicted_keypoints", "n_scored"]
        + ["median_error_px", "mean_error_px", "mean_confidence"]
        + [f"pck@{threshold:g}px" for threshold in pck_thresholds]
    )
    with open(output_dir / "comparison.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    logger.info("Wrote %s", output_dir / "comparison.csv")


def write_per_keypoint_csv(
    output_dir: Path,
    labels: list[str],
    keypoint_names: list[str],
    per_keypoint_median: np.ndarray,
) -> None:
    with open(output_dir / "per_keypoint_median_error.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label"] + keypoint_names)
        for label, medians in zip(labels, per_keypoint_median):
            writer.writerow(
                [label] + [f"{value:.2f}" if not math.isnan(value) else "" for value in medians]
            )
    logger.info("Wrote %s", output_dir / "per_keypoint_median_error.csv")


def plot_ranking(
    output_dir: Path, rows: list[dict], rank_by: str, higher_is_better: bool
) -> None:
    labels = [row["label"] for row in rows]
    values = [row[rank_by] for row in rows]
    figure, axes = plt.subplots(figsize=(max(6, len(rows) * 0.5), 6))
    positions = np.arange(len(rows))
    axes.bar(positions, values, color="#1a8daf")
    axes.set_xticks(positions)
    axes.set_xticklabels(labels, rotation=90, fontsize=7)
    axes.set_ylabel(rank_by)
    direction = "higher is better" if higher_is_better else "lower is better"
    axes.set_title(f"Checkpoint ranking by {rank_by}  ({direction})")
    figure.tight_layout()
    figure.savefig(output_dir / "ranking.png", dpi=120)
    plt.close(figure)
    logger.info("Wrote %s", output_dir / "ranking.png")


def render_worst_frames_montage(
    output_path: Path,
    label: str,
    frames_rgb: list[np.ndarray],
    frame_names: list[str],
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    scoreable: np.ndarray,
    error: np.ndarray,
    num_worst: int,
) -> None:
    """Grid of the frames with the highest mean error for one checkpoint."""
    per_frame_mean = np.nanmean(np.where(scoreable, error, np.nan), axis=1)
    order = np.argsort(-np.nan_to_num(per_frame_mean, nan=-1.0))
    chosen = [index for index in order if not math.isnan(per_frame_mean[index])][
        :num_worst
    ]
    if not chosen:
        return

    columns = min(3, len(chosen))
    rows = math.ceil(len(chosen) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(columns * 4.0, rows * 4.3), squeeze=False
    )
    for cell_index in range(rows * columns):
        row, column = divmod(cell_index, columns)
        axis = axes[row][column]
        axis.set_xticks([])
        axis.set_yticks([])
        if cell_index >= len(chosen):
            axis.axis("off")
            continue
        frame_index = chosen[cell_index]
        frame = frames_rgb[frame_index]
        axis.imshow(frame)
        visible_mask = scoreable[frame_index]
        for keypoint_index in np.where(visible_mask)[0]:
            axis.plot(
                [
                    ground_truth[frame_index, keypoint_index, 0],
                    predictions[frame_index, keypoint_index, 0],
                ],
                [
                    ground_truth[frame_index, keypoint_index, 1],
                    predictions[frame_index, keypoint_index, 1],
                ],
                color=LINK_COLOR,
                linewidth=0.8,
                zorder=2,
            )
        axis.scatter(
            ground_truth[frame_index, visible_mask, 0],
            ground_truth[frame_index, visible_mask, 1],
            s=16, c=GROUND_TRUTH_COLOR, edgecolors="black", linewidths=0.4, zorder=3,
        )
        axis.scatter(
            predictions[frame_index, visible_mask, 0],
            predictions[frame_index, visible_mask, 1],
            s=16, c=PREDICTION_COLOR, edgecolors="black", linewidths=0.4, zorder=3,
        )
        axis.set_title(
            f"{frame_names[frame_index]}\nmean error {per_frame_mean[frame_index]:.1f}px",
            fontsize=8,
        )
        axis.set_xlim(0, frame.shape[1])
        axis.set_ylim(frame.shape[0], 0)
    figure.suptitle(f"{label}  -- worst frames (GT lime, pred red)", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output_path, dpi=110)
    plt.close(figure)
    logger.info("Wrote %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "checkpoints",
        nargs="+",
        help="Checkpoint paths or globs, e.g. '.../*/checkpoints/epoch*_step*.model.pth'.",
    )
    parser.add_argument("--labels", type=Path, required=True, help="Labeller .npz/.json.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Override the image directory stored in the label file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--pck-thresholds",
        type=float,
        nargs="+",
        default=[10.0, 20.0, 40.0],
        help="PCK thresholds in full-resolution pixels.",
    )
    parser.add_argument(
        "--rank-by",
        type=str,
        default="median_error_px",
        help="Metric column to rank checkpoints by (e.g. median_error_px, "
        "mean_error_px, 'pck@20px').",
    )
    parser.add_argument(
        "--restrict-to-common",
        action="store_true",
        help="Score every checkpoint only on the keypoints predicted by ALL "
        "checkpoints, for a fair comparison when excluded sets differ.",
    )
    parser.add_argument(
        "--montage-top-k",
        type=int,
        default=1,
        help="Make worst-frame montages for the top-K ranked checkpoints "
        "(-1 = all).",
    )
    parser.add_argument("--montage-worst-frames", type=int, default=9)
    arguments = parser.parse_args()

    output_dir = arguments.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "montages").mkdir(exist_ok=True)

    labels = load_labels(arguments.labels.expanduser().resolve())

    # Keep only frames that actually have at least one placed keypoint: frames
    # that were sampled but never labelled contribute nothing to scoring and do
    # not need to be present on disk.
    has_any_label = labels["visible"].any(axis=1)
    if not has_any_label.all():
        keep = np.where(has_any_label)[0]
        logger.info(
            "Using %d labelled frames (of %d sampled in the label file).",
            len(keep),
            len(has_any_label),
        )
        labels["frame_names"] = [labels["frame_names"][index] for index in keep]
        labels["coordinates"] = labels["coordinates"][keep]
        labels["visible"] = labels["visible"][keep]

    keypoint_names = labels["keypoint_names"]
    ground_truth = labels["coordinates"]
    visible = labels["visible"]
    total_keypoints = len(keypoint_names)

    image_dir = arguments.image_dir or (
        Path(labels["image_dir"]) if labels["image_dir"] else None
    )
    if image_dir is None:
        raise SystemExit(
            "No image directory: pass --image-dir (the label file did not store one)."
        )
    image_dir = Path(image_dir).expanduser().resolve()
    frames_rgb = load_frames(image_dir, labels["frame_names"])
    logger.info(
        "Loaded %d labelled frames; %d keypoints placed in total.",
        len(frames_rgb),
        int(visible.sum()),
    )

    checkpoints = resolve_checkpoints(arguments.checkpoints)
    if not checkpoints:
        raise SystemExit("No checkpoints resolved from the given paths/globs.")
    logger.info("Evaluating %d checkpoints.", len(checkpoints))

    all_predictions: list[np.ndarray] = []
    all_confidences: list[np.ndarray] = []
    all_labels: list[str] = []
    kept_sets: list[set[int]] = []
    n_predicted: list[int] = []
    skipped = 0
    for position, checkpoint in enumerate(checkpoints, start=1):
        logger.info("[%d/%d] %s", position, len(checkpoints), checkpoint)
        pipeline = None
        try:
            model_dir = _resolve_model_dir(checkpoint)
            excluded = read_excluded_keypoint_indices(model_dir)
            pipeline, image_size = _load_pipeline(
                model_dir, checkpoint, arguments.device
            )
            predictions, confidences = predict_full_keypoints(
                pipeline,
                image_size,
                frames_rgb,
                excluded,
                total_keypoints,
                arguments.batch_size,
            )
        except Exception as error:  # one bad checkpoint must not abort the sweep
            logger.warning("Skipping %s: %s", checkpoint, error)
            skipped += 1
            continue
        finally:
            # Release this checkpoint's model before loading the next, so
            # sweeping many checkpoints does not accumulate GPU memory.
            del pipeline
            if "cuda" in str(arguments.device):
                torch.cuda.empty_cache()
        all_predictions.append(predictions)
        all_confidences.append(confidences)
        all_labels.append(checkpoint_label(checkpoint))
        kept = set(range(total_keypoints)) - set(excluded)
        kept_sets.append(kept)
        n_predicted.append(len(kept))

    if not all_predictions:
        raise SystemExit(
            f"All {len(checkpoints)} checkpoints failed to evaluate "
            f"({skipped} skipped); see warnings above."
        )
    if skipped:
        logger.warning("Skipped %d of %d checkpoints.", skipped, len(checkpoints))

    # Optionally restrict scoring to the keypoints predicted by every checkpoint.
    common_kept_mask = np.ones(total_keypoints, dtype=bool)
    if arguments.restrict_to_common and kept_sets:
        common = set.intersection(*kept_sets)
        common_kept_mask = np.array(
            [index in common for index in range(total_keypoints)]
        )
        logger.info(
            "Restricting scoring to %d keypoints common to all checkpoints.",
            int(common_kept_mask.sum()),
        )

    per_keypoint_median = np.full((len(checkpoints), total_keypoints), np.nan)
    errors_per_checkpoint: list[np.ndarray] = []
    scoreable_per_checkpoint: list[np.ndarray] = []
    rows: list[dict] = []
    for index, predictions in enumerate(all_predictions):
        scoreable = (
            visible
            & ~np.isnan(predictions).any(axis=-1)
            & ~np.isnan(ground_truth).any(axis=-1)
            & common_kept_mask[None, :]
        )
        error = compute_errors(ground_truth, predictions, scoreable)
        errors_per_checkpoint.append(error)
        scoreable_per_checkpoint.append(scoreable)
        for keypoint_index in range(total_keypoints):
            column = error[:, keypoint_index]
            column = column[~np.isnan(column)]
            if column.size:
                per_keypoint_median[index, keypoint_index] = np.median(column)
        summary = summarise(error, arguments.pck_thresholds)
        # Mean model confidence over the keypoints that were scored (NaN when the
        # checkpoint's model has no confidence head, so nothing was captured).
        scored_confidence = all_confidences[index][scoreable]
        scored_confidence = scored_confidence[~np.isnan(scored_confidence)]
        mean_confidence = (
            float(np.mean(scored_confidence)) if scored_confidence.size else float("nan")
        )
        rows.append(
            {
                "label": all_labels[index],
                "checkpoint": str(checkpoints[index]),
                "n_predicted_keypoints": n_predicted[index],
                "mean_confidence": mean_confidence,
                **summary,
            }
        )

    higher_is_better = arguments.rank_by.startswith("pck@")
    rows.sort(
        key=lambda row: (
            float("inf")
            if math.isnan(row.get(arguments.rank_by, float("nan")))
            else row[arguments.rank_by]
        ),
        reverse=higher_is_better,
    )
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    write_comparison_csv(output_dir, rows, arguments.pck_thresholds, arguments.rank_by)
    write_per_keypoint_csv(
        output_dir, all_labels, keypoint_names, per_keypoint_median
    )
    plot_ranking(output_dir, rows, arguments.rank_by, higher_is_better)

    # Worst-frame montages for the top-ranked checkpoints.
    top_k = len(rows) if arguments.montage_top_k < 0 else arguments.montage_top_k
    label_to_index = {label: index for index, label in enumerate(all_labels)}
    for row in rows[:top_k]:
        index = label_to_index[row["label"]]
        safe_label = row["label"].replace("/", "_").replace("|", "__")
        render_worst_frames_montage(
            output_dir / "montages" / f"rank{row['rank']:02d}_{safe_label}_worst.png",
            row["label"],
            frames_rgb,
            labels["frame_names"],
            ground_truth,
            all_predictions[index],
            scoreable_per_checkpoint[index],
            errors_per_checkpoint[index],
            arguments.montage_worst_frames,
        )

    np.savez(
        output_dir / "predictions.npz",
        labels=np.array(all_labels),
        checkpoints=np.array([str(path) for path in checkpoints]),
        frame_names=np.array(labels["frame_names"]),
        keypoint_names=np.array(keypoint_names),
        ground_truth=ground_truth,
        visible=visible,
        predictions=np.stack(all_predictions, axis=0),
        confidences=np.stack(all_confidences, axis=0),
    )
    logger.info("Wrote %s", output_dir / "predictions.npz")

    # Console summary.
    print("\nRanking (best first), by", arguments.rank_by)
    print(f"{'rank':>4}  {'median_px':>9}  {'mean_px':>8}  {'n_scored':>8}  label")
    for row in rows:
        print(
            f"{row['rank']:>4}  {row['median_error_px']:>9.2f}  "
            f"{row['mean_error_px']:>8.2f}  {row['n_scored']:>8}  {row['label']}"
        )
    best = rows[0]
    print(
        f"\nBest by {arguments.rank_by}: {best['label']}  "
        f"(median {best['median_error_px']:.2f}px). "
        f"Check its montage before trusting it -- the label set is small."
    )


if __name__ == "__main__":
    main()
