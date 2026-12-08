#!/usr/bin/env python3
"""Run a trained keypoints3d model over a set of atomic batches and surface the
frames whose predictions disagree most strongly with the stored labels.

The purpose of this script is NOT to measure model accuracy for its own sake.
It is a label-quality and overfitting diagnostic. A frame where the model
predicts a keypoint confidently and far from the label is one of two things:

  1. A genuinely hard frame (occlusion, motion blur), where the model is
     guessing and its confidence is low; or
  2. A frame whose label is wrong / inconsistent, where the model has learned
     the correct visual location from the rest of the dataset and is
     "corrected away" from a bad label. These show up as HIGH prediction
     confidence together with LARGE pixel error.

Category 2 is exactly what we want to find when we suspect that label noise is
holding training back. Sorting frames by error and, within that, by model
confidence, puts the most likely bad labels at the top.

For every (atomic batch, style-transfer variant, frame) the script computes,
per keypoint:
  - the Euclidean x-y error in input-image pixels between prediction and label;
  - the absolute depth error in millimetres;
  - whether the label is out of bounds (x-y outside the image, or depth outside
    the model's depth bin range). Out-of-bounds labels are dropped by the
    training loss (`oob_treatment="drop"` drops the WHOLE frame if ANY keypoint
    is out of bounds), so quantifying them tells us how much data the training
    objective silently ignores.

Outputs (written under --output-dir):
  - per_frame_errors.csv        : one row per (batch, variant, frame) with
                                  summary error statistics.
  - per_keypoint_summary.csv    : median / mean / 90th-percentile pixel and
                                  depth error for each keypoint, across all
                                  frames. Identifies systematically bad
                                  keypoints (a specific leg tip or antenna
                                  whose label is often wrong).
  - oob_report.txt              : how many frames / keypoints have out-of-bounds
                                  labels, broken down by x-y vs depth.
  - error_histogram.png         : distribution of per-frame mean pixel error.
  - worst_frames/               : overlay PNGs for the worst frames (label in
                                  green, prediction in red, a yellow line to the
                                  single worst keypoint, which is named).
  - worst_frames_montage.png    : a grid of the worst overlays for a quick look.

Usage (see diagnose_labels_job.run for the cluster version):

    python diagnose_label_errors.py \
        --model-dir   /path/to/output_20261125_b200_tiled \
        --data-dirs   /path/atomic_batches/BO_Gal4_fly1_trial001 ... \
        --output-dir  /path/to/label_diagnostics \
        --top-k 60
"""
from __future__ import annotations

import argparse
import heapq
import logging
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from poseforge.pose.data.synthetic import AtomicBatchDataset
from poseforge.pose.keypoints3d import Pose2p5DModel, Pose2p5DPipeline
from poseforge.pose.keypoints3d import config as keypoints3d_config


# The 32 canonical keypoint names, 6 legs x 5 links + 2 pedicels. This is
# duplicated verbatim from poseforge.neuromechfly.constants.keypoint_segments_canonical
# ON PURPOSE: importing that module pulls in `flygym` (and transitively
# `mediapy`), which fails to import under some cluster environments and is not
# needed here. The ordering must stay identical to the canonical list, because
# it labels the model's prediction channels.
_LEG_KEYPOINT_LINKS = ["ThC", "CTr", "FTi", "TiTa", "Claw"]
_LEGS = [f"{side}{position}" for side in "LR" for position in "FMH"]
keypoint_segments_canonical = [
    f"{leg}{link}" for leg in _LEGS for link in _LEG_KEYPOINT_LINKS
] + ["LPedicel", "RPedicel"]


# --------------------------------------------------------------------------- #
# Model / config loading (mirrors run_atomic_batch_inference.py)
# --------------------------------------------------------------------------- #
def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    with path.open("r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file {path}")
    return data


def _find_unique_file(
    base_dir: Path, patterns: tuple[str, ...], description: str
) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(base_dir.rglob(pattern))
    unique_matches = sorted(set(matches))
    if len(unique_matches) == 0:
        raise FileNotFoundError(
            f"Could not find {description} under {base_dir}. "
            f"Looked for: {list(patterns)}"
        )
    if len(unique_matches) > 1:
        raise ValueError(
            f"Multiple {description} files found under {base_dir}: "
            f"{[str(path) for path in unique_matches]}. Pass an explicit override."
        )
    return unique_matches[0]


def _resolve_model_artifacts(
    model_dir: Path,
    architecture_config_path: Path | None,
    data_config_path: Path | None,
    checkpoint_path: Path | None,
) -> tuple[Path, Path, dict[str, Any]]:
    model_dir = Path(model_dir)

    if architecture_config_path is None:
        architecture_config_path = _find_unique_file(
            model_dir,
            ("configs/model_architecture_config.yaml", "model_architecture_config.yaml"),
            "model architecture config",
        )
    architecture_config = _load_yaml_dict(architecture_config_path)

    if data_config_path is None:
        try:
            data_config_path = _find_unique_file(
                model_dir, ("configs/data_config.yaml", "data_config.yaml"), "data config"
            )
        except FileNotFoundError:
            data_config_path = None
    data_config: dict[str, Any] = {}
    if data_config_path is not None:
        data_config = _load_yaml_dict(data_config_path)

    if checkpoint_path is None:
        checkpoint_path = _find_unique_file(
            model_dir, ("*.model.pth", "checkpoints/*.model.pth"), "model checkpoint"
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")

    return architecture_config_path, checkpoint_path, {**architecture_config, **data_config}


def _build_model_and_pipeline(
    architecture_config_path: Path, checkpoint_path: Path, device: str
) -> tuple[Pose2p5DModel, Pose2p5DPipeline, list[str], list[int]]:
    architecture_config = keypoints3d_config.ModelArchitectureConfig.load(
        architecture_config_path
    )
    if architecture_config.n_keypoints != len(keypoint_segments_canonical):
        raise ValueError(
            f"Model expects {architecture_config.n_keypoints} keypoints, but canonical "
            f"list contains {len(keypoint_segments_canonical)}."
        )
    model = Pose2p5DModel.create_architecture_from_config(architecture_config)
    model.load_weights_from_config(
        keypoints3d_config.ModelWeightsConfig(model_weights=checkpoint_path)
    )
    pipeline = Pose2p5DPipeline(model, device=device, use_float16=True)
    included_indices = list(model.included_keypoint_indices)
    keypoint_names = [keypoint_segments_canonical[i] for i in included_indices]
    return model, pipeline, keypoint_names, included_indices


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def _chunked_inference(
    pipeline: Pose2p5DPipeline, flat_frames: torch.Tensor, chunk_size: int
) -> dict[str, np.ndarray]:
    """Run inference in fixed-size chunks and concatenate the results.

    A full atomic batch can be n_variants * n_samples frames (e.g. 8 * 32 =
    256) at 912x912. Pushing them all through the decoder in one forward pass
    produces multi-gigabyte feature maps and can exhaust GPU (or CPU) memory,
    so we split the forward pass into chunks. Only the fields this diagnostic
    needs are kept, as numpy arrays.
    """
    keys = ("pred_xy", "conf_xy", "pred_depth")
    collected: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    n_total = flat_frames.shape[0]
    for start in range(0, n_total, chunk_size):
        chunk = flat_frames[start : start + chunk_size]
        pred_dict = pipeline.inference(chunk)
        for key in keys:
            collected[key].append(pred_dict[key].float().cpu().numpy())
    return {key: np.concatenate(collected[key], axis=0) for key in keys}


def _frame_to_rgb_uint8(frame_chw: np.ndarray) -> np.ndarray:
    """(C, H, W) uint8 or float -> (H, W, 3) uint8."""
    if frame_chw.shape[0] == 1:
        frame_chw = np.repeat(frame_chw, 3, axis=0)
    if frame_chw.dtype == np.uint8:
        rgb = frame_chw
    else:
        rgb = (np.clip(frame_chw, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.transpose(rgb, (1, 2, 0))


def _render_overlay(
    axis: plt.Axes,
    frame_rgb: np.ndarray,
    label_xy: np.ndarray,
    pred_xy: np.ndarray,
    keypoint_names: list[str],
    worst_keypoint_index: int,
    title: str,
) -> None:
    axis.imshow(frame_rgb, interpolation="nearest")
    axis.scatter(
        label_xy[:, 0], label_xy[:, 1], c="lime", s=35, marker="o",
        edgecolors="darkgreen", linewidths=1.0, label="label", zorder=2,
    )
    axis.scatter(
        pred_xy[:, 0], pred_xy[:, 1], c="red", s=35, marker="x",
        linewidths=1.5, label="prediction", zorder=3,
    )
    worst_label = label_xy[worst_keypoint_index]
    worst_pred = pred_xy[worst_keypoint_index]
    axis.plot(
        [worst_label[0], worst_pred[0]], [worst_label[1], worst_pred[1]],
        color="yellow", linewidth=1.5, zorder=4,
    )
    axis.annotate(
        keypoint_names[worst_keypoint_index],
        xy=(worst_label[0], worst_label[1]),
        color="yellow", fontsize=8, zorder=5,
    )
    axis.set_title(title, fontsize=8)
    axis.axis("off")


# --------------------------------------------------------------------------- #
# Main diagnostic
# --------------------------------------------------------------------------- #
def diagnose(
    model_dir: Path,
    data_dirs: list[Path],
    output_dir: Path,
    *,
    architecture_config_path: Path | None = None,
    data_config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    atomic_batch_n_variants: int | None = None,
    input_image_size: tuple[int, int] | None = None,
    top_k: int = 60,
    inference_batch_size: int = 16,
    device: str = "cuda",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    worst_frames_dir = output_dir / "worst_frames"
    worst_frames_dir.mkdir(parents=True, exist_ok=True)

    architecture_config_path, checkpoint_path, model_config = _resolve_model_artifacts(
        model_dir, architecture_config_path, data_config_path, checkpoint_path
    )
    if atomic_batch_n_variants is None:
        atomic_batch_n_variants = int(model_config.get("atomic_batch_n_variants", 2))
    if input_image_size is None:
        input_image_size = tuple(int(x) for x in model_config["input_image_size"])

    model, pipeline, keypoint_names, _ = _build_model_and_pipeline(
        architecture_config_path, checkpoint_path, device
    )
    included_indices_tensor = model.included_keypoint_indices_t.cpu()
    n_keypoints = len(keypoint_names)
    depth_min = float(model.depth_min)
    depth_max = float(model.depth_max)
    image_height, image_width = input_image_size
    logging.info(f"Model predicts {n_keypoints} keypoints: {keypoint_names}")
    logging.info(f"Depth bin range: [{depth_min}, {depth_max}] mm")

    dataset = AtomicBatchDataset(
        data_dirs=[Path(p) for p in data_dirs],
        n_variants=atomic_batch_n_variants,
        image_size=input_image_size,
        n_channels=3,
        load_dof_angles=False,
        load_keypoint_positions=True,
        load_body_segment_maps=False,
    )
    logging.info(f"Found {len(dataset)} atomic batches across {len(data_dirs)} dirs")

    # Per-frame summary rows and per-keypoint accumulators.
    frame_rows: list[dict[str, Any]] = []
    per_keypoint_pixel_errors: list[list[float]] = [[] for _ in range(n_keypoints)]
    per_keypoint_depth_errors: list[list[float]] = [[] for _ in range(n_keypoints)]
    # Bounded min-heaps of the worst frames by (score, tie_breaker, payload).
    worst_by_max: list[tuple[float, int, dict[str, Any]]] = []
    worst_by_mean: list[tuple[float, int, dict[str, Any]]] = []
    tie_breaker = 0

    total_frames = 0
    total_xy_oob_keypoints = 0
    total_depth_oob_keypoints = 0
    total_frames_with_any_xy_oob = 0
    total_frames_with_any_depth_oob = 0
    total_frames_dropped_by_training = 0  # any keypoint OOB -> whole frame dropped

    for batch_index in range(len(dataset)):
        mp4_path, _ = dataset.atomic_batches[batch_index]
        batch_name = mp4_path.name.removesuffix("_frames.mp4")
        try:
            frames, sim_data = dataset[batch_index]
        except Exception as exception:  # unreadable atomic batch
            logging.warning(f"Skipping unreadable batch {batch_name}: {exception}")
            continue

        n_variants, n_frames, n_channels, height, width = frames.shape
        flat_frames = frames.reshape(n_variants * n_frames, n_channels, height, width)
        pred_dict = _chunked_inference(pipeline, flat_frames, inference_batch_size)

        pred_xy = pred_dict["pred_xy"].reshape(n_variants, n_frames, n_keypoints, 2)
        conf_xy = pred_dict["conf_xy"].reshape(n_variants, n_frames, n_keypoints)
        pred_depth = pred_dict["pred_depth"].reshape(n_variants, n_frames, n_keypoints)

        # Labels: (n_frames, 32, 3) -> slice to predicted keypoints -> (n_frames, K, 3)
        keypoint_pos = sim_data["keypoint_pos"]  # torch tensor, full canonical set
        keypoint_pos = keypoint_pos.index_select(1, included_indices_tensor).numpy()
        label_xy = keypoint_pos[:, :, :2]  # (n_frames, K, 2)
        label_depth = keypoint_pos[:, :, 2]  # (n_frames, K)

        # Out-of-bounds label masks (per frame, per keypoint).
        xy_oob = (
            (label_xy[:, :, 0] < 0)
            | (label_xy[:, :, 0] >= width)
            | (label_xy[:, :, 1] < 0)
            | (label_xy[:, :, 1] >= height)
        )  # (n_frames, K)
        depth_oob = (label_depth < depth_min) | (label_depth > depth_max)  # (n_frames, K)

        for frame_index in range(n_frames):
            frame_xy_oob = xy_oob[frame_index]
            frame_depth_oob = depth_oob[frame_index]
            total_xy_oob_keypoints += int(frame_xy_oob.sum())
            total_depth_oob_keypoints += int(frame_depth_oob.sum())
            any_xy_oob = bool(frame_xy_oob.any())
            any_depth_oob = bool(frame_depth_oob.any())
            total_frames_with_any_xy_oob += int(any_xy_oob)
            total_frames_with_any_depth_oob += int(any_depth_oob)
            total_frames_dropped_by_training += int(any_xy_oob or any_depth_oob)

            # In-bounds keypoints are the ones whose error is meaningful.
            valid = ~(frame_xy_oob | frame_depth_oob)

            for variant_index in range(n_variants):
                total_frames += 1
                this_pred_xy = pred_xy[variant_index, frame_index]  # (K, 2)
                this_label_xy = label_xy[frame_index]  # (K, 2)
                this_conf = conf_xy[variant_index, frame_index]  # (K,)
                this_pred_depth = pred_depth[variant_index, frame_index]  # (K,)
                this_label_depth = label_depth[frame_index]  # (K,)

                pixel_error = np.linalg.norm(this_pred_xy - this_label_xy, axis=1)  # (K,)
                depth_error = np.abs(this_pred_depth - this_label_depth)  # (K,)

                # Accumulate per-keypoint stats over in-bounds keypoints only.
                for keypoint_index in range(n_keypoints):
                    if valid[keypoint_index]:
                        per_keypoint_pixel_errors[keypoint_index].append(
                            float(pixel_error[keypoint_index])
                        )
                        per_keypoint_depth_errors[keypoint_index].append(
                            float(depth_error[keypoint_index])
                        )

                if valid.any():
                    valid_pixel_error = pixel_error[valid]
                    mean_pixel_error = float(valid_pixel_error.mean())
                    # Worst keypoint among the valid ones (index into full K).
                    valid_indices = np.nonzero(valid)[0]
                    worst_local = int(np.argmax(pixel_error[valid]))
                    worst_keypoint_index = int(valid_indices[worst_local])
                    max_pixel_error = float(pixel_error[worst_keypoint_index])
                    mean_depth_error = float(depth_error[valid].mean())
                    worst_keypoint_confidence = float(this_conf[worst_keypoint_index])
                else:
                    # Whole frame is out of bounds; training ignores it entirely.
                    mean_pixel_error = float("nan")
                    max_pixel_error = float("nan")
                    worst_keypoint_index = -1
                    mean_depth_error = float("nan")
                    worst_keypoint_confidence = float("nan")

                frame_rows.append(
                    {
                        "batch_name": batch_name,
                        "batch_index": batch_index,
                        "variant": variant_index,
                        "frame": frame_index,
                        "mean_pixel_error": mean_pixel_error,
                        "max_pixel_error": max_pixel_error,
                        "worst_keypoint": (
                            keypoint_names[worst_keypoint_index]
                            if worst_keypoint_index >= 0 else "ALL_OOB"
                        ),
                        "worst_keypoint_confidence": worst_keypoint_confidence,
                        "mean_depth_error_mm": mean_depth_error,
                        "n_valid_keypoints": int(valid.sum()),
                        "n_xy_oob_keypoints": int(frame_xy_oob.sum()),
                        "n_depth_oob_keypoints": int(frame_depth_oob.sum()),
                    }
                )

                if worst_keypoint_index < 0:
                    continue
                payload = {
                    "batch_index": batch_index,
                    "batch_name": batch_name,
                    "variant": variant_index,
                    "frame": frame_index,
                    "worst_keypoint_index": worst_keypoint_index,
                    "max_pixel_error": max_pixel_error,
                    "mean_pixel_error": mean_pixel_error,
                    "worst_keypoint_confidence": worst_keypoint_confidence,
                }
                tie_breaker += 1
                for heap, score in (
                    (worst_by_max, max_pixel_error),
                    (worst_by_mean, mean_pixel_error),
                ):
                    if len(heap) < top_k:
                        heapq.heappush(heap, (score, tie_breaker, payload))
                    elif score > heap[0][0]:
                        heapq.heapreplace(heap, (score, tie_breaker, payload))

        if batch_index % 20 == 0:
            logging.info(f"Processed {batch_index + 1}/{len(dataset)} atomic batches")

    if total_frames == 0:
        raise RuntimeError("No frames were processed; check data dirs and variant count.")

    _write_outputs(
        output_dir=output_dir,
        worst_frames_dir=worst_frames_dir,
        dataset=dataset,
        pipeline=pipeline,
        model=model,
        included_indices_tensor=included_indices_tensor,
        keypoint_names=keypoint_names,
        n_keypoints=n_keypoints,
        atomic_batch_n_variants=atomic_batch_n_variants,
        input_image_size=input_image_size,
        inference_batch_size=inference_batch_size,
        frame_rows=frame_rows,
        per_keypoint_pixel_errors=per_keypoint_pixel_errors,
        per_keypoint_depth_errors=per_keypoint_depth_errors,
        worst_by_max=worst_by_max,
        worst_by_mean=worst_by_mean,
        depth_min=depth_min,
        depth_max=depth_max,
        totals={
            "total_frames": total_frames,
            "total_xy_oob_keypoints": total_xy_oob_keypoints,
            "total_depth_oob_keypoints": total_depth_oob_keypoints,
            "total_frames_with_any_xy_oob": total_frames_with_any_xy_oob,
            "total_frames_with_any_depth_oob": total_frames_with_any_depth_oob,
            "total_frames_dropped_by_training": total_frames_dropped_by_training,
        },
    )
    logging.info(f"Done. Diagnostics written to {output_dir}")


def _write_outputs(
    *,
    output_dir: Path,
    worst_frames_dir: Path,
    dataset: AtomicBatchDataset,
    pipeline: Pose2p5DPipeline,
    model: Pose2p5DModel,
    included_indices_tensor: torch.Tensor,
    keypoint_names: list[str],
    n_keypoints: int,
    atomic_batch_n_variants: int,
    input_image_size: tuple[int, int],
    inference_batch_size: int,
    frame_rows: list[dict[str, Any]],
    per_keypoint_pixel_errors: list[list[float]],
    per_keypoint_depth_errors: list[list[float]],
    worst_by_max: list[tuple[float, int, dict[str, Any]]],
    worst_by_mean: list[tuple[float, int, dict[str, Any]]],
    depth_min: float,
    depth_max: float,
    totals: dict[str, int],
) -> None:
    import csv

    # 1) Per-frame CSV, sorted worst-first by max pixel error.
    per_frame_path = output_dir / "per_frame_errors.csv"
    sorted_rows = sorted(
        frame_rows,
        key=lambda r: (np.nan_to_num(r["max_pixel_error"], nan=-1.0)),
        reverse=True,
    )
    with per_frame_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sorted_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sorted_rows)
    logging.info(f"Wrote {per_frame_path}")

    # 2) Per-keypoint summary CSV.
    per_keypoint_path = output_dir / "per_keypoint_summary.csv"
    with per_keypoint_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "keypoint", "n_samples",
                "median_pixel_error", "mean_pixel_error", "p90_pixel_error",
                "median_depth_error_mm", "mean_depth_error_mm", "p90_depth_error_mm",
            ]
        )
        for keypoint_index in range(n_keypoints):
            pixel_errors = np.array(per_keypoint_pixel_errors[keypoint_index])
            depth_errors = np.array(per_keypoint_depth_errors[keypoint_index])
            if pixel_errors.size == 0:
                writer.writerow([keypoint_names[keypoint_index], 0] + ["nan"] * 6)
                continue
            writer.writerow(
                [
                    keypoint_names[keypoint_index],
                    int(pixel_errors.size),
                    f"{np.median(pixel_errors):.3f}",
                    f"{pixel_errors.mean():.3f}",
                    f"{np.percentile(pixel_errors, 90):.3f}",
                    f"{np.median(depth_errors):.4f}",
                    f"{depth_errors.mean():.4f}",
                    f"{np.percentile(depth_errors, 90):.4f}",
                ]
            )
    logging.info(f"Wrote {per_keypoint_path}")

    # 3) Out-of-bounds report.
    oob_path = output_dir / "oob_report.txt"
    total_frames = totals["total_frames"]
    # total_frames counts variants; label-level OOB is per unique sim frame, so
    # report unique-frame counts as (count) and frame-variant counts as (×variants).
    with oob_path.open("w") as f:
        f.write("Out-of-bounds label report\n")
        f.write("==========================\n")
        f.write(f"Depth bin range used by the model: [{depth_min}, {depth_max}] mm\n")
        f.write(f"Image size (H, W): {tuple(input_image_size)}\n\n")
        f.write(f"Total (frame x variant) samples evaluated: {total_frames}\n\n")
        f.write("These labels are DROPPED by the training loss (oob_treatment='drop'\n")
        f.write("drops the entire frame if ANY keypoint is out of bounds):\n\n")
        f.write(
            f"  Unique sim frames with >=1 x-y OOB keypoint:   "
            f"{totals['total_frames_with_any_xy_oob']}\n"
        )
        f.write(
            f"  Unique sim frames with >=1 depth OOB keypoint: "
            f"{totals['total_frames_with_any_depth_oob']}\n"
        )
        f.write(
            f"  Unique sim frames dropped (x-y OR depth OOB):  "
            f"{totals['total_frames_dropped_by_training']}\n\n"
        )
        f.write(f"  Total x-y OOB keypoint instances:   {totals['total_xy_oob_keypoints']}\n")
        f.write(f"  Total depth OOB keypoint instances: {totals['total_depth_oob_keypoints']}\n")
    logging.info(f"Wrote {oob_path}")

    # 4) Histogram of per-frame mean pixel error.
    mean_errors = np.array(
        [r["mean_pixel_error"] for r in frame_rows if np.isfinite(r["mean_pixel_error"])]
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(mean_errors, bins=100, color="steelblue")
    axis.set_xlabel("per-frame mean x-y error (pixels)")
    axis.set_ylabel("number of frames")
    axis.set_title(
        f"Per-frame mean pixel error (median={np.median(mean_errors):.1f} px)"
    )
    axis.axvline(np.median(mean_errors), color="red", linestyle="--", linewidth=1)
    figure.tight_layout()
    figure.savefig(output_dir / "error_histogram.png", dpi=120)
    plt.close(figure)
    logging.info(f"Wrote {output_dir / 'error_histogram.png'}")

    # 5) Overlays for the worst frames (union of worst-by-max and worst-by-mean).
    # The numeric outputs above are the important ones and are already on disk;
    # wrap the (optional) rendering so a plotting failure never discards a long
    # run's results.
    worst_payloads: dict[tuple[int, int, int], dict[str, Any]] = {}
    for heap in (worst_by_max, worst_by_mean):
        for _, _, payload in heap:
            key = (payload["batch_index"], payload["variant"], payload["frame"])
            worst_payloads[key] = payload
    # Sort the union by max pixel error descending for stable, worst-first output.
    worst_sorted = sorted(
        worst_payloads.values(), key=lambda p: p["max_pixel_error"], reverse=True
    )
    logging.info(f"Rendering {len(worst_sorted)} worst-frame overlays")
    try:
        _render_worst_frames(
            worst_sorted=worst_sorted,
            worst_frames_dir=worst_frames_dir,
            output_dir=output_dir,
            dataset=dataset,
            pipeline=pipeline,
            included_indices_tensor=included_indices_tensor,
            keypoint_names=keypoint_names,
            n_keypoints=n_keypoints,
            inference_batch_size=inference_batch_size,
        )
    except Exception as exception:
        logging.warning(
            f"Worst-frame rendering failed ({exception}); the CSV / report / "
            "histogram outputs above are still saved."
        )


def _render_worst_frames(
    *,
    worst_sorted: list[dict[str, Any]],
    worst_frames_dir: Path,
    output_dir: Path,
    dataset: AtomicBatchDataset,
    pipeline: Pose2p5DPipeline,
    included_indices_tensor: torch.Tensor,
    keypoint_names: list[str],
    n_keypoints: int,
    inference_batch_size: int,
) -> None:
    # Group the worst frames by atomic batch so each batch is loaded once.
    by_batch: dict[int, list[dict[str, Any]]] = {}
    for payload in worst_sorted:
        by_batch.setdefault(payload["batch_index"], []).append(payload)

    rendered: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, str]] = []
    for batch_index, payloads in by_batch.items():
        try:
            frames, sim_data = dataset[batch_index]
        except Exception as exception:
            logging.warning(f"Could not reload batch {batch_index} for overlay: {exception}")
            continue
        n_variants, n_frames, n_channels, height, width = frames.shape
        flat_frames = frames.reshape(n_variants * n_frames, n_channels, height, width)
        pred_dict = _chunked_inference(pipeline, flat_frames, inference_batch_size)
        pred_xy_all = pred_dict["pred_xy"].reshape(n_variants, n_frames, n_keypoints, 2)
        keypoint_pos = sim_data["keypoint_pos"].index_select(1, included_indices_tensor).numpy()
        label_xy_all = keypoint_pos[:, :, :2]

        for payload in payloads:
            variant_index = payload["variant"]
            frame_index = payload["frame"]
            frame_rgb = _frame_to_rgb_uint8(
                frames[variant_index, frame_index].cpu().numpy()
            )
            label_xy = label_xy_all[frame_index]
            pred_xy = pred_xy_all[variant_index, frame_index]
            worst_keypoint_index = payload["worst_keypoint_index"]
            title = (
                f"{payload['batch_name']} v{variant_index} f{frame_index}  "
                f"max={payload['max_pixel_error']:.0f}px "
                f"({keypoint_names[worst_keypoint_index]}, "
                f"conf={payload['worst_keypoint_confidence']:.2f})"
            )
            figure, axis = plt.subplots(figsize=(6, 6))
            _render_overlay(
                axis, frame_rgb, label_xy, pred_xy, keypoint_names,
                worst_keypoint_index, title,
            )
            axis.legend(loc="upper right", fontsize=7)
            figure.tight_layout()
            out_name = (
                f"err{payload['max_pixel_error']:07.1f}_{payload['batch_name']}"
                f"_v{variant_index}_f{frame_index}.png"
            )
            figure.savefig(worst_frames_dir / out_name, dpi=110)
            plt.close(figure)
            rendered.append(
                (frame_rgb, label_xy, pred_xy, worst_keypoint_index, title)
            )

    # Montage of up to the first 36 worst overlays (already worst-first grouped
    # by batch; re-sort the rendered list by title's max error is non-trivial,
    # so just cap the count — individual PNGs remain fully sorted by filename).
    if rendered:
        n_show = min(36, len(rendered))
        n_cols = 6
        n_rows = int(np.ceil(n_show / n_cols))
        figure, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
        axes = np.atleast_1d(axes).ravel()
        for ax_index in range(len(axes)):
            if ax_index < n_show:
                frame_rgb, label_xy, pred_xy, worst_keypoint_index, title = rendered[ax_index]
                _render_overlay(
                    axes[ax_index], frame_rgb, label_xy, pred_xy, keypoint_names,
                    worst_keypoint_index, title,
                )
            else:
                axes[ax_index].axis("off")
        figure.tight_layout()
        figure.savefig(output_dir / "worst_frames_montage.png", dpi=90)
        plt.close(figure)
        logging.info(f"Wrote {output_dir / 'worst_frames_montage.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--architecture-config", type=Path, default=None)
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--atomic-batch-n-variants", type=int, default=None)
    parser.add_argument(
        "--input-image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=None
    )
    parser.add_argument("--top-k", type=int, default=60)
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=16,
        help="Frames per forward pass. Lower it if inference runs out of memory.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,  # override any root logger config a prior import installed
    )

    input_image_size = (
        (int(args.input_image_size[0]), int(args.input_image_size[1]))
        if args.input_image_size is not None else None
    )

    diagnose(
        model_dir=args.model_dir,
        data_dirs=args.data_dirs,
        output_dir=args.output_dir,
        architecture_config_path=args.architecture_config,
        data_config_path=args.data_config,
        checkpoint_path=args.checkpoint,
        atomic_batch_n_variants=args.atomic_batch_n_variants,
        input_image_size=input_image_size,
        top_k=args.top_k,
        inference_batch_size=args.inference_batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
