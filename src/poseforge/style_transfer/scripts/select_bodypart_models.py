"""Pick the best checkpoint of each per-body-part style-transfer model.

Adapts the "score every checkpoint on one held-out set through a single
consistent code path, keep each run's best, rank" selection used for the
contrastive models to the *partial* per-body-part CUT models. Each checkpoint of
each part model is scored on the SAME small set of held-out crops of that part
with two metrics (see :mod:`poseforge.style_transfer.bodypart_selection`):

* **silhouette IoU / Dice** -- how well the stylized crop's recovered dark-field
  silhouette matches the synthetic ground-truth silhouette (content preservation;
  higher is better), and
* **KID** -- Kernel Inception Distance between the stylized crops and real
  domain-B crops taken at the same image location (realism / style match; lower
  is better).

Outputs, under ``--output-dir``:

* ``comparison.csv`` -- every (part, run, epoch) with its metrics.
* ``best_per_run.csv`` -- the winning checkpoint of each run, per part.
* ``<part>_ranking.png`` -- bar charts ranking that part's runs on both metrics.
* ``montages/<part>/<run>_epoch<e>_*.png`` -- for the best checkpoint of each
  run, ``stylized | GT silhouette | recovered silhouette`` and
  ``stylized | matched real-B`` montages, so the numbers can be eyeballed.

Run on the cluster (checkpoints and dataset live under /work). The dark-field
silhouette extractor uses the fixed ``TUNED_SILHOUETTE_DUST_PARAMS`` (validated on
real domain-B frames and per-part crops).
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tyro

from poseforge.style_transfer import (
    get_inference_pipeline,
    parse_hyperparameters_from_checkpoint_path,
)
from poseforge.style_transfer.bodypart_selection import (
    PART_MODEL_SPECS,
    EvalCrop,
    InceptionFeatureExtractor,
    build_eval_crops,
    compute_kid,
    default_bodypart_dust_config,
    recover_silhouette,
    silhouette_scores,
)


@dataclass
class Config:
    """Command-line configuration for per-body-part model selection."""

    # Directory holding the per-part run folders, e.g.
    # <campaign>/checkpoints . Each run folder's name ends with its part key
    # (e.g. ..._legs_tibiatarsus) and nests weights one level down:
    # <run>/<run>/<epoch>_net_G.pth .
    checkpoints_basedir: Path
    # The style-transfer dataset root (holds <split>A/, <split>B/, the per-part
    # mask directories and annotations/<split>A_bodyparts.npz).
    dataset_root: Path
    # Where all outputs are written.
    output_dir: Path

    # Which part models to evaluate (default: all six).
    parts: list[str] = field(
        default_factory=lambda: list(PART_MODEL_SPECS.keys())
    )
    # Held-out split to score on.
    split: str = "test"
    # Number of crops per part (the same set scores every checkpoint of that part).
    num_crops: int = 32
    # Crop side length; must match the model input size (crop_size at training).
    crop_size: int = 256
    # Seed for the crop subset and real-B pairing.
    seed: int = 0

    # Only score every Nth epoch (0 = every available checkpoint).
    epoch_interval: int = 0
    # Keep only runs whose folder name contains this substring (None = no filter).
    # Use it to pin one training batch, e.g. "20261207" for the Dec 7 runs.
    run_name_contains: str | None = None
    # Keep only the most recent N runs per part (0 = all runs). Run folders are
    # named "<timestamp>_cut_bodypart_<part>", so the most recent sort last; set
    # to 1 to score only the latest run of each part. Applied after the
    # run_name_contains filter.
    max_runs_per_part: int = 0
    # Metric that decides each run's best checkpoint and the run ranking:
    # "iou", "dice", "kid", or "combined" (sum of the IoU and KID ranks).
    primary_metric: str = "combined"

    # KID subset size / number of subsets.
    kid_subset_size: int = 25
    kid_num_subsets: int = 100

    # Inference batch size for stylizing crops.
    inference_batch_size: int = 16
    # torch device.
    device: str = "cuda"
    # Optional local Inception-v3 weights (for offline nodes).
    inception_weights: Path | None = None

    # Save one small preview montage per checkpoint (viewer_thumbs/<part>/
    # <part>_epoch<e>.jpg), consumed by build_bodypart_selection_viewer.py to make
    # the interactive Pareto viewer. Nearly free -- the crops are already stylized.
    save_viewer_thumbs: bool = True
    # Examples per preview montage, and the downscaled cell size (px).
    viewer_thumb_examples: int = 6
    viewer_thumb_cell: int = 140


def _find_part_runs(checkpoints_basedir: Path, part: str) -> list[Path]:
    """Run directories whose name marks them as this part's model."""
    return sorted(
        path
        for path in checkpoints_basedir.iterdir()
        if path.is_dir() and path.name.endswith(f"_{part}")
    )


def _find_checkpoints(run_dir: Path) -> dict[int, Path]:
    """Map epoch -> generator checkpoint path for one run (weights nested once)."""
    weights_dir = run_dir / run_dir.name
    if not weights_dir.is_dir():
        weights_dir = run_dir
    checkpoints: dict[int, Path] = {}
    for path in weights_dir.glob("*_net_G.pth"):
        epoch_str = path.stem[: -len("_net_G")]
        if epoch_str.isdigit():
            checkpoints[int(epoch_str)] = path
    return checkpoints


def _select_epochs(epochs: list[int], epoch_interval: int) -> list[int]:
    """Subsample epochs by interval (keeps first and last), or all if interval 0."""
    epochs = sorted(epochs)
    if epoch_interval <= 0 or len(epochs) <= 2:
        return epochs
    selected = {epochs[0], epochs[-1]}
    for epoch in range(epochs[0], epochs[-1] + 1, epoch_interval):
        selected.add(min(epochs, key=lambda e: abs(e - epoch)))
    return sorted(selected)


def _stylize_crops(
    checkpoint_path: Path,
    crops: list[EvalCrop],
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Run one generator over the eval crops; return (N, H, W, 3) uint8 outputs."""
    from PIL import Image

    params = parse_hyperparameters_from_checkpoint_path(checkpoint_path)
    # Crops are already crop_size, so disable the preprocess resize/crop; the
    # pipeline then only tensor-izes and normalizes each tile (like tiled
    # inference does).
    params.setdefault("preprocess_opt", {})
    params["preprocess_opt"]["preprocess"] = ""
    pipeline = get_inference_pipeline(checkpoint_path, params, device=device)

    outputs: list[np.ndarray] = []
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        batch_pil = [Image.fromarray(crop.synthetic_crop) for crop in batch]
        outputs.append(pipeline.infer(batch_pil))
    return np.concatenate(outputs, axis=0)


def _montage(rows: list[list[np.ndarray]], pad: int = 2) -> np.ndarray:
    """Assemble a grid of equally sized RGB tiles."""
    tile_h, tile_w = rows[0][0].shape[:2]
    num_rows, num_cols = len(rows), max(len(r) for r in rows)
    canvas = np.full(
        (num_rows * tile_h + (num_rows + 1) * pad,
         num_cols * tile_w + (num_cols + 1) * pad, 3),
        32, dtype=np.uint8,
    )
    for r, row in enumerate(rows):
        for c, tile in enumerate(row):
            y0 = pad + r * (tile_h + pad)
            x0 = pad + c * (tile_w + pad)
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
    return canvas


def _as_rgb(image: np.ndarray) -> np.ndarray:
    """Promote a 2D mask / grayscale image to 3-channel uint8 for montaging."""
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    if image.ndim == 2:
        return np.stack([image] * 3, axis=-1).astype(np.uint8)
    return image[..., :3].astype(np.uint8)


def _write_best_montages(
    crops: list[EvalCrop],
    stylized: np.ndarray,
    predicted_masks: list[np.ndarray],
    output_dir: Path,
    tag: str,
    max_examples: int = 8,
) -> None:
    """Write silhouette and real-B comparison montages for a checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = min(max_examples, len(crops))

    silhouette_rows = [
        [
            _as_rgb(stylized[i]),
            _as_rgb(crops[i].ground_truth_silhouette),
            _as_rgb(predicted_masks[i]),
        ]
        for i in range(count)
    ]
    from PIL import Image

    Image.fromarray(_montage(silhouette_rows)).save(
        output_dir / f"{tag}_silhouette.png"
    )

    real_rows = [
        [_as_rgb(stylized[i]), _as_rgb(crops[i].real_reference_crop)]
        for i in range(count)
    ]
    Image.fromarray(_montage(real_rows)).save(output_dir / f"{tag}_vs_real.png")


def _write_checkpoint_thumb(
    crops: list[EvalCrop],
    stylized: np.ndarray,
    predicted_masks: list[np.ndarray],
    output_path: Path,
    num_examples: int,
    cell: int,
    jpeg_quality: int = 82,
) -> None:
    """Small per-checkpoint JPEG montage for the interactive viewer.

    Rows are a FIXED set of crops (same stems for every checkpoint of a part, so
    clicking around the Pareto compares identical frames). Columns per row:
    stylized | ground-truth silhouette | recovered silhouette | real-B reference.
    """
    from PIL import Image

    def _cell(image: np.ndarray) -> np.ndarray:
        rgb = _as_rgb(image)
        return np.asarray(
            Image.fromarray(rgb).resize((cell, cell), Image.BILINEAR)
        )

    count = min(num_examples, len(crops))
    rows = [
        [
            _cell(stylized[i]),
            _cell(crops[i].ground_truth_silhouette),
            _cell(predicted_masks[i]),
            _cell(crops[i].real_reference_crop),
        ]
        for i in range(count)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_montage(rows)).save(output_path, quality=jpeg_quality)


def _score_checkpoint(
    crops: list[EvalCrop],
    stylized: np.ndarray,
    dust_config,
    real_features: np.ndarray,
    feature_extractor: InceptionFeatureExtractor,
    kid_subset_size: int,
    kid_num_subsets: int,
) -> tuple[dict[str, float], list[np.ndarray]]:
    """Silhouette IoU/Dice (mean over crops) and KID for one checkpoint."""
    predicted_masks: list[np.ndarray] = []
    ious: list[float] = []
    dices: list[float] = []
    for crop, stylized_crop in zip(crops, stylized):
        predicted = recover_silhouette(stylized_crop, dust_config)
        predicted_masks.append(predicted)
        scores = silhouette_scores(predicted, crop.ground_truth_silhouette)
        ious.append(scores["iou"])
        dices.append(scores["dice"])

    fake_features = feature_extractor.extract(stylized)
    kid = compute_kid(
        real_features,
        fake_features,
        subset_size=kid_subset_size,
        num_subsets=kid_num_subsets,
    )
    metrics = {
        "iou": float(np.mean(ious)),
        "dice": float(np.mean(dices)),
        "kid_mean": kid["kid_mean"],
        "kid_std": kid["kid_std"],
    }
    return metrics, predicted_masks


def _rank_runs(
    rows: list[dict], primary_metric: str
) -> list[dict]:
    """Keep each run's best checkpoint and order the runs by the primary metric.

    "iou"/"dice": higher is better. "kid": lower is better. "combined": the sum
    of the IoU rank (desc) and KID rank (asc), lower total is better.
    """
    by_run: dict[str, list[dict]] = {}
    for row in rows:
        by_run.setdefault(row["run"], []).append(row)

    def best_key(row: dict) -> float:
        if primary_metric == "kid":
            return row["kid_mean"]
        if primary_metric in ("iou", "dice"):
            return -row[primary_metric]
        # combined: rank within this run by iou (desc) and kid (asc).
        return 0.0

    best_rows: list[dict] = []
    for run, run_rows in by_run.items():
        if primary_metric == "combined":
            iou_order = sorted(run_rows, key=lambda r: -r["iou"])
            kid_order = sorted(run_rows, key=lambda r: r["kid_mean"])
            iou_rank = {id(r): i for i, r in enumerate(iou_order)}
            kid_rank = {id(r): i for i, r in enumerate(kid_order)}
            best = min(run_rows, key=lambda r: iou_rank[id(r)] + kid_rank[id(r)])
        else:
            best = min(run_rows, key=best_key)
        best_rows.append(best)

    if primary_metric == "kid":
        return sorted(best_rows, key=lambda r: r["kid_mean"])
    if primary_metric in ("iou", "dice"):
        return sorted(best_rows, key=lambda r: -r[primary_metric])
    # combined across runs: sum of IoU rank (desc) and KID rank (asc).
    iou_order = sorted(best_rows, key=lambda r: -r["iou"])
    kid_order = sorted(best_rows, key=lambda r: r["kid_mean"])
    iou_rank = {id(r): i for i, r in enumerate(iou_order)}
    kid_rank = {id(r): i for i, r in enumerate(kid_order)}
    return sorted(best_rows, key=lambda r: iou_rank[id(r)] + kid_rank[id(r)])


def _write_ranking_chart(
    part: str, best_rows: list[dict], output_path: Path
) -> None:
    """Bar charts of IoU and KID for each run's best checkpoint."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r['run']}\n(e{r['epoch']})" for r in best_rows]
    ious = [r["iou"] for r in best_rows]
    kids = [r["kid_mean"] for r in best_rows]

    fig, (ax_iou, ax_kid) = plt.subplots(2, 1, figsize=(max(6, len(labels) * 1.2), 8))
    ax_iou.bar(range(len(labels)), ious, color="#4C78A8")
    ax_iou.set_ylabel("silhouette IoU (higher better)")
    ax_iou.set_title(f"{part}: best checkpoint per run")
    ax_iou.set_xticks(range(len(labels)))
    ax_iou.set_xticklabels([])

    ax_kid.bar(range(len(labels)), kids, color="#E45756")
    ax_kid.set_ylabel("KID (lower better)")
    ax_kid.set_xticks(range(len(labels)))
    ax_kid.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main(config: Config) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    feature_extractor = InceptionFeatureExtractor(
        device=config.device, weights_path=config.inception_weights
    )

    all_rows: list[dict] = []
    best_rows_all: list[dict] = []

    for part in config.parts:
        if part not in PART_MODEL_SPECS:
            logging.warning("Unknown part %r; skipping.", part)
            continue
        runs = _find_part_runs(config.checkpoints_basedir, part)
        if config.run_name_contains:
            runs = [run for run in runs if config.run_name_contains in run.name]
        if not runs:
            logging.warning("No runs found for part %r; skipping.", part)
            continue
        if config.max_runs_per_part > 0 and len(runs) > config.max_runs_per_part:
            runs = runs[-config.max_runs_per_part:]  # most recent (timestamp-sorted)

        print(f"\n=== {part}: {len(runs)} run(s) ===")
        crops = build_eval_crops(
            dataset_root=config.dataset_root,
            split=config.split,
            part_key=part,
            num_crops=config.num_crops,
            crop_size=config.crop_size,
            seed=config.seed,
        )
        if not crops:
            logging.warning("No eval crops for part %r; skipping.", part)
            continue
        print(f"  built {len(crops)} eval crops")

        dust_config = default_bodypart_dust_config()
        # Real reference features are the same for every checkpoint of this part.
        real_crops = np.stack([crop.real_reference_crop for crop in crops], axis=0)
        real_features = feature_extractor.extract(real_crops)

        part_rows: list[dict] = []
        for run_dir in runs:
            checkpoints = _find_checkpoints(run_dir)
            if not checkpoints:
                logging.warning("No checkpoints in run %s; skipping.", run_dir.name)
                continue
            epochs = _select_epochs(list(checkpoints), config.epoch_interval)
            print(f"  {run_dir.name}: scoring {len(epochs)} checkpoint(s)")
            for epoch in epochs:
                checkpoint_path = checkpoints[epoch]
                stylized = _stylize_crops(
                    checkpoint_path, crops, config.inference_batch_size, config.device
                )
                metrics, predicted_masks = _score_checkpoint(
                    crops,
                    stylized,
                    dust_config,
                    real_features,
                    feature_extractor,
                    config.kid_subset_size,
                    config.kid_num_subsets,
                )
                row = {
                    "part": part,
                    "run": run_dir.name,
                    "epoch": epoch,
                    "checkpoint_path": str(checkpoint_path),
                    **metrics,
                }
                part_rows.append(row)
                all_rows.append(row)
                if config.save_viewer_thumbs:
                    _write_checkpoint_thumb(
                        crops,
                        stylized,
                        predicted_masks,
                        config.output_dir / "viewer_thumbs" / part
                        / f"{part}_epoch{epoch:03d}.jpg",
                        config.viewer_thumb_examples,
                        config.viewer_thumb_cell,
                    )
                # Keep the per-checkpoint masks only transiently for the best
                # montage; store on the row for the winner pass below.
                row["_stylized"] = stylized
                row["_predicted_masks"] = predicted_masks
                row["_crops"] = crops

        if not part_rows:
            continue
        best_rows = _rank_runs(part_rows, config.primary_metric)
        best_rows_all.extend(best_rows)

        _write_ranking_chart(
            part, best_rows, config.output_dir / f"{part}_ranking.png"
        )
        for rank, row in enumerate(best_rows, start=1):
            tag = f"rank{rank:02d}_{row['run']}_epoch{row['epoch']:03d}"
            _write_best_montages(
                row["_crops"],
                row["_stylized"],
                row["_predicted_masks"],
                config.output_dir / "montages" / part,
                tag,
            )

        # Free the transient per-checkpoint arrays now the montages are written;
        # only the lightweight metric fields are needed for the CSVs.
        for row in part_rows:
            row.pop("_stylized", None)
            row.pop("_predicted_masks", None)
            row.pop("_crops", None)

    # Drop the transient heavy fields before writing CSVs.
    csv_fields = ["part", "run", "epoch", "iou", "dice", "kid_mean", "kid_std",
                  "checkpoint_path"]
    _write_csv(config.output_dir / "comparison.csv", all_rows, csv_fields)
    _write_csv(config.output_dir / "best_per_run.csv", best_rows_all, csv_fields)
    print(f"\nWrote results to {config.output_dir}")


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Config))
