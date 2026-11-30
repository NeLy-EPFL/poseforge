"""Per-body-part masks from an existing color-coded segmentation prior.

The multi-prior dataset already ships a domain-A segmentation prior directory
(e.g. ``trainA_segmentation/``) whose PNGs are the color-coded body-part
segmentation frames: each segmentation label is painted with a fixed-seed
palette color (``build_label_palette``, background = black). The painted label
is the geom index in the full world model shifted so background == 0 (simulate.py
builds it from ``all_world_geoms``; MuJoCo background -1 -> label 0), i.e. the
exact same integer as ``postprocessed/segmentation_labels`` -- see
``CANONICAL_SEGMENTATION_LABELS`` in extract_dataset.py. This script inverts that
coloring -- nearest palette color per pixel -> label -> body-part group -- and
writes one binary mask per group, aligned to the images by basename:

    <dataset>/trainA_segmentation/<stem>.png
      -> <dataset>/trainA_head_mask/<stem>.png, trainA_thorax_mask/, ... legs_mask/

Run it per split (trainA_segmentation and testA_segmentation).

NOTE ON ACCURACY: the segmentation prior was decoded from an h264 video, so its
colors are slightly lossy. Interiors are clean; the thinnest structures (leg
tarsi) can lose a few boundary pixels to chroma blur. That is fine for the only
use here -- centering training crops on a body part -- but it is not a
pixel-exact label map. For exact labels use extract_dataset.py
--bodypart-masks-only (reads the simulation h5 directly) instead.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import tyro

from poseforge.neuromechfly.geometry_buffers import build_label_palette
from poseforge.style_transfer.scripts.extract_dataset import BODYPART_ID_GROUPS

# Highest segmentation label across all groups; the palette must have an entry
# for every label 0..max so nearest-color inversion can recover it. The painted
# label IS the segmentation id (no offset): simulate.py colorizes palette[label]
# where label already has background == 0, so inversion yields that same id.
_MAX_LABEL = max(i for ids in BODYPART_ID_GROUPS.values() for i in ids)


@dataclass
class Config:
    """Command-line configuration."""

    # A color-coded segmentation prior directory, e.g.
    # <dataset>/trainA_segmentation . Masks are written to sibling
    # <split>A_<part>_mask directories (split inferred from this name).
    segmentation_dir: Path
    # Number of parallel worker processes.
    num_workers: int = 8
    # Palette seed used when the segmentation video was colorized (simulate.py
    # default is 0).
    palette_seed: int = 0
    # How many image|part-overlay previews to write for a visual check.
    num_preview_overlays: int = 12
    # Reprocess frames whose masks already exist (default: skip).
    overwrite: bool = False


def _split_prefix(segmentation_dir: Path) -> str:
    name = segmentation_dir.name
    suffix = "_segmentation"
    if not name.endswith(suffix):
        raise ValueError(
            f"Expected a '*_segmentation' directory, got {name!r}. Point "
            "--segmentation-dir at e.g. <dataset>/trainA_segmentation."
        )
    return name[: -len(suffix)]


def _labels_from_rgb(seg_rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Nearest-palette-color label per pixel (HxW int), robust to h264 drift."""
    pixels = seg_rgb[..., :3].astype(np.int32)
    best_label = np.zeros(pixels.shape[:2], dtype=np.int32)
    best_dist: np.ndarray | None = None
    for label in range(palette.shape[0]):
        diff = pixels - palette[label].astype(np.int32)
        dist = np.einsum("ijk,ijk->ij", diff, diff)
        if best_dist is None:
            best_dist = dist
        else:
            closer = dist < best_dist
            best_label[closer] = label
            best_dist = np.where(closer, dist, best_dist)
    return best_label


def _part_masks_from_labels(labels: np.ndarray) -> dict[str, np.ndarray]:
    # `labels` are segmentation ids directly (background == 0, not in any group).
    return {
        part: np.isin(labels, part_ids)
        for part, part_ids in BODYPART_ID_GROUPS.items()
    }


def _process_one(
    segmentation_path: Path,
    output_dirs: dict[str, Path],
    palette: np.ndarray,
    overwrite: bool,
) -> tuple[str, int]:
    """Write per-part masks for one segmentation frame. Returns (stem, fg_px)."""
    stem = segmentation_path.stem
    first_out = next(iter(output_dirs.values())) / f"{stem}.png"
    if first_out.is_file() and not overwrite:
        return (stem, -1)
    seg_rgb = imageio.imread(segmentation_path)
    labels = _labels_from_rgb(np.asarray(seg_rgb), palette)
    part_masks = _part_masks_from_labels(labels)
    foreground = 0
    for part, mask in part_masks.items():
        imageio.imwrite(output_dirs[part] / f"{stem}.png", mask.astype(np.uint8) * 255)
        foreground += int(mask.sum())
    return (stem, foreground)


def _write_preview_overlays(
    segmentation_paths: list[Path],
    output_dirs: dict[str, Path],
    num_overlays: int,
    split: str,
) -> None:
    if num_overlays <= 0:
        return
    part_colors = {
        "head": (255, 64, 64),
        "thorax": (64, 192, 255),
        "abdomen": (64, 255, 64),
        "wings": (255, 255, 64),
        "legs": (255, 64, 255),
    }
    preview_dir = output_dirs[next(iter(output_dirs))].parent / f"{split}_part_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    chosen = rng.choice(
        len(segmentation_paths),
        size=min(num_overlays, len(segmentation_paths)),
        replace=False,
    )
    for index in chosen:
        seg_path = segmentation_paths[int(index)]
        stem = seg_path.stem
        base = np.asarray(imageio.imread(seg_path))[..., :3].copy()
        overlay = base.copy()
        for part, out_dir in output_dirs.items():
            mask_path = out_dir / f"{stem}.png"
            if not mask_path.is_file():
                continue
            mask = np.asarray(imageio.imread(mask_path)) > 127
            overlay[mask] = part_colors.get(part, (255, 255, 255))
        side_by_side = np.concatenate([base, overlay], axis=1)
        imageio.imwrite(preview_dir / f"{stem}_parts.png", side_by_side)
    print(f"Wrote part-overlay previews to {preview_dir}")


def main(config: Config) -> None:
    segmentation_dir = config.segmentation_dir
    if not segmentation_dir.is_dir():
        raise FileNotFoundError(f"No such directory: {segmentation_dir}")
    split = _split_prefix(segmentation_dir)
    dataset_dir = segmentation_dir.parent

    segmentation_paths = sorted(segmentation_dir.glob("*.png"))
    if not segmentation_paths:
        raise FileNotFoundError(f"No .png frames in {segmentation_dir}")

    output_dirs: dict[str, Path] = {}
    for part in BODYPART_ID_GROUPS:
        part_dir = dataset_dir / f"{split}_{part}_mask"
        part_dir.mkdir(parents=True, exist_ok=True)
        output_dirs[part] = part_dir

    palette = build_label_palette(_MAX_LABEL + 1, seed=config.palette_seed)

    print(
        f"Inverting {len(segmentation_paths)} segmentation frames in "
        f"{segmentation_dir} -> {split}_<part>_mask/ "
        f"(parts: {', '.join(BODYPART_ID_GROUPS)})"
    )
    written = 0
    skipped = 0
    with ProcessPoolExecutor(max_workers=config.num_workers) as executor:
        futures = [
            executor.submit(_process_one, seg_path, output_dirs, palette, config.overwrite)
            for seg_path in segmentation_paths
        ]
        for future in as_completed(futures):
            _stem, foreground = future.result()
            if foreground == -1:
                skipped += 1
            else:
                written += 1
    print(f"Done: wrote {written} frames, skipped {skipped} existing.")

    _write_preview_overlays(
        segmentation_paths, output_dirs, config.num_preview_overlays, split
    )


if __name__ == "__main__":
    main(tyro.cli(Config))
