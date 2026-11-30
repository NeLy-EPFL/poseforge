"""Precompute fly/background silhouette masks for a domain of images.

Dark-field recordings (the real Spotlight domain, trainB/testB) have a
near-black background, so the fly is the single largest bright connected
component. This reuses the dust pipeline's `compute_fly_mask` to write one
binary mask per image, so the style-transfer dataloader can read masks for
domain B instead of recomputing them every training step (which would be silly).

Run it once per split, e.g.:

    python -m poseforge.style_transfer.scripts.extract_foreground_masks \
        --input-dir  <dataroot>/trainB \
        --output-dir <dataroot>/trainB_mask

    python -m poseforge.style_transfer.scripts.extract_foreground_masks \
        --input-dir  <dataroot>/testB \
        --output-dir <dataroot>/testB_mask

Each mask is a uint8 PNG (0 = background, 255 = fly) with the SAME basename as
its image, matching the convention the dataset uses for domain-A masks.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro
from tqdm import tqdm

from poseforge.dust.config import DustExtractionConfig
from poseforge.dust.primitives import compute_fly_mask


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Config:
    """Command-line configuration for foreground-mask extraction."""

    # Directory of input images (e.g. <dataroot>/trainB).
    input_dir: Path
    # Directory the masks are written to (e.g. <dataroot>/trainB_mask).
    output_dir: Path
    # Number of parallel worker processes.
    num_workers: int = 8
    # Threshold offset above the per-frame background median (8-bit units).
    # Overrides the dust default only if set; otherwise the tuned dust value is
    # used. Raise it for tighter silhouettes, lower it to keep dim leg tips.
    foreground_threshold_offset: int | None = None
    # How many random image+mask overlay previews to write for a visual check.
    num_preview_overlays: int = 12
    # Reprocess images whose mask already exists (default: skip them).
    overwrite: bool = False


def _list_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _extract_one(
    image_path: Path,
    output_dir: Path,
    threshold_offset: int | None,
    overwrite: bool,
) -> tuple[str, int]:
    """Compute and write one mask. Returns (basename, foreground_pixel_count)."""
    output_path = output_dir / f"{image_path.stem}.png"
    if output_path.is_file() and not overwrite:
        return (image_path.name, -1)

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        logging.warning(f"Could not read image, skipping: {image_path}")
        return (image_path.name, -2)

    # DustExtractionConfig is frozen, so build it with the override rather than
    # mutating it.
    if threshold_offset is not None:
        dust_config = DustExtractionConfig(foreground_threshold_offset=threshold_offset)
    else:
        dust_config = DustExtractionConfig()

    fly_mask = compute_fly_mask(gray, dust_config)
    mask_uint8 = (fly_mask.astype(np.uint8)) * 255
    cv2.imwrite(str(output_path), mask_uint8)
    return (image_path.name, int(fly_mask.sum()))


def _write_preview_overlays(
    image_paths: list[Path], output_dir: Path, num_overlays: int
) -> None:
    """Write a few image|mask-overlay previews so masks can be eyeballed."""
    if num_overlays <= 0:
        return
    preview_dir = output_dir / "_preview_overlays"
    preview_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    chosen = rng.choice(
        len(image_paths), size=min(num_overlays, len(image_paths)), replace=False
    )
    for index in chosen:
        image_path = image_paths[int(index)]
        mask_path = output_dir / f"{image_path.stem}.png"
        if not mask_path.is_file():
            continue
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if gray is None or mask is None:
            continue
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        overlay[mask > 127] = (
            0.5 * overlay[mask > 127] + np.array([0, 0, 127])
        ).astype(np.uint8)
        side_by_side = np.concatenate(
            [cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), overlay], axis=1
        )
        cv2.imwrite(str(preview_dir / f"{image_path.stem}_overlay.png"), side_by_side)
    print(f"Wrote preview overlays to {preview_dir}")


def main(config: Config) -> None:
    image_paths = _list_images(config.input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {config.input_dir}")
    config.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {len(image_paths)} foreground masks: "
          f"{config.input_dir} -> {config.output_dir}")

    written = 0
    skipped = 0
    empty = 0
    with ProcessPoolExecutor(max_workers=config.num_workers) as executor:
        futures = [
            executor.submit(
                _extract_one,
                image_path,
                config.output_dir,
                config.foreground_threshold_offset,
                config.overwrite,
            )
            for image_path in image_paths
        ]
        for future in tqdm(as_completed(futures), total=len(futures), disable=None):
            _name, foreground_count = future.result()
            if foreground_count == -1:
                skipped += 1
            elif foreground_count >= 0:
                written += 1
                if foreground_count == 0:
                    empty += 1

    print(f"Done: wrote {written} masks, skipped {skipped} existing.")
    if empty:
        logging.warning(
            f"{empty} mask(s) are entirely empty (no fly found). If this is more "
            "than a handful, lower --foreground-threshold-offset."
        )

    _write_preview_overlays(image_paths, config.output_dir, config.num_preview_overlays)


if __name__ == "__main__":
    main(tyro.cli(Config))
