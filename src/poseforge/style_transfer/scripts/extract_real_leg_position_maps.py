"""Precompute real-domain leg-position maps for the leg-joint style-transfer models.

The leg-joint CUT models (`--real_leg_snap`) centre each real (domain B) crop on
a real leg pixel, optionally restricted to a stretch of the leg (for example
the part near the body for the femur-tibia model). Finding the legs and their
position along the leg from a silhouette takes ~35-65 ms per image, which at
batch 16 can make data loading the bottleneck. The result depends only on the
silhouette, so this script computes it once per image instead.

Each output is a uint8 PNG with the same basename as its image:
0 = not leg, 1..255 = relative position along the visible leg from the body (1)
to the tip (255). The settings used are written to
`_leg_position_parameters.json`; the CUT dataloader refuses maps made with
settings other than the run's. The computation itself lives in CUT
(`cut.data.base_dataset`), so the offline and on-the-fly paths are identical.

Run it after the domain-B silhouettes exist (extract_foreground_masks.py):

    python -m poseforge.style_transfer.scripts.extract_real_leg_position_maps \
        --mask-dir   <dataroot>/trainB_mask \
        --output-dir <dataroot>/trainB_leg_position
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro
from PIL import Image
from tqdm import tqdm

from cut.data.base_dataset import (
    LEG_POSITION_PARAMETERS_FILENAME,
    compute_position_along_leg,
    encode_leg_position_map,
    split_body_and_legs,
)


@dataclass
class Config:
    """Command-line configuration for leg-position map extraction."""

    # Directory of domain-B whole-fly silhouettes (e.g. <dataroot>/trainB_mask).
    mask_dir: Path
    # Directory the maps are written to (e.g. <dataroot>/trainB_leg_position).
    output_dir: Path
    # Radius (pixels) of the disk that opens the silhouette into the body; anything
    # thinner counts as leg. Must equal the run's --real_leg_body_opening_radius.
    body_opening_radius: int = 20
    # Leg pieces smaller than this many pixels are dropped (slivers along the body
    # outline). Must equal the run's --real_leg_minimum_piece_area.
    minimum_piece_area: int = 300
    # Number of parallel worker processes.
    num_workers: int = 8
    # How many random silhouette | map previews to write for a visual check.
    num_previews: int = 12
    # Reprocess masks whose map already exists (default: skip them).
    overwrite: bool = False


def _extract_one(
    mask_path: Path,
    output_dir: Path,
    body_opening_radius: int,
    minimum_piece_area: int,
    overwrite: bool,
) -> int:
    """Compute and write one map. Returns its leg pixel count, or -1 if skipped."""
    output_path = output_dir / f"{mask_path.stem}.png"
    if output_path.is_file() and not overwrite:
        return -1
    silhouette = Image.open(mask_path).convert("L")
    body, legs = split_body_and_legs(silhouette, body_opening_radius, minimum_piece_area)
    position = compute_position_along_leg(body, legs)
    cv2.imwrite(str(output_path), encode_leg_position_map(legs, position))
    return int(legs.sum())


def _write_previews(mask_paths: list[Path], output_dir: Path, num_previews: int) -> None:
    """Write silhouette | colored map side-by-sides (blue = near the body, red = tip)."""
    if num_previews <= 0:
        return
    preview_dir = output_dir / "_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    random_generator = np.random.RandomState(0)
    chosen = random_generator.choice(
        len(mask_paths), size=min(num_previews, len(mask_paths)), replace=False
    )
    for index in chosen:
        mask_path = mask_paths[int(index)]
        map_path = output_dir / f"{mask_path.stem}.png"
        silhouette = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        encoded = cv2.imread(str(map_path), cv2.IMREAD_GRAYSCALE)
        if silhouette is None or encoded is None:
            continue
        colored = cv2.cvtColor((silhouette > 127).astype(np.uint8) * 60, cv2.COLOR_GRAY2BGR)
        legs = encoded > 0
        colored[legs] = cv2.applyColorMap(encoded, cv2.COLORMAP_JET)[legs]
        side_by_side = np.concatenate(
            [cv2.cvtColor(silhouette, cv2.COLOR_GRAY2BGR), colored], axis=1
        )
        cv2.imwrite(str(preview_dir / f"{mask_path.stem}_preview.png"), side_by_side)
    print(f"Wrote previews to {preview_dir}")


def main(config: Config) -> None:
    mask_paths = sorted(
        path for path in config.mask_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".png"
    )
    if not mask_paths:
        raise FileNotFoundError(f"No .png silhouettes found in {config.mask_dir}")
    config.output_dir.mkdir(parents=True, exist_ok=True)

    parameters_path = config.output_dir / LEG_POSITION_PARAMETERS_FILENAME
    parameters = {
        "body_opening_radius": config.body_opening_radius,
        "minimum_piece_area": config.minimum_piece_area,
        "mask_dir": str(config.mask_dir),
    }
    if parameters_path.is_file() and not config.overwrite:
        existing = json.loads(parameters_path.read_text())
        for key in ("body_opening_radius", "minimum_piece_area"):
            if existing.get(key) != parameters[key]:
                raise ValueError(
                    f"{config.output_dir} already holds maps made with {key}={existing.get(key)}, "
                    f"not {parameters[key]}. Use --overwrite to rebuild them all."
                )
    parameters_path.write_text(json.dumps(parameters, indent=2))

    print(f"Extracting {len(mask_paths)} leg-position maps: "
          f"{config.mask_dir} -> {config.output_dir}")
    written, skipped, without_legs = 0, 0, 0
    with ProcessPoolExecutor(max_workers=config.num_workers) as executor:
        futures = [
            executor.submit(
                _extract_one,
                mask_path,
                config.output_dir,
                config.body_opening_radius,
                config.minimum_piece_area,
                config.overwrite,
            )
            for mask_path in mask_paths
        ]
        for future in tqdm(as_completed(futures), total=len(futures), disable=None):
            leg_pixel_count = future.result()
            if leg_pixel_count == -1:
                skipped += 1
            else:
                written += 1
                if leg_pixel_count == 0:
                    without_legs += 1

    print(f"Done: wrote {written} maps, skipped {skipped} existing.")
    if without_legs:
        logging.warning(
            f"{without_legs} map(s) have no leg pixels; those frames fall back to the "
            "mirrored crop during training. Many of them suggest a bad silhouette "
            "threshold or a body opening radius that is too large."
        )
    _write_previews(mask_paths, config.output_dir, config.num_previews)


if __name__ == "__main__":
    main(tyro.cli(Config))
