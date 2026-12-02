"""Build a self-contained, offline model-selection web bundle.

Pairs with the scoring stage. Given the per-checkpoint translated test-set
folders and the scoring ``ranking.json``, this emits a small bundle you rsync to
your laptop and open in a browser -- no cluster server, no tunnel:

    <output_bundle>/
        index.html              the Pareto viewer (copied from viewer_template.html)
        selection_data.js       window.SELECTION_DATA + window.SELECTION_STEMS
        selection_thumbs/
            <condition>_epoch<epoch>.jpg   one 2x5 montage per checkpoint

Design (decided with the user):
  * Every checkpoint shows the SAME 10 fixed, evenly-spaced test stems, so
    clicking around the Pareto compares identical frames across models.
  * Each checkpoint's 10 frames are downsampled to a ~256 px thumbnail and tiled
    into a single 2-row x 5-column montage JPEG (~0.1 MB). ~200 checkpoints is
    ~20 MB total -- a bounded subset, never the multi-GB lossless PNG set.

The viewer loads ``ranking.json``'s metrics for the scatter and swaps in the
clicked checkpoint's local montage. CPU-only and light (decode ~10 images per
checkpoint), so it runs fine on a login node or a short ``srun``; no GPU.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import tyro
from PIL import Image

MONTAGE_COLUMNS = 5
MONTAGE_ROWS = 2
FRAMES_PER_CHECKPOINT = MONTAGE_COLUMNS * MONTAGE_ROWS  # 10
CELL_PADDING = 4  # black gutter between montage cells, px


def parse_translated_folder_name(folder_name: str) -> tuple[str, int] | None:
    """``translated_<condition>_epoch<epoch>`` -> (condition, epoch)."""
    prefix, marker = "translated_", "_epoch"
    if not folder_name.startswith(prefix) or marker not in folder_name:
        return None
    condition, _, epoch_text = folder_name[len(prefix) :].rpartition(marker)
    try:
        return condition, int(epoch_text)
    except ValueError:
        return None


def choose_fixed_stems(a_checkpoint_folder: Path, num_frames: int) -> list[str]:
    """Pick ``num_frames`` evenly-spaced stems from one checkpoint's PNGs.

    The same stems are then rendered for every checkpoint so the montages are
    directly comparable frame-for-frame.
    """
    stems = sorted(path.stem for path in a_checkpoint_folder.glob("*.png"))
    if not stems:
        raise SystemExit(f"No PNGs in {a_checkpoint_folder} to pick stems from.")
    if len(stems) <= num_frames:
        return stems
    indices = np.linspace(0, len(stems) - 1, num_frames).round().astype(int)
    return [stems[index] for index in dict.fromkeys(indices)]  # dedupe, keep order


def build_montage(frame_paths: list[Path], cell_side: int) -> Image.Image:
    """Tile up to 10 frames into a 2x5 montage, each padded into a square cell."""
    montage_width = MONTAGE_COLUMNS * cell_side + (MONTAGE_COLUMNS + 1) * CELL_PADDING
    montage_height = MONTAGE_ROWS * cell_side + (MONTAGE_ROWS + 1) * CELL_PADDING
    montage = Image.new("RGB", (montage_width, montage_height), (0, 0, 0))
    for position, frame_path in enumerate(frame_paths[:FRAMES_PER_CHECKPOINT]):
        row, column = divmod(position, MONTAGE_COLUMNS)
        frame = Image.open(frame_path).convert("RGB")
        frame.thumbnail((cell_side, cell_side), Image.LANCZOS)
        cell = Image.new("RGB", (cell_side, cell_side), (0, 0, 0))
        cell.paste(
            frame,
            ((cell_side - frame.width) // 2, (cell_side - frame.height) // 2),
        )
        x = CELL_PADDING + column * (cell_side + CELL_PADDING)
        y = CELL_PADDING + row * (cell_side + CELL_PADDING)
        montage.paste(cell, (x, y))
    return montage


def build_selection_bundle(
    translated_basedir: Path,
    ranking_json: Path | None = None,
    output_bundle: Path | None = None,
    cell_side: int = 256,
    jpeg_quality: int = 85,
) -> None:
    """Render montages + data file + viewer into an offline bundle.

    ``ranking_json`` defaults to ``<translated_basedir>/scoring/ranking.json``
    (what ``run_scoring.sbatch`` writes). ``output_bundle`` defaults to
    ``<translated_basedir>/selection_bundle``.
    """
    translated_basedir = Path(translated_basedir)
    ranking_json = (
        Path(ranking_json)
        if ranking_json is not None
        else translated_basedir / "scoring" / "ranking.json"
    )
    output_bundle = (
        Path(output_bundle)
        if output_bundle is not None
        else translated_basedir / "selection_bundle"
    )
    if not ranking_json.is_file():
        raise SystemExit(
            f"ranking.json not found at {ranking_json}. Run the scoring job first "
            "(run_scoring.sbatch), or pass --ranking-json."
        )
    template_path = Path(__file__).resolve().parent / "viewer_template.html"
    if not template_path.is_file():
        raise SystemExit(f"Viewer template missing: {template_path}")

    thumbs_dir = output_bundle / "selection_thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    ranking = json.loads(ranking_json.read_text())
    # (condition, epoch) -> metrics row, for quick lookup.
    ranking_by_key = {(row["condition"], int(row["epoch"])): row for row in ranking}

    checkpoint_folders = sorted(
        folder
        for folder in translated_basedir.iterdir()
        if folder.is_dir() and parse_translated_folder_name(folder.name) is not None
    )
    if not checkpoint_folders:
        raise SystemExit(f"No translated_* folders under {translated_basedir}.")

    fixed_stems = choose_fixed_stems(checkpoint_folders[0], FRAMES_PER_CHECKPOINT)
    print(f"Fixed stems ({len(fixed_stems)}): {fixed_stems}")

    data_rows = []
    for folder in checkpoint_folders:
        condition, epoch = parse_translated_folder_name(folder.name)
        metrics = ranking_by_key.get((condition, epoch))
        if metrics is None:
            print(f"  [skip] {folder.name}: not in ranking.json")
            continue
        frame_paths = [folder / f"{stem}.png" for stem in fixed_stems]
        present = [path for path in frame_paths if path.exists()]
        if not present:
            print(f"  [skip] {folder.name}: none of the fixed stems present")
            continue
        montage = build_montage(present, cell_side)
        thumb_name = f"{condition}_epoch{epoch}.jpg"
        montage.save(thumbs_dir / thumb_name, quality=jpeg_quality)
        data_rows.append(
            dict(
                condition=condition,
                epoch=epoch,
                rank=metrics.get("rank"),
                sum_positions=metrics.get("sum_positions"),
                kid_fine=metrics.get("kid_fine"),
                kid_cls=metrics.get("kid_cls"),
                leg_integrity=metrics.get("leg_integrity"),
                thumb=f"selection_thumbs/{thumb_name}",
            )
        )
        print(f"  {condition:28s} ep{epoch:<4d} -> {thumb_name}")

    if not data_rows:
        raise SystemExit("No checkpoints matched ranking.json; nothing to render.")

    data_rows.sort(key=lambda row: (row["rank"] is None, row["rank"]))
    data_js = (
        "window.SELECTION_DATA = "
        + json.dumps(data_rows, indent=2)
        + ";\nwindow.SELECTION_STEMS = "
        + json.dumps(fixed_stems)
        + ";\n"
    )
    (output_bundle / "selection_data.js").write_text(data_js)
    shutil.copyfile(template_path, output_bundle / "index.html")

    print("-" * 72)
    print(f"Rendered {len(data_rows)} checkpoint montage(s).")
    print(f"Bundle: {output_bundle}")
    print("Copy it to your laptop and open index.html, e.g.:")
    print(f"    rsync -av <cluster>:{output_bundle}/ ~/Downloads/selection_bundle/")
    print("    open ~/Downloads/selection_bundle/index.html")


if __name__ == "__main__":
    tyro.cli(build_selection_bundle)
