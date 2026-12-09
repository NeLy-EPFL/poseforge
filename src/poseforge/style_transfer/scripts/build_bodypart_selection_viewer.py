"""Build a self-contained interactive viewer for per-body-part model selection.

Pairs with ``select_bodypart_models.py``. Given a ``model_selection`` directory
(``comparison.csv`` + ``viewer_thumbs/<part>/<part>_epoch<e>.jpg``, both written by
the selection run with ``--save-viewer-thumbs``), this emits an offline page you
open in a browser -- no server:

    <model_selection>/
        index.html          the Pareto viewer (copied from bodypart_viewer_template.html)
        selection_data.js   window.SELECTION_DATA (per part) + window.SELECTION_PARTS
        viewer_thumbs/      one preview montage per checkpoint (already present)

The viewer shows, per body part, every checkpoint on a content-vs-realism scatter
(silhouette IoU up, KID right), rings the Pareto front, previews the clicked
checkpoint's montage, and lets you mark up to four variants per part and export the
selection as JSON. CPU-only and light -- runs fine on a laptop.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tyro

# Preferred display order; any other parts are appended in alphabetical order.
PART_ORDER = ["head", "thorax", "abdomen", "wings",
              "legs_femurtibia", "legs_tibiatarsus"]


def pareto_mask(iou: np.ndarray, kid: np.ndarray) -> np.ndarray:
    """True where a point is Pareto-optimal: maximize iou, minimize kid."""
    keep = np.ones(len(iou), bool)
    for i in range(len(iou)):
        if not keep[i]:
            continue
        dominated = (iou >= iou[i]) & (kid <= kid[i]) & (
            (iou > iou[i]) | (kid < kid[i])
        )
        if dominated.any():
            keep[i] = False
    return keep


def _ordered_parts(parts: list[str]) -> list[str]:
    known = [p for p in PART_ORDER if p in parts]
    extra = sorted(p for p in parts if p not in PART_ORDER)
    return known + extra


def build_bodypart_selection_viewer(
    model_selection_dir: Path,
    output_dir: Path | None = None,
) -> None:
    """Render selection_data.js + index.html into the model-selection directory.

    ``output_dir`` defaults to ``model_selection_dir`` so the page references the
    existing ``viewer_thumbs/`` by a relative path.
    """
    model_selection_dir = Path(model_selection_dir)
    output_dir = Path(output_dir) if output_dir is not None else model_selection_dir
    comparison_csv = model_selection_dir / "comparison.csv"
    thumbs_dir = model_selection_dir / "viewer_thumbs"
    template = Path(__file__).resolve().parent / "bodypart_viewer_template.html"
    if not comparison_csv.is_file():
        raise SystemExit(f"comparison.csv not found: {comparison_csv}")
    if not thumbs_dir.is_dir():
        raise SystemExit(
            f"viewer_thumbs/ not found: {thumbs_dir}. Re-run select_bodypart_models "
            "with --save-viewer-thumbs (on by default)."
        )
    if not template.is_file():
        raise SystemExit(f"Viewer template missing: {template}")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(comparison_csv)
    data: dict[str, list[dict]] = {}
    missing_thumbs = 0
    for part in _ordered_parts(sorted(df["part"].unique())):
        sub = df[df["part"] == part].copy()
        front = pareto_mask(sub["iou"].to_numpy(), sub["kid_mean"].to_numpy())
        rows = []
        for is_front, (_, r) in zip(front, sub.iterrows()):
            epoch = int(r["epoch"])
            thumb_rel = f"viewer_thumbs/{part}/{part}_epoch{epoch:03d}.jpg"
            if not (model_selection_dir / thumb_rel).is_file():
                missing_thumbs += 1
            rows.append(dict(
                epoch=epoch,
                iou=round(float(r["iou"]), 4),
                dice=round(float(r["dice"]), 4),
                kid_mean=round(float(r["kid_mean"]), 4),
                pareto=bool(is_front),
                thumb=thumb_rel,
                checkpoint_path=str(r["checkpoint_path"]),
            ))
        rows.sort(key=lambda d: d["kid_mean"])
        data[part] = rows

    parts = list(data.keys())
    data_js = (
        "window.SELECTION_DATA = " + json.dumps(data, indent=1)
        + ";\nwindow.SELECTION_PARTS = " + json.dumps(parts) + ";\n"
    )
    (output_dir / "selection_data.js").write_text(data_js)
    shutil.copyfile(template, output_dir / "index.html")

    n = sum(len(v) for v in data.values())
    print(f"Parts: {parts}")
    print(f"Checkpoints: {n}  (Pareto-front points: "
          f"{sum(d['pareto'] for v in data.values() for d in v)})")
    if missing_thumbs:
        print(f"WARNING: {missing_thumbs} checkpoint(s) have no thumbnail "
              "(preview will be blank for those points).")
    print("-" * 72)
    print(f"Open: {output_dir / 'index.html'}")


if __name__ == "__main__":
    tyro.cli(build_bodypart_selection_viewer)
