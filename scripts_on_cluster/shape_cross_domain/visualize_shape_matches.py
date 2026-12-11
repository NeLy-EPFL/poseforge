"""Save a cross-domain shape-match gallery to PNG (offline sanity check).

The same gallery is logged to TensorBoard during training (ShapeAlignment/Matches,
Images tab) by pipeline.train; use this when you want a standalone image without a
run. See poseforge.pose.contrast.shape_match_viz for the figure builder.

Example (local smoke data):
    python scripts_on_cluster/shape_cross_domain/visualize_shape_matches.py \
        --real-batches-dir .../real_atomic_batches \
        --synthetic-bank-path .../synthetic_bank/synthetic_descriptor_bank.npz \
        --synthetic-atomic-base <E3 root used as Stage A --input-basedir> \
        --output-dir .../match_debug --n-queries 8 --top-k 5
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from poseforge.pose.contrast.shape_match_viz import build_shape_match_figure


def visualize_shape_matches(
    real_batches_dir: str,
    synthetic_bank_path: str,
    synthetic_atomic_base: str,
    output_dir: str,
    n_queries: int = 8,
    top_k: int = 5,
    seed: int = 0,
) -> None:
    bank = np.load(synthetic_bank_path, allow_pickle=True)
    figure = build_shape_match_figure(
        real_batches_dirs=[real_batches_dir],
        bank_rel_paths=bank["atomic_batch_rel_paths"],
        bank_atomic_batch_row=bank["atomic_batch_row"],
        bank_frame_index=bank["frame_index"],
        synthetic_atomic_base=synthetic_atomic_base,
        n_queries=n_queries,
        top_k=top_k,
        seed=seed,
    )
    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    out_path = output_base / "shape_match_gallery.png"
    figure.savefig(out_path, dpi=120)
    plt.close(figure)
    print(f"Wrote {out_path} ({n_queries} queries, top-{top_k})")


if __name__ == "__main__":
    import tyro

    tyro.cli(visualize_shape_matches)
