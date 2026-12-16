"""Save a cross-domain shape-match gallery to PNG (offline sanity check).

The same gallery is logged to TensorBoard during training (ShapeAlignment/Matches,
Images tab) by pipeline.train; use this when you want a standalone image without a
run. See poseforge.pose.contrast.shape_match_viz for the figure builder.

Beyond the per-row matches, this standalone version also stamps a TRUST METRIC on
the figure: the mean top-1 matched cosine over a sample of real frames vs the mean
cosine of random real<->synthetic pairs. A healthy bank separates these clearly
(e.g. matched ~0.4 vs random ~0.2); if the gap collapses toward zero the bank is
degenerate (the classic symptom of the background!=0 silhouette bug -- run
check_background_convention.py).

Example (local smoke data):
    python scripts_on_cluster/shape_cross_domain/visualize_shape_matches.py \
        --real-batches-dir .../real_atomic_batches \
        --synthetic-bank-path .../synthetic_bank/synthetic_descriptor_bank.npz \
        --synthetic-atomic-base <E3 root used as Stage A --input-basedir> \
        --output-dir .../match_debug --n-queries 8 --top-k 5
"""
from __future__ import annotations

import glob
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

from poseforge.pose.contrast.shape_matching import ShapeMatchingConfig, descriptor_from_mask
from poseforge.pose.contrast.shape_match_viz import build_shape_match_figure


def _compute_separation_metric(
    real_batches_dir: str,
    bank_descriptors: np.ndarray,
    config: ShapeMatchingConfig,
    n_sample: int = 200,
    seed: int = 0,
) -> str:
    """Mean matched-top-1 vs mean random-pair cosine over sampled real frames.

    Recomputes each sampled real frame's descriptor from its stored
    ``accurate_mask`` and scores it against the (already L2-normalized) synthetic
    bank descriptors. matched = max over the bank (the top-1 the matcher would
    pick); random = cosine against a randomly chosen bank row. Returns a caption
    string for the figure.
    """
    real_h5_paths = sorted(glob.glob(str(Path(real_batches_dir) / "*_real_labels.h5")))
    if not real_h5_paths:
        return "separation metric unavailable: no *_real_labels.h5 found"

    rng = np.random.default_rng(seed)
    # Flat list of (h5_path, frame_index) so we can sample uniformly across frames.
    frame_refs: list[tuple[str, int]] = []
    for h5_path in real_h5_paths:
        with h5py.File(h5_path, "r") as h5_file:
            n_frames = int(h5_file.attrs["n_frames"])
        frame_refs.extend((h5_path, i) for i in range(n_frames))
    if not frame_refs:
        return "separation metric unavailable: real batches contain no frames"

    sample_indices = rng.choice(
        len(frame_refs), size=min(n_sample, len(frame_refs)), replace=False
    )
    matched_cosines: list[float] = []
    random_cosines: list[float] = []
    # Cache open files so we do not reopen per frame.
    for flat_index in sample_indices:
        h5_path, frame_index = frame_refs[flat_index]
        with h5py.File(h5_path, "r") as h5_file:
            accurate_mask = h5_file["accurate_mask"][frame_index] > 0
        try:
            real_descriptor = descriptor_from_mask(accurate_mask, config)
        except ValueError:
            continue  # empty/degenerate real mask
        scores = bank_descriptors @ real_descriptor
        matched_cosines.append(float(scores.max()))
        random_cosines.append(float(scores[rng.integers(bank_descriptors.shape[0])]))

    if not matched_cosines:
        return "separation metric unavailable: no usable real masks sampled"

    matched_mean = float(np.mean(matched_cosines))
    random_mean = float(np.mean(random_cosines))
    gap = matched_mean - random_mean
    verdict = "healthy" if gap > 0.1 else "SUSPECT (near-zero gap -> check bank / background convention)"
    return (
        f"Trust metric over {len(matched_cosines)} real frames: "
        f"matched top-1 cosine {matched_mean:.3f} vs random-pair {random_mean:.3f} "
        f"(gap {gap:.3f}, {verdict})"
    )


def visualize_shape_matches(
    real_batches_dir: str,
    synthetic_bank_path: str,
    synthetic_atomic_base: str,
    output_dir: str,
    n_queries: int = 8,
    top_k: int = 5,
    seed: int = 0,
    separation_sample_size: int = 200,
) -> None:
    bank = np.load(synthetic_bank_path, allow_pickle=True)
    config = ShapeMatchingConfig()

    separation_caption = _compute_separation_metric(
        real_batches_dir=real_batches_dir,
        bank_descriptors=bank["descriptors"],
        config=config,
        n_sample=separation_sample_size,
        seed=seed,
    )
    print(separation_caption)

    figure = build_shape_match_figure(
        real_batches_dirs=[real_batches_dir],
        bank_rel_paths=bank["atomic_batch_rel_paths"],
        bank_atomic_batch_row=bank["atomic_batch_row"],
        bank_frame_index=bank["frame_index"],
        synthetic_atomic_base=synthetic_atomic_base,
        n_queries=n_queries,
        top_k=top_k,
        seed=seed,
        config=config,
        extra_caption=separation_caption,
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
