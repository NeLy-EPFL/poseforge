"""Build a cross-domain shape-match gallery figure (for TensorBoard or disk).

For sampled real frames, show the real frame next to its top-k shape-matched
synthetic frames (with similarity scores) and the canonical leg-map overlay the
cosine score is computed on (real = magenta, synthetic = green; agreement -> white).
Use it to eyeball whether the pairs are along the right lines.

The pipeline logs this each validation step (``ShapeAlignment/Matches`` in the
TensorBoard Images tab); the standalone visualize_shape_matches.py saves it to PNG.
"""
from __future__ import annotations

import glob
from pathlib import Path

import h5py
import numpy as np
import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from poseforge.pose.contrast.shape_matching import ShapeMatchingConfig, canonical_leg_map

SYNTH_FRAME_SIZE = 912  # variant 0 is the leftmost SYNTH_FRAME_SIZE columns of the mp4


def _load_synthetic_frame_and_mask(base: Path, rel_h5_path: str, frame_index: int):
    """Variant-0 image + binary silhouette for one synthetic bank frame."""
    h5_path = base / rel_h5_path
    mp4_path = Path(str(h5_path).replace("_labels.h5", "_frames.mp4"))
    reader = imageio.get_reader(mp4_path)
    frame = reader.get_data(frame_index)
    reader.close()
    image = frame[:SYNTH_FRAME_SIZE, :SYNTH_FRAME_SIZE]
    with h5py.File(h5_path, "r") as h5_file:
        mask = h5_file["body_seg_maps"][frame_index] > 0
    return image, mask.astype(np.uint8)


def _to_display(image: np.ndarray, size: int = 220) -> np.ndarray:
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    return cv2.resize(image[..., :3], (size, size), interpolation=cv2.INTER_AREA)


def _leg_overlay(real_mask: np.ndarray, synth_mask: np.ndarray, config) -> np.ndarray:
    """Canonical leg maps overlaid: real magenta, synthetic green, agreement white.

    Each leg map is normalized INDEPENDENTLY to its own maximum. Real legs render
    longer and blobbier than synthetic ones, so a shared normalization let the
    brighter real map wash the synthetic (green) map out -- which read as "the
    green does not match the synthetic frame" even when the match was fine. With
    per-map normalization, green is a faithful rendering of the top-1 synthetic
    frame's own descriptor-legs (the exact leg map the cosine was computed on).
    """
    real_legs = canonical_leg_map(real_mask, config)
    synth_legs = canonical_leg_map(synth_mask, config)
    real_legs = real_legs / max(float(real_legs.max()), 1e-6)
    synth_legs = synth_legs / max(float(synth_legs.max()), 1e-6)
    rgb = np.zeros((config.canvas_size, config.canvas_size, 3), np.float32)
    rgb[..., 0] = real_legs   # red
    rgb[..., 2] = real_legs   # + blue => magenta (real)
    rgb[..., 1] = synth_legs  # green (synthetic)
    return np.clip(rgb, 0.0, 1.0)


def _gather_real_entries(real_batches_dirs: list[str]) -> list[tuple[str, str, int]]:
    entries = []
    for real_dir in real_batches_dirs:
        for h5_path in sorted(glob.glob(str(Path(real_dir) / "*_real_labels.h5"))):
            mp4_path = h5_path.replace("_real_labels.h5", "_real_frames.mp4")
            with h5py.File(h5_path, "r") as h5_file:
                n_frames = int(h5_file.attrs["n_frames"])
            entries.extend((mp4_path, h5_path, i) for i in range(n_frames))
    return entries


def build_shape_match_figure(
    real_batches_dirs: list[str],
    bank_rel_paths: np.ndarray,
    bank_atomic_batch_row: np.ndarray,
    bank_frame_index: np.ndarray,
    synthetic_atomic_base: str | Path,
    n_queries: int = 6,
    top_k: int = 5,
    seed: int = 0,
    config: ShapeMatchingConfig | None = None,
    extra_caption: str | None = None,
) -> plt.Figure:
    """Gallery figure: each row = one real frame, its top-k synthetic matches, and
    the top-1 canonical leg overlay. Returns a matplotlib Figure (caller saves or
    logs it).

    Args:
        extra_caption: optional extra line stamped under the figure, e.g. the
            matched-vs-random separation metric from the standalone montage.
    """
    config = config or ShapeMatchingConfig()
    base = Path(synthetic_atomic_base)
    entries = _gather_real_entries(real_batches_dirs)
    if not entries:
        raise RuntimeError(f"No real atomic batches found in {real_batches_dirs}")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(entries), size=min(n_queries, len(entries)), replace=False)

    fig, axes = plt.subplots(
        len(chosen), top_k + 2, figsize=(2.0 * (top_k + 2), 2.1 * len(chosen))
    )
    axes = np.atleast_2d(axes)
    top1_similarities: list[float] = []
    for row, entry_index in enumerate(chosen):
        mp4_path, h5_path, frame_in_batch = entries[entry_index]
        reader = imageio.get_reader(mp4_path)
        real_image = reader.get_data(frame_in_batch)[:SYNTH_FRAME_SIZE, :SYNTH_FRAME_SIZE]
        reader.close()
        with h5py.File(h5_path, "r") as h5_file:
            real_mask = (h5_file["accurate_mask"][frame_in_batch] > 0).astype(np.uint8)
            match_ids = h5_file["shape_match_synthetic_index"][frame_in_batch][:top_k]
            match_sims = h5_file["shape_match_similarity"][frame_in_batch][:top_k]
        if len(match_sims) > 0:
            top1_similarities.append(float(match_sims[0]))

        axes[row, 0].imshow(_to_display(real_image))
        axes[row, 0].set_title("REAL", fontsize=9, color="magenta")

        top1_synth_mask = None
        for col, (gid, sim) in enumerate(zip(match_ids, match_sims), start=1):
            gid = int(gid)
            synth_rel = str(bank_rel_paths[bank_atomic_batch_row[gid]])
            synth_image, synth_mask = _load_synthetic_frame_and_mask(
                base, synth_rel, int(bank_frame_index[gid])
            )
            if top1_synth_mask is None:
                top1_synth_mask = synth_mask
            axes[row, col].imshow(_to_display(synth_image))
            axes[row, col].set_title(
                f"sim {sim:.2f}", fontsize=9, color="green" if col == 1 else "black"
            )

        try:
            overlay = _leg_overlay(real_mask, top1_synth_mask, config)
            axes[row, top_k + 1].imshow(overlay)
            axes[row, top_k + 1].set_title("legs: real/synth", fontsize=8)
        except (ValueError, TypeError):
            axes[row, top_k + 1].set_title("overlay n/a", fontsize=8)

    for ax in axes.ravel():
        ax.axis("off")
    if top1_similarities:
        similarity_summary = (
            f" | top-1 cosine over shown rows: mean {np.mean(top1_similarities):.2f}, "
            f"median {np.median(top1_similarities):.2f}"
        )
    else:
        similarity_summary = ""
    fig.suptitle(
        "Shape matches: REAL (magenta) vs top-k synthetic by leg-shape cosine. "
        "Right column = canonical leg overlay (agreement -> white)." + similarity_summary,
        fontsize=11,
    )
    if extra_caption:
        fig.text(0.5, 0.005, extra_caption, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1) if extra_caption else None)
    return fig
