"""Stage A (CPU cluster): build the synthetic shape-descriptor bank.

Walks the synthetic atomic batches (the E3 ``atomic_batches_912_E3`` output, or any dir of
``atomicbatch*_labels.h5``), reads the ACCURATE integer segmentation
``body_seg_maps`` from each h5, and computes one body-removed leg descriptor per
frame. Writes a single descriptor bank plus an index that records, for every
descriptor row, which atomic batch and frame it came from -- so the downstream
real-frame matches can be resolved back to concrete synthetic frames (and, during
training, to their feature-bank slots).

Only ``body_seg_maps`` is read (the clean integer mask); the colour segmentation
render is never touched. The frames mp4 is not needed here.

Output (in ``output_dir``):
  synthetic_descriptor_bank.npz
    descriptors            : (n_frames, d) float32, L2-normalized
    atomic_batch_rel_paths : (n_atomic_batches,) str   -- relative to input base
    atomic_batch_row       : (n_frames,) int32          -- index into the above
    frame_index            : (n_frames,) int32          -- frame within its batch
    config_json            : () str                     -- ShapeMatchingConfig
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
from joblib import Parallel, delayed

from poseforge.pose.contrast.shape_matching import (
    ShapeMatchingConfig,
    descriptor_from_mask,
)


def descriptors_for_atomic_batch(h5_path: Path, config: ShapeMatchingConfig) -> np.ndarray:
    """One descriptor per frame of an atomic batch, from its body_seg_maps."""
    with h5py.File(h5_path, "r") as h5_file:
        if "body_seg_maps" not in h5_file:
            raise KeyError(f"{h5_path} has no body_seg_maps dataset.")
        body_seg_maps = h5_file["body_seg_maps"][:]  # (n_frames, H, W) uint8
    return np.stack([
        descriptor_from_mask(body_seg_maps[frame_index] > 0, config)
        for frame_index in range(body_seg_maps.shape[0])
    ]).astype(np.float32)


def extract_synthetic_descriptors(
    input_basedir: str,
    output_dir: str,
    n_jobs: int = 16,
) -> None:
    """Build the synthetic descriptor bank from a tree of atomic-batch h5 files.

    Args:
        input_basedir: directory searched recursively for ``atomicbatch*_labels.h5``.
        output_dir: where ``synthetic_descriptor_bank.npz`` is written.
        n_jobs: joblib workers (one per atomic batch at a time).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = ShapeMatchingConfig()

    input_base = Path(input_basedir)
    h5_paths = sorted(input_base.rglob("atomicbatch*_labels.h5"))
    if not h5_paths:
        raise RuntimeError(f"No atomicbatch*_labels.h5 found under {input_base}")
    logging.info("Found %d atomic batches under %s", len(h5_paths), input_base)

    per_batch_descriptors = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(descriptors_for_atomic_batch)(h5_path, config) for h5_path in h5_paths
    )

    descriptors = np.concatenate(per_batch_descriptors, axis=0).astype(np.float32)
    atomic_batch_row = np.concatenate([
        np.full(batch.shape[0], batch_index, dtype=np.int32)
        for batch_index, batch in enumerate(per_batch_descriptors)
    ])
    frame_index = np.concatenate([
        np.arange(batch.shape[0], dtype=np.int32) for batch in per_batch_descriptors
    ])
    atomic_batch_rel_paths = np.array(
        [str(path.relative_to(input_base)) for path in h5_paths]
    )

    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    bank_path = output_base / "synthetic_descriptor_bank.npz"
    np.savez_compressed(
        bank_path,
        descriptors=descriptors,
        atomic_batch_rel_paths=atomic_batch_rel_paths,
        atomic_batch_row=atomic_batch_row,
        frame_index=frame_index,
        config_json=json.dumps(asdict(config)),
    )

    # Lookup consumed at training time to key the momentum feature bank: maps each
    # atomic batch's path (relative to input_base) to the global id (bank row) of
    # its first frame. Frames within a batch are contiguous in file frame order.
    first_global_id = np.concatenate([[0], np.cumsum(
        [batch.shape[0] for batch in per_batch_descriptors]
    )[:-1]]).astype(int)
    global_id_lookup = {
        str(h5_path.relative_to(input_base)): int(first_id)
        for h5_path, first_id in zip(h5_paths, first_global_id)
    }
    lookup_path = output_base / "synthetic_global_id_lookup.json"
    lookup_path.write_text(json.dumps(global_id_lookup, indent=0) + "\n")

    logging.info(
        "Wrote %d descriptors (dim %d) from %d atomic batches to %s (+ %s)",
        descriptors.shape[0], descriptors.shape[1], len(h5_paths),
        bank_path.name, lookup_path.name,
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(extract_synthetic_descriptors)
