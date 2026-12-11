"""Stage B (CPU cluster): match real frames to synthetic, pack real atomic batches.

Reads the real image pool (``trainB``) and its ACCURATE binary masks
(``trainB_mask``), computes a leg descriptor per real frame, matches each against
the synthetic descriptor bank (Stage A) keeping the top-k synthetic frames, and
writes the real frames into atomic-batch format so the contrastive trainer can
consume them as a second (single-variant) stream.

Real atomic batch =
  atomicbatch<idx>_real_frames.mp4   : the real frames (resized to 912), one
                                       variant wide, same container as synthetic.
  atomicbatch<idx>_real_labels.h5    :
     accurate_mask                 : (n_frames, 912, 912) uint8 {0,1}
                                     -- the real binary silhouette, resized with
                                        nearest; the real "really accurate" mask,
                                        NOT a colour render.
     shape_match_synthetic_index   : (n_frames, k) int64
                                     -- global rows in the synthetic bank.
     shape_match_similarity        : (n_frames, k) float32  (cosine, high->low)
     source_image_name             : (n_frames,) str
   attrs: domain="real", n_frames, match_k, descriptor_bank (filename).

Real frames carry no dof_angles / keypoint_pos: the pose is unknown; the
shape-match arrays are the (soft) cross-domain pose supervision instead.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import imageio.v2 as imageio

from poseforge.pose.contrast.shape_matching import (
    ShapeMatchingConfig,
    descriptor_from_mask,
    top_k_matches,
)
from poseforge.pose.data.synthetic import AtomicBatchDataset

TARGET_SIZE = 912  # synthetic frame size; real frames (900) are resized to match.


def paired_real_frames(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    """Real (image, mask) paths paired by basename; frames without a mask dropped."""
    pairs = []
    for image_path in sorted(image_dir.glob("*.jpg")):
        mask_path = mask_dir / f"{image_path.stem}.png"
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    if not pairs:
        raise RuntimeError(f"No (image, mask) pairs under {image_dir} / {mask_dir}")
    return pairs


def resize_to_target(array: np.ndarray, interpolation: int) -> np.ndarray:
    if array.shape[0] == TARGET_SIZE and array.shape[1] == TARGET_SIZE:
        return array
    return cv2.resize(array, (TARGET_SIZE, TARGET_SIZE), interpolation=interpolation)


def pack_real_atomic_batches(
    real_image_dir: str,
    real_mask_dir: str,
    synthetic_bank_path: str,
    output_dir: str,
    n_frames_per_batch: int = 32,
    match_k: int = 10,
    fps: int = 15,
) -> None:
    """Match real frames to the synthetic bank and write real atomic batches.

    Args:
        real_image_dir: e.g. .../aymanns2022_multiprior_spotlight_dataset/trainB
        real_mask_dir: e.g. .../trainB_mask (accurate binary masks).
        synthetic_bank_path: synthetic_descriptor_bank.npz from Stage A.
        output_dir: where the real atomic batches are written.
        n_frames_per_batch: frames per real atomic batch (match the synthetic).
        match_k: synthetic matches kept per real frame.
        fps: frames-per-second for the written mp4.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = ShapeMatchingConfig()

    bank = np.load(synthetic_bank_path, allow_pickle=True)
    synthetic_descriptors = bank["descriptors"].astype(np.float32)
    logging.info("Loaded synthetic bank: %s descriptors", synthetic_descriptors.shape)

    pairs = paired_real_frames(Path(real_image_dir), Path(real_mask_dir))
    logging.info("Found %d real (image, mask) pairs", len(pairs))

    # Pass 1: descriptors for every real frame (masks only -> bounded memory).
    real_descriptors = np.zeros((len(pairs), synthetic_descriptors.shape[1]), np.float32)
    valid = np.ones(len(pairs), dtype=bool)
    for frame_index, (_, mask_path) in enumerate(pairs):
        mask = imageio.imread(mask_path)
        try:
            real_descriptors[frame_index] = descriptor_from_mask(mask, config)
        except ValueError:
            valid[frame_index] = False  # empty/garbage mask; skip this frame
    pairs = [pair for pair, keep in zip(pairs, valid) if keep]
    real_descriptors = real_descriptors[valid]
    logging.info("Computed %d valid real descriptors", len(pairs))

    # Match all real frames to the synthetic bank (streamed top-k).
    match_index, match_similarity = top_k_matches(
        real_descriptors, synthetic_descriptors, k=match_k
    )
    logging.info(
        "Matched: median best-match similarity %.3f",
        float(np.median(match_similarity[:, 0])),
    )

    # Pass 2: write atomic batches (read images on the fly -> bounded memory).
    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    bank_name = Path(synthetic_bank_path).name

    # Only write full batches: the contrastive loader requires exactly
    # atomic_batch_n_samples frames per atomic batch, so a short trailing batch
    # would be unreadable. Dropping the remainder loses < n_frames_per_batch real
    # frames, negligible at scale.
    n_batches = len(pairs) // n_frames_per_batch
    remainder = len(pairs) - n_batches * n_frames_per_batch
    if remainder:
        logging.info("Dropping %d trailing real frames (partial batch).", remainder)
    for batch_index in range(n_batches):
        start = batch_index * n_frames_per_batch
        end = start + n_frames_per_batch
        batch_pairs = pairs[start:end]

        frames = np.zeros((len(batch_pairs), 3, TARGET_SIZE, TARGET_SIZE), np.float32)
        accurate_mask = np.zeros((len(batch_pairs), TARGET_SIZE, TARGET_SIZE), np.uint8)
        source_names = []
        for local_index, (image_path, mask_path) in enumerate(batch_pairs):
            image = resize_to_target(imageio.imread(image_path), cv2.INTER_AREA)
            if image.ndim == 2:
                image = np.repeat(image[:, :, None], 3, axis=2)
            frames[local_index] = image[:, :, :3].transpose(2, 0, 1).astype(np.float32) / 255.0
            mask = resize_to_target((imageio.imread(mask_path) > 0).astype(np.uint8), cv2.INTER_NEAREST)
            accurate_mask[local_index] = mask
            source_names.append(image_path.stem)

        stem = f"atomicbatch{batch_index:06d}_real"
        # (n_variants=1, n_frames, C, H, W) -> one-variant-wide video.
        frames_tensor = torch.from_numpy(frames[None])
        AtomicBatchDataset.save_atomic_batch_frames(
            frames_tensor, output_base / f"{stem}_frames.mp4", fps=fps, spacing=0
        )

        with h5py.File(output_base / f"{stem}_labels.h5", "w") as h5_file:
            h5_file.create_dataset("accurate_mask", data=accurate_mask, compression="lzf")
            h5_file.create_dataset(
                "shape_match_synthetic_index", data=match_index[start:end].astype(np.int64)
            )
            h5_file.create_dataset(
                "shape_match_similarity", data=match_similarity[start:end].astype(np.float32)
            )
            h5_file.create_dataset(
                "source_image_name",
                data=np.array(source_names, dtype=h5py.string_dtype()),
            )
            h5_file.attrs["domain"] = "real"
            h5_file.attrs["n_frames"] = len(batch_pairs)
            h5_file.attrs["match_k"] = match_k
            h5_file.attrs["descriptor_bank"] = bank_name

    (output_base / "packing_summary.json").write_text(json.dumps({
        "n_real_frames": len(pairs),
        "n_atomic_batches": n_batches,
        "n_frames_per_batch": n_frames_per_batch,
        "match_k": match_k,
        "median_best_match_similarity": float(np.median(match_similarity[:, 0])),
        "synthetic_bank": bank_name,
        "config": {k: getattr(config, k) for k in config.__dataclass_fields__},
    }, indent=2) + "\n")
    logging.info("Wrote %d real atomic batches to %s", n_batches, output_base)


if __name__ == "__main__":
    import tyro

    tyro.cli(pack_real_atomic_batches)
