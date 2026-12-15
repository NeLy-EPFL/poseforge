"""Downscale an existing tree of atomic batches to a smaller image size.

This is the cheap alternative to re-running ``preextract_atomic_batches.py``
with ``--target-image-size``: instead of going back to the styled videos and
the simulation renderings, it reads the already-extracted atomic batches
(``atomicbatch*_frames.mp4`` + ``atomicbatch*_labels.h5``) and writes a
resized copy of the whole tree, keeping the directory layout, file names,
variant order and frame order identical.

The resize follows exactly the same rules as the extraction-time resize in
``SimulatedDataSequence`` so a resized tree is interchangeable with one
extracted directly at the target size:

* Frames: each variant tile is cut out of the side-by-side video, cropped to
  the source image size (dropping the codec padding), and downscaled with
  ``cv2.INTER_AREA``. The tiles are then laid out again side by side with the
  same inter-variant spacing and the canvas is padded to a multiple of 16.
* ``keypoint_pos``: x and y are multiplied by target / source; depth (index 2,
  in millimetres) is left untouched.
* Segmentation maps (``body_seg_maps``, ``body_seg_maps_prev``, and any other
  label whose last two dimensions equal the source image size): resized with
  nearest-neighbour interpolation because they hold class indices.
* Every other label (for example ``dof_angles``) and every HDF5 attribute is
  copied unchanged.

The job is resumable: an atomic batch whose two output files already exist is
skipped, and outputs are first written under a ``partial_`` prefix (which the
``atomicbatch*`` glob of ``AtomicBatchDataset`` never matches) and renamed into
place only once complete.

Example:
    python src/poseforge/pose/contrast/scripts/resize_atomic_batches.py \\
        --input-dir /path/to/atomic_batches_912 \\
        --output-dir /path/to/atomic_batches_256_resized_from_912 \\
        --source-image-size 912 912 \\
        --target-image-size 256 256 \\
        --n-jobs 32
"""

import os
from pathlib import Path
from time import time

import cv2
import h5py
import numpy as np
from joblib import Parallel, delayed
from pvio.io import read_frames_from_video, write_frames_to_video

# Must match the default used by AtomicBatchDataset.save_atomic_batch_frames /
# load_atomic_batch_frames and by preextract_atomic_batches.py.
VIDEO_VARIANT_SPACING = 10
# libx264 CRF used for every atomic batch video (visually lossless).
VIDEO_QUALITY = 15
# Labels stored with LZF compression, as in save_atomic_batch_sim_data.
COMPRESSED_LABEL_KEYS = ("body_seg_maps", "body_seg_maps_prev")
TEMPORARY_PREFIX = "partial_"


def _round_up_to_multiple(value: int, multiple_of: int) -> int:
    return ((value + multiple_of - 1) // multiple_of) * multiple_of


def _resize_frames_video(
    input_path: Path,
    output_path: Path,
    source_image_size: tuple[int, int],
    target_image_size: tuple[int, int],
) -> int:
    """Resize every variant tile of one atomic batch video. Returns the number
    of variants found in the video."""
    source_height, source_width = source_image_size
    target_height, target_width = target_image_size

    frames, frames_per_second = read_frames_from_video(input_path)
    if len(frames) == 0:
        raise ValueError(f"No frames found in {input_path}")
    total_width = frames[0].shape[1]
    # Inverse of: total_width = n_variants * width + (n_variants - 1) * spacing,
    # rounded up to a multiple of 16 (the extra padding is < one tile).
    n_variants = (total_width + VIDEO_VARIANT_SPACING) // (
        source_width + VIDEO_VARIANT_SPACING
    )
    if n_variants < 1:
        raise ValueError(
            f"{input_path} is {total_width} px wide, narrower than one "
            f"{source_width} px tile: wrong --source-image-size?"
        )

    output_width = _round_up_to_multiple(
        n_variants * target_width + (n_variants - 1) * VIDEO_VARIANT_SPACING, 16
    )
    output_height = _round_up_to_multiple(target_height, 16)

    output_frames = []
    for frame in frames:
        canvas = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        for variant_index in range(n_variants):
            source_start = variant_index * (source_width + VIDEO_VARIANT_SPACING)
            grayscale_tile = frame[
                :source_height, source_start : source_start + source_width, 0
            ]
            resized_tile = cv2.resize(
                np.ascontiguousarray(grayscale_tile),
                (target_width, target_height),  # cv2 takes (width, height)
                interpolation=cv2.INTER_AREA,
            )
            target_start = variant_index * (target_width + VIDEO_VARIANT_SPACING)
            canvas[
                :target_height, target_start : target_start + target_width, :
            ] = resized_tile[:, :, None]
        output_frames.append(canvas)

    write_frames_to_video(
        output_path, output_frames, fps=frames_per_second, quality=VIDEO_QUALITY
    )
    return n_variants


def _resize_labels_file(
    input_path: Path,
    output_path: Path,
    source_image_size: tuple[int, int],
    target_image_size: tuple[int, int],
) -> None:
    source_height, source_width = source_image_size
    target_height, target_width = target_image_size
    scale_x = target_width / source_width
    scale_y = target_height / source_height

    with h5py.File(input_path, "r") as input_file, h5py.File(
        output_path, "w"
    ) as output_file:
        for key in input_file.keys():
            value = input_file[key][:]
            if key == "keypoint_pos":
                value = value.astype(np.float32, copy=True)
                value[..., 0] *= scale_x
                value[..., 1] *= scale_y
            elif value.ndim >= 2 and value.shape[-2:] == (
                source_height,
                source_width,
            ):
                # Per-pixel class maps: nearest-neighbour keeps them valid labels.
                leading_shape = value.shape[:-2]
                flat_maps = value.reshape(-1, source_height, source_width)
                resized_maps = np.empty(
                    (flat_maps.shape[0], target_height, target_width),
                    dtype=value.dtype,
                )
                for map_index, single_map in enumerate(flat_maps):
                    resized_maps[map_index] = cv2.resize(
                        np.ascontiguousarray(single_map),
                        (target_width, target_height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                value = resized_maps.reshape(
                    *leading_shape, target_height, target_width
                )
            compression = "lzf" if key in COMPRESSED_LABEL_KEYS else None
            output_file.create_dataset(key, data=value, compression=compression)
        for attribute_name, attribute_value in input_file.attrs.items():
            output_file.attrs[attribute_name] = attribute_value
        output_file.attrs["resized_from_image_size"] = np.asarray(source_image_size)


def _resize_one_atomic_batch(
    frames_input_path: Path,
    input_dir: Path,
    output_dir: Path,
    source_image_size: tuple[int, int],
    target_image_size: tuple[int, int],
) -> str:
    labels_input_path = frames_input_path.with_name(
        frames_input_path.name.replace("_frames.mp4", "_labels.h5")
    )
    if not labels_input_path.is_file():
        raise FileNotFoundError(f"Missing labels file {labels_input_path}")

    relative_directory = frames_input_path.parent.relative_to(input_dir)
    output_subdirectory = output_dir / relative_directory
    output_subdirectory.mkdir(parents=True, exist_ok=True)
    frames_output_path = output_subdirectory / frames_input_path.name
    labels_output_path = output_subdirectory / labels_input_path.name
    if frames_output_path.is_file() and labels_output_path.is_file():
        return "skipped"

    frames_temporary_path = output_subdirectory / (
        TEMPORARY_PREFIX + frames_input_path.name
    )
    labels_temporary_path = output_subdirectory / (
        TEMPORARY_PREFIX + labels_input_path.name
    )
    _resize_labels_file(
        labels_input_path, labels_temporary_path, source_image_size, target_image_size
    )
    _resize_frames_video(
        frames_input_path, frames_temporary_path, source_image_size, target_image_size
    )
    # Labels first, video last: the video is what marks the batch as complete.
    os.replace(labels_temporary_path, labels_output_path)
    os.replace(frames_temporary_path, frames_output_path)
    return "resized"


def resize_atomic_batches(
    input_dir: Path,
    output_dir: Path,
    source_image_size: tuple[int, int] = (912, 912),
    target_image_size: tuple[int, int] = (256, 256),
    n_jobs: int = -1,
    logging_interval: int = 200,
) -> None:
    """Resize every atomic batch under ``input_dir`` into ``output_dir``.

    Args:
        input_dir: Root of the existing atomic batches (searched recursively;
            per-trial subdirectories are mirrored in the output).
        output_dir: Root of the resized copy. Must differ from ``input_dir``.
        source_image_size: (height, width) of one variant tile on disk.
        target_image_size: (height, width) to resize every tile to.
        n_jobs: joblib workers; -1 uses every available core.
        logging_interval: Print progress every this many atomic batches.
    """
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if input_dir == output_dir:
        raise ValueError("output_dir must differ from input_dir")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Leftovers of an interrupted previous run are never valid; remove them.
    for stale_path in output_dir.rglob(f"{TEMPORARY_PREFIX}atomicbatch*"):
        stale_path.unlink()

    frames_input_paths = sorted(input_dir.rglob("atomicbatch*_frames.mp4"))
    if not frames_input_paths:
        raise ValueError(f"No atomic batches found under {input_dir}")
    print(
        f"Found {len(frames_input_paths)} atomic batches under {input_dir}; "
        f"resizing {source_image_size} -> {target_image_size} into {output_dir}"
    )

    start_time = time()
    results = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(_resize_one_atomic_batch)(
            path, input_dir, output_dir, source_image_size, target_image_size
        )
        for path in frames_input_paths
    )
    counts = {"resized": 0, "skipped": 0}
    for done_index, result in enumerate(results, start=1):
        counts[result] += 1
        if done_index % logging_interval == 0 or done_index == len(
            frames_input_paths
        ):
            elapsed = time() - start_time
            print(
                f"{done_index}/{len(frames_input_paths)} done "
                f"({counts['resized']} resized, {counts['skipped']} already "
                f"present) in {elapsed:.0f} s",
                flush=True,
            )
    print("All done")


if __name__ == "__main__":
    import tyro

    tyro.cli(
        resize_atomic_batches,
        prog=f"python {Path(__file__).name}",
        description="Downscale an existing tree of atomic batches.",
    )
