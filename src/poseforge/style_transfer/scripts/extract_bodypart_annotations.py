"""Write leg-joint keypoint annotations for an ALREADY-extracted domain-A dataset.

This is the keypoint counterpart to ``extract_dataset.py --bodypart-masks-only``:
instead of building a new dataset, it reads the domain-A (synthetic NeuroMechFly)
images that already exist under ``<dataset_dir>/trainA`` and ``<dataset_dir>/testA``,
recovers each ``(trial, segment, subsegment, frame_index)`` from the filename, and
reads the leg-segment keypoints for exactly those frames from that subsegment's
``processed_simulation_data.h5``. No frames are reselected and no video is decoded,
so the annotations are guaranteed to be aligned, one-to-one, with the images (and
the per-part masks) already on disk.

The result is written as ``<dataset_dir>/annotations/trainA_bodyparts.npz`` and
``testA_bodyparts.npz`` in the same ``[number_of_frames, number_of_segments, 2, 2]``
layout as ``extract_dataset_bodypart.py`` (keys ``rel_paths`` / ``xy`` /
``segment_names`` / ``image_hw`` / ``source_paths``), with ``rel_paths`` matching the
images' paths relative to ``dataset_dir`` (for example ``trainA/<stem>.jpg``). That is
exactly what the CUT ``--joint_crop`` option expects for the ``legs_femurtibia`` /
``legs_tibiatarsus`` models.

Only the SYNTHETIC domain (A) is annotated: the leg-joint crop centers are read from
the simulation's own keypoints. The real spotlight domain (B) is never annotated here
-- its window is mirrored from the A crop at training time.

Example
-------
    python -u extract_bodypart_annotations.py \
        --dataset-dir   $WORK/$USER/poseforge/.../aymanns2022_multiprior_spotlight_dataset \
        --nmf-rendering-dir /scratch/$USER/poseforge/data/bulk_data \
        --num-workers 10
"""

import logging
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import tyro
from tqdm import tqdm

try:
    from poseforge.style_transfer.scripts.extract_dataset import _NMF_STEM_RE
    from poseforge.style_transfer.scripts.extract_dataset_bodypart import (
        DISTAL_CHILD_BY_SEGMENT,
        TARGET_SEGMENT_NAMES,
        AnnotationAccumulator,
        AnnotationSample,
    )
except ModuleNotFoundError:
    # Allows running this file directly as a script from this directory.
    from extract_dataset import _NMF_STEM_RE
    from extract_dataset_bodypart import (
        DISTAL_CHILD_BY_SEGMENT,
        TARGET_SEGMENT_NAMES,
        AnnotationAccumulator,
        AnnotationSample,
    )


# Dataset key holding the per-frame 2D keypoint positions of every fly segment,
# in the rendered frame's pixel coordinates (so no rescaling is needed for the
# synthetic domain). The attribute "keys" on this dataset lists the segment names
# in the same order as its second axis.
CAMERA_COORDS_KEY = "postprocessed/keypoint_pos/camera_coords"
# Fallback used only to recover the rendered image height/width cheaply (one read
# per simulation file) for the informational image_hw field.
SEGMENTATION_LABELS_KEY = "postprocessed/segmentation_labels"

# Domain-A image splits we annotate, mapped to the output NPZ's logical split name.
SPLIT_DIR_TO_SPLIT_NAME = {"trainA": "train", "testA": "test"}


def leg_endpoints_from_camera_coords(
    camera_coords_frame: np.ndarray,
    segment_names_in_h5: list[str],
) -> np.ndarray:
    """Build the [number_of_segments, 2, 2] endpoint array for one frame.

    ``camera_coords_frame`` is ``(number_of_keypoints, >= 2)`` and
    ``segment_names_in_h5`` names its rows. For every target leg segment we store
    its proximal point (``[:, 0, :]``, taken from that segment) and its distal point
    (``[:, 1, :]``, taken from the proximal point of its child segment). A point
    that is missing or non-finite is left as ``NaN`` so a single bad segment never
    invalidates the rest of the frame; at training time a frame whose chosen joint
    is ``NaN`` simply falls back to the mask centroid.
    """
    name_to_xy: dict[str, np.ndarray] = {}
    for row_index, segment_name in enumerate(segment_names_in_h5):
        name_to_xy[str(segment_name)] = np.asarray(
            camera_coords_frame[row_index, :2], dtype=np.float32
        )

    number_of_segments = len(TARGET_SEGMENT_NAMES)
    endpoints = np.full((number_of_segments, 2, 2), np.nan, dtype=np.float32)

    for segment_index, segment_name in enumerate(TARGET_SEGMENT_NAMES):
        proximal_point = name_to_xy.get(segment_name)
        child_segment_name = DISTAL_CHILD_BY_SEGMENT[segment_name]
        distal_point = name_to_xy.get(child_segment_name)
        if proximal_point is not None and np.isfinite(proximal_point).all():
            endpoints[segment_index, 0, :] = proximal_point
        if distal_point is not None and np.isfinite(distal_point).all():
            endpoints[segment_index, 1, :] = distal_point

    return endpoints


def _annotate_one_h5(
    h5_path: Path,
    jobs: list[tuple[int, str, str]],
) -> list[tuple[str, np.ndarray, tuple[int, int], str]]:
    """Return annotation tuples for every (frame_index, split_dir_name, stem) of one h5.

    Each returned tuple is ``(rel_path, xy, image_hw, source_path)``. Runs in a
    worker process; every h5 is independent. A frame whose keypoints cannot be
    read is skipped with a warning (its image keeps no annotation row, so the
    training loader falls back to the mask centroid for it).
    """
    needed_frame_indices = sorted({frame_index for frame_index, _, _ in jobs})

    try:
        with h5py.File(h5_path, "r") as h5_file:
            if CAMERA_COORDS_KEY not in h5_file:
                logging.warning(
                    f"{h5_path} has no '{CAMERA_COORDS_KEY}'; skipping its "
                    f"{len(jobs)} frame(s)."
                )
                return []
            camera_coords_dataset = h5_file[CAMERA_COORDS_KEY]
            segment_names_in_h5 = [
                str(name) for name in camera_coords_dataset.attrs["keys"].tolist()
            ]
            # Single sorted, de-duplicated fancy-index read instead of one slice
            # per frame.
            camera_coords_frames = np.asarray(camera_coords_dataset[needed_frame_indices])

            image_height, image_width = 0, 0
            if SEGMENTATION_LABELS_KEY in h5_file:
                segmentation_shape = h5_file[SEGMENTATION_LABELS_KEY].shape
                if len(segmentation_shape) >= 3:
                    image_height = int(segmentation_shape[1])
                    image_width = int(segmentation_shape[2])
    except (OSError, KeyError, IndexError, ValueError) as error:
        logging.warning(f"Failed to read {h5_path} ({error}); skipping its frames.")
        return []

    endpoints_by_frame: dict[int, np.ndarray] = {}
    for frame_index, camera_coords_frame in zip(needed_frame_indices, camera_coords_frames):
        endpoints_by_frame[frame_index] = leg_endpoints_from_camera_coords(
            camera_coords_frame, segment_names_in_h5
        )

    results: list[tuple[str, np.ndarray, tuple[int, int], str]] = []
    for frame_index, split_dir_name, stem in jobs:
        endpoints = endpoints_by_frame.get(frame_index)
        if endpoints is None:
            continue
        rel_path = f"{split_dir_name}/{stem}.jpg"
        results.append((rel_path, endpoints, (image_height, image_width), str(h5_path)))
    return results


def add_bodypart_annotations_to_dataset(
    dataset_dir: Path,
    nmf_rendering_dir: Path,
    num_workers: int,
) -> None:
    """Write leg-joint keypoint NPZs for the existing domain-A images.

    Mirrors ``extract_dataset.add_bodypart_masks_to_dataset``: it reads the
    existing domain-A image filenames, recovers each ``(trial, segment,
    subsegment, frame_index)``, and reads the keypoints for exactly those frames.
    A wrong ``nmf_rendering_dir`` fails loudly (missing h5 -> warning + skip); it
    cannot silently misalign.
    """
    jobs_by_h5: dict[Path, list[tuple[int, str, str]]] = defaultdict(list)
    images_by_split: dict[str, int] = {}
    total_images = 0
    unparsed = 0

    for split_dir_name in SPLIT_DIR_TO_SPLIT_NAME:
        image_dir = dataset_dir / split_dir_name
        if not image_dir.is_dir():
            logging.warning(f"Split directory {image_dir} does not exist; skipping it.")
            continue
        split_count = 0
        for image_path in sorted(image_dir.glob("*.jpg")):
            match = _NMF_STEM_RE.match(image_path.stem)
            if match is None:
                unparsed += 1
                logging.warning(f"Could not parse stem, skipping: {image_path.name}")
                continue
            h5_path = (
                nmf_rendering_dir
                / match["trial"]
                / match["segment"]
                / match["subsegment"]
                / "processed_simulation_data.h5"
            )
            jobs_by_h5[h5_path].append(
                (int(match["frame_idx"]), split_dir_name, image_path.stem)
            )
            split_count += 1
            total_images += 1
        images_by_split[split_dir_name] = split_count
        print(f"  {split_dir_name}: {split_count} domain-A images")

    if total_images == 0:
        raise FileNotFoundError(
            f"No parseable domain-A images under {dataset_dir}/trainA or /testA."
        )

    print(
        f"Reading leg-joint keypoints for {total_images} images across "
        f"{len(jobs_by_h5)} simulation files..."
    )

    accumulators = {
        split_dir_name: AnnotationAccumulator(
            split_name=SPLIT_DIR_TO_SPLIT_NAME[split_dir_name],
            domain_name="A",
            segment_names=TARGET_SEGMENT_NAMES,
        )
        for split_dir_name in SPLIT_DIR_TO_SPLIT_NAME
    }

    total_annotated = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(_annotate_one_h5, h5_path, jobs)
            for h5_path, jobs in jobs_by_h5.items()
        ]
        for future in tqdm(as_completed(futures), total=len(futures), disable=None):
            for rel_path, endpoints, image_hw, source_path in future.result():
                split_dir_name = rel_path.split("/", 1)[0]
                accumulators[split_dir_name].add(
                    AnnotationSample(
                        rel_path=rel_path,
                        xy=endpoints,
                        image_hw=image_hw,
                        source_path=source_path,
                    )
                )
                total_annotated += 1

    annotations_dir = dataset_dir / "annotations"
    for split_dir_name, accumulator in accumulators.items():
        output_path = annotations_dir / f"{split_dir_name}_bodyparts.npz"
        accumulator.save(output_path)

    print(
        f"Wrote keypoint annotations for {total_annotated}/{total_images} images."
    )
    if total_annotated < total_images:
        logging.warning(
            f"{total_images - total_annotated} image(s) got no annotation row "
            "(missing keypoints or unreadable h5). Those frames will fall back to "
            "the mask centroid during --joint_crop training."
        )
    if unparsed:
        logging.warning(f"{unparsed} image name(s) did not match the expected stem.")


@dataclass
class Config:
    """Command-line configuration for leg-joint annotation extraction."""

    # The already-extracted dataset root (the same DATASET_PATH the E3 models
    # train on). Must contain trainA/ and testA/ with domain-A (synthetic) images.
    dataset_dir: Path = Path(
        "/scratch/stimpfli/poseforge/clean_datasets/datasets/"
        "aymanns2022_pseudocolor_spotlight_dataset_gray"
    )
    # Directory of NeuroMechFly renderings holding the per-subsegment
    # processed_simulation_data.h5 files. MUST be the SAME tree this dataset was
    # extracted from, so trial/segment/subsegment in the image names resolve to
    # the right h5. (extract_dataset.py default is /scratch/$USER/poseforge/data/bulk_data.)
    nmf_rendering_dir: Path = Path("/scratch/stimpfli/poseforge/data/bulk_data")
    # Number of parallel worker processes (one simulation file per task).
    num_workers: int = os.cpu_count() or 1


def main(config: Config) -> None:
    print("Writing leg-joint keypoint annotations for existing domain-A images.")
    print(f"  dataset:        {config.dataset_dir}")
    print(f"  nmf renderings: {config.nmf_rendering_dir}")
    add_bodypart_annotations_to_dataset(
        dataset_dir=config.dataset_dir,
        nmf_rendering_dir=config.nmf_rendering_dir,
        num_workers=config.num_workers,
    )


if __name__ == "__main__":
    main(tyro.cli(Config))
