import os
import re
import h5py
import numpy as np
import pandas as pd
import logging
import imageio.v2 as imageio
import tyro
from shutil import copyfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from tqdm import tqdm
from pathlib import Path
from pvio.io import read_frames_from_video, check_num_frames


def _count_usable_nmf_frames(video_file: Path) -> tuple[Path, int, str]:
    """Return (video_file, num_usable_frames, status_tag) for one subsegment.

    A subsegment is "usable" only if it has BOTH a rendered video AND a
    matching `postprocessed/segmentation_labels` dataset in
    processed_simulation_data.h5. num_usable_frames is capped to the shorter
    of the two so we never index past either array. Failures return 0 frames
    with a tag explaining why; the caller logs and skips the subsegment so
    the downstream random pool only contains valid (video, frame_idx) tuples.
    """
    if not video_file.is_file():
        return (video_file, 0, "missing video")
    h5_path = video_file.parent / "processed_simulation_data.h5"
    if not h5_path.is_file():
        return (video_file, 0, "missing simulation h5 (no mask available)")
    try:
        with h5py.File(h5_path, "r") as h5_file:
            if "postprocessed/segmentation_labels" not in h5_file:
                return (video_file, 0, "h5 has no postprocessed/segmentation_labels")
            num_seg_frames = int(
                h5_file["postprocessed/segmentation_labels"].shape[0]
            )
    except (OSError, KeyError) as exc:
        return (video_file, 0, f"failed to read h5: {exc}")
    try:
        num_video_frames = check_num_frames(video_file)
    except Exception as exc:  # noqa: BLE001
        return (video_file, 0, f"failed to read video: {exc}")
    num_usable = min(num_video_frames, num_seg_frames)
    if num_usable <= 0:
        return (video_file, 0, "no usable frames")
    if num_seg_frames != num_video_frames:
        status = (
            f"capped to {num_usable} (video has {num_video_frames}, "
            f"h5 segmentation has {num_seg_frames})"
        )
    else:
        status = "ok"
    return (video_file, num_usable, status)


def list_nmf_simulations_and_num_frames(
    nmf_rendering_dir: Path, video_filename: str, num_workers: int
) -> dict[Path, int]:
    """Index NMF subsegments that have BOTH a rendered video AND matching
    foreground silhouettes in processed_simulation_data.h5.

    Subsegments that fail either check are reported as warnings and excluded
    from the returned pool. Because the random selection downstream draws
    only from this pool, requested frames are "replaced by another" implicitly
    -- the pool never contains an entry without a usable mask.
    """
    print("Indexing frames from NeuroMechFly simulation videos:")
    # Collect all candidate video files first, then validate (video frame
    # count + h5 segmentation length) in parallel.
    video_files = []
    for traj_dir in nmf_rendering_dir.iterdir():
        if not traj_dir.is_dir():
            continue
        for seg_dir in traj_dir.iterdir():
            if not seg_dir.is_dir() or not seg_dir.name.startswith("segment_"):
                continue
            for subseg_dir in seg_dir.iterdir():
                if not subseg_dir.is_dir() or not subseg_dir.name.startswith(
                    "subsegment_"
                ):
                    continue
                video_files.append(subseg_dir / video_filename)

    num_frames_dict: dict[Path, int] = {}
    skipped: list[tuple[Path, str]] = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_video = {
            executor.submit(_count_usable_nmf_frames, vf): vf for vf in video_files
        }
        for future in tqdm(
            as_completed(future_to_video), total=len(future_to_video), disable=None
        ):
            video_file, num_usable, status = future.result()
            if num_usable <= 0:
                skipped.append((video_file, status))
                continue
            if status != "ok":
                logging.warning(f"{video_file}: {status}")
            num_frames_dict[video_file] = num_usable

    for video_file, num_frames in num_frames_dict.items():
        print(f"  {video_file}: {num_frames} usable frames")
    for video_file, status in skipped:
        logging.warning(f"Skipping {video_file.parent}: {status}")
    if skipped:
        print(
            f"Excluded {len(skipped)} subsegment(s) from the NMF pool due to "
            "missing or invalid video/mask data."
        )
    return num_frames_dict


def list_spotlight_recordings_and_num_frames(
    spotlight_recordings_dir: Path,
) -> dict[Path, int]:
    print("Indexing frames from Spotlight recordings:")
    num_frames_dict = {}
    for trial_dir in spotlight_recordings_dir.iterdir():
        if not trial_dir.is_dir():
            continue
        flip_label_file = trial_dir / "predicted_flip_labels.csv"
        df = pd.read_csv(flip_label_file)
        df = df[df["predicted_label"] == "not flipped"]
        num_frames_dict[trial_dir] = len(df)
        print(f"  {trial_dir}: {num_frames_dict[trial_dir]} frames")
    return num_frames_dict


# Body-part groupings for per-part silhouette masks, validated 2026-11-30
# against the NeuroMechFly segmentation body ids (0 = background). Halteres are
# grouped with the thorax; the wings are their own part.
BODYPART_ID_GROUPS: dict[str, list[int]] = {
    # head, rostrum, haustellum, eyes, antennae (pedicel/funiculus/arista)
    "head": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    # c_thorax + left/right halteres
    "thorax": [1, 20, 21],
    # c_abdomen12/3/4/5/6
    "abdomen": [13, 14, 15, 16, 17],
    # left/right wing
    "wings": [18, 19],
    # all coxa / trochanterfemur / tibia / tarsus1-5 across the 6 legs
    "legs": list(range(22, 70)),
}


def _write_bodypart_masks(seg: np.ndarray, output_dir: Path, stem: str) -> None:
    """Write one binary per-part mask (trainA_<part>_mask/<stem>.png) per group."""
    for part_name, part_ids in BODYPART_ID_GROUPS.items():
        part_mask = np.isin(seg, part_ids).astype(np.uint8) * 255
        part_dir = output_dir.parent / f"{output_dir.name}_{part_name}_mask"
        part_dir.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(part_dir / f"{stem}.png", part_mask)


# Pattern for an extracted domain-A image stem:
#   "{trial}_{segment_NNN}_{subsegment_NNN}_frame_{NNNNNN}"
# used to recover (trial, segment, subsegment, frame_idx) from an existing
# image so per-part masks can be added in strict alignment with that image
# (no frame reselection).
_NMF_STEM_RE = re.compile(
    r"^(?P<trial>.+)_(?P<segment>segment_\d+)_(?P<subsegment>subsegment_\d+)"
    r"_frame_(?P<frame_idx>\d+)$"
)


def _extract_one_nmf_video(
    video_path: Path,
    specs: list[tuple[int, Path]],
    write_bodypart_masks: bool = False,
) -> tuple[int, int]:
    """Extract every selected frame (and mask) for a single NMF video.

    Runs in a worker process; everything it touches is independent of the
    other videos. Returns (num_pairs_written, num_pairs_skipped). A "pair" is
    an aligned (image, mask) -- if we cannot produce one, we write neither,
    so the dataset class can safely assume that every entry in trainA/ has a
    matching entry in trainA_mask/. write_bodypart_masks also writes one
    per-part mask directory (trainA_<part>_mask/) per BODYPART_ID_GROUPS group.
    """
    frame_indices = [frame_idx for frame_idx, _ in specs]
    frames, fps = read_frames_from_video(video_path, frame_indices)
    frames_dict = {idx: frame for idx, frame in zip(frame_indices, frames)}

    # Load the per-pixel segmentation labels from the simulation h5 once per
    # video. "postprocessed/segmentation_labels" is integer-labelled with
    # 0=background and body ids 1..69 (see BODYPART_ID_GROUPS), aligned with the
    # rendered video frames. Read all needed frames in a single sorted,
    # de-duplicated fancy-index call instead of one slice per frame.
    h5_path = video_path.parent / "processed_simulation_data.h5"
    segs_dict: dict[int, np.ndarray] = {}
    if h5_path.is_file():
        unique_sorted = sorted(set(frame_indices))
        try:
            with h5py.File(h5_path, "r") as h5_file:
                seg_dataset = h5_file["postprocessed/segmentation_labels"]
                segs = np.asarray(seg_dataset[unique_sorted])
            for frame_idx, seg in zip(unique_sorted, segs):
                segs_dict[frame_idx] = seg
        except (OSError, KeyError, IndexError, ValueError) as exc:
            logging.warning(
                f"Failed to read masks from {h5_path} ({exc}); all frames "
                "from this video will be skipped to preserve the image-mask "
                "pairing invariant."
            )
    else:
        logging.warning(
            f"Expected segmentation h5 file {h5_path} does not exist; all "
            "frames from this video will be skipped to preserve the "
            "image-mask pairing invariant."
        )

    trial, segment_id, subsegment_id = str(video_path.parent).split("/")[-3:]
    num_written = 0
    num_skipped = 0
    for frame_idx, output_dir in specs:
        if frame_idx not in segs_dict:
            # No matching segmentation: do NOT write the image either. The
            # downstream dataset class assumes "image present iff mask present".
            logging.warning(
                f"Skipping {video_path} frame {frame_idx}: no mask available."
            )
            num_skipped += 1
            continue
        stem = f"{trial}_{segment_id}_{subsegment_id}_frame_{frame_idx:06d}"
        seg = segs_dict[frame_idx]

        output_dir.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(output_dir / f"{stem}.jpg", frames_dict[frame_idx])

        mask_dir = output_dir.parent / f"{output_dir.name}_mask"
        mask_dir.mkdir(parents=True, exist_ok=True)
        silhouette = (seg != 0).astype(np.uint8) * 255
        imageio.imwrite(mask_dir / f"{stem}.png", silhouette)

        if write_bodypart_masks:
            _write_bodypart_masks(seg, output_dir, stem)

        num_written += 1
    return num_written, num_skipped


def _add_bodypart_masks_for_h5(
    h5_path: Path, jobs: list[tuple[int, Path, str]]
) -> int:
    """Write per-part masks for every (frame_idx, image_dir, stem) of one h5."""
    frame_indices = sorted({frame_idx for frame_idx, _, _ in jobs})
    try:
        with h5py.File(h5_path, "r") as h5_file:
            seg_dataset = h5_file["postprocessed/segmentation_labels"]
            segs = np.asarray(seg_dataset[frame_indices])
    except (OSError, KeyError, IndexError, ValueError) as exc:
        logging.warning(f"Failed to read {h5_path} ({exc}); skipping its frames.")
        return 0
    seg_by_idx = {frame_idx: seg for frame_idx, seg in zip(frame_indices, segs)}
    num_written = 0
    for frame_idx, image_dir, stem in jobs:
        seg = seg_by_idx.get(frame_idx)
        if seg is None:
            continue
        _write_bodypart_masks(seg, image_dir, stem)
        num_written += 1
    return num_written


def add_bodypart_masks_to_dataset(
    output_dir: Path, nmf_rendering_dir: Path, num_workers: int
) -> None:
    """Add per-part masks to an ALREADY-extracted dataset, in strict alignment.

    Rather than reselecting frames (which would silently misalign if the video
    pool changed), this reads the existing domain-A image filenames, recovers
    each (trial, segment, subsegment, frame_idx), and writes the per-part masks
    for exactly those frames. Only the simulation h5 is read -- no video decode.
    """
    jobs_by_h5: dict[Path, list[tuple[int, Path, str]]] = defaultdict(list)
    total_images = 0
    unparsed = 0
    for split_name in ("trainA", "testA"):
        image_dir = output_dir / split_name
        if not image_dir.is_dir():
            continue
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
                (int(match["frame_idx"]), image_dir, image_path.stem)
            )
            total_images += 1

    if total_images == 0:
        raise FileNotFoundError(
            f"No parseable domain-A images under {output_dir}/trainA or /testA."
        )
    print(
        f"Writing per-part masks for {total_images} images across "
        f"{len(jobs_by_h5)} simulation files "
        f"(parts: {', '.join(BODYPART_ID_GROUPS)})..."
    )
    total_written = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(_add_bodypart_masks_for_h5, h5_path, jobs)
            for h5_path, jobs in jobs_by_h5.items()
        ]
        for future in tqdm(as_completed(futures), total=len(futures), disable=None):
            total_written += future.result()
    print(f"Wrote per-part masks for {total_written}/{total_images} images.")
    if unparsed:
        logging.warning(f"{unparsed} image name(s) did not match the expected stem.")


def extract_nmf_simulation_frames_from_specs(
    frame_specs: list[tuple[Path, int, Path]],
    num_workers: int,
    write_bodypart_masks: bool = False,
):
    """Extract frames from NeuroMechFly simulation videos based on spec
    list (defined below).

    Args:
        frame_specs (list[tuple[Path, int, Path]]): A list of tuples, each
            containing (i) the video path, (ii) frame index, and (iii)
            directory under which the frame should be stored.
        num_workers (int): Number of worker processes to fan videos out to.
        write_bodypart_masks (bool): Also write per-body-part masks alongside
            each image and silhouette.
    """
    # Sort selected frames by video and frame idx within video
    specs_by_video = defaultdict(list)  # video_path -> list of (frame_idx, output_dir)
    for video_path, frame_idx, output_dir in frame_specs:
        specs_by_video[video_path].append((frame_idx, output_dir))
    for key, val in specs_by_video.items():
        specs_by_video[key] = sorted(val, key=lambda x: x[0])

    # Extract frames. Each video is fully independent, and the work (video
    # decode + JPEG/PNG encode) is CPU bound, so fan the videos out across
    # worker processes.
    print("Extracting frames from NeuroMechFly simulation videos...")
    items = list(specs_by_video.items())
    total_written = 0
    total_skipped = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(
                _extract_one_nmf_video,
                video_path,
                specs,
                write_bodypart_masks,
            )
            for video_path, specs in items
        ]
        for future in tqdm(
            as_completed(futures), total=len(futures), disable=None
        ):
            num_written, num_skipped = future.result()
            total_written += num_written
            total_skipped += num_skipped
    print(
        f"NMF extraction: wrote {total_written} image+mask pairs"
        + (f", skipped {total_skipped} due to mask failures" if total_skipped else "")
        + "."
    )
    if total_skipped:
        logging.warning(
            f"{total_skipped} NMF frame(s) were skipped at extraction time even "
            "though the upstream listing marked them usable. The output dataset "
            "is short by that many frames; re-run with a different --random_seed "
            "to draw replacements from the same pool, or investigate the warnings "
            "above to find the responsible video(s)."
        )


def extract_spotlight_recording_frames_from_specs(
    frame_specs: list[tuple[Path, int, Path]], num_workers: int
):
    """Extract frames from Spotlight recordings based on spec list (defined
    below).

    Args:
        frame_specs (list[tuple[Path, int, Path]]): A list of tuples, each
            containing (i) the video path, (ii) frame index, and (iii)
            directory under which the frame should be stored.
        num_workers (int): Number of I/O worker threads for the file copies.
    """
    # Sort selected frames by video and frame idx within video
    specs_by_subsegment = defaultdict(
        list
    )  # video_path -> list of (frame_idx, output_dir)
    for video_path, frame_idx, output_dir in frame_specs:
        specs_by_subsegment[video_path].append((frame_idx, output_dir))
    for key, val in specs_by_subsegment.items():
        specs_by_subsegment[key] = sorted(val, key=lambda x: x[0])

    # Build the full list of (src, dst) copy jobs, then run them in a thread
    # pool (pure file I/O, so threads are enough and avoid pickling overhead).
    print("Extracting frames from Spotlight recordings...")
    copy_jobs = []  # list of (input_path, output_path)
    for trial_dir, specs in specs_by_subsegment.items():
        dataframe = pd.read_csv(trial_dir / "predicted_flip_labels.csv")
        dataframe = dataframe[dataframe["predicted_label"] == "not flipped"]
        for frame_idx_among_selection, out_dir in specs:
            row = dataframe.iloc[frame_idx_among_selection]
            image_filename = row["image"]
            input_path = trial_dir / "all" / image_filename
            output_path = out_dir / f"{trial_dir.name}_{image_filename}"
            out_dir.mkdir(parents=True, exist_ok=True)
            copy_jobs.append((input_path, output_path))

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(copyfile, src, dst) for src, dst in copy_jobs
        ]
        for future in tqdm(
            as_completed(futures), total=len(futures), disable=None
        ):
            future.result()


@dataclass
class Config:
    """Command-line configuration for dataset extraction."""

    # Directory of NeuroMechFly simulation renderings (the simulated data),
    # generated by poseforge/neuromechfly/scripts/run_simulation.py.
    nmf_rendering_dir: Path = Path("/scratch/stimpfli/poseforge/data/bulk_data")
    # Directory of recorded Spotlight images.
    spotlight_recordings_dir: Path = Path(
        "/scratch/stimpfli/poseforge/behavior_images/spotlight_aligned_and_cropped"
    )
    # Output directory for the extracted training images.
    output_dir: Path = Path(
        "/scratch/stimpfli/poseforge/clean_datasets/datasets/aymanns2022_pseudocolor_spotlight_dataset_gray"
    )
    # Name of the rendered video file inside each NMF subsegment directory.
    video_filename: str = "processed_nmf_sim_render_grayscale.mp4"
    # Number of parallel workers (processes for decode/encode, threads for I/O).
    num_workers: int = os.cpu_count() or 1
    # Random seed for reproducible frame selection.
    random_seed: int = 42
    # Also write per-body-part masks (trainA_<part>_mask/) for domain A, used by
    # the per-body-part experiment (E3).
    write_bodypart_masks: bool = False
    # Only (re)write per-part masks for an already-extracted dataset, derived
    # from the existing domain-A image filenames (no video decode, no frame
    # reselection -- masks are guaranteed aligned to the images on disk). Needs
    # nmf_rendering_dir and output_dir to point at the existing dataset.
    bodypart_masks_only: bool = False


def main(config: Config):
    nmf_rendering_dir = config.nmf_rendering_dir
    spotlight_recordings_dir = config.spotlight_recordings_dir
    output_dir = config.output_dir
    video_filename = config.video_filename
    num_workers = config.num_workers

    # Fast path: only add per-part masks to an already-extracted dataset,
    # aligned to the images on disk. No frame selection or video decode.
    if config.bodypart_masks_only:
        add_bodypart_masks_to_dataset(output_dir, nmf_rendering_dir, num_workers)
        return

    # Fix random state for reproducibility
    np.random.seed(config.random_seed)

    # Define number of frames to extract
    num_frames_config = {
        "train": {"nmf_simulation": 20000, "spotlight_recording": 20000},
        "val": {"nmf_simulation": 100, "spotlight_recording": 100},
    }

    # Index number of frames in each trial/recording
    # NMF simulation
    nmf_num_frames = list_nmf_simulations_and_num_frames(
        nmf_rendering_dir, video_filename, num_workers
    )
    print("NMF Simulation Video Frames:")
    for video, num_frames in nmf_num_frames.items():
        print(f"  {video}: {num_frames} frames")

    # Spotlight recordings
    spotlight_num_frames = list_spotlight_recordings_and_num_frames(
        spotlight_recordings_dir
    )

    # Randomly select frames
    nmf_frame_configs = []
    for trial, num_frames in nmf_num_frames.items():
        nmf_frame_configs.extend([(trial, i) for i in range(num_frames)])
    spotlight_frame_configs = []
    for trial, num_frames in spotlight_num_frames.items():
        spotlight_frame_configs.extend([(trial, i) for i in range(num_frames)])
    total_num_nmf_frames_requested = (
        num_frames_config["train"]["nmf_simulation"]
        + num_frames_config["val"]["nmf_simulation"]
    )
    total_num_spotlight_frames_requested = (
        num_frames_config["train"]["spotlight_recording"]
        + num_frames_config["val"]["spotlight_recording"]
    )
    if len(nmf_frame_configs) < total_num_nmf_frames_requested:
        raise ValueError(
            f"Not enough NeuroMechFly simulation frames available: "
            f"requested {num_frames_config['train']['nmf_simulation']} training frames "
            f"and {num_frames_config['val']['nmf_simulation']} validation frames, "
            f"but only {len(nmf_frame_configs)} frames are available."
        )
    if len(spotlight_frame_configs) < total_num_spotlight_frames_requested:
        raise ValueError(
            f"Not enough Spotlight recording frames available: "
            f"requested {num_frames_config['train']['spotlight_recording']} training "
            f"frames and {num_frames_config['val']['spotlight_recording']} validation, "
            f"frames, but only {len(spotlight_frame_configs)} frames are available."
        )
    np.random.shuffle(nmf_frame_configs)
    np.random.shuffle(spotlight_frame_configs)
    selected_frame_specs = {
        "train": {"nmf_simulation": [], "spotlight_recording": []},
        "val": {"nmf_simulation": [], "spotlight_recording": []},
    }
    for dataset_type, specs in [
        ("nmf_simulation", nmf_frame_configs),
        ("spotlight_recording", spotlight_frame_configs),
    ]:
        num_train = num_frames_config["train"][dataset_type]
        num_val = num_frames_config["val"][dataset_type]
        train_selection = specs[:num_train]
        val_selection = specs[num_train : num_train + num_val]
        selected_frame_specs["train"][dataset_type] = train_selection
        selected_frame_specs["val"][dataset_type] = val_selection

    # Create file structure as expected by CUT
    dataset_type_to_cut_dataset_type = {"train": "train", "val": "test"}
    # NeuroMechFly simulation
    nmf_specs = []
    for dataset_type in ["train", "val"]:
        dataset_type_ = dataset_type_to_cut_dataset_type[dataset_type]
        for path, frame_idx in selected_frame_specs[dataset_type]["nmf_simulation"]:
            img_out_dir = output_dir / f"{dataset_type_}A"
            nmf_specs.append((path, frame_idx, img_out_dir))
    extract_nmf_simulation_frames_from_specs(
        nmf_specs,
        num_workers,
        write_bodypart_masks=config.write_bodypart_masks,
    )

    # Spotlight recordings
    spotlight_specs = []
    for dataset_type in ["train", "val"]:
        dataset_type_ = dataset_type_to_cut_dataset_type[dataset_type]
        for path, frame_idx in selected_frame_specs[dataset_type][
            "spotlight_recording"
        ]:
            img_out_dir = output_dir / f"{dataset_type_}B"
            spotlight_specs.append((path, frame_idx, img_out_dir))
    extract_spotlight_recording_frames_from_specs(spotlight_specs, num_workers)


if __name__ == "__main__":
    main(tyro.cli(Config))
