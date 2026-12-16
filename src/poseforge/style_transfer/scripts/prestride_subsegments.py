"""Write temporally-strided copies of NeuroMechFly simulation subsegments.

The style-transfer / atomic-batch pipeline only ever keeps ~1 frame in every
``minimum_time_diff_frames`` (de-correlation), yet the previous effort translated
*every* frame of each clip and then threw ~95% away -- which is both wasteful and
the direct cause of the CPU-RAM OOMs (``read_frames_from_video`` buffers the whole
video, and the output list buffers every composited frame).

This script does the subsampling up front, once, at the source. For each
subsegment it keeps every ``stride``-th frame (starting at a per-subsegment random
phase) and writes strided copies of the three things that must stay frame-aligned:

    processed_nmf_sim_render_grayscale.mp4   (the compose input)
    processed_nmf_sim_segment_id.mp4         (the routing input)
    processed_simulation_data.h5             (postprocessed/* subsampled by kept)

into a parallel output tree. Then the EXISTING compose and atomic-batch extraction
run unchanged on this tree (set ``minimum_time_diff_frames=1``, it is already
de-correlated), translating ~1/stride the frames with perfect label alignment.

Memory-safe by construction: only the kept frames are ever materialised. pvio's
reader seeks per requested frame, and h5py fancy-indexes, so peak RAM scales with
the number of kept frames, not the clip length.

The phase is deterministic from the subsegment's relative path + ``seed``, so
reruns are reproducible and independent subsegments get different phases.

Only ``postprocessed/*`` is carried over (that is all the atomic-batch extraction
reads). ``raw/*`` is the full untouched simulation (~1.6 GB of segmentation maps)
and is dropped unless ``--keep-raw`` is set.
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import tyro
from joblib import Parallel, delayed
from pvio.io import check_num_frames, read_frames_from_video, write_frames_to_video


@dataclass
class Config:
    """Configuration for strided subsegment extraction."""

    # Tree containing subsegment dirs (each with the render, segment-id and h5).
    input_basedir: Path
    # Where the strided mirror tree is written.
    output_basedir: Path

    # Keep every Nth frame.
    stride: int = 20
    # Seed for the deterministic per-subsegment phase offset.
    seed: int = 0

    # Restrict to subsegments whose top-level trial dir matches (shard by fly),
    # e.g. "BO_Gal4_fly1_*".
    simulation_name_glob: str = "*"

    render_filename: str = "processed_nmf_sim_render_grayscale.mp4"
    segment_filename: str = "processed_nmf_sim_segment_id.mp4"
    labels_filename: str = "processed_simulation_data.h5"
    # Extra per-frame videos to also stride (e.g. depth/normals), if ever needed.
    extra_video_filenames: list[str] = field(default_factory=list)

    # Carry the full-simulation raw/ group over verbatim (large). Off by default.
    keep_raw: bool = False
    # Parallel subsegments (-1 = all cores, 0 = serial).
    n_jobs: int = -1
    # Skip a subsegment whose output h5 already exists.
    overwrite: bool = False


def kept_indices(num_frames: int, stride: int, phase: int) -> list[int]:
    """Sorted kept frame indices: phase, phase+stride, ... < num_frames."""
    return list(range(phase % stride, num_frames, stride))


def phase_for(relative_path: str, stride: int, seed: int) -> int:
    """Deterministic phase in [0, stride) from the subsegment path and seed."""
    digest = hashlib.sha1(f"{seed}:{relative_path}".encode()).hexdigest()
    return int(digest, 16) % stride


def _subsample_group(
    src_group: h5py.Group, dst_group: h5py.Group, kept: list[int], num_frames: int
) -> None:
    """Recursively copy a group, slicing any dataset whose axis 0 == num_frames."""
    for key, value in src_group.attrs.items():
        dst_group.attrs[key] = value
    for key, item in src_group.items():
        if isinstance(item, h5py.Group):
            child = dst_group.create_group(key)
            _subsample_group(item, child, kept, num_frames)
        else:
            if item.ndim >= 1 and item.shape[0] == num_frames:
                data = item[kept]  # fancy index (kept is sorted) -> only kept rows
            else:
                data = item[()]
            dataset = dst_group.create_dataset(key, data=data, compression="gzip")
            for attr_key, attr_value in item.attrs.items():
                dataset.attrs[attr_key] = attr_value


def _write_strided_h5(
    src_path: Path,
    dst_path: Path,
    kept: list[int],
    num_frames: int,
    keep_raw: bool,
) -> None:
    """Write a strided copy of the labels h5 (postprocessed subsampled)."""
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        postprocessed = dst.create_group("postprocessed")
        _subsample_group(src["postprocessed"], postprocessed, kept, num_frames)
        # Guard against the silent-desync bug: a known per-frame array must now have
        # exactly len(kept) rows. If it doesn't, _subsample_group fell through to a full
        # copy and the labels would be misaligned with the strided videos.
        if "dof_angles" in postprocessed and postprocessed["dof_angles"].shape[0] != len(kept):
            raise RuntimeError(
                f"prestride failed to subsample postprocessed/dof_angles: got "
                f"{postprocessed['dof_angles'].shape[0]} rows, expected {len(kept)}. "
                "Image/label alignment cannot be guaranteed; aborting (fix the inputs)."
            )
        # Record what was kept; override the frame count.
        postprocessed.attrs["n_timesteps"] = len(kept)
        postprocessed.attrs["strided_kept_indices"] = np.asarray(kept, dtype=np.int64)
        postprocessed.attrs["stride_phase"] = int(kept[0]) if kept else 0
        postprocessed.attrs["stride"] = int(kept[1] - kept[0]) if len(kept) > 1 else 0
        if keep_raw and "raw" in src:
            src.copy("raw", dst)  # low-level copy, not materialised in Python


def process_subsegment(subsegment_dir: Path, config: Config) -> str:
    """Stride one subsegment into the output tree. Returns a status string."""
    relative = subsegment_dir.relative_to(config.input_basedir)
    output_dir = config.output_basedir / relative
    labels_src = subsegment_dir / config.labels_filename
    render_src = subsegment_dir / config.render_filename
    segment_src = subsegment_dir / config.segment_filename
    if not (labels_src.is_file() and render_src.is_file() and segment_src.is_file()):
        return f"SKIP (missing inputs): {relative}"
    if (output_dir / config.labels_filename).is_file() and not config.overwrite:
        return f"EXISTS: {relative}"

    with h5py.File(labels_src, "r") as handle:
        postprocessed = handle["postprocessed"]
        num_label_frames = int(postprocessed.attrs["n_timesteps"])
        # The per-frame postprocessed arrays are the source of truth for the label
        # frame count. If the n_timesteps attr disagrees with them, striding would
        # desync image vs label (exactly how the old campaigns broke), so fail loudly.
        for name in ("dof_angles", "keypoint_pos/camera_coords", "segmentation_labels"):
            if name in postprocessed and postprocessed[name].shape[0] != num_label_frames:
                return (
                    f"ERROR (label-count mismatch: n_timesteps={num_label_frames} but "
                    f"postprocessed/{name} has {postprocessed[name].shape[0]}): {relative}"
                )
    render_count = check_num_frames(render_src)
    segment_count = check_num_frames(segment_src)
    # kept indices must be valid for the shortest source so every read succeeds.
    num_kept_from = min(num_label_frames, render_count, segment_count)
    phase = phase_for(str(relative), config.stride, config.seed)
    kept = kept_indices(num_kept_from, config.stride, phase)
    if not kept:
        return f"SKIP (no frames kept): {relative}"
    # The videos AND the labels h5 must be strided by exactly these `kept` indices so
    # that image frame i and label frame i always refer to the same source frame.
    # Previously the h5 was keyed on min(), which left it full-length (unstrided) when
    # a video's frame count differed by even one -> silent image/label desync.
    count_note = ""
    if not (render_count == segment_count == num_label_frames):
        count_note = (
            f" [WARN counts differ: labels={num_label_frames}, render={render_count}, "
            f"segment={segment_count}; strided on common prefix]"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in (config.render_filename, config.segment_filename,
                     *config.extra_video_filenames):
        source = subsegment_dir / filename
        if not source.is_file():
            continue
        frames, fps = read_frames_from_video(source, frame_indices=kept)
        # Default encoding -- matches the rest of the repo and the pvio build on
        # the cluster env (poseforge-flygymv2), whose write_frames_to_video has no
        # ffmpeg_params kwarg.
        write_frames_to_video(output_dir / filename, frames, fps=fps)
        del frames
    # Pass the labels' OWN frame count so _subsample_group detects and strides every
    # per-frame postprocessed array by `kept` (not the min, which could miss them).
    _write_strided_h5(
        labels_src, output_dir / config.labels_filename, kept, num_label_frames,
        config.keep_raw,
    )
    return f"OK ({num_label_frames}->{len(kept)}, phase {phase}){count_note}: {relative}"


def main(config: Config) -> None:
    subsegment_dirs = sorted(
        path.parent
        for path in config.input_basedir.rglob(config.labels_filename)
        if fnmatch.fnmatch(
            path.parent.relative_to(config.input_basedir).parts[0],
            config.simulation_name_glob,
        )
    )
    if not subsegment_dirs:
        raise SystemExit(
            f"No {config.labels_filename} found under {config.input_basedir}."
        )
    print(f"Found {len(subsegment_dirs)} subsegment(s); stride {config.stride}.")

    if config.n_jobs == 0:
        results = [process_subsegment(d, config) for d in subsegment_dirs]
    else:
        results = Parallel(n_jobs=config.n_jobs)(
            delayed(process_subsegment)(d, config) for d in subsegment_dirs
        )
    for line in results:
        print(" ", line)
    kept_total = sum(1 for r in results if r.startswith("OK"))
    print(f"Done: {kept_total} strided, {len(results) - kept_total} skipped/existing.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(tyro.cli(Config))
