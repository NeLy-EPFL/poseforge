"""Check that every strided subsegment has every translated variant video.

SLURM kills a compose job that hits its time limit without any error in the
Python output, so a partial run is easy to miss until atomic-batch extraction
fails. Run this after the compose jobs finish (and before extraction):

    python check_compose_outputs.py                       # presence only
    python check_compose_outputs.py --check-frame-counts  # also compare frame
                                                          # counts with the h5

It reads the paths and fly list from ``gen_scripts.py``, prints the missing
videos per (trial, variant), and exits with status 1 if anything is missing, so
it can gate the extraction job (``python check_compose_outputs.py && ...``).
Missing videos are fixed by resubmitting the compose jobs (they skip finished
videos).
"""

import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import h5py

from gen_scripts import (
    FLIES,
    OUTPUT_VIDEO_FILENAME,
    SELECTION_JSON,
    STRIDED_BASEDIR,
    fly_trial_glob,
    num_variants_from_selection,
)

RENDER_FILENAME = "processed_nmf_sim_render_grayscale.mp4"
LABELS_FILENAME = "processed_simulation_data.h5"


def variant_filename(variant: int, num_variants: int) -> str:
    """Mirror of ``_variant_output_path`` in run_bodypart_tiled_inference."""
    base = Path(OUTPUT_VIDEO_FILENAME)
    if num_variants <= 1:
        return base.name
    return f"{base.stem}_variant{variant:02d}{base.suffix}"


def count_video_frames(video_path: Path) -> int:
    """Exact frame count via ffprobe (counts packets; does not decode)."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    return int(result.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check-frame-counts", action="store_true",
        help="Also check each video's frame count against the labels h5 "
        "(needs ffprobe; slower).",
    )
    arguments = parser.parse_args()

    num_variants = num_variants_from_selection(SELECTION_JSON)
    filenames = [variant_filename(v, num_variants) for v in range(num_variants)]

    subsegments: list[Path] = []
    for fly in FLIES:
        for trial_dir in sorted(STRIDED_BASEDIR.glob(fly_trial_glob(fly))):
            subsegments += sorted(
                path.parent for path in trial_dir.rglob(RENDER_FILENAME)
            )
    if not subsegments:
        raise SystemExit(f"No strided subsegments found under {STRIDED_BASEDIR}.")

    # (trial, variant) -> list of subsegments missing that variant's video.
    missing: dict[tuple[str, int], list[Path]] = defaultdict(list)
    wrong_frame_count: list[str] = []
    leftover_incomplete: list[Path] = []
    for subsegment in subsegments:
        trial = subsegment.relative_to(STRIDED_BASEDIR).parts[0]
        leftover_incomplete += sorted(subsegment.glob(".incomplete_*"))
        expected_frames = None
        if arguments.check_frame_counts:
            with h5py.File(subsegment / LABELS_FILENAME, "r") as handle:
                expected_frames = handle["postprocessed"][
                    "segmentation_labels"
                ].shape[0]
        for variant, filename in enumerate(filenames):
            video_path = subsegment / filename
            if not video_path.is_file():
                missing[(trial, variant)].append(subsegment)
            elif expected_frames is not None:
                actual_frames = count_video_frames(video_path)
                if actual_frames != expected_frames:
                    wrong_frame_count.append(
                        f"{video_path}: {actual_frames} frames, "
                        f"labels have {expected_frames}"
                    )

    total_expected = len(subsegments) * num_variants
    total_missing = sum(len(paths) for paths in missing.values())
    print(
        f"{len(subsegments)} subsegments x {num_variants} variants = "
        f"{total_expected} videos expected; {total_missing} missing."
    )
    for (trial, variant), paths in sorted(missing.items()):
        print(f"  {trial} variant{variant:02d}: {len(paths)} missing")
    if wrong_frame_count:
        print(f"{len(wrong_frame_count)} video(s) with a wrong frame count:")
        for line in wrong_frame_count:
            print(f"  {line}")
    if leftover_incomplete:
        print(
            f"{len(leftover_incomplete)} leftover .incomplete_* file(s) from "
            "killed writes (harmless; overwritten on resubmission)."
        )

    if total_missing or wrong_frame_count:
        print(
            "INCOMPLETE. Resubmit the compose jobs (finished videos are skipped). "
            "Delete any wrong-frame-count video first so it is redone."
        )
        sys.exit(1)
    print("All variant videos present.")


if __name__ == "__main__":
    main()
