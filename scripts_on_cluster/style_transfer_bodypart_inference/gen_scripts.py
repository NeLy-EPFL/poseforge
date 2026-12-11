"""Generate the SLURM scripts that stride + translate the E3 body-part dataset.

Two stages, one script per unit of work, as requested:

  1. PRE-STRIDE (CPU)  -- one job per fly. Keeps every STRIDE-th frame of that
     fly's subsegments and writes frame-aligned strided render + segment-id +
     labels h5 into STRIDED_BASEDIR. Memory-safe (only kept frames are read), so
     it does not hit the per-CPU RAM cap that OOM-killed the full-video runs.

  2. COMPOSE (GPU)     -- ONE SLURM job array, one task per (trial, variant). Loads that variant's six
     per-body-part generators once and composites every strided subsegment of the
     trial, writing one video per subsegment INTO the strided tree (so the
     extractor finds translated videos next to the strided h5). Variants are the
     viewer's index-aligned picks (variant k = each part's k-th checkpoint).
     Sharded per TRIAL, not per fly: a whole fly at ~1 second per frame exceeded
     the time limit and SLURM killed the jobs part-way. The trials are listed
     from the strided tree, so the compose scripts can only be generated after
     stage 1 has finished.

The number of variants is read from SELECTION_JSON (the interactive viewer's
export: each body part -> a list of chosen checkpoints), so it always matches your
picks.

The two stages run on DIFFERENT clusters (CPU for pre-stride, GPU for compose)
that share /work but not each other's scheduler, so they cannot use a job
dependency. Two separate submit scripts are emitted:

  * ``submit_prestride.sh`` -- run on the CPU cluster first.
  * ``submit_compose.sh``   -- run on the GPU cluster AFTER pre-stride has
    finished and the strided tree exists on /work.

Run this generator ON EITHER CLUSTER (where /work is mounted and SELECTION_JSON
exists), from this directory; the emitted ``.run`` scripts are identical wherever
they are submitted. Generate one stage at a time:

    python gen_scripts.py --stage prestride   # before stage 1
    python gen_scripts.py --stage compose     # after stage 1 has finished

Compose is resumable (finished videos are skipped), so after a partial run just
regenerate the compose scripts and resubmit; check completeness with
``check_compose_outputs.py``.

Downstream: run atomic-batch extraction on STRIDED_BASEDIR with BOTH
--input-basedir and --nmf-sim-rendering-basedir pointing at it, and
--minimum-time-diff-frames 1 (the clips are already de-correlated).
"""

import argparse
import json
import stat
import sys
from pathlib import Path

from poseforge.style_transfer.bodypart_tiled_inference import MODEL_ORDER

# -----------------------------------------------------------------------------
# Config -- verify these on the cluster before generating.
# -----------------------------------------------------------------------------
# Raw NeuroMechFly render tree (each subsegment holds the grayscale render, the
# segment-id video and processed_simulation_data.h5).
SIMULATIONS_BASEDIR = Path(
    "/work/upramdya/stimpfli/poseforge/data/nmf_rendering_aymanns2022"
)

# Where the strided clips + their translated videos live. One self-contained tree:
# pre-stride writes render/segment/h5 here, compose writes the translated videos
# here too, and extraction reads everything from here.
STRIDED_BASEDIR = Path(
    "/work/upramdya/stimpfli/poseforge/style_transfer/20261130_campaign"
    "/E3_bodypart_models/strided_x20"
)

# The interactive Pareto viewer's exported selection (each part -> list of picks).
SELECTION_JSON = Path(__file__).resolve().parent / "selected_variants.json"

# Keep every STRIDE-th frame. 20 turns ~1M redundant frames into ~50k decorrelated
# poses. The per-subsegment phase is randomized (deterministic from the path).
STRIDE = 20
PRESTRIDE_SEED = 0

# Seam-randomization seed for the compositor (reproducible per job).
COMPOSE_SEED = 1000

# Fly subset AND pre-stride shard unit (one pre-stride job per fly; one compose
# job per (trial, variant) of these flies). Pose diversity for a style-invariance pretrain saturates well
# before "every fly", so this is the main lever on cost/storage. Edit to widen.
FLIES = [1, 2, 3, 4, 5]

# Compose array settings. Per-task wall time: check the frame counts and time
# estimate this script prints (from the strided h5 files) before submitting.
COMPOSE_TIME_LIMIT = "08:00:00"
# Upper bound on array tasks running at once (the scheduler's "%" throttle).
COMPOSE_MAXIMUM_CONCURRENT_TASKS = 16
# Observed compose speed, used only for the printed time estimate.
COMPOSE_SECONDS_PER_FRAME = 1.1

# Output video filename written in each subsegment; the variant index is inserted
# before .mp4 (translated_bodypart_variant00.mp4, _variant01, ...), so an
# alphabetical sort -- how preextract discovers variants -- is variant order.
OUTPUT_VIDEO_FILENAME = "translated_bodypart.mp4"

# -----------------------------------------------------------------------------
this_dir = Path(__file__).resolve().parent
template_prestride_path = this_dir / "template_prestride.run"
template_compose_path = this_dir / "template_compose.run"
script_output_dir = this_dir / "batch_scripts"
log_dir = this_dir / "logs"


def fly_trial_glob(fly: int) -> str:
    """fnmatch glob on the top-level trial dir name selecting one fly's trials."""
    return f"BO_Gal4_fly{fly}_*"


def num_variants_from_selection(selection_path: Path) -> int:
    """Index-aligned variant count = min list length across parts (str -> 1)."""
    with open(selection_path) as handle:
        selection = json.load(handle)
    missing = [model for model in MODEL_ORDER if model not in selection]
    if missing:
        raise ValueError(
            f"{selection_path.name} is missing parts {missing}; it must map every "
            f"key in {MODEL_ORDER}."
        )
    counts = []
    for model in MODEL_ORDER:
        value = selection[model]
        counts.append(1 if isinstance(value, str) else len(value))
    return min(counts)


def list_strided_trials(fly: int) -> list[str]:
    """Top-level trial directory names of one fly in the strided tree."""
    return sorted(
        path.name for path in STRIDED_BASEDIR.glob(fly_trial_glob(fly))
        if path.is_dir()
    )


def write_submit(path: Path, names: list[str], header_lines: list[str]) -> None:
    lines = ["#!/bin/bash"]
    lines += [f"# {line}" for line in header_lines]
    lines += ["set -euo pipefail", 'cd "$(dirname "$0")/batch_scripts"', ""]
    lines += [f"sbatch {name}.run" for name in names]
    path.write_text("\n".join(lines) + "\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def refuse_if_scripts_exist(prefix: str) -> None:
    existing = sorted(script_output_dir.glob(f"{prefix}*.run")) + sorted(
        script_output_dir.glob(f"{prefix}*.txt")
    )
    if existing:
        raise RuntimeError(
            f"{len(existing)} {prefix}* file(s) already present in "
            f"{script_output_dir}. Delete them manually to be explicit about which "
            "generated scripts to submit."
        )


def generate_prestride() -> None:
    refuse_if_scripts_exist("prestride_")
    template = template_prestride_path.read_text()
    names: list[str] = []
    for fly in FLIES:
        name = f"prestride_fly{fly}"
        script = (
            template
            .replace("<<<JOB_NAME>>>", name)
            .replace("<<<LOG_OUTPUT_FILE>>>", f"{log_dir}/{name}_%j.out")
            .replace("<<<INPUT_BASEDIR>>>", str(SIMULATIONS_BASEDIR))
            .replace("<<<OUTPUT_BASEDIR>>>", str(STRIDED_BASEDIR))
            .replace("<<<SIMULATION_NAME_GLOB>>>", fly_trial_glob(fly))
            .replace("<<<STRIDE>>>", str(STRIDE))
            .replace("<<<SEED>>>", str(PRESTRIDE_SEED))
        )
        (script_output_dir / f"{name}.run").write_text(script)
        names.append(name)
    submit_path = this_dir / "submit_prestride.sh"
    write_submit(
        submit_path, names,
        ["Stage 1 (CPU cluster): pre-stride, one job per fly. Run this FIRST."],
    )
    print(
        f"Wrote {len(names)} pre-stride script(s) to {script_output_dir}\n"
        f"  flies: {FLIES}  stride: {STRIDE}  ->  {STRIDED_BASEDIR}\n"
        f"Stage 1 (CPU cluster):  bash {submit_path.name}\n"
        "When it has finished:   python gen_scripts.py --stage compose"
    )


def count_strided_frames(trial: str) -> int:
    """Total strided frames over a trial's subsegments (from h5 shapes only)."""
    import h5py  # local: only the compose stage needs it.

    total = 0
    for h5_path in (STRIDED_BASEDIR / trial).rglob("processed_simulation_data.h5"):
        with h5py.File(h5_path, "r") as handle:
            total += handle["postprocessed"]["segmentation_labels"].shape[0]
    return total


def generate_compose() -> None:
    if not SELECTION_JSON.is_file():
        print(
            f"SELECTION_JSON not found: {SELECTION_JSON}\n"
            "Export your picks from the interactive viewer (Export selection) and "
            "save them there, or edit SELECTION_JSON at the top of this script."
        )
        sys.exit(1)
    if not STRIDED_BASEDIR.is_dir():
        raise SystemExit(
            f"Strided tree {STRIDED_BASEDIR} does not exist: run stage 1 "
            "(pre-stride) first, then generate the compose scripts."
        )
    num_variants = num_variants_from_selection(SELECTION_JSON)
    refuse_if_scripts_exist("compose_")

    frames_by_trial: dict[str, int] = {}
    for fly in FLIES:
        trials = list_strided_trials(fly)
        if not trials:
            print(f"WARNING: no strided trials for fly {fly} in {STRIDED_BASEDIR}")
        for trial in trials:
            frames_by_trial[trial] = count_strided_frames(trial)
    if not frames_by_trial:
        raise SystemExit("No strided trials found; nothing to compose.")

    # One "trial variant" line per array task; task i reads line i + 1.
    task_lines = [
        f"{trial} {variant}"
        for trial in frames_by_trial
        for variant in range(num_variants)
    ]
    task_list_path = script_output_dir / "compose_tasks.txt"
    task_list_path.write_text("\n".join(task_lines) + "\n")

    script = (
        template_compose_path.read_text()
        .replace("<<<JOB_NAME>>>", "compose")
        .replace("<<<LAST_TASK_INDEX>>>", str(len(task_lines) - 1))
        .replace(
            "<<<MAXIMUM_CONCURRENT_TASKS>>>", str(COMPOSE_MAXIMUM_CONCURRENT_TASKS)
        )
        .replace("<<<TIME_LIMIT>>>", COMPOSE_TIME_LIMIT)
        .replace("<<<LOG_DIRECTORY>>>", str(log_dir))
        .replace("<<<TASK_LIST>>>", str(task_list_path))
        .replace("<<<SELECTION_JSON>>>", str(SELECTION_JSON))
        .replace("<<<STRIDED_BASEDIR>>>", str(STRIDED_BASEDIR))
        .replace("<<<OUTPUT_VIDEO_FILENAME>>>", OUTPUT_VIDEO_FILENAME)
        .replace("<<<SEED_BASE>>>", str(COMPOSE_SEED))
    )
    (script_output_dir / "compose_array.run").write_text(script)

    submit_path = this_dir / "submit_compose.sh"
    write_submit(
        submit_path, ["compose_array"],
        ["Stage 2 (GPU cluster): compose, ONE job array, one task per",
         "(trial, variant) listed in batch_scripts/compose_tasks.txt.",
         "Resumable: finished videos are skipped, so resubmitting after a",
         "timeout only redoes the missing ones."],
    )

    print("Strided frames per trial (each task composites one trial):")
    for trial, frames in frames_by_trial.items():
        hours = frames * COMPOSE_SECONDS_PER_FRAME / 3600
        print(f"  {trial}: {frames:7d} frames  ~{hours:5.1f} h")
    longest_trial = max(frames_by_trial, key=frames_by_trial.get)
    longest_hours = (
        frames_by_trial[longest_trial] * COMPOSE_SECONDS_PER_FRAME / 3600
    )
    limit_hours, limit_minutes, _ = (int(x) for x in COMPOSE_TIME_LIMIT.split(":"))
    print(
        f"Longest task: {longest_trial}, ~{longest_hours:.1f} h at "
        f"{COMPOSE_SECONDS_PER_FRAME} s/frame; time limit {COMPOSE_TIME_LIMIT}."
    )
    if longest_hours > limit_hours + limit_minutes / 60:
        print(
            "WARNING: some tasks will likely time out. Raise COMPOSE_TIME_LIMIT, "
            "or just resubmit the array afterwards (finished videos are skipped)."
        )
    print(
        f"Wrote batch_scripts/compose_array.run: {len(task_lines)} tasks "
        f"({len(frames_by_trial)} trials x {num_variants} variants), at most "
        f"{COMPOSE_MAXIMUM_CONCURRENT_TASKS} at once.\n"
        f"Stage 2 (GPU cluster):  bash {submit_path.name}\n"
        "Afterwards verify:      python check_compose_outputs.py\n"
        "Then extract atomic batches from STRIDED_BASEDIR with "
        "--minimum-time-diff-frames 1."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage", choices=["prestride", "compose"], required=True,
        help="Which stage's SLURM scripts to generate.",
    )
    arguments = parser.parse_args()
    script_output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    if arguments.stage == "prestride":
        generate_prestride()
    else:
        generate_compose()


if __name__ == "__main__":
    main()
