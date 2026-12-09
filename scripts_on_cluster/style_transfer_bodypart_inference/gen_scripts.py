"""Generate the SLURM scripts that stride + translate the E3 body-part dataset.

Two stages, one script per unit of work, as requested:

  1. PRE-STRIDE (CPU)  -- one job per fly. Keeps every STRIDE-th frame of that
     fly's subsegments and writes frame-aligned strided render + segment-id +
     labels h5 into STRIDED_BASEDIR. Memory-safe (only kept frames are read), so
     it does not hit the per-CPU RAM cap that OOM-killed the full-video runs.

  2. COMPOSE (GPU)     -- one job per (fly, variant). Loads that variant's six
     per-body-part generators once and composites every strided subsegment of the
     fly, writing one video per subsegment INTO the strided tree (so the extractor
     finds translated videos next to the strided h5). Variants are the viewer's
     index-aligned picks (variant k = each part's k-th checkpoint).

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
they are submitted.

Downstream: run atomic-batch extraction on STRIDED_BASEDIR with BOTH
--input-basedir and --nmf-sim-rendering-basedir pointing at it, and
--minimum-time-diff-frames 1 (the clips are already de-correlated).
"""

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

# Fly subset AND shard unit (one pre-stride job per fly; one compose job per
# (fly, variant)). Pose diversity for a style-invariance pretrain saturates well
# before "every fly", so this is the main lever on cost/storage. Edit to widen.
FLIES = [1, 2, 3, 4, 5]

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


def main() -> None:
    if not SELECTION_JSON.is_file():
        print(
            f"SELECTION_JSON not found: {SELECTION_JSON}\n"
            "Export your picks from the interactive viewer (Export selection) and "
            "save them there, or edit SELECTION_JSON at the top of this script."
        )
        sys.exit(1)
    num_variants = num_variants_from_selection(SELECTION_JSON)

    if list(script_output_dir.glob("*.run")):
        raise RuntimeError(
            f"Scripts already present in {script_output_dir}. Empty it manually to "
            "be explicit about which generated scripts to submit."
        )
    script_output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    prestride_template = template_prestride_path.read_text()
    compose_template = template_compose_path.read_text()

    prestride_names: list[str] = []
    compose_names: list[str] = []

    for fly in FLIES:
        glob = fly_trial_glob(fly)

        prestride_name = f"prestride_fly{fly}"
        prestride_script = (
            prestride_template
            .replace("<<<JOB_NAME>>>", prestride_name)
            .replace("<<<LOG_OUTPUT_FILE>>>", f"{log_dir}/{prestride_name}_%j.out")
            .replace("<<<INPUT_BASEDIR>>>", str(SIMULATIONS_BASEDIR))
            .replace("<<<OUTPUT_BASEDIR>>>", str(STRIDED_BASEDIR))
            .replace("<<<SIMULATION_NAME_GLOB>>>", glob)
            .replace("<<<STRIDE>>>", str(STRIDE))
            .replace("<<<SEED>>>", str(PRESTRIDE_SEED))
        )
        (script_output_dir / f"{prestride_name}.run").write_text(prestride_script)
        prestride_names.append(prestride_name)

        for variant in range(num_variants):
            compose_name = f"compose_fly{fly}_variant{variant:02d}"
            compose_script = (
                compose_template
                .replace("<<<JOB_NAME>>>", compose_name)
                .replace("<<<LOG_OUTPUT_FILE>>>", f"{log_dir}/{compose_name}_%j.out")
                .replace("<<<SELECTION_JSON>>>", str(SELECTION_JSON))
                .replace("<<<SIMULATIONS_BASEDIR>>>", str(STRIDED_BASEDIR))
                .replace("<<<OUTPUT_BASEDIR>>>", str(STRIDED_BASEDIR))
                .replace("<<<SIMULATION_NAME_GLOB>>>", glob)
                .replace("<<<VARIANT_INDEX>>>", str(variant))
                .replace("<<<OUTPUT_VIDEO_FILENAME>>>", OUTPUT_VIDEO_FILENAME)
                .replace("<<<SEED>>>", str(COMPOSE_SEED + variant))
            )
            (script_output_dir / f"{compose_name}.run").write_text(compose_script)
            compose_names.append(compose_name)

    def write_submit(path: Path, names: list[str], header_lines: list[str]) -> None:
        lines = ["#!/bin/bash"]
        lines += [f"# {line}" for line in header_lines]
        lines += ["set -euo pipefail", 'cd "$(dirname "$0")/batch_scripts"', ""]
        lines += [f"sbatch {name}.run" for name in names]
        path.write_text("\n".join(lines) + "\n")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)

    # Two separate submits: the CPU and GPU clusters share /work but not each
    # other's scheduler, so there is no cross-stage job dependency. Run compose
    # only after pre-stride has finished and the strided tree exists on /work.
    submit_prestride_path = this_dir / "submit_prestride.sh"
    submit_compose_path = this_dir / "submit_compose.sh"
    write_submit(
        submit_prestride_path, prestride_names,
        ["Stage 1 (CPU cluster): pre-stride, one job per fly. Run this FIRST."],
    )
    write_submit(
        submit_compose_path, compose_names,
        ["Stage 2 (GPU cluster): compose, one job per (fly, variant).",
         "Run ONLY after stage 1 has finished and the strided tree exists on",
         "/work (the two clusters share /work but not each other's scheduler)."],
    )

    n_prestride = len(FLIES)
    n_compose = len(FLIES) * num_variants
    print(
        f"Wrote {n_prestride} pre-stride + {n_compose} compose script(s) to "
        f"{script_output_dir}\n"
        f"  flies: {FLIES}\n"
        f"  variants (from {SELECTION_JSON.name}): {num_variants}\n"
        f"  stride: {STRIDE}  ->  strided tree: {STRIDED_BASEDIR}\n"
        f"Stage 1 (CPU cluster):  bash {submit_prestride_path.name}\n"
        f"Stage 2 (GPU cluster):  bash {submit_compose_path.name}  "
        "(after stage 1 finishes)\n"
        "Then extract atomic batches from STRIDED_BASEDIR with "
        "--minimum-time-diff-frames 1."
    )


if __name__ == "__main__":
    main()
