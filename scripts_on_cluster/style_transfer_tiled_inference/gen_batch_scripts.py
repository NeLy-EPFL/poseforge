"""Generate SLURM batch scripts that style-transfer the trainA simulation
renders with the 8 selected CUT checkpoints, producing the per-variant videos
that `preextract_atomic_batches.py` turns into the contrastive / joint dataset.

What changed vs. the old version (flagged in the scoring-session handoff):
  - Checkpoints are no longer hardcoded: the 8 selected models are read from
    `selected_style_transfer_models.json` (authoritative, best-first).
  - Each model is dispatched to the correct runner by its `condition`:
        imageonly -> run_tiled_inference_all_simulations.py      (single gray video)
        allpriors -> run_multiprior_tiled_inference_all_simulations.py (stacked buffers)
  - ONE job per checkpoint (8 jobs), each translating every subsegment of the
    trials matching TRIAL_GLOB under SIMULATIONS_BASEDIR. Both runners take that
    glob as --simulation-name-glob (filtering on the top-level trial dir name),
    so the sweep is restricted to a representative subset of trials instead of
    the whole tree. --no-override makes a job resumable, so a timeout just needs
    a resubmit rather than a fine-grained per-trial split.

It also writes `variant_video_stems.json`: the 8 `translated_<run>_epoch<epoch>`
video stems in rank order. Feed that list as the `models` argument of
preextract so the atomic batches pick up exactly these 8 variants, in order
(atomic_batch_n_variants then takes the first N).

Run this ON THE CLUSTER (where /work is mounted) from the repo root so the
trial-directory discovery sees the real simulation tree.
"""

import json
import sys
from pathlib import Path


# -----------------------------------------------------------------------------
# Config — verify these three paths on the cluster before generating.
# -----------------------------------------------------------------------------
# trainA simulation renders (the CUT domain-A set). Reusing CUT's own training
# renders is intentional: the downstream model consumes (styled frame, sim
# label), and the labels come from each subsegment's processed_simulation_data.h5
# indexed by frame — never from CUT's crop extraction — so CUT overfitting only
# makes these frames MORE faithful, not less. Each subsegment here holds the
# grayscale render plus the shading/depth/normals/segment_id buffers (allpriors)
# and processed_simulation_data.h5 (912x912 seg + 32x3 keypoints).
SIMULATIONS_BASEDIR = Path(
    "/work/upramdya/stimpfli/poseforge/data/nmf_rendering_aymanns2022"
)

# Where the translated per-variant videos go. Keep this dedicated to this
# campaign so the 8 variants of every subsegment live side by side (preextract
# globs subsegment_* under here and expects all 8 videos present).
STYLED_OUTPUT_BASEDIR = Path(
    "/work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions"
    "/tiled_translated_videos"
)

# Trial subset. This fnmatch glob matches the top-level trial directory name
# (e.g. "BO_Gal4_fly1_trial001") and is passed straight to BOTH runners as
# --simulation-name-glob, so each one-job-per-checkpoint run only translates
# subsegments of the matching trials. It also drives the discovery count below.
# "BO_Gal4_fly[1-4]_*" restricts the sweep to flies 1-4 (the trials the old
# cropped256 contrastive run used) — a style-invariance pretrain needs pose
# diversity, which saturates well before "every experiment", so this is the main
# lever for cutting inference + storage. Widen to "BO_Gal4_*" for the full tree.
TRIAL_GLOB = "BO_Gal4_fly[1-4]_*"

# Input video for the image-only models (also the multiprior "image" buffer, so
# it is guaranteed present in every eligible subsegment of this campaign).
IMAGEONLY_INPUT_VIDEO = "processed_nmf_sim_render_grayscale.mp4"

# Base seed for seam randomization; each job gets BASE_SEED + rank so seams
# differ across variants but stay reproducible per job.
BASE_SEED = 1000

# -----------------------------------------------------------------------------
# Paths (relative to this script's directory inside the repo).
# -----------------------------------------------------------------------------
this_dir = Path(__file__).resolve().parent
selection_json_path = this_dir / "selected_style_transfer_models.json"
template_imageonly_path = this_dir / "template_imageonly.run"
template_multiprior_path = this_dir / "template_multiprior.run"
script_output_dir = this_dir / "batch_scripts"
log_dir = this_dir / "logs"
variant_stems_out_path = this_dir / "variant_video_stems.json"

RUNNER_TEMPLATE_BY_CONDITION = {
    "imageonly": template_imageonly_path,
    "allpriors": template_multiprior_path,
}


def variant_video_stem(rank: int, run: str, epoch: int) -> str:
    """Rank-prefixed variant stem: translated_rank<NN>_<run>_epoch<epoch>.

    The rank prefix is zero-padded so that an ALPHABETICAL sort of the styled
    videos (which is exactly how preextract_atomic_batches.py discovers variants)
    equals best-first rank order. The contrastive loader takes the first N stored
    variants as "best first", so this makes `atomic_batch_n_variants < 8` pick the
    top-N checkpoints instead of whatever sorts first by run name.
    """
    return f"translated_rank{int(rank):02d}_{run}_epoch{int(epoch)}"


def discover_trial_dirs() -> list[Path]:
    if not SIMULATIONS_BASEDIR.is_dir():
        print(
            f"SIMULATIONS_BASEDIR does not exist: {SIMULATIONS_BASEDIR}\n"
            "Edit the config at the top of this script (are you on the cluster?)."
        )
        sys.exit(1)
    trial_dirs = sorted(p for p in SIMULATIONS_BASEDIR.glob(TRIAL_GLOB) if p.is_dir())
    if not trial_dirs:
        print(f"No trial directories matching {TRIAL_GLOB!r} under {SIMULATIONS_BASEDIR}")
        sys.exit(1)
    return trial_dirs


def make_run_script(template_str: str, model: dict) -> None:
    run = model["run"]
    epoch = int(model["epoch"])
    rank = int(model["rank"])
    checkpoint_path = model["checkpoint_path"]

    # One job per checkpoint: point both basedirs at the full tree.
    sim_basedir = str(SIMULATIONS_BASEDIR)
    out_basedir = str(STYLED_OUTPUT_BASEDIR)
    output_video_filename = variant_video_stem(rank, run, epoch) + ".mp4"

    job_name = f"tiled_rank{rank:02d}_{run}_epoch{epoch}"
    seed = BASE_SEED + rank

    script_str = (
        template_str
        .replace("<<<NAME>>>", job_name)
        .replace("<<<STDOUT_STDERR_FILE>>>", f"{log_dir}/{job_name}")
        .replace("<<<CHECKPOINT_PATH>>>", str(checkpoint_path))
        .replace("<<<SIMULATIONS_BASEDIR>>>", sim_basedir)
        .replace("<<<OUTPUT_BASEDIR>>>", out_basedir)
        .replace("<<<INPUT_VIDEO_FILENAME>>>", IMAGEONLY_INPUT_VIDEO)
        .replace("<<<OUTPUT_VIDEO_FILENAME>>>", output_video_filename)
        .replace("<<<SIMULATION_NAME_GLOB>>>", TRIAL_GLOB)
        .replace("<<<SEED>>>", str(seed))
    )

    script_path = script_output_dir / f"{job_name}.run"
    script_path.write_text(script_str)


def main() -> None:
    # Load the authoritative selection (best-first).
    with open(selection_json_path) as f:
        selection = json.load(f)
    models = selection["models"]
    print(f"Loaded {len(models)} selected checkpoints from {selection_json_path.name}")

    # Refuse to overwrite a previous generation: be explicit about what runs.
    if list(script_output_dir.glob("*.run")):
        raise RuntimeError(
            f"Batch scripts already present in {script_output_dir}. Empty it "
            "manually to be explicit about which generated scripts to submit."
        )
    script_output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Load templates once.
    templates = {
        condition: path.read_text()
        for condition, path in RUNNER_TEMPLATE_BY_CONDITION.items()
    }

    trial_dirs = discover_trial_dirs()
    print(
        f"Found {len(trial_dirs)} trial(s) under {SIMULATIONS_BASEDIR}; "
        "generating ONE job per checkpoint over all of them."
    )

    n_written = 0
    for model in models:
        condition = model["condition"]
        if condition not in templates:
            raise ValueError(
                f"Unknown condition {condition!r} for rank {model['rank']}; "
                f"expected one of {sorted(templates)}."
            )
        make_run_script(templates[condition], model)
        n_written += 1

    # Canonical variant-video stem list (rank order) for preextract's `models`.
    variant_stems = [
        variant_video_stem(m["rank"], m["run"], m["epoch"])
        for m in sorted(models, key=lambda m: m["rank"])
    ]
    variant_stems_out_path.write_text(json.dumps(variant_stems, indent=2) + "\n")

    print(
        f"{n_written} scripts written to {script_output_dir} "
        f"(one per checkpoint; each covers all {len(trial_dirs)} trials)."
    )
    print(f"Variant stems (rank order) written to {variant_stems_out_path.name}:")
    for stem in variant_stems:
        print(f"  {stem}")
    print(
        "\nNote: a subsegment must end up with ALL "
        f"{len(variant_stems)} variant videos for preextract to use it; the "
        "binding constraint is the allpriors buffer set, so the dataset is the "
        "set of subsegments that have the full prior buffers."
    )


if __name__ == "__main__":
    main()
