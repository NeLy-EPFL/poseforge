"""Generate a checkpoint-quality-sweep of Slurm jobs for the multiprior campaign.

For the "CUT model quality scoring" idea we translate the *same* few simulation
recordings with many checkpoints of each multiprior condition, so a downstream
realism/content metric can chart how checkpoint quality evolves over training.

What this generator does, per condition in the ``20261125_multiprior_conditions``
campaign:

1. Finds the run directory on disk (the run name carries a submit timestamp we
   do not know ahead of time, so we glob ``*_<condition>``).
2. Discovers every available epoch (``<epoch>_net_G.pth``) — checkpoints are
   saved every epoch, but each run reached a different max epoch depending on
   wall-clock, so this adapts per condition.
3. Samples ``NUM_CHECKPOINTS`` epochs with a **quadratic** spacing that is sparse
   early and dense late (coarse early training, fine-grained near convergence).
4. Emits one Slurm job per (condition, epoch). Every job translates the identical
   seeded random set of subsegments, so all checkpoints are scored on the same
   recordings.

Run this ON THE CLUSTER (it reads the real ``/work`` checkpoint tree):

    cd ~/poseforge
    python scripts_on_cluster/style_transfer_tiled_inference/checkpoint_quality_sweep/gen_sweep_scripts.py
    cd scripts_on_cluster/style_transfer_tiled_inference/checkpoint_quality_sweep/batch_scripts
    sbatch *.run
"""

import sys
from pathlib import Path


# -----------------------------------------------------------------------------
# Campaign configuration -- edit here.
# -----------------------------------------------------------------------------
work_user_dir = Path("/work/upramdya/stimpfli")
campaign_dir = work_user_dir / "poseforge/style_transfer/20261125_multiprior_conditions"
checkpoints_basedir = campaign_dir / "checkpoints"

# NMF simulation renderings to translate (same base used to build the dataset).
simulations_basedir = work_user_dir / "poseforge/data/nmf_rendering_aymanns2022"

# Where translated clips land (mirrors the subsegment structure under
# simulations_basedir; filenames encode model+epoch so checkpoints coexist).
output_basedir = campaign_dir / "checkpoint_quality_sweep_translated"

# The four training conditions (condition tag == suffix of the run-dir name).
conditions = [
    "randomcrop_imageonly",
    "curriculum_imageonly",
    "randomcrop_allpriors",
    "curriculum_allpriors",
]

# Sweep shape.
num_checkpoints_per_model = 10  # ~10 checkpoints per condition
num_random_simulations = 3      # same seeded recordings for every checkpoint
selection_seed = 42             # DO NOT change between models -> identical recordings
seam_seed = 0                   # fixed tile-seam seed -> reproducible tiling

# Paths related to Slurm job configs.
this_dir = Path(__file__).resolve().parent
project_dir = Path("~/poseforge").expanduser()
template_path = this_dir / "template.run"
script_output_dir = this_dir / "batch_scripts"
log_dir = this_dir / "logs"
# One shared manifest of the selected subsegments (every job writes the same set).
manifest_path = output_basedir / "selected_subsegments.txt"


def discover_run_dir(condition: str) -> Path:
    """Find the checkpoint run directory for one condition.

    Run names look like ``<YYYYmmdd_HHMMSS>_<regime>_<buffers>``; we match on the
    condition suffix. If several exist (re-runs), the most recent by name wins.
    """
    matches = sorted(p for p in checkpoints_basedir.glob(f"*_{condition}") if p.is_dir())
    if not matches:
        raise FileNotFoundError(
            f"No run directory matching '*_{condition}' under {checkpoints_basedir}"
        )
    if len(matches) > 1:
        print(
            f"  [{condition}] multiple run dirs found, using most recent: "
            f"{matches[-1].name} (others: {[m.name for m in matches[:-1]]})"
        )
    return matches[-1]


def discover_available_epochs(run_dir: Path) -> list[int]:
    """List integer epochs with a saved generator checkpoint for one run.

    CUT nests the weights one level below the run dir: ``<run>/<run>/<N>_net_G.pth``.
    """
    weights_dir = run_dir / run_dir.name
    epochs: list[int] = []
    for ckpt in weights_dir.glob("*_net_G.pth"):
        epoch_str = ckpt.stem[: -len("_net_G")]
        if epoch_str.isdigit():
            epochs.append(int(epoch_str))
    return sorted(set(epochs))


def quadratic_epoch_sample(epochs: list[int], num_samples: int) -> list[int]:
    """Pick ``num_samples`` distinct epochs, sparse early and dense late.

    Target fraction for the i-th pick is ``1 - (1 - i/(n-1))**2`` of the epoch
    range, which clusters picks toward the latest epochs. Each target snaps to
    the nearest still-unpicked available epoch, guaranteeing distinct results
    whenever at least ``num_samples`` epochs exist.
    """
    epochs = sorted(set(epochs))
    if len(epochs) <= num_samples:
        return epochs

    e_min, e_max = epochs[0], epochs[-1]
    available = epochs.copy()
    chosen: list[int] = []
    for i in range(num_samples):
        frac = 1.0 - (1.0 - i / (num_samples - 1)) ** 2
        target = e_min + frac * (e_max - e_min)
        nearest = min(available, key=lambda e: abs(e - target))
        chosen.append(nearest)
        available.remove(nearest)
    return sorted(chosen)


def make_run_script(template_str: str, condition: str, run_dir: Path, epoch: int) -> None:
    checkpoint_path = run_dir / run_dir.name / f"{epoch}_net_G.pth"
    job_name = f"{condition}_epoch{epoch}"

    script_str = (
        template_str
        .replace("<<<NAME>>>", job_name)
        .replace("<<<STDOUT_STDERR_FILE>>>", f"{log_dir}/{job_name}.out")
        .replace("<<<CHECKPOINT_PATH>>>", str(checkpoint_path))
        .replace("<<<SIMULATIONS_BASEDIR>>>", str(simulations_basedir))
        .replace("<<<OUTPUT_BASEDIR>>>", str(output_basedir))
        .replace("<<<NUM_RANDOM_SIMULATIONS>>>", str(num_random_simulations))
        .replace("<<<SELECTION_SEED>>>", str(selection_seed))
        .replace("<<<MANIFEST_PATH>>>", str(manifest_path))
        .replace("<<<SEAM_SEED>>>", str(seam_seed))
    )
    script_path = script_output_dir / f"{job_name}.run"
    script_path.write_text(script_str)
    print(f"  wrote {script_path.name}  (checkpoint: {checkpoint_path})")


def main() -> None:
    if list(script_output_dir.glob("*.run")):
        raise RuntimeError(
            f"Batch scripts already present in {script_output_dir}. Empty it "
            "manually to be explicit about which generated scripts to run."
        )
    script_output_dir.mkdir(exist_ok=True, parents=True)
    log_dir.mkdir(exist_ok=True, parents=True)

    if not checkpoints_basedir.is_dir():
        print(
            f"Checkpoints base directory does not exist: {checkpoints_basedir}\n"
            "Run this generator on the cluster where /work is mounted."
        )
        sys.exit(1)

    template_str = template_path.read_text()

    total_jobs = 0
    for condition in conditions:
        print(f"[{condition}]")
        run_dir = discover_run_dir(condition)
        epochs = discover_available_epochs(run_dir)
        if not epochs:
            print(f"  WARNING: no checkpoints found in {run_dir / run_dir.name}, skipping.")
            continue
        chosen = quadratic_epoch_sample(epochs, num_checkpoints_per_model)
        print(
            f"  epochs available: {len(epochs)} (range {epochs[0]}..{epochs[-1]}); "
            f"selected {len(chosen)}: {chosen}"
        )
        for epoch in chosen:
            make_run_script(template_str, condition, run_dir, epoch)
            total_jobs += 1

    print(
        f"\n{total_jobs} job script(s) written to {script_output_dir}\n"
        f"Translated clips will go under {output_basedir}\n"
        f"Selection manifest (same for all jobs): {manifest_path}"
    )


if __name__ == "__main__":
    main()
