"""Generate a chunked Slurm array that translates the TEST SET with every saved
checkpoint of an entire multiprior campaign.

Why an array, and why chunked: translating the 100-image test set for one
checkpoint is short, and "every saved epoch across the whole campaign" is a lot
of checkpoints. Many sub-minute jobs spam the scheduler; one monolith cannot be
backfilled and risks walltime. So this emits a single Slurm **array** whose each
task processes a **chunk** of checkpoints sequentially (amortizing env + CUDA +
generator-load startup), with ``%<throttle>`` so we never claim the whole GPU
partition at once, and an honest ``--time`` so the scheduler can backfill.

What it does:

1. Discovers every ``<epoch>_net_G.pth`` under ``checkpoints_basedir`` (all runs,
   all epochs -- optionally filtered to ``conditions`` and/or thinned by
   ``epoch_stride``).
2. Writes a deterministic ``checkpoints_manifest.txt`` (one checkpoint path per
   line).
3. Emits ``run_test_set_array.sbatch``: array task ``i`` translates manifest lines
   ``[i*chunk_size, (i+1)*chunk_size)`` by calling
   ``run_multiprior_tiled_inference_test_set.py`` per checkpoint with
   ``--no-override`` (so re-submitting only fills gaps).

Run this ON THE CLUSTER (it reads the real ``/work`` checkpoint tree):

    cd ~/poseforge
    python scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/gen_test_set_inference_scripts.py
    sbatch scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/batch/run_test_set_array.sbatch
"""

from pathlib import Path

# -----------------------------------------------------------------------------
# Configuration -- edit here.
# -----------------------------------------------------------------------------
work_user_dir = Path("/work/upramdya/stimpfli")
campaign_dir = work_user_dir / "poseforge/style_transfer/20261125_multiprior_conditions"
checkpoints_basedir = campaign_dir / "checkpoints"

# Held-out test set: the PRIMARY image folder. Prior buffers are read from its
# sibling folders (testA_shading, testA_depth, testA_normals, testA_segmentation).
primary_image_dir = (
    work_user_dir
    / "poseforge/style_transfer_datasets/nmf/aymanns2022_multiprior_spotlight_dataset/testA"
)

# Where per-checkpoint output folders (translated_<model>_epoch<epoch>/) land.
output_basedir = campaign_dir / "test_set_inference_translated"

# Empty list = every run under checkpoints_basedir. Otherwise keep only runs
# whose directory name ends with one of these condition tags.
conditions: list[str] = []

# Checkpoint selection. epoch_stride=1 keeps EVERY saved epoch (what the user
# asked for); set e.g. 5 to thin to every 5th epoch if the full set is too costly.
epoch_stride = 1

# --- Scheduler shaping (see module docstring) ---
# Checkpoints per array task. Size so each task runs ~20-40 min: measure one
# checkpoint first (translate_time_per_checkpoint), then chunk_size ~= 30 min /
# that time. Smoke test measured ~2m40s/checkpoint for an imageonly run (100
# test frames incl. pipeline load); multiprior (15-channel) is a bit slower, so
# ~3-4 min/checkpoint -> 8 checkpoints lands at ~25-30 min/task.
chunk_size = 8
# Max array tasks running at once (caps how many H100s we hold). Be a good
# neighbour on a shared partition.
array_throttle = 4
# HONEST walltime per task. Calibrate: ~ chunk_size * per-checkpoint-time * 1.3.
# 8 checkpoints * ~4 min * 1.3 ~= 42 min, so one hour is honest with headroom.
# A 100-image test set per checkpoint is far shorter than the long video
# subsegments, so this is deliberately modest -- raise it if a task times out.
walltime = "01:00:00"

# Slurm resources (mirror the subsegment sweep template).
partition = "h100"
qos = "normal"
cpus_per_task = 16
memory = "92GB"

# -----------------------------------------------------------------------------
this_dir = Path(__file__).resolve().parent
project_dir = Path("~/poseforge").expanduser()
runner_rel = (
    "scripts_on_cluster/style_transfer_tiled_inference/"
    "run_multiprior_tiled_inference_test_set.py"
)
batch_dir = this_dir / "batch"
log_dir = batch_dir / "logs"
manifest_path = batch_dir / "checkpoints_manifest.txt"
array_script_path = batch_dir / "run_test_set_array.sbatch"


def discover_checkpoints() -> list[Path]:
    """Every ``<epoch>_net_G.pth`` under the campaign, deterministically ordered.

    Grouped per run so ``epoch_stride`` thins each run's epochs independently
    (sorted by integer epoch), then flattened in a stable (run, epoch) order.
    """
    all_checkpoints = sorted(checkpoints_basedir.rglob("*_net_G.pth"))
    # Drop non-epoch checkpoints such as ``latest_net_G.pth`` (a convenience copy
    # of the newest epoch): they carry no integer epoch and would be duplicates.
    all_checkpoints = [
        checkpoint
        for checkpoint in all_checkpoints
        if checkpoint.stem[: -len("_net_G")].isdigit()
    ]
    if conditions:
        all_checkpoints = [
            checkpoint
            for checkpoint in all_checkpoints
            if any(checkpoint.parent.name.endswith(tag) for tag in conditions)
        ]

    by_run: dict[Path, list[Path]] = {}
    for checkpoint in all_checkpoints:
        by_run.setdefault(checkpoint.parent, []).append(checkpoint)

    def epoch_of(checkpoint: Path) -> int:
        return int(checkpoint.stem[: -len("_net_G")])

    selected: list[Path] = []
    for run_dir in sorted(by_run):
        run_checkpoints = sorted(by_run[run_dir], key=epoch_of)
        selected.extend(run_checkpoints[::epoch_stride])
    return selected


ARRAY_TEMPLATE = """#!/bin/bash -l

#SBATCH --job-name tsi_array
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task {cpus_per_task}
#SBATCH --mem {memory}
#SBATCH --time {walltime}
#SBATCH --partition={partition}
#SBATCH --qos={qos}
#SBATCH --gres=gpu:1
#SBATCH --array=0-{last_task}%{throttle}
#SBATCH --output {log_dir}/task_%A_%a.out

set -euo pipefail
echo "Array task ${{SLURM_ARRAY_TASK_ID}} of job ${{SLURM_ARRAY_JOB_ID}} on $(hostname)"

# Environment and package.
. ~/spack/share/spack/setup-env.sh
spack load ffmpeg
conda activate poseforge

# Let the allocator grow/shrink segments so fragmentation is less likely to OOM.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

project_root="/home/$USER/poseforge"
runner="{runner_rel}"
manifest="{manifest_path}"
primary_image_dir="{primary_image_dir}"
output_basedir="{output_basedir}"
chunk_size={chunk_size}

cd "$project_root"

# This task's slice of the checkpoint manifest.
mapfile -t checkpoints < "$manifest"
num_checkpoints=${{#checkpoints[@]}}
start=$(( SLURM_ARRAY_TASK_ID * chunk_size ))
end=$(( start + chunk_size ))
if (( end > num_checkpoints )); then end=$num_checkpoints; fi

echo "Processing checkpoints [$start, $end) of $num_checkpoints"
for (( i=start; i<end; i++ )); do
    checkpoint="${{checkpoints[$i]}}"
    echo "=== [$i] $checkpoint at $(date) ==="
    python -u "$runner" \\
        --checkpoint-path "$checkpoint" \\
        --primary-image-dir "$primary_image_dir" \\
        --output-basedir "$output_basedir" \\
        --patch-batch-size 256 \\
        --weight-type cosine \\
        --randomize-seams \\
        --seed 0 \\
        --device cuda \\
        --no-override \\
        --verbose
done
echo "Array task ${{SLURM_ARRAY_TASK_ID}} finished at $(date)"
"""


def main() -> None:
    checkpoints = discover_checkpoints()
    if not checkpoints:
        raise SystemExit(
            f"No *_net_G.pth checkpoints found under {checkpoints_basedir} "
            f"(conditions filter: {conditions or 'none'})."
        )

    batch_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    manifest_path.write_text("\n".join(str(path) for path in checkpoints) + "\n")

    num_tasks = (len(checkpoints) + chunk_size - 1) // chunk_size
    last_task = num_tasks - 1
    array_script_path.write_text(
        ARRAY_TEMPLATE.format(
            cpus_per_task=cpus_per_task,
            memory=memory,
            walltime=walltime,
            partition=partition,
            qos=qos,
            last_task=last_task,
            throttle=array_throttle,
            log_dir=log_dir,
            runner_rel=runner_rel,
            manifest_path=manifest_path,
            primary_image_dir=primary_image_dir,
            output_basedir=output_basedir,
            chunk_size=chunk_size,
        )
    )

    runs = sorted({checkpoint.parent.name for checkpoint in checkpoints})
    print("=" * 72)
    print(f"Discovered {len(checkpoints)} checkpoint(s) across {len(runs)} run(s):")
    for run in runs:
        count = sum(1 for c in checkpoints if c.parent.name == run)
        print(f"  {run}: {count} checkpoint(s)")
    print("-" * 72)
    print(f"chunk_size={chunk_size} -> {num_tasks} array task(s), "
          f"throttle %{array_throttle}, walltime {walltime} each")
    print(f"manifest : {manifest_path}")
    print(f"array    : {array_script_path}")
    print(f"outputs  : {output_basedir}/translated_<model>_epoch<epoch>/")
    print("-" * 72)
    print("Submit with:")
    print(f"    sbatch {array_script_path}")
    print("=" * 72)
    if len(checkpoints) > 200:
        print(
            f"NOTE: {len(checkpoints)} checkpoints x a 100-image test set is a lot "
            "of GPU time. Consider epoch_stride > 1 to thin the sweep."
        )


if __name__ == "__main__":
    main()
