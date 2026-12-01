#!/bin/bash -l
#
# Single-checkpoint smoke test for test-set tiled inference. ALWAYS schedule this
# (sbatch) -- never run the runner directly on the login node: it needs a GPU and
# would hammer the shared login node.
#
# Usage:
#   sbatch scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/smoke_test.sbatch \
#       /work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions/checkpoints/<run>/<run>/<epoch>_net_G.pth
#
# After it finishes, check tsi_smoke_<jobid>.out and that the output folder holds
# 100 sensible PNGs; note the reported wall-clock to size chunk_size / walltime in
# gen_test_set_inference_scripts.py.

#SBATCH --job-name tsi_smoke
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 92GB
#SBATCH --time 00:30:00
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --output tsi_smoke_%j.out

set -euo pipefail

checkpoint="${1:?Usage: sbatch smoke_test.sbatch <checkpoint_net_G.pth>}"
primary_image_dir="/work/upramdya/stimpfli/poseforge/style_transfer_datasets/nmf/aymanns2022_multiprior_spotlight_dataset/testA"
output_basedir="/tmp/tsi_smoke"

echo "Smoke test on $(hostname), GPU job ${SLURM_JOB_ID}"
echo "Checkpoint: $checkpoint"

# Environment and package.
. ~/spack/share/spack/setup-env.sh
spack load ffmpeg
conda activate poseforge
cd "/home/$USER/poseforge"

# Let the allocator grow/shrink segments so fragmentation is less likely to OOM.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Start at $(date)"
python -u scripts_on_cluster/style_transfer_tiled_inference/run_multiprior_tiled_inference_test_set.py \
    --checkpoint-path "$checkpoint" \
    --primary-image-dir "$primary_image_dir" \
    --output-basedir "$output_basedir" \
    --patch-batch-size 256 \
    --weight-type cosine \
    --randomize-seams \
    --seed 0 \
    --device cuda \
    --verbose
echo "End at $(date)"

echo "Translated PNGs written:"
ls "$output_basedir"/*/*.png 2>/dev/null | wc -l
