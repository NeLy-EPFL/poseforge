#!/bin/bash -l
#
# Score every checkpoint's translated TEST SET and rank the checkpoints.
# ONE GPU job (the SIMPLE, SLOWER path): DINOv2 loads once, then every
# translated_* folder is scored in a loop and a ranking is written at the end.
# For a big campaign (~1000 checkpoints) prefer the PARALLEL path instead:
# run_scoring_array.sbatch + run_scoring_reduce.sbatch.
#
# Resume-safe: writes one JSON per checkpoint under <output>/per_checkpoint/ and
# skips any that already exist, so a re-run only fills gaps and never overwrites
# a finished score.
#
# Usage (after the test-set inference has produced translated_* folders):
#   sbatch scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/run_scoring.sbatch
#
# IMPORTANT: warm the DINOv2 hub cache ON THE LOGIN NODE first (compute nodes
# have no internet). See the scoring section of README.md.

#SBATCH --job-name tsi_score
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 92GB
#SBATCH --time 04:00:00
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --output tsi_score_%j.out

set -euo pipefail

# --- paths (edit if your tree differs) ---------------------------------------
campaign_dir="/work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions"
dataset_dir="/work/upramdya/stimpfli/poseforge/style_transfer_datasets/nmf/aymanns2022_multiprior_spotlight_dataset"

translated_basedir="${campaign_dir}/test_set_inference_translated"
segmentation_dir="${dataset_dir}/testA_segmentation"
real_image_dir="${dataset_dir}/testB"
output_dir="${translated_basedir}/scoring"

echo "Scoring on $(hostname), GPU job ${SLURM_JOB_ID}"

# --- environment and package -------------------------------------------------
. ~/spack/share/spack/setup-env.sh
spack load ffmpeg
conda activate poseforge
cd "/home/$USER/poseforge"

echo "Start at $(date)"
python -u scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/score_test_set_translations.py \
    --translated-basedir "$translated_basedir" \
    --segmentation-dir "$segmentation_dir" \
    --real-image-dir "$real_image_dir" \
    --output-dir "$output_dir" \
    --backbone dinov2_vitl14_reg \
    --device cuda \
    --dino-batch-size 64
echo "End at $(date)"

echo "Scoring outputs:"
ls -la "$output_dir"
