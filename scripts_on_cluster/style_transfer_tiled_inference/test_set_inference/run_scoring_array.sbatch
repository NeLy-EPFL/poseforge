#!/bin/bash -l
#
# PARALLEL scoring: a Slurm array of GPU shards. Each task scores a disjoint
# strided shard of the translated_* folders and writes one small JSON per
# checkpoint into <output>/per_checkpoint/. Existing JSONs are skipped, so a
# re-run (or a timed-out task) only fills gaps. The RANKING is produced by a
# separate reduce step -- run_scoring_reduce.sbatch -- after this array finishes.
#
#   sbatch scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/run_scoring_array.sbatch
#   # then, once it completes:
#   sbatch --dependency=afterok:<this_array_job_id> \
#       scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/run_scoring_reduce.sbatch
#
# IMPORTANT: NUM_SHARDS below MUST equal the array width (0-15 => 16 shards).
# Keep the two in sync if you change either. Warm the DINOv2 hub cache on the
# login node first (see README).

#SBATCH --job-name tsi_score_arr
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 92GB
#SBATCH --time 01:00:00
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --array=0-15%8
#SBATCH --output tsi_score_%A_%a.out

set -euo pipefail

NUM_SHARDS=16   # <-- must match the --array width above (0-15 => 16)

# --- paths (edit if your tree differs) ---------------------------------------
campaign_dir="/work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions"
dataset_dir="/work/upramdya/stimpfli/poseforge/style_transfer_datasets/nmf/aymanns2022_multiprior_spotlight_dataset"

translated_basedir="${campaign_dir}/test_set_inference_translated"
segmentation_dir="${dataset_dir}/testA_segmentation"
real_image_dir="${dataset_dir}/testB"
output_dir="${translated_basedir}/scoring"
metrics_out_dir="${output_dir}/per_checkpoint"

echo "Scoring shard ${SLURM_ARRAY_TASK_ID}/${NUM_SHARDS} on $(hostname), job ${SLURM_JOB_ID}"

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
    --metrics-out-dir "$metrics_out_dir" \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$SLURM_ARRAY_TASK_ID" \
    --no-write-ranking \
    --dino-batch-size 64 \
    --device cuda
echo "End at $(date)"
