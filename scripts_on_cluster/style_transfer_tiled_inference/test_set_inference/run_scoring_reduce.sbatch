#!/bin/bash -l
#
# REDUCE step for parallel scoring: aggregate every per-checkpoint JSON written
# by run_scoring_array.sbatch into metrics.json + ranking.json/.csv + plots.
# No GPU. Read-only over per_checkpoint/ (it never deletes or rewrites those
# JSONs), so this does NOT overwrite any finished per-checkpoint score -- it
# only (re)writes the aggregate ranking from whatever is present. Run it AFTER
# the array completes:
#
#   sbatch --dependency=afterok:<array_job_id> \
#       scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/run_scoring_reduce.sbatch
#
# It's cheap (seconds) and GPU-free, so you can equally run the same python
# command on the login node -- see README.

#SBATCH --job-name tsi_score_reduce
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 4
#SBATCH --mem 16GB
#SBATCH --time 00:10:00
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --output tsi_score_reduce_%j.out

set -euo pipefail

campaign_dir="/work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions"
translated_basedir="${campaign_dir}/test_set_inference_translated"
output_dir="${translated_basedir}/scoring"
metrics_out_dir="${output_dir}/per_checkpoint"

. ~/spack/share/spack/setup-env.sh
conda activate poseforge
cd "/home/$USER/poseforge"

python -u scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/score_test_set_translations.py \
    --translated-basedir "$translated_basedir" \
    --output-dir "$output_dir" \
    --metrics-out-dir "$metrics_out_dir" \
    --reduce-only

echo "Reduce outputs:"
ls -la "$output_dir"
