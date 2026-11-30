#!/bin/bash
# Submit every generated checkpoint-quality-sweep job.
set -euo pipefail
cd "$(dirname "$0")/batch_scripts"

shopt -s nullglob
scripts=(*.run)
if [ ${#scripts[@]} -eq 0 ]; then
    echo "No .run scripts found. Run gen_sweep_scripts.py first."
    exit 1
fi

for script in "${scripts[@]}"; do
    echo "Submitting $script"
    sbatch "$script"
done
