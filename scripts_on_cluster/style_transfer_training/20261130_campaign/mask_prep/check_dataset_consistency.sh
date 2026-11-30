#!/bin/bash
# Check a CUT-style dataset for missing masks BEFORE launching training.
#
# For the train and test splits, every domain-A image in <split>A/ must have a
# file with the SAME stem in each sibling directory <split>A_<suffix>/ (the
# silhouette <split>A_mask/, each per-body-part mask such as <split>A_wings_mask/,
# and the prior buffers such as <split>A_normals/). The training loader reads the
# mask matching each image by stem, so one image whose mask is absent raises
# FileNotFoundError part-way through an epoch. This reports, per directory:
#   * missing     -- an image with no counterpart in the sibling directory
#                    (this is what crashes training), and
#   * orphans     -- a sibling file whose stem has no image (harmless, but a sign
#                    the folders were produced by different extraction passes).
#
# Stems are compared without their extension, so .jpg images match .png masks.
# Pure ls/comm, no GPU: run it on the login node.
#
# Usage:
#   ./check_dataset_consistency.sh <dataset_root> [--masks-only]
#
# Exit status 0 when every image has its counterparts, 1 when any is missing.

set -euo pipefail

DATASET="${1:?usage: $0 <dataset_root> [--masks-only]}"
MASKS_ONLY="${2:-}"

if [[ ! -d "$DATASET" ]]; then
    echo "Not a directory: $DATASET" >&2
    exit 2
fi

# Sorted, unique list of file stems (filename without extension) in a directory.
stems() { ls "$1" 2>/dev/null | sed 's/\.[^.]*$//' | sort -u; }

echo "Checking dataset: $DATASET"
echo "masks_only=${MASKS_ONLY:-no}"

total_missing=0
total_orphans=0

for SPLIT in trainA testA; do
    primary="$DATASET/$SPLIT"
    echo
    echo "=== split $SPLIT ==="
    if [[ ! -d "$primary" ]]; then
        echo "  (no $SPLIT/ directory -- split skipped)"
        continue
    fi
    num_images=$(stems "$primary" | wc -l | tr -d ' ')
    echo "  $num_images image(s) in $SPLIT/"

    shopt -s nullglob
    for sibling in "$DATASET/${SPLIT}_"*/; do
        name=$(basename "$sibling")
        if [[ "$MASKS_ONLY" == "--masks-only" && "$name" != *_mask ]]; then
            continue
        fi
        missing=$(comm -23 <(stems "$primary") <(stems "$sibling") | wc -l | tr -d ' ')
        orphans=$(comm -13 <(stems "$primary") <(stems "$sibling") | wc -l | tr -d ' ')
        total_missing=$((total_missing + missing))
        total_orphans=$((total_orphans + orphans))

        status="OK"
        [[ "$missing" -ne 0 || "$orphans" -ne 0 ]] && status="MISMATCH"
        echo "  [$status] $name: $missing missing, $orphans orphan(s)"
        if [[ "$missing" -ne 0 ]]; then
            echo "      missing e.g.: $(comm -23 <(stems "$primary") <(stems "$sibling") | head -5 | tr '\n' ' ')"
        fi
    done
    shopt -u nullglob
done

echo
echo "=== summary ==="
echo "  images missing a counterpart: $total_missing"
echo "  orphan counterparts:          $total_orphans"
if [[ "$total_missing" -ne 0 ]]; then
    echo "  RESULT: INCONSISTENT -- regenerate so images and masks come from one"
    echo "          extraction pass before training (see extract_dataset_multiprior.py)."
    exit 1
fi
echo "  RESULT: CONSISTENT -- every image has its masks/buffers."
exit 0
