# Body-part tiled style transfer — stride + translate

Produce the per-body-part translated dataset by translating only a temporally
**decorrelated subset** of the simulation frames, rather than whole clips.

The previous full-video effort translated every frame and let the downstream
sampler discard ~95% of them. That wasted GPU time and OOM-killed jobs: the
readers buffer the whole video in CPU RAM, which blows the per-CPU memory cap.
Here the subsampling happens once, at the source, so only the kept frames are
ever decoded, translated, or stored.

## Two stages

1. **Pre-stride** (CPU, one job per fly) —
   `poseforge.style_transfer.scripts.prestride_subsegments`
   Keeps every `STRIDE`-th frame of each subsegment (per-subsegment random phase)
   and writes frame-aligned strided copies of the render + segment-id videos and
   the labels h5 (`postprocessed/*` subsampled by the same kept indices; `raw/`
   dropped) into `STRIDED_BASEDIR`. Memory-safe: pvio seeks per requested frame
   and h5py fancy-indexes, so peak RAM scales with the kept frames, not the clip
   length. Strided video frame *j* corresponds to original frame `kept[j]`, and
   the strided labels are sliced by the same `kept`, so positional
   video↔label alignment is preserved exactly.

2. **Compose** (GPU, one SLURM job array, one task per (trial, variant)) —
   `poseforge.style_transfer.scripts.run_bodypart_tiled_inference` (tree mode)
   Loads that variant's six per-body-part generators **once** and composites every
   strided subsegment of the trial, routing each pixel to its body part's model.
   Writes one video per subsegment next to the strided h5. Variants are the
   interactive Pareto viewer's index-aligned picks (variant *k* = each part's
   *k*-th checkpoint). Resumable (existing outputs are skipped).

Because the clips are already strided, every variant's compose reads tiny videos —
the decode cost is paid once in stage 1, not re-paid by each of the four variants.

## Usage

The two stages run on **different clusters** (CPU for pre-stride, GPU for compose)
that share `/work` but not each other's scheduler, so there is no cross-stage job
dependency — you gate stage 2 on stage 1 by hand.

```bash
# 1. Save the viewer's "Export selection" here (each part -> list of checkpoints):
#    ./selected_variants.json
# 2. On the CPU cluster -- generate + submit pre-stride (one job per fly):
python gen_scripts.py --stage prestride
bash submit_prestride.sh

# 3. After stage 1 has finished and strided_x20/ exists on /work,
#    on the GPU cluster -- generate + submit compose (ONE job array, one task per
#    trial x variant; the trials are listed from the strided tree, hence the
#    separate step). It prints each trial's strided frame count and estimated
#    hours: check them against COMPOSE_TIME_LIMIT before submitting.
python gen_scripts.py --stage compose
bash submit_compose.sh

# 4. When the compose jobs are done, verify BEFORE extracting (exit status 1 and
#    a per-(trial, variant) list if anything is missing):
python check_compose_outputs.py                       # add --check-frame-counts
                                                      # to also verify lengths
```

A compose job that hits the SLURM time limit is killed with no Python error, so
always run the check. Compose is resumable and writes each video atomically
(`.incomplete_*` then rename), so a missing video is fixed by resubmitting:
finished videos are skipped. Atomic-batch extraction also refuses to start when
a subsegment lacks a variant.

Verify the three paths at the top of `gen_scripts.py` first:
`SIMULATIONS_BASEDIR` (raw renders), `STRIDED_BASEDIR` (strided clips + their
translated videos, on shared `/work`), and `SELECTION_JSON`.

## Downstream

Extract atomic batches from `STRIDED_BASEDIR` with **both** `--input-basedir` and
`--nmf-sim-rendering-basedir` pointing at it (translated videos and strided h5 sit
in one tree) and `--minimum-time-diff-frames 1` — the clips are already
decorrelated, so no further striding is needed.

## Files

- `template_prestride.run`, `template_compose.run` — SLURM templates with
  `<<<PLACEHOLDERS>>>`. Compose is an array job: task *i* reads line *i* + 1 of
  `batch_scripts/compose_tasks.txt` (`<trial> <variant>`); logs are
  `logs/compose_<array job id>_<task id>.out` and start with the trial and variant.
- `gen_scripts.py` — fills the templates and writes `batch_scripts/` +
  `submit_prestride.sh` (CPU cluster) or `submit_compose.sh` (GPU cluster),
  one stage per call (`--stage prestride|compose`).
- `check_compose_outputs.py` — lists missing (or wrong-length) translated
  videos per (trial, variant); exits 1 if the run is incomplete.
