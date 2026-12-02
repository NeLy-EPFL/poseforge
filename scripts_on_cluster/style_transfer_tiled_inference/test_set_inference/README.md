# Test-set tiled inference (whole campaign, every checkpoint)

Translate the held-out **test set** (`testA`) with **every saved checkpoint** of a
multiprior campaign, so a downstream metric can rank checkpoints. This is the
test-set counterpart of `../checkpoint_quality_sweep/`, which instead translated a
few simulation video subsegments.

## Why the test set (and why images, not videos)

`extract_dataset_multiprior.py` wrote the test set as flat per-buffer image
folders with shared stems:

```
testA/                 primary image (grayscale render), .jpg
testA_shading/         shading prior,       .png
testA_depth/           depth prior,         .png
testA_normals/         normals prior,       .png
testA_segmentation/    segmentation prior,  .png
```

Each image is the **exact frame the generator trained on** (priors are lossless
PNG). So `run_multiprior_tiled_inference_test_set.py` loads these images directly,
stacks them in the canonical channel order (`image, shading, depth, normals,
segmentation`), and runs the same tiled core (`stylize_frame_tiled_stacked`). It
does **not** re-encode the test set into `.mp4` — that would double-compress the
priors and feed the model inputs it never saw at train time.

Output: one folder per checkpoint, `translated_<model>_epoch<epoch>/`, with one
lossless `<stem>.png` per test image (1:1 with the test-set stems, so each output
pairs with its counterpart by filename).

## Job shape (scheduler-friendly)

A single Slurm **array** whose each task translates a **chunk** of checkpoints
(amortizes env + CUDA + generator-load startup), with `%<throttle>` so it never
claims the whole GPU partition, and an **honest `--time`** so the scheduler can
backfill. Not many sub-minute jobs; not one monolith.

Knobs at the top of `gen_test_set_inference_scripts.py`:

- `epoch_stride` — `1` = every saved epoch (default; what was asked). Raise to thin.
- `chunk_size` — checkpoints per array task. Size for ~20–40 min/task.
- `array_throttle` — max tasks (H100s) at once.
- `walltime` — **calibrate** ≈ `chunk_size × per-checkpoint-time × 1.3`.

## Run (on the cluster)

1. **Smoke-test one checkpoint first** (the runner can't be validated off-cluster).
   **Schedule it** — never run the runner directly on the login node (it needs a
   GPU and would hammer the shared login node):

```bash
sbatch scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/smoke_test.sbatch \
    /work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions/checkpoints/<run>/<run>/<epoch>_net_G.pth
```

When it finishes, check `tsi_smoke_<jobid>.out` (it prints the PNG count and
timing) and that `/tmp/tsi_smoke/translated_<run>_epoch<epoch>/` holds 100 sensible
PNGs. Use the reported wall-clock to set `chunk_size` / `walltime`.

2. **Generate** the manifest + array script (reads the real `/work` tree):

```bash
python scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/gen_test_set_inference_scripts.py
```

It prints how many checkpoints/tasks it found (and warns if that's a lot of GPU
time).

3. **Submit** the array:

```bash
sbatch scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/batch/run_test_set_array.sbatch
```

Re-submitting is safe: the runner uses `--no-override`, so it only fills gaps.

## Scoring (rank the checkpoints)

Once the `translated_*` folders exist, `score_test_set_translations.py` scores
every checkpoint on two complementary, unsupervised axes and ranks them by
**sum-of-positions** (lowest cumulative rank = best):

- **Realism** — DINOv2 (`dinov2_vitl14_reg`) Kernel Inception Distance vs the
  real test set (`testB`): `kid_cls` (whole-fly appearance) and `kid_fine` (the
  top-K thin-structure patch tokens, so legs/bristles count). Lower = better.
- **Leg integrity** — a network-free pose guard referenced to the simulation's
  own `testA_segmentation` mask (paired to each translated frame **by stem**):
  centerline recall of the expected legs × a fog-specificity guard. Higher =
  fewer missing legs / less background haze. (Content/pose-fidelity IoU is
  deliberately **not** scored — it rewarded a barely-translated synthetic look.)

The leg-metric morphology auto-scales to the detected frame resolution.

**Resume-safe / never overwrites finished work.** Scoring writes **one small
JSON per checkpoint** under `scoring/per_checkpoint/` and **skips any that
already exist**, so re-running only fills gaps. The ranking is a separate reduce
pass over those JSONs — the scoring shards pass `--no-write-ranking` and never
touch `ranking.json`.

**First, warm the DINOv2 hub cache on the LOGIN NODE** (compute nodes have no
internet; the weights download once into the shared `~/.cache/torch/hub`):

```bash
conda activate poseforge
python -c "import torch; torch.hub.load('facebookresearch/dinov2','dinov2_vitl14_reg',trust_repo=True)"
```

**Parallel (recommended for a big campaign):** a Slurm array of GPU shards, then
a tiny reduce. Each shard scores a disjoint strided slice; `--no-override`-style
resume means a timed-out or re-submitted array just fills gaps.

```bash
sbatch scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/run_scoring_array.sbatch
# note the array job id it prints, then chain the reduce so it runs on success:
sbatch --dependency=afterok:<array_job_id> \
    scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/run_scoring_reduce.sbatch
```

The array is `--array=0-15%8` (16 shards, 8 GPUs at once); `NUM_SHARDS` in the
script **must match** the array width. The reduce is GPU-free and takes seconds —
you can equally run it on the login node:

```bash
python scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/score_test_set_translations.py \
    --translated-basedir /work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions/test_set_inference_translated \
    --reduce-only
```

**Simple (one GPU, slower):** `run_scoring.sbatch` scores everything in one job
then reduces — same resume-safety, just no parallelism.

Outputs land in `test_set_inference_translated/scoring/`: `per_checkpoint/`
(one JSON each), `metrics.json`, `ranking.json` + `ranking.csv` (the
sum-of-positions table), and `curves.png` / `pareto.png`. Edit the `testB` /
`testA_segmentation` paths at the top of the sbatch if your dataset tree
differs. (Per-frame montages are the job of the selection page below.)

## Interactive model-selection page (offline, no server)

`selection_viewer/build_selection_bundle.py` turns the scoring output into a
tiny, self-contained web page you open locally to pick a checkpoint: an
interactive **realism-vs-leg-integrity Pareto** where **clicking a point shows
that checkpoint's 10 sample frames** (two rows of five).

It never copies the full image set. On the cluster it reads only **10 fixed,
evenly-spaced test stems per checkpoint** (the *same* stems for every checkpoint,
so montages are comparable frame-for-frame), downsamples them to ~256 px, and
tiles each checkpoint into one ~0.1 MB montage JPEG. For ~1000 checkpoints that's
~100 MB total to `rsync` — vs ~50-150 GB for the full lossless set. CPU-only and
light (~10 image decodes per checkpoint), so it runs on a login node or a short
`srun`; no GPU.

**Build the bundle (on the cluster, after scoring):**

```bash
conda activate poseforge
python scripts_on_cluster/style_transfer_tiled_inference/test_set_inference/selection_viewer/build_selection_bundle.py \
    --translated-basedir /work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions/test_set_inference_translated
```

(`--ranking-json` defaults to `<translated-basedir>/scoring/ranking.json`;
`--output-bundle` defaults to `<translated-basedir>/selection_bundle`.)

**Copy it down and open it (on your laptop):**

```bash
rsync -av <cluster>:/work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions/test_set_inference_translated/selection_bundle/ ~/Downloads/selection_bundle/
open ~/Downloads/selection_bundle/index.html
```

The page (`index.html` + `selection_data.js` + `selection_thumbs/`) is fully
static: the Pareto is driven by the small `ranking.json` metrics; montages are
local files loaded only when you click. The x axis switches between fine-feature
KID, whole-fly KID, and overall sum-of-positions; a toggle collapses to the best
epoch per condition (handy when the sweep has many checkpoints). It needs
internet only for the Plotly library (loaded from a CDN).
