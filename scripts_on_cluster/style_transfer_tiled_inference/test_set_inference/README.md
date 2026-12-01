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

1. **Smoke-test one checkpoint first** (the runner can't be validated off-cluster):

```bash
python scripts_on_cluster/style_transfer_tiled_inference/run_multiprior_tiled_inference_test_set.py \
    --checkpoint-path /work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions/checkpoints/<run>/<run>/<epoch>_net_G.pth \
    --primary-image-dir /work/upramdya/stimpfli/poseforge/style_transfer_datasets/nmf/aymanns2022_multiprior_spotlight_dataset/testA \
    --output-basedir /tmp/tsi_smoke \
    --patch-batch-size 1024 --weight-type cosine --randomize-seams --seed 0 \
    --device cuda --verbose
```

Check `/tmp/tsi_smoke/translated_<run>_epoch<epoch>/` holds 100 sensible PNGs, and
note the wall-clock per checkpoint — use it to set `chunk_size` / `walltime`.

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
