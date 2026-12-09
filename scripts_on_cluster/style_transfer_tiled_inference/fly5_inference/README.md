# fly5_inference — lightweight style-transfer probe set

Generate a **small, diverse** set of styled frames for one trial (default
`BO_Gal4_fly5_trial001`) to separate two failure modes of the pose model:

- **variant issue** — the style transfer itself breaks the pose model on certain
  styles (error varies a lot *across the 8 variants of the same frame*).
- **pose issue** — a frame is intrinsically hard or mislabelled (error is high on
  that frame *regardless of variant*).

It deliberately does **not** translate every frame. It samples a few frames spread
across the trial (pose diversity) and translates each with every selected
checkpoint (variant diversity).

## Files

- `generate_probe_set.py` — the whole thing (a `tyro` CLI). Samples frames, styles
  them with all checkpoints from
  `../selected_style_transfer_models.json`, and
  writes outputs + a manifest.
- `run.run` — SLURM job that runs it on one H100.

## Run

On the cluster:

```bash
sbatch scripts_on_cluster/style_transfer_tiled_inference/fly5_inference/run.run
```

Or directly (needs a GPU):

```bash
conda activate poseforge-flygymv2
cd ~/poseforge
python scripts_on_cluster/style_transfer_tiled_inference/fly5_inference/generate_probe_set.py \
    --output-dir /work/upramdya/stimpfli/poseforge/style_transfer/fly5_inference_probe/BO_Gal4_fly5_trial001
```

## How much gets generated

`--num-subsegments 8 --frames-per-subsegment 2` → 16 frames × (8 variants) = 128
styled frames. Raise either flag to widen the sweep; both sample *evenly* (across
subsegments, and across frames within a subsegment) so coverage stays spread out.

## Output layout

```
<output-dir>/
  manifest.json                      # config + model table + every sample's source
  <segment>__<subsegment>__fNNNN/
    real.png                         # the input grayscale frame
    rank01_<run>_epochNN.png         # one per variant (best-first)
    ...
    rank08_<run>_epochNN.png
    montage.png                      # real + all variants, labelled, for eyeballing
```

Image-only and allpriors checkpoints run through the same tiled core; the buffers
each model needs (`image` only, or `image,shading,depth,normals,segmentation`) are
read from its `train_options.json`. The seam phase is drawn once per frame and
reused across all variants, so differences between variants are the model's, not
the seams'.

## Ground-truth keypoints

This script does not re-project keypoints (that needs the full camera/rotation
postprocessing). Instead `manifest.json` records, per sample, the
`simulation_data_h5` path and `frame_index`, so ground truth can be pulled later
with the normal postprocessing pipeline and paired to each styled frame.
