# Checkpoint Quality Sweep (multiprior)

Translate the **same few** simulation recordings with **many checkpoints** of
each `20261125_multiprior_conditions` model, to feed the "CUT model quality
scoring" idea (realism/content metrics charted across training).

## What it produces

For each of the four conditions
(`randomcrop_imageonly`, `curriculum_imageonly`, `randomcrop_allpriors`,
`curriculum_allpriors`), ~10 checkpoints are chosen with **quadratic** spacing —
sparse early, dense late — and each translates the identical seeded random set of
3 subsegments. Output clips are named `translated_<run_name>_epoch<epoch>.mp4` and
land under `<campaign>/checkpoint_quality_sweep_translated/`, mirroring the
subsegment tree, so every checkpoint's output for a given recording sits side by
side for scoring.

## Multi-channel (allpriors) support

The `allpriors` generators take a 15-channel input
`[image, shading, depth, normals, segmentation]` (3 channels per buffer); the
`imageonly` ones take the plain 3-channel grayscale render. The runner reads the
trained buffer set from each checkpoint's `train_options.json` and stacks the
per-subsegment buffer videos in the same canonical order the training dataset
used. This relies on the multi-channel tiled path added to
`poseforge.style_transfer.tiled_inference`
(`process_multiprior_simulation_tiled`) and
`InferencePipeline.infer_stacked_array`.

Required per-subsegment videos (must exist under `simulations_basedir`):

| buffer | video |
|---|---|
| image | `processed_nmf_sim_render_grayscale.mp4` |
| shading | `processed_nmf_sim_render_shading.mp4` |
| depth | `processed_nmf_sim_depth.mp4` |
| normals | `processed_nmf_sim_normals.mp4` |
| segmentation | `processed_nmf_sim_segment_id.mp4` |

(`imageonly` models only need the first.)

## Run (on the cluster)

```bash
cd ~/poseforge
python scripts_on_cluster/style_transfer_tiled_inference/checkpoint_quality_sweep/gen_sweep_scripts.py
cd scripts_on_cluster/style_transfer_tiled_inference/checkpoint_quality_sweep
bash submit_all.sh
```

The generator reads the real `/work` checkpoint tree to discover each run's
available epochs, so run it on the cluster. It refuses to overwrite an existing
`batch_scripts/` — empty that folder to regenerate.

## Knobs (top of `gen_sweep_scripts.py`)

- `num_checkpoints_per_model` (10), `num_random_simulations` (3)
- `selection_seed` (42) — **keep identical across all models** so the scored
  recordings are the same set everywhere
- `seam_seed` (0) — fixed tile-seam pattern for reproducible tiling
- `simulations_basedir`, `output_basedir`, `conditions`

## Direct invocation (one checkpoint)

```bash
python scripts_on_cluster/style_transfer_tiled_inference/run_multiprior_tiled_inference_all_simulations.py \
    --checkpoint-path /work/upramdya/stimpfli/poseforge/style_transfer/20261125_multiprior_conditions/checkpoints/<run>/<run>/120_net_G.pth \
    --simulations-basedir /work/upramdya/stimpfli/poseforge/data/nmf_rendering_aymanns2022 \
    --output-basedir /tmp/sweep_out \
    --num-random-simulations 3 --selection-seed 42 \
    --patch-batch-size 1024 --weight-type cosine --randomize-seams --seed 0 \
    --device cuda --verbose
```
