# Per-body-part style-transfer models (2026-11-30)

Five specialised CUT models — `head`, `thorax`, `abdomen`, `wings`, `legs` —
each trained on crops centered on its body part, with a short full-image warmup
then native part-centered crops. Batch 16, ~1 day each.

Each model reuses `--foreground_crop` with `--a_mask_dirname trainA_<part>_mask`
so every crop centers on that part, and `--foreground_crop_start_epoch 10` runs
a 10-epoch full-image curriculum first.

## Body-part grouping (validated, from the real trainA segmentation)

Built from `postprocessed/segmentation_labels` body ids (0 = background):

| Part | Body ids | Segments |
|------|----------|----------|
| head | 2–12 | head, rostrum, haustellum, eyes, antennae (pedicel/funiculus/arista) |
| thorax | 1, 20, 21 | c_thorax + left/right halteres |
| abdomen | 13–17 | c_abdomen12/3/4/5/6 |
| wings | 18, 19 | left/right wing |
| legs | 22–69 | all coxa / trochanterfemur / tibia / tarsus1–5 across 6 legs |

Defined in `BODYPART_ID_GROUPS` in `extract_dataset.py`.

## Step 1 — write the per-part masks (CPU job)

Derive the per-part masks from the multi-prior dataset's color-coded
segmentation prior (`trainA_segmentation/`, `testA_segmentation/`), which is
already aligned with the trainA images:

```bash
sbatch ../mask_prep/extract_bodypart_masks_from_segmentation.run
```

It inverts the palette (nearest color → body id → part) and writes
`trainA_<part>_mask/` + `testA_<part>_mask/` for all five parts, plus
`<split>_part_preview/` overlays. The prior is h264-decoded, so it is slightly
lossy at the thinnest leg tips — fine for centering crops, but **check the
preview overlays** before training. For pixel-exact labels instead (reads the
simulation h5 directly), use `../mask_prep/extract_bodypart_masks.run`.

## Step 2 — train (once masks exist)

```bash
sbatch exp_bodypart.run legs
sbatch exp_bodypart.run head
sbatch exp_bodypart.run thorax
sbatch exp_bodypart.run abdomen
sbatch exp_bodypart.run wings
```

## Inference caveat (why this is a test, not the default)

Five models = five independent style spaces. Stitching their outputs risks a
**style discontinuity along part boundaries** — a consistent anatomical edge a
downstream segmenter/pose net can latch onto, worse than single-model tile
seams. Route tiles by the segmentation part-map and blend across boundaries, and
compare the seams against a single foreground-biased model before adopting this.
If seams hurt, the seam-free alternative is one model with part-conditioned
normalisation.
