# Per-body-part style-transfer models (2026-11-30)

Five specialised CUT models — `head`, `thorax`, `abdomen`, `wings`, `legs` —
each trained on native crops centered on its body part. Batch 16, ~1 day each.

Each model reuses `--foreground_crop` with `--a_mask_dirname trainA_<part>_mask`
so every crop centers on that part. Whole-frame vs crop follows the standard
curriculum (`--curriculum_full_image_*`: 100% whole frame for 5 epochs, then
cosine decay to a 5% floor reached 10 epochs before the LR anneal, held after);
`--foreground_crop_start_epoch 0` means part crops are available from the first
epoch.

## Body-part grouping (validated against the real simulation h5)

The segmentation integer is the geom index (0 = background, 1 = ground_plane,
2 = c_thorax, …); groups are derived from geom **names**, not fixed ranges, so a
model rebuild cannot misroute parts:

| Part | Seg labels | Segments |
|------|-----------|----------|
| head | 3–13 | c_head, rostrum, haustellum, eyes, antennae (pedicel/funiculus/arista) |
| thorax | 2, 21, 22 | c_thorax + left/right halteres |
| abdomen | 14–18 | c_abdomen12/3/4/5/6 |
| wings | 19, 20 | left/right wing |
| legs | 23–70 | all coxa / trochanterfemur / tibia / tarsus1–5 across 6 legs |

Defined by `_bodypart_of_geom` / `resolve_bodypart_ids` in `extract_dataset.py`
(the integer groups are resolved from each simulation h5's own label map).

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
