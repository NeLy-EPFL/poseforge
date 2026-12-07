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

## Augmentation (all six models)

Every crop now gets a **±15 px translation jitter** (reduced from ±50) and a
**±10° in-plane rotation** (`--crop_rotation_deg`), applied about the crop center
before the window is cut (so corners pull in real surrounding pixels, not black).
Domain A and B get independent rotation angles.

## Legs → two joint-centered models

The whole-legs model is replaced by **two leg models centered on a joint keypoint**
instead of the legs-mask centroid (`--joint_crop`):

- `legs_femurtibia` — centers on the **femur–tibia joint** (proximal end of `<leg>_tibia`).
- `legs_tibiatarsus` — centers on the **tibia–tarsus joint** (proximal end of `<leg>_tarsus1`).

Each sample picks one of the 6 legs at random. These two models still load
`trainA_legs_mask` as the A silhouette, but the crop **center** comes from the
keypoint, not the mask.

### Extra prerequisite for the two leg models — keypoint NPZ

`--joint_crop` reads leg-segment endpoints from a keypoint annotation NPZ:

    <dataroot>/annotations/trainA_bodyparts.npz   (and testA_bodyparts.npz)

`[N, K, 2, 2]` with keys `rel_paths` / `xy` / `segment_names`, where `segment_names`
includes `<leg>_tibia` and `<leg>_tarsus1` for all six legs. **The frame `rel_paths`
must match this dataset's `trainA/`/`testA/` image paths** (for example
`trainA/<stem>.jpg`), with xy in those images' pixel coordinates. If the NPZ is
missing the run aborts at startup with a clear message. Override the location with
`--joint_annotation_root` / `--joint_annotation_suffix`.

These come from the **synthetic (domain-A) NeuroMechFly** keypoints, so the NPZ is
generated the same filename-driven way as the per-part masks: Step 1b reads the
domain-A image names already on disk, recovers each `(trial, segment, subsegment,
frame)`, and reads the leg keypoints for exactly those frames from each subsegment's
`processed_simulation_data.h5` — no frame reselection, so the annotations align 1:1
with the images and masks. The four mask-centroid models do not need this.

## Step 1b — write the leg-joint keypoint NPZ (CPU job, leg models only)

```bash
sbatch ../mask_prep/extract_bodypart_annotations.run
```

It writes `annotations/trainA_bodyparts.npz` + `annotations/testA_bodyparts.npz`
under the dataset root. **`DATASET_DIR` in that run file must be the SAME dataset
`exp_bodypart.run` trains on** (so `--joint_crop` finds the NPZ), and
`NMF_RENDERING_DIR` must be the SAME NeuroMechFly tree the dataset was extracted
from (same as `extract_bodypart_masks_from_segmentation.run`). Underlying script:
`src/poseforge/style_transfer/scripts/extract_bodypart_annotations.py`.

## Step 2 — train (once masks + the keypoint NPZ exist)

```bash
sbatch exp_bodypart.run head
sbatch exp_bodypart.run thorax
sbatch exp_bodypart.run abdomen
sbatch exp_bodypart.run wings
sbatch exp_bodypart.run legs_femurtibia
sbatch exp_bodypart.run legs_tibiatarsus
```

## Inference caveat (why this is a test, not the default)

Five models = five independent style spaces. Stitching their outputs risks a
**style discontinuity along part boundaries** — a consistent anatomical edge a
downstream segmenter/pose net can latch onto, worse than single-model tile
seams. Route tiles by the segmentation part-map and blend across boundaries, and
compare the seams against a single foreground-biased model before adopting this.
If seams hurt, the seam-free alternative is one model with part-conditioned
normalisation.
