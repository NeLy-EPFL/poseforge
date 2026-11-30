# Style-transfer campaign — 2026-11-30

Three experiments, each isolating one axis. All runs use **batch size 16**.

| Dir | Experiment | What it tests | From discussion |
|-----|-----------|---------------|-----------------|
| `E1_spatial_targeting/` | **Spatial targeting** | Focus the model on the fly (esp. legs) at three pipeline **stages**: the input crop, the discriminator patches, and the PatchNCE patches. | #3 + #6 + NCE |
| `E2_field_of_view/` | **Field of view** | Whole native frame vs native-scale 256 crop — timing + peak RAM at batch 16. | #4 |
| `E3_bodypart_models/` | **Per-body-part specialists** | One model per body part (head/thorax/abdomen/wings/legs), crops centered on that part. | #5 |

## E1 — spatial targeting (three stages)

Same recipe everywhere; each arm adds exactly one targeting knob, so every arm
is a single-knob change from the control.

| Arm | Stage | Status |
|-----|-------|--------|
| 1 control | **crop**: foreground-biased crop, mild leg bias | ✅ runnable (`stage1_crop_control.run`) |
| 2 | **discriminator**: 70×70 PatchGAN patches weighted by foreground (symmetric, A-mask on fake / B-mask on real) | ⏳ needs B-masks + loss change |
| 3 | **NCE**: PatchNCE sampling weighted to foreground at shallow layers (0/4) — targets weak leg texture | ⏳ needs netF change |
| (opt) | **paired crop**: pick A and B crop regions jointly from both masks | ⏳ needs B-masks in dataloader |

Prerequisite for arms 2/3/paired: run `extract_foreground_masks.py` once on
`trainB` and `testB` to create `trainB_mask/` and `testB_mask/`.

## E2 / E3

See each subdir's README. E2's full-frame arm is expected to OOM at batch 16
(that is the measurement). E3's grouping is validated and its per-part mask
extraction is built — run `extract_dataset --bodypart-masks-only` first, then
train the five part models.
