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

| Arm | Stage | Script |
|-----|-------|--------|
| 1 control | **crop**: foreground-biased crop, mild leg bias | `stage1_crop_control.run` |
| 2 | **discriminator**: 70×70 PatchGAN patches weighted by foreground (symmetric, A-mask on fake / B-mask on real) | `stage2_disc.run` |
| 3 | **NCE**: PatchNCE sampling biased to foreground on the main term — targets weak leg texture | `stage3_nce.run` |
| 4 | **paired crop**: place the B crop on the B foreground nearest the A crop center | `stage4_paired_crop.run` |

All built. Prerequisite for arms 2 and 4: `sbatch mask_prep/extract_domain_b_masks.run`
first (domain-B masks). Arms are single-knob changes vs arm 1.

## E2 / E3

See each subdir's README. E2's full-frame arm is expected to OOM at batch 16
(that is the measurement). E3's grouping is validated and its per-part mask
extraction is built — run `extract_dataset --bodypart-masks-only` first, then
train the five part models.
