# E1 — spatial targeting at three stages

Apply "focus on the fly, especially the legs" at each stage where CUT handles
space, one knob per arm.

All arms run the standard field-of-view **curriculum**: each sample takes the
whole frame (resize, no mask) with a probability held at 100% for the first 5
epochs, then cosine-decaying to a 5% floor by epoch 150 and held there; otherwise
a foreground crop — early training is mostly whole flies (easy global style),
late training mostly zoomed crops. The floor is reached 10 epochs before the LR
anneal begins, so the input distribution is fixed before and throughout the
anneal (data and LR never move at once). All arms: batch 16, 36h, 200 epochs
(160 flat + 40 LR anneal).

## Stage 1 — input crop  (`stage1_crop_control.run`, runnable)
`--foreground_crop` samples the A crop center from the A silhouette mask;
`--foreground_periphery_power` biases toward peripheral thin structures (legs).
Domain B is center-cropped (its fly is frame-centered) so the two crop
distributions stay comparable. Whole-frame vs crop is governed by the curriculum
above (`--curriculum_full_image_*`); `--foreground_crop_start_epoch 0` means crops
are available from the first epoch (no separate hard warmup).

## Stage 2 — discriminator patches  (`stage2_disc.run`)
The discriminator is a 70×70 PatchGAN (`netD=basic`): it scores a grid of ~70×70
regions, many straddling fly+background. `--discriminator_foreground_weight`
(default 1.0 = off; the arm uses 0.2) weights each patch score by its foreground
*fraction* (area-pooled mask), so background patches count less. Symmetric:
`D_fake` + `G_GAN` by the A-mask (aligned with `fake_B`), `D_real` by the
B-mask. Needs domain-B masks.

## Stage 3 — PatchNCE patches  (`stage3_nce.run`)
`--nce_foreground_weight` (default 1.0 = off; the arm uses 0.2) biases the
`num_patches` NCE sample locations toward the foreground on the main
real_A→fake_B term (shared across the batch, so the mask is batch-averaged and
weights stay all-positive). Aimed at weak fine-texture matching on the legs.
Uses only the A-mask.

## Stage 4 — paired crop  (`stage4_paired_crop.run`)
`--paired_crop`: pick the A crop region from the A mask, then place the B crop on
the B foreground nearest that same center, so sim and real crops land on
comparable body regions (the discriminator compares sim-leg vs real-leg, not
sim-leg vs real-abdomen). Negligible cost (one nearest-foreground lookup).
Needs domain-B masks.

## Prerequisite (arms 2 and 4)
Domain-B masks, via the CPU job:
```bash
sbatch ../mask_prep/extract_domain_b_masks.run
```
Check `trainB_mask/_preview_overlays/` before relying on the masks. Arms are
single-knob changes; run `stage1_crop_control.run` as the baseline.
