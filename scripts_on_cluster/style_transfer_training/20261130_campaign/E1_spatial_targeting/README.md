# E1 — spatial targeting at three stages

Apply "focus on the fly, especially the legs" at each stage where CUT handles
space, one knob per arm.

## Stage 1 — input crop  (`stage1_crop_control.run`, runnable)
`--foreground_crop` samples the A crop center from the A silhouette mask;
`--foreground_periphery_power` biases toward peripheral thin structures (legs).
Domain B is center-cropped (its fly is frame-centered) so the two crop
distributions stay comparable. `--foreground_crop_start_epoch` runs a full-image
warmup first.

## Stage 2 — discriminator patches  (pending)
The discriminator is a 70×70 PatchGAN (`netD=basic`, `n_layers_D=3`): it scores
a grid of ~70×70 regions. Many straddle fly+background, so weight the grid by a
**downsampled, soft** foreground mask rather than hard-zeroing. Symmetric now
that B has masks: weight `D_fake` + `G_GAN` by the A-mask (aligned with
`fake_B`), and `D_real` by the B-mask.

## Stage 3 — PatchNCE patches  (pending)
Weight the `num_patches` NCE sample locations toward the foreground, at the
shallow layers (0/4) where uniform sampling otherwise drowns in background.
This is the arm aimed at weak fine-texture matching on the legs.

## Optional — paired crop from both masks  (pending)
Instead of choosing A and B crops independently, choose a single target region
and crop **both** flies there (snapped to each one's own foreground). Because
both flies are aligned and centered, this puts the sim crop and the real crop on
comparable body regions, so the discriminator compares sim-leg vs real-leg
rather than sim-leg vs real-abdomen — style, not framing. Cost is negligible
(one nearest-foreground lookup per sample). Requires B-masks in the dataloader.

## Prerequisite
```bash
python -m poseforge.style_transfer.scripts.extract_foreground_masks \
    --input-dir <dataroot>/trainB --output-dir <dataroot>/trainB_mask
python -m poseforge.style_transfer.scripts.extract_foreground_masks \
    --input-dir <dataroot>/testB  --output-dir <dataroot>/testB_mask
```
Check `trainB_mask/_preview_overlays/` before relying on the masks.
