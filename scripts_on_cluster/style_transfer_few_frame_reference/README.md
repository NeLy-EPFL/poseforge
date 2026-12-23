# Few-frame-reference style transfer

Learn the texture of **one real fly** from a handful of hand-labelled frames, and map
it onto all synthetic NeuroMechFly renders. Texture was the quality bottleneck; with
one fly's appearance as the target and anatomy-matched crop pairs, texture is the
only thing the discriminator can tell apart.

- **Real domain (B):** labelled frames of `G251xCI80_refocus_young_fly000`
  (trial001: 2143 2473 4545 4665 5053; trial002: 2855 3177 4077 4507 6397), with the
  30 leg joints (6 legs × ThC, CTr, FTi, TiTa, Claw) labelled on each (trial001 4545: RF and RH were swapped at labelling and corrected
  on 2026-12-16; the originals are kept as `keypoint_labels.before_rf_rh_swap.*`).
- **Synthetic domain (A):** the existing `aymanns2022_multiprior_spotlight_dataset`
  (`trainA`, masks, and `annotations/trainA_bodyparts.npz`), symlinked, not copied.

## How crops are paired (`--keypoint_matched_crop`, CUT fork)

1. The synthetic crop center is sampled on the synthetic fly mask.
2. **Leg crop** (center within 30 px of a leg segment): the real crop goes on the
   same leg, same segment, same fraction along it, same offset from it.
3. **Body crop** (head, thorax, wings, abdomen): the center keeps its offset from the
   thorax-coxa (ThC) centroid. ThC joints are fixed on the body and both flies are
   aligned, so only a shift is taken per frame pair, plus one global body scale
   (real fly ≈ 1.15× the rendered one in pixels; estimated from front-to-hind ThC
   distances, confirmed by head position). No per-pair scale or rotation.
4. **Mirror augmentation:** CUT's random left-right flip stays on; both crops of a
   pair flip together (flies are bilaterally symmetric, and the match is kept).
   Both crops also share the ±10° rotation. Native pixel scale, no curriculum.

## Steps

**0. Code.** The matching lives in the CUT fork
(`contrastive-unpaired-translation`: `cut/data/base_dataset.py`,
`cut/data/unaligned_dataset.py`, `cut/options/base_options.py`) and in
`train_cut_model.py` here. Commit both repos and pull them on the cluster.

**1. Reference frames → cluster.** Copy the local folder (frames.npz, keypoint_labels.npz):

```bash
rsync -av ~/Downloads/few_frame_style_reference/frames.npz ~/Downloads/few_frame_style_reference/keypoint_labels.npz <cluster>:/work/upramdya/stimpfli/poseforge/data/few_frame_style_reference/G251xCI80_refocus_young_fly000/
```

**2. Check the synthetic keypoints exist** (made for the E3 leg-joint models):
`$WORK/$USER/poseforge/style_transfer_datasets/nmf/aymanns2022_multiprior_spotlight_dataset/annotations/trainA_bodyparts.npz`.
If missing, run `../style_transfer_training/20261130_campaign/mask_prep/extract_bodypart_annotations.run`.

**3. Build the datasets** (CPU, a minute each):

```bash
sbatch build_dataset.run few_frame_reference_10frames
sbatch build_dataset.run few_frame_reference_1frame G251xCI80_refocus_young_fly000_trial002_frame_000002855
```

Frame trial002 2855 is the single-frame reference: its legs are very asymmetric, so it
shows many different leg poses.

The builder converts the real frames from the video's limited range (16–235) to
full range, which is how the existing real-domain images are stored, and refuses to
run if under 90% of `trainA` has synthetic keypoints.

**4. Train** (H100, ≤ 24 h):

```bash
sbatch train.run few_frame_reference_10frames
# read "body scale B/A = ..." in its log, then give the 1-frame arm the same value:
sbatch train.run few_frame_reference_1frame 1.15
```

**5. Texture variants** (against wiggly texture). Same arguments as `train.run`;
each changes exactly one thing:

```bash
sbatch train_large_generator.run few_frame_reference_10frames
sbatch train_discriminator_augmentation.run few_frame_reference_10frames
```

- `train_large_generator.run`: generator width 64 instead of SinCUT's 10 (0.8 M →
  31 M parameters), to test whether the wiggles come from too small a generator.
  The discriminator keeps width 8, so it gains no capacity to memorise the few real
  frames, and the learning rate stays 0.002.
- `train_discriminator_augmentation.run`: DiffAugment (random translation + cut-out
  square, applied to real and generated crops alike) on the discriminator inputs
  only. The generator's inputs and outputs are untouched, so the learned style is
  still the real fly's; the discriminator just cannot memorise the few real frames.

- `train_large_generator_edge_loss.run`: the large generator plus the mask-aware
  background edge loss (`--lambda_edge 1.0`, as in the 2026-06 ablation exp6): any
  edge the generator draws where the synthetic silhouette says background is
  penalised, against hallucinated structures around the fly. It does not constrain
  the inside of the fly.

- `train_large_generator_edge_loss_augmentation.run`: the edge-loss job plus the
  discriminator augmentation, in case the hallucinations come from a discriminator
  that memorised the real frames.
- `train_large_generator_edge_loss_augmentation_more_patches.run`: that plus
  stronger content loss: PatchNCE on 64 locations per crop instead of SinCUT's 1
  (weight kept at 4; the loss already grows about 4x).

Run them on the 1-frame dataset too (`... few_frame_reference_1frame 1.15`) once the
10-frame results show which one helps.

## What to watch

- **Discriminator memorization** (only 1–10 real images): D losses collapsing, or
  the same real patch pattern stamped everywhere. With the non-saturating GAN loss,
  `D_fake` near 0 means the discriminator spots every fake; ln 2 ≈ 0.69 means it
  cannot tell. R1, rotation and the `discriminator_augmentation` variant help.
- **Compare arms** on the same held-out synthetic frames: by eye, and by the
  downstream pose error on real flies.

Data loading is ~36 ms per sample per worker (rotation is applied to a window
around each crop only), so 16 workers give ~440 samples/s.
