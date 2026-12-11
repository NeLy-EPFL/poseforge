# Shape-based synthetic→real alignment for contrastive pretraining

Nudge the contrastive encoder toward **synthetic/real invariance** without any
manually paired data, by using the **fly silhouette as a domain-invariant pose
observable**. We match real frames to synthetic frames by leg-shape overlap
offline, then, during contrastive training, softly pull each real frame's
feature toward the features of its shape-matched synthetic frames.

This is a **soft, secondary** term. The supervised/contrastive (InfoNCE) loss
stays dominant, so features do not collapse to silhouette-only cues — the
shape matches only bias the geometry of the embedding across the domain gap.

## Why shape

The diagnostic (fly1 vs fly5 probe) showed the keypoint model is style-robust
and not collapsed, so the remaining generalization gap is **synthetic→real**.
Silhouette/segmentation is the one pose signal we can read identically on both
domains (it generalizes because it is locally decidable), so shape overlap gives
a cross-domain pose-similarity score with no paired labels. It is coarse (real
legs render longer/blobbier, cross-domain best-match cosine ceilings ~0.6), which
is exactly why we use it as a *soft teacher*, not a hard pseudo-label.

## Descriptor (validated)

`src/poseforge/pose/contrast/shape_matching.py`. Per frame, from the accurate
binary silhouette:

1. **Body core** = morphological opening of the silhouette (removes thin legs).
2. **Canonicalize** onto a 256 canvas: center on the core centroid, scale by
   core **area** (so leg extension doesn't bias scale), rotate the body axis to
   vertical (clamped ±25°, frames are pre-registered).
3. **Legs** = canonical silhouette − re-opened core, Gaussian-blurred.
4. **Descriptor** = 48×48 downsample, flattened, mean-centered, L2-normalized
   (2304-d). Cosine similarity = one matmul.

Accuracy benchmark (synthetic testA, vs a depth-based pose reference):

| descriptor | mirror self-sim ↓ | Spearman vs depth ↑ | recall@5 ↑ |
|---|---|---|---|
| full silhouette | 0.91 | 0.795 | 0.55 |
| **legs (body removed)** | **0.39** | **0.858** | **0.60** |
| legs + L/R split | 0.41 | 0.858 | 0.60 |
| legs + L/R + bands | 0.42 | 0.855 | 0.60 |

**Removing the body is the whole win.** Explicit left/right or front/mid/hind
channel splits add nothing — a 2D spatial leg map already encodes position — so
we keep the simplest one-channel descriptor.

**Mask provenance (important):** synthetic silhouette = the accurate integer
`body_seg_maps > 0` stored in each atomic-batch h5; real silhouette = the
dataset's binary `*_mask`. Never the RGB segmentation render (colour-encoding
errors).

## Cost (100k × 100k scale)

Extraction ≈ 32 ms/frame (canonicalize dominates) → ~1.5 min on 36 cores for
100k frames. Matching = 28 ns/pair; top-k is streamed in blocks so the full
score matrix (40 GB) is never materialized. Both stages are essentially free at
this scale, and the whole thing is **offline and network-independent** — a huge
advantage over feature-matching / DANN, which recompute every step.

## Pipeline

### Stage A — synthetic descriptor bank (CPU)
`extract_synthetic_descriptors.py` → `extract_synth_descriptors.run`

Walks the E3 atomic batches, reads `body_seg_maps`, writes
`synthetic_descriptor_bank.npz`:
`descriptors (N,2304)`, `atomic_batch_rel_paths`, `atomic_batch_row`,
`frame_index`. The row order defines the **global synthetic id** (row == bank
slot) used everywhere downstream.

### Stage B — match + pack real atomic batches (CPU)
`pack_real_atomic_batches.py` → `pack_real_atomic_batches.run`

Computes real descriptors from `trainB` + `trainB_mask`, matches each real frame
to the top-k synthetic frames, and writes real atomic batches in the standard
container (real frames resized 900→912, one variant wide):

- `atomicbatch<i>_real_frames.mp4`
- `atomicbatch<i>_real_labels.h5`:
  - `accurate_mask (n,912,912) uint8` — the real binary silhouette (the "really
    accurate" mask you asked for; nearest-resized, not a colour render)
  - `shape_match_synthetic_index (n,k) int64` — global bank rows
  - `shape_match_similarity (n,k) float32` — cosine, high→low
  - `source_image_name (n,)` ; attrs `domain="real"`, `match_k`

Real frames carry **no** `dof_angles`/`keypoint_pos` (pose unknown) — the shape
matches are the soft cross-domain pose supervision instead.

### Stage C — training term (GPU)
`src/poseforge/pose/contrast/shape_alignment.py`:
`SyntheticFeatureBank` (momentum, one slot per synthetic frame) +
`shape_alignment_loss`.

## Where it plugs into `contrast/pipeline.py`

The real matches are almost never in the current synthetic mini-batch, so we
keep a **MoCo-style momentum bank** of pooled synthetic features, refreshed each
step, and the real term reads it. Alignment is applied on `h_features_pooled`
(the global descriptor the heads consume) — **not** the spatial `h_features`, so
localization is preserved.

Two prerequisites:

1. **Synthetic global ids in the train loader.** Stage A fixes the global-id
   order; expose, per synthetic frame, its bank row. Simplest: have Stage A also
   write `synthetic_global_id_lookup.json` (`rel_path → first_global_id`) and
   have the contrastive dataset attach `global_id = offset + arange(n_frames)`
   as sim-data (it already loads per-atomic-batch sim-data via
   `load_atomic_batch_sim_data`). The current loop drops sim-data (`_`); keep it.
2. **A real loader.** An `AtomicBatchDataset` over the Stage-B real batches with
   `n_variants=1`, requesting keys `["shape_match_synthetic_index",
   "shape_match_similarity"]`, iterated in lockstep (cycled) with the synthetic
   loader.

Sketch of the added lines in `train(...)` (around pipeline.py:261–299):

```python
# --- setup (once) ---
feature_bank = SyntheticFeatureBank(
    n_synthetic=synthetic_bank_size, feature_dim=h_features_pooled_dim,
    momentum=shape_alignment_config.bank_momentum, device=self.device,
)
real_iterator = itertools.cycle(real_train_loader)

# --- inside the step, after the existing synthetic forward ---
for step_idx, (atomic_batches, synthetic_sim_data) in enumerate(train_loader):
    ...
    pred_dict = self.model(collapsed_batch)
    h_features_pooled = pred_dict["h_features_pooled"]          # (n_var*n_samples, d)
    loss = self.loss_func(z_features, n_samples=n_samples, n_variants=n_variants)

    # refresh bank with this step's synthetic frames (one id per frame, repeated
    # across variants -> take the per-sample ids)
    synthetic_global_ids = synthetic_sim_data["global_id"].to(self.device)  # (n_samples,)
    pooled_per_sample = h_features_pooled.view(n_variants, n_samples, -1).mean(0)
    feature_bank.update(synthetic_global_ids, pooled_per_sample)

    # real forward + shape-weighted alignment
    real_frames, real_sim_data = next(real_iterator)
    real_collapsed = collapse_batch(concat_atomic_batches(
        real_frames.to(self.device, non_blocking=True)))          # n_variants=1
    with torch.amp.autocast(self.device_type, enabled=self.use_float16):
        real_pred = self.model(real_collapsed)
        align_loss, align_metrics = shape_alignment_loss(
            real_pred["h_features_pooled"],
            real_sim_data["shape_match_synthetic_index"].long().to(self.device),
            real_sim_data["shape_match_similarity"].to(self.device),
            feature_bank, shape_alignment_config,
        )
    loss = loss + align_loss        # align_loss already scaled by config.weight

    optimizer.zero_grad(set_to_none=True)
    grad_scaler.scale(loss).backward()
    grad_scaler.step(optimizer)
```

`align_metrics` (`active_fraction`, `mean_cosine`) go to TensorBoard;
`active_fraction` ramps up as the bank fills early in training.

### Tuning / guardrails
- `shape_alignment_config.weight` (λ, default 0.1): keep the InfoNCE term
  dominant. Start 0.05–0.1; watch that InfoNCE alignment metrics don't degrade.
- `min_match_similarity` (0.25): ignore weak cross-domain matches.
- `similarity_temperature` (0.1): lower → trust the single best match more.
- Optional v2: add a self-supervised InfoNCE on real augmentation views (two
  crops of the same real frame as positives) as a **separate** term — do **not**
  pool real+synthetic into one InfoNCE (they would repel).

## Stage C is wired in

The sketch above is implemented (off by default, baseline training byte-identical):
- `config.CrossDomainAlignmentConfig` — real data dirs, bank/lookup paths, weight,
  bank momentum, match floor, temperature.
- `pipeline.train(..., shape_alignment_config=...)` — builds the momentum bank +
  real loader and adds the alignment term; logs `Loss/ShapeAlignment`,
  `ShapeAlignment/ActiveFraction`, `ShapeAlignment/MeanCosine`.
- `AtomicBatchDataset` gained `extra_label_keys` (real match keys) and optional
  per-frame `shape_bank_global_id` emission (keyed via the Stage A lookup).
- Entrypoint `src/poseforge/pose/contrast/scripts/run_shape_aligned_pretraining.py`.
- Runners: `scripts_on_cluster/contrastive_shape_aligned_912_training/` (H100 + B200).

## Run order

```bash
sbatch scripts_on_cluster/shape_cross_domain/extract_synth_descriptors.run           # Stage A
sbatch scripts_on_cluster/shape_cross_domain/pack_real_atomic_batches.run             # Stage B
sbatch scripts_on_cluster/contrastive_shape_aligned_912_training/shape_aligned_912_4variants_b200.run  # Stage C
```

Offline outputs land in `/work/upramdya/stimpfli/poseforge/style_transfer/shape_cross_domain`
(`synthetic_bank/` + `real_atomic_batches/`).

> **TODO before Stage A / Stage C:** set `INPUT_BASEDIR` (Stage A) and `atomic_base`
> (Stage C runner) to the E3 `strided_x20` atomic-batch output once it is generated.
> They must be the same path — the Stage C `synthetic-bank-base` uses it to resolve
> each synthetic frame's global id.
