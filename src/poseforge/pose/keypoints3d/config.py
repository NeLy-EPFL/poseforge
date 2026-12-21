from dataclasses import dataclass, field
from pathlib import Path

import yaml

from poseforge.dust.augmentation import DustAugmentationConfig
from poseforge.util import SerializableDataClass


@dataclass(frozen=True)
class ModelArchitectureConfig(SerializableDataClass):
    # Number of body keypoints to detect
    n_keypoints: int = 32
    # ResNet backbone for the feature extractor. "resnet18" (default) or
    # "resnet34". Both are BasicBlock ResNets with an identical channel layout
    # (64/64/128/256/512) and feature-map sizes, so the decoder and heads are
    # unchanged; resnet34 is deeper (~2x the receptive field) for a larger
    # effective field of view on big inputs. Must match the backbone the
    # contrastively pretrained feature-extractor weights were trained with.
    backbone: str = "resnet18"
    # Number of bins to quantize depth values (distances from camera) into
    depth_n_bins: int = 64
    # Minimum depth (distance from camera) in mm
    depth_min: float = -126
    # Maximum depth (distance from camera) in mm
    depth_max: float = -121
    # Temperature param to regulate the "softness" of the predicted x-y heatmaps
    xy_temperature: float = 0.8
    # Temperature param to regulate the "softness" of the predicted depth distributions
    depth_temperature: float = 0.8
    # Number of hidden channels in each deconv layer in the core upsampling pathway
    upsample_core_out_channels: int = 64
    # Number of hidden channels in the head that predicts depth distributions
    depth_hidden_channels: int = 128
    # Method to compute confidence scores from predicted distr ("entropy" for entropy
    # over predicted distr, "peak" for highest predicted probability in the distr)
    confidence_method: str = "entropy"
    # Number of groups in GroupNorm layers
    groupnorm_n_groups: int = 32
    # Std dev for initializing of final layers in x-y and depth heads (no ReLU after)
    pose_head_init_std: float = 1e-3
    # Std dev of multiplicative Gaussian noise applied to ResNet activations during training.
    # Set to 0.0 to disable.
    activation_noise_std: float = 0.0
    # Spatial dropout probability applied between decoder layers during training.
    # Drops entire feature map channels (Dropout2d) to prevent the decoder from
    # overfitting to synthetic-specific spatial patterns. Set to 0.0 to disable.
    decoder_spatial_dropout_p: float = 0.0
    # Number of hidden layers inserted in the x-y heatmap head. 0 (default) =
    # single 3x3 conv mapping decoder features straight to per-keypoint logits
    # (backward-compatible). N > 0 inserts N (3x3 conv -> GroupNorm -> ReLU)
    # blocks at width `heatmap_hidden_channels` BEFORE the existing final 3x3
    # conv. Receptive field of the head grows by 2 heatmap pixels per added
    # hidden layer; param count grows roughly as N * 9 * C^2.
    heatmap_n_hidden_layers: int = 0
    # Width of hidden layers in the heatmap head. Only used when
    # `heatmap_n_hidden_layers > 0`. Must be a multiple of `groupnorm_n_groups`
    # and >= `groupnorm_n_groups`.
    heatmap_hidden_channels: int = 64
    # How the x-y heatmap is decoded into a coordinate.
    # "local_window" (default): take the argmax peak and soft-argmax
    #   (expectation) only within a `xy_decode_window`-sized window around it,
    #   so a spurious secondary bump cannot drag the estimate into the empty
    #   space between two modes.
    # "global": expectation over the whole heatmap (legacy behavior; kept for
    #   A/B comparison and reproducing older results).
    # Decoding is inference/eval-only (the training loss is on the raw heatmap),
    # so this can be changed without retraining.
    xy_decode_mode: str = "local_window"
    # Side length (in heatmap pixels) of the window used when
    # `xy_decode_mode == "local_window"`. Spans peak +/- (xy_decode_window // 2).
    xy_decode_window: int = 11
    # If True, append two normalized coordinate channels (x, y in [-1, 1]) to
    # the x-y heatmap head input (CoordConv). Gives the head absolute-position
    # awareness so a keypoint that always sits in a fixed image region is less
    # likely to be predicted somewhere impossible. Relies on the input being
    # spatially registered (aligned/cropped). Depth head is unaffected.
    # Default False (opt-in); changing it changes the head's first-layer shape,
    # so a checkpoint must be trained with the same setting used at inference.
    coord_conv_enabled: bool = False
    # If True, insert a multi-head self-attention block (2D sinusoidal
    # positional encoding + residual) on the ResNet bottleneck `e4` before
    # decoding, giving every location direct global context in one hop. Targets
    # keypoint identity/plausibility errors a small receptive field can't fix.
    # Identity at init, so training starts unchanged. Adds parameters, so a
    # checkpoint must be trained and run with the same setting. Default False.
    bottleneck_attention_enabled: bool = False
    # Number of heads for the bottleneck self-attention. Must divide the
    # bottleneck channels (512 for ResNet-18). Only used when
    # `bottleneck_attention_enabled` is True.
    bottleneck_attention_n_heads: int = 4
    # Indices (into the full set of `n_keypoints` label keypoints) that the
    # model should NOT predict. The prediction heads are sized to emit only
    # the remaining (kept) keypoints, in their original relative order, so the
    # excluded keypoints are removed from the model entirely (not merely left
    # unsupervised). The training labels are sliced to the same kept subset.
    # `n_keypoints` stays the FULL label-set size (e.g. 32 canonical
    # keypoints). Empty (default) = predict all keypoints.
    excluded_keypoint_indices: tuple[int, ...] = ()

    @classmethod
    def load(cls, path: Path | str):
        # Joint segpose configs store {"pose": {...}, "bodyseg": {...}}.
        # Detect and pick the pose slice so existing inference paths stay unchanged.
        if not Path(path).is_file():
            raise FileNotFoundError(f"File does not exist: {path}")
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if isinstance(data, dict) and "pose" in data and "bodyseg" in data:
            data = data["pose"]
        return cls(**data)


@dataclass(frozen=True)
class ModelWeightsConfig(SerializableDataClass):
    # Feature extractor weights. Can be a path to the (contrastively) pretrained weights
    # or "IMAGENET1K_V1"
    feature_extractor_weights: str | None = None
    # Model weights, optional. If provided, the model will be initialized from these
    # weights (in which case feature_extractor_weights is ignored).
    model_weights: str | None = None


@dataclass(frozen=True)
class LossConfig(SerializableDataClass):
    # Loss function for x-y heatmaps ("mse" for simple mean squared error between
    # predicted and target heatmaps, "kl" for KL divergence between predicted and
    # target heatmaps treated as probability distributions)
    heatmap_loss_func: str = "kl"
    # Std dev (in heatmap pixels) of Gaussian used to generate target x-y heatmaps. Note
    # that a pixel on the heatmap may correspond to multiple pixels in the input image.
    heatmap_sigma: float = 2.0
    # --- Heatmap sigma annealing (coarse-to-fine curriculum) ---
    # When enabled, the target-heatmap Gaussian starts very coarse and is
    # annealed to a fine value over training. A coarse early target makes fine
    # local features useless, forcing the model onto large-spatial-context
    # (anatomy-tracing) features before it is allowed to refine precision.
    # Start/end are given in INPUT-IMAGE pixels and converted to heatmap pixels
    # at runtime using the model's measured stride (image_px / heatmap_px). When
    # disabled, the fixed `heatmap_sigma` above is used throughout.
    heatmap_sigma_anneal_enabled: bool = False
    # Coarse starting sigma, in input-image pixels.
    heatmap_sigma_start_image_px: float = 15.0
    # Fine ending sigma, in input-image pixels. ~4.0 matches the fixed
    # production heatmap_sigma=2.0 at the 912px / 464-heatmap stride (~1.97).
    heatmap_sigma_end_image_px: float = 4.0
    # Fraction of total training steps over which sigma decays linearly from
    # start to end; held at the end value afterwards.
    heatmap_sigma_anneal_frac: float = 0.5
    # Std dev (in depth bins) of Gaussian used to generate soft target depth distr
    depth_sigma_bins: float = 1.0
    # Weight for x-y heatmap loss term
    xy_loss_weight: float = 4.0
    # Weight for depth cross-entropy loss term
    depth_ce_loss_weight: float = 1.0
    # Weight for depth L1 loss term
    depth_l1_loss_weight: float = 0.25
    # How to handle out-of-bounds (OOB) labels (x-y outside the heatmap, or depth
    # outside [depth_min, depth_max]): "clamp" (clamp to valid range), "drop"
    # (drop every sample that has any OOB keypoint), "mask" (keep every sample but
    # exclude only the individual OOB keypoints from the loss) or "ignore".
    # "mask" is the default: a partially-OOB frame (e.g. a hind-leg claw tip off
    # the bottom edge) still trains its ~30 in-frame keypoints instead of being
    # thrown away, and a fully-OOB batch can no longer produce a zero loss without
    # a grad_fn (the crash "drop" hits on such a batch).
    oob_treatment: str = "mask"


@dataclass(frozen=True)
class AugmentationConfig(SerializableDataClass):
    """Configuration for training-time augmentations targeting sim-to-real
    transfer. Each augmentation can be independently enabled/disabled."""

    # --- RandomScaleCrop (scale jittering) ---
    # Enable random scale crop augmentation
    scale_crop_enabled: bool = False
    # Range of scale factors (log-uniform sampling). <1 = zoom-in, >1 = zoom-out
    scale_crop_range: tuple[float, float] = (0.7, 1.3)
    # Probability of applying scale crop per sample
    scale_crop_p: float = 0.5

    # --- RandomAffineJitter (translation + rotation + scale, label-aware) ---
    # Small in-plane affine jitter. Unlike scale_crop (which only zooms), this
    # also translates and rotates, breaking the fixed object position that lets
    # the model memorise which leg sits where in spatially-registered synthetic
    # data, and matching the residual misregistration of the real target frames
    # (whose registration comes from a human-labelled model). Labels are
    # transformed by the same affine; depth is unaffected (in-plane transform).
    affine_jitter_enabled: bool = False
    # Maximum absolute translation along each axis, in input-image pixels
    # (sampled uniformly in [-max, +max]).
    affine_max_translation_px: float = 50.0
    # Maximum absolute rotation in degrees (sampled uniformly in [-max, +max]).
    affine_max_rotation_deg: float = 10.0
    # Isotropic scale factor range (uniform). (1.0, 1.0) disables scaling.
    affine_scale_range: tuple[float, float] = (0.9, 1.1)
    # Probability of applying the affine jitter per sample.
    affine_p: float = 0.8

    # --- DomainRandomization (photometric jitter) ---
    # Enable domain randomization augmentation
    domain_randomization_enabled: bool = False
    # Gaussian blur sigma range
    blur_sigma_range: tuple[float, float] = (0.1, 2.0)
    # Probability of applying blur per sample
    blur_p: float = 0.3
    # Downsample-then-upsample factor range (fraction of original resolution)
    downsample_factor_range: tuple[float, float] = (0.25, 0.8)
    # Probability of applying downsample-upsample per sample
    downsample_p: float = 0.3
    # Additive Gaussian noise std range (relative to [0, 1] pixel range)
    noise_std_range: tuple[float, float] = (0.0, 0.05)
    # Probability of applying sensor noise per sample
    noise_p: float = 0.4
    # Multiplicative contrast factor range
    contrast_range: tuple[float, float] = (0.6, 1.4)
    # Additive brightness shift range
    brightness_range: tuple[float, float] = (-0.1, 0.1)
    # Probability of applying contrast/brightness jitter per sample
    contrast_p: float = 0.4
    # Gamma correction exponent range
    gamma_range: tuple[float, float] = (0.7, 1.5)
    # Probability of applying gamma correction per sample
    gamma_p: float = 0.3


@dataclass(frozen=True)
class TrainingDataConfig(SerializableDataClass):
    # Paths to training data (recursively containing atomic batches)
    train_data_dirs: list[str]
    # Paths to validation data (recursively containing atomic batches)
    val_data_dirs: list[str]
    # Frame size (height, width)
    input_image_size: tuple[int, int]
    # Numbers of samples (frames) in each pre-extracted atomic batch
    atomic_batch_n_samples: int
    # Number of variants (synthetic images made by different style transfer models)
    atomic_batch_n_variants: int
    # Number of different frames to include in each batch. Note that n_variants variants
    # of each frame will be included, so effective batch size =
    # train_batch_size * n_variants.
    # This must be a multiple of `atomic_batch_n_samples` in `AtomicBatchDataset`.
    train_batch_size: int
    # Validation batch size. Can be much smaller than train_batch_size. Must be
    # a multiple of `atomic_batch_n_samples` in `AtomicBatchDataset`
    val_batch_size: int
    # Number of workers for data loading. Use number of CPU cores if None.
    num_workers: int | None = None
    # Live dust / wall augmentation applied inside the training data loader.
    # Disabled by default; enable it and set the library/statistics paths to
    # train on freshly dusted frames without a second pre-extraction pass.
    dust_augmentation_config: DustAugmentationConfig = field(
        default_factory=DustAugmentationConfig
    )


@dataclass(frozen=True)
class OptimizerConfig(SerializableDataClass):
    # Learning rate for the pretrained feature extractor
    learning_rate_encoder: float = 3e-5
    # Learning rate for deconv layers in the upsampling core
    learning_rate_deconv: float = 3e-4
    # Learning rate for the x-y headmap head
    learning_rate_heatmap_head: float = 3e-4
    # Learning rate for the depth head
    learning_rate_depth_head: float = 3e-4
    # Weight decay for AdamW optimizer
    weight_decay: float = 1e-5
    # Number of epochs to keep the feature extractor (encoder) frozen at the
    # start of training, so only the decoder and heads learn. During these
    # epochs the encoder is fully frozen: its learning rate is set to 0, its
    # parameters have requires_grad=False, and it is kept in eval() mode so its
    # BatchNorm running statistics and dropout stay frozen (otherwise the
    # encoder would still drift toward the training distribution via BatchNorm,
    # even at learning rate 0). After this warm-up the encoder is unfrozen and
    # its learning rate restored to `learning_rate_encoder`. Set equal to the
    # total number of epochs to freeze the encoder for the entire run, or to 0
    # to disable (default).
    freeze_encoder_n_epochs: int = 0


@dataclass(frozen=True)
class KeypointMapAlignmentConfig(SerializableDataClass):
    """Silhouette-anchored contrastive alignment on the x-y keypoint MAPS.

    Opt-in output-space regularizer for direct keypoint training on synthetic
    images. Alongside the supervised synthetic stream it runs an unlabeled REAL
    stream (atomic batches packed by pack_real_atomic_batches.py, carrying the
    offline top-k silhouette matches in their labels h5). For each real frame it
    asks its predicted x-y keypoint map to be MORE similar -- cosine of the
    per-keypoint spatial probability maps -- to its best silhouette match's
    ground-truth synthetic pose than to the other (loose) synthetic poses in the
    batch: an InfoNCE at the output rather than the feature level. X-Y only --
    silhouette matching is depth-blind, so depth stays supervised on synthetic.
    The matched synthetic pose is read from a lazily filled bank of synthetic GT
    keypoints keyed by the same global id as the offline descriptor bank. See
    poseforge.pose.keypoints3d.keypoint_map_alignment.
    """

    # Master switch. When False (the default) this config is ignored and
    # training is the plain supervised keypoint run; the same entrypoint then
    # needs none of the fields below.
    enabled: bool = False
    # Directories (recursively) holding the REAL atomic batches packed by
    # pack_real_atomic_batches.py (real frames + shape_match_* in the labels h5).
    real_data_dirs: list[str] = field(default_factory=list)
    # synthetic_descriptor_bank.npz (Stage A); its row count sets the GT-keypoint
    # bank size and defines the global ids the real shape_match_* indices use.
    synthetic_bank_path: str = ""
    # synthetic_global_id_lookup.json alongside the bank (atomic-batch rel path ->
    # first global id); threads global ids onto the synthetic training stream so
    # each synthetic frame can refresh its slot in the GT-keypoint bank.
    synthetic_global_id_lookup_path: str = ""
    # Root the synthetic bank was built from (Stage A --input-basedir); synthetic
    # atomic-batch paths are resolved relative to it to recover their global ids.
    synthetic_bank_base: str = ""
    # Real atomic-batch frames consumed per step (one extra real forward per step).
    real_batch_size: int = 32
    # Loss multiplier (lambda). Keep small so alignment regularizes rather than
    # dominating the supervised keypoint objective.
    weight: float = 0.1
    # Temperature of the keypoint-map InfoNCE softmax over the candidate poses;
    # lower -> sharper preference for the single best match.
    infonce_temperature: float = 0.1
    # A real frame whose best silhouette-match cosine is below this is treated as
    # unmatched and sits out the alignment term for that step.
    min_match_similarity: float = 0.25


@dataclass(frozen=True)
class RealKeypointSupervisionConfig(SerializableDataClass):
    """Optional few-shot real supervision: a small set of REAL frames with manual
    keypoint labels, packed as atomic batches, fed as an extra supervised stream
    (the same Pose2p5DLoss as the synthetic stream, and the same training-time
    augmentations) cycled every step and up-weighted.

    Designed for a handful of labeled frames (~10): the stream is tiny, so it is
    re-seen every step and leans on augmentation; hold a couple of frames out for
    the real evaluation. This is hard target-domain supervision and is
    complementary to the (soft, unlabeled) keypoint-map alignment term.
    """

    # Master switch. When False (the default) no real supervised stream is run.
    enabled: bool = False
    # Path to the keypoint-label npz (frame_names, keypoint_names, coordinates
    # (n, 32, 2) in image pixels, visible (n, 32) bool). 2D only -- no depth, so
    # depth is left unsupervised on these frames; occluded (not-visible)
    # keypoints are excluded from the x-y loss. Frames with no visible keypoint
    # are skipped.
    labels_npz_path: str = ""
    # Directory holding the image files named in the npz. Empty -> the npz's own
    # parent directory.
    images_dir: str = ""
    # Real labeled frames consumed per step (one extra labeled forward per step);
    # clamped to the number of labeled frames available.
    batch_size: int = 8
    # Loss multiplier for the real supervised term, relative to the synthetic
    # supervised loss. > 1 up-weights the scarce real labels.
    weight: float = 1.0


@dataclass(frozen=True)
class TrainingArtifactsConfig(SerializableDataClass):
    # Base directory to save logs and model checkpoints
    output_basedir: str
    # Log training metrics every N steps
    logging_interval: int = 10
    # Save model checkpoint every N steps (NOT EPOCHS!)
    checkpoint_interval: int = 500
    # Run validation every N steps (NOT EPOCHS!)
    validation_interval: int = 500
    # Number of batches to use for each validation (useful if validation set is large)
    n_batches_per_validation: int = 300
