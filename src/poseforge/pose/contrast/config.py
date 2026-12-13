from dataclasses import dataclass

from poseforge.util import SerializableDataClass


@dataclass(frozen=True)
class ModelArchitectureConfig(SerializableDataClass):
    # Number of hidden dimensions in the contrastive projection head (3-layer MLP)
    projection_head_hidden_dim: int
    # Number of output dimensions in the contrastive projection head (3-layer MLP)
    projection_head_output_dim: int
    # ResNet backbone for the feature extractor. One of "resnet18" or
    # "resnet34". ResNet-34 is deeper (larger receptive field) but keeps the
    # same channel layout as ResNet-18, so it is a drop-in for downstream heads.
    backbone: str = "resnet18"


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
    # Temperature parameter for scaling the logits in the InfoNCE loss
    info_nce_temperature: float


@dataclass(frozen=True)
class TrainingDataConfig(SerializableDataClass):
    # Paths to training data (recursively containing atomic batches)
    train_data_dirs: list[str]
    # Paths to validation data (recursively containing atomic batches)
    val_data_dirs: list[str]
    # Numbers of samples (frames) in each pre-extracted atomic batch
    atomic_batch_n_samples: int
    # Number of variants (synthetic images made by different style transfer models)
    atomic_batch_n_variants: int
    # Number of different frames to include in each batch. Note that n_variants variants
    # of each frame will be included, so effective batch size =
    # train_batch_size * n_variants.
    # This must be a multiple of `atomic_epoch_nsamples` in `AtomicBatchDataset`.
    train_batch_size: int
    # Validation batch size. Can be much smaller than train_batch_size. Must be
    # a multiple of `atomic_epoch_nsamples` in `AtomicBatchDataset`
    val_batch_size: int
    # Frame size (height, width)
    image_size: tuple[int, int]
    # Number of workers for data loading. Use number of CPU cores if None.
    n_workers: int | None = None
    # Number of channels in input images (3 to use pretrained ResNet weights)
    n_channels: int = 3
    # Optional aligned crop applied after loading. If set, each frame is
    # reduced to a (crop_H, crop_W) window before being fed to the encoder;
    # the same window is used for every variant of a given frame so the
    # contrastive positives still share their pose content. Training uses a
    # random window per frame, validation uses a center crop. None disables
    # cropping and the full image_size is used (existing behavior).
    crop_size: tuple[int, int] | None = None
    # Pixels along each image edge that the random crop window is not
    # allowed to overlap. Use this to keep the crop centered on the subject
    # and avoid sampling the black border around it, which would otherwise
    # leak a same-style "all-black" signal across variants and contaminate
    # the contrastive loss. Ignored when crop_size is None.
    crop_border_exclude: int = 0


@dataclass(frozen=True)
class CrossDomainAlignmentConfig(SerializableDataClass):
    """Shape-weighted synthetic->real feature alignment (see
    poseforge.pose.contrast.shape_alignment). A soft, secondary term that nudges
    the encoder toward domain invariance; keep ``weight`` small so the InfoNCE
    objective stays dominant. Pass this to pretrain to enable the real stream;
    leave it None for ordinary (synthetic-only) contrastive training."""

    # Directories (recursively) holding the real atomic batches packed by
    # pack_real_atomic_batches.py (real frames + shape_match_* in the labels h5).
    real_data_dirs: list[str]
    # synthetic_descriptor_bank.npz from extract_synthetic_descriptors.py; its row
    # count sets the feature-bank size and defines the global ids.
    synthetic_bank_path: str
    # synthetic_global_id_lookup.json alongside the bank (atomic-batch rel path ->
    # first global id).
    synthetic_global_id_lookup_path: str
    # Root the synthetic bank was built from (Stage A --input-basedir); synthetic
    # atomic-batch paths are resolved relative to it to recover their global ids.
    synthetic_bank_base: str
    # Real atomic batches consumed per step (one real forward per training step).
    real_batch_size: int = 32
    # Loss multiplier (lambda): keep small so alignment regularizes, not dominates.
    weight: float = 0.1
    # EMA momentum for synthetic feature-bank updates.
    bank_momentum: float = 0.9
    # Shape-match cosine below this is treated as no match (weight 0).
    min_match_similarity: float = 0.25
    # Temperature of the softmax over the k match similarities -> target weights.
    similarity_temperature: float = 0.1
    # Real frames whose matches are all weak/stale contribute nothing.
    min_real_weight_sum: float = 1e-3

    # --- Domain-adversarial alignment (optional, complementary to the shape
    # pull above; see poseforge.pose.contrast.domain_adversarial). A small MLP
    # discriminator tries to tell real vs synthetic pooled features apart, and a
    # gradient-reversal layer trains the encoder to make the two domains'
    # feature distributions indistinguishable. It reuses the same real forward
    # as the shape pull, so it adds only a tiny MLP's worth of memory. ---
    # Weight of the domain-adversarial loss. 0 disables it; set > 0 to enable.
    adversarial_weight: float = 0.0
    # Hidden width of the domain discriminator MLP.
    adversarial_hidden_dim: int = 256
    # Asymptotic gradient-reversal strength (lambda), ramped up over training.
    adversarial_reversal_strength_max: float = 1.0
    # Steepness of the gradient-reversal sigmoid ramp (DANN schedule).
    adversarial_reversal_ramp_steepness: float = 10.0


@dataclass(frozen=True)
class OptimizerConfig(SerializableDataClass):
    # Learning rate for Adam optimizer
    adam_lr: float = 3e-4
    # Weight decay for Adam optimizer
    adam_weight_decay: float = 1e-4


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
