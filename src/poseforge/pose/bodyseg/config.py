from dataclasses import dataclass, field
from pathlib import Path

import yaml

from poseforge.dust.augmentation import DustAugmentationConfig
from poseforge.util import SerializableDataClass


@dataclass(frozen=True)
class ModelArchitectureConfig(SerializableDataClass):
    # Number of segmentation classes (including background).
    # Reduced default set to a smaller subset (includes background).
    # Requested subset: ranges 37-39,45-47,55,61-63,69-71,77-79 plus background -> 17 classes
    n_classes: int = 17
    # Number of hidden channels in the final upsampling layer before classification
    final_upsampler_n_hidden_channels: int = 32
    # Method to compute confidence scores, "entropy" or "peak"
    confidence_method: str = "entropy"
    # Std dev of multiplicative Gaussian noise applied to ResNet activations during training.
    # Set to 0.0 to disable.
    activation_noise_std: float = 0.0
    # Whether to use the previous segmentation mask as a prior for the current frame
    use_prev_mask_prior: bool = False

    @classmethod
    def load(cls, path: Path | str):
        # Joint segpose configs store {"pose": {...}, "bodyseg": {...}}.
        # Detect and pick the bodyseg slice so existing inference paths stay unchanged.
        if not Path(path).is_file():
            raise FileNotFoundError(f"File does not exist: {path}")
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if isinstance(data, dict) and "pose" in data and "bodyseg" in data:
            data = data["bodyseg"]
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
    # Weight for the Dice loss term
    weight_dice: float = 1.0
    # Weight for the cross-entropy loss term
    weight_ce: float = 1.0
    # Optional class weights for the cross-entropy loss term. If provided, it should be
    # a list of length n_classes. If not provided, all classes are weighted equally.
    ce_class_weights: list[float] | None = None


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
    n_workers: int | None = None
    # Live dust / wall augmentation applied inside the training data loader.
    # Disabled by default; enable it and set the library/statistics paths to
    # train on freshly dusted frames without a second pre-extraction pass.
    dust_augmentation_config: DustAugmentationConfig = field(
        default_factory=DustAugmentationConfig
    )


@dataclass(frozen=True)
class OptimizerConfig(SerializableDataClass):
    learning_rate_encoder: float = 3e-5
    learning_rate_deconv: float = 3e-4
    learning_rate_segmentation_head: float = 3e-4
    weight_decay: float = 1e-5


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
