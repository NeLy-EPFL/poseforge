"""Contrastive pretraining with shape-based synthetic->real alignment.

Same as run_contrastive_pretraining.py, plus a CrossDomainAlignmentConfig that
turns on the real stream: real frames (packed by pack_real_atomic_batches.py)
are fed alongside the synthetic atomic batches, and their pooled features are
softly pulled toward the features of their shape-matched synthetic frames via a
momentum feature bank. The InfoNCE objective is unchanged and stays dominant;
set alignment weight small. See scripts_on_cluster/shape_cross_domain/README.md.
"""
import logging

logging_level = logging.INFO
logging.basicConfig(
    level=logging_level, format="%(asctime)s - %(levelname)s - %(message)s"
)

import torch
from pathlib import Path
from torchsummary import summary

import poseforge.pose.contrast.config as config
from poseforge.pose.contrast import (
    ContrastivePretrainingPipeline,
    ContrastivePretrainingModel,
    InfoNCELoss,
)
from poseforge.util import set_random_seed, get_hardware_availability


def pretrain_shape_aligned_model(
    n_epochs: int,
    model_architecture_config: config.ModelArchitectureConfig,
    model_weights_config: config.ModelWeightsConfig,
    loss_config: config.LossConfig,
    training_data_config: config.TrainingDataConfig,
    optimizer_config: config.OptimizerConfig,
    training_artifacts_config: config.TrainingArtifactsConfig,
    shape_alignment_config: config.CrossDomainAlignmentConfig,
    seed: int = 42,
) -> None:
    """Pretrain a contrastive model with the cross-domain shape-alignment term."""
    set_random_seed(seed)
    hardware_avail = get_hardware_availability(check_gpu=True, print_results=True)
    if len(hardware_avail["gpus"]) == 0:
        raise RuntimeError("No GPU available for training")
    torch.backends.cudnn.benchmark = True

    # Save configs
    configs_dir = Path(training_artifacts_config.output_basedir) / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    model_architecture_config.save(configs_dir / "model_architecture_config.yaml")
    if model_weights_config is not None:
        model_weights_config.save(configs_dir / "model_weights_config.yaml")
    loss_config.save(configs_dir / "loss_config.yaml")
    training_data_config.save(configs_dir / "data_config.yaml")
    optimizer_config.save(configs_dir / "optimizer_config.yaml")
    training_artifacts_config.save(configs_dir / "artifacts_config.yaml")
    shape_alignment_config.save(configs_dir / "shape_alignment_config.yaml")

    # Initialize models
    model = ContrastivePretrainingModel.create_architecture_from_config(
        architecture_config=model_architecture_config
    )
    model.load_weights_from_config(weights_config=model_weights_config)
    print("========== Feature Extractor Summary ==========")
    summary_input_size = (
        tuple(training_data_config.crop_size)
        if training_data_config.crop_size is not None
        else tuple(training_data_config.image_size)
    )
    summary(model.feature_extractor.cuda(), (3, *summary_input_size))
    print("=========== Projection Head Summary ===========")
    summary(model.projection_head.cuda(), (model.feature_extractor.output_channels,))

    # Initialize InfoNCE loss + pipeline
    info_nce_loss_func = InfoNCELoss.create_from_config(loss_config)
    pipeline = ContrastivePretrainingPipeline(
        contrastive_pretraining_model=model,
        info_nce_loss_func=info_nce_loss_func,
        device="cuda",
        use_float16=True,
    )

    # Train with the shape-alignment term enabled
    pipeline.train(
        n_epochs=n_epochs,
        data_config=training_data_config,
        optimizer_config=optimizer_config,
        artifacts_config=training_artifacts_config,
        seed=seed,
        shape_alignment_config=shape_alignment_config,
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(
        pretrain_shape_aligned_model,
        prog=f"python {Path(__file__).name}",
        description="Contrastive pretraining with cross-domain shape alignment.",
    )
