import json
import torch
import logging
import numpy as np
import matplotlib.pyplot as plt
from time import time
from collections import defaultdict
from itertools import chain
from tqdm import tqdm
from datetime import datetime
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

import poseforge.pose.keypoints3d.config as config
from poseforge.pose.data.synthetic import (
    init_atomic_dataset_and_dataloader,
    atomic_batches_to_simple_batch,
)
from poseforge.pose.keypoints3d import Pose2p5DModel, Pose2p5DLoss
from poseforge.pose.keypoints3d.keypoint_map_alignment import (
    SyntheticKeypointBank,
    keypoint_map_alignment_loss,
)


def _cycle(data_loader: DataLoader):
    """Yield batches from a loader forever, re-iterating at each epoch end. Used
    to drive the (shorter) real stream alongside the synthetic training loop."""
    while True:
        for batch in data_loader:
            yield batch
from poseforge.util.sys import (
    clear_memory_cache,
    check_mixed_precision_status,
    set_random_seed,
)
from poseforge.util.ml import count_module_parameters, count_optimizer_parameters


class Pose2p5DPipeline:
    def __init__(
        self,
        model: Pose2p5DModel,
        loss_func: Pose2p5DLoss | None = None,
        device: torch.device | str = "cuda",
        use_float16: bool = True,
    ):
        """
        Args:
            model (Pose2p5DModel): Model to train.
            loss_func (Pose2p5DLoss | None): Loss function. Not required if
                performing inference only.
            device (torch.device | str): Device to use for training.
            use_float16 (bool): Whether to use mixed-precision in training.
        """
        self.model = model.to(device)
        self.loss_func = loss_func.to(device) if loss_func else None
        self.device = device
        if torch.cuda.is_available() and "cuda" in str(self.device):
            self.device_type = "cuda"
        else:
            self.device_type = "cpu"
        self.use_float16 = use_float16

    def train(
        self,
        n_epochs: int,
        data_config: config.TrainingDataConfig,
        optimizer_config: config.OptimizerConfig,
        artifacts_config: config.TrainingArtifactsConfig,
        augmentation_config: config.AugmentationConfig | None = None,
        keypoint_map_alignment_config: config.KeypointMapAlignmentConfig | None = None,
        real_keypoint_supervision_config: (
            config.RealKeypointSupervisionConfig | None
        ) = None,
        seed: int = 42,
    ):
        # Set seed for reproducibility
        set_random_seed(seed)

        # Set up augmentations
        scale_crop_aug = None
        affine_jitter_aug = None
        domain_rand_aug = None
        if augmentation_config is not None:
            if augmentation_config.scale_crop_enabled:
                from poseforge.pose.data.augmentations import RandomScaleCrop
                scale_crop_aug = RandomScaleCrop(
                    scale_range=augmentation_config.scale_crop_range,
                    p=augmentation_config.scale_crop_p,
                )
                scale_crop_aug.train()
                logging.info(f"Scale crop augmentation enabled: {scale_crop_aug}")
            if augmentation_config.affine_jitter_enabled:
                from poseforge.pose.data.augmentations import RandomAffineJitter
                affine_jitter_aug = RandomAffineJitter(
                    max_translation_px=augmentation_config.affine_max_translation_px,
                    max_rotation_deg=augmentation_config.affine_max_rotation_deg,
                    scale_range=augmentation_config.affine_scale_range,
                    p=augmentation_config.affine_p,
                )
                affine_jitter_aug.train()
                logging.info(f"Affine jitter augmentation enabled: {affine_jitter_aug}")
            if augmentation_config.domain_randomization_enabled:
                from poseforge.pose.data.augmentations import DomainRandomization
                domain_rand_aug = DomainRandomization(
                    blur_sigma_range=augmentation_config.blur_sigma_range,
                    blur_p=augmentation_config.blur_p,
                    downsample_factor_range=augmentation_config.downsample_factor_range,
                    downsample_p=augmentation_config.downsample_p,
                    noise_std_range=augmentation_config.noise_std_range,
                    noise_p=augmentation_config.noise_p,
                    contrast_range=augmentation_config.contrast_range,
                    brightness_range=augmentation_config.brightness_range,
                    contrast_p=augmentation_config.contrast_p,
                    gamma_range=augmentation_config.gamma_range,
                    gamma_p=augmentation_config.gamma_p,
                )
                domain_rand_aug.train()
                logging.info(f"Domain randomization enabled: {domain_rand_aug}")

        # Optional silhouette-anchored keypoint-map alignment (extra real stream).
        align_config = (
            keypoint_map_alignment_config
            if keypoint_map_alignment_config is not None
            and keypoint_map_alignment_config.enabled
            else None
        )
        synthetic_global_id_lookup = None
        synthetic_global_id_base = None
        if align_config is not None:
            synthetic_global_id_lookup = json.loads(
                Path(align_config.synthetic_global_id_lookup_path).read_text()
            )
            synthetic_global_id_base = Path(align_config.synthetic_bank_base)

        # Set up training and validation data. When alignment is on, the
        # synthetic stream also carries each frame's descriptor-bank global id,
        # used to key the GT-keypoint bank.
        train_ds, train_loader = self._init_training_dataset_and_dataloader(
            data_config,
            global_id_lookup=synthetic_global_id_lookup,
            global_id_base=synthetic_global_id_base,
        )
        val_ds, val_loader = self._init_validation_dataset_and_dataloader(data_config)
        n_batches_per_epoch = len(train_loader)

        # The real stream (unlabeled real frames + their offline silhouette
        # matches) and the lazily filled bank of synthetic GT keypoints.
        keypoint_bank, real_batch_iterator = None, None
        if align_config is not None:
            keypoint_bank, real_batch_iterator = self._init_keypoint_map_alignment(
                data_config, align_config
            )

        # Optional few-shot real supervision: a small labeled real stream run
        # with the same supervised loss, cycled every step and up-weighted.
        real_supervision_config = (
            real_keypoint_supervision_config
            if real_keypoint_supervision_config is not None
            and real_keypoint_supervision_config.enabled
            else None
        )
        real_supervised_iterator = None
        if real_supervision_config is not None:
            real_supervised_iterator = self._init_real_supervised_stream(
                data_config, real_supervision_config
            )

        # Set up logging dir and logger
        log_dir = Path(artifacts_config.output_basedir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))

        # Set up checkpointing dir
        checkpoint_dir = Path(artifacts_config.output_basedir) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Set up optimizer
        optimizer = self._create_optimizer(optimizer_config)

        # Encoder freezing for the first N epochs so only the decoder/heads
        # learn. A proper freeze is three things, not just a zero learning
        # rate: (1) the encoder LR is set to 0 (its param group is index 0 in
        # _create_optimizer()), (2) requires_grad is set to False on the
        # encoder so no gradients or optimizer state accumulate and the
        # backward pass skips it, and (3) the encoder is kept in eval() mode so
        # its BatchNorm running statistics and dropout stay frozen. Without (3)
        # the encoder keeps updating BatchNorm running statistics from the
        # training batches on every forward pass and so still drifts toward the
        # training distribution, even at learning rate 0 -- which defeats the
        # purpose of loading a pretrained, domain-invariant encoder.
        # _set_model_to_train_mode() re-applies the encoder eval() after every
        # self.model.train() call so the freeze survives validation passes.
        freeze_encoder_n_epochs = optimizer_config.freeze_encoder_n_epochs
        encoder_target_lr = optimizer_config.learning_rate_encoder
        self._encoder_frozen = False
        if freeze_encoder_n_epochs > 0:
            self._encoder_frozen = True
            optimizer.param_groups[0]["lr"] = 0.0
            for encoder_param in self.model.feature_extractor.parameters():
                encoder_param.requires_grad = False
            logging.info(
                f"Encoder frozen (learning rate 0, requires_grad False, "
                f"BatchNorm and dropout in eval) for the first "
                f"{freeze_encoder_n_epochs} epoch(s). It will be unfrozen and "
                f"its learning rate restored to {encoder_target_lr} at epoch "
                f"{freeze_encoder_n_epochs}."
            )

        # Set up mixed-point training
        grad_scaler = torch.amp.GradScaler(self.device_type, enabled=self.use_float16)
        self._check_amp_status_for_model_params(
            grad_scaler, subtitle="Model parameters before training"
        )

        # Check if loss function is provided
        if self.loss_func is None:
            raise ValueError("Loss function must be provided for training")

        # Heatmap-sigma annealing bookkeeping. The image->heatmap stride is
        # measured lazily from the first forward pass (it depends on the input
        # size and the model), then reused for the whole run.
        total_steps = max(1, n_epochs * n_batches_per_epoch)
        heatmap_image_to_heatmap_stride = None
        if self.loss_func.heatmap_sigma_anneal_enabled:
            logging.info(
                "Heatmap sigma annealing enabled: "
                f"{self.loss_func.heatmap_sigma_start_image_px:.1f}px -> "
                f"{self.loss_func.heatmap_sigma_end_image_px:.1f}px (image space) "
                f"over the first {self.loss_func.heatmap_sigma_anneal_frac:.0%} "
                f"of {total_steps} steps."
            )

        # Training loop
        self._set_model_to_train_mode()
        # Number of consecutive batches that had no in-frame x-y keypoints. A
        # few scattered empty batches (e.g. a clip where the fly's legs leave
        # the crop) are tolerated and only logged; a long run of them means the
        # whole dataset is off-frame (a crop / input_image_size / data bug) and
        # training is aborted rather than silently wasting an epoch on it.
        consecutive_empty_batches = 0
        # Most recent keypoint-map alignment diagnostics (active fraction, mean
        # positive/negative cosine), logged at each logging interval when the
        # alignment term is on.
        latest_align_metrics = None
        for epoch_idx in range(n_epochs):
            # Unfreeze encoder when the warm-up period is over: restore
            # gradients, the encoder learning rate, and (via
            # _set_model_to_train_mode) train mode so BatchNorm resumes updating.
            if epoch_idx == freeze_encoder_n_epochs and freeze_encoder_n_epochs > 0:
                optimizer.param_groups[0]["lr"] = encoder_target_lr
                for encoder_param in self.model.feature_extractor.parameters():
                    encoder_param.requires_grad = True
                self._encoder_frozen = False
                self._set_model_to_train_mode()
                logging.info(
                    f"Encoder unfrozen at epoch {epoch_idx}. "
                    f"Encoder LR set to {encoder_target_lr}."
                )

            logging.info(
                f"Starting epoch {epoch_idx} out of {n_epochs} at {datetime.now()}"
            )
            running_loss_dict = defaultdict(lambda: 0.0)
            epoch_start_time = time()
            running_start_time = time()

            for step_idx, (atomic_batches_frames, atomic_batches_sim_data) in enumerate(
                train_loader
            ):
                frames_collapsed, sim_data_collapsed = atomic_batches_to_simple_batch(
                    atomic_batches_frames, atomic_batches_sim_data, device=self.device
                )

                # Apply training-time augmentations (before forward pass).
                # Slice labels to the keypoints the model actually predicts.
                keypoint_pos = self._select_predicted_keypoints(
                    sim_data_collapsed["keypoint_pos"]
                )
                xy_labels = keypoint_pos[:, :, :2]
                depth_labels = keypoint_pos[:, :, 2]

                if scale_crop_aug is not None:
                    frames_collapsed, xy_labels = scale_crop_aug(
                        frames_collapsed, xy_labels
                    )

                if affine_jitter_aug is not None:
                    frames_collapsed, xy_labels = affine_jitter_aug(
                        frames_collapsed, xy_labels
                    )

                if domain_rand_aug is not None:
                    frames_collapsed = domain_rand_aug(frames_collapsed)

                # Run models
                with torch.amp.autocast(self.device_type, enabled=self.use_float16):
                    pred_dict = self.model(frames_collapsed)

                    # Anneal the target-heatmap sigma (coarse -> fine) before
                    # building the loss targets. The stride is measured once
                    # from the first forward pass.
                    if self.loss_func.heatmap_sigma_anneal_enabled:
                        if heatmap_image_to_heatmap_stride is None:
                            heatmap_image_to_heatmap_stride = (
                                frames_collapsed.shape[-2]
                                / pred_dict["xy_heatmaps"].shape[-2]
                            )
                        global_step = epoch_idx * n_batches_per_epoch + step_idx
                        progress = global_step / total_steps
                        self.loss_func.update_heatmap_sigma_for_progress(
                            progress, heatmap_image_to_heatmap_stride
                        )

                    loss_dict = self.loss_func(
                        pred_dict,
                        xy_labels=xy_labels,
                        depth_labels=depth_labels,
                        bin_values=self.model.depth_bin_centers,  # buffered upon init
                    )
                    # Per-batch diagnostic counts: pull them out so loss_dict
                    # below holds only the actual (tensor) loss terms.
                    n_valid_xy_keypoints = loss_dict.pop("n_valid_xy_keypoints")
                    n_valid_depth_keypoints = loss_dict.pop("n_valid_depth_keypoints")

                    # Silhouette-anchored keypoint-map alignment (optional).
                    # Refresh the GT-keypoint bank from this synthetic batch (the
                    # raw, un-augmented poses, keyed by descriptor-bank global
                    # id), then run the unlabeled real stream and add the InfoNCE
                    # term pulling each real frame's predicted x-y map toward its
                    # best silhouette match and away from the in-batch synthetic
                    # poses. x-y only; depth is untouched by this term.
                    if keypoint_bank is not None:
                        synthetic_global_ids = (
                            sim_data_collapsed["shape_bank_global_id"]
                            .reshape(-1).long().to(self.device)
                        )
                        synthetic_keypoints_xy = keypoint_pos[:, :, :2]
                        keypoint_bank.update(
                            synthetic_global_ids, synthetic_keypoints_xy
                        )

                        real_atomic_frames, real_atomic_sim = next(real_batch_iterator)
                        real_frames_collapsed, real_sim_collapsed = (
                            atomic_batches_to_simple_batch(
                                real_atomic_frames, real_atomic_sim, device=self.device
                            )
                        )
                        real_pred_dict = self.model(real_frames_collapsed)
                        n_rows, n_cols = real_pred_dict["xy_heatmaps"].shape[-2:]
                        input_h, input_w = real_frames_collapsed.shape[-2:]
                        align_loss, latest_align_metrics = keypoint_map_alignment_loss(
                            real_pred_dict["xy_heatmaps"],
                            real_sim_collapsed["shape_match_synthetic_index"].long(),
                            real_sim_collapsed["shape_match_similarity"].float(),
                            synthetic_keypoints_xy,
                            keypoint_bank,
                            scale_xy=(n_cols / input_w, n_rows / input_h),
                            heatmap_sigma=self.loss_func.heatmap_sigma,
                            weight=align_config.weight,
                            infonce_temperature=align_config.infonce_temperature,
                            min_match_similarity=align_config.min_match_similarity,
                        )
                        loss_dict["keypoint_map_align_loss"] = align_loss
                        loss_dict["total_loss"] = loss_dict["total_loss"] + align_loss

                    # Few-shot real supervision (optional): the same supervised
                    # keypoint loss on a small labeled real stream, cycled every
                    # step and up-weighted. Same augmentations as the synthetic
                    # stream so the scarce labels are seen under varied geometry.
                    if real_supervised_iterator is not None:
                        real_sup_frames, real_sup_keypoint_pos = next(
                            real_supervised_iterator
                        )
                        real_sup_frames = real_sup_frames.to(
                            self.device, non_blocking=True
                        )
                        real_sup_keypoint_pos = real_sup_keypoint_pos.to(
                            self.device, non_blocking=True
                        )
                        real_sup_keypoints = self._select_predicted_keypoints(
                            real_sup_keypoint_pos
                        )
                        real_sup_xy = real_sup_keypoints[:, :, :2]
                        real_sup_depth = real_sup_keypoints[:, :, 2]
                        # Augment in fp32, never under autocast. The out-of-bounds
                        # sentinel (-1e6) that marks invisible keypoints / absent
                        # depth overflows fp16 to -inf, and the affine rotation
                        # then mixes +inf and -inf into NaN; a NaN coordinate is
                        # not caught by the out-of-bounds check (NaN < 0 is False),
                        # so it is treated as a valid label and poisons the masked
                        # loss, turning real_supervised_loss into NaN every step.
                        # The synthetic stream augments outside autocast for the
                        # same reason; mirror that here.
                        with torch.amp.autocast(self.device_type, enabled=False):
                            real_sup_frames = real_sup_frames.float()
                            real_sup_xy = real_sup_xy.float()
                            if scale_crop_aug is not None:
                                real_sup_frames, real_sup_xy = scale_crop_aug(
                                    real_sup_frames, real_sup_xy
                                )
                            if affine_jitter_aug is not None:
                                real_sup_frames, real_sup_xy = affine_jitter_aug(
                                    real_sup_frames, real_sup_xy
                                )
                            if domain_rand_aug is not None:
                                real_sup_frames = domain_rand_aug(real_sup_frames)
                        real_sup_pred = self.model(real_sup_frames)
                        real_sup_loss_dict = self.loss_func(
                            real_sup_pred,
                            xy_labels=real_sup_xy,
                            depth_labels=real_sup_depth,
                            bin_values=self.model.depth_bin_centers,
                        )
                        real_sup_loss_dict.pop("n_valid_xy_keypoints", None)
                        real_sup_loss_dict.pop("n_valid_depth_keypoints", None)
                        real_supervised_loss = real_sup_loss_dict["total_loss"]
                        loss_dict["real_supervised_loss"] = real_supervised_loss
                        loss_dict["total_loss"] = (
                            loss_dict["total_loss"]
                            + real_supervision_config.weight * real_supervised_loss
                        )

                    # Check if float16 is used
                    if epoch_idx == 0 and step_idx == 0:
                        self._check_amp_status_for_model_params(
                            grad_scaler,
                            subtitle="Model parameters at start of training",
                        )
                        self._check_amp_status_during_training(
                            pred_dict,
                            grad_scaler,
                            subtitle="Variables at start of training",
                        )

                # Backpropagate and optimize
                optimizer.zero_grad(set_to_none=True)  # set_to_none saves memory

                # A batch with no in-frame x-y keypoints carries no localization
                # signal; if its depth labels are all OOB too it carries no
                # signal at all (total_loss is an exact zero that would only
                # move the weights via stale momentum / weight decay). Never
                # correct this silently: log it, count it, and abort if it
                # persists for a whole epoch (a systematic data/config error).
                batch_has_no_xy_signal = n_valid_xy_keypoints == 0
                batch_has_no_signal = (
                    n_valid_xy_keypoints == 0 and n_valid_depth_keypoints == 0
                )
                if batch_has_no_xy_signal:
                    consecutive_empty_batches += 1
                    logging.info(
                        f"Epoch {epoch_idx} step {step_idx}: no in-frame x-y "
                        f"keypoints in this batch "
                        f"(n_valid_depth_keypoints={n_valid_depth_keypoints}). "
                        + (
                            "No gradient at all; skipping the optimizer step. "
                            if batch_has_no_signal
                            else ""
                        )
                        + f"Consecutive empty batches: {consecutive_empty_batches}."
                    )
                    if consecutive_empty_batches >= n_batches_per_epoch:
                        raise RuntimeError(
                            f"{consecutive_empty_batches} consecutive batches "
                            f"(>= one full epoch of {n_batches_per_epoch}) had no "
                            f"in-frame keypoints. Aborting: this points to a "
                            f"crop / input_image_size / data problem, not a few "
                            f"off-frame clips. Masking cannot learn from empty "
                            f"batches."
                        )
                else:
                    consecutive_empty_batches = 0

                if not batch_has_no_signal:
                    grad_scaler.scale(loss_dict["total_loss"]).backward()
                    grad_scaler.step(optimizer)
                    grad_scaler.update()

                # Logging
                for key, loss in loss_dict.items():
                    running_loss_dict[key] += loss.item()

                if step_idx % artifacts_config.logging_interval == 0 and step_idx > 0:
                    avg_loss_dict = {
                        k: x / artifacts_config.logging_interval
                        for k, x in running_loss_dict.items()
                    }
                    time_now = time()
                    throughput = artifacts_config.logging_interval / (
                        time_now - running_start_time
                    )

                    running_loss_dict = defaultdict(lambda: 0.0)
                    running_start_time = time_now
                    self._update_logs_training(
                        writer,
                        epoch_index=epoch_idx,
                        within_epoch_step_idx=step_idx,
                        n_batches_per_epoch=n_batches_per_epoch,
                        avg_loss_dict=avg_loss_dict,
                        throughput=throughput,
                    )
                    if self.loss_func.heatmap_sigma_anneal_enabled:
                        global_step = epoch_idx * n_batches_per_epoch + step_idx
                        writer.add_scalar(
                            "train/heatmap_sigma_px", self.loss_func.heatmap_sigma,
                            global_step,
                        )
                    if latest_align_metrics is not None:
                        global_step = epoch_idx * n_batches_per_epoch + step_idx
                        for metric_name, metric_value in latest_align_metrics.items():
                            writer.add_scalar(
                                f"train/align/{metric_name}", metric_value, global_step
                            )

                # Run validation
                if (
                    step_idx % artifacts_config.validation_interval == 0
                    and step_idx > 0
                ):
                    del (
                        atomic_batches_frames,
                        atomic_batches_sim_data,
                        frames_collapsed,
                        sim_data_collapsed,
                        pred_dict,
                        xy_labels,
                        depth_labels,
                    )
                    clear_memory_cache()

                    val_loss_dict, val_viz_data = self.validate(
                        val_loader,
                        max_batches=artifacts_config.n_batches_per_validation,
                    )
                    self._update_logs_validation(
                        writer,
                        epoch_idx=epoch_idx,
                        within_epoch_step_idx=step_idx,
                        n_batches_per_epoch=n_batches_per_epoch,
                        val_loss_dict=val_loss_dict,
                        val_viz_data=val_viz_data,
                    )
                    clear_memory_cache()

                # Save checkpoint
                # (every log_interval steps and last step of each epoch)
                if (
                    step_idx % artifacts_config.checkpoint_interval == 0
                    and step_idx > 0
                ) or (step_idx == n_batches_per_epoch - 1):
                    checkpoint_path_stem = (
                        checkpoint_dir / f"epoch{epoch_idx}_step{step_idx}"
                    )
                    self._save_checkpoint(
                        checkpoint_path_stem,
                        model=self.model,
                        loss=self.loss_func,
                        optimizer=optimizer,
                        grad_scaler=grad_scaler,
                    )
                    logging.info(f"Saved checkpoint to {checkpoint_path_stem}.*.pth")

            epoch_wall_time = time() - epoch_start_time
            logging.info(
                f"Finished epoch {epoch_idx} in {epoch_wall_time:.2f} seconds."
            )

        writer.close()

    def _select_predicted_keypoints(self, keypoint_pos: torch.Tensor) -> torch.Tensor:
        """Slice full keypoint labels (..., n_keypoints, 3) down to the subset
        the model predicts (``model.included_keypoint_indices``), preserving
        order. A no-op when the model predicts all keypoints."""
        idx = self.model.included_keypoint_indices_t
        if idx.numel() == keypoint_pos.shape[1]:
            return keypoint_pos
        return keypoint_pos.index_select(1, idx.to(keypoint_pos.device))

    def validate(
        self, validation_data_loader: DataLoader, max_batches: int | None = None
    ):
        """Run the model on the validation set and compute the average for
        each loss term.

        Args:
            validation_data_loader (DataLoader): Validation data loader.
            max_batches (int | None): Maximum number of batches to run. If
                None, run all batches. This is handy if the validation set
                is large and you want to run a quick validation.

        Returns:
            tuple: (loss_dict, visualization_data) where visualization_data is
                (val_frames_viz, val_gt_xy_viz, val_pred_xy_viz)
        """
        if max_batches is None:
            max_batches = len(validation_data_loader)
        if max_batches <= 0:
            raise ValueError("max_batches must be positive or None")
        total_loss_dict = defaultdict(lambda: 0.0)

        if self.loss_func is None:
            raise ValueError("Loss function must be provided for validation")

        self.model.eval()
        clear_memory_cache()
        
        # Variables to store visualization data from first batch
        val_frames_viz = None
        val_gt_xy_viz = None
        val_pred_xy_viz = None
        
        with torch.no_grad():
            for step_idx, (atomic_batches_frames, atomic_batches_sim_data) in enumerate(
                tqdm(validation_data_loader, desc="Validation", disable=None)
            ):
                if step_idx >= max_batches:
                    break

                frames_collapsed, sim_data_collapsed = atomic_batches_to_simple_batch(
                    atomic_batches_frames, atomic_batches_sim_data, device=self.device
                )

                # Run model
                with torch.amp.autocast(self.device_type, enabled=self.use_float16):
                    pred_dict = self.model(frames_collapsed)
                    keypoint_pos = self._select_predicted_keypoints(
                        sim_data_collapsed["keypoint_pos"]
                    )
                    xy_labels = keypoint_pos[:, :, :2]
                    depth_labels_adjusted = keypoint_pos[:, :, 2]
                    loss_dict = self.loss_func(
                        pred_dict,
                        xy_labels=xy_labels,
                        depth_labels=depth_labels_adjusted,
                        bin_values=self.model.depth_bin_centers,  # buffered upon init
                    )
                    # Drop the per-batch diagnostic counts so the accumulation
                    # below averages only the actual loss terms.
                    loss_dict.pop("n_valid_xy_keypoints", None)
                    loss_dict.pop("n_valid_depth_keypoints", None)

                # Capture first batch for visualization (up to 3 samples)
                if step_idx == 0:
                    n_samples = min(3, frames_collapsed.shape[0])
                    val_frames_viz = frames_collapsed[:n_samples].clone().detach().cpu()
                    val_gt_xy_viz = xy_labels[:n_samples].clone().detach().cpu()
                    val_pred_xy_viz = pred_dict["pred_xy"][:n_samples].clone().detach().cpu()
                
                # Accumulate losses
                for key, loss in loss_dict.items():
                    total_loss_dict[key] += loss.item()

        clear_memory_cache()
        self._set_model_to_train_mode()
        n_steps_iterated = step_idx + 1
        avg_losses = {k: v / n_steps_iterated for k, v in total_loss_dict.items()}
        return avg_losses, (val_frames_viz, val_gt_xy_viz, val_pred_xy_viz)

    def inference(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run inference on a batch of frames. Note that this method
        expects a simple batch of frames, not atomic batches.

        Args:
            frames (torch.Tensor): Input frames of shape
                (n_batches, n_channels, n_rows, n_cols).

        Returns:
            dict[str, torch.Tensor]: Output of Pose2p5DModel.forward.
        """
        input_device = frames.device
        self.model.eval()
        with torch.no_grad():
            frames = frames.to(self.device)
            with torch.amp.autocast(self.device_type, enabled=self.use_float16):
                pred_dict = self.model(frames)
        self.model.train()
        return {
            k: v.to(input_device) if isinstance(v, torch.Tensor) else v
            for k, v in pred_dict.items()
        }

    def _set_model_to_train_mode(self) -> None:
        """Put the model in train mode, keeping the feature extractor frozen
        when ``self._encoder_frozen`` is set.

        ``self.model.train()`` recursively flips every submodule -- including
        the feature extractor -- back to train mode, which re-enables BatchNorm
        running-statistic updates and dropout inside the encoder. When the
        encoder is frozen we immediately return it to eval() so that a frozen
        encoder behaves exactly as it did at pretraining time and does not
        drift via BatchNorm toward the training distribution. Use this in the
        training loop in place of calling ``self.model.train()`` directly.
        """
        self.model.train()
        if getattr(self, "_encoder_frozen", False):
            self.model.feature_extractor.eval()

    def _create_optimizer(
        self, optimizer_config: config.OptimizerConfig
    ) -> torch.optim.Optimizer:
        # Core (non-pretrained) params: the decoder, plus the optional
        # bottleneck self-attention block when present. Grouped with the
        # deconv LR since, like the decoder, they are trained from scratch
        # (unlike the pretrained encoder).
        core_modules = [
            self.model.dec_layer1,
            self.model.dec_layer2,
            self.model.dec_layer3,
            self.model.dec_layer4,
        ]
        if getattr(self.model, "bottleneck_attention", None) is not None:
            core_modules.append(self.model.bottleneck_attention)
        core_params = list(chain(*[m.parameters() for m in core_modules]))

        params = [
            {
                "params": self.model.feature_extractor.parameters(),
                "lr": optimizer_config.learning_rate_encoder,
            },
            {
                "params": core_params,
                "lr": optimizer_config.learning_rate_deconv,
            },
            {
                "params": self.model.heatmap_head.parameters(),
                "lr": optimizer_config.learning_rate_heatmap_head,
            },
            {
                "params": self.model.depth_head.parameters(),
                "lr": optimizer_config.learning_rate_depth_head,
            },
        ]

        optimizer = torch.optim.AdamW(
            params, weight_decay=optimizer_config.weight_decay
        )

        # Check if all parameters are covered
        n_params_optimizer = count_optimizer_parameters(optimizer)
        n_params_model = count_module_parameters(self.model)
        assert n_params_optimizer == n_params_model, (
            f"Number of parameters in optimizer ({n_params_optimizer}) does not match "
            f"number of parameters in model ({n_params_model})."
        )

        return optimizer

    @staticmethod
    def _init_training_dataset_and_dataloader(
        data_config: config.TrainingDataConfig,
        global_id_lookup: dict[str, int] | None = None,
        global_id_base: Path | None = None,
    ):
        return init_atomic_dataset_and_dataloader(
            data_dirs=data_config.train_data_dirs,
            atomic_batch_n_samples=data_config.atomic_batch_n_samples,
            atomic_batch_n_variants=data_config.atomic_batch_n_variants,
            input_image_size=data_config.input_image_size,
            batch_size=data_config.train_batch_size,
            load_dof_angles=False,
            load_keypoint_positions=True,
            load_body_segment_maps=False,
            shuffle=True,
            n_workers=data_config.num_workers,
            n_channels=3,
            pin_memory=True,
            drop_last=True,
            dust_augmentation_config=data_config.dust_augmentation_config,
            global_id_lookup=global_id_lookup,
            global_id_base=global_id_base,
        )

    def _init_keypoint_map_alignment(
        self,
        data_config: config.TrainingDataConfig,
        align_config: config.KeypointMapAlignmentConfig,
    ) -> tuple[SyntheticKeypointBank, "object"]:
        """Build the GT-keypoint bank and the (infinitely cycled) real data
        loader for the keypoint-map alignment term.

        The bank size and the global-id space come from the offline synthetic
        descriptor bank (Stage A); the real atomic batches carry the top-k
        silhouette matches that index into it.
        """
        bank_archive = np.load(align_config.synthetic_bank_path, allow_pickle=True)
        bank_size = int(bank_archive["descriptors"].shape[0])
        keypoint_bank = SyntheticKeypointBank(
            n_synthetic=bank_size,
            n_keypoints=self.model.n_predicted_keypoints,
            device=self.device,
        )

        # Real atomic batches: single variant, unlabeled (no keypoints), carrying
        # the offline top-k shape matches used to pick each frame's positive.
        _, real_loader = init_atomic_dataset_and_dataloader(
            data_dirs=align_config.real_data_dirs,
            atomic_batch_n_samples=data_config.atomic_batch_n_samples,
            atomic_batch_n_variants=1,
            input_image_size=data_config.input_image_size,
            batch_size=align_config.real_batch_size,
            load_keypoint_positions=False,
            shuffle=True,
            n_workers=data_config.num_workers,
            n_channels=3,
            pin_memory=True,
            drop_last=True,
            extra_label_keys=[
                "shape_match_synthetic_index",
                "shape_match_similarity",
            ],
        )
        logging.info(
            "Keypoint-map alignment enabled: GT-keypoint bank size %d, "
            "%d real atomic batches (weight %.3g, temperature %.3g).",
            bank_size,
            len(real_loader.dataset),
            align_config.weight,
            align_config.infonce_temperature,
        )
        return keypoint_bank, _cycle(real_loader)

    def _init_real_supervised_stream(
        self,
        data_config: config.TrainingDataConfig,
        real_config: config.RealKeypointSupervisionConfig,
    ) -> "object":
        """Build the (infinitely cycled) few-shot real labeled data loader for
        the extra supervised term, over the manually labeled real frames (npz of
        2D keypoints + image files)."""
        from poseforge.pose.keypoints3d.real_labeled_keypoints import (
            RealLabeledKeypointDataset,
        )

        images_dir = (
            real_config.images_dir
            or str(Path(real_config.labels_npz_path).parent)
        )
        dataset = RealLabeledKeypointDataset(
            labels_npz_path=real_config.labels_npz_path,
            images_dir=images_dir,
            input_image_size=data_config.input_image_size,
        )
        batch_size = min(real_config.batch_size, len(dataset))
        real_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
        )
        logging.info(
            "Real supervised stream enabled: %d labeled real frames "
            "(batch %d, weight %.3g).",
            len(dataset),
            batch_size,
            real_config.weight,
        )
        return _cycle(real_loader)

    @staticmethod
    def _init_validation_dataset_and_dataloader(data_config: config.TrainingDataConfig):
        return init_atomic_dataset_and_dataloader(
            data_dirs=data_config.val_data_dirs,
            atomic_batch_n_samples=data_config.atomic_batch_n_samples,
            atomic_batch_n_variants=data_config.atomic_batch_n_variants,
            input_image_size=data_config.input_image_size,
            batch_size=data_config.val_batch_size,
            load_dof_angles=False,
            load_keypoint_positions=True,
            load_body_segment_maps=False,
            shuffle=False,
            n_workers=data_config.num_workers,
            n_channels=3,
            pin_memory=True,
            drop_last=True,
        )

    def _update_logs_training(
        self,
        writer: SummaryWriter,
        *,
        epoch_index: int,
        within_epoch_step_idx: int,
        n_batches_per_epoch: int,
        avg_loss_dict: dict[str, float],
        throughput: float,
    ) -> None:
        global_step_idx = epoch_index * n_batches_per_epoch + within_epoch_step_idx
        writer.add_scalar("train/epoch", epoch_index, global_step_idx)
        log_str = (
            f"Epoch {epoch_index}, step {within_epoch_step_idx}/{n_batches_per_epoch}, "
        )
        for key, value in avg_loss_dict.items():
            log_str += f"{key}: {value:.4f}, "
            writer.add_scalar(f"train/loss/{key}", value, global_step_idx)
        log_str += f"throughput: {throughput:.2f} batches/sec"
        logging.info(log_str)
        writer.add_scalar("train/sys/throughput", throughput, global_step_idx)

    def _update_logs_validation(
        self,
        writer: SummaryWriter,
        *,
        epoch_idx: int,
        within_epoch_step_idx: int,
        n_batches_per_epoch: int,
        val_loss_dict: dict[str, float],
        val_viz_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        global_step_idx = epoch_idx * n_batches_per_epoch + within_epoch_step_idx
        log_str = (
            f"Validation at epoch {epoch_idx}, "
            f"step {within_epoch_step_idx}/{n_batches_per_epoch}, "
        )
        for key, value in val_loss_dict.items():
            log_str += f"{key}: {value:.4f}, "
            writer.add_scalar(f"val/loss/{key}", value, global_step_idx)
        logging.info(log_str)
        
        # Log keypoint visualization if available
        if val_viz_data is not None:
            val_frames_viz, val_gt_xy_viz, val_pred_xy_viz = val_viz_data
            if (val_frames_viz is not None and 
                val_gt_xy_viz is not None and 
                val_pred_xy_viz is not None):
                try:
                    fig = self._create_validation_visualization(
                        val_frames_viz, val_gt_xy_viz, val_pred_xy_viz
                    )
                    writer.add_figure("val/keypoint_detection", fig, global_step_idx)
                    plt.close(fig)
                except Exception as e:
                    logging.warning(f"Failed to create validation visualization: {e}")

    @staticmethod
    def _save_checkpoint(
        checkpoint_path_stem: Path,
        model: Pose2p5DModel,
        loss: Pose2p5DLoss | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> None:
        path = checkpoint_path_stem.with_suffix(".model.pth")
        torch.save(model.state_dict(), path)
        if loss is not None:
            path = checkpoint_path_stem.with_suffix(".loss.pth")
            torch.save(loss.state_dict(), path)
        if optimizer is not None:
            path = checkpoint_path_stem.with_suffix(".optimizer.pth")
            torch.save(optimizer.state_dict(), path)
        if grad_scaler is not None:
            path = checkpoint_path_stem.with_suffix(".grad_scaler.pth")
            torch.save(grad_scaler.state_dict(), path)

    def _create_validation_visualization(
        self,
        val_frames: torch.Tensor,
        val_gt_xy: torch.Tensor,
        val_pred_xy: torch.Tensor,
        marker_size: int = 50,
    ) -> plt.Figure:
        """Create visualization with GT keypoints in green and predictions in red for up to 3 samples.
        
        Args:
            val_frames: Input frames (B, C, H, W) on CPU, values in [0,1]
            val_gt_xy: Ground truth keypoint positions (B, n_keypoints, 2) on CPU
            val_pred_xy: Predicted keypoint positions (B, n_keypoints, 2) on CPU
            marker_size: Size of marker dots for keypoints
            
        Returns:
            Figure showing input images with overlaid keypoints
        """
        n_samples = val_frames.shape[0]
        # Create figure with n_samples rows and 1 column
        fig, axes = plt.subplots(n_samples, 1, figsize=(8, 8*n_samples))
        if n_samples == 1:
            axes = [axes]  # Ensure iterable for single sample
        
        for sample_idx in range(n_samples):
            # Extract sample
            input_img = val_frames[sample_idx].permute(1, 2, 0).numpy()  # (H, W, 3)
            gt_xy = val_gt_xy[sample_idx].numpy()  # (n_keypoints, 2)
            pred_xy = val_pred_xy[sample_idx].numpy()  # (n_keypoints, 2)
            
            # Display input image
            axes[sample_idx].imshow(input_img, interpolation="nearest")
            
            # Plot GT keypoints in green as circles
            if gt_xy.shape[0] > 0:
                axes[sample_idx].scatter(gt_xy[:, 0], gt_xy[:, 1], c='lime', s=marker_size, 
                          marker='o', label='GT', edgecolors='darkgreen', linewidth=1.5, zorder=2)
            
            # Plot predicted keypoints in red as X-marks
            if pred_xy.shape[0] > 0:
                axes[sample_idx].scatter(pred_xy[:, 0], pred_xy[:, 1], c='red', s=marker_size, 
                          marker='x', label='Prediction', linewidth=2, zorder=3)
            
            axes[sample_idx].set_title(f"Sample {sample_idx+1}: Keypoint Detection")
            axes[sample_idx].legend(loc='upper right')
            axes[sample_idx].axis('off')
        
        plt.tight_layout()
        return fig

    def _check_amp_status_during_training(
        self,
        pred_dict: dict[str, torch.Tensor],
        grad_scaler: torch.amp.GradScaler,
        subtitle: str = "Variables during training",
    ):
        return check_mixed_precision_status(
            self.use_float16,
            self.device,
            print_results=True,
            tensors={
                "pred_xy_heatmaps": pred_dict["xy_heatmaps"],
                "pred_depth_logits": pred_dict["depth_logits"],
                "pred_xy": pred_dict["pred_xy"],
                "pred_depth": pred_dict["pred_depth"],
                "pred_conf_xy": pred_dict["conf_xy"],
                "pred_conf_depth": pred_dict["conf_depth"],
            },
            grad_scaler=grad_scaler,
            subtitle=subtitle,
        )

    def _check_amp_status_for_model_params(
        self, grad_scaler: torch.amp.GradScaler, subtitle: str = "Model parameters"
    ):
        return check_mixed_precision_status(
            self.use_float16,
            self.device,
            print_results=True,
            tensors={
                "feature_extractor_params": self.model.feature_extractor.parameters(),
                "upsampling_core_params": chain(
                    self.model.dec_layer2.parameters(),
                    self.model.dec_layer3.parameters(),
                    self.model.dec_layer4.parameters(),
                ),
                "xy_heatmap_head_params": self.model.heatmap_head.parameters(),
                "depth_head_params": self.model.depth_head.parameters(),
            },
            grad_scaler=grad_scaler,
            subtitle=subtitle,
        )
