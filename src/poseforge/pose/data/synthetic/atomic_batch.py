import torch
import numpy as np
import h5py
import logging
import random
import time
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from pvio.io import read_frames_from_video, write_frames_to_video

from poseforge.util.sys import get_hardware_availability

# Re-exported so callers can import the frame normalization next to the data
# loader it belongs with. It is defined in the torch-only util module so that
# importing a model never drags in the data-loading dependencies.
from poseforge.util.ml import normalize_frames_to_unit_float

# Emit the BODY SEGMENTATION RESIZE WARNING only once per process to avoid
# flooding the logs when many atomic batches need on-the-fly mask resizing.
_BODY_SEGMENTATION_RESIZE_WARNING_EMITTED = False
# One-shot warnings for atomic batches that contain more variants/frames than
# the loader was configured to consume — the extras are silently discarded
# otherwise, which previously caused surprising effective-batch blow-ups.
_EXTRA_VARIANTS_WARNING_EMITTED = False
_EXTRA_FRAMES_WARNING_EMITTED = False


class AtomicBatchDataset(Dataset):
    def __init__(
        self,
        data_dirs: list[Path],
        n_variants: int,
        image_size: tuple[int, int],
        n_channels: int = 1,
        frames_serialization_spacing: int = 10,
        load_dof_angles: bool = False,
        load_keypoint_positions: bool = False,
        load_body_segment_maps: bool = False,
        load_prev_body_segment_maps: bool = False,
        n_samples: int | None = None,
        crop_size: tuple[int, int] | None = None,
        crop_border_exclude: int = 0,
        crop_mode: str = "random",
        dust_augmentation_config=None,
        extra_label_keys: list[str] | None = None,
        global_id_lookup: dict[str, int] | None = None,
        global_id_base: Path | None = None,
    ):
        # Find all .h5 and .mp4 files in the provided directories
        all_h5_files = set()
        all_mp4_files = set()
        for data_dir in data_dirs:
            if not data_dir.is_dir():
                raise ValueError(f"Provided path {data_dir} is not a directory.")
            mp4_files = list(data_dir.rglob("atomicbatch*_frames.mp4"))
            h5_files = list(data_dir.rglob("atomicbatch*_labels.h5"))
            all_mp4_files.update(mp4_files)
            all_h5_files.update(h5_files)

        # Ensure that the number of .h5 and .mp4 files match
        mp4_paths_lookup = {
            str(path).replace("_frames.mp4", ""): path for path in all_mp4_files
        }
        h5_paths_lookup = {
            str(path).replace("_labels.h5", ""): path for path in all_h5_files
        }
        if len(mp4_paths_lookup) != len(all_mp4_files):
            raise ValueError("Duplicate .mp4 basenames found.")
        if len(h5_paths_lookup) != len(all_h5_files):
            raise ValueError("Duplicate .h5 basenames found.")
        if set(mp4_paths_lookup.keys()) != set(h5_paths_lookup.keys()):
            raise ValueError(
                f"Mismatch between .mp4 files ({len(all_mp4_files)} found) and "
                f".h5 files ({len(all_h5_files)} found)."
            )
        if len(all_mp4_files) == 0:
            raise ValueError("No atomic batches found in the provided directories.")

        # Sort the basenames to ensure consistent ordering
        self.atomic_batch_names = sorted(list(mp4_paths_lookup.keys()))
        self.atomic_batches = [
            (mp4_paths_lookup[basename], h5_paths_lookup[basename])
            for basename in self.atomic_batch_names
        ]

        # Save other attributes
        self.n_variants = n_variants
        self.image_size = image_size
        self.n_channels = n_channels
        self.frames_serialization_spacing = frames_serialization_spacing
        self.n_samples = n_samples
        # Crop applied inside __getitem__ on the worker side. Doing it here
        # rather than on GPU after .to(device) means each worker only holds
        # crop-sized tensors in its prefetch queue — the difference between
        # ~5 GB and ~0.4 GB per delivered batch at the typical 900->256
        # crop, which is the difference between blowing past 90 GB of CPU
        # memory and using single-digit GB.
        if crop_mode not in ("random", "center"):
            raise ValueError(
                f"crop_mode must be 'random' or 'center', got {crop_mode!r}"
            )
        self.crop_size = crop_size
        self.crop_border_exclude = crop_border_exclude
        self.crop_mode = crop_mode
        self.label_keys = []
        if load_dof_angles:
            self.label_keys.append("dof_angles")
        if load_keypoint_positions:
            self.label_keys.append("keypoint_pos")
        if load_body_segment_maps:
            self.label_keys.append("body_seg_maps")
        if load_prev_body_segment_maps:
            self.label_keys.append("body_seg_maps_prev")
        # Arbitrary extra per-frame datasets to pull from the labels h5 (e.g. the
        # real stream's shape_match_synthetic_index / shape_match_similarity).
        if extra_label_keys is not None:
            self.label_keys.extend(extra_label_keys)

        # When set, emit a per-frame ``shape_bank_global_id`` in sim_data: the row
        # of this frame in the synthetic shape-descriptor bank (Stage A). The
        # lookup maps an atomic batch's path (relative to global_id_base, matching
        # the keys written by extract_synthetic_descriptors.py) to the global id of
        # its first frame; ids within a batch are contiguous in file frame order.
        self.global_id_lookup = global_id_lookup
        self.global_id_base = global_id_base

        # Optional live dust / wall augmentation, applied to the full-frame
        # frames inside the worker before any crop (so dust lands at the native
        # imaging scale the primitives were extracted at). Built here, once per
        # process, so the loaded libraries are shared copy-on-write across forked
        # DataLoader workers. The cv2-backed dust package is imported lazily so a
        # training that does not use dust never pulls it in. Only ever attached to
        # the training dataset — validation is left clean and deterministic.
        self.dust_augmentor = None
        if (
            dust_augmentation_config is not None
            and dust_augmentation_config.enabled
        ):
            from poseforge.dust.augmentation import DustFrameAugmentor

            self.dust_augmentor = DustFrameAugmentor.from_config(
                dust_augmentation_config
            )
            logging.info(
                "Live dust augmentation enabled: %d dust primitives, %d wall "
                "primitives loaded.",
                len(self.dust_augmentor.dust_primitives),
                len(self.dust_augmentor.walls),
            )

        # Indices of atomic batches that turned out to be unreadable (e.g.
        # truncated .mp4 or zero-byte .h5 from an interrupted extraction).
        # Populated lazily in __getitem__ the first time a read fails, so we
        # neither re-decode a known-bad file nor pick it as a substitute. Each
        # DataLoader worker process owns its own copy (the dataset is forked),
        # which is fine: every worker just learns the bad set independently.
        self._known_bad_indices: set[int] = set()

    def __len__(self):
        return len(self.atomic_batches)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError("Index out of range.")
        # Guard the whole load so that a single unreadable atomic batch cannot
        # crash a multi-hour training run. Interrupted extractions routinely
        # leave behind truncated .mp4 files (valid container header, undecodable
        # frames) and zero-byte / truncated .h5 files that pass the up-front
        # mp4/h5 pairing check but blow up only when actually read here. On
        # failure we log a loud one-time-per-file warning and substitute a
        # different, readable atomic batch so the returned item keeps the
        # expected shape and the batch stays full. Clean the pool to recover
        # the lost samples; the substitution only keeps training alive.
        try:
            return self._load_atomic_batch_item(idx)
        except Exception as load_exception:
            self._register_unreadable_atomic_batch(idx, load_exception)
            return self._load_substitute_atomic_batch_item(idx)

    def _register_unreadable_atomic_batch(self, idx: int, exception: Exception):
        """Record a bad atomic batch index and warn once per file."""
        if idx in self._known_bad_indices:
            return
        self._known_bad_indices.add(idx)
        mp4_path, _ = self.atomic_batches[idx]
        logging.warning(
            "UNREADABLE ATOMIC BATCH skipped: %s (%s: %s). Substituting a "
            "different atomic batch to keep training alive. %d unreadable "
            "atomic batch(es) seen so far in this worker. These are almost "
            "always truncated/partial files from an interrupted extraction; "
            "clean the pool to recover the lost samples.",
            mp4_path,
            type(exception).__name__,
            exception,
            len(self._known_bad_indices),
        )

    def _load_substitute_atomic_batch_item(self, failed_idx: int):
        """Load a different, readable atomic batch in place of a bad one.

        Keeps the returned item's shape identical to a normal item so the
        default collate still stacks a full batch. Retries are bounded so a
        badly corrupted pool fails loudly instead of looping forever.
        """
        n_atomic_batches = len(self.atomic_batches)
        # New RNG per call (rare error path): seeded from system entropy so
        # workers do not all substitute identically, and the main sampling
        # RNG is left untouched.
        substitute_rng = random.Random()
        max_attempts = min(n_atomic_batches, 50)
        for _ in range(max_attempts):
            substitute_idx = substitute_rng.randrange(n_atomic_batches)
            if (
                substitute_idx == failed_idx
                or substitute_idx in self._known_bad_indices
            ):
                continue
            try:
                return self._load_atomic_batch_item(substitute_idx)
            except Exception as substitute_exception:
                self._register_unreadable_atomic_batch(
                    substitute_idx, substitute_exception
                )
        raise RuntimeError(
            f"Could not load any readable atomic batch after {max_attempts} "
            f"attempts ({len(self._known_bad_indices)} known unreadable out of "
            f"{n_atomic_batches}). The data pool appears badly corrupted — run "
            "the deep-scan cleanup before training."
        )

    def _load_atomic_batch_item(self, idx):
        mp4_path, h5_path = self.atomic_batches[idx]

        # Load frames data
        frames = self.load_atomic_batch_frames(
            mp4_path,
            self.n_variants,
            self.image_size,
            self.n_channels,
            self.frames_serialization_spacing,
        )

        # Load labels data
        sim_data = self.load_atomic_batch_sim_data(h5_path, self.label_keys)

        # Attach the synthetic bank global id per frame (contiguous from the
        # batch's first id, in file frame order). Sliced with the rest of
        # sim_data by the n_samples crop below.
        if self.global_id_lookup is not None:
            relative_key = str(h5_path.relative_to(self.global_id_base))
            if relative_key not in self.global_id_lookup:
                raise KeyError(
                    f"Atomic batch {relative_key} is not in the synthetic bank "
                    "global-id lookup; check that global_id_base matches the "
                    "Stage A --input-basedir."
                )
            first_global_id = self.global_id_lookup[relative_key]
            n_frames_in_file = frames.shape[1]
            sim_data = dict(sim_data)
            sim_data["shape_bank_global_id"] = torch.arange(
                first_global_id, first_global_id + n_frames_in_file, dtype=torch.float32
            )

        # Crop trailing frames if the on-disk atomic batch contains more than
        # the loader was configured to consume. Without this, the dataloader
        # silently delivers an effective batch of
        # n_variants * n_frames_in_file per item — exactly the OOM trap we
        # want to avoid.
        if self.n_samples is not None:
            n_frames_in_file = frames.shape[1]
            if n_frames_in_file > self.n_samples:
                global _EXTRA_FRAMES_WARNING_EMITTED
                if not _EXTRA_FRAMES_WARNING_EMITTED:
                    logging.warning(
                        f"Atomic batch {mp4_path.name} contains "
                        f"{n_frames_in_file} frames but n_samples={self.n_samples}; "
                        f"cropping to the first {self.n_samples} frames. "
                        "Regenerate atomic batches with matching n_samples to "
                        "stop wasting decode time on dropped frames."
                    )
                    _EXTRA_FRAMES_WARNING_EMITTED = True
                frames = frames[:, : self.n_samples]
                sim_data = {k: v[: self.n_samples] for k, v in sim_data.items()}
            elif n_frames_in_file < self.n_samples:
                raise ValueError(
                    f"Atomic batch {mp4_path.name} contains only "
                    f"{n_frames_in_file} frames but n_samples={self.n_samples} "
                    "were requested."
                )

        if "body_seg_maps" in sim_data:
            body_seg_maps = sim_data["body_seg_maps"]
            frame_height, frame_width = frames.shape[-2], frames.shape[-1]
            if body_seg_maps.shape[-2:] != (frame_height, frame_width):
                global _BODY_SEGMENTATION_RESIZE_WARNING_EMITTED
                if not _BODY_SEGMENTATION_RESIZE_WARNING_EMITTED:
                    logging.info(
                        """
================================ BODY SEGMENTATION PADDING WARNING ================================
The stored body_seg_maps do not match the loaded atomic-batch frame size.
Assuming this is due to FFMPEG padding the output videos, so padding the masks to match the frames.
You should regenerate the atomic batches so the images and body_seg_maps are written
with the same target size from the start.
===============================================================================================
""".strip()
                    )
                    _BODY_SEGMENTATION_RESIZE_WARNING_EMITTED = True
                if body_seg_maps.ndim != 3:
                    raise ValueError(
                        f"Expected body_seg_maps to have shape (n_frames, H, W), got {body_seg_maps.shape}"
                    )
                pad_bottom = max(0, frame_height - body_seg_maps.shape[-2])
                pad_right = max(0, frame_width - body_seg_maps.shape[-1])
                # F.pad format is (pad_left, pad_right, pad_top, pad_bottom)
                body_seg_maps = F.pad(
                    body_seg_maps,
                    (0, pad_right, 0, pad_bottom),
                    mode="constant",
                    value=0
                )
                sim_data = dict(sim_data)
                sim_data["body_seg_maps"] = body_seg_maps

        # Apply live dust / wall augmentation on the full-frame grayscale frames,
        # before any crop. The atomic-batch videos are grayscale replicated across
        # channels (dark-field imaging), so we composite on one channel and write
        # the dusted result back to all channels. Dust is a brightness-only imaging
        # artifact: it never moves a keypoint or changes a segmentation label, so
        # sim_data is left untouched. Fresh randomness is drawn per load, giving
        # different dust every epoch.
        if self.dust_augmentor is not None:
            frames_np = frames.numpy()
            n_variants = frames_np.shape[0]
            n_channels = frames_np.shape[2]
            for variant_idx in range(n_variants):
                grayscale_frames = frames_np[variant_idx, :, 0, :, :]
                dusted_frames = self.dust_augmentor.augment_grayscale_stack(
                    grayscale_frames
                )
                for channel_idx in range(n_channels):
                    frames_np[variant_idx, :, channel_idx, :, :] = dusted_frames
            frames = torch.from_numpy(frames_np)

        # Apply the aligned crop on the worker side so we never put a
        # full-resolution batch into the prefetch queue. The crop is
        # identical across variants of the same frame (positives must
        # share content) and independent across frames within this atomic
        # batch (acts as augmentation). Validation uses crop_mode="center"
        # for a deterministic window so the validation loss is comparable
        # across logging steps.
        if self.crop_size is not None:
            if self.crop_mode == "random":
                frames = aligned_random_crop(
                    frames,
                    crop_size=tuple(self.crop_size),
                    border_exclude=self.crop_border_exclude,
                )
            else:
                frames = aligned_center_crop(
                    frames, crop_size=tuple(self.crop_size)
                )

        return frames, sim_data

    @staticmethod
    def save_atomic_batch_frames(
        atomic_batch: torch.Tensor, output_path: Path, fps: int, spacing: int = 10
    ):
        """Write an atomic batch of frames to a video file.

        Args:
            atomic_batch (torch.Tensor): Tensor of shape (n_variants, n_frames,
                n_channels, height, width)
            output_path (Path): Path to save the video file.
            fps (int): Frames per second for the output video.
            spacing (int, optional): Number of pixels to insert between
                variants. Defaults to 10.
        """
        atomic_batch = atomic_batch.detach().cpu().numpy()
        n_variants, n_frames, n_channels, n_rows, n_cols = atomic_batch.shape

        # Check n_channels and expand if needed
        if n_channels == 1:
            atomic_batch = np.repeat(atomic_batch, 3, axis=2)
            n_channels = 3
        elif n_channels == 3:
            pass  # OK
        else:
            raise ValueError(
                "atomic_batch must have shape "
                "(n_variants, n_frames, n_channels, height, width) and "
                "n_channels must be 1 or 3"
            )

        # Write to video
        n_cols_total = (n_cols * n_variants) + (n_variants - 1) * spacing
        n_cols_total = _round_up_to_multiple(n_cols_total, 16)  # for video encoding
        n_rows_total = _round_up_to_multiple(n_rows, 16)  # for video encoding
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_frames = []
        for frame_idx in range(n_frames):
            image = np.zeros((n_rows_total, n_cols_total, n_channels), dtype=np.uint8)
            for variant_idx in range(atomic_batch.shape[0]):
                start_col = variant_idx * (n_cols + spacing)
                end_col = start_col + n_cols
                selection = atomic_batch[variant_idx, frame_idx, :, :, :]
                # Move channel to the last dimension
                selection = selection.transpose(1, 2, 0)
                selection = (selection * 255).astype(np.uint8)
                image[:n_rows, start_col:end_col, :] = selection
            output_frames.append(image.squeeze())
        # quality=15 is libx264 CRF 15 (visually lossless), matching the prior
        # encoder settings. libx264 auto-selects the H.264 level from the frame
        # size, so the wide full-frame videos no longer need a manual -level bump.
        write_frames_to_video(output_path, output_frames, fps=fps, quality=15)

    @staticmethod
    def load_atomic_batch_frames(
        video_path: Path,
        n_variants: int,
        image_size: tuple[int, int],
        n_channels: int = 1,
        spacing: int = 10,
    ) -> torch.Tensor:
        """Read an atomic batch of frames from a video file.

        Args:
            video_path (Path): Path to the video file.
            n_variants (int): Number of variants in the atomic batch.
            image_size (tuple[int, int]): (height, width) of each variant.
            n_channels (int, optional): Number of image channels. Defaults to 1.
            spacing (int, optional): Number of pixels inserted between
                variants. Defaults to 10.

        Returns:
            atomic_batch (torch.Tensor): Tensor of shape (n_variants,
                n_frames, n_channels, height, width)
        """
        frames, fps = read_frames_from_video(video_path)
        n_frames = len(frames)
        if n_frames == 0:
            raise ValueError(f"Error: no frames found in video {video_path}")
        n_rows_total, n_cols_total = frames[0].shape[:2]
        n_rows, n_cols = image_size
        assert (
            n_variants * n_cols + (n_variants - 1) * spacing <= n_cols_total
        ), "Error: width of concatenated video does not match expectation"

        # Detect over-supply of variants in the on-disk video. The width is
        # n_actual_variants * n_cols + (n_actual_variants - 1) * spacing, so
        # invert that to recover the stored count and warn once if some are
        # being silently discarded.
        actual_n_variants = (n_cols_total + spacing) // (n_cols + spacing)
        if actual_n_variants > n_variants:
            global _EXTRA_VARIANTS_WARNING_EMITTED
            if not _EXTRA_VARIANTS_WARNING_EMITTED:
                logging.warning(
                    f"Atomic batch {video_path.name} contains "
                    f"{actual_n_variants} variants but n_variants={n_variants}; "
                    f"only the first {n_variants} will be used. "
                    "Set --atomic-batch-n-variants higher to use them all."
                )
                _EXTRA_VARIANTS_WARNING_EMITTED = True

        # Keep the frames as 8-bit here. The float [0, 1] conversion the model
        # needs is done once, on the GPU, by normalize_frames_to_unit_float
        # (called inside atomic_batches_to_simple_batch and at the top of every
        # model's forward). Holding uint8 instead of float32 in the DataLoader
        # workers' prefetch queues and the host-to-device transfer is a 4x
        # memory saving — the difference between full-frame 912x912 fitting in
        # the job's CPU-memory limit and being OOM-killed.
        atomic_batch = np.zeros(
            (n_variants, n_frames, n_channels, n_rows, n_cols), dtype=np.uint8
        )
        for frame_idx, frame in enumerate(frames):
            for variant_idx in range(n_variants):
                start_col = variant_idx * (n_cols + spacing)
                end_col = start_col + n_cols
                selection = frame[:n_rows, start_col:end_col]
                if n_channels == 1:
                    selection = selection[:, :, 0]  # only 1 channel (grayscale)
                    selection = selection[..., None]  # add channel dim
                # Move the channel dimension to the front
                selection = selection.transpose(2, 0, 1)
                selection = np.ascontiguousarray(selection)
                atomic_batch[variant_idx, frame_idx, :, :, :] = selection

        return torch.from_numpy(atomic_batch)

    @staticmethod
    def save_atomic_batch_sim_data(
        sim_data: dict[str, np.ndarray],
        output_path: Path,
        metadata: dict | None = None,
    ):
        """Save simulation data for an atomic batch to an HDF5 file.

        Args:
            sim_data (dict[str, np.ndarray]): Dictionary of simulation data.
                Each value should be an array of shape (n_frames, ...).
            output_path (Path): Path to save the HDF5 file.
            metadata (dict, optional): Additional metadata to save as
                attributes in the HDF5 file. Defaults to None.
        """
        with h5py.File(output_path, "w") as f:
            for key, value in sim_data.items():
                # these files will be accessed very frequently during training, so we
                # use lzf (faster than gzip) and no shuffling to optimize for speed
                compression = "lzf" if key in ("body_seg_maps", "body_seg_maps_prev") else None
                f.create_dataset(key, data=value, compression=compression)
            f.attrs["n_frames"] = next(iter(sim_data.values())).shape[0]
            if metadata is not None:
                for key, value in metadata.items():
                    f.attrs[key] = value

    @staticmethod
    def load_atomic_batch_sim_data(
        input_path: Path, keys: list[str] | None
    ) -> dict[str, torch.Tensor]:
        """Load simulation data for an atomic batch from an HDF5 file.

        Args:
            input_path (Path): Path to the HDF5 file.
            keys (list[str] | None): List of keys to load. If None, all keys are loaded.

        Returns:
            dict[str, torch.Tensor]: Dictionary of simulation data.
        """
        with h5py.File(input_path, "r") as f:
            if keys is None:
                keys = list(f.keys())
            else:
                for key in keys:
                    if key not in f:
                        raise KeyError(f"Key {key} not found in file {input_path}")

            sim_data = {
                key: torch.from_numpy(f[key][:]).to(torch.float32) for key in keys
            }

            return sim_data


def concat_atomic_batches(
    frames: torch.Tensor, sim_data: dict[str, torch.Tensor] | None = None
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Concatenate a group of atomic batches along the batch (n_frames)
    dimension.

    Args:
        frames (torch.Tensor): Tensor of shape
            (n_atomic_batches, n_variants, n_frames, n_channels, height, width)
        sim_data (dict[str, torch.Tensor], optional): Optional dictionary
            of simulation data, where each value is a tensor of shape
            (n_atomic_batches, n_frames, ...). Note that there is no
            n_variants dimension here because all variants come from the
            same simulation. If supplied, each dict key-value pair will be
            repeated along the n_variants dimension and then concatenated
            along the n_frames dimension so as to match the concatenated
            atomic_batches. Defaults to None.

    Returns:
        If sim_data is None:
            torch.Tensor: Concatenated atomic batch of shape
                (n_variants, n_atomic_batches * n_frames, n_channels, height, width)
        If sim_data is not None:
            torch.Tensor: Concatenated atomic batch of shape
                (n_variants, n_atomic_batches * n_frames, n_channels, height, width)
            dict[str, torch.Tensor]: Dictionary of concatenated simulation
                data, where each value is a tensor of shape
                (n_atomic_batches * n_frames, ...)
    """
    n_atomic_batches, n_variants, _, _, _, _ = frames.shape
    # list_of_atomic_batches: each element has shape (n_variants, n_frames, n_channels
    # n_rows, n_cols). Then concatenate along dim 1 (n_frames)
    list_of_atomic_batches = [frames[i, ...] for i in range(n_atomic_batches)]
    concatenated_batch = torch.cat(list_of_atomic_batches, dim=1)
    concatenated_batch = concatenated_batch.to(frames.device)

    if sim_data is None:
        return concatenated_batch
    else:
        concatenated_sim_data = {}
        for key, data in sim_data.items():
            # data has shape (n_atomic_batches, n_frames, ...). Now add a n_variants dim
            data = data.unsqueeze(1)
            # Repeat along n_variants times along the new dim
            repeats = [1] * data.ndim
            repeats[1] = n_variants
            data = data.repeat(*repeats)
            # list_of_sim_data: each element has shape (n_variants, n_frames, ...).
            list_of_sim_data = [data[i, ...] for i in range(n_atomic_batches)]
            # Then concatenate along dim 1 (n_frames)
            concatenated_data = torch.cat(list_of_sim_data, dim=1)
            concatenated_data = concatenated_data.to(frames.device)
            concatenated_sim_data[key] = concatenated_data
        return concatenated_batch, concatenated_sim_data


def collapse_batch(
    frames: torch.Tensor, sim_data: dict[str, torch.Tensor] | None = None
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reshape a group of atomic batches into a single batch, and
    collapse the n_variants and n_samples dimensions.

    Args:
        frames (torch.Tensor): Tensor of shape
            (n_variants, n_atomic_batches * n_samples, C, H, W)
        sim_data (dict[str, torch.Tensor], optional): Optional dictionary
            of simulation data, already made consistent with the frames
            tensor using concat_atomic_batches(). Each value should be a
            tensor of shape (n_atomic_batches * n_samples, ...).

    Returns:
        If sim_data is None:
            torch.Tensor: Collapsed batch of shape
                (n_variants * n_atomic_batches * n_samples, C, H, W).
        If sim_data is not None:
            torch.Tensor: Collapsed batch of shape
                (n_variants * n_atomic_batches * n_samples, C, H, W).
            dict[str, torch.Tensor]: Dictionary of simulation data, where
                each value is a tensor of shape
                (n_variants * n_atomic_batches * n_samples, ...).
    """
    n_variants, n_samples_all_atomic_batches, n_channels, nrows, ncols = frames.shape
    # collapsed_frames:
    # (n_variants * n_atomic_batches * atomic_batch_n_samples, C, H, W)
    collapsed_frames = frames.view(
        n_variants * n_samples_all_atomic_batches, n_channels, nrows, ncols
    )

    if sim_data is None:
        return collapsed_frames
    else:
        collapsed_sim_data = {}
        for key, data in sim_data.items():
            # data has shape (n_variants, n_atomic_batches * n_samples, ...).
            collapsed_data = data.view(
                n_variants * n_samples_all_atomic_batches, *data.shape[2:]
            )
            collapsed_sim_data[key] = collapsed_data
        return collapsed_frames, collapsed_sim_data


def aligned_random_crop(
    frames: torch.Tensor,
    crop_size: tuple[int, int],
    border_exclude: int = 0,
) -> torch.Tensor:
    """Apply the same random crop window to every variant of each sample.

    Used to do contrastive pretraining on smaller crops while preserving
    the key invariant of the loss: all variants of a given simulated frame
    must share their pose-relevant content. Sampling one (y0, x0) per
    sample (not per variant) and broadcasting it across the variant
    dimension does exactly that.

    Args:
        frames (torch.Tensor): Tensor of shape
            (n_variants, n_samples, n_channels, H, W).
        crop_size (tuple[int, int]): (crop_H, crop_W) of the output window.
        border_exclude (int): Pixels along each image edge that the crop
            window is not allowed to overlap. The valid top-left corner
            (y0, x0) satisfies y0 in [border_exclude, H - border_exclude
            - crop_H] and x0 in [border_exclude, W - border_exclude
            - crop_W]. Useful when the source frames have a black
            background ring around a centered subject that would otherwise
            contaminate the contrastive signal.

    Returns:
        torch.Tensor: Cropped frames of shape
            (n_variants, n_samples, n_channels, crop_H, crop_W).
    """
    n_variants, n_samples, _, H, W = frames.shape
    crop_H, crop_W = crop_size
    min_y0 = border_exclude
    min_x0 = border_exclude
    max_y0 = H - border_exclude - crop_H
    max_x0 = W - border_exclude - crop_W
    if max_y0 < min_y0 or max_x0 < min_x0:
        raise ValueError(
            f"Crop size {crop_size} with border_exclude={border_exclude} "
            f"does not fit inside frames of size ({H}, {W}). Need "
            f"crop_H + 2*border_exclude <= H and same for width."
        )
    y0s = torch.randint(min_y0, max_y0 + 1, (n_samples,), device=frames.device)
    x0s = torch.randint(min_x0, max_x0 + 1, (n_samples,), device=frames.device)
    out = torch.empty(
        (n_variants, n_samples, frames.shape[2], crop_H, crop_W),
        dtype=frames.dtype,
        device=frames.device,
    )
    for i in range(n_samples):
        y0 = int(y0s[i])
        x0 = int(x0s[i])
        out[:, i] = frames[:, i, :, y0 : y0 + crop_H, x0 : x0 + crop_W]
    return out


def aligned_center_crop(
    frames: torch.Tensor,
    crop_size: tuple[int, int],
) -> torch.Tensor:
    """Center crop, identical across all variants and samples.

    Args:
        frames (torch.Tensor): Tensor of shape
            (n_variants, n_samples, n_channels, H, W).
        crop_size (tuple[int, int]): (crop_H, crop_W) of the output window.

    Returns:
        torch.Tensor: Cropped frames of shape
            (n_variants, n_samples, n_channels, crop_H, crop_W).
    """
    _, _, _, H, W = frames.shape
    crop_H, crop_W = crop_size
    if crop_H > H or crop_W > W:
        raise ValueError(
            f"Crop size {crop_size} does not fit inside frames of size "
            f"({H}, {W})."
        )
    y0 = (H - crop_H) // 2
    x0 = (W - crop_W) // 2
    return frames[:, :, :, y0 : y0 + crop_H, x0 : x0 + crop_W]


def init_atomic_dataset_and_dataloader(
    data_dirs: list[str | Path],
    atomic_batch_n_samples: int,
    atomic_batch_n_variants: int,
    input_image_size: tuple[int, int],
    batch_size: int,
    load_dof_angles: bool = False,
    load_keypoint_positions: bool = False,
    load_body_segment_maps: bool = False,
    load_prev_body_segment_maps: bool = False,
    shuffle: bool = False,
    n_workers: int | None = None,
    n_channels: int = 3,
    pin_memory: bool = True,
    drop_last: bool = True,
    prefetch_factor: int | None = 4,
    persistent_workers: bool = True,
    crop_size: tuple[int, int] | None = None,
    crop_border_exclude: int = 0,
    crop_mode: str = "random",
    dust_augmentation_config=None,
    extra_label_keys: list[str] | None = None,
    global_id_lookup: dict[str, int] | None = None,
    global_id_base: Path | None = None,
):
    """
    Initializes an AtomicBatchDataset and a corresponding DataLoader for
    training.

    Args:
        data_dirs (list[str | Path]): List of directories that (potentially
            recursively) contain the data.
        atomic_batch_n_samples (int): Number of samples (unique frames from
            NeuroMechFly simulation) in each atomic batch.
        atomic_batch_n_variants (int): Number of variants in each atomic
            batch.
        image_size (tuple[int, int]): Size of the images (height, width).
        batch_size (int): Desired batch size. Must be a multiple of
            atomic_batch_n_samples.
        load_dof_angles (bool, optional): Whether to load degree-of-freedom
            angles. Defaults to False.
        load_keypoint_positions (bool, optional): Whether to load keypoint
            positions. Defaults to False.
        load_body_segment_maps (bool, optional): Whether to load body
            segment maps. Defaults to False.
        load_prev_body_segment_maps (bool, optional): Whether to load previous
            body segment maps. Defaults to False.
        shuffle (bool, optional): Whether to shuffle the data. Defaults to
            False.
        n_workers (int | None, optional): Number of worker threads for
            data loading. If None, uses available CPU cores.
        n_channels (int, optional): Number of image channels. Default 3.
        pin_memory (bool, optional): Whether to use pinned memory in
            DataLoader. Defaults to True.
        drop_last (bool, optional): Whether to drop the last incomplete
            batch. Defaults to True.
        prefetch_factor (int | None, optional): Number of samples to load
            in advance by each worker. If None, uses PyTorch default.
        dust_augmentation_config (DustAugmentationConfig | None, optional):
            When set and ``enabled``, dust (and optionally walls) are
            composited onto each full-frame image inside the worker as a
            live augmentation. Pass it only to the training loader; leave
            the validation loader clean. Defaults to None (no dust).

    Returns:
        dataset (AtomicBatchDataset):
            The initialized dataset.
        dataloader (torch.utils.data.DataLoader):
            The corresponding dataloader.
    """
    # Set up atomic datasets
    dataset = AtomicBatchDataset(
        data_dirs=[Path(path) for path in data_dirs],
        n_variants=atomic_batch_n_variants,
        image_size=input_image_size,
        n_channels=n_channels,
        load_dof_angles=load_dof_angles,
        load_keypoint_positions=load_keypoint_positions,
        load_body_segment_maps=load_body_segment_maps,
        load_prev_body_segment_maps=load_prev_body_segment_maps,
        n_samples=atomic_batch_n_samples,
        crop_size=crop_size,
        crop_border_exclude=crop_border_exclude,
        crop_mode=crop_mode,
        dust_augmentation_config=dust_augmentation_config,
        extra_label_keys=extra_label_keys,
        global_id_lookup=global_id_lookup,
        global_id_base=global_id_base,
    )

    # Check if batch size is valid
    n_atomic_batches_per_batch = batch_size // atomic_batch_n_samples
    if not batch_size % atomic_batch_n_samples == 0:
        raise ValueError(
            "`train_batch_size` must be a multiple of `atomic_batch_n_samples`"
        )

    # Create parallel dataloaders
    n_workers = n_workers
    if n_workers is None:
        hardware_avail = get_hardware_availability()
        n_workers = hardware_avail["num_cpu_cores_available"]
        logging.info(f"Using {n_workers} data loading workers")
    # persistent_workers=True keeps the worker processes alive between
    # epochs — otherwise the GPU stalls for several seconds at the start
    # of every epoch while workers respawn and re-scan data dirs.
    # prefetch_factor=4 gives the queue more slack to absorb decode-time
    # variance (cheap to raise now that post-crop batches are ~50 MB
    # each rather than ~5 GB).
    dataloader_kwargs = dict(
        batch_size=n_atomic_batches_per_batch,
        shuffle=shuffle,
        num_workers=n_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
    if n_workers and n_workers > 0:
        dataloader_kwargs["prefetch_factor"] = prefetch_factor
        dataloader_kwargs["persistent_workers"] = persistent_workers
    dataloader = DataLoader(dataset, **dataloader_kwargs)

    return dataset, dataloader


def atomic_batches_to_simple_batch(
    atomic_batches_frames: torch.Tensor,
    atomic_batches_sim_data: dict[str, torch.Tensor] | None = None,
    device: torch.device | str | None = None,
):
    """Convert a batch of atomic batches to a simple batch, and move to
    device if needed.

    Args:
        atomic_batches_frames (torch.Tensor): Tensor of shape
            (n_atomic_batches, n_variants, n_frames, n_channels, height, width)
        atomic_batches_sim_data (dict[str, torch.Tensor], optional):
            Optional dictionary of simulation data, where each value is a
            tensor of shape (n_atomic_batches, n_frames, ...). Note that there
            is no n_variants dimension here because all variants come from the
            same simulation. If supplied, each dict key-value pair will be
            repeated along the n_variants dimension and then concatenated
            along the n_frames dimension so as to match the concatenated
            atomic_batches. See concat_atomic_batches for details.
            Defaults to None.
        device (torch.device | str, optional): Device to move tensors to.

    Returns:
        If atomic_batches_sim_data is None:
            torch.Tensor: Collapsed batch of shape
                (n_variants * n_atomic_batches * n_samples, n_channels, height, width).
        If atomic_batches_sim_data is not None:
            torch.Tensor: Collapsed batch of shape
                (n_variants * n_atomic_batches * n_samples, n_channels, height, width).
            dict[str, torch.Tensor]: Dictionary of simulation data, where
                each value is a tensor of shape
                (n_variants * n_atomic_batches * n_samples, ...).
    """
    # Move to device if needed
    if device is not None:
        atomic_batches_frames = atomic_batches_frames.to(device, non_blocking=True)
        if atomic_batches_sim_data is not None:
            atomic_batches_sim_data = {
                key: val.to(device, non_blocking=True)
                for key, val in atomic_batches_sim_data.items()
            }

    # Concatenate atomic batches:
    # From (n_atomic_batches, n_variants, n_frames, n_channels, height, width)
    # ... to (n_variants, n_atomic_batches * n_frames, n_channels, height, width)
    # This function already handles the case where the optional sim_data is None
    frames_concat, sim_data_concat = concat_atomic_batches(
        atomic_batches_frames, atomic_batches_sim_data
    )

    # Collapse frames (flatten n_variants and n_frames) into one dimension:
    # From (n_variants, n_atomic_batches * n_frames, n_channels, height, width)
    # ... to (n_variants * n_atomic_batches * n_frames, n_channels, height, width)
    # This function already handles the case where the optional sim_data is None
    frames_collapsed, sim_data_collapsed = collapse_batch(
        frames_concat, sim_data_concat
    )

    # Convert the 8-bit frames delivered by the DataLoader to float [0, 1]
    # here (on-device when a device was given) so that any frame augmentation
    # a caller applies before its forward pass sees float values rather than
    # raw bytes. Models normalize again at the top of forward; the operation
    # is idempotent, so the already-normalized float passes straight through.
    frames_collapsed = normalize_frames_to_unit_float(frames_collapsed)

    if atomic_batches_sim_data is None:
        return frames_collapsed
    else:
        return frames_collapsed, sim_data_collapsed


def _test_throughput():
    from time import time
    from torch.utils.data import DataLoader

    data_dirs = list(
        Path("bulk_data/pose_estimation/atomic_batches/").glob("BO_Gal4_*")
    )
    dataset = AtomicBatchDataset(
        data_dirs=data_dirs,
        n_variants=4,
        image_size=(256, 256),
        n_channels=1,
        frames_serialization_spacing=10,
        load_dof_angles=True,
        load_keypoint_positions=True,
        load_body_segment_maps=True,
    )
    print(f"Dataset length: {len(dataset)}")

    print("***** Test loading throughput using a single core *****")
    n_samples = 30
    st = time()
    for i in range(n_samples):
        sample = dataset[i]
    walltime = time() - st
    samples_per_second = n_samples / walltime
    proj_total_time = len(dataset) / samples_per_second
    print(f"Loading throughput: {samples_per_second:.2f} samples/second")
    print(f"Projected time to iterate over dataset: {proj_total_time:.2f} seconds")

    print("***** Test loading with a 10-worker DataLoader with batch_size=10 *****")
    dataloader = DataLoader(dataset, batch_size=10, num_workers=10)
    st = time()
    n_batches = 100
    total_samples = 0
    for i, (frames, labels) in enumerate(dataloader):
        total_samples += frames.shape[0]
        if i == n_batches:
            break
    walltime = time() - st
    samples_per_second = total_samples / walltime
    proj_total_time = len(dataset) / samples_per_second
    print(f"Loading throughput: {samples_per_second:.2f} samples/second")
    print(f"Projected time to iterate over dataset: {proj_total_time:.2f} seconds")


def _round_up_to_multiple(x: int, multiple_of: int) -> int:
    return ((x + multiple_of - 1) // multiple_of) * multiple_of


# if __name__ == "__main__":
#     _test_throughput()
