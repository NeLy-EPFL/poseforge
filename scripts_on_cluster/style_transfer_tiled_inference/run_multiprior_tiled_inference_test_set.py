"""Tiled multiprior style-transfer inference over the held-out TEST SET.

Sibling of ``run_multiprior_tiled_inference_all_simulations.py``. That runner
translates NeuroMechFly subsegment buffer *videos*; this one translates the
dataset's held-out test set, which ``extract_dataset_multiprior.py`` wrote as
flat per-buffer image folders with shared file stems::

    testA/                 primary image (grayscale render), .jpg
    testA_shading/         shading prior,       same stem, .png
    testA_depth/           depth prior,         same stem, .png
    testA_normals/         normals prior,       same stem, .png
    testA_segmentation/    segmentation prior,  same stem, .png

Each image is the exact 3-channel frame the generator was trained on (the priors
are written as lossless PNG specifically so no extra compression is stacked on
top of the h264 the buffers were rendered with). So we load the buffer images
directly, stack them in the same canonical channel order the multiprior dataset
uses at train time, and run the identical tiled core
(:func:`stylize_frame_tiled_stacked`). We deliberately do NOT re-encode the test
set into buffer videos: that would double-compress the priors and feed the model
inputs it never saw at train time.

Output: one folder per checkpoint, ``translated_<model>_epoch<epoch>/``, holding
one translated ``<stem>.png`` per test image (lossless, 1:1 with the test-set
stems, so a downstream metric can pair each output with its real/test counterpart
by filename).

The buffer set and channel order are taken from the checkpoint's
``train_options.json`` exactly as the subsegment runner does; the buffer-key
constants are duplicated here and must stay in sync with the sibling runner and
with ``extract_dataset_multiprior.py``.
"""

import json
import logging
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from poseforge.style_transfer import (
    get_inference_pipeline,
    parse_hyperparameters_from_checkpoint_path,
)
from poseforge.style_transfer.tiled_inference import stylize_frame_tiled_stacked


# Primary image buffer key and the fixed canonical order of the geometric priors.
# Mirrors run_multiprior_tiled_inference_all_simulations.py and the channel order
# in cut.data.multiprior_unaligned_dataset (image slot first, then priors in this
# exact order, independent of the order they were listed at train time).
PRIMARY_BUFFER_KEY = "image"
PRIOR_BUFFER_ORDER = ("shading", "depth", "normals", "segmentation")

# Each buffer is loaded as 3-channel RGB, so input_nc is a multiple of 3.
CHANNELS_PER_BUFFER = 3

# File extension per buffer folder (the extractor wrote the primary image as JPEG
# and every prior as lossless PNG).
PRIMARY_IMAGE_EXTENSION = "jpg"
PRIOR_IMAGE_EXTENSION = "png"


def ensure_gpu_availability() -> None:
    if not torch.cuda.is_available():
        logging.warning(
            "CUDA device not available. Tiled inference on CPU is extremely slow. "
            "Consider using a machine with a GPU."
        )
        sys.exit(1)


def read_domain_a_buffers_from_checkpoint(checkpoint_path: Path) -> str:
    """Read the ``--domainA_buffers`` string the model was trained with.

    Falls back to the image-only default when the option is absent (older runs).
    """
    train_options_path = checkpoint_path.parent.parent / "train_options.json"
    if not train_options_path.is_file():
        raise FileNotFoundError(
            f"Could not find train_options.json at expected path: {train_options_path}"
        )
    with open(train_options_path, "r") as train_options_file:
        values = json.load(train_options_file)["values"]
    return values.get("domainA_buffers", PRIMARY_BUFFER_KEY)


def resolve_ordered_buffer_keys(domain_a_buffers: str) -> list[str]:
    """Return buffer keys in canonical generator-input channel order.

    ``domain_a_buffers`` is the comma-separated training string, e.g. ``"image"``
    or ``"image,shading,depth,normals,segmentation"``. The returned order is
    always the image slot first, then each requested prior in the fixed canonical
    order, so the stacked channels line up with how the model was trained.
    """
    requested = {buffer.strip() for buffer in domain_a_buffers.split(",") if buffer.strip()}
    if not requested:
        raise ValueError("--domainA_buffers resolved to an empty buffer set.")

    allowed = {PRIMARY_BUFFER_KEY, *PRIOR_BUFFER_ORDER}
    unknown = requested - allowed
    if unknown:
        raise ValueError(
            f"Unknown domainA_buffers entries {sorted(unknown)}; allowed: {sorted(allowed)}."
        )
    if PRIMARY_BUFFER_KEY not in requested:
        raise NotImplementedError(
            "Priors-only models (no 'image' buffer) are not supported by this runner."
        )
    return [PRIMARY_BUFFER_KEY] + [key for key in PRIOR_BUFFER_ORDER if key in requested]


def buffer_folder_for_key(primary_image_dir: Path, buffer_key: str) -> Path:
    """Map a buffer key to its image folder.

    The primary image lives in the folder the user points at (e.g. ``.../testA``);
    every prior lives in a sibling folder named ``<primary>_<key>`` (e.g.
    ``.../testA_shading``).
    """
    if buffer_key == PRIMARY_BUFFER_KEY:
        return primary_image_dir
    return primary_image_dir.parent / f"{primary_image_dir.name}_{buffer_key}"


def load_buffer_image_as_rgb(image_path: Path) -> np.ndarray:
    """Load one buffer image as a 3-channel uint8 RGB array.

    Matches how ``read_frames_from_video`` returns decoded frames (RGB, 3-channel),
    so the stacked input is identical to the training/video path.
    """
    array = np.asarray(imageio.imread(image_path))
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    elif array.shape[-1] == 4:
        array = array[..., :3]
    if array.ndim != 3 or array.shape[-1] != CHANNELS_PER_BUFFER:
        raise ValueError(
            f"Expected a 3-channel image at {image_path}, got shape {array.shape}."
        )
    return array.astype(np.uint8)


def list_test_set_stems(primary_image_dir: Path) -> list[str]:
    """Sorted list of file stems in the primary image folder.

    A stem identifies one test frame; every buffer folder holds the same stems.
    The sort makes the processing order deterministic.
    """
    stems = sorted(
        path.stem
        for path in primary_image_dir.iterdir()
        if path.is_file() and path.suffix.lower() == f".{PRIMARY_IMAGE_EXTENSION}"
    )
    if not stems:
        raise RuntimeError(
            f"No .{PRIMARY_IMAGE_EXTENSION} images found in primary image dir "
            f"{primary_image_dir}."
        )
    return stems


def output_folder_name_from_checkpoint(checkpoint_path: Path) -> str:
    """``translated_<model>_epoch<epoch>`` (matches the subsegment runner naming)."""
    if checkpoint_path.suffix != ".pth":
        raise ValueError(f"checkpoint_path must be a .pth file, got {checkpoint_path}")
    stem = checkpoint_path.stem
    if not stem.endswith("_net_G"):
        raise ValueError(
            f"checkpoint filename must end with '_net_G.pth', got {checkpoint_path.name}"
        )
    epoch_string = stem[: -len("_net_G")]
    if not epoch_string.isdigit():
        raise ValueError(
            f"checkpoint epoch prefix must be an integer, got {checkpoint_path.name}"
        )
    model_name = checkpoint_path.parent.name
    return f"translated_{model_name}_epoch{int(epoch_string)}"


def stack_buffers_for_stem(
    primary_image_dir: Path, ordered_buffer_keys: list[str], stem: str
) -> np.ndarray:
    """Load and channel-stack every buffer image for one stem -> (H, W, 3*num_buffers)."""
    channels: list[np.ndarray] = []
    for buffer_key in ordered_buffer_keys:
        folder = buffer_folder_for_key(primary_image_dir, buffer_key)
        extension = (
            PRIMARY_IMAGE_EXTENSION
            if buffer_key == PRIMARY_BUFFER_KEY
            else PRIOR_IMAGE_EXTENSION
        )
        image_path = folder / f"{stem}.{extension}"
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing buffer '{buffer_key}' image for stem '{stem}': {image_path}"
            )
        channels.append(load_buffer_image_as_rgb(image_path))
    return np.concatenate(channels, axis=-1)


# Smallest tile batch the OOM backoff will fall to before giving up. Below this a
# checkpoint genuinely cannot run on the GPU and should fail loudly.
MINIMUM_PATCH_BATCH_SIZE = 16


def _is_cuda_out_of_memory(error: BaseException) -> bool:
    """True for a CUDA out-of-memory error, however the torch build spells it.

    Newer torch raises ``torch.AcceleratorError: CUDA error: out of memory``,
    older builds ``torch.cuda.OutOfMemoryError`` / a ``RuntimeError`` whose message
    contains "out of memory". All subclass ``RuntimeError``, so match on the text.
    """
    return "out of memory" in str(error).lower()


def stylize_frame_with_oom_backoff(
    inference_pipeline,
    stacked_frame: np.ndarray,
    patch_batch_size: int,
    weight_type: str,
    y_phase: int,
    x_phase: int,
) -> tuple[np.ndarray, int]:
    """Tile-stylize one frame, halving the tile batch on CUDA OOM and retrying.

    Heavier checkpoints (more buffers -> larger ``input_nc``, or a larger trained
    tile size) need more memory per generator forward pass. Rather than pick one
    tile batch that is safe for the heaviest model (and wasteful for the lightest),
    we start at ``patch_batch_size`` and, on a CUDA out-of-memory error, free the
    cache and retry at half the batch, down to ``MINIMUM_PATCH_BATCH_SIZE``.

    Returns the translated frame and the tile batch that actually succeeded, so the
    caller can keep using the smaller size for the rest of that checkpoint's frames
    instead of paying the OOM penalty on every one.
    """
    current_patch_batch_size = patch_batch_size
    while True:
        try:
            translated = stylize_frame_tiled_stacked(
                inference_pipeline=inference_pipeline,
                stacked_frame=stacked_frame,
                patch_batch_size=current_patch_batch_size,
                weight_type=weight_type,
                y_phase=y_phase,
                x_phase=x_phase,
            )
            return translated, current_patch_batch_size
        except RuntimeError as error:
            if (
                not _is_cuda_out_of_memory(error)
                or current_patch_batch_size <= MINIMUM_PATCH_BATCH_SIZE
            ):
                raise
            torch.cuda.empty_cache()
            reduced_patch_batch_size = max(
                MINIMUM_PATCH_BATCH_SIZE, current_patch_batch_size // 2
            )
            logging.warning(
                "CUDA out of memory at patch_batch_size=%d; retrying at %d.",
                current_patch_batch_size,
                reduced_patch_batch_size,
            )
            current_patch_batch_size = reduced_patch_batch_size


def run_multiprior_tiled_inference_test_set(
    checkpoint_path: str,
    primary_image_dir: str,
    output_basedir: str,
    patch_batch_size: int = 256,
    weight_type: str = "cosine",
    randomize_seams: bool = True,
    seed: int | None = 0,
    device: str = "cuda",
    output_image_extension: str = "png",
    verbose: bool = False,
    no_override: bool = False,
) -> None:
    """Translate the whole test set with one multiprior checkpoint.

    Args:
        checkpoint_path: Path to the ``<epoch>_net_G.pth`` generator checkpoint.
            Its ``train_options.json`` (two levels up) determines the trained
            buffer set and architecture.
        primary_image_dir: The primary test-set image folder, e.g.
            ``/work/.../aymanns2022_multiprior_spotlight_dataset/testA``. The prior
            buffers are read from sibling folders ``<primary>_shading`` etc.
        output_basedir: Directory under which a per-checkpoint output folder
            ``translated_<model>_epoch<epoch>/`` is created, holding one translated
            ``<stem>.<ext>`` per test image.
        patch_batch_size: Tiles per generator forward pass (must be > 0; the
            automatic probe is unavailable on the multi-channel path). This is the
            STARTING batch: on a CUDA out-of-memory error it is halved and retried
            (down to MINIMUM_PATCH_BATCH_SIZE), so heavier checkpoints (more
            buffers / larger tiles) self-tune instead of crashing.
        weight_type: Tile blending weights ("uniform", "cosine", "gaussian",
            "pyramid").
        randomize_seams: Randomize tile seam locations per image.
        seed: Seed for the per-image seam randomization. Fixed across the sweep so
            every checkpoint sees the same seams -> comparable outputs.
        device: "cuda" or "cpu".
        output_image_extension: Extension for the translated images (default png,
            lossless).
        verbose: Verbose logging.
        no_override: Skip the checkpoint entirely if its output folder already
            holds a translated image for every test stem.
    """
    checkpoint_path = Path(checkpoint_path)
    primary_image_dir = Path(primary_image_dir)
    output_basedir = Path(output_basedir)

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)

    if device == "cuda":
        ensure_gpu_availability()

    if patch_batch_size is None or patch_batch_size <= 0:
        raise ValueError("patch_batch_size must be a positive integer.")

    # Which buffers, in which channel order, for this checkpoint.
    domain_a_buffers = read_domain_a_buffers_from_checkpoint(checkpoint_path)
    ordered_buffer_keys = resolve_ordered_buffer_keys(domain_a_buffers)
    input_nc = CHANNELS_PER_BUFFER * len(ordered_buffer_keys)
    print(
        f"Model buffers: {domain_a_buffers!r} -> input_nc={input_nc}; "
        f"stacking test-set buffers (channel order): {ordered_buffer_keys}"
    )

    stems = list_test_set_stems(primary_image_dir)
    print(f"Test set: {len(stems)} frames under {primary_image_dir}")

    output_dir = output_basedir / output_folder_name_from_checkpoint(checkpoint_path)
    extension = output_image_extension.lstrip(".")

    # Whole-checkpoint skip: only when every output already exists.
    if no_override and output_dir.is_dir():
        if all((output_dir / f"{stem}.{extension}").is_file() for stem in stems):
            print(f"All outputs already exist, skipping checkpoint: {output_dir}")
            return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build the inference pipeline with the correct (possibly >3) input_nc.
    print(f"Getting inference pipeline for model at {checkpoint_path}...")
    model_hyperparameters = parse_hyperparameters_from_checkpoint_path(checkpoint_path)
    model_hyperparameters["preprocess_opt"]["preprocess"] = ""  # tiling handles sizing
    model_hyperparameters["input_nc"] = input_nc
    inference_pipeline = get_inference_pipeline(
        checkpoint_path, model_hyperparameters, device=device
    )

    # Per-image seam phases, matching the subsegment runner's randomization.
    if randomize_seams:
        print("USING RANDOMIZED SEAMS WITH SEED", seed)
        random_state = np.random.RandomState(seed)
        stride = inference_pipeline.image_side_length // 2
    else:
        random_state = None
        stride = None

    num_written = 0
    num_skipped = 0
    # Ratchets down (and stays down) if a frame hits CUDA OOM, so the heavier
    # checkpoints pay the backoff cost once rather than on every frame.
    effective_patch_batch_size = patch_batch_size
    for stem in stems:
        # Draw this stem's seam phase FIRST, before any skip, so a stem's phase
        # depends only on its position in the deterministic stem list. That way a
        # resumed / gap-filling run reproduces exactly the phases a fresh full run
        # would use, and the same stem sees the same seams across every checkpoint.
        if randomize_seams and random_state is not None:
            y_phase = int(random_state.randint(0, stride))
            x_phase = int(random_state.randint(0, stride))
        else:
            y_phase = 0
            x_phase = 0

        output_path = output_dir / f"{stem}.{extension}"
        if no_override and output_path.is_file():
            num_skipped += 1
            continue

        try:
            stacked_frame = stack_buffers_for_stem(
                primary_image_dir, ordered_buffer_keys, stem
            )
        except FileNotFoundError as error:
            logging.warning(f"Skipping stem '{stem}': {error}")
            num_skipped += 1
            continue

        if stacked_frame.shape[-1] != input_nc:
            raise ValueError(
                f"Stacked test-set buffers have {stacked_frame.shape[-1]} channels "
                f"but the model expects input_nc={input_nc} (stem '{stem}')."
            )

        translated, effective_patch_batch_size = stylize_frame_with_oom_backoff(
            inference_pipeline=inference_pipeline,
            stacked_frame=stacked_frame,
            patch_batch_size=effective_patch_batch_size,
            weight_type=weight_type,
            y_phase=y_phase,
            x_phase=x_phase,
        )
        imageio.imwrite(output_path, translated)
        num_written += 1

    print(
        f"Finished {output_dir.name}: wrote {num_written}, skipped {num_skipped} "
        f"(of {len(stems)} test frames)."
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(run_multiprior_tiled_inference_test_set)
