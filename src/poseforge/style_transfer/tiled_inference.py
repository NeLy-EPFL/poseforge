import logging
from pathlib import Path

import numpy as np
from PIL import Image
from PIL import ImageDraw
from tqdm import trange
from torchvision.transforms.functional import to_pil_image
from pvio.io import read_frames_from_video, write_frames_to_video

from poseforge.style_transfer.cut_inference import InferencePipeline
from poseforge.util.sys import clear_memory_cache


# The recommended default. A trapezoidal ramp that is a partition of unity on
# the 50%-overlap grid (overlapping copies sum to ~1 across the overlap region)
# and is strictly NONZERO at the seam, so two adjacent tiles always co-contribute
# there. See ``_feather_ramp_1d`` for the construction.
_DEFAULT_WEIGHT_TYPE = "feather"

_VALID_WEIGHT_TYPES = ("feather", "uniform", "cosine", "gaussian", "pyramid")


def _normalize_weight_type(weight_type: str) -> str:
    normalized_weight_type = weight_type.strip().lower()
    if normalized_weight_type == "guassian":
        normalized_weight_type = "gaussian"

    if normalized_weight_type not in set(_VALID_WEIGHT_TYPES):
        valid = ", ".join(repr(name) for name in _VALID_WEIGHT_TYPES)
        raise ValueError(
            f"weight_type must be one of {valid}, got {weight_type!r}"
        )

    return normalized_weight_type


def _feather_ramp_1d(length: int) -> np.ndarray:
    """Return a 1D partition-of-unity feather window of the given length.

    The window ramps linearly up over the first half of the tile and back down
    over the second half (a symmetric trapezoid/triangle). The ramp is sampled
    at pixel midpoints, so it is strictly positive everywhere -- including at the
    tile borders / seam pixels -- yet two copies offset by half a tile (the fixed
    50% overlap stride used by ``_compute_half_overlap_tile_starts``) sum to
    exactly 1 across the overlap region. This is the constant-overlap-add (COLA)
    property that makes blended tiles seamless without darkening the seam.

    Unlike ``cosine``/``pyramid`` (which evaluate to 0 at the borders, so the
    seam pixel receives ~0 weight from one of the two overlapping tiles), this
    window keeps both contributions nonzero at the seam.
    """
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if length == 1:
        return np.ones(1, dtype=np.float32)

    # Ramp length equals the 50%-overlap stride so that the down-ramp of one tile
    # and the up-ramp of its neighbour are complementary and sum to 1.
    ramp = length // 2
    weights = np.ones(length, dtype=np.float32)
    if ramp > 0:
        # Midpoint sampling (i + 0.5) / ramp keeps the endpoints strictly > 0.
        up = (np.arange(ramp, dtype=np.float32) + 0.5) / ramp
        weights[:ramp] = up
        weights[length - ramp :] = up[::-1]
    return weights


def _make_tile_weight_map(patch_h: int, patch_w: int, weight_type: str) -> np.ndarray:
    """Create a per-patch blending weight map with positive support everywhere."""
    if patch_h <= 0:
        raise ValueError(f"patch_h must be positive, got {patch_h}")
    if patch_w <= 0:
        raise ValueError(f"patch_w must be positive, got {patch_w}")

    weight_type = _normalize_weight_type(weight_type)

    if weight_type == "feather":
        # Return the raw partition-of-unity window unchanged: the overlapping
        # copies must sum to exactly 1 across the overlap region, so it must NOT
        # be rescaled by its max (the symmetric midpoint-sampled ramp peaks
        # slightly below 1, and dividing by that peak would break the unity sum).
        y_weights = _feather_ramp_1d(patch_h)
        x_weights = _feather_ramp_1d(patch_w)
        weight_map = np.outer(y_weights, x_weights).astype(np.float32)
        return weight_map[..., None]

    if weight_type == "uniform":
        weight_map = np.ones((patch_h, patch_w), dtype=np.float32)
    else:
        if patch_h == 1:
            y_coords = np.zeros(1, dtype=np.float32)
        else:
            y_coords = np.linspace(0.0, 1.0, patch_h, dtype=np.float32)

        if patch_w == 1:
            x_coords = np.zeros(1, dtype=np.float32)
        else:
            x_coords = np.linspace(0.0, 1.0, patch_w, dtype=np.float32)

        if weight_type == "cosine":
            y_weights = 0.5 - 0.5 * np.cos(2.0 * np.pi * y_coords)
            x_weights = 0.5 - 0.5 * np.cos(2.0 * np.pi * x_coords)
            weight_map = np.outer(y_weights, x_weights)
        elif weight_type == "gaussian":
            y_centered = np.linspace(-1.0, 1.0, patch_h, dtype=np.float32)
            x_centered = np.linspace(-1.0, 1.0, patch_w, dtype=np.float32)
            sigma = 0.35
            y_weights = np.exp(-0.5 * (y_centered / sigma) ** 2)
            x_weights = np.exp(-0.5 * (x_centered / sigma) ** 2)
            weight_map = np.outer(y_weights, x_weights)
        elif weight_type == "pyramid":
            y_weights = 1.0 - np.abs(2.0 * y_coords - 1.0)
            x_weights = 1.0 - np.abs(2.0 * x_coords - 1.0)
            weight_map = np.outer(y_weights, x_weights)
        else:
            raise AssertionError(f"Unhandled weight_type: {weight_type}")

    # ``feather`` already peaks at 1 and is strictly positive, so the clip/rescale
    # below is a no-op for it and its partition-of-unity property is preserved.
    weight_map = np.clip(weight_map, 1e-6, None)
    weight_map /= float(weight_map.max())
    return weight_map.astype(np.float32)[..., None]


def _compute_half_overlap_tile_starts(
    full_size: int, tile_size: int, phase: int = 0
) -> list[int]:
    """Compute tile start indices for a fixed 50% overlap grid with optional phase shift.

    The grid starts at (phase - tile_size) and continues in strides of half a tile,
    shifted by the given phase. This ensures every pixel along the axis receives
    exactly 2 overlapping tile contributions, even with random phase shifts.
    """
    if full_size <= 0:
        raise ValueError(f"full_size must be positive, got {full_size}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    if tile_size % 2 != 0:
        raise ValueError(
            "tile_size must be even to use an exact 50% overlap strategy, "
            f"got {tile_size}"
        )

    stride = tile_size // 2
    if not (0 <= phase < stride):
        raise ValueError(
            f"phase must be in [0, {stride}), got {phase}"
        )

    first_start = phase - tile_size
    last_start = full_size - stride + phase
    starts = np.arange(first_start, last_start + 1, stride, dtype=np.int32)
    return starts.tolist()


def _mirror_indices(indices: np.ndarray, size: int) -> np.ndarray:
    """Map potentially out-of-bounds indices into a mirrored coordinate set."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if size == 1:
        return np.zeros_like(indices, dtype=np.int32)

    period = 2 * (size - 1)
    mirrored = np.abs(indices) % period
    mirrored = np.where(mirrored >= size, period - mirrored, mirrored)
    return mirrored.astype(np.int32)


def _extract_mirrored_tile(
    frame: np.ndarray,
    start_y: int,
    start_x: int,
    tile_size: int,
) -> np.ndarray:
    """Extract a fixed-size tile using mirrored coordinates outside the frame."""
    height, width, _ = frame.shape
    y_indices = _mirror_indices(np.arange(start_y, start_y + tile_size), height)
    x_indices = _mirror_indices(np.arange(start_x, start_x + tile_size), width)
    return frame[y_indices[:, None], x_indices[None, :]]


def _tile_debug_color(color_index: int) -> tuple[int, int, int]:
    """Return one of 4 high-contrast outline colors based on index mod 4."""
    colors = [
        (255, 64, 64),    # red
        (64, 192, 255),   # cyan
        (64, 255, 64),    # green
        (255, 192, 64),   # orange
    ]
    return colors[color_index % 4]


def _draw_tile_debug_overlay(
    frame: np.ndarray,
    specs: list[tuple[int, int, int, int]],
    tile_size: int,
) -> np.ndarray:
    """Draw tile outlines on top of a zero-padded frame for debugging."""
    min_start_y = min(y for y, _x, _patch_h, _patch_w in specs)
    min_start_x = min(x for _y, x, _patch_h, _patch_w in specs)
    max_end_y = max(y + tile_size for y, _x, _patch_h, _patch_w in specs)
    max_end_x = max(x + tile_size for _y, x, _patch_h, _patch_w in specs)

    height, width = frame.shape[:2]

    pad_top = max(0, -min_start_y)
    pad_left = max(0, -min_start_x)
    pad_bottom = max(0, max_end_y - height)
    pad_right = max(0, max_end_x - width)

    padded_h = height + pad_top + pad_bottom
    padded_w = width + pad_left + pad_right
    padded = np.zeros((padded_h, padded_w, frame.shape[2]), dtype=frame.dtype)
    padded[pad_top : pad_top + height, pad_left : pad_left + width] = frame

    overlay = Image.fromarray(padded)
    draw = ImageDraw.Draw(overlay)

    for tile_index, (y, x, _patch_h, _patch_w) in enumerate(specs):
        x0 = x + pad_left
        y0 = y + pad_top
        x1 = x0 + tile_size - 1
        y1 = y0 + tile_size - 1

        draw.rectangle(
            [(x0, y0), (x1, y1)],
            outline=_tile_debug_color(tile_index),
            width=3,
        )

    return np.asarray(overlay)


def _tile_specs(
    height: int, width: int, tile_size: int, y_phase: int = 0, x_phase: int = 0
) -> list[tuple[int, int, int, int]]:
    """Return tile specs as (y, x, patch_h, patch_w) with optional phase shifts."""
    y_starts = _compute_half_overlap_tile_starts(height, tile_size, phase=y_phase)
    x_starts = _compute_half_overlap_tile_starts(width, tile_size, phase=x_phase)

    specs: list[tuple[int, int, int, int]] = []
    for y in y_starts:
        for x in x_starts:
            patch_h = min(tile_size, max(0, height - y))
            patch_w = min(tile_size, max(0, width - x))
            specs.append((y, x, patch_h, patch_w))
    return specs


def _clamp_weights_to_frame(
    weight_map: np.ndarray,
    y: int,
    x: int,
    height: int,
    width: int,
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Zero out the parts of a tile weight map that fall outside the true frame.

    A tile placed at ``(y, x)`` may extend past the image borders; those regions
    are filled with mirror-padded (hallucinated) pixels when the tile is built.
    To stop that content from leaking into genuine edge pixels we set the weight
    of every out-of-frame position to exactly 0 before accumulation, so it never
    contributes to either the weighted sum or the normalising count.

    Returns the masked (full tile-sized) weight map, the destination slice in
    image coordinates ``(y0, y1, x0, x1)``, and the matching source slice in
    tile-local coordinates ``(tile_y0, tile_y1, tile_x0, tile_x1)``.
    """
    tile_h = weight_map.shape[0]
    tile_w = weight_map.shape[1]

    y0 = max(0, y)
    x0 = max(0, x)
    y1 = min(height, y + tile_h)
    x1 = min(width, x + tile_w)

    masked = np.zeros_like(weight_map)
    if y1 > y0 and x1 > x0:
        tile_y0 = y0 - y
        tile_x0 = x0 - x
        tile_y1 = tile_y0 + (y1 - y0)
        tile_x1 = tile_x0 + (x1 - x0)
        masked[tile_y0:tile_y1, tile_x0:tile_x1] = weight_map[
            tile_y0:tile_y1, tile_x0:tile_x1
        ]
    else:
        # Tile is entirely out of frame (only possible with extreme phases).
        tile_y0 = tile_y1 = tile_x0 = tile_x1 = 0

    return (
        masked,
        (y0, y1, x0, x1),
        (tile_y0, tile_y1, tile_x0, tile_x1),
    )


def stylize_frame_tiled(
    inference_pipeline: InferencePipeline,
    frame: np.ndarray,
    patch_batch_size: int,
    weight_type: str = _DEFAULT_WEIGHT_TYPE,
    debug_mode: bool = False,
    y_phase: int = 0,
    x_phase: int = 0,
) -> np.ndarray:
    """Run style transfer on a full frame by tiled patch inference.

    Tiles are extracted on a 50% overlap grid and mirrored at the borders.
    Phases allow randomization of seam locations while preserving 2x2 coverage.
    Overlapping tiles are blended with ``weight_type`` (default ``"feather"``, a
    partition-of-unity window); mirror-padded out-of-frame regions are given zero
    weight so they cannot leak into genuine edge pixels.
    """
    if frame.ndim != 3:
        raise ValueError(f"Expected frame with shape (H, W, C), got {frame.shape}")

    if patch_batch_size <= 0:
        raise ValueError(f"patch_batch_size must be > 0, got {patch_batch_size}")

    height, width, _ = frame.shape
    tile_size = inference_pipeline.image_side_length
    weight_type = _normalize_weight_type(weight_type)
    specs = _tile_specs(height, width, tile_size, y_phase=y_phase, x_phase=x_phase)
    weight_map = _make_tile_weight_map(tile_size, tile_size, weight_type)

    # Build PIL patch list once
    patches_pil: list[Image.Image] = []
    for y, x, patch_h, patch_w in specs:
        patch = _extract_mirrored_tile(frame, y, x, tile_size)
        patches_pil.append(to_pil_image(patch))

    out_sum: np.ndarray | None = None
    out_count = np.zeros((height, width, 1), dtype=np.float32)

    for i in range(0, len(specs), patch_batch_size):
        batch_specs = specs[i : i + patch_batch_size]
        batch_pil = patches_pil[i : i + patch_batch_size]
        batch_out = inference_pipeline.infer(batch_pil)

        if out_sum is None:
            out_channels = batch_out.shape[-1]
            out_sum = np.zeros((height, width, out_channels), dtype=np.float32)

        for j, (y, x, patch_h, patch_w) in enumerate(batch_specs):
            out_patch = batch_out[j].astype(np.float32)

            # Zero the weight of any mirror-padded (out-of-frame) tile region so
            # hallucinated content never leaks into real edge pixels, then
            # accumulate only the in-frame slice.
            masked_weights, (y0, y1, x0, x1), (tile_y0, tile_y1, tile_x0, tile_x1) = (
                _clamp_weights_to_frame(weight_map, y, x, height, width)
            )
            if y1 <= y0 or x1 <= x0:
                continue

            tile_weights = masked_weights[tile_y0:tile_y1, tile_x0:tile_x1]
            out_sum[y0:y1, x0:x1] += out_patch[tile_y0:tile_y1, tile_x0:tile_x1] * tile_weights
            out_count[y0:y1, x0:x1] += tile_weights

    assert out_sum is not None
    output = np.zeros_like(out_sum, dtype=np.float32)
    valid_locations = out_count > 0
    np.divide(out_sum, out_count, out=output, where=valid_locations)
    output = output.clip(0, 255).astype(np.uint8)

    if debug_mode:
        output = _draw_tile_debug_overlay(output, specs, tile_size)
    return output


def stylize_frame_tiled_stacked(
    inference_pipeline: InferencePipeline,
    stacked_frame: np.ndarray,
    patch_batch_size: int,
    weight_type: str = "uniform",
    y_phase: int = 0,
    x_phase: int = 0,
) -> np.ndarray:
    """Tiled style transfer on a multi-channel (pre-stacked) frame.

    This is the multi-buffer counterpart of :func:`stylize_frame_tiled`. It is
    identical in tiling geometry (same 50% overlap grid, mirrored borders, and
    weighted blending) but accepts an input frame with an arbitrary number of
    channels — the stacked buffers ``[image, shading, depth, normals,
    segmentation]`` the multiprior generator was trained on. Because more than
    four channels cannot pass through ``PIL``, tiles are kept as numpy arrays and
    fed to :meth:`InferencePipeline.infer_stacked_array` instead of the PIL path.

    The output keeps ``output_nc`` channels (3 for the translated image), so the
    blending and return value match the single-image path exactly.
    """
    if stacked_frame.ndim != 3:
        raise ValueError(
            f"Expected stacked_frame with shape (H, W, C), got {stacked_frame.shape}"
        )
    if stacked_frame.shape[-1] != inference_pipeline.input_nc:
        raise ValueError(
            f"stacked_frame has {stacked_frame.shape[-1]} channels but the model "
            f"was built with input_nc={inference_pipeline.input_nc}"
        )
    if patch_batch_size <= 0:
        raise ValueError(f"patch_batch_size must be > 0, got {patch_batch_size}")

    height, width, channels = stacked_frame.shape
    tile_size = inference_pipeline.image_side_length
    weight_type = _normalize_weight_type(weight_type)
    specs = _tile_specs(height, width, tile_size, y_phase=y_phase, x_phase=x_phase)
    weight_map = _make_tile_weight_map(tile_size, tile_size, weight_type)

    # Extract every tile as a numpy array (mirrored at the borders), stacking the
    # multi-channel tiles into one batch array for the generator.
    tiles = np.empty(
        (len(specs), tile_size, tile_size, channels), dtype=stacked_frame.dtype
    )
    for tile_index, (y, x, _patch_h, _patch_w) in enumerate(specs):
        tiles[tile_index] = _extract_mirrored_tile(stacked_frame, y, x, tile_size)

    out_sum: np.ndarray | None = None
    out_count = np.zeros((height, width, 1), dtype=np.float32)

    for i in range(0, len(specs), patch_batch_size):
        batch_specs = specs[i : i + patch_batch_size]
        batch_tiles = tiles[i : i + patch_batch_size]
        batch_out = inference_pipeline.infer_stacked_array(batch_tiles)

        if out_sum is None:
            out_channels = batch_out.shape[-1]
            out_sum = np.zeros((height, width, out_channels), dtype=np.float32)

        for j, (y, x, _patch_h, _patch_w) in enumerate(batch_specs):
            out_patch = batch_out[j].astype(np.float32)
            y0 = max(0, y)
            x0 = max(0, x)
            y1 = min(height, y + tile_size)
            x1 = min(width, x + tile_size)

            tile_y0 = y0 - y
            tile_x0 = x0 - x
            tile_y1 = tile_y0 + (y1 - y0)
            tile_x1 = tile_x0 + (x1 - x0)

            tile_weights = weight_map[tile_y0:tile_y1, tile_x0:tile_x1]
            out_sum[y0:y1, x0:x1] += out_patch[tile_y0:tile_y1, tile_x0:tile_x1] * tile_weights
            out_count[y0:y1, x0:x1] += tile_weights

    assert out_sum is not None
    output = np.zeros_like(out_sum, dtype=np.float32)
    valid_locations = out_count > 0
    np.divide(out_sum, out_count, out=output, where=valid_locations)
    return output.clip(0, 255).astype(np.uint8)


def process_multiprior_simulation_tiled(
    inference_pipeline: InferencePipeline,
    buffer_video_paths: list[Path],
    output_video_path: Path,
    weight_type: str,
    randomize_seams: bool,
    seed: int | None,
    patch_batch_size: int,
    progress_bar: bool = True,
    clear_memory_cache_after: bool = True,
    no_override: bool = False,
) -> None:
    """Run tiled style transfer over a simulation represented by several buffers.

    ``buffer_video_paths`` lists the per-subsegment buffer videos in the exact
    canonical channel order the generator was trained on (image first, then the
    geometric priors). Every buffer is read as 3-channel RGB and concatenated
    along the channel axis to form the ``input_nc``-channel generator input; for
    the image-only conditions this is simply a single grayscale video and the
    result matches :func:`process_simulation_tiled` numerically.

    Unlike :func:`process_simulation_tiled`, ``patch_batch_size`` must be given
    explicitly: the automatic batch-size probe relies on the PIL ``infer`` path,
    which cannot represent more than four channels.

    If ``no_override`` is True and the output already exists, nothing is done.
    """
    if no_override and output_video_path.is_file():
        logging.info(
            f"Output already exists, skipping (no_override=True): {output_video_path}"
        )
        return

    if patch_batch_size is None or patch_batch_size <= 0:
        raise ValueError(
            "process_multiprior_simulation_tiled requires an explicit positive "
            "patch_batch_size (automatic detection uses the PIL path, which does "
            "not support more than four channels)."
        )

    if not buffer_video_paths:
        raise ValueError("buffer_video_paths must list at least one buffer video.")

    # Decode every buffer video once. Each is 3-channel RGB.
    buffer_frames: list[list[np.ndarray]] = []
    fps: float | None = None
    for buffer_video_path in buffer_video_paths:
        frames, this_fps = read_frames_from_video(buffer_video_path)
        if len(frames) == 0:
            raise RuntimeError(f"Buffer video has no frames: {buffer_video_path}")
        buffer_frames.append(frames)
        if fps is None:
            fps = this_fps

    frame_counts = [len(frames) for frames in buffer_frames]
    num_frames = min(frame_counts)
    if len(set(frame_counts)) != 1:
        logging.warning(
            f"Buffer videos have differing frame counts {frame_counts} for "
            f"{output_video_path.name}; capping to the shortest ({num_frames})."
        )

    total_channels = sum(frames[0].shape[-1] for frames in buffer_frames)
    if total_channels != inference_pipeline.input_nc:
        raise ValueError(
            f"Stacked buffers have {total_channels} channels but the model was "
            f"built with input_nc={inference_pipeline.input_nc}. Buffer videos: "
            f"{[p.name for p in buffer_video_paths]}"
        )

    if randomize_seams:
        print("USING RANDOMIZED SEAMS WITH SEED", seed)
        rng = np.random.RandomState(seed)
        tile_size = inference_pipeline.image_side_length
        stride = tile_size // 2
    else:
        rng = None
        stride = None

    output_frames = []
    for i in trange(num_frames, disable=not progress_bar):
        if randomize_seams and rng is not None:
            y_phase = rng.randint(0, stride)
            x_phase = rng.randint(0, stride)
        else:
            y_phase = 0
            x_phase = 0

        stacked_frame = np.concatenate(
            [buffer_frames[b][i] for b in range(len(buffer_frames))], axis=-1
        )
        frame_out = stylize_frame_tiled_stacked(
            inference_pipeline,
            stacked_frame,
            patch_batch_size=patch_batch_size,
            weight_type=weight_type,
            y_phase=y_phase,
            x_phase=x_phase,
        )
        output_frames.append(frame_out)

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    write_frames_to_video(output_video_path, output_frames, fps=fps)

    del buffer_frames, output_frames
    if clear_memory_cache_after:
        clear_memory_cache()

    logging.info(f"Saved tiled multiprior inference output to {output_video_path}")


def process_simulation_tiled(
    inference_pipeline: InferencePipeline,
    input_video_path: Path,
    output_video_path: Path,
    weight_type: str,
    randomize_seams: bool,
    seed: int | None,
    patch_batch_size: int | None,
    debug_mode: bool = False,
    progress_bar: bool = True,
    clear_memory_cache_after: bool = True,
    no_override: bool = False,
) -> None:
    """Run tiled style transfer over all frames in a simulation video.

    If randomize_seams is True, each frame gets a random y_phase and x_phase
    sampled uniformly from [0, tile_size/2), giving different seam patterns
    per image while maintaining exact 2x2 tile coverage.

    If no_override is True, skip processing when output_video_path already
    exists, leaving the existing file (and its parent directory) untouched.
    """
    if no_override and output_video_path.is_file():
        logging.info(
            f"Output already exists, skipping (no_override=True): {output_video_path}"
        )
        return

    input_frames, fps = read_frames_from_video(input_video_path)

    if len(input_frames) == 0:
        raise RuntimeError(f"Input video has no frames: {input_video_path}")

    if patch_batch_size is None:
        tile_size = inference_pipeline.image_side_length
        patch_input_shape = (tile_size, tile_size, input_frames[0].shape[-1])
        patch_batch_size = inference_pipeline.detect_max_batch_size(
            patch_input_shape,
            start=1,
            end=1024,
        )

    if randomize_seams:
        print("USING RANDOMIZED SEAMS WITH SEED", seed)
        rng = np.random.RandomState(seed)
        tile_size = inference_pipeline.image_side_length
        stride = tile_size // 2
    else:
        rng = None
        stride = None

    output_frames = []
    for i in trange(len(input_frames), disable=not progress_bar):
        if randomize_seams and rng is not None:
            y_phase = rng.randint(0, stride)
            x_phase = rng.randint(0, stride)
        else:
            y_phase = 0
            x_phase = 0

        frame_out = stylize_frame_tiled(
            inference_pipeline,
            input_frames[i],
            patch_batch_size=patch_batch_size,
            weight_type=weight_type,
            debug_mode=debug_mode,
            y_phase=y_phase,
            x_phase=x_phase,
        )
        output_frames.append(frame_out)

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    write_frames_to_video(output_video_path, output_frames, fps=fps)

    del input_frames, output_frames
    if clear_memory_cache_after:
        clear_memory_cache()

    logging.info(f"Saved tiled inference output to {output_video_path}")
