"""Run mask-aware per-body-part tiled style transfer over a simulation clip.

Loads the six per-body-part generators, and for every frame routes each pixel to
the model that owns its segmentation label (legs split by segment; background ->
the tibia-tarsus model), blends across boundaries, and writes the composited
video. See :mod:`poseforge.style_transfer.bodypart_tiled_inference`.

The segmentation label map per frame is recovered from the color-coded
``processed_nmf_sim_segment_id.mp4`` by inverting the fixed-seed palette (the same
inversion ``extract_bodypart_masks_from_segmentation.py`` uses), so no extra
input is needed beyond the render and the segment-id video that already sit in
each subsegment directory.

Example:

    python -m poseforge.style_transfer.scripts.run_bodypart_tiled_inference \
        --model-checkpoints-json selected_bodypart_models.json \
        --simulation-dir /work/.../BO_Gal4_fly5_trial005/segment_001/subsegment_000 \
        --output-path /tmp/bodypart_tiled.mp4 \
        --render-filename processed_nmf_sim_render_grayscale.mp4 \
        --feather-px 12 --weight-type cosine

``--model-checkpoints-json`` maps each model key to a generator checkpoint, e.g.

    {"head": "/work/.../123_net_G.pth", "thorax": "...", "abdomen": "...",
     "wings": "...", "legs_femurtibia": "...", "legs_tibiatarsus": "..."}
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from pvio.io import read_frames_from_video, write_frames_to_video
from tqdm import trange

from poseforge.neuromechfly.geometry_buffers import build_label_palette
from poseforge.style_transfer import (
    get_inference_pipeline,
    parse_hyperparameters_from_checkpoint_path,
)
from poseforge.style_transfer.bodypart_tiled_inference import (
    MODEL_ORDER,
    composite_bodypart_frame_tiled,
    resolve_model_label_groups,
)
from poseforge.style_transfer.scripts.extract_dataset import (
    CANONICAL_SEGMENTATION_LABELS,
)


@dataclass
class Config:
    """Command-line configuration for mask-aware per-part tiled inference."""

    # JSON mapping each model key in MODEL_ORDER to a generator checkpoint path.
    model_checkpoints_json: Path
    # Subsegment directory holding the render and segment-id videos.
    simulation_dir: Path
    # Where the composited video is written.
    output_path: Path

    # Grayscale render video filename (the generator input).
    render_filename: str = "processed_nmf_sim_render_grayscale.mp4"
    # Color-coded segmentation video filename (routing source).
    segment_id_filename: str = "processed_nmf_sim_segment_id.mp4"
    # Palette seed the segment-id video was colorized with (simulate.py default 0).
    palette_seed: int = 0

    # Cross-model boundary feather (Gaussian sigma, px).
    feather_px: float = 12.0
    # Within-tile overlap blend window.
    weight_type: str = "cosine"
    # Tiles per generator forward pass.
    patch_batch_size: int = 64
    # If False, run every model full-frame (~6x) instead of mask-restricted (~2x).
    restrict_to_region: bool = True
    # Randomize tile seams per frame (keeps 2x2 coverage).
    randomize_seams: bool = True
    seed: int = 42
    device: str = "cuda"


# Highest canonical label; the palette must span 0..max for nearest-color
# inversion to recover every id.
_MAX_LABEL = max(CANONICAL_SEGMENTATION_LABELS.values())


def _labels_from_rgb(seg_rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Nearest-palette-color label per pixel (HxW int), robust to h264 drift."""
    pixels = seg_rgb[..., :3].astype(np.int32)
    best_label = np.zeros(pixels.shape[:2], dtype=np.int32)
    best_distance: np.ndarray | None = None
    for label in range(palette.shape[0]):
        diff = pixels - palette[label].astype(np.int32)
        distance = np.einsum("ijk,ijk->ij", diff, diff)
        if best_distance is None:
            best_distance = distance
        else:
            closer = distance < best_distance
            best_label[closer] = label
            best_distance = np.where(closer, distance, best_distance)
    return best_label


def _load_pipelines(config: Config) -> dict:
    """Load one InferencePipeline per model key from the checkpoint JSON."""
    with open(config.model_checkpoints_json) as handle:
        checkpoint_by_model = json.load(handle)

    missing = [model for model in MODEL_ORDER if model not in checkpoint_by_model]
    if missing:
        raise ValueError(
            f"model_checkpoints_json is missing models {missing}; it must map "
            f"every key in {MODEL_ORDER}."
        )

    pipelines: dict = {}
    for model in MODEL_ORDER:
        checkpoint_path = Path(checkpoint_by_model[model]).expanduser()
        params = parse_hyperparameters_from_checkpoint_path(checkpoint_path)
        params.setdefault("preprocess_opt", {})
        params["preprocess_opt"]["preprocess"] = ""
        pipelines[model] = get_inference_pipeline(
            checkpoint_path, params, device=config.device
        )
        print(f"  loaded {model}: {checkpoint_path}")
    return pipelines


def main(config: Config) -> None:
    render_path = config.simulation_dir / config.render_filename
    segment_id_path = config.simulation_dir / config.segment_id_filename
    for required in (render_path, segment_id_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing input video: {required}")

    print("Loading per-body-part generators...")
    pipelines = _load_pipelines(config)
    model_label_groups = resolve_model_label_groups(CANONICAL_SEGMENTATION_LABELS)
    palette = build_label_palette(_MAX_LABEL + 1, seed=config.palette_seed)

    render_frames, fps = read_frames_from_video(render_path)
    segment_frames, _ = read_frames_from_video(segment_id_path)
    num_frames = min(len(render_frames), len(segment_frames))
    if len(render_frames) != len(segment_frames):
        logging.warning(
            "Render has %d frames, segment-id has %d; capping to %d.",
            len(render_frames),
            len(segment_frames),
            num_frames,
        )

    tile_size = pipelines[MODEL_ORDER[0]].image_side_length
    stride = tile_size // 2
    rng = np.random.RandomState(config.seed) if config.randomize_seams else None

    output_frames: list[np.ndarray] = []
    for frame_index in trange(num_frames):
        if rng is not None:
            y_phase = int(rng.randint(0, stride))
            x_phase = int(rng.randint(0, stride))
        else:
            y_phase = x_phase = 0

        label_map = _labels_from_rgb(
            np.asarray(segment_frames[frame_index]), palette
        )
        output_frames.append(
            composite_bodypart_frame_tiled(
                pipelines_by_model=pipelines,
                frame=render_frames[frame_index],
                label_map=label_map,
                model_label_groups=model_label_groups,
                patch_batch_size=config.patch_batch_size,
                weight_type=config.weight_type,
                feather_px=config.feather_px,
                restrict_to_region=config.restrict_to_region,
                y_phase=y_phase,
                x_phase=x_phase,
            )
        )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_frames_to_video(config.output_path, output_frames, fps=fps)
    print(f"Wrote {len(output_frames)} frames to {config.output_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Config))
