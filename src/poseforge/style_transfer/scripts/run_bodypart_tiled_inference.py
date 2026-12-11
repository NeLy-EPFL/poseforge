"""Run mask-aware per-body-part tiled style transfer over a simulation clip.

Loads the six per-body-part generators, and for every frame routes each pixel to
the model that owns its segmentation label (legs split by segment; background ->
the tibia-tarsus model), blends across boundaries, and writes the composited
video. See :mod:`poseforge.style_transfer.bodypart_tiled_inference`.

The segmentation label map per frame is read LOSSLESSLY from the simulation h5
(``processed_simulation_data.h5`` -> ``postprocessed/segmentation_labels``,
frame-aligned to the render) -- the same source the bodyseg training loader uses.
It is NOT recovered from the lossy ``processed_nmf_sim_segment_id.mp4``: inverting
that H.264 video against the random palette snaps compression-drifted pixels to
unrelated labels, sprinkling the masks with noise specks (hundreds of stray
components per part) that have no counterpart in the real labels.

Example:

    python -m poseforge.style_transfer.scripts.run_bodypart_tiled_inference \
        --model-checkpoints-json selected_bodypart_models.json \
        --simulation-dir /work/.../BO_Gal4_fly5_trial005/segment_001/subsegment_000 \
        --output-path /tmp/bodypart_tiled.mp4 \
        --render-filename processed_nmf_sim_render_grayscale.mp4 \
        --feather-px 12 --weight-type cosine

``--model-checkpoints-json`` accepts two forms:

  * one checkpoint per part (a single composite):

        {"head": "/work/.../123_net_G.pth", "thorax": "...", ...}

  * several checkpoints per part -- the interactive viewer's exported selection
    (``build_bodypart_selection_viewer.py`` -> Export). Each part maps to a LIST
    (of paths, or of ``{"checkpoint_path": ...}`` objects). Variants are combined
    INDEX-ALIGNED: variant k composites every part's k-th checkpoint, so you get
    one video per combination (no cross-part mixing), written as
    ``<output>_variant00.mp4``, ``_variant01.mp4``, ...:

        {"head": [{"checkpoint_path": ".../85_net_G.pth"}, ...4 entries...],
         "thorax": [...], ...}

    The lists must be the same length (the viewer exports equal-length picks);
    if they differ, the shortest count of index-aligned combinations is used.
"""

from __future__ import annotations

import fnmatch
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import tyro
from pvio.io import read_frames_from_video, write_frames_to_video
from tqdm import trange

from poseforge.style_transfer import (
    get_inference_pipeline,
    parse_hyperparameters_from_checkpoint_path,
)
from poseforge.style_transfer.bodypart_tiled_inference import (
    MODEL_ORDER,
    composite_bodypart_frame_tiled,
    labels_by_model_for_suffixes,
    resolve_model_label_groups,
)
from poseforge.style_transfer.scripts.extract_dataset import (
    CANONICAL_SEGMENTATION_LABELS,
)


@dataclass
class Config:
    """Command-line configuration for mask-aware per-part tiled inference."""

    # JSON mapping each model key in MODEL_ORDER to a checkpoint, or to a LIST of
    # checkpoints (the viewer's exported selection) -> one video per variant.
    model_checkpoints_json: Path

    # --- Single-clip mode (quick tests): give both of these. ---
    # Subsegment directory holding the render and segment-id videos.
    simulation_dir: Path | None = None
    # Where the composited video is written. With several variants, the variant
    # index is inserted before the suffix (<stem>_variant00.mp4, _variant01, ...).
    output_path: Path | None = None

    # --- Tree mode (cluster: one job per fly x variant): give both of these. ---
    # Root of the (pre-strided) simulation tree; every subsegment under it holding
    # a render video is composited. Loads each variant's 6 generators ONCE and
    # reuses them across all subsegments (no per-clip reload).
    simulations_basedir: Path | None = None
    # Mirror root for the outputs (per-subsegment structure is preserved).
    output_basedir: Path | None = None
    # Restrict to subsegments whose top-level trial dir matches (shard by fly),
    # e.g. "BO_Gal4_fly1_*".
    simulation_name_glob: str = "*"
    # Output video filename written inside each subsegment's mirror dir; the
    # variant index is inserted before the suffix when there are several variants.
    output_video_filename: str = "translated_bodypart.mp4"
    # Skip a subsegment whose output already exists (resumable; just resubmit).
    skip_existing: bool = True

    # Composite only this variant index (for parallelizing across jobs); None = all.
    variant_index: int | None = None

    # Grayscale render video filename (the generator input).
    render_filename: str = "processed_nmf_sim_render_grayscale.mp4"
    # Simulation h5 holding the LOSSLESS integer segmentation labels (the routing
    # source: postprocessed/segmentation_labels, frame-aligned to the render). Read
    # directly instead of inverting the lossy segment-id video, which is the same
    # source the bodyseg training loader uses, so the masks carry no compression
    # noise.
    labels_h5_filename: str = "processed_simulation_data.h5"

    # Cross-model boundary feather (Gaussian sigma, px).
    feather_px: float = 12.0
    # Non-leg priority. Each body part's region is the convex hull of its mask,
    # dilated by body_dilation_px; the overlapping regions are painted central-first
    # (thorax > abdomen > head > wings): a leg within a part's region becomes that
    # part, a leg outside every region stays a leg, and the wing-root triangles go to
    # thorax/abdomen (wings least central). Set body_priority=False for pure routing.
    body_priority: bool = True
    body_dilation_px: float = 3.0
    # Wider dilation (px) for the thin head segments in thin_segment_suffixes
    # (pedicel / arista); excluded from the head hull and given their own region.
    thin_segment_dilation_px: float = 10.0
    # Segment-name suffixes that get the wider thin-segment margin (routed to their
    # owning model; pedicel / arista -> head).
    thin_segment_suffixes: tuple[str, ...] = ("_pedicel", "_arista")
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


def _read_segmentation_labels(h5_path: Path, num_frames: int) -> np.ndarray:
    """Read the lossless ``(num_frames, H, W)`` integer label maps from the h5.

    The labels live at ``postprocessed/segmentation_labels``, frame-aligned to the
    render; this is the exact source the bodyseg training loader
    (``pose/data/synthetic/sim_data_seq.py``) reads, so no lossy segment-id-video
    inversion is involved.
    """
    with h5py.File(h5_path, "r") as handle:
        dataset = handle["postprocessed"]["segmentation_labels"]
        return np.asarray(dataset[:num_frames]).astype(np.int32)


def _normalize_variants(models_json_path: Path) -> list[dict[str, str]]:
    """Read the checkpoints JSON into index-aligned variant combinations.

    Each entry of the returned list maps every ``MODEL_ORDER`` key to one
    checkpoint path. A part mapping to a single path yields one variant; parts
    mapping to lists are combined index-aligned (variant k uses each part's k-th
    checkpoint). Lists of differing length are truncated to the shortest.
    """
    with open(models_json_path) as handle:
        raw = json.load(handle)

    missing = [model for model in MODEL_ORDER if model not in raw]
    if missing:
        raise ValueError(
            f"model_checkpoints_json is missing models {missing}; it must map "
            f"every key in {MODEL_ORDER}."
        )

    paths_by_model: dict[str, list[str]] = {}
    for model in MODEL_ORDER:
        value = raw[model]
        if isinstance(value, str):
            paths_by_model[model] = [value]
        elif isinstance(value, list):
            paths: list[str] = []
            for item in value:
                if isinstance(item, str):
                    paths.append(item)
                elif isinstance(item, dict) and "checkpoint_path" in item:
                    paths.append(item["checkpoint_path"])
                else:
                    raise ValueError(
                        f"Unrecognized checkpoint entry for {model!r}: {item!r}"
                    )
            if not paths:
                raise ValueError(f"No checkpoints listed for model {model!r}.")
            paths_by_model[model] = paths
        else:
            raise ValueError(
                f"model {model!r} must map to a path string or a list, "
                f"got {type(value).__name__}."
            )

    counts = {model: len(paths_by_model[model]) for model in MODEL_ORDER}
    num_variants = min(counts.values())
    if len(set(counts.values())) > 1:
        logging.warning(
            "Parts have different numbers of checkpoints %s; using %d "
            "index-aligned combination(s).", counts, num_variants
        )
    return [
        {model: paths_by_model[model][k] for model in MODEL_ORDER}
        for k in range(num_variants)
    ]


def _variant_output_path(base: Path, index: int, total: int) -> Path:
    """``out.mp4`` for a single variant; ``out_variant0N.mp4`` when there are many."""
    if total <= 1:
        return base
    return base.with_name(f"{base.stem}_variant{index:02d}{base.suffix}")


def _write_video_atomically(
    output_path: Path, frames: list[np.ndarray], fps: float
) -> None:
    """Write to a hidden temporary file, then rename into place.

    A job killed mid-write (for example by the SLURM time limit) would otherwise
    leave a truncated video at ``output_path``, which ``skip_existing`` then treats
    as done on resubmission. The temporary name starts with ``.incomplete_`` so the
    extractor's ``translated_*.mp4`` glob never picks it up; the rename is atomic on
    one filesystem.
    """
    temporary_path = output_path.with_name(f".incomplete_{output_path.name}")
    write_frames_to_video(temporary_path, frames, fps=fps)
    temporary_path.replace(output_path)


def _load_pipelines(checkpoint_by_model: dict[str, str], device: str) -> dict:
    """Load one InferencePipeline per model key for a single variant."""
    pipelines: dict = {}
    for model in MODEL_ORDER:
        checkpoint_path = Path(checkpoint_by_model[model]).expanduser()
        params = parse_hyperparameters_from_checkpoint_path(checkpoint_path)
        params.setdefault("preprocess_opt", {})
        params["preprocess_opt"]["preprocess"] = ""
        pipelines[model] = get_inference_pipeline(
            checkpoint_path, params, device=device
        )
        print(f"  loaded {model}: {checkpoint_path}")
    return pipelines


def _composite_clip(
    pipelines: dict,
    simulation_dir: Path,
    config: Config,
    model_label_groups: dict,
    thin_segment_labels_by_model: dict | None,
) -> tuple[list[np.ndarray], float]:
    """Composite one subsegment with already-loaded pipelines. Memory-safe:
    reads only this clip's frames (pre-strided clips are tiny)."""
    render_frames, fps = read_frames_from_video(
        simulation_dir / config.render_filename
    )
    h5_path = simulation_dir / config.labels_h5_filename
    with h5py.File(h5_path, "r") as handle:
        n_label_frames = handle["postprocessed"]["segmentation_labels"].shape[0]
    num_frames = min(len(render_frames), n_label_frames)
    if len(render_frames) != n_label_frames:
        logging.warning(
            "Render has %d frames, h5 labels have %d; capping to %d.",
            len(render_frames), n_label_frames, num_frames,
        )
    label_maps = _read_segmentation_labels(h5_path, num_frames)
    tile_size = pipelines[MODEL_ORDER[0]].image_side_length
    stride = tile_size // 2
    # Reset the seam RNG per clip so seam phases are reproducible.
    rng = np.random.RandomState(config.seed) if config.randomize_seams else None
    output_frames: list[np.ndarray] = []
    for frame_index in trange(num_frames, leave=False):
        if rng is not None:
            y_phase = int(rng.randint(0, stride))
            x_phase = int(rng.randint(0, stride))
        else:
            y_phase = x_phase = 0
        output_frames.append(
            composite_bodypart_frame_tiled(
                pipelines_by_model=pipelines,
                frame=render_frames[frame_index],
                label_map=label_maps[frame_index],
                model_label_groups=model_label_groups,
                patch_batch_size=config.patch_batch_size,
                weight_type=config.weight_type,
                feather_px=config.feather_px,
                restrict_to_region=config.restrict_to_region,
                body_priority=config.body_priority,
                body_dilation_px=config.body_dilation_px,
                thin_segment_labels_by_model=thin_segment_labels_by_model,
                thin_segment_dilation_px=config.thin_segment_dilation_px,
                y_phase=y_phase,
                x_phase=x_phase,
            )
        )
    return output_frames, fps


def _discover_subsegments(
    basedir: Path, render_filename: str, name_glob: str
) -> list[Path]:
    """Subsegment dirs under ``basedir`` holding a render video, restricted to
    those whose top-level trial dir matches ``name_glob`` (shard by fly)."""
    dirs = []
    for render_path in sorted(basedir.rglob(render_filename)):
        subsegment_dir = render_path.parent
        top_level = subsegment_dir.relative_to(basedir).parts[0]
        if fnmatch.fnmatch(top_level, name_glob):
            dirs.append(subsegment_dir)
    return dirs


def main(config: Config) -> None:
    tree_mode = config.simulations_basedir is not None
    if tree_mode == (config.simulation_dir is not None):
        raise ValueError(
            "Give EITHER --simulation-dir/--output-path (single clip) OR "
            "--simulations-basedir/--output-basedir (tree), not both/neither."
        )
    if tree_mode and config.output_basedir is None:
        raise ValueError("--simulations-basedir requires --output-basedir.")
    if not tree_mode and config.output_path is None:
        raise ValueError("--simulation-dir requires --output-path.")

    variants = _normalize_variants(config.model_checkpoints_json)
    if config.variant_index is not None:
        if not 0 <= config.variant_index < len(variants):
            raise ValueError(
                f"variant_index {config.variant_index} out of range "
                f"(0..{len(variants) - 1})."
            )
        selected = [(config.variant_index, variants[config.variant_index])]
    else:
        selected = list(enumerate(variants))
    print(f"{len(variants)} variant combination(s); compositing {len(selected)}.")

    model_label_groups = resolve_model_label_groups(CANONICAL_SEGMENTATION_LABELS)
    if config.body_priority:
        thin_segment_labels = labels_by_model_for_suffixes(
            CANONICAL_SEGMENTATION_LABELS, config.thin_segment_suffixes
        )
        print(
            f"body priority on: dilation {config.body_dilation_px}px, "
            f"thin {config.thin_segment_suffixes} dilation "
            f"{config.thin_segment_dilation_px}px {thin_segment_labels}"
        )
    else:
        thin_segment_labels = None
        print("body priority off: pure per-pixel routing.")

    import torch  # local: keep routing importable without the GPU stack.

    if not tree_mode:
        for required in (config.render_filename, config.labels_h5_filename):
            if not (config.simulation_dir / required).is_file():
                raise FileNotFoundError(
                    f"Missing input: {config.simulation_dir / required}"
                )
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
        for variant_index, checkpoint_by_model in selected:
            print(f"=== variant {variant_index} ===")
            pipelines = _load_pipelines(checkpoint_by_model, config.device)
            frames, fps = _composite_clip(
                pipelines, config.simulation_dir, config, model_label_groups,
                thin_segment_labels,
            )
            out_path = _variant_output_path(
                config.output_path, variant_index, len(variants)
            )
            write_frames_to_video(out_path, frames, fps=fps)
            print(f"Wrote {len(frames)} frames to {out_path}")
            del pipelines, frames
            if config.device.startswith("cuda"):
                torch.cuda.empty_cache()
        return

    # Tree mode: load each variant's generators once, loop over all subsegments.
    subsegments = _discover_subsegments(
        config.simulations_basedir, config.render_filename,
        config.simulation_name_glob,
    )
    if not subsegments:
        raise SystemExit(
            f"No subsegments with {config.render_filename} under "
            f"{config.simulations_basedir} matching {config.simulation_name_glob!r}."
        )
    print(
        f"{len(subsegments)} subsegment(s) matching "
        f"{config.simulation_name_glob!r}."
    )
    for variant_index, checkpoint_by_model in selected:
        print(f"=== variant {variant_index} ({len(subsegments)} clips) ===")
        pipelines = _load_pipelines(checkpoint_by_model, config.device)
        for subsegment_dir in subsegments:
            relative = subsegment_dir.relative_to(config.simulations_basedir)
            out_path = _variant_output_path(
                config.output_basedir / relative / config.output_video_filename,
                variant_index, len(variants),
            )
            if config.skip_existing and out_path.is_file():
                print(f"  skip (exists): {out_path}")
                continue
            frames, fps = _composite_clip(
                pipelines, subsegment_dir, config, model_label_groups,
                thin_segment_labels,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _write_video_atomically(out_path, frames, fps)
            print(f"  wrote {len(frames)} frames -> {out_path}")
            del frames
        del pipelines
        if config.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Config))
