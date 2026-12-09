"""Lightweight style-transfer probe set for one trial (default BO_Gal4_fly5_trial001).

Purpose
-------
Generate a SMALL, diverse set of styled frames to tell apart a *variant* problem
(the style transfer itself breaks the pose model on some styles) from a *pose*
problem (a frame is hard or mislabelled regardless of style). We do NOT translate
every frame — we sample a handful of frames spread across the trial for POSE
diversity, and translate each with all selected checkpoints for VARIANT diversity.

What it does
------------
1. Samples `num_subsegments` subsegments evenly across the trial, and
   `frames_per_subsegment` frames evenly within each -> a small set of diverse
   poses (default 8 x 2 = 16 frames).
2. Translates every sampled frame with every checkpoint in
   `selected_style_transfer_models.json` (default 8 variants). Image-only and
   allpriors models go through the same tiled core (`stylize_frame_tiled_stacked`);
   the only difference is how many buffers get stacked, read from each checkpoint's
   train_options.json. The seam phase is drawn once per frame and reused across all
   models, so differences between variants come from the model, not the seams.
3. Writes, per sampled frame, the real grayscale frame, the N styled variants, and
   a labelled montage (real + all variants) for eyeballing; plus a top-level
   `manifest.json` recording every sample's source subsegment, h5 path and frame
   index, so ground-truth keypoints can be pulled later with the normal
   postprocessing pipeline (this script does not re-project them).

Run it on the cluster (GPU) via `run.run`, or directly:

    conda activate poseforge-flygymv2
    cd ~/poseforge
    python scripts_on_cluster/fly5_inference/generate_probe_set.py \
        --output-dir /work/.../fly5_inference_probe
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pvio.io import read_frames_from_video

from poseforge.style_transfer import (
    get_inference_pipeline,
    parse_hyperparameters_from_checkpoint_path,
)
from poseforge.style_transfer.tiled_inference import stylize_frame_tiled_stacked


# Buffer key -> rendered video filename inside each subsegment directory, and the
# fixed canonical channel order (image first, then priors). Mirrors
# run_multiprior_tiled_inference_all_simulations.py and the multiprior dataset.
PRIMARY_BUFFER_KEY = "image"
PRIOR_BUFFER_ORDER = ("shading", "depth", "normals", "segmentation")
BUFFER_VIDEO_FILENAMES: dict[str, str] = {
    "image": "processed_nmf_sim_render_grayscale.mp4",
    "shading": "processed_nmf_sim_render_shading.mp4",
    "depth": "processed_nmf_sim_depth.mp4",
    "normals": "processed_nmf_sim_normals.mp4",
    "segmentation": "processed_nmf_sim_segment_id.mp4",
}
CHANNELS_PER_BUFFER = 3
SIMULATION_DATA_FILENAME = "processed_simulation_data.h5"

# Default selection file (the 8 style variants, best-first). It lives in the parent
# tiled-inference directory (this module sits in its fly5_inference subfolder).
DEFAULT_SELECTION_JSON = (
    Path(__file__).resolve().parent.parent
    / "selected_style_transfer_models.json"
)


@dataclass(frozen=True)
class FrameSample:
    """One sampled frame: where it came from, for styling and later GT lookup."""

    subsegment_dir: Path
    frame_index: int

    @property
    def sample_id(self) -> str:
        # e.g. "segment_001__subsegment_000__f0005" — unique and sortable.
        parts = self.subsegment_dir.parts
        seg = parts[-2] if len(parts) >= 2 else "segment"
        sub = parts[-1]
        return f"{seg}__{sub}__f{self.frame_index:04d}"


def read_domain_a_buffers_from_checkpoint(checkpoint_path: Path) -> str:
    """Read the `--domainA_buffers` string the model was trained with.

    Falls back to image-only when the option is absent (older runs). The option
    lives in train_options.json two levels up from the checkpoint.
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
    """Buffer keys in canonical channel order (image first, then priors)."""
    requested = {b.strip() for b in domain_a_buffers.split(",") if b.strip()}
    allowed = {PRIMARY_BUFFER_KEY, *PRIOR_BUFFER_ORDER}
    unknown = requested - allowed
    if unknown:
        raise ValueError(f"Unknown domainA_buffers {sorted(unknown)}; allowed {sorted(allowed)}.")
    if PRIMARY_BUFFER_KEY not in requested:
        raise NotImplementedError(
            f"Priors-only models (no 'image') are not supported; got {domain_a_buffers!r}."
        )
    return [PRIMARY_BUFFER_KEY] + [k for k in PRIOR_BUFFER_ORDER if k in requested]


def evenly_spaced_indices(count: int, num_to_pick: int) -> list[int]:
    """`num_to_pick` indices spread evenly across range(count) (inclusive of ends)."""
    if count <= 0:
        return []
    num_to_pick = max(1, min(num_to_pick, count))
    if num_to_pick == 1:
        return [count // 2]
    return sorted({round(i * (count - 1) / (num_to_pick - 1)) for i in range(num_to_pick)})


def discover_subsegments(trial_dir: Path) -> list[Path]:
    """Sorted subsegment directories under a trial that hold the grayscale render."""
    subsegments = sorted(
        d
        for d in trial_dir.rglob("subsegment_*")
        if d.is_dir() and (d / BUFFER_VIDEO_FILENAMES[PRIMARY_BUFFER_KEY]).is_file()
    )
    if not subsegments:
        raise RuntimeError(
            f"No subsegments with {BUFFER_VIDEO_FILENAMES[PRIMARY_BUFFER_KEY]} under {trial_dir}"
        )
    return subsegments


def choose_frame_samples(
    trial_dir: Path, num_subsegments: int, frames_per_subsegment: int
) -> list[FrameSample]:
    """Pick a small, pose-diverse set: evenly spaced subsegments x frames within."""
    subsegments = discover_subsegments(trial_dir)
    chosen_subsegments = [subsegments[i] for i in evenly_spaced_indices(len(subsegments), num_subsegments)]

    samples: list[FrameSample] = []
    for subsegment_dir in chosen_subsegments:
        grayscale_video = subsegment_dir / BUFFER_VIDEO_FILENAMES[PRIMARY_BUFFER_KEY]
        frames, _ = read_frames_from_video(grayscale_video)
        for frame_index in evenly_spaced_indices(len(frames), frames_per_subsegment):
            samples.append(FrameSample(subsegment_dir, frame_index))
    return samples


def load_sample_buffers(
    samples: list[FrameSample],
) -> dict[tuple[Path, str], dict[int, np.ndarray]]:
    """Decode each needed buffer video once, keeping ONLY the sampled frames.

    Returns a cache mapping (subsegment_dir, buffer_key) -> {frame_index: (H, W, 3)}.
    Each buffer video is read once (the reader has no random access), but only the
    sampled frames are retained, so memory stays bounded by the small sample count
    rather than by whole decoded videos.
    """
    wanted_frames_by_subsegment: dict[Path, set[int]] = {}
    for sample in samples:
        wanted_frames_by_subsegment.setdefault(sample.subsegment_dir, set()).add(sample.frame_index)

    cache: dict[tuple[Path, str], dict[int, np.ndarray]] = {}
    for subsegment_dir, wanted_indices in wanted_frames_by_subsegment.items():
        for buffer_key, filename in BUFFER_VIDEO_FILENAMES.items():
            video_path = subsegment_dir / filename
            if not video_path.is_file():
                continue  # a model needing this buffer will fail loudly later
            frames, _ = read_frames_from_video(video_path)
            cache[(subsegment_dir, buffer_key)] = {
                index: np.asarray(frames[index]) for index in wanted_indices
            }
    return cache


def stack_frame_buffers(
    buffer_cache: dict[tuple[Path, str], dict[int, np.ndarray]],
    sample: FrameSample,
    ordered_buffer_keys: list[str],
) -> np.ndarray:
    """Channel-stack one sample's buffers in canonical order -> (H, W, 3*num_buffers)."""
    channels = []
    for buffer_key in ordered_buffer_keys:
        key = (sample.subsegment_dir, buffer_key)
        if key not in buffer_cache:
            raise FileNotFoundError(
                f"Model needs buffer '{buffer_key}' but it is missing for "
                f"{sample.subsegment_dir} ({BUFFER_VIDEO_FILENAMES[buffer_key]})."
            )
        channels.append(buffer_cache[key][sample.frame_index])
    return np.concatenate(channels, axis=-1).astype(np.uint8)


def build_pipeline(checkpoint_path: Path, input_nc: int, device: str):
    """Load an inference pipeline with the correct (possibly >3) input_nc."""
    hyperparameters = parse_hyperparameters_from_checkpoint_path(checkpoint_path)
    hyperparameters["preprocess_opt"]["preprocess"] = ""  # tiling handles sizing
    hyperparameters["input_nc"] = input_nc
    return get_inference_pipeline(checkpoint_path, hyperparameters, device=device)


def save_montage(
    montage_path: Path, real_frame: np.ndarray, styled: list[tuple[str, np.ndarray]]
) -> None:
    """Save a labelled grid: the real frame plus every styled variant."""
    panels = [("real", real_frame)] + styled
    n_cols = 3
    n_rows = (len(panels) + n_cols - 1) // n_cols
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for axis in axes:
        axis.axis("off")
    for axis, (label, image) in zip(axes, panels):
        axis.imshow(image)
        axis.set_title(label, fontsize=8)
    figure.tight_layout()
    figure.savefig(montage_path, dpi=110)
    plt.close(figure)


def generate_probe_set(
    output_dir: str,
    renders_basedir: str = "/work/upramdya/stimpfli/poseforge/data/nmf_rendering_aymanns2022",
    trial_name: str = "BO_Gal4_fly5_trial001",
    selection_json: str | None = None,
    num_subsegments: int = 8,
    frames_per_subsegment: int = 2,
    patch_batch_size: int = 256,
    weight_type: str = "cosine",
    seed: int = 0,
    device: str = "cuda",
    make_montages: bool = True,
) -> None:
    """Translate a small, pose-diverse frame set with every selected checkpoint.

    Args:
        output_dir: Where to write the probe set (one folder per sampled frame plus
            manifest.json).
        renders_basedir: Base directory of the NMF simulation renders.
        trial_name: Trial directory under `renders_basedir` to sample from.
        selection_json: Path to the checkpoint selection JSON. Defaults to the one
            next to the sibling tiled-inference scripts.
        num_subsegments: How many subsegments to sample, spread evenly across the
            trial (pose diversity).
        frames_per_subsegment: How many frames to sample within each chosen
            subsegment (spread evenly).
        patch_batch_size: Tiles per generator forward pass. H100 handles 256 at
            912px; lower it if a heavy allpriors model OOMs.
        weight_type: Tile blending ("cosine", "gaussian", "pyramid", "uniform").
        seed: Seed for the per-frame seam phase (shared across all models so only
            the model differs between variants).
        device: "cuda" or "cpu".
        make_montages: Also write a labelled real+variants grid per sampled frame.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available; tiled inference on CPU is impractical.")

    trial_dir = Path(renders_basedir) / trial_name
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    selection_path = Path(selection_json) if selection_json else DEFAULT_SELECTION_JSON
    models = sorted(json.load(open(selection_path))["models"], key=lambda m: int(m["rank"]))
    logging.info("Loaded %d checkpoints from %s", len(models), selection_path.name)

    # 1. Sample a small, pose-diverse frame set and decode its buffers once.
    samples = choose_frame_samples(trial_dir, num_subsegments, frames_per_subsegment)
    logging.info(
        "Sampled %d frames (%d subsegments x %d frames) from %s",
        len(samples), num_subsegments, frames_per_subsegment, trial_name,
    )
    buffer_cache = load_sample_buffers(samples)

    # Per-frame seam phase, drawn once and reused for every model so variant
    # differences are the model's, not the seams'.
    random_state = np.random.RandomState(seed)
    # tile stride (= image_side_length // 2) is known after the first pipeline is
    # built; defer phase drawing until then.
    sample_phases: dict[str, tuple[int, int]] | None = None

    # 2. Translate every sample with every checkpoint. Styled frames per sample are
    #    collected for the montage.
    styled_by_sample: dict[str, list[tuple[str, np.ndarray]]] = {s.sample_id: [] for s in samples}
    model_table = []

    for model in models:
        rank, run, epoch = int(model["rank"]), model["run"], int(model["epoch"])
        condition, checkpoint_path = model["condition"], Path(model["checkpoint_path"])
        variant_name = f"rank{rank:02d}_{run}_epoch{epoch}"

        ordered_keys = resolve_ordered_buffer_keys(
            read_domain_a_buffers_from_checkpoint(checkpoint_path)
        )
        input_nc = CHANNELS_PER_BUFFER * len(ordered_keys)
        logging.info("Variant %s (%s): buffers=%s input_nc=%d", variant_name, condition, ordered_keys, input_nc)
        pipeline = build_pipeline(checkpoint_path, input_nc, device)
        model_table.append(
            {"rank": rank, "run": run, "epoch": epoch, "condition": condition,
             "variant_name": variant_name, "buffers": ordered_keys}
        )

        if sample_phases is None:
            stride = pipeline.image_side_length // 2
            sample_phases = {
                s.sample_id: (int(random_state.randint(0, stride)), int(random_state.randint(0, stride)))
                for s in samples
            }

        for sample in samples:
            stacked = stack_frame_buffers(buffer_cache, sample, ordered_keys)
            y_phase, x_phase = sample_phases[sample.sample_id]
            styled = stylize_frame_tiled_stacked(
                inference_pipeline=pipeline,
                stacked_frame=stacked,
                patch_batch_size=patch_batch_size,
                weight_type=weight_type,
                y_phase=y_phase,
                x_phase=x_phase,
            )
            sample_dir = output_root / sample.sample_id
            sample_dir.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(sample_dir / f"{variant_name}.png", styled)
            styled_by_sample[sample.sample_id].append((f"r{rank:02d}", styled))

        del pipeline
        if device == "cuda":
            torch.cuda.empty_cache()

    # 3. Save the real frame + montage per sample, and the manifest.
    manifest_samples = []
    for sample in samples:
        sample_dir = output_root / sample.sample_id
        real_frame = buffer_cache[(sample.subsegment_dir, PRIMARY_BUFFER_KEY)][sample.frame_index]
        imageio.imwrite(sample_dir / "real.png", real_frame)
        if make_montages:
            save_montage(sample_dir / "montage.png", real_frame, styled_by_sample[sample.sample_id])
        manifest_samples.append(
            {
                "sample_id": sample.sample_id,
                "subsegment_dir": str(sample.subsegment_dir),
                "simulation_data_h5": str(sample.subsegment_dir / SIMULATION_DATA_FILENAME),
                "frame_index": sample.frame_index,
            }
        )

    manifest = {
        "trial_name": trial_name,
        "renders_basedir": renders_basedir,
        "num_subsegments": num_subsegments,
        "frames_per_subsegment": frames_per_subsegment,
        "n_samples": len(samples),
        "seam_seed": seed,
        "weight_type": weight_type,
        "models": model_table,
        "samples": manifest_samples,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logging.info(
        "Done: %d frames x %d variants -> %s", len(samples), len(models), output_root
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(generate_probe_set)
