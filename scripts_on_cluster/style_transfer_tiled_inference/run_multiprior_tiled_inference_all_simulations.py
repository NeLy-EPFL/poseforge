"""Tiled multiprior style-transfer inference for the CUT checkpoint-quality sweep.

This is the multi-buffer sibling of ``run_tiled_inference_all_simulations.py``.
It exists to feed the "CUT model quality scoring" idea: translate the same few
simulation recordings with many checkpoints of several models, so a downstream
realism/content metric can rank checkpoints across training.

Two things set it apart from the single-image runner:

1. Multi-channel input. The ``20261125_multiprior_conditions`` campaign trained
   CUT generators that take a stacked geometric-prior input. For the ``allpriors``
   conditions the generator input is 15 channels
   ``[image, shading, depth, normals, segmentation]`` (3 per buffer); for the
   ``imageonly`` conditions it is the plain 3-channel grayscale render. The exact
   buffer set is read from the checkpoint's ``train_options.json``
   (``--domainA_buffers``), and the per-subsegment buffer videos are stacked in
   the same canonical order the ``MultipriorUnalignedDataset`` uses at train time.

2. A small, fixed, random set of recordings. Checkpoint-quality scoring only
   needs a handful of recordings, but they must be the *same* recordings for
   every checkpoint so the scores are comparable. ``--num-random-simulations``
   deterministically samples that many subsegments (seeded by
   ``--selection-seed``) from the sorted list of all eligible subsegments, so
   every job in the sweep independently selects the identical set.

The canonical buffer -> video-filename mapping below mirrors
``poseforge.style_transfer.scripts.extract_dataset_multiprior`` and the channel
order in ``cut.data.multiprior_unaligned_dataset`` (image slot first, then the
priors in a fixed canonical order). Keep the two in sync if either changes.
"""

import fnmatch
import json
import logging
import random
import sys
from pathlib import Path

import torch

from poseforge.style_transfer import (
    get_inference_pipeline,
    parse_hyperparameters_from_checkpoint_path,
)
from poseforge.style_transfer.tiled_inference import process_multiprior_simulation_tiled


# Primary image buffer key and the fixed canonical order of the geometric priors.
# Must match cut.data.multiprior_unaligned_dataset (image slot first, then priors
# in this exact order, independent of the order the user typed them).
PRIMARY_BUFFER_KEY = "image"
PRIOR_BUFFER_ORDER = ("shading", "depth", "normals", "segmentation")

# Buffer key -> rendered video filename inside each NMF subsegment directory.
# Mirrors DEFAULT_SIMULATION_BUFFER_VIDEOS in extract_dataset_multiprior.py.
BUFFER_VIDEO_FILENAMES: dict[str, str] = {
    PRIMARY_BUFFER_KEY: "processed_nmf_sim_render_grayscale.mp4",
    "shading": "processed_nmf_sim_render_shading.mp4",
    "depth": "processed_nmf_sim_depth.mp4",
    "normals": "processed_nmf_sim_normals.mp4",
    "segmentation": "processed_nmf_sim_segment_id.mp4",
}

# Each buffer is loaded as this many channels (3-channel RGB), so input_nc is a
# multiple of 3. Matches CHANNELS_PER_BUFFER in the multiprior dataset.
CHANNELS_PER_BUFFER = 3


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
    train_opt_path = checkpoint_path.parent.parent / "train_options.json"
    if not train_opt_path.is_file():
        raise FileNotFoundError(
            f"Could not find train_options.json at expected path: {train_opt_path}"
        )
    with open(train_opt_path, "r") as f:
        values = json.load(f)["values"]
    return values.get("domainA_buffers", PRIMARY_BUFFER_KEY)


def resolve_ordered_buffer_videos(domain_a_buffers: str) -> list[str]:
    """Return buffer video filenames in canonical generator-input channel order.

    ``domain_a_buffers`` is the comma-separated training string, e.g.
    ``"image"`` or ``"image,shading,depth,normals,segmentation"``. The returned
    order is always the image slot first, then each requested prior in the fixed
    canonical order, so the stacked channels line up with how the model was
    trained.
    """
    requested = {b.strip() for b in domain_a_buffers.split(",") if b.strip()}
    if not requested:
        raise ValueError("--domainA_buffers resolved to an empty buffer set.")

    allowed = {PRIMARY_BUFFER_KEY, *PRIOR_BUFFER_ORDER}
    unknown = requested - allowed
    if unknown:
        raise ValueError(
            f"Unknown domainA_buffers entries {sorted(unknown)}; allowed: "
            f"{sorted(allowed)}."
        )
    if PRIMARY_BUFFER_KEY not in requested:
        # The dataset supports a zero-filled image slot (priors-only training),
        # but none of the campaign conditions use it, and reproducing a zero slot
        # at inference would need extra plumbing. Fail loudly rather than silently
        # mis-stacking channels.
        raise NotImplementedError(
            "Priors-only models (no 'image' buffer) are not supported by this "
            f"runner; got domainA_buffers={domain_a_buffers!r}."
        )

    ordered_keys = [PRIMARY_BUFFER_KEY] + [
        key for key in PRIOR_BUFFER_ORDER if key in requested
    ]
    return [BUFFER_VIDEO_FILENAMES[key] for key in ordered_keys]


def find_eligible_simulation_paths(
    simulations_basedir: Path, buffer_filenames: list[str]
) -> list[Path]:
    """Find subsegment directories that contain every required buffer video.

    Returns a deterministically sorted list, which is what makes the seeded
    random selection reproducible across every job in the sweep.
    """
    eligible: list[Path] = []
    for sim_dir in simulations_basedir.rglob("subsegment_*"):
        if not sim_dir.is_dir():
            continue
        if all((sim_dir / filename).is_file() for filename in buffer_filenames):
            eligible.append(sim_dir)
    return sorted(set(eligible))


def select_random_simulations(
    eligible_simulation_paths: list[Path],
    num_random_simulations: int | None,
    selection_seed: int,
) -> list[Path]:
    """Deterministically sample a fixed set of subsegments.

    With a fixed ``selection_seed`` and the sorted eligible list, every job in
    the sweep selects the identical subset, so all checkpoints are scored on the
    same recordings. ``num_random_simulations=None`` keeps all of them.
    """
    if num_random_simulations is None or num_random_simulations >= len(
        eligible_simulation_paths
    ):
        return eligible_simulation_paths
    rng = random.Random(selection_seed)
    return sorted(rng.sample(eligible_simulation_paths, num_random_simulations))


def infer_output_video_filename_from_checkpoint(checkpoint_path: Path) -> str:
    """Match the naming convention translated_<model>_epoch<epoch>.mp4."""
    if checkpoint_path.suffix != ".pth":
        raise ValueError(
            f"checkpoint_path must point to a .pth file, got {checkpoint_path}"
        )
    stem = checkpoint_path.stem
    if not stem.endswith("_net_G"):
        raise ValueError(
            "checkpoint filename must end with '_net_G.pth' to infer epoch, "
            f"got {checkpoint_path.name}"
        )
    epoch_str = stem[: -len("_net_G")]
    if not epoch_str.isdigit():
        raise ValueError(
            "checkpoint epoch prefix must be an integer to infer output filename, "
            f"got {checkpoint_path.name}"
        )
    model_name = checkpoint_path.parent.name
    return f"translated_{model_name}_epoch{int(epoch_str)}.mp4"


def run_multiprior_tiled_inference_all_simulations(
    checkpoint_path: str,
    simulations_basedir: str,
    output_basedir: str,
    num_random_simulations: int | None = 3,
    simulation_name_glob: str | None = None,
    selection_seed: int = 42,
    output_video_filename: str | None = None,
    patch_batch_size: int = 1024,
    weight_type: str = "cosine",
    randomize_seams: bool = True,
    seed: int | None = None,
    device: str = "cuda",
    verbose: bool = False,
    no_override: bool = False,
    manifest_path: str | None = None,
) -> None:
    """Translate a fixed random set of simulations with one multiprior checkpoint.

    Args:
        checkpoint_path (str): Path to the ``<epoch>_net_G.pth`` generator
            checkpoint. Its ``train_options.json`` (two levels up) is read to
            determine the trained buffer set and architecture.
        simulations_basedir (str): Base directory of NMF simulation renderings,
            e.g. ``/work/upramdya/stimpfli/poseforge/data/nmf_rendering_aymanns2022``.
            Every subsegment nested under it that has all required buffer videos
            is eligible.
        output_basedir (str): Base directory for the translated videos. The
            per-subsegment structure under ``simulations_basedir`` is mirrored
            here, and the translated clip is named
            ``translated_<model>_epoch<epoch>.mp4`` so several checkpoints can
            coexist in the same output directory.
        num_random_simulations (int | None): Number of subsegments to sample
            (seeded). None processes every eligible subsegment. Default 3.
        simulation_name_glob (str | None): If set, only process subsegments whose
            top-level trial directory name (the first path component under
            ``simulations_basedir``, e.g. ``BO_Gal4_fly1_trial001``) matches this
            fnmatch glob, e.g. ``"BO_Gal4_fly[1-4]_*"`` to restrict the sweep to
            flies 1-4. None keeps every trial. Applied before the random
            selection, so ``num_random_simulations`` samples within the subset.
        selection_seed (int): Seed for the subsegment sampling. The SAME value
            must be used for every checkpoint in the sweep so the scored
            recordings are identical across checkpoints. Default 42.
        output_video_filename (str | None): Override the output filename. If
            None, it is inferred as ``translated_<model>_epoch<epoch>.mp4``.
        patch_batch_size (int): Number of tiles per generator forward pass.
            Must be positive; automatic detection is unavailable for the
            multi-channel path. Default 1024.
        weight_type (str): Tile blending weights ("uniform", "cosine",
            "gaussian", "pyramid"). Default "cosine".
        randomize_seams (bool): Randomize tile seam locations per frame.
        seed (int | None): Seed for seam randomization (not the subsegment
            selection). None means non-deterministic seams.
        device (str): "cuda" or "cpu".
        verbose (bool): Verbose logging.
        no_override (bool): Skip subsegments whose output already exists.
        manifest_path (str | None): If set, write the list of selected
            subsegments (one per line) to this path, for a record of exactly
            which recordings the sweep scored.
    """
    checkpoint_path = Path(checkpoint_path)
    simulations_basedir = Path(simulations_basedir)
    output_basedir = Path(output_basedir)

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)

    if device == "cuda":
        ensure_gpu_availability()

    # Resolve which buffer videos to stack, in canonical channel order.
    domain_a_buffers = read_domain_a_buffers_from_checkpoint(checkpoint_path)
    ordered_buffer_videos = resolve_ordered_buffer_videos(domain_a_buffers)
    input_nc = CHANNELS_PER_BUFFER * len(ordered_buffer_videos)
    print(
        f"Model buffers: {domain_a_buffers!r} -> input_nc={input_nc}; "
        f"stacking videos (in channel order): {ordered_buffer_videos}"
    )

    if output_video_filename is None:
        output_video_filename = infer_output_video_filename_from_checkpoint(
            checkpoint_path
        )

    # Index and deterministically select the subsegments to translate.
    eligible = find_eligible_simulation_paths(
        simulations_basedir, ordered_buffer_videos
    )
    print(
        f"Eligible subsegments (with all {len(ordered_buffer_videos)} buffer "
        f"videos) under {simulations_basedir}: {len(eligible)}"
    )
    if simulation_name_glob:
        eligible = [
            p
            for p in eligible
            if fnmatch.fnmatch(
                p.relative_to(simulations_basedir).parts[0], simulation_name_glob
            )
        ]
        print(
            f"Filtered by trial glob {simulation_name_glob!r}: "
            f"{len(eligible)} subsegments remain"
        )
    if len(eligible) == 0:
        print(
            "No eligible subsegments found. Check simulations_basedir and that "
            f"each subsegment contains: {ordered_buffer_videos}"
        )
        return

    selected = select_random_simulations(
        eligible, num_random_simulations, selection_seed
    )
    print(
        f"Selected {len(selected)} subsegment(s) (seed={selection_seed}) to "
        "translate with this checkpoint:"
    )
    for sim_path in selected:
        print(f"  {sim_path.relative_to(simulations_basedir)}")

    if manifest_path is not None:
        manifest_file = Path(manifest_path)
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(
            "\n".join(
                str(sim_path.relative_to(simulations_basedir)) for sim_path in selected
            )
            + "\n"
        )
        print(f"Wrote selection manifest to {manifest_file}")

    # Set up the inference pipeline with the correct (possibly >3) input_nc.
    print(f"Getting inference pipeline for model at {checkpoint_path}...")
    model_hparams = parse_hyperparameters_from_checkpoint_path(checkpoint_path)
    model_hparams["preprocess_opt"]["preprocess"] = ""  # tiling handles sizing
    model_hparams["input_nc"] = input_nc
    inference_pipeline = get_inference_pipeline(
        checkpoint_path, model_hparams, device=device
    )

    # Translate each selected subsegment.
    print(f"Processing {len(selected)} subsegment(s)...")
    for sim_path in selected:
        buffer_video_paths = [sim_path / filename for filename in ordered_buffer_videos]
        missing = [p for p in buffer_video_paths if not p.is_file()]
        if missing:
            logging.warning(
                f"Skipping {sim_path}: missing buffer video(s) "
                f"{[p.name for p in missing]}"
            )
            continue

        output_dir = Path(
            str(sim_path).replace(str(simulations_basedir), str(output_basedir))
        )
        assert output_basedir in output_dir.parents, (
            "Output directory is outside the specified output base directory"
        )
        output_path = output_dir / output_video_filename

        if no_override and output_path.is_file():
            logging.info(f"Output already exists, skipping: {output_path}")
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            process_multiprior_simulation_tiled(
                inference_pipeline=inference_pipeline,
                buffer_video_paths=buffer_video_paths,
                output_video_path=output_path,
                weight_type=weight_type,
                patch_batch_size=patch_batch_size,
                randomize_seams=randomize_seams,
                seed=seed,
                progress_bar=False,
                clear_memory_cache_after=True,
                no_override=no_override,
            )
        except Exception as exc:
            logging.error(f"Failed to process {sim_path}: {exc}")
            continue

    print(f"Finished processing {len(selected)} subsegment(s).")


if __name__ == "__main__":
    import tyro

    tyro.cli(run_multiprior_tiled_inference_all_simulations)
