"""Build a CUT dataset whose real domain is a few hand-labelled frames of one fly.

The synthetic side is reused from an existing style-transfer dataset (symlinked, not
copied): ``trainA`` / ``testA`` images, their whole-fly masks, and the synthetic
keypoint annotations ``annotations/trainA_bodyparts.npz`` that
``--keypoint_matched_crop`` reads. The real side is written fresh from the
reference frames and their keypoint labels:

    <output>/trainB/<frame>.png              the reference frames (RGB, full range)
    <output>/testB/<frame>.png               the same frames (validation preview only)
    <output>/trainB_keypoint_labels.npz      labels for exactly those frames
    <output>/build_manifest.json             where everything came from

Reference frames come from ``frames.npz`` (luma decoded losslessly from the aligned
behaviour video, limited "tv" range) and are expanded to full range
(``(Y - 16) * 255 / 219``), which is how the existing real-domain JPEGs are stored.
``--keep-frames`` restricts the real domain to a subset (e.g. the 1-frame arm).

Example
-------
    python -m poseforge.style_transfer.scripts.build_few_frame_reference_dataset \\
        --source-dataset-dir $WORK/$USER/poseforge/style_transfer_datasets/nmf/aymanns2022_multiprior_spotlight_dataset \\
        --reference-dir $WORK/$USER/poseforge/data/few_frame_style_reference/G251xCI80_refocus_young_fly000 \\
        --output-dir $WORK/$USER/poseforge/style_transfer_datasets/nmf/few_frame_reference_10frames
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from PIL import Image

# Synthetic-domain entries reused from the source dataset (symlinked).
SYNTHETIC_ENTRIES = ["trainA", "trainA_mask", "testA", "testA_mask", "annotations"]
SYNTHETIC_ANNOTATION = "annotations/trainA_bodyparts.npz"


@dataclass
class Config:
    """Command-line configuration."""

    # Existing style-transfer dataset providing the synthetic domain.
    source_dataset_dir: Path
    # Folder with frames.npz (reference frames) and keypoint_labels.npz (their labels).
    reference_dir: Path
    # Dataset to create. Must not exist yet.
    output_dir: Path
    # Optional subset of reference frame names to keep (without extension), e.g. one
    # frame for the single-frame arm. Default: all labelled frames.
    keep_frames: list[str] | None = None


def expand_limited_range(luma: np.ndarray) -> np.ndarray:
    """Limited-range (16-235) luma to full range (0-255), uint8."""
    expanded = (luma.astype(np.float32) - 16.0) * (255.0 / 219.0)
    return np.clip(np.round(expanded), 0, 255).astype(np.uint8)


def main(config: Config) -> None:
    source = config.source_dataset_dir.resolve()
    output = config.output_dir
    if output.exists():
        raise SystemExit(f"{output} already exists; choose a new --output-dir")
    for entry in SYNTHETIC_ENTRIES:
        if not (source / entry).exists():
            raise SystemExit(f"Missing synthetic entry {source / entry}")
    if not (source / SYNTHETIC_ANNOTATION).is_file():
        raise SystemExit(
            f"Missing {source / SYNTHETIC_ANNOTATION}: run extract_bodypart_annotations.py "
            f"on the source dataset first (--keypoint_matched_crop needs it)."
        )

    # Check the synthetic keypoints cover the synthetic images.
    annotation = np.load(source / SYNTHETIC_ANNOTATION)
    annotated = {os.path.basename(str(path)) for path in annotation["rel_paths"]}
    train_images = [name for name in os.listdir(source / "trainA") if not name.startswith(".")]
    covered = sum(name in annotated for name in train_images)
    print(f"Synthetic keypoints cover {covered}/{len(train_images)} trainA images")
    if covered < 0.9 * len(train_images):
        raise SystemExit("Less than 90% of trainA has synthetic keypoints: check the annotation file")

    frames = np.load(config.reference_dir / "frames.npz")
    labels = np.load(config.reference_dir / "keypoint_labels.npz")
    image_by_name = {str(name): image for name, image in zip(frames["frame_names"], frames["images"])}
    label_names = [os.path.splitext(str(name))[0] for name in labels["frame_names"]]
    keep = set(config.keep_frames) if config.keep_frames else set(label_names)
    unknown = keep - set(label_names)
    if unknown:
        raise SystemExit(f"--keep-frames not in the labels: {sorted(unknown)}")
    rows = [row for row, name in enumerate(label_names) if name in keep]
    missing_images = [label_names[row] for row in rows if label_names[row] not in image_by_name]
    if missing_images:
        raise SystemExit(f"Labelled frames missing from frames.npz: {missing_images}")

    output.mkdir(parents=True)
    for entry in SYNTHETIC_ENTRIES:
        (output / entry).symlink_to(source / entry)
    for split in ["trainB", "testB"]:
        (output / split).mkdir()
        for row in rows:
            name = label_names[row]
            rgb = np.repeat(expand_limited_range(image_by_name[name])[:, :, None], 3, axis=2)
            Image.fromarray(rgb).save(output / split / f"{name}.png")
    np.savez(
        output / "trainB_keypoint_labels.npz",
        frame_names=np.array([f"{label_names[row]}.png" for row in rows]),
        keypoint_names=labels["keypoint_names"],
        coordinates=labels["coordinates"][rows],
        visible=labels["visible"][rows],
    )
    manifest = {
        "source_dataset_dir": str(source),
        "reference_dir": str(config.reference_dir.resolve()),
        "real_frames": [label_names[row] for row in rows],
        "real_frame_conversion": "limited-range luma expanded to full range, written as RGB PNG",
        "synthetic_entries_symlinked": SYNTHETIC_ENTRIES,
    }
    (output / "build_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Built {output} with {len(rows)} real frame(s)")


if __name__ == "__main__":
    main(tyro.cli(Config))
