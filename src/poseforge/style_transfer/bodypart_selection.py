"""Model-selection building blocks for the per-body-part style-transfer models.

The E3 campaign trains six specialised CUT generators -- ``head``, ``thorax``,
``abdomen``, ``wings``, ``legs_femurtibia`` and ``legs_tibiatarsus`` -- each on
crops centered on its body part. This module provides the pieces needed to pick
the best checkpoint of each of those *partial* models, scoring every checkpoint
on the *same* small set of held-out crops of that part through one consistent
code path (the same spirit as the contrastive ``compute_variant_similarity
compare`` tool, adapted to partial models).

Two per-crop metrics are computed, both on the body-part crop the model was
trained to translate:

1. **Silhouette score (content preservation).** The stylized output is passed
   through the dark-field ``compute_fly_mask`` operator -- the exact operator
   that produces the domain-B silhouette masks -- to recover the fly silhouette,
   which is then compared (intersection-over-union and Dice) to the synthetic
   ground-truth silhouette of the crop. A high score means the stylization kept
   the fly where it belongs and produced a clean dark background; a low score
   means it erased the animal or hallucinated texture into the background.

2. **Kernel Inception Distance (realism / style match).** Inception features of
   the stylized crops are compared to features of *real* domain-B crops taken at
   the same image location as the synthetic crop (the two domains are framed
   alike, so a same-location crop lands on the same body region on average).
   KID -- an unbiased polynomial-kernel maximum mean discrepancy -- is used
   rather than FID because it is far less biased at the small sample sizes used
   per checkpoint here.

The eval crops are reconstructed deterministically from the dataset using the
same crop-position helpers the training dataloader uses
(``compute_centroid_crop_pos`` / ``compute_joint_crop_pos`` /
``compute_mirrored_crop_pos`` in the CUT fork), with jitter and rotation turned
off, so the framing matches training while staying reproducible.
"""

from __future__ import annotations

import dataclasses
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from poseforge.dust.config import DustExtractionConfig
from poseforge.dust.primitives import compute_fly_mask


# Image file extensions searched for in the domain-A / domain-B image folders.
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")

# Dark-field silhouette-extractor parameters for the per-body-part silhouette
# score, tuned on real domain-B data (full testB frames AND per-part crops of the
# aymanns2022 multiprior spotlight dataset) on 2026-12-09. Threshold is
# clip(median + offset, min, max). This is a slightly more inclusive clamp band
# than the stock default ([25, 45]): it fully fills the dim abdomen and the
# leg / wing tips on tight crops (which the per-part leg and wing models care
# about) while the (near-black) background and dust specks are still dropped by
# the single-largest-component step. A higher band punched holes in dim fly
# regions and a smaller close kernel left boundary speckle, so both were rejected.
TUNED_SILHOUETTE_DUST_PARAMS: dict[str, int] = {
    "foreground_threshold_offset": 18,
    "foreground_threshold_min": 15,
    "foreground_threshold_max": 35,
    "fly_close_kernel_size": 9,
}

# Joint name -> the child leg segment whose PROXIMAL endpoint is that joint. This
# mirrors ``UnalignedDataset._JOINT_CHILD_SUFFIX`` in the CUT fork exactly.
JOINT_CHILD_SUFFIX: dict[str, str] = {
    "femur_tibia": "tibia",
    "tibia_tarsus": "tarsus1",
}

# The six leg prefixes, in the fixed order used for the deterministic eval pick
# of a leg joint (training shuffles; selection iterates in this order and takes
# the first finite joint so the chosen crop is reproducible).
LEG_PREFIXES: tuple[str, ...] = ("lf", "lm", "lh", "rf", "rm", "rh")


@dataclass(frozen=True)
class PartModelSpec:
    """How to build evaluation crops for one per-body-part model.

    Attributes:
        part_key: The model's part key (e.g. ``"head"`` or
            ``"legs_tibiatarsus"``); also how the trained run directory is
            recognised (its name ends with this key).
        a_mask_dirname: The domain-A silhouette-mask directory used to frame the
            crop, relative to the dataset root but with the split prefix filled
            in at build time (for example ``"{split}A_head_mask"`` ->
            ``"testA_head_mask"``).
        joint_name: For the two leg-joint models, which leg joint the crop is
            centered on (``"femur_tibia"`` or ``"tibia_tarsus"``). ``None`` for
            the four centroid-centered models.
    """

    part_key: str
    a_mask_template: str
    joint_name: str | None = None


# The canonical six models. The four centroid models crop on their own part
# mask; the two leg-joint models crop on a leg joint but still read the whole
# legs mask as the A silhouette (matching exp_bodypart.run).
PART_MODEL_SPECS: dict[str, PartModelSpec] = {
    "head": PartModelSpec("head", "{split}A_head_mask"),
    "thorax": PartModelSpec("thorax", "{split}A_thorax_mask"),
    "abdomen": PartModelSpec("abdomen", "{split}A_abdomen_mask"),
    "wings": PartModelSpec("wings", "{split}A_wings_mask"),
    "legs_femurtibia": PartModelSpec(
        "legs_femurtibia", "{split}A_legs_mask", joint_name="femur_tibia"
    ),
    "legs_tibiatarsus": PartModelSpec(
        "legs_tibiatarsus", "{split}A_legs_mask", joint_name="tibia_tarsus"
    ),
}


@dataclass
class EvalCrop:
    """One evaluation sample for a per-body-part model.

    Attributes:
        stem: The domain-A image stem the crop was taken from.
        synthetic_crop: ``(crop_size, crop_size, 3)`` uint8 synthetic render
            crop -- the generator input.
        ground_truth_silhouette: ``(crop_size, crop_size)`` uint8 synthetic
            WHOLE-FLY foreground mask of the crop (0 or 255) -- the silhouette
            target (the dark-field extractor recovers the whole fly, so the GT is
            the whole-fly foreground, not just the centering part).
        real_reference_crop: ``(crop_size, crop_size, 3)`` uint8 real domain-B
            crop taken at the same image location -- the KID reference.
    """

    stem: str
    synthetic_crop: np.ndarray
    ground_truth_silhouette: np.ndarray
    real_reference_crop: np.ndarray


class LegJointLookup:
    """Deterministic leg-joint crop centers read from a bodyparts NPZ.

    Reproduces the lookup ``UnalignedDataset`` performs for ``--joint_crop``
    (same NPZ layout ``[N, K, 2, 2]`` with keys ``rel_paths`` / ``xy`` /
    ``segment_names``), but picks the leg deterministically -- the first leg, in
    ``LEG_PREFIXES`` order, whose proximal joint endpoint is finite -- instead of
    at random, so eval crops are reproducible.
    """

    def __init__(self, npz_path: Path, joint_name: str) -> None:
        if joint_name not in JOINT_CHILD_SUFFIX:
            raise ValueError(
                f"joint_name must be one of {sorted(JOINT_CHILD_SUFFIX)}, "
                f"got {joint_name!r}"
            )
        data = np.load(npz_path, allow_pickle=False)
        for key in ("rel_paths", "xy", "segment_names"):
            if key not in data:
                raise ValueError(f"Missing key {key!r} in bodyparts NPZ {npz_path}")

        self._xy = data["xy"].astype(np.float32, copy=False)  # [N, K, 2, 2]
        segment_names = [str(name) for name in data["segment_names"].tolist()]
        segment_to_column = {name: index for index, name in enumerate(segment_names)}

        suffix = JOINT_CHILD_SUFFIX[joint_name]
        self._leg_columns: dict[str, int] = {}
        for leg in LEG_PREFIXES:
            segment_name = f"{leg}_{suffix}"
            column = segment_to_column.get(segment_name)
            if column is not None:
                self._leg_columns[leg] = column
        if not self._leg_columns:
            raise ValueError(
                f"No leg segments matching joint {joint_name!r} found in "
                f"{npz_path}. Available segments: {segment_names}"
            )

        self._row_by_rel_path: dict[str, int] = {
            str(rel_path): row
            for row, rel_path in enumerate(data["rel_paths"].tolist())
        }

    def center_for(self, rel_path: str) -> tuple[float, float] | None:
        """Return the (x, y) joint center for an image, or None if unavailable."""
        row = self._row_by_rel_path.get(rel_path)
        if row is None:
            return None
        for leg in LEG_PREFIXES:
            column = self._leg_columns.get(leg)
            if column is None:
                continue
            point = self._xy[row, column, 0]  # proximal endpoint (x, y)
            if np.isfinite(point).all():
                return (float(point[0]), float(point[1]))
        return None


def _list_images(directory: Path) -> list[Path]:
    """Sorted list of image files in a directory (by the configured extensions)."""
    paths: list[Path] = []
    for extension in IMAGE_EXTENSIONS:
        paths.extend(directory.glob(f"*{extension}"))
    return sorted(paths)


def build_eval_crops(
    dataset_root: Path,
    split: str,
    part_key: str,
    num_crops: int,
    crop_size: int,
    seed: int = 0,
) -> list[EvalCrop]:
    """Build a deterministic set of evaluation crops for one part model.

    For each of ``num_crops`` synthetic frames (a seeded random subset of the
    split's domain-A images), the crop is framed exactly as in training: on the
    part-mask centroid, or -- for the leg-joint models -- on the leg joint, with
    jitter and rotation disabled. The same window is mirrored onto a seeded
    random real domain-B frame to produce the KID reference crop, and the
    synthetic foreground mask is cropped identically to give the silhouette
    target.

    Args:
        dataset_root: The style-transfer dataset root (holds ``<split>A/``,
            ``<split>B/``, the ``<split>A_<part>_mask/`` directories and, for the
            leg models, ``annotations/<split>A_bodyparts.npz``).
        split: ``"train"`` or ``"test"`` (held-out ``"test"`` for selection).
        part_key: One of :data:`PART_MODEL_SPECS`.
        num_crops: How many crops to build (the same set scores every checkpoint).
        crop_size: Crop side length in pixels (the model's input size, e.g. 256).
        seed: Seed for the frame subset and the real-B pairing.

    Returns:
        A list of :class:`EvalCrop`, one per usable frame (frames with no part
        foreground, or -- for leg models -- no finite joint and no mask
        foreground, are skipped).
    """
    # Local import so the metric math in this module stays importable without the
    # CUT fork (used only to reproduce the exact training crop geometry).
    from PIL import Image
    from cut.data.base_dataset import (
        compute_centroid_crop_pos,
        compute_joint_crop_pos,
        compute_mirrored_crop_pos,
    )

    if part_key not in PART_MODEL_SPECS:
        raise ValueError(
            f"Unknown part_key {part_key!r}; expected one of "
            f"{sorted(PART_MODEL_SPECS)}"
        )
    spec = PART_MODEL_SPECS[part_key]

    image_dir = dataset_root / f"{split}A"
    # The part mask (or joint) only CENTERS the crop; the silhouette ground truth
    # is the WHOLE-FLY foreground mask, because the dark-field extractor recovers
    # the whole fly in the crop, not just the part.
    mask_dir = dataset_root / spec.a_mask_template.format(split=split)
    foreground_mask_dir = dataset_root / f"{split}A_mask"
    domain_b_dir = dataset_root / f"{split}B"
    for required in (image_dir, mask_dir, domain_b_dir):
        if not required.is_dir():
            raise FileNotFoundError(f"Required directory does not exist: {required}")
    has_foreground_mask = foreground_mask_dir.is_dir()
    if not has_foreground_mask:
        logging.warning(
            "No whole-fly mask dir %s; using the part mask as the silhouette "
            "ground truth (less accurate -- the extractor recovers the whole fly).",
            foreground_mask_dir,
        )

    joint_lookup: LegJointLookup | None = None
    if spec.joint_name is not None:
        npz_path = dataset_root / "annotations" / f"{split}A_bodyparts.npz"
        if npz_path.is_file():
            joint_lookup = LegJointLookup(npz_path, spec.joint_name)
        else:
            # Without the joint NPZ every leg crop falls back to the legs-mask
            # centroid (the same fallback training uses for a frame with no finite
            # joint). Fine for dark-field calibration; real selection on the
            # cluster should ship the NPZ so the crops are joint-centered.
            logging.warning(
                "Leg model %r has no joint NPZ at %s; centering leg crops on the "
                "legs-mask centroid instead.",
                part_key,
                npz_path,
            )

    image_paths = _list_images(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No domain-A images in {image_dir}")
    domain_b_paths = _list_images(domain_b_dir)
    if not domain_b_paths:
        raise FileNotFoundError(f"No domain-B images in {domain_b_dir}")

    # Deterministic subset of A frames and deterministic B pairing.
    subset_rng = random.Random(seed)
    sampled_image_paths = list(image_paths)
    subset_rng.shuffle(sampled_image_paths)
    pairing_rng = random.Random(seed + 1)

    half = crop_size // 2
    crops: list[EvalCrop] = []
    for image_path in sampled_image_paths:
        if len(crops) >= num_crops:
            break
        stem = image_path.stem
        mask_path = mask_dir / f"{stem}.png"
        if not mask_path.is_file():
            continue

        synthetic_image = Image.open(image_path).convert("RGB")
        mask_image = Image.open(mask_path).convert("L")

        crop_position: tuple[int, int] | None = None
        if spec.joint_name is not None and joint_lookup is not None:
            rel_path = f"{split}A/{image_path.name}"
            joint_center = joint_lookup.center_for(rel_path)
            if joint_center is not None:
                crop_position = compute_joint_crop_pos(
                    joint_center, synthetic_image.size, crop_size, jitter=0
                )
        if crop_position is None:
            # Centroid of the part mask (also the leg-model fallback, matching
            # training behaviour when a frame has no finite joint).
            if np.asarray(mask_image, dtype=np.uint8).max() == 0:
                continue
            crop_position = compute_centroid_crop_pos(mask_image, crop_size, jitter=0)

        crop_box = (
            crop_position[0],
            crop_position[1],
            crop_position[0] + crop_size,
            crop_position[1] + crop_size,
        )
        synthetic_crop = np.asarray(
            synthetic_image.crop(crop_box), dtype=np.uint8
        )
        # Ground-truth silhouette = whole-fly foreground in the crop (the extractor
        # recovers the whole fly), centered via the part mask / joint above.
        if has_foreground_mask:
            foreground_path = foreground_mask_dir / f"{stem}.png"
            if foreground_path.is_file():
                silhouette_source = Image.open(foreground_path).convert("L")
            else:
                silhouette_source = mask_image
        else:
            silhouette_source = mask_image
        ground_truth_silhouette = np.asarray(
            silhouette_source.crop(crop_box), dtype=np.uint8
        )
        ground_truth_silhouette = np.where(
            ground_truth_silhouette > 127, np.uint8(255), np.uint8(0)
        )

        # Mirror the exact A window onto a random real B frame.
        crop_center = (crop_position[0] + half, crop_position[1] + half)
        domain_b_path = domain_b_paths[pairing_rng.randrange(len(domain_b_paths))]
        domain_b_image = Image.open(domain_b_path).convert("RGB")
        b_position = compute_mirrored_crop_pos(
            crop_center, synthetic_image.size, domain_b_image.size, crop_size
        )
        b_box = (
            b_position[0],
            b_position[1],
            b_position[0] + crop_size,
            b_position[1] + crop_size,
        )
        real_reference_crop = np.asarray(
            domain_b_image.crop(b_box), dtype=np.uint8
        )

        if synthetic_crop.shape[:2] != (crop_size, crop_size):
            # Frame smaller than the crop along an axis; skip rather than pad.
            continue
        crops.append(
            EvalCrop(
                stem=stem,
                synthetic_crop=synthetic_crop,
                ground_truth_silhouette=ground_truth_silhouette,
                real_reference_crop=real_reference_crop,
            )
        )

    if len(crops) < num_crops:
        logging.warning(
            "Requested %d eval crops for %r but only built %d (frames lacking "
            "the part / joint were skipped).",
            num_crops,
            part_key,
            len(crops),
        )
    return crops


def _to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an (H, W) or (H, W, C) uint8 image to a 2D uint8 grayscale image."""
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3:
        # Rec. 601 luma; the grayscale renders already have equal channels, so
        # this is a no-op for them and correct for anything colored.
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        gray = image[..., :3].astype(np.float32) @ weights
        return gray.clip(0, 255).astype(np.uint8)
    raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}")


def recover_silhouette(
    stylized_image: np.ndarray,
    dust_config: DustExtractionConfig | None = None,
) -> np.ndarray:
    """Recover the fly silhouette from a stylized crop via the dark-field operator.

    Uses :func:`poseforge.dust.primitives.compute_fly_mask` -- the same operator
    that builds the real domain-B silhouette masks -- so the silhouette score is
    measured with the same notion of "fly vs background" used elsewhere. When
    ``dust_config`` is None the :data:`TUNED_SILHOUETTE_DUST_PARAMS` (validated on
    real domain-B frames and crops) are used. Returns a boolean mask (True = fly).
    """
    if dust_config is None:
        dust_config = default_bodypart_dust_config()
    gray = _to_grayscale_uint8(stylized_image)
    return compute_fly_mask(gray, dust_config)


def silhouette_scores(
    predicted_mask: np.ndarray, ground_truth_mask: np.ndarray
) -> dict[str, float]:
    """Intersection-over-union and Dice between two binary masks.

    Both inputs may be boolean or 0/255 uint8; they are binarized at > 0. When
    both masks are empty IoU and Dice are defined as 1.0 (perfect trivial
    agreement); when exactly one is empty they are 0.0.
    """
    predicted = np.asarray(predicted_mask) > 0
    ground_truth = np.asarray(ground_truth_mask) > 0
    intersection = float(np.logical_and(predicted, ground_truth).sum())
    predicted_area = float(predicted.sum())
    ground_truth_area = float(ground_truth.sum())
    union = predicted_area + ground_truth_area - intersection

    if union == 0.0:
        iou = 1.0
    else:
        iou = intersection / union
    denominator = predicted_area + ground_truth_area
    if denominator == 0.0:
        dice = 1.0
    else:
        dice = 2.0 * intersection / denominator
    return {"iou": iou, "dice": dice}


def make_dust_config(**overrides: object) -> DustExtractionConfig:
    """Build a :class:`DustExtractionConfig`, overriding only the given fields.

    Convenience for the calibration / selection scripts: pass only the dark-field
    parameters being tuned (``foreground_threshold_offset``,
    ``foreground_threshold_min``, ``foreground_threshold_max``,
    ``fly_close_kernel_size``) and the rest keep their defaults.
    """
    base = DustExtractionConfig()
    return dataclasses.replace(base, **overrides)  # type: ignore[arg-type]


def default_bodypart_dust_config() -> DustExtractionConfig:
    """The tuned dark-field config for the silhouette score.

    Returns a :class:`DustExtractionConfig` carrying
    :data:`TUNED_SILHOUETTE_DUST_PARAMS` (validated on real domain-B full frames
    and per-part crops). This is the default used by :func:`recover_silhouette`.
    """
    return make_dust_config(**TUNED_SILHOUETTE_DUST_PARAMS)


# --------------------------------------------------------------------------- #
# Kernel Inception Distance
# --------------------------------------------------------------------------- #


class InceptionFeatureExtractor:
    """Inception-v3 pool3 (2048-d) feature extractor for KID / FID.

    Weights are loaded from torchvision. On an offline cluster node torchvision
    must be able to find them: either have them cached under ``$TORCH_HOME`` or
    pass ``weights_path`` to a local ``inception_v3`` state dict.
    """

    def __init__(
        self,
        device: str = "cuda",
        weights_path: Path | None = None,
    ) -> None:
        import torch
        import torchvision

        self._torch = torch
        self.device = device

        if weights_path is not None:
            model = torchvision.models.inception_v3(
                weights=None, aux_logits=True, init_weights=False
            )
            state_dict = torch.load(str(weights_path), map_location="cpu")
            model.load_state_dict(state_dict)
        else:
            weights = torchvision.models.Inception_V3_Weights.IMAGENET1K_V1
            model = torchvision.models.inception_v3(weights=weights, aux_logits=True)

        # Replace the classifier with identity so forward returns pool3 features.
        model.fc = torch.nn.Identity()
        model.eval()
        self.model = model.to(device)

    def extract(self, images_uint8: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Return ``(N, 2048)`` features for ``(N, H, W, 3)`` uint8 images.

        Images are resized to 299x299 and normalized with the ImageNet statistics
        Inception expects.
        """
        import torch
        import torch.nn.functional as functional

        if images_uint8.ndim != 4 or images_uint8.shape[-1] != 3:
            raise ValueError(
                f"Expected (N, H, W, 3) uint8 images, got shape {images_uint8.shape}"
            )

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        features: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images_uint8), batch_size):
                batch = images_uint8[start : start + batch_size]
                tensor = (
                    torch.from_numpy(np.ascontiguousarray(batch))
                    .to(self.device)
                    .permute(0, 3, 1, 2)
                    .float()
                    .div_(255.0)
                )
                tensor = functional.interpolate(
                    tensor, size=(299, 299), mode="bilinear", align_corners=False
                )
                tensor = (tensor - mean) / std
                batch_features = self.model(tensor)
                features.append(batch_features.detach().cpu().numpy())
        return np.concatenate(features, axis=0)


def _polynomial_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cubic polynomial kernel ``(x . y / d + 1) ** 3`` used by KID."""
    dimension = x.shape[1]
    return (x @ y.T / dimension + 1.0) ** 3


def compute_kid(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    subset_size: int = 50,
    num_subsets: int = 100,
    seed: int = 0,
) -> dict[str, float]:
    """Kernel Inception Distance between two feature sets.

    KID is the squared maximum mean discrepancy under a cubic polynomial kernel,
    estimated unbiasedly over random subsets so it stays usable at small sample
    sizes. Returns the mean and standard deviation of the per-subset estimates
    (lower is better; 0 means the two feature distributions match).

    ``subset_size`` is clamped to the smaller feature set, and when there are too
    few samples for the unbiased estimator (< 2 after clamping) ``nan`` is
    returned rather than a misleading number.
    """
    rng = np.random.RandomState(seed)
    n_real = len(real_features)
    n_fake = len(fake_features)
    effective_subset = min(subset_size, n_real, n_fake)
    if effective_subset < 2:
        return {"kid_mean": float("nan"), "kid_std": float("nan")}

    estimates: list[float] = []
    for _ in range(num_subsets):
        real_subset = real_features[
            rng.choice(n_real, effective_subset, replace=False)
        ]
        fake_subset = fake_features[
            rng.choice(n_fake, effective_subset, replace=False)
        ]
        m = effective_subset

        kernel_real = _polynomial_kernel(real_subset, real_subset)
        kernel_fake = _polynomial_kernel(fake_subset, fake_subset)
        kernel_cross = _polynomial_kernel(real_subset, fake_subset)

        # Unbiased MMD^2: drop the diagonal self-similarity terms.
        sum_real = (kernel_real.sum() - np.trace(kernel_real)) / (m * (m - 1))
        sum_fake = (kernel_fake.sum() - np.trace(kernel_fake)) / (m * (m - 1))
        sum_cross = kernel_cross.sum() * 2.0 / (m * m)
        estimates.append(float(sum_real + sum_fake - sum_cross))

    return {
        "kid_mean": float(np.mean(estimates)),
        "kid_std": float(np.std(estimates)),
    }
