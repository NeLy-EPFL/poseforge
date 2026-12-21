"""Dataset for a small set of manually labeled real frames (few-shot real
supervision).

Reads a keypoint-label npz (``frame_names``, ``keypoint_names``,
``coordinates`` of shape (n, 32, 2) in image pixels, ``visible`` of shape
(n, 32) bool) plus the matching image files, and yields (frame, keypoint_pos) in
the same convention as the synthetic stream so the existing Pose2p5DLoss can
consume it directly. The real labels are 2D only, so:

  - depth is marked out-of-bounds for every keypoint (no depth supervision), and
  - occluded (not-visible) keypoints are marked out-of-bounds in x-y,

which the loss (``oob_treatment="mask"``) excludes per keypoint -- the net effect
is x-y supervision on the visible keypoints alone. Frames with no visible
keypoint at all are dropped. Keypoint columns are reordered by name to the
canonical NeuroMechFly order, raising if the npz's names do not match it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from poseforge.neuromechfly.constants import keypoint_segments_canonical

# A value safely outside any valid x-y (image pixels) or depth range, so the
# Pose2p5DLoss (oob_treatment="mask") excludes these entries per keypoint.
_OUT_OF_BOUNDS_SENTINEL = -1.0e6


class RealLabeledKeypointDataset(Dataset):
    """Manually labeled real frames + 2D keypoints, as (frame, keypoint_pos)."""

    def __init__(
        self,
        labels_npz_path: str | Path,
        images_dir: str | Path,
        input_image_size: tuple[int, int],
    ):
        archive = np.load(labels_npz_path, allow_pickle=True)
        npz_keypoint_names = [str(name) for name in archive["keypoint_names"]]
        canonical_names = list(keypoint_segments_canonical)
        missing = set(canonical_names) - set(npz_keypoint_names)
        if missing:
            raise ValueError(
                f"{labels_npz_path} is missing canonical keypoints {sorted(missing)}; "
                f"its keypoint_names are {npz_keypoint_names}. The labels must use "
                "the canonical NeuroMechFly keypoint set."
            )
        # Column permutation from the npz's order to the canonical order.
        reorder = [npz_keypoint_names.index(name) for name in canonical_names]

        coordinates = archive["coordinates"].astype(np.float32)[:, reorder, :]  # (n, 32, 2)
        visible = archive["visible"].astype(bool)[:, reorder]                   # (n, 32)
        frame_names = np.asarray([str(name) for name in archive["frame_names"]])

        # Keep only frames with at least one labeled (visible) keypoint.
        labeled = visible.any(axis=1)
        self.frame_names = frame_names[labeled]
        self.coordinates = coordinates[labeled]
        self.visible = visible[labeled]
        if len(self.frame_names) == 0:
            raise ValueError(f"No labeled (visible) frames in {labels_npz_path}.")

        self.images_dir = Path(images_dir)
        self.input_image_size = tuple(int(v) for v in input_image_size)  # (height, width)

    def __len__(self) -> int:
        return len(self.frame_names)

    def _resolve_image_path(self, name: str) -> Path:
        """Find the image file for a frame name, tolerating an extension
        mismatch between the npz (which may store e.g. ``.jpg``) and the files
        on disk (which may be e.g. ``.png``). The filename stem is authoritative.
        """
        direct = self.images_dir / name
        if direct.is_file():
            return direct
        stem = Path(name).stem
        for extension in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
            for candidate in (
                self.images_dir / f"{stem}{extension}",
                self.images_dir / f"{stem}{extension.upper()}",
            ):
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(
            f"No image file for frame '{name}' (stem '{stem}') in {self.images_dir}."
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = str(self.frame_names[index])
        image = Image.open(self._resolve_image_path(name)).convert("RGB")
        original_width, original_height = image.size
        target_height, target_width = self.input_image_size
        if (original_width, original_height) != (target_width, target_height):
            image = image.resize((target_width, target_height), Image.BILINEAR)
        frame = (
            torch.from_numpy(np.asarray(image, dtype=np.float32))
            .permute(2, 0, 1)
            .contiguous()
            / 255.0
        )

        coordinates = self.coordinates[index].copy()  # (32, 2), original image pixels
        coordinates[:, 0] *= target_width / original_width
        coordinates[:, 1] *= target_height / original_height
        visible = self.visible[index]  # (32,)

        n_keypoints = coordinates.shape[0]
        # Start every entry out-of-bounds; fill x-y only for visible keypoints.
        # The depth column (index 2) is left out-of-bounds for all keypoints.
        keypoint_pos = np.full((n_keypoints, 3), _OUT_OF_BOUNDS_SENTINEL, dtype=np.float32)
        keypoint_pos[visible, :2] = coordinates[visible]
        return frame, torch.from_numpy(keypoint_pos)
