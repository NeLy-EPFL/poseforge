"""On-the-fly dust and wall augmentation for pose-estimation training.

The offline generator (``scripts_on_cluster/add_dust/add_dust_all_simulations.py``)
bakes dust and walls into a parallel video tree before pre-extraction. This module
provides the alternative the compositing engine was always meant to feed: applying
the exact same artifacts live, inside the atomic-batch data loader, so a single
set of clean atomic batches can be trained on with freshly randomized dust every
epoch -- no second pre-extraction pass and no duplicated data on disk.

Both paths call the same ``poseforge.dust.compositing.add_artifacts_to_frames``, so
live augmentation and baked-in augmentation are identical in behavior; only the
seeding differs (fresh randomness per load here, reproducible per video there).

The artifacts are label-preserving: dust and walls add brightness over the frame
(including over the fly) but never move a keypoint or change which body part a pixel
belongs to, so the keypoint positions and segmentation maps stay valid unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

# Only the (cv2-free) config and base class are imported at module load, so that
# importing DustAugmentationConfig -- which the pose-estimation training configs
# do unconditionally -- never pulls in cv2. The cv2-backed libraries and the
# compositing engine are imported lazily, inside the methods that need them, so
# they are loaded only when dust augmentation is actually built and run.
from poseforge.dust.config import (
    DustCompositingConfig,
    WallCompositingConfig,
)
from poseforge.util import SerializableDataClass

if TYPE_CHECKING:
    from poseforge.dust.statistics import DustStatistics, WallStatistics


@dataclass(frozen=True)
class DustAugmentationConfig(SerializableDataClass):
    """Configuration for live dust/wall compositing in the training data loader.

    Disabled by default so existing trainings are unaffected. Enable it and point
    the four paths at the libraries and statistics produced by
    ``scripts_on_cluster/add_dust/extract_dust.run`` and ``extract_walls.run``.

    Dust and walls are applied independently, each at its own measured presence
    probability (read from the statistics files). Omit the wall paths to add dust
    only. The nested compositing configs expose the same manual overrides as the
    offline generator (e.g. a fixed dust probability or layer count).
    """

    # Master switch. When False, no dust is applied and no library is loaded.
    enabled: bool = False
    # ``.npz`` dust library from ``extract_dust`` (sampled, transformed primitives).
    dust_library_path: str | None = None
    # ``dust_statistics.json`` driving the measured dust presence rate and the
    # per-frame primitive count / size distribution.
    dust_statistics_path: str | None = None
    # Optional ``.npz`` wall library from ``extract_walls``. Omit to skip walls.
    wall_library_path: str | None = None
    # ``wall_statistics.json`` driving the measured wall presence rate.
    wall_statistics_path: str | None = None
    # Base seed mixed into the per-worker random generator. Kept for provenance;
    # fresh randomness is still drawn every data-loader read so each epoch sees
    # different dust (see DustFrameAugmentor).
    seed: int = 0
    # Dust compositing parameters / manual overrides (layer count, jitter, the
    # dust_probability override, measured-vs-manual distribution, ...).
    compositing_config: DustCompositingConfig = field(
        default_factory=DustCompositingConfig
    )
    # Wall compositing parameters / manual overrides (intensity, blur, the
    # wall_probability override).
    wall_compositing_config: WallCompositingConfig = field(
        default_factory=WallCompositingConfig
    )


class DustFrameAugmentor:
    """Composite dust and walls onto grayscale training frames, in place-friendly form.

    Holds the loaded libraries and statistics so they are read once per process
    (and shared copy-on-write across forked data-loader workers). A fresh random
    seed is drawn from a per-worker generator on every call, so the same clean
    atomic batch gets different dust each time it is loaded -- exactly the
    augmentation variety wanted during training.
    """

    def __init__(
        self,
        dust_primitives: list,
        walls: list,
        dust_statistics: DustStatistics | None,
        wall_statistics: WallStatistics | None,
        compositing_config: DustCompositingConfig,
        wall_compositing_config: WallCompositingConfig,
        base_seed: int = 0,
    ):
        self.dust_primitives = dust_primitives
        self.walls = walls
        self.dust_statistics = dust_statistics
        self.wall_statistics = wall_statistics
        self.compositing_config = compositing_config
        self.wall_compositing_config = wall_compositing_config
        self.base_seed = base_seed
        # Created lazily on first use so that, after the DataLoader forks its
        # workers, each worker seeds its own generator from system entropy and
        # therefore draws an independent stream of per-call seeds.
        self._seed_generator: np.random.Generator | None = None

    @classmethod
    def from_config(cls, config: DustAugmentationConfig) -> "DustFrameAugmentor":
        """Build an augmentor by loading the libraries and statistics from disk."""
        from poseforge.dust.primitives import DustLibrary
        from poseforge.dust.statistics import DustStatistics, WallStatistics
        from poseforge.dust.walls import WallLibrary

        if config.dust_library_path is None:
            raise ValueError(
                "DustAugmentationConfig.enabled is True but no dust_library_path "
                "was provided. Point it at the dust_library.npz from extract_dust."
            )
        dust_primitives = DustLibrary.load(config.dust_library_path).primitives
        dust_statistics = (
            DustStatistics.load(config.dust_statistics_path)
            if config.dust_statistics_path is not None
            else None
        )

        walls: list = []
        wall_statistics = None
        if config.wall_library_path is not None:
            walls = WallLibrary.load(config.wall_library_path).walls
            if config.wall_statistics_path is not None:
                wall_statistics = WallStatistics.load(config.wall_statistics_path)

        return cls(
            dust_primitives=dust_primitives,
            walls=walls,
            dust_statistics=dust_statistics,
            wall_statistics=wall_statistics,
            compositing_config=config.compositing_config,
            wall_compositing_config=config.wall_compositing_config,
            base_seed=config.seed,
        )

    def __len__(self) -> int:
        return len(self.dust_primitives)

    def _next_call_seed(self) -> int:
        """Draw a fresh seed for one augmentation call (independent per worker)."""
        if self._seed_generator is None:
            # Entropy-seeded: distinct per worker and per run, so dust differs
            # across workers and across epochs. base_seed is kept only for the
            # saved config's provenance, not to make the stream reproducible.
            self._seed_generator = np.random.default_rng()
        return int(self._seed_generator.integers(2**31))

    def augment_grayscale_stack(self, frames_gray: np.ndarray) -> np.ndarray:
        """Return a dusted copy of a stack of grayscale frames.

        Args:
            frames_gray: ``(n_frames, height, width)`` uint8 grayscale frames.

        Returns:
            ``(n_frames, height, width)`` uint8 frames with dust (and, when a wall
            library was loaded, walls) composited additively over each frame, each
            artifact applied at its own measured presence probability.
        """
        from poseforge.dust.compositing import add_artifacts_to_frames

        if len(self.dust_primitives) == 0 and len(self.walls) == 0:
            return frames_gray
        frame_list = [frames_gray[i] for i in range(frames_gray.shape[0])]
        dusted = add_artifacts_to_frames(
            frame_list,
            self.dust_primitives,
            self.walls,
            self.compositing_config,
            self.wall_compositing_config,
            self.dust_statistics,
            self.wall_statistics,
            seed=self._next_call_seed(),
            video_key="live_augmentation",
        )
        return np.stack(dusted, axis=0)
