"""Preview the live dust / wall training augmentation on real atomic batches.

Builds the exact dataset the training loaders use (``AtomicBatchDataset``) over a
directory of pre-extracted atomic batches -- once clean and once with dust
augmentation enabled -- and writes a side-by-side montage (clean | dusted |
difference) so the augmentation can be eyeballed before launching a full run.

Because it reuses ``AtomicBatchDataset`` with the same ``DustAugmentationConfig``
threaded through training, what the montage shows is exactly what the training
loader produces. The clean and dusted datasets read the *same* atomic-batch
videos, so for a given frame the only difference is the composited dust/walls;
the "difference" column isolates precisely what the augmentation added.

Run it on the cluster (where the atomic batches and the dust/wall libraries live),
in the same conda environment as training:

    python scripts_on_cluster/add_dust/preview_dust_augmentation.py \
        --data-dir /work/.../atomic_batches_912/BO_Gal4_fly1_trial001 \
        --dust-library-path    /work/.../dust/dust_library.npz \
        --dust-statistics-path /work/.../dust/dust_statistics.json \
        --wall-library-path    /work/.../dust/wall_library.npz \
        --wall-statistics-path /work/.../dust/wall_statistics.json \
        --output-path dust_preview.png

Omit the wall paths to preview dust only. By default every previewed frame is
forced to receive dust (and a wall, if a wall library is given) so the effect is
always visible; pass --no-force-artifacts to instead sample at the measured
natural presence rates (then some frames may show nothing, as in real data).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write a PNG, never open a window
import matplotlib.pyplot as plt
import numpy as np

from poseforge.dust.augmentation import DustAugmentationConfig
from poseforge.dust.config import DustCompositingConfig, WallCompositingConfig
from poseforge.pose.data.synthetic import AtomicBatchDataset


def preview_dust_augmentation(
    data_dir: str,
    dust_library_path: str,
    output_path: str = "dust_preview.png",
    dust_statistics_path: str | None = None,
    wall_library_path: str | None = None,
    wall_statistics_path: str | None = None,
    input_image_size: tuple[int, int] = (912, 912),
    atomic_batch_n_samples: int = 32,
    atomic_batch_n_variants: int = 2,
    n_preview_frames: int = 6,
    atomic_batch_index: int = 0,
    variant_index: int = 0,
    force_artifacts: bool = True,
    seed: int = 0,
) -> None:
    """Render a clean-vs-dusted montage from one atomic batch.

    Args:
        data_dir: A directory of pre-extracted atomic batches (one trial dir,
            e.g. ``.../atomic_batches_912/BO_Gal4_fly1_trial001``).
        dust_library_path: ``dust_library.npz`` from ``extract_dust``.
        output_path: Where to write the preview PNG.
        dust_statistics_path: ``dust_statistics.json`` driving dust presence /
            amount. Recommended so the preview matches the measured distribution.
        wall_library_path: Optional ``wall_library.npz`` from ``extract_walls``.
        wall_statistics_path: Optional ``wall_statistics.json``.
        input_image_size: (height, width) of the atomic-batch frames.
        atomic_batch_n_samples: Frames per atomic batch (match extraction).
        atomic_batch_n_variants: Variants per atomic batch (match extraction).
        n_preview_frames: How many frames to show in the montage.
        atomic_batch_index: Which atomic batch (dataset item) to visualize.
        variant_index: Which style-transfer variant to visualize.
        force_artifacts: When True, force every previewed frame to receive dust
            (and a wall, if given) so the effect is always visible. When False,
            sample at the measured natural presence rates.
        seed: Base seed recorded in the config (randomness is still fresh).
    """
    data_path = Path(data_dir)

    # Force presence to 1.0 for the preview so every frame visibly shows the
    # artifact; otherwise honor the measured rates from the statistics files.
    compositing_config = DustCompositingConfig(
        dust_probability=1.0 if force_artifacts else None
    )
    wall_compositing_config = WallCompositingConfig(
        wall_probability=1.0 if force_artifacts else None
    )
    dust_config = DustAugmentationConfig(
        enabled=True,
        dust_library_path=dust_library_path,
        dust_statistics_path=dust_statistics_path,
        wall_library_path=wall_library_path,
        wall_statistics_path=wall_statistics_path,
        seed=seed,
        compositing_config=compositing_config,
        wall_compositing_config=wall_compositing_config,
    )

    # Same dataset the training loaders build -- once clean, once dusted -- over
    # the same atomic batches, so a given frame differs only by the augmentation.
    common_kwargs = dict(
        data_dirs=[data_path],
        n_variants=atomic_batch_n_variants,
        image_size=input_image_size,
        n_channels=3,
        n_samples=atomic_batch_n_samples,
    )
    clean_dataset = AtomicBatchDataset(**common_kwargs, dust_augmentation_config=None)
    dusty_dataset = AtomicBatchDataset(
        **common_kwargs, dust_augmentation_config=dust_config
    )

    n_atomic_batches = len(clean_dataset)
    if n_atomic_batches == 0:
        raise RuntimeError(
            f"No atomic batches found under {data_path}. Point --data-dir at a "
            "trial directory containing atomicbatch*_frames.mp4 / *_labels.h5."
        )
    if not 0 <= atomic_batch_index < n_atomic_batches:
        raise ValueError(
            f"--atomic-batch-index {atomic_batch_index} out of range "
            f"(found {n_atomic_batches} atomic batches)."
        )

    print(
        f"Loaded {len(dusty_dataset.dust_augmentor.dust_primitives)} dust "
        f"primitives and {len(dusty_dataset.dust_augmentor.walls)} wall "
        f"primitives from the libraries."
    )

    # (n_variants, n_frames, C, H, W) uint8
    clean_frames, _ = clean_dataset[atomic_batch_index]
    dusty_frames, _ = dusty_dataset[atomic_batch_index]

    n_frames_available = clean_frames.shape[1]
    n_show = min(n_preview_frames, n_frames_available)
    frame_indices = np.linspace(0, n_frames_available - 1, n_show).astype(int)

    clean_np = clean_frames[variant_index].numpy()  # (n_frames, C, H, W)
    dusty_np = dusty_frames[variant_index].numpy()

    fig, axes = plt.subplots(n_show, 3, figsize=(9, 3 * n_show))
    if n_show == 1:
        axes = axes[None, :]
    column_titles = ["clean", "dusted", "difference (dusted - clean)"]
    for row, frame_index in enumerate(frame_indices):
        clean_gray = clean_np[frame_index, 0].astype(np.int16)
        dusty_gray = dusty_np[frame_index, 0].astype(np.int16)
        difference = np.clip(dusty_gray - clean_gray, 0, 255)

        axes[row, 0].imshow(clean_gray, cmap="gray", vmin=0, vmax=255)
        axes[row, 1].imshow(dusty_gray, cmap="gray", vmin=0, vmax=255)
        axes[row, 2].imshow(difference, cmap="magma", vmin=0, vmax=255)
        for column in range(3):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            if row == 0:
                axes[row, column].set_title(column_titles[column])
        axes[row, 0].set_ylabel(f"frame {frame_index}", fontsize=9)

    presence_note = (
        "forced on every frame" if force_artifacts else "at measured presence rates"
    )
    fig.suptitle(
        f"Dust / wall augmentation preview ({presence_note}) -- "
        f"{data_path.name}, atomic batch {atomic_batch_index}, "
        f"variant {variant_index}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    plt.close(fig)
    print(f"Wrote preview montage to {output.resolve()}")


if __name__ == "__main__":
    import tyro

    tyro.cli(
        preview_dust_augmentation,
        prog=f"python {Path(__file__).name}",
        description="Visualize the live dust/wall training augmentation.",
    )
