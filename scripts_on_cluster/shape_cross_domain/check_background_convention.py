"""Sanity check: is the synthetic ``body_seg_maps`` background 0 or 255?

The shape descriptor takes the synthetic silhouette as ``body_seg_maps > 0``
(see shape_matching.py and extract_synthetic_descriptors.py). That is correct
only if the background label is 0 and the fly is labels >= 1. Some older atomic
batches were written with background == 255, in which case ``> 0`` selects the
WHOLE frame, the body-core opening eats everything, and every synthetic
descriptor collapses to a near-constant whole-frame blob -- a silently
degenerate bank with no pose signal.

Run this against the exact atomic-batch tree Stage A will read
(``atomic_batches_912_E3``) BEFORE trusting the bank. No poseforge import, so it
runs anywhere h5py + numpy are available (e.g. a login node).

    python scripts_on_cluster/shape_cross_domain/check_background_convention.py \
        --input-basedir /path/to/atomic_batches_912_E3

Or, with no file at all, the equivalent one-liner (fill in the path):

    python -c "import glob,h5py,numpy as np; b='/path/to/atomic_batches_912_E3'; \
hs=sorted(glob.glob(b+'/**/atomicbatch*_labels.h5',recursive=True))[:5]; \
import sys; sys.exit('no atomicbatch*_labels.h5 under '+b) if not hs else None; \
fr=[((h5py.File(p)['body_seg_maps'][0]>0).mean(), int(np.bincount(h5py.File(p)['body_seg_maps'][0].ravel()).argmax())) for p in hs]; \
[print('%-55s bg=%3d  >0_frac=%.3f'%(p.split('/')[-1],bg,f)) for p,(f,bg) in zip(hs,fr)]; \
m=float(np.mean([f for f,_ in fr])); bgs=sorted({bg for _,bg in fr}); \
print('VERDICT:', 'GOOD (bg=0, >0 selects only the fly)' if (m<0.4 and bgs==[0]) else 'BAD (>0 selects ~whole frame -> degenerate bank)')"
"""
from __future__ import annotations

import glob
from pathlib import Path

import h5py
import numpy as np


def check_background_convention(
    input_basedir: str,
    n_atomic_batches_to_sample: int = 8,
    n_frames_per_batch_to_sample: int = 3,
) -> None:
    """Report the ``body_seg_maps`` background label and ``> 0`` coverage.

    Args:
        input_basedir: directory searched recursively for ``atomicbatch*_labels.h5``.
        n_atomic_batches_to_sample: how many atomic batches to open.
        n_frames_per_batch_to_sample: how many frames to inspect per batch.
    """
    base = Path(input_basedir)
    h5_paths = sorted(base.rglob("atomicbatch*_labels.h5"))
    if not h5_paths:
        raise SystemExit(f"No atomicbatch*_labels.h5 found under {base}")

    sampled_paths = h5_paths[:: max(1, len(h5_paths) // n_atomic_batches_to_sample)]
    sampled_paths = sampled_paths[:n_atomic_batches_to_sample]

    foreground_fractions: list[float] = []
    background_labels: set[int] = set()
    print(f"Inspecting {len(sampled_paths)} of {len(h5_paths)} atomic batches under {base}\n")
    for h5_path in sampled_paths:
        with h5py.File(h5_path, "r") as h5_file:
            body_seg_maps = h5_file["body_seg_maps"]
            n_frames = body_seg_maps.shape[0]
            frame_indices = np.linspace(
                0, n_frames - 1, min(n_frames_per_batch_to_sample, n_frames), dtype=int
            )
            for frame_index in frame_indices:
                frame = body_seg_maps[int(frame_index)]
                values, counts = np.unique(frame, return_counts=True)
                background_label = int(values[counts.argmax()])
                foreground_fraction = float((frame > 0).mean())
                foreground_fractions.append(foreground_fraction)
                background_labels.add(background_label)
                print(
                    f"  {h5_path.name:55s} frame {int(frame_index):4d}  "
                    f"background_label={background_label:3d}  >0_fraction={foreground_fraction:.3f}"
                )

    mean_foreground_fraction = float(np.mean(foreground_fractions))
    is_good = mean_foreground_fraction < 0.4 and background_labels == {0}
    print("\n" + "-" * 70)
    print(f"mean >0 fraction: {mean_foreground_fraction:.3f}   background labels seen: {sorted(background_labels)}")
    if is_good:
        print(
            "VERDICT: GOOD -- background is 0 and 'body_seg_maps > 0' selects only the "
            "fly (~15-20% of the frame). The synthetic descriptor bank is sound."
        )
    else:
        print(
            "VERDICT: BAD -- 'body_seg_maps > 0' selects ~the whole frame "
            f"(mean {mean_foreground_fraction:.2f}). Background is not 0 "
            f"(saw {sorted(background_labels)}), so the body-core opening eats the whole "
            "frame and every synthetic descriptor is a degenerate whole-frame blob. "
            "Regenerate the atomic batches with background=0, OR change the synthetic "
            "silhouette to '(body_seg_maps > 0) & (body_seg_maps < 255)' and rebuild the bank."
        )


if __name__ == "__main__":
    import tyro

    tyro.cli(check_background_convention)
