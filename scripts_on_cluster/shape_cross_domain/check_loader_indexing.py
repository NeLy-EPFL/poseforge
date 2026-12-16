"""Closed-loop self-check of the shape-alignment data path (CPU, login-node safe).

The cross-domain alignment term is only correct if a chain of indices lines up
exactly across three artifacts produced at different times:

  Stage A  synthetic_descriptor_bank.npz   (row == global id)
           synthetic_global_id_lookup.json (atomic-batch rel path -> first id)
  Stage B  *_real_labels.h5                (shape_match_synthetic_index -> bank row)
  loader   AtomicBatchDataset              (global id = lookup[rel] + frame index)

A single off-by-one, a re-sorted file list, or an mp4/h5 frame-count mismatch
would silently make each real frame pull toward the WRONG synthetic feature, with
no error and only a slightly-worse run to show for it. This script verifies the
whole chain against recomputed ground truth, so "the indexing looks right"
becomes "the indexing is measured right". It does NOT need a GPU or the model --
it recomputes descriptors from the masks on disk and compares.

Checks:
  1. bank/lookup consistency  : rows contiguous per batch, lookup == first row.
  2. bank-row -> frame         : a sampled bank row's descriptor equals the
                                 descriptor recomputed from the frame it claims
                                 (proves row <-> (atomic batch, frame)).
  3. loader id formula         : the loader's sorted walk + arange reproduces the
                                 bank's (batch, frame) -> row mapping exactly;
                                 optional mp4-vs-h5 frame-count check.
  4. real match self-consistency: a sampled real frame's recomputed descriptor
                                 scored against the bank reproduces the stored
                                 top-1 index and similarity.
  5. coverage / ActiveFraction : fraction of real match targets that the training
                                 loader will actually encode (and thus keep live
                                 in the momentum bank). A low number means the
                                 alignment term is mostly inert.

Example:
    python scripts_on_cluster/shape_cross_domain/check_loader_indexing.py \
        --synthetic-bank-path .../synthetic_bank/synthetic_descriptor_bank.npz \
        --synthetic-global-id-lookup-path .../synthetic_bank/synthetic_global_id_lookup.json \
        --synthetic-atomic-base <E3 root used as Stage A --input-basedir> \
        --real-batches-dir .../real_atomic_batches \
        --train-atomic-base <atomic_base the training loader reads> \
        --train-n-samples 32
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import h5py
import numpy as np


# --- helpers shared by the checks (no poseforge import; descriptor_fn injected) ---

def _load_bank(bank_path: str):
    bank = np.load(bank_path, allow_pickle=True)
    return (
        bank["descriptors"],
        bank["atomic_batch_rel_paths"],
        bank["atomic_batch_row"].astype(np.int64),
        bank["frame_index"].astype(np.int64),
    )


def check_bank_lookup_consistency(
    atomic_batch_rel_paths: np.ndarray,
    atomic_batch_row: np.ndarray,
    frame_index: np.ndarray,
    lookup: dict[str, int],
) -> bool:
    """Rows contiguous per batch in frame order; lookup first-id matches."""
    n_descriptors = atomic_batch_row.shape[0]
    n_batches = len(atomic_batch_rel_paths)
    ok = True
    covered = np.zeros(n_descriptors, dtype=bool)
    for batch_index in range(n_batches):
        rows = np.where(atomic_batch_row == batch_index)[0]
        rel_path = str(atomic_batch_rel_paths[batch_index])
        if rows.size == 0:
            print(f"  [FAIL] batch {batch_index} ({rel_path}) has no descriptor rows")
            ok = False
            continue
        expected_rows = np.arange(rows[0], rows[0] + rows.size)
        if not np.array_equal(rows, expected_rows):
            print(f"  [FAIL] batch {batch_index} ({rel_path}) rows are not contiguous")
            ok = False
        if not np.array_equal(frame_index[rows], np.arange(rows.size)):
            print(f"  [FAIL] batch {batch_index} ({rel_path}) frame_index is not 0..n-1 in order")
            ok = False
        if rel_path not in lookup:
            print(f"  [FAIL] batch {batch_index} ({rel_path}) missing from global-id lookup")
            ok = False
        elif int(lookup[rel_path]) != int(rows[0]):
            print(
                f"  [FAIL] batch {batch_index} ({rel_path}) lookup first-id "
                f"{int(lookup[rel_path])} != first bank row {int(rows[0])}"
            )
            ok = False
        covered[rows] = True
    if not covered.all():
        print(f"  [FAIL] {int((~covered).sum())} bank rows are not claimed by any batch")
        ok = False
    print(f"  {'[PASS]' if ok else '[FAIL]'} bank/lookup consistency over {n_batches} batches, {n_descriptors} rows")
    return ok


def check_bank_row_to_frame(
    bank_descriptors: np.ndarray,
    atomic_batch_rel_paths: np.ndarray,
    atomic_batch_row: np.ndarray,
    frame_index: np.ndarray,
    synthetic_atomic_base: str,
    descriptor_fn,
    config,
    n_sample: int,
    seed: int,
) -> bool:
    """A sampled bank row's stored descriptor must equal the one recomputed from
    the exact (atomic batch, frame) it points to."""
    base = Path(synthetic_atomic_base)
    rng = np.random.default_rng(seed)
    sample_rows = rng.choice(bank_descriptors.shape[0], size=min(n_sample, bank_descriptors.shape[0]), replace=False)
    cosines = []
    for row in sample_rows:
        rel_path = str(atomic_batch_rel_paths[atomic_batch_row[row]])
        frame_in_batch = int(frame_index[row])
        with h5py.File(base / rel_path, "r") as h5_file:
            body_seg_map = h5_file["body_seg_maps"][frame_in_batch]
        recomputed = descriptor_fn(body_seg_map > 0, config)
        cosines.append(float(recomputed @ bank_descriptors[row]))
    cosines = np.array(cosines)
    ok = bool(cosines.min() > 0.999)
    print(
        f"  {'[PASS]' if ok else '[FAIL]'} bank-row -> frame over {len(cosines)} rows: "
        f"recomputed-vs-stored cosine min {cosines.min():.5f}, mean {cosines.mean():.5f} "
        "(want min > 0.999)"
    )
    return ok


def check_loader_id_formula(
    atomic_batch_rel_paths: np.ndarray,
    atomic_batch_row: np.ndarray,
    frame_index: np.ndarray,
    lookup: dict[str, int],
    synthetic_atomic_base: str,
    check_mp4_frame_count: bool,
    n_mp4_to_check: int,
) -> bool:
    """Replicate the loader's enumeration and id assignment, verify it reproduces
    the bank's (batch, frame) -> row mapping, and (optionally) that the mp4 frame
    count matches the h5 (the loader derives the id range from the mp4)."""
    base = Path(synthetic_atomic_base)
    # The loader finds and SORTS atomic batches (AtomicBatchDataset sorts the
    # basenames); Stage A sorts rglob of the h5 files. Verify the orders agree.
    loader_h5_paths = sorted(base.rglob("atomicbatch*_labels.h5"))
    loader_rel_paths = [str(p.relative_to(base)) for p in loader_h5_paths]
    bank_rel_paths = [str(p) for p in atomic_batch_rel_paths]
    ok = True
    if loader_rel_paths != bank_rel_paths:
        print(
            "  [FAIL] loader's sorted atomic-batch order does not match the bank's "
            f"(loader found {len(loader_rel_paths)}, bank has {len(bank_rel_paths)}). "
            "This breaks every global id."
        )
        # Show the first divergence to aid debugging.
        for i, (a, b) in enumerate(zip(loader_rel_paths, bank_rel_paths)):
            if a != b:
                print(f"         first divergence at position {i}: loader {a!r} vs bank {b!r}")
                break
        return False

    # For a sample of batches, confirm loader global_id (lookup[rel] + frame) lands
    # on the bank row whose (batch, frame) equals (this batch, frame).
    rng = np.random.default_rng(0)
    sample_batches = rng.choice(len(bank_rel_paths), size=min(50, len(bank_rel_paths)), replace=False)
    for batch_index in sample_batches:
        rel_path = bank_rel_paths[batch_index]
        rows = np.where(atomic_batch_row == batch_index)[0]
        n_frames_bank = rows.size
        first_id = int(lookup[rel_path])
        for frame_in_batch in range(n_frames_bank):
            loader_global_id = first_id + frame_in_batch
            if (
                atomic_batch_row[loader_global_id] != batch_index
                or frame_index[loader_global_id] != frame_in_batch
            ):
                print(
                    f"  [FAIL] loader id {loader_global_id} for ({rel_path}, frame "
                    f"{frame_in_batch}) resolves to bank (batch "
                    f"{int(atomic_batch_row[loader_global_id])}, frame "
                    f"{int(frame_index[loader_global_id])})"
                )
                ok = False
                break
    print(f"  {'[PASS]' if ok else '[FAIL]'} loader id formula reproduces bank mapping (order + arange)")

    if check_mp4_frame_count:
        import imageio.v2 as imageio

        mismatches = 0
        checked = 0
        sample_for_mp4 = rng.choice(len(bank_rel_paths), size=min(n_mp4_to_check, len(bank_rel_paths)), replace=False)
        for batch_index in sample_for_mp4:
            rel_path = bank_rel_paths[batch_index]
            h5_path = base / rel_path
            mp4_path = Path(str(h5_path).replace("_labels.h5", "_frames.mp4"))
            if not mp4_path.exists():
                continue
            with h5py.File(h5_path, "r") as h5_file:
                n_frames_h5 = int(h5_file["body_seg_maps"].shape[0])
            reader = imageio.get_reader(mp4_path)
            n_frames_mp4 = reader.count_frames()
            reader.close()
            checked += 1
            if n_frames_mp4 != n_frames_h5:
                mismatches += 1
                print(
                    f"  [WARN] {rel_path}: mp4 has {n_frames_mp4} frames, h5 body_seg_maps "
                    f"has {n_frames_h5}. The loader derives global ids from the mp4 count, "
                    "so a mismatch mis-keys ids within this batch."
                )
        print(
            f"  {'[PASS]' if mismatches == 0 else '[FAIL]'} mp4/h5 frame-count match "
            f"over {checked} sampled batches ({mismatches} mismatches)"
        )
        ok = ok and mismatches == 0
    return ok


def check_real_match_consistency(
    real_batches_dir: str,
    bank_descriptors: np.ndarray,
    descriptor_fn,
    config,
    n_sample: int,
    seed: int,
) -> bool:
    """A sampled real frame's recomputed descriptor, scored against the bank,
    must reproduce the stored top-1 index and similarity."""
    real_h5_paths = sorted(glob.glob(str(Path(real_batches_dir) / "*_real_labels.h5")))
    if not real_h5_paths:
        print("  [SKIP] no *_real_labels.h5 found")
        return True
    rng = np.random.default_rng(seed)
    frame_refs: list[tuple[str, int]] = []
    for h5_path in real_h5_paths:
        with h5py.File(h5_path, "r") as h5_file:
            n_frames = int(h5_file.attrs["n_frames"])
        frame_refs.extend((h5_path, i) for i in range(n_frames))
    sample = rng.choice(len(frame_refs), size=min(n_sample, len(frame_refs)), replace=False)

    similarity_errors = []
    top1_agreements = []
    for flat_index in sample:
        h5_path, frame_index = frame_refs[flat_index]
        with h5py.File(h5_path, "r") as h5_file:
            accurate_mask = h5_file["accurate_mask"][frame_index] > 0
            stored_top1_index = int(h5_file["shape_match_synthetic_index"][frame_index][0])
            stored_top1_similarity = float(h5_file["shape_match_similarity"][frame_index][0])
        try:
            real_descriptor = descriptor_fn(accurate_mask, config)
        except ValueError:
            continue
        scores = bank_descriptors @ real_descriptor
        recomputed_top1_index = int(scores.argmax())
        recomputed_top1_similarity = float(scores[stored_top1_index])
        similarity_errors.append(abs(recomputed_top1_similarity - stored_top1_similarity))
        top1_agreements.append(recomputed_top1_index == stored_top1_index)

    if not similarity_errors:
        print("  [SKIP] no usable real masks sampled")
        return True
    max_similarity_error = float(np.max(similarity_errors))
    top1_agreement_fraction = float(np.mean(top1_agreements))
    ok = max_similarity_error < 1e-3 and top1_agreement_fraction > 0.98
    print(
        f"  {'[PASS]' if ok else '[FAIL]'} real match self-consistency over "
        f"{len(similarity_errors)} frames: max |stored-recomputed similarity| "
        f"{max_similarity_error:.2e}, stored top-1 == recomputed top-1 for "
        f"{top1_agreement_fraction * 100:.1f}% (want ~100%)"
    )
    return ok


def report_coverage(
    real_batches_dir: str,
    atomic_batch_rel_paths: np.ndarray,
    atomic_batch_row: np.ndarray,
    lookup: dict[str, int],
    n_bank: int,
    train_atomic_base: str | None,
    train_n_samples: int | None,
    top_k: int,
) -> None:
    """Fraction of real match targets the training loader will actually encode.

    A matched bank row only contributes to the loss if that synthetic frame is
    encoded during training (so its momentum-bank slot is initialized). Frames
    outside the training atomic-base, or beyond train_n_samples within a batch,
    are never encoded -> their slots stay empty -> the match is masked out.
    """
    real_h5_paths = sorted(glob.glob(str(Path(real_batches_dir) / "*_real_labels.h5")))
    if not real_h5_paths:
        print("  [SKIP] no *_real_labels.h5 found")
        return

    all_match_indices = []
    for h5_path in real_h5_paths:
        with h5py.File(h5_path, "r") as h5_file:
            all_match_indices.append(h5_file["shape_match_synthetic_index"][:, :top_k].reshape(-1))
    all_match_indices = np.concatenate(all_match_indices).astype(np.int64)

    in_range = (all_match_indices >= 0) & (all_match_indices < n_bank)
    print(
        f"  match targets in bank range [0, {n_bank}): "
        f"{in_range.mean() * 100:.2f}% ({int((~in_range).sum())} out of range)"
    )

    if train_atomic_base is None or train_n_samples is None:
        print(
            "  (pass --train-atomic-base and --train-n-samples to estimate the "
            "ActiveFraction ceiling: the share of matches the loader actually encodes)"
        )
        return

    train_base = Path(train_atomic_base)
    train_rel_paths = {str(p.relative_to(train_base)) for p in train_base.rglob("atomicbatch*_labels.h5")}
    # Encoded global ids = for each training batch, its first id .. first id + n_samples.
    encoded = np.zeros(n_bank, dtype=bool)
    bank_rel_to_rows = {}
    for batch_index in range(len(atomic_batch_rel_paths)):
        bank_rel_to_rows[str(atomic_batch_rel_paths[batch_index])] = np.where(atomic_batch_row == batch_index)[0]
    missing_in_bank = 0
    for rel_path in train_rel_paths:
        if rel_path not in lookup:
            missing_in_bank += 1
            continue
        first_id = int(lookup[rel_path])
        n_frames_in_batch = bank_rel_to_rows[rel_path].size
        n_encoded = min(train_n_samples, n_frames_in_batch)
        encoded[first_id : first_id + n_encoded] = True
    covered = encoded[all_match_indices[in_range]]
    print(
        f"  ActiveFraction ceiling: {covered.mean() * 100:.2f}% of real matches point to "
        f"a synthetic frame the training loader encodes "
        f"(train batches: {len(train_rel_paths)}, of which {missing_in_bank} not in the bank)"
    )
    if covered.mean() < 0.5:
        print(
            "  [WARN] under half of the matches are to encoded frames -- the alignment "
            "term will be largely inert. Ensure Stage A --input-basedir == the training "
            "atomic_base, and that train_n_samples covers the frames the matches point to."
        )


def main(
    synthetic_bank_path: str,
    synthetic_global_id_lookup_path: str,
    synthetic_atomic_base: str,
    real_batches_dir: str | None = None,
    train_atomic_base: str | None = None,
    train_n_samples: int | None = None,
    top_k: int = 5,
    n_bank_rows_to_sample: int = 300,
    n_real_frames_to_sample: int = 300,
    check_mp4_frame_count: bool = False,
    n_mp4_to_check: int = 20,
    seed: int = 0,
) -> None:
    # Imported here so the module can be imported (and its checks exercised) in an
    # environment without the full poseforge/pvio stack; on the cluster this is a
    # normal import.
    from poseforge.pose.contrast.shape_matching import ShapeMatchingConfig, descriptor_from_mask

    config = ShapeMatchingConfig()
    descriptors, rel_paths, atomic_batch_row, frame_index = _load_bank(synthetic_bank_path)
    lookup = json.loads(Path(synthetic_global_id_lookup_path).read_text())
    n_bank = descriptors.shape[0]
    print(f"Bank: {n_bank} descriptors over {len(rel_paths)} atomic batches (dim {descriptors.shape[1]})\n")

    results = {}
    print("1. bank / lookup consistency")
    results["bank_lookup"] = check_bank_lookup_consistency(rel_paths, atomic_batch_row, frame_index, lookup)

    print("\n2. bank-row -> frame descriptor round-trip")
    results["row_to_frame"] = check_bank_row_to_frame(
        descriptors, rel_paths, atomic_batch_row, frame_index,
        synthetic_atomic_base, descriptor_from_mask, config, n_bank_rows_to_sample, seed,
    )

    print("\n3. loader id formula")
    results["loader_formula"] = check_loader_id_formula(
        rel_paths, atomic_batch_row, frame_index, lookup, synthetic_atomic_base,
        check_mp4_frame_count, n_mp4_to_check,
    )

    if real_batches_dir is not None:
        print("\n4. real match self-consistency")
        results["real_matches"] = check_real_match_consistency(
            real_batches_dir, descriptors, descriptor_from_mask, config, n_real_frames_to_sample, seed,
        )
        print("\n5. coverage / ActiveFraction ceiling")
        report_coverage(
            real_batches_dir, rel_paths, atomic_batch_row, lookup, n_bank,
            train_atomic_base, train_n_samples, top_k,
        )
    else:
        print("\n(4, 5 skipped: pass --real-batches-dir to check the real stream and coverage)")

    print("\n" + "=" * 70)
    all_passed = all(results.values())
    print("OVERALL:", "ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED -- see [FAIL] lines above")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
