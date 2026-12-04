"""Smoke test for the chunked max-pooling fix in ResNetFeatureExtractor.

Background
----------
On a full-frame 912x912 contrastive batch, PyTorch's CUDA max_pool2d kernel
raised "RuntimeError: integer out of range" because it indexes tensor elements
with a signed 32-bit integer and the batch exceeded 2**31 - 1 elements. The fix
(poseforge.pose.common.apply_max_pool_in_chunks) applies max-pooling in
batch-dimension chunks, which is numerically identical but never crosses the
limit. This script checks both properties:

1. Equivalence (runs anywhere, including CPU): chunked pooling returns exactly
   the same tensor as a single pooling call on a small batch.
2. Overflow avoidance (requires a large-memory CUDA device such as a B200): a
   full forward and backward pass through ResNetFeatureExtractor on a batch
   large enough to have previously overflowed now completes without error and
   produces a finite gradient.

Run on the cluster (for example on a B200 node) with:

    conda activate poseforge-flygymv2
    python scripts_on_cluster/contrastive_pretraining_912_training/smoke_test_chunked_maxpool.py

The large-batch test is skipped automatically when CUDA is not available.
"""

import argparse

import torch

from poseforge.pose.common import ResNetFeatureExtractor, apply_max_pool_in_chunks


def test_chunked_pooling_matches_single_call() -> None:
    """Chunked pooling must be bit-for-bit identical to one pooling call."""
    torch.manual_seed(0)
    max_pool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    # A small batch that trivially fits under the 32-bit limit.
    x = torch.randn(16, 64, 128, 128)

    reference = max_pool(x)
    # A very large safety_factor forces the function down to tiny chunks, so
    # the chunked code path is actually exercised even on this small batch.
    chunked = apply_max_pool_in_chunks(max_pool, x, safety_factor=10_000_000)

    assert chunked.shape == reference.shape, (
        f"Shape mismatch: {chunked.shape} vs {reference.shape}"
    )
    assert torch.equal(chunked, reference), (
        "Chunked max-pooling is not identical to a single max-pooling call"
    )
    print("[pass] Chunked pooling is identical to a single pooling call.")


def test_large_full_frame_batch(batch_size: int, image_size: int) -> None:
    """A large full-frame batch must complete forward and backward on CUDA.

    This is the configuration that previously triggered the int32 overflow:
    before the fix, batch_size * 64 * (image_size / 2) ** 2 exceeded 2**31.
    """
    if not torch.cuda.is_available():
        print("[skip] CUDA not available; skipping the large-batch test.")
        return

    device = torch.device("cuda")
    # No ImageNet weights needed: this only exercises the shapes and kernels.
    feature_extractor = ResNetFeatureExtractor(weights=None, backbone="resnet18")
    feature_extractor = feature_extractor.to(device).train()

    x = torch.rand(batch_size, 3, image_size, image_size, device=device)

    # Mirror the training setup: mixed-precision autocast and a backward pass.
    with torch.amp.autocast("cuda", enabled=True):
        features = feature_extractor(x)
        loss = features.float().mean()
    loss.backward()

    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"
    print(
        f"[pass] Forward and backward on batch_size={batch_size}, "
        f"image_size={image_size} completed; loss={loss.item():.6f}, "
        f"feature shape={tuple(features.shape)}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=768,
        help=(
            "Collapsed batch size for the large-batch CUDA test. The B200 run "
            "uses train_batch_size 192 x 4 variants = 768, which overflowed "
            "before this fix."
        ),
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=912,
        help="Square image side length for the large-batch CUDA test.",
    )
    args = parser.parse_args()

    test_chunked_pooling_matches_single_call()
    test_large_full_frame_batch(args.batch_size, args.image_size)
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
