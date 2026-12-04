import torch


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve a device specifier to a concrete ``torch.device``.

    ``"auto"`` prefers a discrete GPU (CUDA), then Apple Silicon (MPS), then
    falls back to CPU, so the same training/inference code runs fast on a Linux
    CUDA box and on a Mac without any change. Any explicit value (``"cpu"``,
    ``"cuda"``, ``"mps"`` or a ``torch.device``) is passed through unchanged.
    """
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def count_optimizer_parameters(
    optimizer: torch.optim.Optimizer, trainable_only: bool = True
) -> int:
    """Counts the number of parameters handled by a PyTorch optimizer,
    optionally limited to trainable parameters (requires_grad==True)."""
    total_params = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            if not trainable_only or p.requires_grad:
                total_params += p.numel()
    return total_params


def count_module_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """
    Counts the total number of parameters in a PyTorch nn.Module,
    optionally limited to trainable parameters (requires_grad==True)."""
    total_params = 0
    for p in model.parameters():
        if not trainable_only or p.requires_grad:
            total_params += p.numel()
    return total_params


def normalize_frames_to_unit_float(frames: torch.Tensor) -> torch.Tensor:
    """Return image frames as float in ``[0, 1]``, converting from 8-bit if needed.

    The frame pixels stored on disk are 8-bit (``[0, 255]``). The DataLoader
    delivers them as ``uint8`` so the host-side prefetch queues and the
    host-to-device transfer stay 4x smaller (this is what keeps full-frame
    912x912 training inside the job's CPU-memory limit). This function
    performs the single pixel transformation the models expect — divide by
    255 — and is the one place that conversion is implemented.

    It is deliberately **idempotent** so it is safe to call on a path that may
    or may not have normalized already: a ``uint8`` tensor is upcast to
    ``float32`` and scaled by ``1/255``; a floating-point tensor already in
    ``[0, 1]`` is returned unchanged. That matters because it is called in two
    kinds of place:

    - At the top of every model's ``forward`` — the universal point every
      path converges on, so inline training loops, ``inference`` methods and
      standalone scripts are all normalized with nothing to remember.
    - Inside ``atomic_batches_to_simple_batch`` — so that any frame
      augmentation applied *between* the loader and the forward pass (for
      example the keypoint pipeline's blur/noise/contrast/gamma) sees float
      ``[0, 1]`` rather than raw bytes. The model then calls this again and
      the already-normalized float passes straight through.

    This helper lives in ``poseforge.util.ml`` (a torch-only module) rather
    than next to the data loader so that importing a model never drags in the
    data-loading dependencies (for example the video reader). It is also
    re-exported from ``poseforge.pose.data.synthetic``.

    A floating-point tensor whose values exceed ``1`` is rejected rather than
    silently passed through: that is almost always raw ``[0, 255]`` pixels
    that were cast to float but never divided by 255, which would train the
    model on inputs 255 times too large. The range check reads the maximum,
    which forces one host/device synchronization; it only runs on the
    floating-point branch (not on the common ``uint8`` branch), and is
    negligible at these image sizes.

    Args:
        frames: Image tensor, either ``uint8`` in ``[0, 255]`` or float in
            ``[0, 1]``.

    Returns:
        A float tensor with values in ``[0, 1]``. ``uint8`` input is upcast to
        ``float32``; floating-point input is returned unchanged.

    Raises:
        TypeError: If ``frames`` is neither floating point nor ``uint8``.
        ValueError: If a floating-point tensor has values above ``1``.
    """
    if frames.dtype == torch.uint8:
        return frames.to(torch.float32).div_(255.0)
    if frames.is_floating_point():
        if frames.numel() and float(frames.max()) > 1.0 + 1e-3:
            raise ValueError(
                "Frames look like raw [0, 255] values cast to float "
                f"(max={float(frames.max()):.3f}); they must be normalized to "
                "[0, 1]. Pass the DataLoader's uint8 frames so they are scaled "
                "by 1/255 exactly once."
            )
        return frames
    raise TypeError(
        "Frames must be uint8 in [0, 255] or float in [0, 1], but got "
        f"dtype={frames.dtype}."
    )
