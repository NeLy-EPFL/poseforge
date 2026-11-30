import torch
import numpy as np
import torchvision
import logging
from tqdm import trange
from pathlib import Path
from PIL import Image
from torchvision.transforms.functional import to_pil_image
from pvio.io import read_frames_from_video, write_frames_to_video

from cut.models.cut_model import CUTModel
from cut.options.option_stats import OptionsWrapper
from poseforge.util.sys import clear_memory_cache

from cut.data.base_dataset import get_transform


class _CUTOptions:
    def __init__(
        self,
        input_nc: int,
        output_nc: int,
        ngf: int,
        netG: str,
        image_side_length: int,
        nce_layers: list[int],
    ):
        # Variables listed as "don't-care" are not actually used in the inference
        # pipeline, but they are needed for initializing the model instances
        self.isTrain = False
        self.gpu_ids = [0]
        self.checkpoints_dir = ""  # don't-care
        self.name = ""  # don't-care
        self.preprocess = None  # don't-care
        self.nce_layers = ",".join([str(x) for x in nce_layers])  # don't-care
        self.nce_idt = True  # don't-care
        self.input_nc = input_nc
        self.output_nc = output_nc
        self.ngf = ngf
        self.netG = netG
        self.normG = "instance"  # don't-care
        self.no_dropout = True  # don't-care
        self.init_type = None  # don't-care
        self.init_gain = None  # don't-care
        self.no_antialias = False  # don't-care
        self.no_antialias_up = False  # don't-care
        self.load_size = image_side_length
        self.crop_size = image_side_length
        self.stylegan2_G_num_downsampling = 1
        self.netF = "mlp_sample"  # don't-care
        self.netF_nc = None

class CUTPreprocessOptions:
    def __init__(
        self,
        preprocess: str,
        load_size: int,
        crop_size: int,
    ):
        self.preprocess = preprocess
        self.load_size = load_size
        self.crop_size = crop_size
        self.dataroot = ""  # don't-care
        self.no_flip = True  # don't-care
        self.center_patch_offset = 0  # don't-care


class InferencePipeline:
    def __init__(
        self,
        netG_ckpt_path: Path,
        *,
        input_nc: int,
        output_nc: int,
        ngf: int,
        netG: str,
        image_side_length: int,
        nce_layers: list[int],
        device: str | torch.device = "cuda",
        print_architecture: bool = False,
        preprocess_opt: dict | None = None,
    ):
        _opt = _CUTOptions(
            input_nc, output_nc, ngf, netG, image_side_length, nce_layers
        )
        self.opt = OptionsWrapper(_opt)
        if device == "cpu":
            self.opt.gpu_ids = []
        self.model = CUTModel(self.opt)
        self.input_nc = input_nc
        self.output_nc = output_nc
        self.image_side_length = image_side_length
        self._is_model_initialized = False
        self.netG_ckpt_path = netG_ckpt_path
        self.device = device
        normalize_mean = (0.5,) * input_nc
        normalize_std = (0.5,) * input_nc

        if preprocess_opt is None:
            preprocess_opt = CUTPreprocessOptions(
                preprocess="resize_and_crop",
                load_size=image_side_length,
                crop_size=image_side_length,

            )
        else:
            preprocess_opt = CUTPreprocessOptions(**preprocess_opt)
        self._input_transforms=get_transform(preprocess_opt)

        self._denormalize_transform = torchvision.transforms.Normalize(
            tuple(-m / s for m, s in zip(normalize_mean, normalize_std)),
            tuple(1 / s for s in normalize_std),
        )
        self._print_architecture = print_architecture
        self.max_batch_size = None

    def infer(self, input_images: list[Image.Image]) -> np.ndarray:
        input_images_transformed = torch.stack(
            [self._input_transforms(img) for img in input_images]
        ).to(self.device)

        # Data-dependent model initialization
        if not self._is_model_initialized:
            self._initialize_model(input_images_transformed)

        with torch.no_grad():
            output_images = self.model.netG(input_images_transformed)
            output_images = self._denormalize_transform(output_images)

        # Permute to (batch_size, height, width, channels) as expected by
        # non-torch libraries, and convert to uint8 numpy arrays
        output_images = output_images.permute(0, 2, 3, 1)
        output_images = output_images.detach().cpu().numpy()
        output_images = (output_images * 255).clip(0, 255).astype(np.uint8)
        return output_images

    def infer_stacked_array(self, stacked_frames: np.ndarray) -> np.ndarray:
        """Translate pre-stacked multi-channel frames directly, bypassing PIL.

        This mirrors :meth:`infer` but accepts frames whose channel count equals
        ``self.input_nc``, which may exceed three (for example the 15-channel
        multiprior stack ``[image, shading, depth, normals, segmentation]``).
        The PIL-based :meth:`infer` cannot represent more than four channels, so
        the stacked path converts to a tensor and normalizes manually. The
        normalization is the exact equivalent of the ``ToTensor`` +
        ``Normalize(0.5, 0.5)`` that ``get_transform`` applies per buffer during
        training when the preprocessing performs no resizing (as is the case for
        tiled inference, where every tile is already ``image_side_length`` wide).

        Denormalization of the output is also done manually (``x * 0.5 + 0.5``)
        rather than through ``self._denormalize_transform``, because the stored
        transform is sized for ``input_nc`` channels while the generator output
        has ``output_nc`` channels; these differ whenever geometric priors are
        stacked onto the input.

        Args:
            stacked_frames (np.ndarray): ``(batch, height, width, channels)``
                uint8 array with ``channels == self.input_nc``. Each consecutive
                three-channel block is one buffer, already in ``[0, 255]`` and in
                the same canonical order the model was trained with.

        Returns:
            np.ndarray: ``(batch, height, width, output_nc)`` uint8 array of
                translated frames.
        """
        if stacked_frames.ndim != 4:
            raise ValueError(
                "stacked_frames must be (batch, height, width, channels), got "
                f"shape {stacked_frames.shape}"
            )
        if stacked_frames.shape[-1] != self.input_nc:
            raise ValueError(
                f"stacked_frames has {stacked_frames.shape[-1]} channels but the "
                f"model was built with input_nc={self.input_nc}"
            )

        input_tensor = (
            torch.from_numpy(np.ascontiguousarray(stacked_frames))
            .to(self.device)
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
            .sub_(0.5)
            .div_(0.5)
        )

        # Data-dependent model initialization (and weight loading) on first call.
        if not self._is_model_initialized:
            self._initialize_model(input_tensor)

        with torch.no_grad():
            output_images = self.model.netG(input_tensor)
            output_images = output_images.mul(0.5).add(0.5)

        output_images = output_images.permute(0, 2, 3, 1)
        output_images = output_images.detach().cpu().numpy()
        output_images = (output_images * 255).clip(0, 255).astype(np.uint8)
        return output_images

    def _initialize_model(self, input_images):
        # Move model to device first - this ensures ALL components are on the correct device
        self.model.netG = self.model.netG.to(self.device)
        self.model.netF = self.model.netF.to(self.device)
        # no netD during inference - used only during training

        # Data-dependent initialization
        # When forward is called, the forward method of the PatchSampleF
        # layers will call create_mlp based on feature shape
        self.model.netG(input_images)

        # Load model weights
        net = getattr(self.model, "netG")
        if isinstance(net, torch.nn.DataParallel):
            net = net.module
        state_dict = torch.load(self.netG_ckpt_path, map_location=str(self.device))
        if hasattr(state_dict, "_metadata"):
            del state_dict._metadata
        net.load_state_dict(state_dict)

        # Ensure model is on device after loading weights
        self.model.netG = self.model.netG.to(self.device)
        self.model.netF = self.model.netF.to(self.device)

        # Print network architecture
        if self._print_architecture:
            self.model.print_networks(verbose=True)

        # Parallelize (only useful for multi-GPU case)
        if self.device != "cpu":
            parallel_net = torch.nn.DataParallel(
                self.model.netG, device_ids=self.opt.gpu_ids
            )
            setattr(self.model, "netG", parallel_net)

        self._is_model_initialized = True

    def detect_max_batch_size(
        self,
        input_image_shape: tuple,
        exponential: bool = True,
        start: int = 1,
        end: int | None = None,
    ) -> int:
        """Detect the maximum batch size that can be used for inference
        without running out of memory. The batch size tested starts from
        `start` and increases either exponentially (if `exponential` is True)
        or linearly (if `exponential` is False) until out-of-memory is
        detected. If `end` is specified, the search will stop once the batch
        size reaches `end`."""
        batch_size_hist = [start]
        logging.info("Detecting maximum batch size for inference...")
        while True:
            batch_size = batch_size_hist[-1]
            if end is not None and batch_size > end:
                logging.info(f"Exceeded maximum batch size limit: {end}")
                break
            logging.info(f"Testing batch size: {batch_size}")
            try:
                dummy_input_arr = np.zeros(
                    (batch_size, *input_image_shape), dtype=np.uint8
                )
                dummy_input_pil = [to_pil_image(frame) for frame in dummy_input_arr]
                self.infer(dummy_input_pil)
                if exponential:
                    batch_size_hist.append(batch_size * 2)
                else:
                    batch_size_hist.append(batch_size + 1)
            except Exception as e:
                if "out of memory" in str(e).lower():
                    logging.info(
                        f"Out-of-memory error detected at batch size: {batch_size}."
                    )
                    break
                else:
                    raise e

        del dummy_input_arr, dummy_input_pil
        clear_memory_cache()

        if len(batch_size_hist) == 1:
            raise RuntimeError(
                "Out-of-memory error occurred at the initial batch size. "
                "No batch size was found that fits in memory. "
                f"Tried batch size: {batch_size_hist[0]}"
            )
        max_batch_size = batch_size_hist[-2]
        logging.info(f"Maximum batch size is: {max_batch_size}")
        self.max_batch_size = max_batch_size
        return max_batch_size


def process_simulation(
    inference_pipeline: InferencePipeline,
    input_video_path: Path,
    output_video_path: Path,
    batch_size: int | None = None,
    progress_bar: bool = True,
    clear_memory_cache_after: bool = True,
    save_input_video: bool = False,
) -> None:
    """Run style transfer on a NeuroMechFly-rendered behavior clip using a
    trained style transfer model.

    Args:
        inference_pipeline (InferencePipeline): The
            `poseforge.style_transfer.InferencePipeline` object for
            a trained style transfer model.
        input_video_path (Path): Path to the input video (i.e.
            NeuroMechFly-rendered behavior clip).
        output_video_path (Path): Path to the output video (i.e. the video
            styled to look like experimental data will be saved here).
        batch_size (int | None, optional): Number of frames to process in
            each batch during inference. If None, the maximum possible
            batch size will be automatically detected. Defaults to None.
        progress_bar (bool, optional): Whether to show a progress bar during
            inference. Defaults to True.
        clear_memory_cache_after (bool, optional): Whether to run garbage
            collection and clear CUDA memory cache after processing the
            simulation. This can help reduce memory usage when processing
            multiple simulations in a row. Defaults to True.
        save_input_video (bool, optional): Whether to save the input video as
            "input_reference.mp4" in the same directory as output_video_path.
            Useful for saving the reference once per checkpoint. Defaults to False.
    """
    # Load input video
    input_frames, fps = read_frames_from_video(input_video_path)

    # Auto-detect batch size if not specified
    if batch_size is None:
        batch_size = inference_pipeline.detect_max_batch_size(
            input_frames[0].shape, start=1, end=len(input_frames)
        )

    # Create video writer
    output_frames = []
    preprocessed_frames = []
    for i in trange(0, len(input_frames), batch_size, disable=not progress_bar):
        # Get batch of frames (each frame is HWC format, uint8, 0-255)
        input_batch_frames = np.array(input_frames[i : i + batch_size])
        input_batch_pil = [to_pil_image(frame) for frame in input_batch_frames]

        # Save the model-preprocessed version of the input video.
        # This matches what the generator actually sees: resize/crop, tensor
        # conversion, and normalization.
        if save_input_video:
            input_batch_preprocessed = torch.stack(
                [inference_pipeline._input_transforms(img) for img in input_batch_pil]
            )
            input_batch_preprocessed = inference_pipeline._denormalize_transform(
                input_batch_preprocessed
            )
            input_batch_preprocessed = input_batch_preprocessed.permute(0, 2, 3, 1)
            input_batch_preprocessed = input_batch_preprocessed.detach().cpu().numpy()
            input_batch_preprocessed = (
                input_batch_preprocessed * 255
            ).clip(0, 255).astype(np.uint8)
            preprocessed_frames.extend(list(input_batch_preprocessed))

        output_batch = inference_pipeline.infer(input_batch_pil)
        for j in range(output_batch.shape[0]):
            frame = output_batch[j]
            output_frames.append(frame)
        # Explicitly clean up batch variables to prevent memory accumulation
        # (this in theory shouldn't be necessary? unclear why it helps in practice)
        del input_batch_frames, input_batch_pil, output_batch

    # Write output video
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    write_frames_to_video(output_video_path, output_frames, fps=fps)

    # Optionally save input video as reference (once per checkpoint folder)
    if save_input_video:
        input_reference_path = output_video_path.parent / f"input_reference_{output_video_path.stem.split('_')[-1]}.mp4"
        write_frames_to_video(input_reference_path, preprocessed_frames, fps=fps)

    # Clean up video frames after processing
    del input_frames, output_frames

    # Force garbage collection and clear CUDA cache
    if clear_memory_cache_after:
        clear_memory_cache()


def get_inference_pipeline(
    checkpoint_path: Path, params: dict, device: str | torch.device = "cuda"
) -> InferencePipeline:
    """Create a `poseforge.style_transfer.InferencePipeline` object that
    can be used to inference on a trained style transfer model.

    Args:
        checkpoint_path (Path): Path to the model checkpoint.
        params (dict): Hyperparameters of the model architecture required
            to create the torch Module.
        device (str | torch.device, optional): Torch device to run
            inference on. Defaults to "cuda" (strongly recommended).

    Returns:
        InferencePipeline: The inference pipeline for style transfer.
    """
    # Some parameters can be assumed
    input_nc = params.get("input_nc", 3)
    output_nc = params.get("output_nc", 3)
    image_side_length = params.get("image_side_length", 256)
    nce_layers = params.get("nce_layers", [0, 4, 8, 12, 16])

    # Other parameters must be stated explicitly
    ngf = params["ngf"]
    netG = params["netG"]

    # Determine device ("cpu" for CPU vs. "cuda" for GPU)
    if device == "cuda" and not torch.cuda.is_available():
        logging.error("CUDA device requested but not available. Using CPU instead.")
        device = "cpu"

    inference_pipeline = InferencePipeline(
        checkpoint_path,
        input_nc=input_nc,
        output_nc=output_nc,
        ngf=ngf,
        netG=netG,
        image_side_length=image_side_length,
        nce_layers=nce_layers,
        device=device,
        preprocess_opt=params.get("preprocess_opt", None),
    )
    return inference_pipeline
