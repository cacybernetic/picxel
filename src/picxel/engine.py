"""Tools shared by the training, the evaluation and the prediction.

The speed counts the three steps of the detector, and nothing else:

    batch --> prepare --> model --> decode --> boxes
              |<------- measured time ------>|

Reading the files from the disk is not part of it.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from picxel.checkpoint import load_state
from picxel.config import (
    Config,
    ModelConfig,
    PreprocessConfig,
    config_from_dict,
)
from picxel.dataset import Batch
from picxel.loss import LOSS_NAMES, DetectionLoss
from picxel.metrics import ImageResult
from picxel.model import Detections, Detector, Features, build_detector

STAGES = ("prepare", "model", "decode")
BAR_FORMAT = (
    "{desc} {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt} "
    "[{elapsed}<{remaining}{postfix}]"
)
CPU = torch.device("cpu")
SHORT_NAMES = ("loss", "heat", "size", "off", "cls")


class SpeedMeter:
    """Measure the time of each step of the detector."""

    def __init__(self, device: torch.device) -> None:
        """Start with empty counters.

        Args:
            device: Device that does the work.
        """
        self.device = device
        self.seconds = dict.fromkeys(STAGES, 0.0)
        self.images = 0

    def now(self) -> float:
        """Return the time once the device has finished its work."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        """Add the time of a block of code to one step.

        Args:
            stage: One name of STAGES.
        """
        start = self.now()
        yield
        self.seconds[stage] += self.now() - start

    @property
    def fps(self) -> float:
        """Return the number of images per second."""
        return self.images / max(sum(self.seconds.values()), 1e-9)

    def summary(self) -> dict[str, float]:
        """Return the milliseconds per image of each step, and the fps."""
        scale = 1000 / max(self.images, 1)
        times = {name: self.seconds[name] * scale for name in STAGES}
        return {**times, "fps": self.fps}


class ErrorMeter:
    """Compute the mean of the errors, batch after batch."""

    def __init__(self) -> None:
        """Start with an empty sum."""
        self.total = torch.zeros(len(LOSS_NAMES))
        self.count = 0

    def add(self, errors: Tensor) -> None:
        """Add the errors of one batch, unless one is not a number.

        Args:
            errors: Five errors, on the processor.
        """
        if errors.isfinite().all():
            self.total += errors
            self.count += 1

    def means(self) -> list[float]:
        """Return the mean errors, in the order of LOSS_NAMES."""
        return (self.total / max(self.count, 1)).tolist()


class PassResult(NamedTuple):
    """Result of one pass over some images.

    Attributes:
        losses: Mean errors, in the order of LOSS_NAMES.
        speed: Milliseconds per image and fps, given by `SpeedMeter`.
        images: Found and true boxes of each image. Empty for a training.
    """

    losses: list[float]
    speed: dict[str, float]
    images: list[ImageResult]


def choose_device(name: str) -> torch.device:
    """Choose the device that does the work.

    Args:
        name: "auto", "cpu", "cuda", or "rocm", which means the same as
            "cuda" for PyTorch. "cuda:1" is the second graphics card.

    Returns:
        The device. "auto" takes the graphics card when there is one.
    """
    ready = torch.cuda.is_available()
    if name == "auto":
        name = "cuda" if ready else "cpu"
    name = name.replace("rocm", "cuda")
    if name.startswith("cuda") and not ready:
        raise ValueError("PyTorch sees no graphics card. Use device: auto.")
    return torch.device(name)


def set_threads(count: int | None) -> None:
    """Choose how many cores of the processor work together.

    Args:
        count: Number of cores, or None to let PyTorch choose.
    """
    if count is not None:
        torch.set_num_threads(count)


def describe_preprocessor(settings: PreprocessConfig) -> dict:
    """Give the arguments of `Preprocessor`.

    Args:
        settings: Section "model.preprocess".

    Returns:
        Name and value of each argument.
    """
    return {
        "input_size": settings.input_size,
        "reduction": settings.reduction,
        "colour_reduction": settings.colour.reduction,
        "edge_factor": settings.shape.edge_factor,
        "colour_factor": settings.colour.factor,
        "colour_weights": settings.colour.weights,
        "colour_floor": settings.colour.floor,
        "band_level": settings.band_level,
        "strip_rows": settings.strip_rows,
    }


def make_detector(config: Config, class_count: int) -> Detector:
    """Build a detector from the settings.

    Args:
        config: All the settings.
        class_count: Number of classes.

    Returns:
        A detector with fresh weights.
    """
    model = config.model
    postprocess = {
        "max_detections": model.max_detections,
        "overlap_limit": model.postprocess.nms_iou,
        "suppression_rounds": model.postprocess.nms_rounds,
    }
    return build_detector(
        class_count,
        describe_preprocessor(model.preprocess),
        asdict(model.backbone),
        asdict(model.neck),
        asdict(model.box_regressor),
        asdict(model.classifier),
        postprocess,
    )


def load_detector(
    path: Path, device: torch.device, settings: ModelConfig
) -> tuple[Detector, dict]:
    """Build a trained detector from the file best.pt.

    Args:
        path: File written by the training.
        device: Device that will do the work.
        settings: Present section "model". Only its number of objects and its
            postprocessor replace those of the training, because they change
            no weight.

    Returns:
        The detector, ready to detect, and all the saved values.
    """
    state = load_state(path)
    config = config_from_dict(state["config"])
    model = replace(
        config.model,
        max_detections=settings.max_detections,
        postprocess=settings.postprocess,
    )
    detector = make_detector(
        replace(config, model=model), len(state["names"])
    )
    detector.load_state_dict(state["model"])
    return detector.to(device).fuse(), state


def measure_errors(
    detector: Detector,
    criterion: DetectionLoss,
    features: Features,
    batch: Batch,
) -> Tensor:
    """Compare the features of a batch with its true boxes.

    Args:
        detector: Detector that made the features.
        criterion: Measure of the errors.
        features: Result of the network.
        batch: Images and true boxes.

    Returns:
        Five errors, in the order of LOSS_NAMES.
    """
    scale, margin = detector.preprocessor.geometry(batch.sizes)
    shift = margin.flip(1).repeat(1, 2)
    # The true boxes follow their image into the resized square.
    boxes = batch.boxes * scale[batch.owners] + shift[batch.owners]
    return criterion(detector, features, (boxes, batch.labels, batch.owners))


def open_bar(loader: DataLoader, text: str) -> tqdm:
    """Show the progress of a pass.

    Args:
        loader: Batches to count.
        text: Text on the left of the bar.

    Returns:
        The bar, which gives the batches one by one.
    """
    return tqdm(loader, desc=text, bar_format=BAR_FORMAT, dynamic_ncols=True)


def show_progress(bar: tqdm, fps: float, losses: list[float]) -> None:
    """Write the speed and the errors on the right of the bar.

    Args:
        bar: Progress bar.
        fps: Number of images per second.
        losses: Mean errors, in the order of LOSS_NAMES.
    """
    pairs = zip(SHORT_NAMES, losses)
    errors = " ".join(f"{name}={value:.3f}" for name, value in pairs)
    bar.set_postfix_str(f"fps={fps:.0f} {errors}", refresh=False)


def split_batch(
    batch: Batch, detections: Detections, minimum: float
) -> list[ImageResult]:
    """Separate the results of a batch, image by image.

    Args:
        batch: Images and true boxes, on the processor.
        detections: Boxes given by the detector, on the processor.
        minimum: The boxes keep a confidence above this one. The removed
            boxes have a confidence of 0, so they are always left out.

    Returns:
        Found and true boxes of each image.
    """
    kept = detections.scores > minimum
    owned = batch.owners == torch.arange(len(batch.sizes))[:, None]
    return [
        ImageResult(
            index,
            *(part[place][kept[place]].numpy() for part in detections),
            batch.boxes[owned[place]].numpy(),
            batch.labels[owned[place]].numpy(),
        )
        for place, index in enumerate(batch.indices.tolist())
    ]


def detect_batch(
    detector: Detector, batch: Batch, meter: SpeedMeter
) -> tuple[Features, Detections]:
    """Detect the objects of a batch and measure the time of each step.

    Args:
        detector: Detector in evaluation mode.
        batch: Images and true boxes, on the right device.
        meter: Counter of the time.

    Returns:
        The features of the network and the boxes.
    """
    channels = batch.images
    features = None
    found = None
    with meter.measure("prepare"):
        channels = detector.preprocessor(batch.images, batch.sizes)
    with meter.measure("model"):
        features = detector.read_channels(channels)
    with meter.measure("decode"):
        found = detector.decode(features, batch.sizes)
    meter.images += len(batch.sizes)
    return features, found


@torch.no_grad()
def run_detection(
    detector: Detector,
    criterion: DetectionLoss,
    loader: DataLoader,
    device: torch.device,
    text: str,
    minimum: float = 0.0,
) -> PassResult:
    """Detect the objects of many images without learning anything.

    Args:
        detector: Detector to test.
        criterion: Measure of the errors.
        loader: Batches to read.
        device: Device that does the work.
        text: Text on the left of the progress bar.
        minimum: Smallest confidence of the boxes that are measured.

    Returns:
        The mean errors, the speed and the boxes of each image.
    """
    meter = SpeedMeter(device)
    errors = ErrorMeter()
    images = []
    features, found = None, None
    detector.eval()
    for batch in (bar := open_bar(loader, text)):
        batch = batch.move(device)
        features, found = detect_batch(detector, batch, meter)
        errors.add(measure_errors(detector, criterion, features, batch).cpu())
        images.extend(split_batch(batch.move(CPU), found.move(CPU), minimum))
        show_progress(bar, meter.fps, errors.means())
    return PassResult(errors.means(), meter.summary(), images)
