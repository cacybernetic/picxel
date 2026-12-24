"""Detect the objects of your own photos.

    photo.jpg --> detector --> photo_boxes.jpg, and a list in the terminal

Example:
    .venv/bin/python src/picxel/predict.py samples/image04.jpg
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

# Python must know the "src" folder to find picxel when this file is run alone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from picxel import engine  # noqa: E402
from picxel.checkpoint import find_best  # noqa: E402
from picxel.config import add_config_options, load_config  # noqa: E402
from picxel.logs import get_logger, show_text, start_logs  # noqa: E402
from picxel.model import Detector  # noqa: E402
from picxel.preprocess import load_image  # noqa: E402
from picxel.render import class_colours, draw_boxes, name_boxes  # noqa: E402

log = get_logger("predict")


@torch.no_grad()
def predict_file(
    path: Path,
    detector: Detector,
    names: list[str],
    threshold: float,
    folder: Path,
) -> None:
    """Detect the objects of one photo, then draw and list them.

    Args:
        path: Photo to read.
        detector: Trained detector.
        names: Names of the classes.
        threshold: Smallest confidence of the boxes to keep.
        folder: Folder that receives the picture.
    """
    device = next(detector.parameters()).device
    image = load_image(path)
    size = torch.tensor([image.shape[1:]], device=device)
    found = detector(image[None].to(device), size).move(engine.CPU)
    kept = found.scores[0] >= threshold
    boxes, scores, labels = (part[0][kept].numpy() for part in found)
    order = (-scores).argsort()
    texts = name_boxes(labels[order], scores[order], names)
    picture = Image.fromarray(image.permute(1, 2, 0).numpy())
    output = folder / f"{path.stem}_boxes.jpg"
    colours = class_colours(labels[order])
    draw_boxes(picture, boxes[order], colours, texts).save(output)
    log.info(f"{len(texts)} objects were found in {path}. See {output}.")
    for text, box in zip(texts, boxes[order].round().astype(int).tolist()):
        show_text(f"  {text:<22} x {box[0]}-{box[2]}  y {box[1]}-{box[3]}")


def build_parser() -> argparse.ArgumentParser:
    """Describe the options of the command line.

    Returns:
        Parser that reads the photos, the weights and the threshold.
    """
    parser = argparse.ArgumentParser(description="Detect objects in photos.")
    parser.add_argument("images", type=Path, nargs="+", help="Photos to read.")
    add_config_options(parser)
    parser.add_argument(
        "-w",
        "--weights",
        type=Path,
        help="File best.pt. The default is the one of the newest run.",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        help="Smallest confidence. The default is eval.score_threshold, or "
        "the one that gave the best F1 in training.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("."),
        help="Folder that receives the pictures.",
    )
    return parser


def predict_all(options: argparse.Namespace) -> None:
    """Load the detector and process each photo.

    Args:
        options: Options of the command line.
    """
    config = load_config(options.config, options.changes)
    device = engine.choose_device(config.eval.device)
    weights = options.weights or find_best(Path(config.output.folder))
    detector, state = engine.load_detector(weights, device, config.model)
    threshold = options.threshold
    if threshold is None:
        threshold = config.eval.score_threshold
    if threshold is None:
        threshold = state["measures"]["threshold"]
    engine.set_threads(config.train.threads)
    options.output.mkdir(parents=True, exist_ok=True)
    for path in options.images:
        predict_file(path, detector, state["names"], threshold, options.output)


def main() -> None:
    """Read the command line and process each photo."""
    options = build_parser().parse_args()
    start_logs()
    try:
        predict_all(options)
    except (OSError, ValueError) as error:
        log.error(f"{error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
