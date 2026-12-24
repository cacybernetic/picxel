"""Measure the best model on the test images.

    best.pt --+
              +--> boxes of every test image --> mAP, precision, recall, F1
    test/ ----+

The validation images come from the test set, and they were used to choose
best.pt. The program therefore gives the measures twice: over the whole test
set, and over the test images that the training never used.

Example:
    .venv/bin/python src/picxel/evaluate.py -c configs/cocov2.yaml
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# Python must know the "src" folder to find picxel when this file is run alone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from picxel import engine, render  # noqa: E402
from picxel.checkpoint import find_best  # noqa: E402
from picxel.config import Config, load_config  # noqa: E402
from picxel.dataset import (  # noqa: E402
    DetectionDataset,
    EpochSampler,
    allow_many_files,
    build_loader,
    read_class_names,
)
from picxel.history import describe_speed  # noqa: E402
from picxel.logs import get_logger, show_text, start_logs  # noqa: E402
from picxel.loss import LOSS_NAMES, DetectionLoss  # noqa: E402
from picxel.metrics import MEASURE_NAMES, measure  # noqa: E402
from picxel.model import Detector  # noqa: E402
from picxel.scan import ImageList, Rules, load_images  # noqa: E402

log = get_logger("test")


def show_samples(
    dataset: DetectionDataset,
    detector: Detector,
    names: list[str],
    count: int,
    folder: Path,
) -> None:
    """Draw some test images before the evaluation, to check them by eye.

    Args:
        dataset: Test images.
        detector: Detector whose preprocessor is shown, on the processor.
        names: Names of the classes.
        count: Number of images to draw.
        folder: Folder that receives the pictures.
    """
    places = np.linspace(0, len(dataset) - 1, min(count, len(dataset)))
    render.save_samples(
        dataset,
        places.astype(int).tolist(),
        detector.preprocessor,
        names,
        folder / "samples_test",
    )
    log.info(f"The samples were drawn in {folder}. Look at them first.")


def detect_all(
    dataset: DetectionDataset, detector: Detector, config: Config
) -> engine.PassResult:
    """Detect the objects of all the test images.

    Args:
        dataset: Test images.
        detector: Trained detector.
        config: All the settings.

    Returns:
        The mean errors, the speed and the boxes of each image.
    """
    settings = config.train
    device = engine.choose_device(settings.device)
    order = EpochSampler(np.arange(len(dataset)), None, False, 0)
    loader = build_loader(
        dataset, order, settings.batch_size, config.data.workers, False
    )
    criterion = DetectionLoss(config.loss, settings.label_smoothing)
    return engine.run_detection(
        detector.to(device), criterion.to(device), loader, device, "Test"
    )


def describe_groups(groups: dict[str, dict[str, float]]) -> str:
    """Write the measures of each group of images in a table.

    Args:
        groups: Measures of each group, under its title.

    Returns:
        The lines of the table.
    """
    lines = ["measures".ljust(16) + "".join(f"{name:>18}" for name in groups)]
    cells = []
    for key, title in MEASURE_NAMES.items():
        cells = [f"{measures[key]:18.3f}" for measures in groups.values()]
        lines.append(f"  {title}".ljust(16) + "".join(cells))
    return "\n".join(lines)


def save_classes(table: np.ndarray, names: list[str], path: Path) -> None:
    """Write the average precision of each class, from the best to the worst.

    Args:
        table: Average precision (class_count, 10) of each class.
        names: Names of the classes.
        path: CSV file to write.
    """
    means = np.nan_to_num(table.mean(1), nan=-1.0)
    lines = [["class", MEASURE_NAMES["map50"], MEASURE_NAMES["map"]]]
    for number in np.argsort(-means, kind="stable"):
        # A class without any object in the test set has empty cells.
        lines.append(
            [names[number]]
            + [
                "" if np.isnan(value) else f"{value:.4f}"
                for value in (table[number, 0], table[number].mean())
            ]
        )
    with open(path, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(lines)


def measure_groups(
    result: engine.PassResult,
    images: ImageList,
    used: set[str],
    names: list[str],
    folder: Path,
) -> dict[str, dict[str, float]]:
    """Measure the whole test set, then the images never used before.

    Args:
        result: Boxes of all the test images.
        images: List of the test images.
        used: File names of the validation images.
        names: Names of the classes.
        folder: Folder that receives the table of the classes.

    Returns:
        The measures of each group, under its title.
    """
    unseen = [
        image
        for image in result.images
        if images.path(image.index).name not in used
    ]
    measures, table = measure(result.images, len(names))
    groups = {f"all ({len(result.images)})": measures}
    if unseen and len(unseen) < len(result.images):
        groups[f"unseen ({len(unseen)})"] = measure(unseen, len(names))[0]
    save_classes(table, names, folder / "classes.csv")
    return groups


def save_report(
    result: engine.PassResult, groups: dict, folder: Path
) -> None:
    """Show the results and save them in a text file.

    Args:
        result: Errors and speed of the pass.
        groups: Measures of each group, under its title.
        folder: Folder that receives the file.
    """
    errors = zip(LOSS_NAMES, result.losses)
    text = "\n".join(
        (
            "errors  " + "  ".join(f"{n} {value:.3f}" for n, value in errors),
            describe_groups(groups),
            *describe_speed({"test": result.speed}),
        )
    )
    (folder / "report.txt").write_text(text + "\n", encoding="utf-8")
    log.success("The evaluation is finished. The results follow.")
    show_text(text)


def evaluate(config: Config, weights: Path, folder: Path) -> None:
    """Evaluate one file of weights.

    Args:
        config: All the settings.
        weights: File best.pt written by the training.
        folder: Folder that receives the results.
    """
    root = Path(config.data.root)
    names = read_class_names(root)
    detector, state = engine.load_detector(weights, engine.CPU)
    if state["names"] != names:
        raise ValueError("The weights were trained with other classes.")
    log.info(f"The weights are {weights}, from epoch {state['epoch']}.")
    images = load_images(
        root / config.data.test,
        Rules(len(names), config.data.ignore_empty_boxes),
        config.data.workers,
    )
    dataset = DetectionDataset(images, None, 0)
    count = config.output.render_images
    show_samples(dataset, detector, names, count, folder)
    result = detect_all(dataset, detector, config)
    used = set(state["validation"])
    groups = measure_groups(result, images, used, names, folder)
    render.save_results(
        dataset,
        result.images[:: max(len(images) // count, 1)][:count],
        names,
        next(iter(groups.values()))["threshold"],
        detector.preprocessor.cpu(),
        folder / "results.jpg",
    )
    save_report(result, groups, folder)


def build_parser() -> argparse.ArgumentParser:
    """Describe the options of the command line.

    Returns:
        Parser that reads the settings file and the weights.
    """
    parser = argparse.ArgumentParser(description="Evaluate the detector.")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("configs/cocov2.yaml"),
        help="YAML file with the settings.",
    )
    parser.add_argument(
        "-w",
        "--weights",
        type=Path,
        help="File best.pt. The default is the one of the newest run.",
    )
    return parser


def start_evaluation(options: argparse.Namespace) -> None:
    """Prepare the folder of the results, then evaluate.

    Args:
        options: Options of the command line.
    """
    config = load_config(options.config)
    base = Path(config.output.folder) / config.output.name
    weights = options.weights or find_best(base)
    folder = weights.parent / "evaluation"
    folder.mkdir(exist_ok=True)
    start_logs(folder / "evaluate.log")
    allow_many_files()
    evaluate(config, weights, folder)


def main() -> None:
    """Read the command line and evaluate the detector."""
    options = build_parser().parse_args()
    start_logs()
    try:
        start_evaluation(options)
    except (OSError, ValueError) as error:
        log.error(f"{error}")
        sys.exit(1)
    except KeyboardInterrupt:
        log.warning("The evaluation was stopped.")
        sys.exit(130)


if __name__ == "__main__":
    main()
