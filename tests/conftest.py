"""Tools shared by the tests: a small dataset of coloured rectangles."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

COLOURS = ("red", "blue")


def draw_example(rng: np.random.Generator) -> tuple[Image.Image, str]:
    """Draw one image with a rectangle, and write its label.

    Args:
        rng: Source of random numbers.

    Returns:
        The image and the text of the label file.
    """
    width, height = (int(side) for side in rng.integers(80, 200, 2))
    label = int(rng.integers(0, 2))
    box = np.array([0.25, 0.25, 0.75, 0.75])
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).rectangle(
        (box * np.array([width, height, width, height])).tolist(),
        fill=COLOURS[label],
    )
    return image, f"{label} 0.5 0.5 0.5 0.5\n"


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    """Create a dataset with 12 training images and 8 test images."""
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    image, label = draw_example(rng)
    for name, count in (("train", 12), ("test", 8)):
        (root / name / "images").mkdir(parents=True)
        (root / name / "labels").mkdir()
        for number in range(count):
            image, label = draw_example(rng)
            image.save(root / name / "images" / f"{number:03d}.jpg")
            (root / name / "labels" / f"{number:03d}.txt").write_text(label)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": list(COLOURS)}))
    return root


@pytest.fixture
def small_values(dataset_root: Path, tmp_path: Path) -> dict:
    """Give settings that make a complete training last a few seconds."""
    return {
        "data": {
            "classes_file": str(dataset_root / "data.yaml"),
            "train_data": str(dataset_root / "train"),
            "test_data": str(dataset_root / "test"),
            "val_from_test": 0.625,
            "sample_pictures": 2,
        },
        "model": {"preprocess": {"input_size": 128}, "max_detections": 20},
        "train": {
            "epochs": 3,
            "device": "cpu",
            "loader": {"batch_size": 4, "workers": 1},
            "checkpoint": {"keep": 2},
        },
        "eval": {"device": "cpu", "examples": 2, "epoch_pictures": 2},
        "output": {"folder": str(tmp_path / "runs" / "toy")},
    }
