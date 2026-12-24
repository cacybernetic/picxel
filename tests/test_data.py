"""Tests of the filter, of the cache, of the changes and of the batches."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from picxel import scan
from picxel.config import AugmentConfig, config_from_dict, load_config
from picxel.dataset import (
    Augmenter,
    DetectionDataset,
    EpochSampler,
    build_loader,
    choose_validation,
)


def test_broken_files_are_refused(dataset_root: Path) -> None:
    """A cut image, a missing label and wrong labels are left out."""
    folder = dataset_root / "train"
    good = (folder / "images" / "000.jpg").read_bytes()
    labels = {
        "class": "9 0.5 0.5 0.2 0.2",
        "short": "0 0.5 0.5 0.2",
        "outside": "0 1.5 0.5 0.2 0.2",
        "words": "0 a b c d",
        "empty": "",
    }
    (folder / "images" / "cut.jpg").write_bytes(good[: len(good) // 2])
    (folder / "labels" / "cut.txt").write_text("0 0.5 0.5 0.2 0.2")
    (folder / "images" / "alone.jpg").write_bytes(good)
    for name, text in labels.items():
        (folder / "images" / f"{name}.jpg").write_bytes(good)
        (folder / "labels" / f"{name}.txt").write_text(text)
    images = scan.load_images(folder, scan.Rules(2), 2)
    names = {images.path(number).stem for number in range(len(images))}
    # An empty label file is correct: the image contains no object.
    assert names == {f"{number:03d}" for number in range(12)} | {"empty"}


def test_empty_boxes_follow_the_setting(dataset_root: Path) -> None:
    """An empty box is forgotten, or it refuses its image."""
    folder = dataset_root / "test"
    text = "0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.0 0.2\n"
    (folder / "labels" / "000.txt").write_text(text)
    kept = scan.load_images(folder, scan.Rules(2, True), 1)
    strict = scan.load_images(folder, scan.Rules(2, False), 1)
    assert len(kept) == 8 and len(kept.labels(0)) == 1
    assert len(strict) == 7


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Give a list that grows by one item at each complete check."""
    done = []
    check_all = scan.check_all

    def spy(*values: object) -> list:
        """Count the complete checks."""
        done.append(1)
        return check_all(*values)

    monkeypatch.setattr(scan, "check_all", spy)
    return done


def test_cache_is_used_then_renewed(
    dataset_root: Path, calls: list[int]
) -> None:
    """The files are checked again only after a change."""
    folder = dataset_root / "test"
    first = scan.load_images(folder, scan.Rules(2), 1)
    again = scan.load_images(folder, scan.Rules(2), 1)
    assert len(calls) == 1 and (folder / scan.CACHE_NAME).exists()
    np.testing.assert_array_equal(first.rows, again.rows)
    (folder / "labels" / "000.txt").write_text("")
    changed = scan.load_images(folder, scan.Rules(2), 1)
    assert len(changed.rows) == len(first.rows) - 1
    (folder / scan.CACHE_NAME).write_bytes(b"damaged")
    assert len(scan.load_images(folder, scan.Rules(2), 1)) == 8
    assert len(calls) == 3


def red_corners(view: Image.Image) -> list[int]:
    """Find the corners (x1, y1, x2, y2) of the red pixels of an image.

    An enlarged image has soft edges. The true edge is in the middle, where
    the colour is half red and half white.
    """
    pixels = np.array(view).astype(int)
    rows, cols = np.nonzero(pixels[..., 0] - pixels[..., 1] > 127)
    return [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]


def test_boxes_follow_the_image() -> None:
    """After random changes, the box still surrounds the red rectangle."""
    image = Image.new("RGB", (200, 150), "white")
    image.paste("red", (60, 40, 120, 100))
    box = np.array([[60, 40, 120, 100]], dtype=np.float32)
    settings = AugmentConfig(brightness=0, contrast=0, saturation=0)
    change = Augmenter(settings, 114, 640)
    views = [
        change(image, box, np.array([0]), np.random.default_rng(seed))
        for seed in range(30)
    ]
    for view, boxes, _ in views:
        assert boxes[0].tolist() == pytest.approx(red_corners(view), abs=1)


def test_right_size_keeps_the_exact_pixels() -> None:
    """Without any zoom, an image of side 640 is not resized for training."""
    pixels = np.random.default_rng(0).integers(0, 256, (480, 640, 3))
    image = Image.fromarray(pixels.astype(np.uint8))
    box = np.array([[60, 40, 120, 100]], dtype=np.float32)
    settings = AugmentConfig(
        flip=0, zoom_chance=0, brightness=0, contrast=0, saturation=0
    )
    change = Augmenter(settings, 114, 640)
    view, boxes, _ = change(
        image, box, np.array([0]), np.random.default_rng(0)
    )
    np.testing.assert_array_equal(np.array(view), pixels)
    np.testing.assert_allclose(boxes, box)


def test_batches_and_epochs(dataset_root: Path) -> None:
    """Each box knows its image, and each epoch has new random changes."""
    images = scan.load_images(dataset_root / "train", scan.Rules(2), 1)
    dataset = DetectionDataset(images, Augmenter(AugmentConfig(), 114, 640), 0)
    order = EpochSampler(np.arange(12), 8, True, 0)
    batches = list(build_loader(dataset, order, 4, 1, True))
    assert [len(batch.sizes) for batch in batches] == [4, 4]
    assert batches[0].owners.tolist() == [0, 1, 2, 3]
    assert batches[0].images.dtype == torch.uint8
    first = dataset[1, 0][0]
    assert torch.equal(first, dataset[1, 0][0])
    assert not torch.equal(first, dataset[2, 0][0])


def test_validation_is_stable() -> None:
    """The same seed always draws the same validation images."""
    first = choose_validation(100, 20, 0)
    assert len(set(first.tolist())) == 20
    np.testing.assert_array_equal(first, choose_validation(100, 20, 0))


def test_settings_are_checked() -> None:
    """The real file is valid, and mistakes give clear messages."""
    path = Path(__file__).resolve().parents[1] / "configs" / "cocov2.yaml"
    config = load_config(path)
    assert config.data.preprocess.input_size == 640
    assert config.data.preprocess.reduction == 1
    assert config_from_dict({"train": {"learning_rate": "1e-3"}})
    with pytest.raises(ValueError, match="epoch"):
        config_from_dict({"train": {"epoch": 3}})
    with pytest.raises(ValueError, match="train.epochs"):
        config_from_dict({"train": {"epochs": "many"}})
    with pytest.raises(ValueError, match="kernels"):
        config_from_dict({"model": {"kernels": [3, 4, 5]}})
