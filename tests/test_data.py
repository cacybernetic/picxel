"""Tests of the filter, of the cache, of the changes and of the batches."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from picxel import scan
from picxel.config import (
    AugmentConfig,
    DataConfig,
    FilterConfig,
    config_from_dict,
    load_config,
)
from picxel.dataset import (
    Augmenter,
    DetectionDataset,
    EpochSampler,
    build_loader,
    choose_validation,
    read_test_images,
    read_train_images,
)
from picxel.upgrade import upgrade_state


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


@pytest.mark.parametrize("stretch", ((1.0, 1.0), (0.7, 1.5)))
def test_boxes_follow_the_image(stretch: tuple[float, float]) -> None:
    """After random changes, the box still surrounds the red rectangle."""
    image = Image.new("RGB", (200, 150), "white")
    image.paste("red", (60, 40, 120, 100))
    box = np.array([[60, 40, 120, 100]], dtype=np.float32)
    settings = AugmentConfig(
        brightness=0, contrast=0, saturation=0, stretch=stretch
    )
    change = Augmenter(settings, 114, 640)
    views = [
        change(image, box, np.array([0]), np.random.default_rng(seed))
        for seed in range(30)
    ]
    for view, boxes, _ in views:
        assert boxes[0].tolist() == pytest.approx(red_corners(view), abs=1)


def test_slanted_boxes_surround_the_object() -> None:
    """The new box is just as large as the slanted rectangle."""
    image = Image.new("RGB", (640, 480), "white")
    image.paste("red", (200, 100, 400, 300))
    box = np.array([[200, 100, 400, 300]], dtype=np.float32)
    change = Augmenter(AugmentConfig(shear=20), 114, 640)
    views = [
        change.slant(image, box, np.random.default_rng(seed))
        for seed in range(10)
    ]
    for view, boxes in views:
        assert boxes[0].tolist() == pytest.approx(red_corners(view), abs=1.5)


def test_colours_noise_and_blur() -> None:
    """Dark and light are exchanged, and the other changes keep the size."""
    image = Image.new("RGB", (640, 480), (10, 20, 30))
    settings = AugmentConfig(
        brightness=0,
        contrast=0,
        saturation=0,
        invert_probability=1,
        blur_probability=1,
        noise=0.1,
    )
    change = Augmenter(settings, 114, 640)
    rng = np.random.default_rng(0)
    assert change.recolour(image, rng).getpixel((5, 5)) == (245, 235, 225)
    assert change.blur(image, rng).size == image.size
    assert np.array(change.add_noise(image, rng)).std() > 1


def test_empty_images_can_be_left_out(dataset_root: Path) -> None:
    """The images keep their own boxes when the empty ones leave."""
    folder = dataset_root / "test"
    (folder / "labels" / "003.txt").write_text("")
    data = DataConfig(test_data=str(folder))
    strict = replace(data, filter=FilterConfig(keep_empty=False))
    every = read_test_images(data, 2, 1)
    kept = read_test_images(strict, 2, 1)
    assert (len(every), len(kept)) == (8, 7)
    assert kept.path(3).name == "004.jpg"
    np.testing.assert_array_equal(kept.labels(3), every.labels(4))


def list_names(images: scan.ImageList) -> list[str]:
    """Return the file names of a list of images."""
    return [images.path(number).name for number in range(len(images))]


def test_limits_keep_the_same_images(dataset_root: Path) -> None:
    """A limit draws the same images with and without the whole cache."""
    data = DataConfig(
        train_data=str(dataset_root / "train"),
        test_data=str(dataset_root / "test"),
        max_train_samples=5,
        max_test_samples=3,
    )
    folder = dataset_root / "train"
    short = read_train_images(data, 2, 1)
    assert not (folder / scan.CACHE_NAME).exists()
    assert (folder / scan.LIMITED_CACHE_NAME).exists()
    whole = read_train_images(replace(data, max_train_samples=None), 2, 1)
    again = read_train_images(data, 2, 1)
    more = read_train_images(replace(data, max_train_samples=8), 2, 1)
    other = read_train_images(replace(data, split_seed=1), 2, 1)
    assert (len(short), len(whole), len(more)) == (5, 12, 8)
    assert len(read_test_images(data, 2, 1)) == 3
    assert list_names(short) == list_names(again) != list_names(other)
    assert set(list_names(short)) < set(list_names(more))
    np.testing.assert_array_equal(short.rows, again.rows)
    np.testing.assert_array_equal(short.starts, again.starts)


def test_limit_checks_only_what_it_needs(
    dataset_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused and empty images are replaced, and the others are not read."""
    folder = dataset_root / "train"
    names = [f"{number:03d}.jpg" for number in range(12)]
    order = sorted(names, key=lambda name: scan.draw_number(name, 0))
    choice = scan.Choice(False, 4, 0)
    usual, checked = scan.check_all, []
    monkeypatch.setattr(
        scan,
        "check_all",
        lambda part, *rest: checked.extend(part) or usual(part, *rest),
    )
    (folder / "images" / order[0]).write_bytes(b"damaged")
    (folder / "labels" / f"{order[1][:3]}.txt").write_text("")
    images = scan.load_images(folder, scan.Rules(2), 1, choice)
    assert checked == order[:6]
    assert list_names(images) == sorted(order[2:6])


def test_right_size_keeps_the_exact_pixels() -> None:
    """Without any zoom, an image of side 640 is not resized for training."""
    pixels = np.random.default_rng(0).integers(0, 256, (480, 640, 3))
    image = Image.fromarray(pixels.astype(np.uint8))
    box = np.array([[60, 40, 120, 100]], dtype=np.float32)
    settings = AugmentConfig(
        flip_probability=0,
        scale_probability=0,
        brightness=0,
        contrast=0,
        saturation=0,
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
    first = choose_validation(100, 0.2, 0)
    assert len(set(first.tolist())) == 20
    np.testing.assert_array_equal(first, choose_validation(100, 0.2, 0))


def test_settings_are_checked() -> None:
    """The real file is valid, and nothing is lost when it is saved."""
    path = Path(__file__).resolve().parents[1] / "configs" / "cocov2.yaml"
    config = load_config(path)
    assert config.model.preprocess.input_size == 640
    assert config.model.preprocess.reduction == 1
    assert config.train.loss.class_ == 0.5
    assert config_from_dict(config.to_dict()) == config
    assert config_from_dict(
        {"train": {"optimizer": {"learning_rate": "1e-3"}}}
    )
    assert config_from_dict({"eval": {"device": "cuda:1"}})


def test_wrong_settings_are_refused() -> None:
    """A mistake gives a message that names the key."""
    with pytest.raises(ValueError, match="epoch"):
        config_from_dict({"train": {"epoch": 3}})
    with pytest.raises(ValueError, match="train.epochs"):
        config_from_dict({"train": {"epochs": "many"}})
    with pytest.raises(ValueError, match="eval.device must be auto"):
        config_from_dict({"eval": {"device": "gpu"}})
    with pytest.raises(ValueError, match="max_test_samples"):
        config_from_dict({"data": {"max_test_samples": 0}})
    with pytest.raises(ValueError, match="kernels"):
        config_from_dict({"model": {"backbone": {"kernels": [3, 3, 4, 5]}}})


def test_older_files_keep_their_settings() -> None:
    """Each setting of an old file goes to the part that uses it."""
    values = {
        "preprocess": {"input_size": 320},
        "neck": {"channels": 24, "kernel": 3},
        "postprocess": {"nms_iou": 0.7},
    }
    config = config_from_dict({"model": values})
    old = config.to_dict()
    old["data"]["preprocess"] = old["model"].pop("preprocess")
    old["model"].update(old["model"].pop("backbone"))
    for key, value in old["model"].pop("neck").items():
        old["model"][f"neck_{key}"] = value
    old["eval"].update(old["model"].pop("postprocess"))
    del old["data"]["max_train_samples"], old["model"]["box_regressor"]
    state = upgrade_state({"epoch": 3, "config": old})
    assert state == {"epoch": 3, "config": config.to_dict()}
    assert upgrade_state(state) is state


def test_command_line_changes_the_settings() -> None:
    """The option "--set" wins over the file, and refuses unknown names."""
    path = Path(__file__).resolve().parents[1] / "configs" / "cocov2.yaml"
    config = load_config(
        path, ["train.epochs=5", "data.augment.scale=[1, 2]", "train.seed = 3"]
    )
    assert (config.train.epochs, config.train.seed) == (5, 3)
    assert config.data.augment.scale == (1, 2)
    with pytest.raises(ValueError, match="epoch"):
        load_config(path, ["train.epoch=5"])
    with pytest.raises(ValueError, match="must look like"):
        load_config(path, ["train.epochs"])
    with pytest.raises(ValueError, match="does not exist"):
        load_config(path, ["train.epochs.first=5"])
