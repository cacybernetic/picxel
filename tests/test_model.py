"""Tests of the detector: sizes, boxes, suppression, cost and export."""

from pathlib import Path

import numpy as np
import onnxruntime
import pytest
import torch
from torchvision.ops import batched_nms

from picxel.config import Config, config_from_dict
from picxel.engine import make_detector
from picxel.model import (
    Detections,
    Detector,
    Postprocessor,
    Preprocessor,
    list_cells,
    merge_layers,
    pair_overlaps,
    stack_images,
)


def make_images() -> tuple[torch.Tensor, torch.Tensor]:
    """Return a batch of three random images of different sizes."""
    generator = torch.Generator().manual_seed(0)
    shapes = ((480, 640), (300, 200), (640, 427))
    return stack_images(
        [
            torch.randint(
                0, 256, (3, *shape), dtype=torch.uint8, generator=generator
            )
            for shape in shapes
        ]
    )


def test_network_receives_the_input_size() -> None:
    """The channels have a side of input_size, unless reduction changes it."""
    images, sizes = make_images()
    assert Preprocessor()(images, sizes).shape == (3, 2, 640, 640)
    assert Preprocessor(reduction=2)(images, sizes).shape == (3, 2, 320, 320)


def test_colours_are_measured_at_full_size() -> None:
    """One column of 640 changes the colour channel by itself."""
    image = torch.full((1, 3, 640, 640), 100, dtype=torch.uint8)
    image[0, 0, :, 301] = 255
    colour = Preprocessor()(image, torch.tensor([[640, 640]]))[0, 1, 320]
    # The blur reaches one neighbour on each side, so three columns change.
    assert (colour > 0.5).nonzero()[:, 0].tolist() == [300, 301, 302]


def test_letterbox_keeps_the_proportions() -> None:
    """A wide image gets bands above and below, and keeps its content."""
    image = torch.full((1, 3, 100, 200), 200, dtype=torch.uint8)
    square = Preprocessor().letterbox(image, torch.tensor([[100, 200]]))[0, 0]
    assert (square[160:480] == 200).all()
    assert (square[:160] == 114).all() and (square[480:] == 114).all()


@pytest.mark.parametrize("count", (1, 5))
@pytest.mark.parametrize("settings", ({}, {"reduction": 2}))
def test_strips_give_the_same_channels(settings: dict, count: int) -> None:
    """The fast calculation of the processors changes no result.

    One image is shared by the cores, whereas five images are distributed. A
    pixel whose strength equals the limit may change, so one pixel out of
    100,000 may differ in the shape channel.
    """
    images, sizes = make_images()
    order = torch.arange(count) % 3
    batch = images[order], sizes[order]
    fast = Preprocessor(**settings)(*batch)
    usual = Preprocessor(**settings, strip_rows=0)(*batch)
    assert fast.shape == usual.shape
    assert (fast[:, 0] != usual[:, 0]).float().mean() < 1e-5
    torch.testing.assert_close(fast[:, 1], usual[:, 1], atol=1e-4, rtol=0)


def test_image_of_the_right_size_is_not_resized() -> None:
    """The preprocessor reads the exact pixels of an image of side 640."""
    images, sizes = make_images()
    preprocessor = Preprocessor()
    pictures = preprocessor.describe_pictures(images, sizes)
    square = preprocessor.letterbox(images, sizes)
    assert [picture.whole for picture in pictures] == [True, False, True]
    assert (pictures[0].top, pictures[0].left) == (80, 0)
    assert torch.equal(square[0, :, 80:560], images[0, :, :480].float())


@torch.no_grad()
def test_merged_layers_give_the_same_maps() -> None:
    """Joining the normalisations to the convolutions changes no result."""
    images, sizes = make_images()
    detector = make_detector(Config(), 80)
    channels = detector.preprocessor(images, sizes)
    # One pass in training mode gives real statistics to merge.
    detector.train().read_channels(channels)
    usual = detector.eval().read_channels(channels).flat()
    merged = merge_layers(detector)
    assert not any(
        isinstance(layer, torch.nn.BatchNorm2d) for layer in merged.modules()
    )
    torch.testing.assert_close(
        merged.read_channels(channels).flat(), usual, atol=1e-4, rtol=1e-4
    )


def make_clear_detector(images: torch.Tensor, sizes: torch.Tensor) -> Detector:
    """Build a detector whose scores differ clearly, like a trained one.

    Args:
        images: Batch that gives the statistics of the normalisations.
        sizes: True sizes of these images.

    Returns:
        The detector, ready to detect.
    """
    torch.manual_seed(0)
    detector = make_detector(Config(), 80).requires_grad_(False)
    for head in detector.regressor.heads:
        head.weight.mul_(100)
    detector.classifier.layers[3].weight.mul_(30)
    for _ in range(20):
        detector.read_channels(detector.preprocessor(images, sizes))
    return detector.eval()


@torch.no_grad()
def test_recorded_detector_gives_the_same_boxes() -> None:
    """The recorded operations accept other batches and other image sizes."""
    images, sizes = make_images()
    detector = make_clear_detector(images, sizes)
    fast = detector.fuse()
    usual = detector(images, sizes)
    found = usual
    assert usual.scores.amax() > 0.01
    for count in (3, 1, 2, 3):
        found = fast(images[:count], sizes[:count])
        assert torch.equal(found.labels, usual.labels[:count])
        torch.testing.assert_close(
            found.scores, usual.scores[:count], atol=0, rtol=1e-3
        )
        torch.testing.assert_close(
            found.boxes, usual.boxes[:count], atol=0.05, rtol=0
        )


def test_pyramid_has_three_grids() -> None:
    """The network gives one grid for each range of sizes."""
    detector = make_detector(Config(), 80).eval()
    features = detector.read_channels(torch.zeros(1, 2, 640, 640))
    sides = [grid.shape[2] for grid in features.grids]
    assert sides == [80, 40, 20]
    assert features.flat().shape[2] == len(detector.postprocessor.cells)


def test_parts_have_their_own_name() -> None:
    """The detector shows its six parts, in the order of the work."""
    detector = make_detector(Config(), 80)
    names = [type(part).__name__ for part in detector.children()]
    assert names == [
        "Preprocessor",
        "Backbone",
        "Neck",
        "BoxRegressor",
        "Classifier",
        "Postprocessor",
    ]


def test_sizes_of_the_parts_follow_the_settings() -> None:
    """Another neck, finer grids and a softer classifier work together."""
    values = {
        "model": {
            "preprocess": {"input_size": 128},
            "neck": {"channels": 24},
            "backbone": {"stem_stride": 2},
            "box_regressor": {"first_confidence": 0.5, "first_size": 4},
            "classifier": {"hidden": 16, "dropout": 0.1, "leak": 0.1},
        },
    }
    detector = make_detector(config_from_dict(values), 3).eval()
    image = torch.zeros(1, 3, 128, 128, dtype=torch.uint8)
    features = detector.read_channels(torch.zeros(1, 2, 128, 128))
    found = detector(image, torch.tensor([[128, 128]]))
    assert [grid.shape[2] for grid in features.grids] == [32, 16, 8]
    assert detector.postprocessor.steps == (4, 8, 16)
    assert found.boxes.shape == (1, 100, 4)
    # The first weights are very small, so the first values stay visible.
    assert features.grids[0][0, 0].sigmoid().mean().item() == pytest.approx(
        0.5, abs=0.05
    )
    assert features.grids[0][0, 1].exp().mean().item() == pytest.approx(
        4, abs=0.4
    )


def test_flat_order_matches_the_cells() -> None:
    """The cell number n has the place that `list_cells` announces."""
    cells = list_cells(640, (8, 16, 32))
    assert cells[81].tolist() == [8, 8, 8]
    assert cells[6400 + 41].tolist() == [16, 16, 16]
    assert cells[6400 + 1600 + 2].tolist() == [64, 0, 32]


@pytest.mark.parametrize("seed", range(5))
def test_suppression_equals_the_usual_algorithm(seed: int) -> None:
    """The vectorised suppression keeps the same boxes as torchvision."""
    generator = torch.Generator().manual_seed(seed)
    corners = torch.rand(2, 100, 2, generator=generator) * 200
    lengths = torch.rand(2, 100, 2, generator=generator) * 100 + 40
    found = Detections(
        torch.cat((corners, corners + lengths), 2),
        torch.rand(2, 100, generator=generator),
        torch.randint(0, 3, (2, 100), generator=generator),
    )
    scores = Postprocessor(overlap_limit=0.5).non_maximal_suppression(found)
    usual = [
        batched_nms(*(part[image] for part in found), 0.5) for image in (0, 1)
    ]
    for image, kept in enumerate(usual):
        assert scores[image].nonzero()[:, 0].tolist() == sorted(kept.tolist())


def test_overlaps_of_known_boxes() -> None:
    """Two squares that share one third of their union overlap by 1/3."""
    first = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    second = torch.tensor([[5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    overlaps = pair_overlaps(first, second)
    assert overlaps[0].tolist() == pytest.approx([1 / 3, 0])


def test_wrong_input_size_is_refused() -> None:
    """The side must be a multiple of 64."""
    config = config_from_dict({"model": {"preprocess": {"input_size": 600}}})
    with pytest.raises(ValueError, match="multiple of 64"):
        make_detector(config, 80)


def export_detector(detector: Detector, path: Path) -> None:
    """Export the detector with one image of 480 x 480 pixels.

    Args:
        detector: Detector to export.
        path: File to write.
    """
    image = torch.zeros(1, 3, 480, 480, dtype=torch.uint8)
    axes = {"images": {0: "b", 2: "h", 3: "w"}, "sizes": {0: "b"}}
    torch.onnx.export(
        detector,
        (image, torch.tensor([[480, 480]])),
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["images", "sizes"],
        output_names=["boxes", "scores", "labels"],
        dynamic_axes=axes,
    )


def test_onnx_gives_the_same_boxes(tmp_path: Path) -> None:
    """The exported graph accepts other batch sizes and image sizes."""
    images, sizes = make_images()
    path = tmp_path / "detector.onnx"
    torch.manual_seed(0)
    detector = make_detector(Config(), 80)
    with torch.no_grad():
        # One pass in training mode and stronger heads give clear differences
        # between the cells, as in a trained network.
        for head in detector.regressor.heads:
            head.weight.mul_(30)
        for _ in range(20):
            detector(images, sizes)
        export_detector(detector.eval(), path)
    session = onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    boxes, scores, _ = session.run(
        None, {"images": images.numpy(), "sizes": sizes.numpy()}
    )
    expected = detector(images, sizes)
    # Two cells with the same heat may change places, so the rank is free.
    gaps = torch.cdist(expected.boxes.detach(), torch.from_numpy(boxes))
    assert (gaps.amin(2) < 1).float().mean() > 0.98
    np.testing.assert_allclose(
        np.sort(scores), expected.scores.detach().sort().values, atol=1e-3
    )


def test_cost_stays_under_the_limit() -> None:
    """The layers need less than 23.5 million multiply-adds per image."""
    detector = make_detector(Config(), 80).eval()
    costs = []

    def count(layer: torch.nn.Module, _: tuple, result: torch.Tensor) -> None:
        """Add the cost of one layer."""
        costs.append(result.numel() * layer.weight[0].numel())

    for layer in detector.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            layer.register_forward_hook(count)
    with torch.no_grad():
        detector(
            torch.zeros(1, 3, 480, 640, dtype=torch.uint8),
            torch.tensor([[480, 640]]),
        )
    assert 15e6 < sum(costs) < 23.5e6
