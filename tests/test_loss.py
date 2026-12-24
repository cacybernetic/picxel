"""Tests of the targets and of the errors."""

import pytest
import torch

from picxel.config import Config, LossConfig
from picxel.engine import make_detector
from picxel.loss import DetectionLoss, box_error, build_targets
from picxel.model import Features


def make_truth() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return one small, one medium and one large object in two images."""
    boxes = torch.tensor(
        [
            [100.0, 100.0, 140.0, 130.0],
            [200.0, 210.0, 400.0, 330.0],
            [20.0, 30.0, 600.0, 500.0],
        ]
    )
    return boxes, torch.tensor([3, 7, 1]), torch.tensor([0, 0, 1])


def fill_grid(grid: torch.Tensor, box: torch.Tensor, step: int) -> None:
    """Write the perfect answer for one object in the grid of one image.

    Args:
        grid: Cell values (5, G, G). They are changed directly.
        box: Corners of the object (4,), in pixels.
        step: Side of a cell, in pixels.
    """
    centre = (box[:2] + box[2:]) / 2 / step
    size = ((box[2:] - box[:2]) / step).log()
    col, row = centre.long().tolist()
    grid[0, row, col] = 20
    for r in (row - 1, row, row + 1):
        for c in (col - 1, col, col + 1):
            grid[1:3, r, c] = size
            grid[3:, r, c] = centre - torch.tensor([c, r])


def perfect_features(
    truth: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> Features:
    """Build the answers that a perfect network would give.

    Args:
        truth: Corners, labels and image numbers of the three objects, which
            use the first, the second and the third grid.

    Returns:
        The features of a batch of two images.
    """
    widths = Config().model.backbone.channels[2:]
    grids = [torch.zeros(2, 5, side, side) for side in (80, 40, 20)]
    levels = [
        torch.zeros(2, width, side, side)
        for width, side in zip(widths, (40, 20, 10))
    ]
    for grid, step, box, owner in zip(grids, (8, 16, 32), truth[0], truth[2]):
        grid[:, 0] = -20
        fill_grid(grid[owner], box, step)
    return Features(tuple(grids), tuple(levels))


def test_each_size_goes_to_its_grid() -> None:
    """The three sizes use the three grids of the pyramid."""
    boxes, _, owners = make_truth()
    detector = make_detector(Config(), 80)
    targets = build_targets(boxes, owners, 2, detector, LossConfig())
    centres = (targets.heat == 1).nonzero()
    lengths = detector.postprocessor.cells[centres[:, 1], 2]
    assert targets.heat.shape == (2, 8400)
    assert centres[:, 0].tolist() == [0, 0, 1]
    assert lengths.tolist() == [8, 16, 32]
    assert targets.weights.sum().item() == pytest.approx(3)


def test_perfect_answers_give_no_error() -> None:
    """The heat, size and offset errors vanish for perfect answers."""
    truth = make_truth()
    features = perfect_features(truth)
    detector = make_detector(Config(), 80)
    criterion = DetectionLoss(LossConfig(label_smoothing=0))
    errors = criterion(detector, features, truth)
    assert errors[1].item() < 0.01
    assert errors[2].item() < 1e-4
    assert errors[3].item() < 1e-4


def test_perfect_answers_give_the_true_boxes() -> None:
    """The postprocessor finds the boxes that the loss asks for."""
    truth = make_truth()
    features = perfect_features(truth)
    detector = make_detector(Config(), 80).eval()
    sizes = torch.tensor([[640, 640], [640, 640]])
    found = detector.decode(features, sizes)
    kept = found.scores > 0.001
    assert kept.sum(1).tolist() == [2, 1]
    ours = found.boxes[kept].detach()
    for box in truth[0]:
        assert (ours - box).abs().amax(1).min().item() < 0.01


def test_empty_images_are_accepted() -> None:
    """A batch without any object gives finite errors and gradients."""
    detector = make_detector(Config(), 80)
    truth = (
        torch.zeros(0, 4),
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, dtype=torch.long),
    )
    features = detector.read_channels(torch.rand(2, 2, 640, 640))
    errors = DetectionLoss(LossConfig())(detector, features, truth)
    errors[0].backward()
    assert errors.isfinite().all()


@pytest.mark.parametrize(
    "settings",
    (LossConfig(box_radius=0), LossConfig(box_radius=2, box_jitter=0.2)),
)
def test_optional_targets(settings: LossConfig) -> None:
    """The number of learning cells and their moves follow the settings."""
    truth = make_truth()
    detector = make_detector(Config(), 80).train()
    features = perfect_features(truth)
    targets = build_targets(truth[0], truth[2], 2, detector, settings)
    errors = DetectionLoss(settings)(detector, features, truth)
    assert len(targets.places) == 3 * (2 * settings.box_radius + 1) ** 2
    assert targets.weights.sum().item() == pytest.approx(3)
    assert errors.isfinite().all()


def test_box_error_limits() -> None:
    """The error is 0 for the same box and above 1 for a distant box."""
    box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert box_error(box, box).item() == pytest.approx(0)
    assert box_error(box, box + 50).item() > 1
