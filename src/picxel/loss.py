"""Measure the errors of the network during the training.

The size of an object decides which grid of the pyramid learns it:

    longest side     up to 96 pixels    up to 256 pixels    above
    grid             small, 80 x 80     medium, 40 x 40     large, 20 x 20

In this grid, the target heat is 1 on the cell of the centre and falls slowly
around it:

    . . . . .        The network learns four things:
    . o O o .          heat    where the centres are,
    . O 1 O .          size    how well the whole box covers the object,
    . o O o .          offset  where the centre is inside its cell,
    . . . . .          class   what the object is.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from picxel.config import LossConfig
from picxel.model import Detector, Features, cells_to_boxes

LOSS_NAMES = ("total", "heat", "size", "offset", "class")


def list_neighbours(radius: int) -> list[tuple[int, int]]:
    """List the cells around a centre, as column and row steps.

    Args:
        radius: Distance of the farthest cells. 1 gives nine cells, and 0
            gives only the cell of the centre.

    Returns:
        The steps, row by row.
    """
    steps = range(-radius, radius + 1)
    return [(col, row) for row in steps for col in steps]


class Targets(NamedTuple):
    """What the network should answer.

    All the cells of the three grids form one list, as in `Features.flat`.

    Attributes:
        heat: Wanted heat (B, N), between 0 and 1.
        places: Number of each cell that learns a box (M,).
        weights: Importance of each of these cells (M,). The cells of one
            object have a sum of 1, so a large object does not count more
            than a small one.
        objects: Number of the true box that each cell learns (M,).
    """

    heat: Tensor
    places: Tensor
    weights: Tensor
    objects: Tensor


def draw_heat(
    cells: Tensor, spreads: Tensor, owners: Tensor, batch: int, side: int
) -> Tensor:
    """Draw one warm zone per object.

    Args:
        cells: Column and row of each centre (n, 2).
        spreads: Horizontal and vertical width of each zone (n, 2).
        owners: Image number of each object (n,).
        batch: Number of images.
        side: Side of the grid.

    Returns:
        The heat of each image (batch, side * side).
    """
    steps = torch.arange(side, device=cells.device)[None, None]
    gaps = (steps - cells[..., None]) / spreads[..., None]
    slopes = torch.exp(-gaps.square() / 2)
    zones = (slopes[:, 1, :, None] * slopes[:, 0, None, :]).flatten(1)
    empty = torch.zeros(batch, side * side, device=cells.device)
    index = owners[:, None].expand_as(zones)
    # Where two zones meet, the warmer one wins.
    return empty.scatter_reduce(0, index, zones, "amax")


def grid_targets(
    boxes: Tensor,
    owners: Tensor,
    batch: int,
    side: int,
    step: int,
    settings: LossConfig,
) -> Targets:
    """Build the targets of one grid.

    Args:
        boxes: Corners (n, 4) of the objects of this grid, in pixels.
        owners: Image number of each object (n,).
        batch: Number of images.
        side: Number of cells on one side of the grid.
        step: Side of a cell, in pixels.
        settings: Width of the warm zones.

    Returns:
        The targets, with numbers that start at 0 in this grid.
    """
    centres = (boxes[:, :2] + boxes[:, 2:]) / (2 * step)
    lengths = (boxes[:, 2:] - boxes[:, :2]) / step
    cells = centres.long().clamp(0, side - 1)
    spreads = (lengths * settings.spread).clamp(min=settings.smallest_spread)
    steps = torch.tensor(
        list_neighbours(settings.box_radius), device=boxes.device
    )[None]
    around = cells[:, None] + steps
    inside = ((around >= 0) & (around < side)).all(2)
    weights = torch.exp(-(steps / spreads[:, None]).square().sum(2) / 2)
    weights = weights * inside
    weights = weights / weights.sum(1, keepdim=True)
    around = around.clamp(0, side - 1)
    objects = torch.arange(len(boxes), device=boxes.device)
    return Targets(
        draw_heat(cells, spreads, owners, batch, side),
        (around[..., 1] * side + around[..., 0]).view(-1),
        weights.view(-1),
        objects.repeat_interleave(steps.shape[1]),
    )


def build_targets(
    boxes: Tensor,
    owners: Tensor,
    batch: int,
    detector: Detector,
    settings: LossConfig,
) -> Targets:
    """Send each object to the grid of its size and build the targets.

    Args:
        boxes: True corners (n, 4), in pixels of the resized square.
        owners: Image number of each box (n,).
        batch: Number of images.
        detector: Detector that will be corrected.
        settings: Limits of the sizes and width of the warm zones.

    Returns:
        The targets of the three grids, joined in one list.
    """
    size = detector.postprocessor.input_size
    longest = (boxes[:, 2:] - boxes[:, :2]).amax(1)
    limits = torch.tensor(settings.level_limits, device=boxes.device)
    levels = torch.bucketize(longest, limits)
    steps = detector.postprocessor.steps
    groups = [torch.nonzero(levels == n)[:, 0] for n in range(len(steps))]
    parts = []
    part = None
    first = 0
    for mine, step in zip(groups, steps):
        part = grid_targets(
            boxes[mine], owners[mine], batch, size // step, step, settings
        )
        # The numbers of a grid follow those of the previous grid.
        parts.append(
            part._replace(
                places=part.places + first, objects=mine[part.objects]
            )
        )
        first += (size // step) ** 2
    heat = torch.cat([part.heat for part in parts], 1)
    return Targets(heat, *(torch.cat(p) for p in list(zip(*parts))[1:]))


def heat_error(
    raw: Tensor, wanted: Tensor, count: int, settings: LossConfig
) -> Tensor:
    """Compare the heat with the target. Easy empty cells count very little.

    Args:
        raw: Heat before the sigmoid (B, N).
        wanted: Target heat (B, N).
        count: Number of objects.
        settings: Tolerance near a centre, and care for the easy cells.

    Returns:
        The mean error per object.
    """
    heat = raw.sigmoid()
    centre = wanted == 1
    focus = settings.focus_power
    missed = (1 - heat).pow(focus) * F.logsigmoid(raw)
    # Near a centre, a warm cell is only a small mistake.
    tolerance = (1 - wanted).pow(settings.empty_power)
    invented = tolerance * heat.pow(focus) * F.logsigmoid(-raw)
    return -torch.where(centre, missed, invented).sum() / count


def box_error(found: Tensor, true: Tensor) -> Tensor:
    """Compute 1 minus the generalised overlap of each pair of boxes.

    Args:
        found: Corners given by the network (M, 4).
        true: True corners (M, 4).

    Returns:
        Error of each pair (M,), from 0 (perfect) to 2 (far away).
    """
    low = torch.maximum(found[:, :2], true[:, :2])
    high = torch.minimum(found[:, 2:], true[:, 2:])
    shared = (high - low).clamp(min=0).prod(1)
    outer_low = torch.minimum(found[:, :2], true[:, :2])
    outer_high = torch.maximum(found[:, 2:], true[:, 2:])
    outer = (outer_high - outer_low).prod(1).clamp(min=1e-6)
    areas = [(box[:, 2:] - box[:, :2]).prod(1) for box in (found, true)]
    union = (areas[0] + areas[1] - shared).clamp(min=1e-6)
    return 1 - shared / union + (outer - union) / outer


class DetectionLoss(nn.Module):
    """Add the four errors of the network."""

    def __init__(self, settings: LossConfig) -> None:
        """Store the settings.

        Args:
            settings: Importance and shape of each error.
        """
        parts = (
            settings.heat,
            settings.size,
            settings.offset,
            settings.class_,
        )
        super().__init__()
        self.settings = settings
        self.register_buffer("importance", torch.tensor(parts))

    def reading_places(
        self, detector: Detector, places: Tensor, boxes: Tensor
    ) -> Tensor:
        """Choose where the classifier looks for the class of each cell.

        During the training, "box_jitter" moves these places a little. The
        classifier then learns to forgive a box that is not exact.

        Args:
            detector: Detector that made the features.
            places: Numbers of the cells (M,).
            boxes: True corners (M, 4) of the object of each cell.

        Returns:
            Horizontal and vertical positions (M, 2), between 0 and 1.
        """
        centres = detector.postprocessor.centres(places)
        jitter = self.settings.box_jitter
        moves = centres
        if jitter == 0 or not detector.training:
            return centres
        moves = (2 * torch.rand_like(centres) - 1) * jitter
        moves = moves * (boxes[:, 2:] - boxes[:, :2])
        centres = centres + moves / detector.postprocessor.input_size
        return centres.clamp(0, 1 - 1e-4)

    def cell_errors(
        self,
        detector: Detector,
        features: Features,
        targets: Targets,
        truth: tuple[Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute the size, offset and class errors of the chosen cells.

        Args:
            detector: Detector that made the features.
            features: Result of the network.
            targets: Wanted answers.
            truth: Corners (n, 4) in the square, labels (n,) and image
                numbers (n,) of the true boxes.

        Returns:
            Three errors for each chosen cell (M,).
        """
        boxes, labels, owners = (part[targets.objects] for part in truth)
        cells = detector.postprocessor.cells[targets.places]
        values = features.flat()[owners, 1:, targets.places].float()
        middle = (boxes[:, :2] + boxes[:, 2:]) / 2
        offset = (middle - cells[:, :2]) / cells[:, 2:]
        centres = self.reading_places(detector, targets.places, boxes)
        names = detector.classifier(features, owners, centres)
        return (
            box_error(cells_to_boxes(values, cells), boxes),
            (values[:, 2:] - offset).abs().sum(1),
            F.cross_entropy(
                names,
                labels,
                reduction="none",
                label_smoothing=self.settings.label_smoothing,
            ),
        )

    def forward(
        self,
        detector: Detector,
        features: Features,
        truth: tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        """Compare the answers of the network with the true boxes.

        Args:
            detector: Detector that made the features.
            features: Result of the network.
            truth: Corners (n, 4) in the square, labels (n,) and image
                numbers (n,) of the true boxes.

        Returns:
            Five numbers, in the order of LOSS_NAMES.
        """
        boxes, _, owners = truth
        batch = len(features.grids[0])
        targets = build_targets(boxes, owners, batch, detector, self.settings)
        count = max(len(boxes), 1)
        raw = features.flat()[:, 0].float()
        errors = self.cell_errors(detector, features, targets, truth)
        means = [(error * targets.weights).sum() / count for error in errors]
        heat = heat_error(raw, targets.heat, count, self.settings)
        parts = torch.stack((heat, *means))
        return torch.cat(((parts * self.importance).sum()[None], parts))
