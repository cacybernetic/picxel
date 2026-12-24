"""The picxel detector: preprocessor, network, classifier, postprocessor.

A batch of RGB images enters on the left, and the boxes leave on the right:

    images       channels          features            best cells    boxes
    +-----+     +-----------+     +--------------+     +-------+    +-------+
    | RGB | --> | 0. shape  | --> | small  80x80 | --> | class | -> | x1 y1 |
    |     |     | 1. colour |     | medium 40x40 |     | of an |    | x2 y2 |
    +-----+     | 640 x 640 |     | large  20x20 |     | object|    | score |
                +-----------+     +--------------+     +-------+    +-------+
     Preprocessor           Network            Classifier    Postprocessor

The network is a feature pyramid (FPN): it has one grid for the small objects,
one for the medium objects and one for the large objects.

The class is only computed for the best cells of the grids. A dense class map
would cost about as much as the whole network.

Every step is a tensor operation, so the whole graph can be exported to ONNX.
"""

import copy
import warnings
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from picxel.prepare import Preprocessor, is_exporting

# The network divides the side of the channels by this number at its deepest.
DEEPEST_STEP = 64

# The first layer reads the channels by squares of 4 x 4 pixels.
FIRST_STEP = 4

# Side of a cell in the grids of small, medium and large objects, in pixels of
# the channels.
GRID_STEPS = (8, 16, 32)

# Each cell of a grid holds a heat, a size (2 values) and an offset (2).
CELL_VALUES = 5

# At the start, the heat is close to 0.01 and a box is about 7 cells wide.
FIRST_HEAT = -4.6
FIRST_SIZE = 2.0

# Before the sigmoid, this heat means exactly 0.
NO_HEAT = -10000.0

# The logarithm of a size stays between these limits, so it cannot explode.
SIZE_LIMITS = (-3.0, 5.0)


class Features(NamedTuple):
    """What the network says about a batch.

    Attributes:
        grids: Raw cell values (B, 5, G, G), for the small, the medium and the
            large objects. The five values are heat, width, height, x and y.
        levels: Three maps, from fine to deep, that describe the classes.
    """

    grids: tuple[Tensor, Tensor, Tensor]
    levels: tuple[Tensor, Tensor, Tensor]

    def flat(self) -> Tensor:
        """Place the cells of the three grids in one list (B, 5, N)."""
        return torch.cat([grid.flatten(2) for grid in self.grids], 2)


class Detections(NamedTuple):
    """The K best boxes of every image. A removed box has a score of 0.

    Attributes:
        boxes: Corners (B, K, 4) as (x1, y1, x2, y2), in source pixels.
        scores: Confidence (B, K), between 0 and 1.
        labels: Class numbers (B, K).
    """

    boxes: Tensor
    scores: Tensor
    labels: Tensor

    def move(self, device: torch.device) -> "Detections":
        """Return the same detections on another device."""
        return Detections(*(part.to(device) for part in self))


def conv_block(
    inputs: int,
    outputs: int,
    kernel: int = 1,
    stride: int = 1,
    groups: int = 1,
    normal: bool = True,
    active: bool = True,
) -> nn.Sequential:
    """Build a convolution, with or without a normalisation.

    Args:
        inputs: Number of input channels.
        outputs: Number of output channels.
        kernel: Side of the filter. With an even number, the filters stand
            side by side and need no border.
        stride: Step of the filter. A step of 2 halves the map.
        groups: Number of independent groups of channels.
        normal: Add a normalisation. It costs about as much time as the
            convolution, so the layers that can work without it have none.
        active: Add a ReLU at the end.

    Returns:
        The layers, in order.
    """
    border = kernel // 2 if kernel % 2 else 0
    layers = [
        nn.Conv2d(
            inputs, outputs, kernel, stride, border, 1, groups, not normal
        )
    ]
    if normal:
        layers.append(nn.BatchNorm2d(outputs))
    if active:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def filter_block(channels: int, kernel: int, stride: int = 1) -> nn.Sequential:
    """Build one light filter per channel, without any other layer.

    Args:
        channels: Number of channels.
        kernel: Side of the filters, an odd number.
        stride: Step of the filters.

    Returns:
        The layer.
    """
    return conv_block(
        channels, channels, kernel, stride, channels, False, False
    )


class MixUnit(nn.Module):
    """Improve half of the channels and keep the other half as it is.

        maps --+-- even channels --------------------------+-- join
               +-- odd channels --- 1x1 -- filter -- 1x1 --+

    A normal 1x1 convolution on all channels would cost twice as much. The
    next unit takes one channel out of two again, so the two halves mix.
    """

    def __init__(self, channels: int, kernel: int) -> None:
        """Build the layers of the second half.

        Args:
            channels: Number of channels, an even number.
            kernel: Side of the filter that looks at the neighbours.
        """
        half = channels // 2
        super().__init__()
        self.branch = nn.Sequential(
            conv_block(half, half),
            filter_block(half, kernel),
            conv_block(half, half),
        )

    def forward(self, maps: Tensor) -> Tensor:
        """Return maps of the same shape (B, C, H, W)."""
        return torch.cat((maps[:, ::2], self.branch(maps[:, 1::2])), 1)


class Network(nn.Module):
    """Find where the objects are and how large they are.

    The network goes down to see wide, then comes back up to see precisely.
    The numbers below are the sides of its maps for the usual input, 640 x 640.
    The first layer reads the 640 x 640 pixels directly, 4 x 4 at a time, and
    no smaller copy of the image is ever made:

        down                                up (feature pyramid)
        640 --> first 160 --> stem 80
                                |
                              stage 40 ---> + fine 40 ----> grid 80, small
                                |           ^
                              stage 20 ---> + middle 20 --> grid 40, medium
                                |           ^
                              stage 10 ---> + deep 10 ----> grid 20, large

    Each cell of a pyramid map describes 2 x 2 cells of its grid. The grids
    are therefore twice as fine as the maps, at no cost.
    """

    def __init__(
        self,
        widths: tuple[int, ...] = (24, 32, 64, 96),
        depths: tuple[int, ...] = (1, 2, 2),
        kernels: tuple[int, ...] = (3, 5, 5),
        first_width: int = 8,
        neck_kernel: int = 5,
        shrink_kernel: int = 5,
    ) -> None:
        """Build the layers.

        Args:
            widths: Channels of the stem and of the three stages. The pyramid
                has as many channels as the first stage.
            depths: Number of mixing units in each of the three stages.
            kernels: Side of the filters of these units, in each stage.
            first_width: Channels of the first layer, on the largest maps.
            neck_kernel: Side of the filters of the pyramid.
            shrink_kernel: Side of the filters that halve the maps.
        """
        stem, fine, middle, deep = widths
        super().__init__()
        self.stem = nn.Sequential(
            conv_block(2, first_width, FIRST_STEP, FIRST_STEP, normal=False),
            filter_block(first_width, 3, 2),
            conv_block(first_width, stem),
        )
        self.stages = nn.ModuleList(
            nn.Sequential(
                filter_block(inputs, shrink_kernel, 2),
                conv_block(inputs, outputs),
                *(MixUnit(outputs, kernel) for _ in range(depth)),
            )
            for inputs, outputs, depth, kernel in zip(
                widths, widths[1:], depths, kernels
            )
        )
        self.from_deep = conv_block(deep, fine)
        self.from_middle = conv_block(middle, fine)
        self.joins = nn.ModuleList(
            MixUnit(fine, neck_kernel) for _ in GRID_STEPS
        )
        self.heads = nn.ModuleList(
            nn.Conv2d(fine, CELL_VALUES * 4, 1) for _ in GRID_STEPS
        )
        self.to_grid = nn.PixelShuffle(2)
        self.set_first_values()

    def set_first_values(self) -> None:
        """Start with an almost empty heat and with boxes of a common size."""
        for head in self.heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            # Four channels become one map, so each value has four starts.
            nn.init.constant_(head.bias[:4], FIRST_HEAT)
            nn.init.constant_(head.bias[4:12], FIRST_SIZE)

    def forward(self, channels: Tensor) -> Features:
        """Read the two channels of the preprocessor.

        Args:
            channels: Shape and colour channels (B, 2, S, S).

        Returns:
            Three grids of sides S / 8, S / 16 and S / 32, and the maps for
            the classes.
        """
        fine = self.stages[0](self.stem(channels))
        middle = self.stages[1](fine)
        deep = self.stages[2](middle)
        large = self.joins[2](self.from_deep(deep))
        wide = F.interpolate(large, scale_factor=2.0)
        medium = self.joins[1](self.from_middle(middle) + wide)
        near = F.interpolate(medium, scale_factor=2.0)
        small = self.joins[0](fine + near)
        grids = tuple(
            self.to_grid(head(level))
            for head, level in zip(self.heads, (small, medium, large))
        )
        return Features(grids, (small, middle, deep))


class Classifier(nn.Module):
    """Name the object that stands on a chosen cell of the grid."""

    def __init__(
        self, widths: tuple[int, ...], hidden: int, class_count: int
    ) -> None:
        """Build the two layers.

        Args:
            widths: Channels of the fine, middle and deep maps.
            hidden: Number of values between the two layers.
            class_count: Number of classes.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(sum(widths), hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, class_count),
        )

    def forward(
        self, features: Features, owners: Tensor, centres: Tensor
    ) -> Tensor:
        """Read the three maps at each cell and compute the class scores.

        Args:
            features: Result of the network.
            owners: Number of the image of each cell (N,).
            centres: Centre of each cell (N, 2) as (x, y), given as shares of
                the side of the square, between 0 and 1.

        Returns:
            Raw class scores (N, class_count).
        """
        places = centres.long()
        parts = []
        for level in features.levels:
            places = (centres * level.shape[2]).long()
            parts.append(level[owners, :, places[:, 1], places[:, 0]])
        return self.layers(torch.cat(parts, 1).float())


def list_cells(side: int, steps: tuple[int, ...]) -> Tensor:
    """Describe the cells of all the grids, in the order of `Features.flat`.

    Args:
        side: Side of the square, in pixels.
        steps: Side of a cell in each grid, in pixels.

    Returns:
        Left side, top side and length of each cell (N, 3), in pixels.
    """
    rows = [
        (left, top, step)
        for step in steps
        for top in range(0, side, step)
        for left in range(0, side, step)
    ]
    return torch.tensor(rows, dtype=torch.float32)


def cells_to_boxes(values: Tensor, cells: Tensor) -> Tensor:
    """Turn the values of some cells into boxes.

    Args:
        values: Width, height, x and y values (N, 4), as the network gives
            them. The width and the height are logarithms.
        cells: Left side, top side and length of each cell (N, 3), in pixels.

    Returns:
        Corners (N, 4) as (x1, y1, x2, y2), in pixels of the resized square.
    """
    length = cells[:, 2:]
    centres = cells[:, :2] + values[:, 2:] * length
    halves = values[:, :2].clamp(*SIZE_LIMITS).exp() * length / 2
    return torch.cat((centres - halves, centres + halves), 1)


def hottest_neighbours(heat: Tensor) -> Tensor:
    """Find the largest value among each cell and its eight neighbours.

    Three rows are compared first, then three columns. This needs 4
    comparisons for each cell instead of 8.

    Args:
        heat: Maps of shape (B, 1, G, G).

    Returns:
        Largest values (B, 1, G, G).
    """
    wide = F.pad(heat, (1, 1, 1, 1), value=NO_HEAT)
    rows = torch.maximum(wide[..., :-2, :], wide[..., 1:-1, :])
    rows = torch.maximum(rows, wide[..., 2:, :])
    columns = torch.maximum(rows[..., :-2], rows[..., 1:-1])
    return torch.maximum(columns, rows[..., 2:])


def pair_overlaps(first: Tensor, second: Tensor) -> Tensor:
    """Compute the overlap of every pair of boxes, image by image.

    Args:
        first: Corners (..., N, 4).
        second: Corners (..., M, 4).

    Returns:
        Shared area divided by total area (..., N, M), between 0 and 1.
    """
    left = first[..., :, None, :]
    right = second[..., None, :, :]
    low = torch.maximum(left[..., :2], right[..., :2])
    high = torch.minimum(left[..., 2:], right[..., 2:])
    shared = (high - low).clamp(min=0).prod(-1)
    left_area = (left[..., 2:] - left[..., :2]).clamp(min=0).prod(-1)
    right_area = (right[..., 2:] - right[..., :2]).clamp(min=0).prod(-1)
    return shared / (left_area + right_area - shared).clamp(min=1e-6)


class Postprocessor(nn.Module):
    """Turn the features of the network into final boxes.

        hottest cells --> class and box --> non-maximal suppression --> boxes

    The module has no trainable parameter.
    """

    def __init__(
        self,
        input_size: int = 640,
        steps: tuple[int, ...] = GRID_STEPS,
        max_detections: int = 100,
        overlap_limit: float = 0.6,
        suppression_rounds: int = 5,
    ) -> None:
        """Store the settings and the table of the cells.

        Args:
            input_size: Side of the resized square, in pixels.
            steps: Side of a cell in each grid, in pixels of the square.
            max_detections: Number of boxes that each image receives.
            overlap_limit: Two boxes of one class that overlap more than this
                describe the same object, so the weaker one is removed.
            suppression_rounds: Rounds of the non-maximal suppression. The
                result equals the usual box by box algorithm, unless a longer
                chain of boxes exists where each box covers the next one.
        """
        super().__init__()
        self.input_size = input_size
        self.steps = steps
        self.max_detections = max_detections
        self.overlap_limit = overlap_limit
        self.suppression_rounds = suppression_rounds
        cells = list_cells(input_size, steps)
        self.register_buffer("cells", cells, persistent=False)

    def centres(self, places: Tensor) -> Tensor:
        """Give the centres of some cells, as shares of the square.

        Args:
            places: Numbers of the cells (N,).

        Returns:
            Horizontal and vertical positions (N, 2), between 0 and 1.
        """
        cells = self.cells[places]
        return (cells[:, :2] + cells[:, 2:] / 2) / self.input_size

    def find_peaks(self, grids: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        """Find the cells that are hotter than their eight neighbours.

        Args:
            grids: Raw cell values (B, 5, G, G) of each grid.

        Returns:
            The heat (B, K) and the number (B, K) of the K best cells.
        """
        heats = [grid[:, :1].float() for grid in grids]
        peaks = [
            torch.where(heat == hottest_neighbours(heat), heat, NO_HEAT)
            for heat in heats
        ]
        flat = torch.cat([peak.flatten(1) for peak in peaks], 1)
        best, places = flat.topk(self.max_detections, 1)
        # Only the chosen cells need a heat between 0 and 1.
        return best.sigmoid(), places

    def non_maximal_suppression(self, detections: Detections) -> Tensor:
        """Give a score of 0 to each box that repeats a stronger kept box.

        The usual algorithm reads the boxes one by one, which a tensor graph
        does badly. Here, all the pairs are compared at once, in rounds:

            round 1   every box removes the weaker boxes that it covers
            round 2   a box that was removed no longer removes the others
            ...       the answer soon stops changing

        Args:
            detections: Boxes, scores and labels of the batch.

        Returns:
            The new scores (B, K).
        """
        boxes, scores, labels = detections
        ranks = scores.argsort(1, descending=True).argsort(1)
        stronger = ranks[:, None, :] < ranks[:, :, None]
        same_class = labels[:, None, :] == labels[:, :, None]
        close = pair_overlaps(boxes, boxes) > self.overlap_limit
        covers = (stronger & same_class & close).float()
        kept = torch.ones_like(scores)[..., None]
        for _ in range(self.suppression_rounds):
            # The product counts the kept boxes that cover each box.
            kept = (torch.matmul(covers, kept) == 0).float()
        return scores * kept[..., 0]

    def to_source(
        self, boxes: Tensor, scale: Tensor, margin: Tensor, sizes: Tensor
    ) -> Tensor:
        """Move boxes from the resized square back to the source images.

        Args:
            boxes: Corners (B, K, 4) in the square.
            scale: Scale of each image (B, 1).
            margin: Top and left margins of each image (B, 2).
            sizes: Height and width of each image (B, 2).

        Returns:
            Corners (B, K, 4) in source pixels, inside the image.
        """
        # Sizes are (height, width), but corners are (x, y, x, y).
        shift = margin.flip(1).repeat(1, 2)[:, None]
        limit = sizes.flip(1).repeat(1, 2)[:, None].to(boxes.dtype)
        moved = (boxes - shift) / scale[..., None]
        return torch.minimum(moved.clamp(min=0), limit)

    def forward(
        self,
        features: Features,
        classifier: Classifier,
        geometry: tuple[Tensor, Tensor],
        sizes: Tensor,
    ) -> Detections:
        """Choose the best cells, name them and place their boxes.

        Args:
            features: Result of the network.
            classifier: Module that names the chosen cells.
            geometry: Scales and margins given by the preprocessor.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            The boxes, the scores and the labels of the batch.
        """
        heat, chosen = self.find_peaks(features.grids)
        # "shape" keeps the batch size free in the ONNX graph, "len" does not.
        images = torch.arange(chosen.shape[0], device=chosen.device)[:, None]
        owners = images.expand_as(chosen).reshape(-1)
        places = chosen.view(-1)
        values = features.flat()[owners, 1:, places].float()
        square = cells_to_boxes(values, self.cells[places])
        names = classifier(features, owners, self.centres(places))
        chances, labels = names.softmax(1).max(1)
        boxes = self.to_source(square.view(*heat.shape, 4), *geometry, sizes)
        scores = heat * chances.view(heat.shape)
        found = Detections(boxes, scores, labels.view(heat.shape))
        return found._replace(scores=self.non_maximal_suppression(found))


class Detector(nn.Module):
    """The complete detector, from the pixels to the boxes."""

    def __init__(
        self,
        preprocessor: Preprocessor,
        network: Network,
        classifier: Classifier,
        postprocessor: Postprocessor,
    ) -> None:
        """Join the four parts.

        Args:
            preprocessor: It builds the shape and colour channels.
            network: It finds the places and the sizes of the objects.
            classifier: It names the objects.
            postprocessor: It builds the final boxes.
        """
        side = preprocessor.input_size // preprocessor.reduction
        super().__init__()
        if side % DEEPEST_STEP:
            raise ValueError(
                f"input_size / reduction must be a multiple of {DEEPEST_STEP}."
            )
        self.preprocessor = preprocessor
        self.network = network
        self.classifier = classifier
        self.postprocessor = postprocessor

    def fuse(self) -> "FastDetector":
        """Return a faster copy, which can detect but cannot learn."""
        return FastDetector(merge_layers(self))

    def read_channels(self, channels: Tensor) -> Features:
        """Run the network.

        Args:
            channels: Shape and colour channels (B, 2, S, S).

        Returns:
            What the network says about the batch.
        """
        return self.network(channels)

    def decode(self, features: Features, sizes: Tensor) -> Detections:
        """Turn the features into boxes.

        Args:
            features: Result of the network.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            The boxes, the scores and the labels of the batch.
        """
        geometry = self.preprocessor.geometry(sizes)
        return self.postprocessor(features, self.classifier, geometry, sizes)

    def forward(self, images: Tensor, sizes: Tensor) -> Detections:
        """Detect the objects of a batch.

        Args:
            images: RGB batch (B, 3, H, W) with values from 0 to 255.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            The boxes, the scores and the labels of the batch.
        """
        channels = self.preprocessor(images, sizes)
        return self.decode(self.read_channels(channels), sizes)


def merge_layers(detector: Detector) -> Detector:
    """Copy a detector and join each normalisation to its convolution.

    In a trained network, a normalisation is only a multiplication and an
    addition. Both can join the convolution that comes before, and the result
    stays the same.

    Args:
        detector: Detector to copy.

    Returns:
        A copy that can detect but cannot learn.
    """
    merged = copy.deepcopy(detector).eval()
    for block in merged.modules():
        if not isinstance(block, nn.Sequential) or len(block) < 2:
            continue
        if isinstance(block[1], nn.BatchNorm2d):
            block[0] = fuse_conv_bn_eval(block[0], block[1])
            block[1] = nn.Identity()
    return merged.requires_grad_(False)


def record(function: Callable, *example: object) -> Callable:
    """Record the operations of a function, to repeat them without Python.

    Python needs some time between two operations. With only one image, this
    lost time is about as long as a quarter of the calculation.

    Args:
        function: Function that makes the same operations for every batch.
        example: Values that the function receives during the recording.

    Returns:
        The recorded function. It gives simple tuples.
    """
    with warnings.catch_warnings(), torch.no_grad():
        # PyTorch announces that this tool will leave one day. The version
        # written in requirements.txt still has it.
        warnings.simplefilter("ignore")
        # PyTorch refuses the method of a module, but not a function around it.
        return torch.jit.trace(
            lambda *values: function(*values), example, check_trace=False
        )


class FastDetector(Detector):
    """A detector that only detects, as fast as possible.

    Its network and its postprocessor are recorded once, then repeated. The
    ONNX export still reads the normal operations. The device must be chosen
    before, because the recorded operations keep it.
    """

    def __init__(self, detector: Detector) -> None:
        """Record the operations with an empty image.

        Args:
            detector: Detector that will not learn any more, on its device.
        """
        preprocessor = detector.preprocessor
        side = preprocessor.input_size // preprocessor.reduction
        device = preprocessor.opponent.device
        sizes = torch.tensor([[side, side]], device=device)
        channels = torch.zeros(1, 2, side, side, device=device)
        channels = channels.contiguous(memory_format=torch.channels_last)
        super().__init__(*detector.children())
        self.eval()
        self.recorded_network = record(super().read_channels, channels)
        self.recorded_decode = record(
            self.decode_tuple, self.recorded_network(channels), sizes
        )

    def decode_tuple(self, features: tuple, sizes: Tensor) -> Detections:
        """Turn features without names into boxes.

        Args:
            features: The two fields of `Features`, in order.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            The boxes, the scores and the labels of the batch.
        """
        return super().decode(Features(*features), sizes)

    def read_channels(self, channels: Tensor) -> Features:
        """Run the recorded network. See `Detector.read_channels`."""
        if is_exporting():
            return super().read_channels(channels)
        return Features(*self.recorded_network(channels))

    def decode(self, features: Features, sizes: Tensor) -> Detections:
        """Run the recorded postprocessor. See `Detector.decode`."""
        if is_exporting():
            return super().decode(features, sizes)
        return Detections(*self.recorded_decode(tuple(features), sizes))


def build_detector(
    class_count: int,
    preprocess: dict,
    network: dict,
    hidden: int,
    postprocess: dict,
) -> Detector:
    """Build a detector from its settings.

    Args:
        class_count: Number of classes.
        preprocess: Arguments of `Preprocessor`.
        network: Arguments of `Network`.
        hidden: Size of the hidden layer of the classifier.
        postprocess: Arguments of `Postprocessor`, without the cells.

    Returns:
        A detector with fresh weights.
    """
    preprocessor = Preprocessor(**preprocess)
    steps = tuple(step * preprocessor.reduction for step in GRID_STEPS)
    # The fused fine map keeps the width of the first stage.
    widths = network["widths"][1:]
    detector = Detector(
        preprocessor,
        Network(**network),
        Classifier(widths, hidden, class_count),
        Postprocessor(preprocessor.input_size, steps, **postprocess),
    )
    # The channels of a pixel are neighbours in the memory. The convolutions
    # are then about twice as fast on a processor, with the same result.
    return detector.to(memory_format=torch.channels_last)
