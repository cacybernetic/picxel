"""The picxel detector, from the pixels to the boxes.

A batch of RGB images goes through six parts, one after the other:

    RGB images
        |
    Preprocessor      shape and colour channels, 640 x 640
        |
    Backbone          three maps of the image, from fine to deep
        |
    Neck              the three maps help each other (FPN)
        |
    BoxRegressor      heat and bounding box of each cell of three grids
        |
    Classifier        class of the best cells only
        |
    Postprocessor     non-maximal suppression, then the final boxes

The class is only computed for the best cells of the grids. A dense class map
would cost about as much as the whole network.

Every step is a tensor operation, so the whole graph can be exported to ONNX.

This file contains every part, in the order of the drawing. The preprocessor
comes first, with the functions that make it fast on a processor.
"""

import copy
import math
import warnings
from typing import Callable, List, NamedTuple, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

# Each row builds one plane from red, green and blue. The planes are the grey
# level, the red-green difference and the yellow-blue difference.
OPPONENT_WEIGHTS = (
    (0.299, 0.587, 0.114),
    (1.0, -1.0, 0.0),
    (0.5, 0.5, -1.0),
)

# One grid for the small objects, one for the medium and one for the large.
GRID_COUNT = 3

# Each cell of a grid holds a heat, a size (2 values) and an offset (2).
CELL_VALUES = 5

# Before the sigmoid, this heat means exactly 0.
NO_HEAT = -10000.0

# The logarithm of a size stays between these limits, so it cannot explode.
SIZE_LIMITS = (-3.0, 5.0)


# -----------------------------------------------------------------------------
# Part 1. The preprocessor.
#
#   images --> letterbox --> grey level ----------> Sobel, limit --> shape
#              640 x 640 --> colour differences --> distance ------> colour
#
# There are two ways to make the same calculation, and a test compares them:
#
#   1. `Preprocessor.build_with_tensors` treats the whole batch at once. It
#      serves the ONNX export and the graphics cards.
#   2. `build_batch` cuts the image in strips. It serves the processors, where
#      it is about ten times faster.
#
# A processor is fast when its numbers stay in its small and near memory, the
# cache. A whole image of 640 x 640 is too large for it, so the image is cut in
# strips of a few rows. Nothing is reduced: every pixel is still used.
#
#   image 640 x 640        strips            cores
#   +--------------+      +------+
#   |              |      |  1   | -------> core 1
#   |              | ---> |  2   | -------> core 2    each core reuses its
#   |              |      |  3   | -------> core 3    own working memory
#   +--------------+      | ...  | -------> ...
#                         +------+
#
# An image needs three passes, because each limit depends on a mean:
#
#   1. the mean colour      2. the edges and the distances to this colour
#   3. the two limits, then the writing of the channels
#
# TorchScript compiles the functions of the strips. The cores can then work at
# the same time, which Python alone does not allow.
# -----------------------------------------------------------------------------


class Picture(NamedTuple):
    """One image and its place in the square.

    Attributes:
        pixels: RGB image (3, h, w), without any band. An image to resize
            may keep the empty part of its batch, which is never read.
        rows: Row to read in the image, for each row of the resized image.
        columns: Column to read, for each column of the resized image.
        top: Rows of the grey band above the image.
        left: Columns of the grey band on the left of the image.
        whole: True when the image already has the right size. It is then
            copied without any resizing, so it loses neither time nor quality.
    """

    pixels: Tensor
    rows: Tensor
    columns: Tensor
    top: int
    left: int
    whole: bool


class Room(NamedTuple):
    """Working memory of one core, for one strip of h rows.

    Asking the system for new memory, or cutting it again for each strip, costs
    more time than the calculations. The memory and its parts are therefore
    prepared once, by `make_room`.

    The rows of a strip are glued in one long line. In this line, the next
    value is the neighbour on the right, and the value one row further is the
    neighbour below. The two last values of each row have no neighbour on the
    right, so the parts called "useful" leave them out.

    Attributes:
        strip: Three colours (3, h + 2, S + 2), with one more pixel on every
            side.
        border: Its first and last columns.
        beside: The columns that are just inside the border.
        colours: The same three colours as lines, and a line of ones.
        planes: Grey level and colour differences, as three lines.
        plane_rows: The planes, seen from three rows in a row.
        sums: Sums of three rows.
        sum_columns: These sums, seen from three columns in a row.
        blurred: Sums of 3 x 3 pixels.
        blurred_planes: The three lines of these sums.
        total: Distance to the mean colour.
        useful_total: The distances of the pixels of the strip (h, S).
        greys: Grey level, seen from two columns in a row.
        pairs: Sums of two columns.
        pair_rows: These sums, seen from two rows in a row.
        boxes: Sums of 2 x 2 pixels.
        corners: The boxes at the top left, bottom right, top right and bottom
            left of each pixel.
        slopes: The two differences between opposite corners.
        useful_slope: The strength of the pixels of the strip (h, S).
    """

    strip: Tensor
    border: Tensor
    beside: Tensor
    colours: Tensor
    planes: Tensor
    plane_rows: Tuple[Tensor, Tensor, Tensor]
    sums: Tensor
    sum_columns: Tuple[Tensor, Tensor, Tensor]
    blurred: Tensor
    blurred_planes: Tuple[Tensor, Tensor, Tensor]
    total: Tensor
    useful_total: Tensor
    greys: Tuple[Tensor, Tensor]
    pairs: Tensor
    pair_rows: Tuple[Tensor, Tensor]
    boxes: Tensor
    corners: Tuple[Tensor, Tensor, Tensor, Tensor]
    slopes: Tuple[Tensor, Tensor]
    useful_slope: Tensor


class Memory(NamedTuple):
    """Working memory of all the cores.

    Attributes:
        rooms: Memory for the filters of each core.
        stores: Edges and distances of one image (cores, 2, S, S).
        images: Place for one resized image (cores, 3, S * S).
    """

    rooms: List[Room]
    stores: Tensor
    images: Tensor


class Rules(NamedTuple):
    """Settings of the channels.

    Attributes:
        colours: Weights (3, 3) that build the grey level and the two colour
            differences from red, green and blue.
        edge_factor: Limit of the edges, times their mean strength.
        colour_factor: Limit of the distances, times their mean.
        colour_floor: Smallest limit of the distances.
        band_level: Grey level of the bands, from 0 to 255.
    """

    colours: Tensor
    edge_factor: float
    colour_factor: float
    colour_floor: float
    band_level: float


def blend(first: Tensor, second: Tensor, share: Tensor) -> None:
    """Mix two neighbours, and write the result in the second one.

    Args:
        first: Values of the first neighbour.
        second: Values of the second neighbour. They are replaced.
        share: Importance of the second neighbour, between 0 and 1.
    """
    second.sub_(first).mul_(share).add_(first)


def resize_rows(
    pixels: Tensor, rows: Tensor, codes: Tensor, room: Tensor
) -> Tensor:
    """Read some rows between the rows of an image.

    Args:
        pixels: Source image (3, h, w).
        rows: Positions of the rows to read (n,).
        codes: Working memory (3, n, w), of the same type as the image.
        room: Working memory (2, 3, n, w) of real numbers.

    Returns:
        The rows (3, n, w), inside the working memory.
    """
    lower = rows.floor()
    for place, near in enumerate((lower, rows.ceil())):
        torch.index_select(pixels, 1, near.long(), out=codes)
        room[place].copy_(codes)
    blend(room[0], room[1], (rows - lower)[:, None])
    return room[1]


def find_image_rows(
    strips: List[Tuple[int, int]], top: int, height: int
) -> List[Tuple[int, int]]:
    """Find the rows of the image that each strip contains.

    Args:
        strips: First and last row of each strip, in the square.
        top: Rows of the grey band above the image.
        height: Number of rows of the resized image.

    Returns:
        First and last row in the resized image. A strip that only contains
        the grey bands is left out.
    """
    inside: List[Tuple[int, int]] = []
    for first, last in strips:
        if max(first, top) < min(last, top + height):
            inside.append((max(first - top, 0), min(last - top, height)))
    return inside


def resize_strips(
    picture: Picture, strips: List[Tuple[int, int]], resized: Tensor
) -> None:
    """Resize some rows of an image that does not have the right size.

    Args:
        picture: Image to resize.
        strips: First and last row of each strip, in the square.
        resized: Resized image (3, H, W) to complete.
    """
    pixels, columns = picture.pixels, picture.columns
    height, width = strips[0][1] - strips[0][0], pixels.shape[2]
    codes = torch.empty((3, height, width), dtype=pixels.dtype)
    room = torch.empty(2, 3, height, width)
    before = torch.empty(3, height, len(columns))
    left = columns.floor().long().expand(3, height, -1).contiguous()
    right = columns.ceil().long().expand(3, height, -1).contiguous()
    share = columns - columns.floor()
    count, rows, part = 0, resized, resized
    for first, last in find_image_rows(strips, picture.top, resized.shape[1]):
        count, part = last - first, resized[:, first:last]
        rows = resize_rows(
            pixels,
            picture.rows[first:last],
            codes[:, :count],
            room[:, :, :count],
        )
        torch.gather(rows, 2, left[:, :count], out=before[:, :count])
        torch.gather(rows, 2, right[:, :count], out=part)
        blend(before[:, :count], part, share)


def read_strip(
    picture: Picture, first: int, band_level: float, room: Room
) -> None:
    """Copy one strip of the square, with one more pixel on every side.

    Args:
        picture: Image of the right size.
        first: First row of the strip, in the square.
        band_level: Grey level of the bands.
        room: Working memory that receives the strip.
    """
    strip = room.strip
    height, width = picture.pixels.shape[1:]
    rows, side = strip.shape[1], strip.shape[2] - 2
    shift = first - 1
    start = max(shift, picture.top)
    end = min(shift + rows, picture.top + height)
    left = picture.left + 1
    if height < side or width < side:
        strip.fill_(band_level)
    if start < end:
        strip[:, start - shift : end - shift, left : left + width].copy_(
            picture.pixels[:, start - picture.top : end - picture.top]
        )
    # Outside the square, each pixel repeats its nearest neighbour.
    if first == 0:
        strip[:, 0].copy_(strip[:, 1])
    if shift + rows > side:
        strip[:, -1].copy_(strip[:, -2])
    room.border.copy_(room.beside)


def measure_edges(room: Room, edges: Tensor) -> None:
    """Compute the strength of the Sobel filter on one strip.

    The usual strength adds the absolute values of two filters. It equals
    twice the larger difference between the opposite corners of the pixel,
    where a corner is a sum of 2 x 2 pixels:

        A B      A and B are such corners. The strength is
         x       2 x max(|D - A|, |B - C|). The factor 2 is left out, because
        C D      the limit of the edges follows their mean.

    Args:
        room: Working memory, which contains the grey level.
        edges: Strength (h, S) to fill.
    """
    left, right = room.greys
    above, below = room.pair_rows
    top_left, bottom_right, top_right, bottom_left = room.corners
    first, second = room.slopes
    torch.add(left, right, out=room.pairs)
    torch.add(above, below, out=room.boxes)
    torch.sub(bottom_right, top_left, out=first)
    torch.sub(top_right, bottom_left, out=second)
    torch.maximum(first.abs_(), second.abs_(), out=first)
    edges.copy_(room.useful_slope)


def measure_distances(room: Room, distances: Tensor) -> None:
    """Compute how far each pixel of a strip is from the mean colour.

    Args:
        room: Working memory, which contains the planes minus their mean.
        distances: Distances (h, S) to fill.
    """
    above, middle, below = room.plane_rows
    left, centre, right = room.sum_columns
    grey, red_green, yellow_blue = room.blurred_planes
    # Three rows, then three columns: 4 additions for a blur of 9 pixels.
    torch.add(above, middle, out=room.sums)
    room.sums.add_(below)
    torch.add(left, centre, out=room.blurred)
    room.blurred.add_(right).abs_()
    torch.add(grey, red_green, out=room.total)
    room.total.add_(yellow_blue)
    distances.copy_(room.useful_total)


def measure_strips(
    picture: Picture,
    strips: List[Tuple[int, int]],
    rules: Rules,
    mixer: Tensor,
    room: Room,
    store: Tensor,
) -> Tensor:
    """Compute the edges and the distances of some strips.

    Args:
        picture: Image of the right size.
        strips: First and last row of each strip, in the square.
        rules: Settings of the channels.
        mixer: Weights (3, 4) that build the planes from red, green, blue and
            one. The last column removes the mean.
        room: Working memory of the core.
        store: Edges and distances (2, S, S) to complete.

    Returns:
        Sum of the edges and sum of the distances (2,).
    """
    totals = torch.zeros(2)
    part = store
    for first, last in strips:
        part = store[:, first:last]
        read_strip(picture, first, rules.band_level, room)
        torch.mm(mixer, room.colours, out=room.planes)
        measure_edges(room, part[0])
        measure_distances(room, part[1])
        totals += part.sum((1, 2))
    return totals


def write_strips(
    strips: List[Tuple[int, int]],
    store: Tensor,
    edge_limit: Tensor,
    colour_scale: Tensor,
    channels: Tensor,
) -> None:
    """Apply the two limits and write the channels side by side.

    Args:
        strips: First and last row of each strip, in the square.
        store: Edges and distances (2, S, S). They are changed.
        edge_limit: An edge is kept above this strength.
        colour_scale: Number that multiplies the distances.
        channels: Channels (S, S) to complete. A complex number holds the
            two channels of a pixel, which is the fastest way to write them
            side by side.
    """
    edges, distances = store[0], store[1]
    for first, last in strips:
        edges = store[0, first:last]
        distances = store[1, first:last]
        edges.gt_(edge_limit)
        distances.mul_(colour_scale).clamp_(max=1.0)
        torch.complex(edges, distances, out=channels[first:last])


def wait_all(tasks: List[torch.jit.Future[None]]) -> None:
    """Wait until every core has finished.

    Args:
        tasks: Work given to the cores.
    """
    for task in tasks:
        torch.jit.wait(task)


def add_all(tasks: List[torch.jit.Future[Tensor]]) -> Tensor:
    """Wait until every core has finished, and add their results.

    Args:
        tasks: Work given to the cores.

    Returns:
        Sum of the results.
    """
    return torch.stack([torch.jit.wait(task) for task in tasks]).sum(0)


def cut_square(side: int, rows: int) -> List[Tuple[int, int]]:
    """Cut the square in strips.

    Args:
        side: Side of the square.
        rows: Number of rows in a strip.

    Returns:
        First row of each strip, and first row after it.
    """
    return [(first, first + rows) for first in range(0, side, rows)]


def share_out(
    parts: List[Tuple[int, int]], cores: int
) -> List[List[Tuple[int, int]]]:
    """Give about the same number of parts to each core.

    The parts of a core are neighbours, so each core reads its own region of
    the image.

    Args:
        parts: Strips or blocks of the square.
        cores: Number of cores.

    Returns:
        The parts of each core.
    """
    count = len(parts)
    return [
        parts[core * count // cores : (core + 1) * count // cores]
        for core in range(cores)
    ]


def resize_picture(
    picture: Picture, shares: List[List[Tuple[int, int]]], place: Tensor
) -> Picture:
    """Give the right size to an image that does not have it.

    Args:
        picture: Image and its place.
        shares: Strips of each core.
        place: Memory (3, S * S) that receives the resized image.

    Returns:
        The resized image, at the same place.
    """
    rows, columns = picture.rows, picture.columns
    size = len(rows) * len(columns)
    resized = place[:, :size].view(3, len(rows), len(columns))
    wait_all(
        [
            torch.jit.fork(resize_strips, picture, strips, resized)
            for strips in shares
        ]
    )
    return Picture(resized, rows, columns, picture.top, picture.left, True)


def make_mixer(picture: Picture, rules: Rules, area: int) -> Tensor:
    """Build the weights that give the planes minus their mean.

    Args:
        picture: Image of the right size.
        rules: Settings of the channels.
        area: Number of pixels in the square, with the grey bands.

    Returns:
        Weights (3, 4) for red, green, blue and one.
    """
    height, width = picture.pixels.shape[1:]
    kind = torch.float32
    total = rules.colours[0]
    # Whole numbers are added three times faster. With this limit, their sum
    # always fits in 32 bits.
    if picture.pixels.dtype == torch.uint8 and area < 8_000_000:
        kind = torch.int32
    total = picture.pixels.sum((1, 2), dtype=kind).float()
    total += rules.band_level * (area - height * width)
    mean = rules.colours.mv(total / area)
    return torch.cat((rules.colours, -mean[:, None]), 1)


def build_channels(
    picture: Picture,
    shares: List[List[Tuple[int, int]]],
    blocks: List[List[Tuple[int, int]]],
    rules: Rules,
    memory: Memory,
    channels: Tensor,
) -> None:
    """Build the channels of one image with one or several cores.

    Args:
        picture: Image and its place.
        shares: Strips of each core for the filters.
        blocks: Larger strips of each core for the writing.
        rules: Settings of the channels.
        memory: Working memory of these cores.
        channels: Channels (S, S) to fill, as complex numbers.
    """
    area = channels.numel()
    rooms, store = memory.rooms, memory.stores[0]
    mixer, means = store, store
    if not picture.whole:
        picture = resize_picture(picture, shares, memory.images[0])
    mixer = make_mixer(picture, rules, area)
    means = add_all(
        [
            torch.jit.fork(
                measure_strips,
                picture,
                strips,
                rules,
                mixer,
                rooms[core],
                store,
            )
            for core, strips in enumerate(shares)
        ]
    )
    # The blur adds 9 pixels, so the floor is also multiplied by 9.
    edge_limit = rules.edge_factor * means[0] / area
    scale = rules.colour_factor * means[1] / area + 9 * rules.colour_floor
    wait_all(
        [
            torch.jit.fork(
                write_strips, strips, store, edge_limit, 1 / scale, channels
            )
            for strips in blocks
        ]
    )


def build_several(
    pictures: List[Picture],
    shares: List[List[Tuple[int, int]]],
    blocks: List[List[Tuple[int, int]]],
    rules: Rules,
    memory: Memory,
    channels: Tensor,
) -> None:
    """Build the channels of several images, one after the other.

    Args:
        pictures: Images and their places.
        shares: Strips of each core for the filters.
        blocks: Larger strips of each core for the writing.
        rules: Settings of the channels.
        memory: Working memory of these cores.
        channels: Channels (B, S, S) to fill, as complex numbers.
    """
    for number, picture in enumerate(pictures):
        build_channels(
            picture, shares, blocks, rules, memory, channels[number]
        )


def compile_function(function: Callable) -> Callable:
    """Compile a function and those that it calls, without any warning.

    PyTorch announces that TorchScript will leave one day. The version written
    in requirements.txt still has it, and `Preprocessor` works without it.

    Args:
        function: Function to compile.

    Returns:
        The compiled function.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return torch.jit.script(function)


def make_room(strip_rows: int, side: int) -> Room:
    """Reserve the working memory of one core and prepare its parts.

    Args:
        strip_rows: Number of rows in a strip.
        side: Side of the square.

    Returns:
        The memory, with any content.
    """
    row = side + 2
    size = strip_rows * row
    colours = torch.ones(4, size + 2 * row)
    strip = colours[:3].view(3, -1, row)
    planes = torch.empty(3, size + 2 * row)
    sums, blurred = torch.empty(2, 3, size)
    pairs, boxes = torch.empty(2, size + 2 * row)
    total, slope, other = torch.empty(3, size)
    return Room(
        strip,
        strip[:, :, :: side + 1],
        strip[:, :, 1 : side + 1 : side - 1],
        colours,
        planes,
        (planes[:, :size], planes[:, row : row + size], planes[:, 2 * row :]),
        sums,
        (sums[:, :-2], sums[:, 1:-1], sums[:, 2:]),
        blurred[:, :-2],
        blurred[:, :-2].unbind(0),
        total[:-2],
        total.view(-1, row)[:, :-2],
        (planes[0, :-1], planes[0, 1:]),
        pairs[:-1],
        (pairs[: -1 - row], pairs[row:-1]),
        boxes[: -1 - row],
        tuple(
            boxes[start : start + size - 2] for start in (0, row + 1, 1, row)
        ),
        (slope[:-2], other[:-2]),
        slope.view(-1, row)[:, :-2],
    )


@compile_function
def wake_cores(tasks: int, numbers: Tensor) -> Tensor:
    """Give some work to every core, so that each one starts now.

    Args:
        tasks: Number of tasks, larger than the number of cores.
        numbers: Any large tensor.

    Returns:
        A result without any interest.
    """
    return add_all([torch.jit.fork(torch.cos, numbers) for _ in range(tasks)])


def start_cores() -> None:
    """Start the cores of `torch.jit.fork`, with one thread for each of them.

    A core that treats a strip must work alone. Otherwise, each of its
    operations would ask the other cores for help and disturb them. A core
    keeps the number of threads that is set when it starts.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    wake_cores(8 * torch.get_num_interop_threads(), torch.ones(100_000))
    torch.set_num_threads(threads)


def reserve_memory(side: int, strip_rows: int, cores: int) -> Memory:
    """Reserve the working memory of `build_batch`.

    Args:
        side: Side of the square, a multiple of strip_rows.
        strip_rows: Number of rows in a strip.
        cores: Number of cores that work at the same time.

    Returns:
        The memory, with any content.
    """
    start_cores()
    return Memory(
        [make_room(strip_rows, side) for _ in range(cores)],
        torch.empty(cores, 2, side, side),
        torch.empty(cores, 3, side * side),
    )


@compile_function
def build_batch(
    pictures: List[Picture],
    side: int,
    strip_rows: int,
    rules: Rules,
    memory: Memory,
) -> Tensor:
    """Build the channels of a batch.

    When there are enough images, each core takes its own images. Otherwise,
    the cores share the strips of each image.

    Args:
        pictures: Images and their places.
        side: Side of the square, a multiple of strip_rows.
        strip_rows: Number of rows in a strip.
        rules: Settings of the channels.
        memory: Result of `reserve_memory`. It says how many cores work.

    Returns:
        Shape and colour channels (B, 2, S, S). The two values of a pixel are
        neighbours in the memory, as the network prefers.
    """
    rooms, stores, images = memory
    cores = len(rooms)
    strips = cut_square(side, strip_rows)
    # The writing needs few steps, so it prefers larger strips.
    blocks = cut_square(side, 64)
    channels = torch.empty(
        [len(pictures), 2, side, side], memory_format=torch.channels_last
    )
    pixels = torch.view_as_complex(channels.permute(0, 2, 3, 1))
    if len(pictures) < cores:
        build_several(
            pictures,
            share_out(strips, cores),
            share_out(blocks, cores),
            rules,
            memory,
            pixels,
        )
    else:
        wait_all(
            [
                torch.jit.fork(
                    build_several,
                    pictures[core::cores],
                    [strips],
                    [blocks],
                    rules,
                    Memory(rooms[core:], stores[core:], images[core:]),
                    pixels[core::cores],
                )
                for core in range(cores)
            ]
        )
    return channels


def is_exporting() -> bool:
    """Say whether PyTorch is reading the operations to export them."""
    return torch.jit.is_tracing() or torch.compiler.is_exporting()


def stack_images(images: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Group images of different sizes into one batch.

    Each image is placed in the top-left corner of a common canvas. The empty
    part of the canvas is never read by the preprocessor.

    Args:
        images: RGB images of shape (3, height, width).

    Returns:
        The batch (B, 3, H, W) and the true sizes (B, 2) as (height, width).
    """
    sizes = torch.tensor([image.shape[1:] for image in images])
    height, width = sizes.amax(0).tolist()
    batch = images[0].new_zeros(len(images), 3, height, width)
    for place, image in enumerate(images):
        batch[place, :, : image.shape[1], : image.shape[2]] = image
    return batch, sizes


def resample_rows(
    planes: Tensor, positions: Tensor, seen: Tensor, band_level: int
) -> Tensor:
    """Resize the rows of a batch, with different positions for each image.

    Each output row blends its two nearest source rows. The rows of the bands
    all copy one extra grey row, so the bands cost no calculation.

    Args:
        planes: Source planes of shape (B, C, N, M).
        positions: Row positions to read, of shape (B, T). They must lie
            between 0 and N - 1.
        seen: Mark of shape (B, T), false for the rows of the bands.
        band_level: Grey level of the bands, from 0 to 255.

    Returns:
        Resized planes of shape (B, C, T, M).
    """
    batch, channels, rows, columns = planes.shape
    first_rows = torch.arange(batch * channels, device=planes.device) * rows
    offsets = first_rows.view(batch, channels, 1)
    lower = positions.floor()
    weight = (positions - lower)[:, None, :, None]
    # All rows of all images form one long list, so one lookup is enough.
    band = torch.full_like(planes[0, 0, :1], band_level)
    flat = torch.cat((planes.reshape(-1, columns), band))
    last = batch * channels * rows
    places = [
        torch.where(seen[:, None], near.long()[:, None] + offsets, last)
        for near in (lower, positions.ceil())
    ]
    above, below = (
        flat.index_select(0, place.view(-1))
        .view(batch, channels, -1, columns)
        .float()
        for place in places
    )
    return above + (below - above) * weight


def mix_planes(planes: Tensor, weights: Tensor) -> Tensor:
    """Build new planes as weighted sums of the old ones.

    A matrix product gives the same result as a 1x1 convolution, but it is
    much faster on a processor when there are only a few planes.

    Args:
        planes: Source planes (B, C, H, W).
        weights: One row of C weights for each new plane (D, C).

    Returns:
        New planes (B, D, H, W).
    """
    batch, _, height, width = planes.shape
    mixed = torch.matmul(weights, planes.flatten(2).float())
    return mixed.view(batch, -1, height, width)


def check_sizes(
    input_size: int, reduction: int, colour_reduction: int, strip_rows: int
) -> None:
    """Check that the square can be cut without any rest.

    Args:
        input_size: Side of the square that receives each resized image.
        reduction: Number that divides the side of the two channels.
        colour_reduction: Number that also divides the side of the colours.
        strip_rows: Rows of a strip, or 0 to work without strips.

    Raises:
        ValueError: If a size does not divide the one that contains it.
    """
    if input_size % (reduction * colour_reduction):
        raise ValueError("The reductions must divide input_size.")
    if strip_rows and (64 % strip_rows or input_size // reduction % 64):
        raise ValueError(
            "strip_rows must divide 64, and input_size / reduction must "
            "be a multiple of 64."
        )


class Preprocessor(nn.Module):
    """Turn a batch of RGB images into a shape channel and a colour channel.

                                    +-- Sobel, limit ------> shape  640 x 640
        images -- resize to 640 x 640
                                    +-- distance to mean --> colour 640 x 640

    Both channels are measured on the same square of side input_size. An image
    whose longest side already equals input_size is not resized at all: it is
    only placed between two grey bands. The module has no trainable parameter.
    """

    def __init__(
        self,
        input_size: int = 640,
        reduction: int = 1,
        colour_reduction: int = 1,
        edge_factor: float = 2.0,
        colour_factor: float = 2.5,
        colour_weights: tuple[float, float, float] = (0.5, 1.0, 1.0),
        colour_floor: float = 0.02,
        band_level: int = 114,
        strip_rows: int = 16,
    ) -> None:
        """Store the settings and the fixed filters.

        Args:
            input_size: Side of the square that receives each resized image.
            reduction: The two channels have a side of input_size / reduction.
                With 1, the network receives input_size x input_size.
            colour_reduction: With 1, the colours are measured at full size.
                A larger number measures them on a smaller square, which costs
                less, and then enlarges the result.
            edge_factor: An edge is kept when it is stronger than this factor
                times the mean edge strength of its image.
            colour_factor: A colour distance reaches 1 when it equals about
                this factor times the mean distance of its image.
            colour_weights: Importance of the grey level, of the red-green
                difference and of the yellow-blue difference in a distance.
            colour_floor: Smallest limit of the distances. It avoids a
                division by zero on a plain image.
            band_level: Grey level of the bands, from 0 to 255.
            strip_rows: Rows of a strip, when a processor does the work. The
                memory of a strip must stay in the cache. It must divide 64.
                With 0, the strips are not used.
        """
        importance = torch.tensor(colour_weights)[:, None] / 255
        super().__init__()
        check_sizes(input_size, reduction, colour_reduction, strip_rows)
        self.input_size = input_size
        self.reduction = reduction
        self.colour_reduction = colour_reduction
        self.edge_factor = edge_factor
        self.colour_factor = colour_factor
        self.colour_floor = colour_floor
        self.band_level = band_level
        self.strip_rows = strip_rows
        # The weights already hold the division by 255 and the importance of
        # each plane, so both cost nothing.
        opponent = torch.tensor(OPPONENT_WEIGHTS) * importance
        self.register_buffer("opponent", opponent)
        self.memory: Memory | None = None

    def geometry(self, sizes: Tensor) -> tuple[Tensor, Tensor]:
        """Compute how each image fits in the square without deformation.

        The same scale is used for the height and the width. A source point p
        moves to p * scale + margin, so the postprocessor can undo the move.
        The margin is a whole number of pixels. An image of the right size
        therefore keeps its exact pixels.

        Args:
            sizes: True image sizes of shape (B, 2), as (height, width).

        Returns:
            The scales (B, 1) and the top and left margins (B, 2).
        """
        sizes = sizes.float()
        scale = (self.input_size / sizes).amin(1, keepdim=True)
        space = self.input_size - sizes * scale
        # Without the small addition, 79.9999 pixels would become 79.
        return scale, (space / 2 + 0.01).floor()

    def find_sources(
        self, sizes: Tensor, reduction: int = 1
    ) -> tuple[Tensor, Tensor]:
        """Find which source row and column each row and column comes from.

        Args:
            sizes: True image sizes (B, 2), as (height, width).
            reduction: Make the square this many times smaller.

        Returns:
            Positions in the source (B, 2, S), rows then columns, and a mark
            (B, 2, S) that is false in the grey bands.
        """
        scale, margin = self.geometry(sizes)
        side = self.input_size // reduction
        steps = torch.arange(side, device=sizes.device) + 0.5
        centres = (steps * reduction)[None, None]
        start = margin[..., None]
        length = sizes[..., None].float() * scale[..., None]
        seen = (centres > start) & (centres < start + length)
        last = sizes[..., None].float() - 1
        positions = (centres - start) / scale[..., None] - 0.5
        return torch.minimum(positions.clamp(min=0), last), seen

    def letterbox(
        self, planes: Tensor, sizes: Tensor, reduction: int = 1
    ) -> Tensor:
        """Resize a batch without deformation and centre each image.

        Grey bands fill the space that the image leaves empty.

        Args:
            planes: Batch of shape (B, C, H, W), with values from 0 to 255.
            sizes: True image sizes of shape (B, 2).
            reduction: Make the square this many times smaller.

        Returns:
            Resized batch (B, C, S, S), where S = input_size / reduction.
        """
        inside, seen = self.find_sources(sizes, reduction)
        rows = resample_rows(planes, inside[:, 0], seen[:, 0], self.band_level)
        # A transposition turns columns into rows, so one function is enough.
        turned = resample_rows(
            rows.transpose(2, 3), inside[:, 1], seen[:, 1], self.band_level
        )
        return turned.transpose(2, 3)

    def shape_channel(self, grey: Tensor) -> Tensor:
        """Keep the strong edges of each image: grey Sobel, global limit.

        The strength of the Sobel filter equals twice the larger difference
        between the opposite corners of a pixel, where a corner is a sum of
        2 x 2 pixels. This needs no multiplication. The factor 2 is left out,
        because the limit follows the mean strength.

        Args:
            grey: Grey planes of shape (B, 1, S, S).

        Returns:
            Shape channel (B, 1, S, S): 1 on an edge and 0 elsewhere.
        """
        bordered = F.pad(grey, (1, 1, 1, 1), mode="replicate")
        pairs = bordered[..., :-1] + bordered[..., 1:]
        boxes = pairs[..., :-1, :] + pairs[..., 1:, :]
        first = boxes[..., 1:, 1:] - boxes[..., :-1, :-1]
        second = boxes[..., :-1, 1:] - boxes[..., 1:, :-1]
        strength = torch.maximum(first.abs(), second.abs())
        mean = strength.mean((2, 3), keepdim=True)
        return (strength > self.edge_factor * mean).float()

    def colour_channel(self, planes: Tensor) -> Tensor:
        """Measure how far each pixel is from the mean colour of its image.

        A small blur first removes the isolated pixels that are only noise. It
        adds the 3 x 3 neighbours of each pixel. This sum is 9 times the mean,
        so the mean colour and the floor are also multiplied by 9.

        Args:
            planes: Grey, red-green and yellow-blue planes (B, 3, S, S),
                already multiplied by their importance.

        Returns:
            Colour channel (B, 1, S, S), between 0 (common) and 1 (rare).
        """
        mean = planes.mean((2, 3), keepdim=True)
        p = F.pad(planes, (1, 1, 1, 1), mode="replicate")
        # Three rows, then three columns: 4 additions instead of 9.
        p = p[..., :-2, :] + p[..., 1:-1, :] + p[..., 2:, :]
        p = p[..., :-2] + p[..., 1:-1] + p[..., 2:]
        distance = (p - 9 * mean).abs().sum(1, keepdim=True)
        typical = distance.mean((2, 3), keepdim=True)
        limit = self.colour_factor * typical + 9 * self.colour_floor
        return (distance / limit).clamp(max=1)

    def build_with_tensors(self, images: Tensor, sizes: Tensor) -> Tensor:
        """Build the channels of the whole batch at once.

        Args:
            images: RGB batch (B, 3, H, W) with values from 0 to 255.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            Channels (B, 2, S, S).
        """
        ratio = self.colour_reduction
        square = self.letterbox(images, sizes, self.reduction)
        planes = mix_planes(square, self.opponent)
        # The limit of the edges follows their mean, so the scale is free.
        shape = self.shape_channel(planes[:, :1])
        if ratio > 1:
            planes = F.avg_pool2d(planes, ratio)
        colour = self.colour_channel(planes)
        if ratio > 1:
            colour = F.interpolate(colour, scale_factor=float(ratio))
        return torch.cat((shape, colour), 1)

    def keep_pictures(self, images: Tensor, sizes: Tensor) -> list[Picture]:
        """Say where the images go when they all have the right size.

        Args:
            images: RGB batch (B, 3, H, W) with values from 0 to 255.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            One description for each image. No row or column is looked up,
            because nothing is resized.
        """
        nothing = torch.empty(0)
        return [
            Picture(
                image[:, :height, :width],
                nothing,
                nothing,
                (self.input_size - height) // 2,
                (self.input_size - width) // 2,
                True,
            )
            for image, (height, width) in zip(images, sizes.tolist())
        ]

    def describe_pictures(
        self, images: Tensor, sizes: Tensor
    ) -> list[Picture]:
        """Say where each image goes in the square.

        Args:
            images: RGB batch (B, 3, H, W) with values from 0 to 255.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            One description for each image.
        """
        positions, seen = self.find_sources(sizes, self.reduction)
        starts = seen.int().argmax(2).tolist()
        pictures = []
        pixels = images
        whole = False
        for number, (height, width) in enumerate(sizes.tolist()):
            pixels = images[number]
            whole = max(height, width) == self.input_size
            whole = whole and self.reduction == 1
            if whole:
                pixels = pixels[:, :height, :width]
            pictures.append(
                Picture(
                    pixels,
                    positions[number, 0][seen[number, 0]],
                    positions[number, 1][seen[number, 1]],
                    *starts[number],
                    whole,
                )
            )
        return pictures

    def build_with_strips(self, images: Tensor, sizes: Tensor) -> Tensor:
        """Build the same channels strip by strip, on a processor.

        The working memory stays reserved between two calls, so two threads
        must not use the same preprocessor at the same time.

        Args:
            images: RGB batch (B, 3, H, W) with values from 0 to 255.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            Channels (B, 2, S, S).
        """
        rules = Rules(
            self.opponent,
            float(self.edge_factor),
            float(self.colour_factor),
            float(self.colour_floor),
            float(self.band_level),
        )
        side = self.input_size // self.reduction
        cores = torch.get_num_threads()
        if self.memory is None or len(self.memory.rooms) != cores:
            self.memory = reserve_memory(side, self.strip_rows, cores)
        describe = self.describe_pictures
        if self.reduction == 1 and (sizes.amax(1) == self.input_size).all():
            describe = self.keep_pictures
        return build_batch(
            describe(images, sizes),
            side,
            self.strip_rows,
            rules,
            self.memory,
        )

    def forward(self, images: Tensor, sizes: Tensor) -> Tensor:
        """Build the two channels of every image in the batch.

        Args:
            images: RGB batch (B, 3, H, W) with values from 0 to 255.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            Channels (B, 2, S, S), where S = input_size / reduction: the
            shape, then the colour. The filters also process the grey bands,
            and nothing is hidden.
        """
        exported = is_exporting()
        local = images.device.type == "cpu" and self.colour_reduction == 1
        channels = images
        if self.strip_rows > 0 and local and not exported:
            return self.build_with_strips(images, sizes)
        channels = self.build_with_tensors(images, sizes)
        if exported:
            return channels
        return channels.contiguous(memory_format=torch.channels_last)


# -----------------------------------------------------------------------------
# Part 2. The network: backbone, neck, regressor and classifier.
# -----------------------------------------------------------------------------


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


class ConvBlock(nn.Sequential):
    """A convolution, with or without a normalisation and a ReLU."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        kernel: int = 1,
        stride: int = 1,
        groups: int = 1,
        normal: bool = True,
        active: bool = True,
    ) -> None:
        """Build the layers, in order.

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
        super().__init__(*layers)


class FilterBlock(ConvBlock):
    """One light filter per channel, without any other layer."""

    def __init__(self, channels: int, kernel: int, stride: int = 1) -> None:
        """Build the layer.

        Args:
            channels: Number of channels.
            kernel: Side of the filters, an odd number.
            stride: Step of the filters.
        """
        super().__init__(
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
            ConvBlock(half, half),
            FilterBlock(half, kernel),
            ConvBlock(half, half),
        )

    def forward(self, maps: Tensor) -> Tensor:
        """Return maps of the same shape (B, C, H, W)."""
        return torch.cat((maps[:, ::2], self.branch(maps[:, 1::2])), 1)


class Stage(nn.Sequential):
    """Halve the maps, then improve them with some mixing units."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        shrink_kernel: int,
        kernel: int,
        units: int,
    ) -> None:
        """Build the layers, in order.

        Args:
            inputs: Number of input channels.
            outputs: Number of output channels, an even number.
            shrink_kernel: Side of the filter that halves the maps.
            kernel: Side of the filters of the mixing units.
            units: Number of mixing units. It can be 0.
        """
        super().__init__(
            FilterBlock(inputs, shrink_kernel, 2),
            ConvBlock(inputs, outputs),
            *(MixUnit(outputs, kernel) for _ in range(units)),
        )


class Backbone(nn.Module):
    """Describe the image with maps that see wider and wider.

    The numbers below are the sides of its maps for the usual input, 640 x 640.
    The first layer reads the 640 x 640 pixels directly, 4 x 4 at a time, and
    no smaller copy of the image is ever made:

        640 --> first 160 --> stage 80 --> stage 40 --> stage 20 --> stage 10
                                             |            |            |
                                             fine         middle       deep
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (8, 24, 32, 64, 96),
        blocks: tuple[int, ...] = (0, 1, 2, 2),
        kernels: tuple[int, ...] = (3, 3, 5, 5),
        shrink_kernels: tuple[int, ...] = (3, 5, 5, 5),
        stem_stride: int = 4,
    ) -> None:
        """Build the layers.

        Args:
            channels: Channels of the first layer and of the four stages.
            blocks: Number of mixing units in each stage.
            kernels: Side of the filters of these units, in each stage.
            shrink_kernels: Side of the filter that halves the maps, in each
                stage.
            stem_stride: Side of the squares of pixels that the first layer
                reads.
        """
        sizes = zip(channels, channels[1:], shrink_kernels, kernels, blocks)
        super().__init__()
        self.first = ConvBlock(
            2, channels[0], stem_stride, stem_stride, normal=False
        )
        self.stages = nn.ModuleList(Stage(*size) for size in sizes)

    def forward(self, channels: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Read the two channels of the preprocessor.

        Args:
            channels: Shape and colour channels (B, 2, S, S).

        Returns:
            The maps of the last three stages: fine, middle and deep.
        """
        maps = self.first(channels)
        kept = []
        for stage in self.stages:
            maps = stage(maps)
            kept.append(maps)
        return kept[1], kept[2], kept[3]


class Neck(nn.Module):
    """Give to each map what the deeper maps have understood (FPN).

        fine 40 ----> + --> small       A fine map knows where the things are,
                      ^                 and a deep map knows what they are.
        middle 20 --> + --> medium      Each arrow that goes up doubles the
                      ^                 side of a map, and + adds two maps.
        deep 10 ----------> large
    """

    def __init__(
        self, inputs: tuple[int, ...], channels: int = 32, kernel: int = 5
    ) -> None:
        """Build the layers.

        Args:
            inputs: Channels of the fine, middle and deep maps.
            channels: Channels of the three results, an even number.
            kernel: Side of the filters.
        """
        fine, middle, deep = inputs
        super().__init__()
        self.from_deep = ConvBlock(deep, channels)
        self.from_middle = ConvBlock(middle, channels)
        # A fine map that already has the right width needs no layer.
        self.from_fine = nn.Identity()
        if fine != channels:
            self.from_fine = ConvBlock(fine, channels)
        self.joins = nn.ModuleList(
            MixUnit(channels, kernel) for _ in range(GRID_COUNT)
        )

    def forward(
        self, fine: Tensor, middle: Tensor, deep: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Join the three maps of the backbone.

        Args:
            fine: Map of the smallest details.
            middle: Map between the two others.
            deep: Map that sees the widest.

        Returns:
            One map for the small, the medium and the large objects.
        """
        large = self.joins[2](self.from_deep(deep))
        wide = F.interpolate(large, scale_factor=2.0)
        medium = self.joins[1](self.from_middle(middle) + wide)
        near = F.interpolate(medium, scale_factor=2.0)
        small = self.joins[0](self.from_fine(fine) + near)
        return small, medium, large


class BoxRegressor(nn.Module):
    """Compute the bounding boxes: five values for each cell of three grids.

        heat             does the centre of an object stand here?
        width, height    size of the bounding box
        x, y             exact place of its centre inside the cell

    Each cell of a map describes 2 x 2 cells of its grid. The grids are
    therefore twice as fine as the maps, at no cost.
    """

    def __init__(
        self,
        channels: int = 32,
        first_confidence: float = 0.01,
        first_size: float = 7.4,
    ) -> None:
        """Build one layer for each grid.

        Args:
            channels: Channels of the maps of the neck.
            first_confidence: Before any training, each cell believes with
                this confidence that it holds an object.
            first_size: Width and height of the first boxes, in cells.
        """
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Conv2d(channels, CELL_VALUES * 4, 1) for _ in range(GRID_COUNT)
        )
        self.to_grid = nn.PixelShuffle(2)
        self.set_first_values(first_confidence, first_size)

    def set_first_values(self, confidence: float, size: float) -> None:
        """Start with an almost empty heat and with boxes of a common size.

        Args:
            confidence: First confidence of every cell, between 0 and 1.
            size: First width and height of the boxes, in cells.
        """
        # A sigmoid and an exponential will undo these two logarithms.
        heat = math.log(confidence / (1 - confidence))
        for head in self.heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            # Four channels become one map, so each value has four starts.
            nn.init.constant_(head.bias[:4], heat)
            nn.init.constant_(head.bias[4:12], math.log(size))

    def forward(
        self, small: Tensor, medium: Tensor, large: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Read the three maps of the neck.

        Args:
            small: Map for the small objects.
            medium: Map for the medium objects.
            large: Map for the large objects.

        Returns:
            Raw cell values (B, 5, G, G) of the three grids.
        """
        levels = (small, medium, large)
        raw = [head(level) for head, level in zip(self.heads, levels)]
        first, second, third = (self.to_grid(values) for values in raw)
        return first, second, third


class Classifier(nn.Module):
    """Name the object that stands on a chosen cell of the grid."""

    def __init__(
        self,
        widths: tuple[int, ...],
        class_count: int,
        hidden: int = 48,
        dropout: float = 0.0,
        leak: float = 0.0,
    ) -> None:
        """Build the two layers.

        Args:
            widths: Channels of the three maps that it reads.
            class_count: Number of classes.
            hidden: Number of values between the two layers.
            dropout: Share of these values that is switched off at random,
                during the training only.
            leak: Share of a negative value that still passes.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(sum(widths), hidden),
            nn.LeakyReLU(leak, inplace=True),
            nn.Dropout(dropout),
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


# -----------------------------------------------------------------------------
# Part 3. The postprocessor.
# -----------------------------------------------------------------------------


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


class Peaks(NamedTuple):
    """The hottest cells of a batch.

    Attributes:
        heat: Heat of the K best cells of each image (B, K).
        places: Numbers of these cells (B * K,), as in `Features.flat`.
        owners: Number of the image of each cell (B * K,).
    """

    heat: Tensor
    places: Tensor
    owners: Tensor


class Postprocessor(nn.Module):
    """Turn the features of the network into final boxes.

        hottest cells --> box and class --> non-maximal suppression --> boxes

    The module has no trainable parameter.
    """

    def __init__(
        self,
        input_size: int = 640,
        steps: tuple[int, ...] = (8, 16, 32),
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

    def find_peaks(self, grids: tuple[Tensor, ...]) -> Peaks:
        """Find the cells that are hotter than their eight neighbours.

        Args:
            grids: Raw cell values (B, 5, G, G) of each grid.

        Returns:
            The K best cells of each image.
        """
        heats = [grid[:, :1].float() for grid in grids]
        peaks = [
            torch.where(heat == hottest_neighbours(heat), heat, NO_HEAT)
            for heat in heats
        ]
        flat = torch.cat([peak.flatten(1) for peak in peaks], 1)
        best, places = flat.topk(self.max_detections, 1)
        # "shape" keeps the batch size free in the ONNX graph, "len" does not.
        images = torch.arange(places.shape[0], device=places.device)[:, None]
        owners = images.expand_as(places).reshape(-1)
        # Only the chosen cells need a heat between 0 and 1.
        return Peaks(best.sigmoid(), places.view(-1), owners)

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
        peaks: Peaks,
        names: Tensor,
        geometry: tuple[Tensor, Tensor],
        sizes: Tensor,
    ) -> Detections:
        """Place the boxes of the best cells and remove the copies.

        Args:
            features: Result of the network.
            peaks: Result of `find_peaks`.
            names: Raw class scores of these cells (B * K, class_count).
            geometry: Scales and margins given by the preprocessor.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            The boxes, the scores and the labels of the batch.
        """
        heat, places, owners = peaks
        values = features.flat()[owners, 1:, places].float()
        square = cells_to_boxes(values, self.cells[places])
        chances, labels = names.softmax(1).max(1)
        boxes = self.to_source(square.view(*heat.shape, 4), *geometry, sizes)
        scores = heat * chances.view(heat.shape)
        found = Detections(boxes, scores, labels.view(heat.shape))
        return found._replace(scores=self.non_maximal_suppression(found))


# -----------------------------------------------------------------------------
# Part 4. The complete detector.
# -----------------------------------------------------------------------------


class Detector(nn.Module):
    """The complete detector, from the pixels to the boxes."""

    def __init__(
        self,
        preprocessor: Preprocessor,
        backbone: Backbone,
        neck: Neck,
        regressor: BoxRegressor,
        classifier: Classifier,
        postprocessor: Postprocessor,
    ) -> None:
        """Join the six parts.

        Args:
            preprocessor: It builds the shape and colour channels.
            backbone: It describes the image with three maps.
            neck: It joins these maps.
            regressor: It finds the places and the sizes of the objects.
            classifier: It names the objects.
            postprocessor: It builds the final boxes.
        """
        super().__init__()
        self.preprocessor = preprocessor
        self.backbone = backbone
        self.neck = neck
        self.regressor = regressor
        self.classifier = classifier
        self.postprocessor = postprocessor

    def fuse(self) -> "FastDetector":
        """Return a faster copy, which can detect but cannot learn."""
        return FastDetector(merge_layers(self))

    def read_channels(self, channels: Tensor) -> Features:
        """Run the backbone, the neck and the regressor.

        Args:
            channels: Shape and colour channels (B, 2, S, S).

        Returns:
            The grids of the boxes, and the maps that describe the classes.
        """
        fine, middle, deep = self.backbone(channels)
        small, medium, large = self.neck(fine, middle, deep)
        grids = self.regressor(small, medium, large)
        return Features(grids, (small, middle, deep))

    def decode(self, features: Features, sizes: Tensor) -> Detections:
        """Name the best cells and turn them into boxes.

        Args:
            features: Result of `read_channels`.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            The boxes, the scores and the labels of the batch.
        """
        geometry = self.preprocessor.geometry(sizes)
        peaks = self.postprocessor.find_peaks(features.grids)
        centres = self.postprocessor.centres(peaks.places)
        names = self.classifier(features, peaks.owners, centres)
        return self.postprocessor(features, peaks, names, geometry, sizes)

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
    backbone: dict,
    neck: dict,
    regressor: dict,
    classifier: dict,
    postprocess: dict,
) -> Detector:
    """Build a detector from its settings.

    Args:
        class_count: Number of classes.
        preprocess: Arguments of `Preprocessor`.
        backbone: Arguments of `Backbone`.
        neck: Arguments of `Neck`, without the channels that it receives.
        regressor: Arguments of `BoxRegressor`, without the channels.
        classifier: Arguments of `Classifier`, without the numbers of
            channels and of classes.
        postprocess: Arguments of `Postprocessor`, without the cells.

    Returns:
        A detector with fresh weights.
    """
    preprocessor = Preprocessor(**preprocess)
    stride = backbone["stem_stride"]
    side = preprocessor.input_size // preprocessor.reduction
    # The first stage halves the maps, then each grid has half the cells of
    # the previous one.
    steps = tuple(
        stride * preprocessor.reduction * factor for factor in (2, 4, 8)
    )
    _, middle, deep = widths = backbone["channels"][2:]
    if side % (16 * stride):
        raise ValueError(
            f"input_size / reduction must be a multiple of {16 * stride}."
        )
    read = (neck["channels"], middle, deep)
    detector = Detector(
        preprocessor,
        Backbone(**backbone),
        Neck(widths, **neck),
        BoxRegressor(neck["channels"], **regressor),
        Classifier(read, class_count, **classifier),
        Postprocessor(preprocessor.input_size, steps, **postprocess),
    )
    # The channels of a pixel are neighbours in the memory. The convolutions
    # are then about twice as fast on a processor, with the same result.
    return detector.to(memory_format=torch.channels_last)
