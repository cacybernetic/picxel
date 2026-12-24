"""Build the two channels quickly on a processor, strip by strip.

A processor is fast when its numbers stay in its small and near memory, the
cache. A whole image of 640 x 640 is too large for it, so the image is cut in
strips of a few rows. Nothing is reduced: every pixel is still used.

    image 640 x 640        strips            cores
    +--------------+      +------+
    |              |      |  1   | -------> core 1
    |              | ---> |  2   | -------> core 2    each core reuses its
    |              |      |  3   | -------> core 3    own working memory
    +--------------+      | ...  | -------> ...
                          +------+

An image needs three passes, because each limit depends on a mean:

    1. the mean colour      2. the edges and the distances to this colour
    3. the two limits, then the writing of the channels

The formulas are those of `picxel.prepare.Preprocessor`, and a test compares
the two results. TorchScript compiles the functions of this file. The cores can
then work at the same time, which Python alone does not allow.
"""

import warnings
from typing import Callable, List, NamedTuple, Tuple

import torch
from torch import Tensor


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
