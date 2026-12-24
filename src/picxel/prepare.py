"""Turn the images into the two channels that the network reads.

    images --> letterbox --> grey level ----------> Sobel, limit --> shape
               640 x 640 --> colour differences --> distance ------> colour

There are two ways to make the same calculation:

    1. `Preprocessor.build_with_tensors` treats the whole batch at once. It
       serves the ONNX export and the graphics cards.
    2. `picxel.strips` cuts the image in strips. It serves the processors,
       where it is about ten times faster.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from picxel.strips import (
    Memory,
    Picture,
    Rules,
    build_batch,
    reserve_memory,
)

# Each row builds one plane from red, green and blue. The planes are the grey
# level, the red-green difference and the yellow-blue difference.
OPPONENT_WEIGHTS = (
    (0.299, 0.587, 0.114),
    (1.0, -1.0, 0.0),
    (0.5, 0.5, -1.0),
)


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
