"""The picxel detector: preprocessor, network and postprocessor.

Only the preprocessor exists for now. It turns a batch of RGB images into two
channels that are easy to read for a very small network:

    images (B, 3, H, W)        channels (B, 2, 320, 320)
    +-----------------+        +--------------------------------------+
    | RGB, 0 to 255   | -----> | 0. shape : grey Sobel, global limit  |
    | any height/width|        | 1. colour: distance to mean colour   |
    +-----------------+        +--------------------------------------+

Every step is a tensor operation, so the whole graph can be exported to ONNX.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Each row builds one plane from red, green and blue. The planes are the grey
# level, the red-green difference and the yellow-blue difference.
OPPONENT_WEIGHTS = (
    (0.299, 0.587, 0.114),
    (1.0, -1.0, 0.0),
    (0.5, 0.5, -1.0),
)

# The Sobel filter measures how fast the grey level changes from left to right.
SOBEL_WEIGHTS = ((-0.25, 0.0, 0.25), (-0.5, 0.0, 0.5), (-0.25, 0.0, 0.25))

# The grey level counts half as much as each colour difference in a distance.
DISTANCE_WEIGHTS = (0.5, 1.0, 1.0)

# This grey level fills the bands beside an image that is not a square.
BAND_LEVEL = 114.0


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
    padded = [
        F.pad(image, (0, width - image.shape[2], 0, height - image.shape[1]))
        for image in images
    ]
    return torch.stack(padded), sizes


def resample_rows(planes: Tensor, positions: Tensor, reduction: int) -> Tensor:
    """Resize the rows of a batch, with different positions for each image.

    Each output row blends its two nearest source rows. Groups of `reduction`
    output rows are then averaged.

    Args:
        planes: Source planes of shape (B, C, N, M).
        positions: Row positions to read, of shape (B, T). They must lie
            between 0 and N - 1.
        reduction: Number of neighbouring output rows to average.

    Returns:
        Resized planes of shape (B, C, T / reduction, M).
    """
    batch, channels, rows, columns = planes.shape
    first_rows = torch.arange(batch * channels, device=planes.device) * rows
    lower = positions.floor()
    upper = positions.ceil()
    weight = (positions - lower)[:, None, :, None]
    offsets = first_rows.view(batch, channels, 1)
    # All rows of all images form one long list, so one lookup is enough.
    flat = planes.reshape(-1, columns)
    lower_index = (lower.long()[:, None] + offsets).view(-1)
    upper_index = (upper.long()[:, None] + offsets).view(-1)
    shape = (batch, channels, -1, columns)
    above = flat.index_select(0, lower_index).view(shape).float()
    below = flat.index_select(0, upper_index).view(shape).float()
    blended = above + (below - above) * weight
    grouped = blended.view(batch, channels, -1, reduction, columns)
    return grouped.mean(3)


class Preprocessor(nn.Module):
    """Turn a batch of RGB images into a shape channel and a colour channel.

    The module has no trainable parameter.
    """

    def __init__(
        self,
        input_size: int = 640,
        reduction: int = 2,
        edge_factor: float = 2.0,
        colour_factor: float = 2.5,
    ) -> None:
        """Store the settings and the fixed filters.

        Args:
            input_size: Side of the square that receives each resized image.
            reduction: The channels have a side of input_size / reduction.
            edge_factor: An edge is kept when it is stronger than this factor
                times the mean edge strength of its image.
            colour_factor: A colour distance reaches 1 when it equals about
                this factor times the mean distance of its image.
        """
        sobel = torch.tensor(SOBEL_WEIGHTS)
        opponent = torch.tensor(OPPONENT_WEIGHTS)
        distance = torch.tensor(DISTANCE_WEIGHTS)
        super().__init__()
        if input_size % reduction:
            raise ValueError("The reduction must divide the input size.")
        self.input_size = input_size
        self.reduction = reduction
        self.edge_factor = edge_factor
        self.colour_factor = colour_factor
        # The division by 255 is hidden in the weights, so it costs nothing.
        self.register_buffer("opponent", opponent[:, :, None, None] / 255)
        self.register_buffer("sobel", torch.stack((sobel, sobel.T))[:, None])
        self.register_buffer("distance", distance[None, :, None, None])

    def geometry(self, sizes: Tensor) -> tuple[Tensor, Tensor]:
        """Compute how each image fits in the square without deformation.

        The same scale is used for the height and the width. A source point p
        moves to p * scale + margin, so the postprocessor can undo the move.

        Args:
            sizes: True image sizes of shape (B, 2), as (height, width).

        Returns:
            The scales (B, 1) and the top and left margins (B, 2).
        """
        sizes = sizes.float()
        scale = (self.input_size / sizes).amin(1, keepdim=True)
        margin = (self.input_size - sizes * scale) / 2
        return scale, margin

    def letterbox(self, images: Tensor, sizes: Tensor) -> Tensor:
        """Resize a batch without deformation and centre each image.

        Grey bands fill the space that the image leaves empty.

        Args:
            images: RGB batch of shape (B, 3, H, W).
            sizes: True image sizes of shape (B, 2).

        Returns:
            Resized batch of shape (B, 3, S, S), S = input_size / reduction.
        """
        scale, margin = self.geometry(sizes)
        steps = torch.arange(self.input_size, device=images.device) + 0.5
        positions = (steps[None, None] - margin[..., None]) / scale[..., None]
        last = sizes[..., None].float() - 1
        inside = torch.minimum((positions - 0.5).clamp(min=0), last)
        rows = resample_rows(images, inside[:, 0], self.reduction)
        # A transposition turns columns into rows, so one function is enough.
        columns = resample_rows(
            rows.transpose(2, 3), inside[:, 1], self.reduction
        )
        return self.draw_bands(columns.transpose(2, 3), margin)

    def draw_bands(self, resized: Tensor, margin: Tensor) -> Tensor:
        """Paint the grey bands beside each resized image.

        Args:
            resized: Resized batch of shape (B, 3, S, S).
            margin: Top and left margins of shape (B, 2).

        Returns:
            The same batch, with the grey level BAND_LEVEL in the margins.
        """
        steps = torch.arange(resized.shape[2], device=resized.device) + 0.5
        centres = (steps * self.reduction)[None, None]
        near = margin[..., None]
        inside = (centres > near) & (centres < self.input_size - near)
        content = inside[:, 0, :, None] & inside[:, 1, None, :]
        return torch.where(content[:, None], resized, BAND_LEVEL)

    def shape_channel(self, grey: Tensor) -> Tensor:
        """Keep the strong edges of each image: grey Sobel, global limit.

        Args:
            grey: Grey planes of shape (B, 1, S, S).

        Returns:
            Shape channel (B, 1, S, S): 1 on an edge and 0 elsewhere.
        """
        bordered = F.pad(grey, (1, 1, 1, 1), mode="replicate")
        slopes = F.conv2d(bordered, self.sobel).abs()
        strength = slopes.sum(1, keepdim=True)
        mean = strength.mean((2, 3), keepdim=True)
        return (strength > self.edge_factor * mean).float()

    def colour_channel(self, planes: Tensor) -> Tensor:
        """Measure how far each pixel is from the mean colour of its image.

        Args:
            planes: Grey, red-green and yellow-blue planes (B, 3, S, S).

        Returns:
            Colour channel (B, 1, S, S), between 0 (common) and 1 (rare).
        """
        mean = planes.mean((2, 3), keepdim=True)
        # A small blur removes the isolated pixels that are only noise.
        bordered = F.pad(planes, (1, 1, 1, 1), mode="replicate")
        smooth = F.avg_pool2d(bordered, 3, stride=1)
        gaps = (smooth - mean).abs() * self.distance
        distance = gaps.sum(1, keepdim=True)
        typical = distance.mean((2, 3), keepdim=True)
        # The small constant avoids a division by zero on a plain image.
        limit = self.colour_factor * typical + 0.02
        return (distance / limit).clamp(max=1)

    def forward(self, images: Tensor, sizes: Tensor) -> Tensor:
        """Build the two channels of every image in the batch.

        Args:
            images: RGB batch (B, 3, H, W) with values from 0 to 255.
            sizes: True image sizes (B, 2) as (height, width).

        Returns:
            Channels (B, 2, S, S): the shape, then the colour. The filters
            also process the grey bands, and nothing is hidden.
        """
        resized = self.letterbox(images, sizes)
        planes = F.conv2d(resized, self.opponent)
        shape = self.shape_channel(planes[:, :1])
        colour = self.colour_channel(planes)
        return torch.cat((shape, colour), 1)
