"""Show what the preprocessor produces for one image file.

The script draws three pictures side by side and saves them in a PNG file:

    +---------------+---------------+----------------+
    | resized image | shape channel | colour channel |
    +---------------+---------------+----------------+

Example:
    .venv/bin/python src/picxel/preprocess.py samples/image04.jpg
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor

# Python must know the "src" folder to find picxel when this file is run alone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from picxel.prepare import Preprocessor, stack_images  # noqa: E402

# This drawing mode writes files and does not need any window.
matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402

TITLES = ("Resized image", "Shape channel", "Colour channel")


def load_image(path: Path) -> Tensor:
    """Read an image file as an RGB tensor.

    Args:
        path: Path of the image file.

    Returns:
        Tensor of shape (3, height, width) with values from 0 to 255.
    """
    pixels = np.empty((0, 0, 3), dtype=np.uint8)
    upright = None
    with Image.open(path) as image:
        # Phones often store the rotation beside the pixels, so we apply it.
        upright = ImageOps.exif_transpose(image)
        pixels = np.array(upright.convert("RGB"))
    return torch.from_numpy(pixels).permute(2, 0, 1)


def compute_views(image: Tensor) -> list[np.ndarray]:
    """Run the preprocessor on one image.

    Args:
        image: RGB image of shape (3, height, width).

    Returns:
        The resized image, the shape channel and the colour channel. All
        their values lie between 0 and 1.
    """
    preprocessor = Preprocessor().eval()
    images, sizes = stack_images([image])
    resized = preprocessor.letterbox(images, sizes)[0] / 255
    shape, colour = preprocessor(images, sizes)[0]
    picture = resized.permute(1, 2, 0).clamp(0, 1)
    return [picture.numpy(), shape.numpy(), colour.numpy()]


def save_views(views: list[np.ndarray], output: Path) -> None:
    """Draw the three pictures side by side and save them.

    Args:
        views: Pictures returned by `compute_views`.
        output: Path of the file to write. Missing folders are created.
    """
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained")
    for axis, view, title in zip(axes, views, TITLES):
        # The fixed limits keep the grey levels comparable between images.
        axis.imshow(view, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    """Describe the options of the command line.

    Returns:
        Parser that reads the image path and the optional output path.
    """
    parser = argparse.ArgumentParser(
        description="Show the two channels that the preprocessor produces."
    )
    parser.add_argument("image", type=Path, help="Image file to process.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="File to write. The default is <image name>_channels.png in "
        "the current folder.",
    )
    return parser


def main() -> None:
    """Read the command line, process the image and save the result."""
    parser = build_parser()
    options = parser.parse_args()
    output = options.output or Path(f"{options.image.stem}_channels.png")
    image = torch.empty(0)
    try:
        image = load_image(options.image)
    except OSError as error:
        parser.error(f"The image cannot be read: {error}")
    save_views(compute_views(image), output)
    print(f"The result is saved in {output.resolve()}.")


if __name__ == "__main__":
    main()
