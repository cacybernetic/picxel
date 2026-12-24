"""Draw boxes on images, to check the data and the results by eye.

    samples_train_resized.jpg    images in the square, with their true boxes
    samples_train_channels.png   shape and colour channels of the same images
    best_epoch_0012.jpg          true boxes on the left, found on the right
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from picxel.dataset import Batch, DetectionDataset, group_samples
from picxel.metrics import ImageResult
from picxel.prepare import Preprocessor

BOX_COLOURS = (
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
)
TITLE_HEIGHT = 28


def draw_boxes(
    picture: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    texts: list[str],
    line: int = 2,
) -> Image.Image:
    """Draw boxes and their names on a picture.

    Args:
        picture: Picture to complete. It is changed directly.
        boxes: Corners (n, 4) in pixels of the picture.
        labels: Class of each box (n,). Each class keeps its colour.
        texts: Text of each box. An empty text is not written.
        line: Thickness of the lines, in pixels.

    Returns:
        The same picture.
    """
    pen = ImageDraw.Draw(picture)
    font = ImageFont.load_default(13)
    colour = BOX_COLOURS[0]
    area = (0.0, 0.0, 0.0, 0.0)
    for box, label, text in zip(boxes.tolist(), labels.tolist(), texts):
        colour = BOX_COLOURS[label % len(BOX_COLOURS)]
        pen.rectangle(box, outline=colour, width=line)
        if text:
            # A box that touches the top keeps its text inside the picture.
            area = pen.textbbox((box[0] + 2, max(box[1] - 16, 0)), text, font)
            pen.rectangle(area, fill=colour)
            pen.text(area[:2], text, "white", font, anchor="lt")
    return picture


def join_pictures(
    pictures: list[Image.Image], titles: list[str], columns: int
) -> Image.Image:
    """Place pictures of the same size in a table, with a title above each.

    Args:
        pictures: Pictures to join.
        titles: Title of each picture.
        columns: Number of pictures in a row.

    Returns:
        One large picture.
    """
    width, height = pictures[0].size
    rows = -(-len(pictures) // columns)
    step = height + TITLE_HEIGHT
    sheet = Image.new("RGB", (width * columns, step * rows), "white")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(15)
    corner = (0, 0)
    for place, (picture, title) in enumerate(zip(pictures, titles)):
        corner = (place % columns * width, place // columns * step)
        pen.text((corner[0] + 6, corner[1] + 5), title, "#191919", font)
        sheet.paste(picture, (corner[0], corner[1] + TITLE_HEIGHT))
    return sheet


def read_batch(dataset: DetectionDataset, indices: list[int]) -> Batch:
    """Read chosen images of a dataset as the training would do.

    Args:
        dataset: Images to read, with or without random changes.
        indices: Numbers of the images.

    Returns:
        The images and their true boxes.
    """
    return group_samples([dataset[0, index] for index in indices])


def square_pictures(
    batch: Batch, preprocessor: Preprocessor
) -> list[Image.Image]:
    """Place each image in the square, at full size.

    Args:
        batch: Images and their sizes.
        preprocessor: Preprocessor of the detector, on the processor.

    Returns:
        One picture per image, with a side of input_size.
    """
    square = preprocessor.letterbox(batch.images, batch.sizes)
    pixels = square.round().clamp(0, 255).byte().permute(0, 2, 3, 1)
    return [Image.fromarray(image.numpy()) for image in pixels]


def square_boxes(
    boxes: np.ndarray, size: Tensor, preprocessor: Preprocessor
) -> np.ndarray:
    """Move the boxes of one image to the square.

    Args:
        boxes: Corners (n, 4) in source pixels.
        size: Height and width of the image (2,).
        preprocessor: Preprocessor of the detector, on the processor.

    Returns:
        Corners (n, 4) in pixels of the square.
    """
    scale, margin = preprocessor.geometry(size[None])
    return boxes * scale.item() + np.tile(margin[0].flip(0).numpy(), 2)


def channel_pictures(channels: Tensor) -> list[Image.Image]:
    """Turn the two channels of each image into grey pictures.

    Args:
        channels: Result of the preprocessor (B, 2, S, S), from 0 to 1.

    Returns:
        For each image, the shape and then the colour.
    """
    levels = (channels.flatten(0, 1) * 255).round().byte()
    return [Image.fromarray(level.numpy()).convert("RGB") for level in levels]


def true_boxes(
    batch: Batch, preprocessor: Preprocessor
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Give the true boxes of each image, in pixels of the square.

    Args:
        batch: Images and true boxes.
        preprocessor: Preprocessor of the detector, on the processor.

    Returns:
        For each image, corners (n, 4) and labels (n,).
    """
    owned = batch.owners == torch.arange(len(batch.sizes))[:, None]
    return [
        (
            square_boxes(batch.boxes[mine].numpy(), size, preprocessor),
            batch.labels[mine].numpy(),
        )
        for mine, size in zip(owned, batch.sizes)
    ]


@torch.no_grad()
def save_samples(
    dataset: DetectionDataset,
    indices: list[int],
    preprocessor: Preprocessor,
    names: list[str],
    start: Path,
) -> None:
    """Show some images before and after the preprocessor, with their boxes.

    Args:
        dataset: Images to show.
        indices: Numbers of the images.
        preprocessor: Preprocessor of the detector, on the processor.
        names: Names of the classes.
        start: Path of the two files, without their endings.
    """
    batch = read_batch(dataset, indices)
    views = square_pictures(batch, preprocessor)
    channels = channel_pictures(preprocessor(batch.images, batch.sizes))
    titles = [f"Image {index}" for index in indices]
    parts = [f"{t}, {kind}" for t in titles for kind in ("shape", "colour")]
    answers = true_boxes(batch, preprocessor)
    texts = []
    for place, (boxes, labels) in enumerate(answers):
        texts = [names[label] for label in labels]
        draw_boxes(views[place], boxes, labels, texts)
        # The channels are smaller than the square when "reduction" is not 1.
        boxes = boxes / preprocessor.reduction
        draw_boxes(channels[2 * place], boxes, labels, texts)
        draw_boxes(channels[2 * place + 1], boxes, labels, texts)
    join_pictures(views, titles, 4).save(f"{start}_resized.jpg", quality=90)
    join_pictures(channels, parts, 4).save(f"{start}_channels.png")


def save_results(
    dataset: DetectionDataset,
    results: list[ImageResult],
    names: list[str],
    threshold: float,
    preprocessor: Preprocessor,
    path: Path,
) -> None:
    """Show the true boxes beside the found boxes.

    Args:
        dataset: Dataset that contains the images, without random changes.
        results: Found and true boxes of the images to show.
        names: Names of the classes.
        threshold: Smallest confidence of the boxes to draw.
        preprocessor: Preprocessor of the detector, on the processor.
        path: File to write.
    """
    batch = read_batch(dataset, [result.index for result in results])
    left = square_pictures(batch, preprocessor)
    right = [view.copy() for view in left]
    found = np.zeros((0, 4))
    kept = np.zeros(0, dtype=bool)
    answers = true_boxes(batch, preprocessor)
    for place, (result, answer) in enumerate(zip(results, answers)):
        kept = result.scores >= threshold
        found = square_boxes(
            result.boxes[kept], batch.sizes[place], preprocessor
        )
        draw_boxes(left[place], *answer, [names[i] for i in answer[1]])
        draw_boxes(
            right[place],
            found,
            result.labels[kept],
            name_boxes(result.labels[kept], result.scores[kept], names),
        )
    save_pairs(left, right, results, threshold, path)


def name_boxes(
    labels: np.ndarray, scores: np.ndarray, names: list[str]
) -> list[str]:
    """Write the class and the confidence of each box.

    Args:
        labels: Class numbers (n,).
        scores: Confidences (n,).
        names: Names of the classes.

    Returns:
        Texts such as "dog 0.82".
    """
    return [f"{names[i]} {score:.2f}" for i, score in zip(labels, scores)]


def save_pairs(
    left: list[Image.Image],
    right: list[Image.Image],
    results: list[ImageResult],
    threshold: float,
    path: Path,
) -> None:
    """Place the true boxes and the found boxes side by side in a file.

    Args:
        left: Pictures with the true boxes.
        right: Pictures with the found boxes.
        results: Results that give the number of each image.
        threshold: Smallest confidence of the drawn boxes.
        path: File to write.
    """
    pictures = [view for pair in zip(left, right) for view in pair]
    titles = [
        text
        for result in results
        for text in (
            f"Image {result.index}, true boxes",
            f"Found boxes, confidence of at least {threshold:.2f}",
        )
    ]
    join_pictures(pictures, titles, 4).save(path, quality=90)
