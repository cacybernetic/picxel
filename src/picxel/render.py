"""Draw boxes on images, to check the data and the results by eye.

    run001/
        samples/                        what the detector receives
            samples_train_resized.jpg       images with their true boxes
            samples_train_channels.png      their shape and colour channels
        renders/                        what the detector finds
            best_epoch_0012.jpg             validation images
            test_results.jpg                test images

A picture of results shows three kinds of boxes on each image:

    +- - - - -+   dotted    a true box, with its class at the bottom
    +---------+   green     a correct prediction, with its confidence
    +---------+   red       a wrong prediction, with its confidence
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from picxel.dataset import Batch, DetectionDataset, group_samples
from picxel.metrics import ImageResult, mark_correct
from picxel.model import Preprocessor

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

# Colours of the predictions, when the true boxes are known.
CORRECT_COLOUR = "#008a2e"
WRONG_COLOUR = "#e01b24"

# Length of a dash, and distance between the starts of two dashes, in pixels.
DASH = 5
DASH_STEP = 11

# Height of a text on its background, and number of places tried for it.
TAG_HEIGHT = 16
TAG_PLACES = 12

# Left, top, right and bottom sides, in pixels.
Area = tuple[float, float, float, float]


def find_room(
    corner: tuple[float, float],
    width: float,
    limits: tuple[int, int],
    taken: list[Area],
    direction: int,
) -> Area:
    """Find a place for a text where it hides no other text.

    Args:
        corner: Best left side and top side of the text.
        width: Width of the text.
        limits: Width and height of the picture.
        taken: Places of the other texts.
        direction: 1 to try lower places, and -1 to try higher places.

    Returns:
        The first free place, or the best place when none is free.
    """
    left = max(min(corner[0], limits[0] - width), 0)
    top = max(min(corner[1], limits[1] - TAG_HEIGHT), 0)
    places = [
        (left, top + move, left + width, top + move + TAG_HEIGHT)
        for move in range(
            0, direction * TAG_PLACES * TAG_HEIGHT, direction * TAG_HEIGHT
        )
    ]
    for low_x, low_y, high_x, high_y in places:
        if not any(
            low_x < other[2]
            and other[0] < high_x
            and low_y < other[3]
            and other[1] < high_y
            for other in taken
        ):
            return low_x, low_y, high_x, high_y
    return places[0]


def write_tags(
    picture: Image.Image,
    corners: np.ndarray,
    texts: list[str],
    colours: list[tuple[str, str]],
    taken: list[Area],
    direction: int = 1,
) -> None:
    """Write short texts on a plain background, beside each other.

    Args:
        picture: Picture to complete. It is changed directly.
        corners: Best left side and top side of each text (n, 2).
        texts: Texts to write. The first ones get the best places.
        colours: Colours of the letters and of the background of each text.
        taken: Places of the texts already written. It is completed.
        direction: 1 to move a text down when its place is taken, and -1 to
            move it up.
    """
    pen = ImageDraw.Draw(picture)
    font = ImageFont.load_default(13)
    area = (0.0, 0.0, 0.0, 0.0)
    for corner, text, (ink, paper) in zip(corners.tolist(), texts, colours):
        area = find_room(
            corner,
            pen.textlength(text, font) + 4,
            picture.size,
            taken,
            direction,
        )
        pen.rectangle(area, fill=paper)
        pen.text((area[0] + 2, area[1]), text, ink, font)
        taken.append(area)


def class_colours(labels: np.ndarray) -> list[str]:
    """Give the colour of each box, when the colour shows the class.

    Args:
        labels: Class of each box (n,).

    Returns:
        One colour per box. Each class keeps its colour.
    """
    return [BOX_COLOURS[label % len(BOX_COLOURS)] for label in labels]


def outline_boxes(
    picture: Image.Image, boxes: np.ndarray, colours: list[str], line: int
) -> None:
    """Surround some objects with solid lines.

    Args:
        picture: Picture to complete. It is changed directly.
        boxes: Corners (n, 4) in pixels of the picture.
        colours: Colour of each box.
        line: Thickness of the lines, in pixels.
    """
    pen = ImageDraw.Draw(picture)
    for box, colour in zip(boxes.tolist(), colours):
        pen.rectangle(box, outline=colour, width=line)


def draw_boxes(
    picture: Image.Image,
    boxes: np.ndarray,
    colours: list[str],
    texts: list[str],
) -> Image.Image:
    """Draw boxes and their names on a picture.

    Args:
        picture: Picture to complete. It is changed directly.
        boxes: Corners (n, 4) in pixels of the picture.
        colours: Colour of each box.
        texts: Text of each box, written above it.

    Returns:
        The same picture.
    """
    papers = [("white", colour) for colour in colours]
    outline_boxes(picture, boxes, colours, 2)
    write_tags(picture, boxes[:, :2] - (0, TAG_HEIGHT), texts, papers, [])
    return picture


def draw_dashes(
    pen: ImageDraw.ImageDraw, start: np.ndarray, end: np.ndarray
) -> None:
    """Draw one dotted line, horizontal or vertical.

    Each dash is white with a black border, so it is visible on a light image
    and on a dark image.

    Args:
        pen: Tool that draws on the picture.
        start: Left or top end of the line (2,), as (x, y).
        end: Right or bottom end of the line (2,), as (x, y).
    """
    length = float(np.abs(end - start).sum())
    direction = (end - start) / max(length, 1e-6)
    low, high = start, end
    for place in np.arange(0, length, DASH_STEP):
        low = start + direction * place
        high = start + direction * min(place + DASH, length)
        pen.rectangle((*(low - 1), *(high + 2)), fill="black")
        pen.rectangle((*low, *(high + 1)), fill="white")


def outline_true_boxes(picture: Image.Image, boxes: np.ndarray) -> None:
    """Surround the true objects with dotted lines.

    Args:
        picture: Picture to complete. It is changed directly.
        boxes: Corners (n, 4) in pixels of the picture.
    """
    pen = ImageDraw.Draw(picture)
    for box in boxes:
        # The top, the bottom, the left side and the right side.
        draw_dashes(pen, box[[0, 1]], box[[2, 1]])
        draw_dashes(pen, box[[0, 3]], box[[2, 3]])
        draw_dashes(pen, box[[0, 1]], box[[0, 3]])
        draw_dashes(pen, box[[2, 1]], box[[2, 3]])


def join_pictures(
    pictures: list[Image.Image], titles: list[str], columns: int
) -> Image.Image:
    """Place pictures of the same size in a table, with a title above each.

    Args:
        pictures: Pictures to join.
        titles: Title of each picture.
        columns: Largest number of pictures in a row.

    Returns:
        One large picture.
    """
    width, height = pictures[0].size
    columns = min(columns, len(pictures))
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
    marks = ([], [])
    for place, (boxes, labels) in enumerate(answers):
        marks = class_colours(labels), [names[label] for label in labels]
        draw_boxes(views[place], boxes, *marks)
        # The channels are smaller than the square when "reduction" is not 1.
        boxes = boxes / preprocessor.reduction
        draw_boxes(channels[2 * place], boxes, *marks)
        draw_boxes(channels[2 * place + 1], boxes, *marks)
    start.parent.mkdir(parents=True, exist_ok=True)
    join_pictures(views, titles, 4).save(f"{start}_resized.jpg", quality=90)
    join_pictures(channels, parts, 4).save(f"{start}_channels.png")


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


def keep_confident(result: ImageResult, threshold: float) -> ImageResult:
    """Leave out the boxes whose confidence is too low.

    Args:
        result: Found boxes and true boxes of one image.
        threshold: Smallest confidence of the boxes to keep.

    Returns:
        The other boxes, from the most confident to the least confident.
    """
    order = np.argsort(-result.scores, kind="stable")
    order = order[result.scores[order] >= threshold]
    return replace(
        result,
        boxes=result.boxes[order],
        scores=result.scores[order],
        labels=result.labels[order],
    )


def draw_result(
    picture: Image.Image,
    result: ImageResult,
    names: list[str],
    size: Tensor,
    preprocessor: Preprocessor,
) -> str:
    """Draw the true boxes and the judged predictions of one image.

    Args:
        picture: Image in the square. It is changed directly.
        result: Boxes to draw, in source pixels.
        names: Names of the classes.
        size: Height and width of the source image (2,).
        preprocessor: Preprocessor of the detector, on the processor.

    Returns:
        Title that counts the correct, the wrong and the missing boxes.
    """
    correct = mark_correct(result)
    good = int(correct.sum())
    found = square_boxes(result.boxes, size, preprocessor)
    true = square_boxes(result.true_boxes, size, preprocessor)
    colours = [CORRECT_COLOUR if mark else WRONG_COLOUR for mark in correct]
    # The wrong boxes are drawn first, so they never cover a correct one.
    order = np.argsort(correct, kind="stable")
    taken = []
    outline_boxes(picture, found[order], [colours[i] for i in order], 3)
    outline_true_boxes(picture, true)
    # The texts come last, so that no line crosses them. The predictions are
    # named at the top of their box, and the true objects at the bottom.
    write_tags(
        picture,
        found[:, :2] - (0, TAG_HEIGHT),
        name_boxes(result.labels, result.scores, names),
        [("white", colour) for colour in colours],
        taken,
    )
    write_tags(
        picture,
        true[:, [0, 3]] + (3, -TAG_HEIGHT - 2),
        [names[label] for label in result.true_labels],
        [("black", "white")] * len(true),
        taken,
        -1,
    )
    return (
        f"Image {result.index}: {good} correct, {len(correct) - good} wrong, "
        f"{len(result.true_labels) - good} missed"
    )


def add_legend(sheet: Image.Image, threshold: float) -> Image.Image:
    """Explain the three kinds of boxes above a picture of results.

    Args:
        sheet: Picture of results.
        threshold: Smallest confidence of the drawn predictions.

    Returns:
        A new picture, a little higher.
    """
    top = 2 * TITLE_HEIGHT
    page = Image.new("RGB", (sheet.width, sheet.height + top), "white")
    pen = ImageDraw.Draw(page)
    font = ImageFont.load_default(15)
    signs = np.array([[8, 18, 43, 38], [150, 18, 185, 38], [345, 18, 380, 38]])
    texts = ("True box", "Correct prediction", "Wrong prediction")
    outline_true_boxes(page, signs[:1])
    outline_boxes(page, signs[1:], [CORRECT_COLOUR, WRONG_COLOUR], 3)
    for (_, _, right, _), text in zip(signs.tolist(), texts):
        pen.text((right + 9, 28), text, "#191919", font, anchor="lm")
    pen.text(
        (535, 28),
        f"Confidence: {threshold:.2f} or more",
        "#191919",
        font,
        anchor="lm",
    )
    page.paste(sheet, (0, top))
    return page


def save_results(
    dataset: DetectionDataset,
    results: list[ImageResult],
    names: list[str],
    threshold: float,
    preprocessor: Preprocessor,
    path: Path,
) -> None:
    """Show what the detector finds, and whether it is correct.

    Args:
        dataset: Dataset that contains the images, without random changes.
        results: Found and true boxes of the images to show.
        names: Names of the classes.
        threshold: Smallest confidence of the boxes to draw.
        preprocessor: Preprocessor of the detector, on the processor.
        path: File to write.
    """
    batch = read_batch(dataset, [result.index for result in results])
    views = square_pictures(batch, preprocessor)
    titles = [
        draw_result(
            view, keep_confident(result, threshold), names, size, preprocessor
        )
        for view, result, size in zip(views, results, batch.sizes)
    ]
    sheet = add_legend(join_pictures(views, titles, 4), threshold)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)
