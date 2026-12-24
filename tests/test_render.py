"""Tests of the pictures that show the results."""

import numpy as np
import pytest
import torch
from PIL import Image, ImageColor

from picxel import render
from picxel.metrics import ImageResult
from picxel.model import Preprocessor

GREEN = ImageColor.getrgb(render.CORRECT_COLOUR)
RED = ImageColor.getrgb(render.WRONG_COLOUR)


def make_result() -> ImageResult:
    """Return two true objects, and four predictions of known quality."""
    return ImageResult(
        7,
        np.array(
            [
                [100, 100, 200, 200],  # The object, with the right class.
                [104, 100, 204, 200],  # A second box on the same object.
                [400, 400, 500, 500],  # The other object, with a wrong class.
                [300, 100, 350, 150],  # Too little confidence to be drawn.
            ],
            dtype=np.float32,
        ),
        np.array([0.9, 0.6, 0.8, 0.1]),
        np.array([0, 0, 0, 1]),
        np.array([[100, 102, 200, 202], [400, 402, 500, 502]], np.float32),
        np.array([0, 1]),
    )


def test_colours_of_the_predictions() -> None:
    """Correct boxes are green, wrong boxes are red, true boxes are dotted."""
    picture = Image.new("RGB", (640, 640), "blue")
    size = torch.tensor([640, 640])
    title = render.draw_result(
        picture,
        render.keep_confident(make_result(), 0.5),
        ["cat", "dog"],
        size,
        Preprocessor(),
    )
    dots = {picture.getpixel((place, 502)) for place in range(420, 500)}
    assert title == "Image 7: 1 correct, 2 wrong, 1 missed"
    assert picture.getpixel((160, 100)) == GREEN
    assert picture.getpixel((203, 150)) == RED
    assert picture.getpixel((460, 400)) == RED
    assert picture.getpixel((325, 100)) == ImageColor.getrgb("blue")
    # A dotted line lets the image appear between its dashes.
    assert ImageColor.getrgb("white") in dots
    assert ImageColor.getrgb("blue") in dots


def test_texts_never_hide_each_other() -> None:
    """Texts that want the same place are moved, and stay in the picture."""
    picture = Image.new("RGB", (200, 300))
    taken = []
    corners = np.full((6, 2), 190.0)
    render.write_tags(
        picture, corners, ["dog 0.50"] * 6, [("white", "red")] * 6, taken, -1
    )
    tops = sorted(area[1] for area in taken)
    assert np.diff(tops) == pytest.approx(render.TAG_HEIGHT)
    assert all(0 <= area[0] and area[2] <= 200 for area in taken)
