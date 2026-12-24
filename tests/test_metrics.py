"""Tests of the measures on cases that can be computed by hand."""

import numpy as np
import pytest

from picxel.metrics import ImageResult, measure

BOX = [0.0, 0.0, 100.0, 100.0]


def make_result(
    boxes: list, scores: list, labels: list, true: list, true_labels: list
) -> ImageResult:
    """Build the result of one image from simple lists."""
    return ImageResult(
        0,
        np.array(boxes, dtype=float).reshape(-1, 4),
        np.array(scores, dtype=float),
        np.array(labels, dtype=int),
        np.array(true, dtype=float).reshape(-1, 4),
        np.array(true_labels, dtype=int),
    )


def test_perfect_boxes() -> None:
    """Perfect boxes give 1 everywhere."""
    measures, table = measure([make_result([BOX], [0.9], [0], [BOX], [0])], 2)
    assert measures["map"] == pytest.approx(1)
    assert measures["f1"] == pytest.approx(1)
    assert measures["threshold"] == pytest.approx(0.9)
    assert np.isnan(table[1]).all()


def test_overlap_of_eight_tenths() -> None:
    """An overlap of 0.8 is correct for 7 limits: 0.50, 0.55, ... 0.80."""
    near = [0.0, 0.0, 100.0, 80.0]
    measures, _ = measure([make_result([near], [0.9], [0], [BOX], [0])], 1)
    assert measures["map50"] == pytest.approx(1)
    assert measures["map"] == pytest.approx(0.7)


def test_copies_and_wrong_classes() -> None:
    """A second box on the same object is a mistake."""
    result = make_result(
        [BOX, BOX, BOX], [0.9, 0.8, 0.7], [0, 0, 1], [BOX], [0]
    )
    measures, _ = measure([result], 2)
    assert measures["map50"] == pytest.approx(1)
    assert measures["precision"] == pytest.approx(1)
    strong_mistake = make_result([BOX, BOX], [0.9, 0.8], [1, 0], [BOX], [0])
    assert measure([strong_mistake], 2)[0]["precision"] == pytest.approx(0.5)


def test_half_of_the_objects() -> None:
    """One object found out of two gives 51 of the 101 recall levels."""
    far = [200.0, 200.0, 300.0, 300.0]
    measures, _ = measure(
        [make_result([BOX], [0.9], [0], [BOX, far], [0, 0])], 1
    )
    assert measures["map50"] == pytest.approx(51 / 101)
    assert measures["recall"] == pytest.approx(0.5)


def test_nothing_found() -> None:
    """Images without any box give 0 and no error."""
    measures, _ = measure([make_result([], [], [], [BOX], [0])], 1)
    empty, _ = measure([make_result([], [], [], [], [])], 1)
    assert measures["map"] == 0 and measures["f1"] == 0
    assert empty["map"] == 0
