"""Compare the boxes of the detector with the true boxes.

    1. match     Each box looks for a true box of its class in its image.
    2. sort      All the boxes of a class are sorted by confidence.
    3. average   The precision is averaged over 101 levels of recall.

The mean of these averages over the classes is the mAP, computed with the
same rules as the COCO benchmark.
"""

from dataclasses import dataclass

import numpy as np

# A box is correct when its overlap with a true box reaches the limit. The
# final mAP is the mean over these ten limits, from 0.50 to 0.95.
LIMITS = np.linspace(0.5, 0.95, 10)
RECALL_LEVELS = np.linspace(0, 1, 101)

MEASURE_NAMES = {
    "map50": "mAP@0.5",
    "map": "mAP@0.5:0.95",
    "precision": "precision",
    "recall": "recall",
    "f1": "F1",
}


@dataclass
class ImageResult:
    """Boxes found in one image, and true boxes of this image.

    Attributes:
        index: Number of the image in the dataset.
        boxes: Found corners (D, 4), in source pixels.
        scores: Confidence of each found box (D,).
        labels: Class of each found box (D,).
        true_boxes: True corners (T, 4), in source pixels.
        true_labels: Class of each true box (T,).
    """

    index: int
    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    true_boxes: np.ndarray
    true_labels: np.ndarray


def overlap_table(found: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Compute the overlap of every found box with every true box.

    Args:
        found: Corners (D, 4).
        true: Corners (T, 4).

    Returns:
        Shared area divided by total area (D, T).
    """
    low = np.maximum(found[:, None, :2], true[None, :, :2])
    high = np.minimum(found[:, None, 2:], true[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(2)
    found_area = (found[:, 2:] - found[:, :2]).prod(1)
    true_area = (true[:, 2:] - true[:, :2]).prod(1)
    total = found_area[:, None] + true_area[None] - shared
    return shared / np.maximum(total, 1e-9)


def match_image(result: ImageResult) -> tuple[np.ndarray, np.ndarray]:
    """Decide which found boxes of one image are correct.

    The most confident box chooses first, and a true box is used only once.

    Args:
        result: Found boxes and true boxes of one image.

    Returns:
        The order of the boxes (D,), from the most confident to the least, and
        a mark (D, 10) that is true where the box is correct for a limit.
    """
    order = np.argsort(-result.scores, kind="stable")
    table = overlap_table(result.boxes[order], result.true_boxes)
    table *= result.labels[order][:, None] == result.true_labels[None]
    correct = np.zeros((len(order), len(LIMITS)), dtype=bool)
    free = np.ones((len(LIMITS), len(result.true_boxes)), dtype=bool)
    rows = np.arange(len(LIMITS))
    overlaps = np.zeros(free.shape)
    best = np.zeros(len(LIMITS), dtype=int)
    good = np.zeros(len(LIMITS), dtype=bool)
    # The boxes that touch nothing cannot be correct, so they are skipped.
    for place in np.flatnonzero((table >= LIMITS[0]).any(1)):
        overlaps = np.where(free, table[place], -1.0)
        best = overlaps.argmax(1)
        good = overlaps[rows, best] >= LIMITS - 1e-10
        correct[place] = good
        free[rows[good], best[good]] = False
    return order, correct


def mark_correct(result: ImageResult) -> np.ndarray:
    """Say which found boxes of one image are correct.

    A box is correct when it has the class of a true box and overlaps it by
    at least 0.5. This is the rule of the mAP@0.5. A second box on the same
    object is wrong.

    Args:
        result: Found boxes and true boxes of one image.

    Returns:
        A mark (D,) for each found box, in the order of the result.
    """
    order, correct = match_image(result)
    marks = np.zeros(len(order), dtype=bool)
    marks[order] = correct[:, 0]
    return marks


def average_precision(correct: np.ndarray, true_count: int) -> np.ndarray:
    """Compute the average precision of one class.

    Args:
        correct: Marks (D, 10), from the most confident box to the least.
        true_count: Number of true boxes of this class.

    Returns:
        One average per overlap limit (10,).
    """
    hits = correct.cumsum(0)
    recall = hits / true_count
    precision = hits / np.arange(1, len(correct) + 1)[:, None]
    # Each precision becomes the best one that a higher recall still reaches.
    best = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    padded = np.vstack((best, np.zeros((1, len(LIMITS)))))
    averages = np.zeros(len(LIMITS))
    places = np.zeros(len(RECALL_LEVELS), dtype=int)
    for column in range(len(LIMITS)):
        places = np.searchsorted(recall[:, column], RECALL_LEVELS, "left")
        averages[column] = padded[places, column].mean()
    return averages


def best_balance(
    scores: np.ndarray,
    correct: np.ndarray,
    true_count: int,
    threshold: float | None = None,
) -> dict[str, float]:
    """Measure the boxes above a confidence limit, at an overlap of 0.5.

    Args:
        scores: Confidence of all the boxes, in falling order (D,).
        correct: Mark of each box at the overlap limit of 0.5 (D,).
        true_count: Number of true boxes.
        threshold: Confidence limit, or None to find the one with the best F1.

    Returns:
        The precision, the recall, the F1 and the confidence limit.
    """
    empty = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "threshold": 0.5}
    hits = correct.cumsum()
    place = 0
    if threshold is not None:
        empty["threshold"] = threshold
        hits = hits[scores >= threshold]
    if not len(hits) or not hits[-1]:
        return empty
    # F1 = 2 x hits / (found boxes + true boxes).
    balance = 2 * hits / (np.arange(1, len(hits) + 1) + true_count)
    place = int(balance.argmax()) if threshold is None else len(hits) - 1
    return {
        "precision": float(hits[place] / (place + 1)),
        "recall": float(hits[place] / true_count),
        "f1": float(balance[place]),
        "threshold": float(scores[place]) if threshold is None else threshold,
    }


def sort_matches(
    results: list[ImageResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match the boxes of all the images and sort them by confidence.

    Args:
        results: Found boxes and true boxes of each image.

    Returns:
        The scores (D,), the labels (D,) and the marks (D, 10) of all the
        found boxes, from the most confident to the least.
    """
    matches = [match_image(result) for result in results]
    pairs = list(zip(results, matches))
    scores = np.concatenate([r.scores[order] for r, (order, _) in pairs])
    labels = np.concatenate([r.labels[order] for r, (order, _) in pairs])
    correct = np.concatenate([marks for _, (_, marks) in pairs])
    order = np.argsort(-scores, kind="stable")
    return scores[order], labels[order], correct[order]


def measure(
    results: list[ImageResult],
    class_count: int,
    threshold: float | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute all the measures over a list of images.

    Args:
        results: Found boxes and true boxes of each image.
        class_count: Number of classes.
        threshold: Smallest confidence for the precision and the recall, or
            None to use the one that gives the best F1.

    Returns:
        The global measures, and the average precision (class_count, 10) of
        each class. A class without any true box has the value NaN.
    """
    scores, labels, correct = sort_matches(results)
    true_labels = np.concatenate([r.true_labels for r in results])
    counts = np.bincount(true_labels, minlength=class_count)
    table = np.full((class_count, len(LIMITS)), np.nan)
    for number in np.flatnonzero(counts):
        table[number] = average_precision(
            correct[labels == number], counts[number]
        )
    present = table[counts > 0]
    measures = best_balance(
        scores, correct[:, 0], int(counts.sum()), threshold
    )
    measures["map50"] = float(present[:, 0].mean()) if len(present) else 0.0
    measures["map"] = float(present.mean()) if len(present) else 0.0
    return measures, table
