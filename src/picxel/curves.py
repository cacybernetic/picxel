"""Draw the history of a training.

    +--------------+--------------+--------------+
    | total error  | mAP          | precision... |
    +--------------+--------------+--------------+
    | heat error   | size error   | offset error |
    +--------------+--------------+--------------+
    | class error  | speed        | learning rate|
    +--------------+--------------+--------------+
"""

from pathlib import Path

import matplotlib

# This drawing mode writes files and does not need any window.
matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# These colours stay different for colour-blind readers, in this order.
COLOURS = ("#257de0", "#f47230", "#00b894")
STRONG_TEXT = "#191919"
SOFT_TEXT = "#666666"
GRID = "#e6e6e6"

BOTH = ("Training", "Validation")

# Title of each picture, then its curves: name of the curve and key.
PANELS = (
    ("Total error", ("train_total", "valid_total"), BOTH),
    ("mAP of the validation", ("map50", "map"), ("mAP@0.5", "mAP@0.5:0.95")),
    (
        "Balance of the validation",
        ("precision", "recall", "f1"),
        ("Precision", "Recall", "F1"),
    ),
    ("Heat error", ("train_heat", "valid_heat"), BOTH),
    ("Size error", ("train_size", "valid_size"), BOTH),
    ("Offset error", ("train_offset", "valid_offset"), BOTH),
    ("Class error", ("train_class", "valid_class"), BOTH),
    ("Speed (images per second)", ("train_fps", "valid_fps"), BOTH),
    ("Learning rate", ("learning_rate",), ("Learning rate",)),
)


def style_panel(axis: Axes, title: str) -> None:
    """Keep the frame and the grid quiet, so the curves stand out.

    Args:
        axis: Picture to style.
        title: Title of the picture.
    """
    axis.set_title(title, loc="left", fontsize=11, color=STRONG_TEXT)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=SOFT_TEXT, labelsize=9, length=0)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axis.set_xlabel("Epoch", fontsize=9, color=SOFT_TEXT)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def draw_panel(
    axis: Axes, rows: list[dict], keys: tuple, names: tuple
) -> None:
    """Draw the curves of one picture.

    Args:
        axis: Picture to complete.
        rows: One row per epoch.
        keys: Key of each curve in the rows.
        names: Name of each curve in the legend.
    """
    epochs = [row["epoch"] for row in rows]
    values = []
    for key, name, colour in zip(keys, names, COLOURS):
        values = [row[key] for row in rows]
        axis.plot(epochs, values, color=colour, linewidth=2, label=name)
        # The last point carries a dot and its value.
        axis.plot(
            epochs[-1],
            values[-1],
            "o",
            color=colour,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
        )
    if len(keys) > 1:
        axis.legend(frameon=False, fontsize=9, labelcolor=SOFT_TEXT)


def save_curves(rows: list[dict], path: Path) -> None:
    """Draw the nine pictures and save them in one file.

    Args:
        rows: One row per epoch.
        path: File to write.
    """
    figure, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    for axis, (title, keys, names) in zip(axes.flat, PANELS):
        style_panel(axis, title)
        draw_panel(axis, rows, keys, names)
        if "learning" not in keys[0]:
            axis.set_ylim(bottom=0)
    figure.savefig(path, dpi=110)
    plt.close(figure)
