"""Remember the results of each epoch and present them.

One epoch is one row, a dictionary with these keys:

    epoch, seconds, learning_rate
    train_total ... train_class      errors of the training
    valid_total ... valid_class      errors of the validation
    map50, map, precision, recall, f1, threshold
    train_fps, valid_fps, train_prepare ... valid_decode
"""

import csv
from pathlib import Path

from picxel.engine import STAGES, PassResult
from picxel.loss import LOSS_NAMES
from picxel.metrics import MEASURE_NAMES

# The remaining time is estimated from the last epochs.
RECENT_EPOCHS = 5


def make_row(
    epoch: int,
    seconds: float,
    learning_rate: float,
    passes: dict[str, PassResult],
    measures: dict[str, float],
) -> dict[str, float]:
    """Join the results of one epoch in one row.

    Args:
        epoch: Number of the epoch.
        seconds: Length of the epoch.
        learning_rate: Last learning rate of the epoch.
        passes: Results under the names "train" and "valid".
        measures: Global measures of the validation.

    Returns:
        The row.
    """
    row = {
        "epoch": epoch,
        "seconds": seconds,
        "learning_rate": learning_rate,
        **measures,
    }
    for name, result in passes.items():
        for part, value in zip(LOSS_NAMES, result.losses):
            row[f"{name}_{part}"] = value
        for part, value in result.speed.items():
            row[f"{name}_{part}"] = value
    return row


def save_history(rows: list[dict], path: Path) -> None:
    """Write all the epochs in a CSV file.

    Args:
        rows: One row per epoch.
        path: File to write.
    """
    names = list(rows[0])
    lines = [names, *([row[name] for name in names] for row in rows)]
    with open(path, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(lines)


def format_time(seconds: float) -> str:
    """Write a length of time in words, such as "2 h 03 min".

    Args:
        seconds: Length of time.

    Returns:
        The text.
    """
    whole = round(seconds)
    if whole < 60:
        return f"{whole} s"
    if whole < 3600:
        return f"{whole // 60} min {whole % 60:02d} s"
    return f"{whole // 3600} h {whole % 3600 // 60:02d} min"


def describe_errors(row: dict[str, float]) -> list[str]:
    """Write the table of the errors.

    Args:
        row: Last epoch.

    Returns:
        The lines of the table.
    """
    lines = ["errors".ljust(16) + "".join(f"{n:>9}" for n in LOSS_NAMES)]
    cells = []
    for name, title in (("train", "training"), ("valid", "validation")):
        cells = [f"{row[f'{name}_{part}']:9.3f}" for part in LOSS_NAMES]
        lines.append(f"  {title}".ljust(16) + "".join(cells))
    return lines


def describe_measures(rows: list[dict]) -> list[str]:
    """Write the table of the measures.

    Args:
        rows: All the epochs, from the first to the last.

    Returns:
        The lines of the table.
    """
    lines = ["measures".ljust(16) + f"{'now':>9}{'change':>9}{'best':>9}"]
    now = 0.0
    change = "-"
    best = rows[0]
    for key, title in MEASURE_NAMES.items():
        now = rows[-1][key]
        best = max(rows, key=lambda row: row[key])
        if len(rows) > 1:
            change = f"{now - rows[-2][key]:+.3f}"
        lines.append(
            f"  {title}".ljust(16)
            + f"{now:9.3f}{change:>9}{best[key]:9.3f}"
            + f"   (epoch {best['epoch']})"
        )
    return lines


def describe_speed(speeds: dict[str, dict[str, float]]) -> list[str]:
    """Write the table of the speeds.

    Args:
        speeds: Milliseconds of each step and fps, under the title of each
            pass.

    Returns:
        The lines of the table.
    """
    lines = ["speed".ljust(16) + "".join(f"{n:>9}" for n in (*STAGES, "fps"))]
    times = []
    for title, speed in speeds.items():
        # A step that was never used has no time, so it shows a dash.
        times = [
            f"{speed[name]:.1f} ms" if speed[name] else "-" for name in STAGES
        ]
        lines.append(
            f"  {title}".ljust(16)
            + "".join(f"{text:>9}" for text in times)
            + f"{speed['fps']:9.1f}"
        )
    return lines


def describe_epoch(rows: list[dict], epochs: int) -> str:
    """Write the summary of the last epoch.

    Args:
        rows: All the epochs, from the first to the last.
        epochs: Number of epochs of the training.

    Returns:
        Several lines, ready to be displayed.
    """
    row = rows[-1]
    recent = [past["seconds"] for past in rows[-RECENT_EPOCHS:]]
    left = (epochs - row["epoch"]) * sum(recent) / len(recent)
    ending = f"About {format_time(left)} remain. " if left else ""
    titles = {"train": "training", "valid": "validation"}
    speeds = {
        title: {part: row[f"{name}_{part}"] for part in (*STAGES, "fps")}
        for name, title in titles.items()
    }
    first = (
        f"Epoch {row['epoch']} of {epochs} took "
        f"{format_time(row['seconds'])}. {ending}"
        f"The learning rate is {row['learning_rate']:.2e}."
    )
    return "\n".join(
        (
            first,
            *describe_errors(row),
            *describe_measures(rows),
            *describe_speed(speeds),
        )
    )
