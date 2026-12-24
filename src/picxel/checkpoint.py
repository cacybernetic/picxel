"""Save the state of a training and find it again.

    runs/cocov2/run001/
        checkpoints/epoch_0011.pt    the oldest files are deleted
        checkpoints/epoch_0012.pt
        checkpoints/epoch_0013.pt    a new start continues from here
        best.pt                      the weights with the best mAP
"""

import os
import re
from pathlib import Path

import torch

from picxel.logs import get_logger
from picxel.upgrade import upgrade_state


def list_runs(base: Path) -> list[Path]:
    """List the run folders, from the oldest to the newest.

    Args:
        base: Folder that contains run001, run002, and so on.

    Returns:
        The run folders.
    """
    found = []
    if base.is_dir():
        found = [
            path
            for path in base.iterdir()
            if path.is_dir() and re.fullmatch(r"run\d+", path.name)
        ]
    return sorted(found, key=lambda path: int(path.name[3:]))


def list_checkpoints(run: Path) -> list[Path]:
    """List the checkpoints of a run, from the oldest to the newest.

    Args:
        run: Folder of the run.

    Returns:
        The checkpoint files.
    """
    found = [
        path
        for path in (run / "checkpoints").glob("epoch_*.pt")
        if re.fullmatch(r"epoch_\d+\.pt", path.name)
    ]
    return sorted(found, key=lambda path: int(path.stem[6:]))


def choose_run(base: Path, fresh: bool) -> Path:
    """Choose the folder of the training.

    The newest run continues if it has a checkpoint. A run without any
    checkpoint has nothing to continue, so its folder is simply used again.

    Args:
        base: Folder that contains the runs.
        fresh: Start a new run even if a checkpoint exists.

    Returns:
        The folder, which exists.
    """
    runs = list_runs(base)
    number = int(runs[-1].name[3:]) if runs else 1
    run = base
    if runs and fresh and list_checkpoints(runs[-1]):
        number += 1
    run = base / f"run{number:03d}"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run


def save_state(state: dict, path: Path) -> None:
    """Write a file that is always complete.

    The file gets its final name at the end. If the program stops during the
    writing, the old file is still there.

    Args:
        state: Values to save.
        path: Final path.
    """
    draft = path.with_name(f"{path.name}.tmp")
    with open(draft, "wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    draft.replace(path)


def save_checkpoint(
    state: dict, run: Path, epoch: int, keep: int | None
) -> None:
    """Save the state of one epoch and delete the oldest checkpoints.

    Args:
        state: Values to save.
        run: Folder of the run.
        epoch: Number of the epoch.
        keep: Number of checkpoints to keep, or None to keep them all.
    """
    log = get_logger("checkpoint")
    save_state(state, run / "checkpoints" / f"epoch_{epoch:04d}.pt")
    log.info(f"The checkpoint of epoch {epoch} was saved successfully.")
    for old in list_checkpoints(run)[: -keep if keep else 0]:
        old.unlink(missing_ok=True)
        log.debug(f"The old checkpoint {old.name} was deleted.")


def load_state(path: Path) -> dict:
    """Read a file written by `save_state`.

    Args:
        path: File to read.

    Returns:
        The saved values, on the processor.
    """
    # This mode only accepts plain values, so a file cannot run any code.
    return upgrade_state(
        torch.load(path, map_location="cpu", weights_only=True)
    )


def load_newest(run: Path) -> dict | None:
    """Read the newest checkpoint that works.

    Args:
        run: Folder of the run.

    Returns:
        The saved values, or None when no checkpoint works.
    """
    log = get_logger("checkpoint")
    for path in reversed(list_checkpoints(run)):
        try:
            return load_state(path)
        except Exception as error:  # A damaged file raises varied errors.
            log.warning(f"{path.name} cannot be read: {error}")
    return None


def find_best(base: Path) -> Path:
    """Find the best weights of the newest run that has some.

    Args:
        base: Folder that contains the runs.

    Returns:
        Path of the file best.pt.
    """
    found = [run / "best.pt" for run in list_runs(base)]
    ready = [path for path in found if path.exists()]
    if not ready:
        raise FileNotFoundError(f"There is no best.pt in {base}. Train first.")
    return ready[-1]
