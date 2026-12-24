"""Keep only the images and labels that work, and remember them in a cache.

    dataset/train/images/*.jpg --+                     +-- picxel_cache.npz
                                 +--> check each pair --+
    dataset/train/labels/*.txt --+    (many processes)  +-- list of images

The next start reads the cache in a few seconds. The cache is built again when
a file was added, removed or changed.

The settings can limit the number of images. Without the cache above, only the
images that are needed are then checked, and they have their own small cache:

    limit = 500  -->  draw 500 names  -->  check them  -->  picxel_limited.npz
"""

import hashlib
import os
import signal
import zipfile
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from picxel.logs import get_logger

CACHE_NAME = "picxel_cache.npz"
LIMITED_CACHE_NAME = "picxel_limited.npz"
CACHE_VERSION = 2
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Small rounding errors around 0 and 1 are normal in label files.
TOLERANCE = 0.002


class Rules(NamedTuple):
    """Rules of the filter.

    Attributes:
        class_count: Number of classes.
        ignore_empty_boxes: Forget a box without any area and keep its image.
            If false, such a box refuses the whole image.
    """

    class_count: int
    ignore_empty_boxes: bool = True


class Choice(NamedTuple):
    """Images to use among those that work.

    Attributes:
        keep_empty: Use the images that contain no object too.
        limit: Largest number of images, or None to use them all.
        seed: Number of the draw. The same number gives the same images.
    """

    keep_empty: bool = True
    limit: int | None = None
    seed: int = 0


class Check(NamedTuple):
    """Result of the check of one image and of its label file.

    Attributes:
        name: File name of the image.
        rows: Boxes (n, 5) that can be used.
        reason: Why the image is refused. It is empty when both files work.
        ignored: Number of empty boxes that were forgotten.
    """

    name: str
    rows: np.ndarray
    reason: str
    ignored: int


@dataclass
class ImageList:
    """Images that work, with their boxes, in a few compact tables.

    Large tables use much less memory than one Python object per image, and
    the reading processes share them without copying them.

    Attributes:
        folder: Folder that contains "images" and "labels".
        paths: Paths of the images, relative to the folder (N,).
        starts: Row of the first box of each image, plus the end (N + 1,).
        rows: Boxes (M, 5): class, centre x, centre y, width and height. The
            last four are shares of the image size.
    """

    folder: Path
    paths: np.ndarray
    starts: np.ndarray
    rows: np.ndarray

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.paths)

    def path(self, index: int) -> Path:
        """Return the full path of one image."""
        return self.folder / os.fsdecode(self.paths[index])

    def labels(self, index: int) -> np.ndarray:
        """Return the boxes (n, 5) of one image."""
        return self.rows[self.starts[index] : self.starts[index + 1]]


def pick_images(images: ImageList, places: np.ndarray) -> ImageList:
    """Make a shorter list.

    Args:
        images: Images that work.
        places: Numbers of the images to keep, in rising order.

    Returns:
        These images only, with their boxes.
    """
    nothing = np.zeros((0, 5), np.float32)
    rows = [nothing, *(images.labels(place) for place in places)]
    starts = np.cumsum([len(part) for part in rows])
    return ImageList(
        images.folder, images.paths[places], starts, np.concatenate(rows)
    )


def draw_number(name: str, seed: int) -> int:
    """Give to an image a number that looks random but never changes.

    The limit keeps the images with the smallest numbers. A higher limit
    therefore only adds images, and a new file does not change the others.

    Args:
        name: File name of the image.
        seed: Number of the draw.

    Returns:
        A number between 0 and 2 to the power 64.
    """
    code = hashlib.blake2b(f"{seed} {name}".encode(), digest_size=8)
    return int.from_bytes(code.digest(), "big")


def choose_images(images: ImageList, choice: Choice) -> ImageList:
    """Keep the images that the settings ask for.

    Args:
        images: Images that work.
        choice: Images to use.

    Returns:
        The images to use, in alphabetical order.
    """
    places = order = np.arange(len(images))
    numbers = []
    if not choice.keep_empty:
        places = np.flatnonzero(np.diff(images.starts))
    if choice.limit is not None and choice.limit < len(places):
        numbers = [
            draw_number(os.path.basename(os.fsdecode(path)), choice.seed)
            for path in images.paths[places]
        ]
        order = np.argsort(np.array(numbers, dtype=np.uint64))
        places = np.sort(places[order[: choice.limit]])
    if len(places) == len(images):
        return images
    return pick_images(images, places)


def list_files(folder: Path) -> dict[str, os.stat_result]:
    """List the files of a folder with their size and their date.

    Args:
        folder: Folder to read.

    Returns:
        File names, in alphabetical order, and their details.
    """
    files = {}
    if not folder.is_dir():
        raise FileNotFoundError(f"The folder {folder} does not exist.")
    with os.scandir(folder) as entries:
        files = {item.name: item.stat() for item in entries if item.is_file()}
    return dict(sorted(files.items()))


def compute_signature(
    images: dict[str, os.stat_result],
    labels: dict[str, os.stat_result],
    rules: Rules,
) -> str:
    """Summarise the state of a dataset in a short text.

    Args:
        images: Files of the image folder.
        labels: Files of the label folder.
        rules: Rules of the filter.

    Returns:
        A text that changes when any file or any rule changes.
    """
    digest = hashlib.blake2b(f"{CACHE_VERSION} {tuple(rules)}".encode())
    for files in (images, labels):
        digest.update(b"/")
        for name, details in files.items():
            digest.update(
                f"{name} {details.st_size} {details.st_mtime_ns};".encode()
            )
    return digest.hexdigest()


def read_labels(path: Path, rules: Rules) -> tuple[np.ndarray, int]:
    """Read and check one label file.

    Args:
        path: File with one line per object: class, centre x, centre y, width
            and height. An empty file is an image without any object.
        rules: Rules of the filter.

    Returns:
        Boxes (n, 5), and the number of empty boxes that were forgotten.

    Raises:
        ValueError: A line is wrong. The message says why.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    fields = [line.split() for line in lines if line.strip()]
    if any(len(line) != 5 for line in fields):
        raise ValueError("a label line does not have five numbers")
    rows = np.array(fields, dtype=np.float32).reshape(-1, 5)
    classes, places = rows[:, 0], rows[:, 1:]
    full = (places[:, 2:] > 0).all(1)
    if not np.isfinite(rows).all():
        raise ValueError("a label is not a finite number")
    if not np.isin(classes, np.arange(rules.class_count)).all():
        raise ValueError("a class number does not exist")
    if ((places < -TOLERANCE) | (places > 1 + TOLERANCE)).any():
        raise ValueError("a box is outside the image")
    if not (full.all() or rules.ignore_empty_boxes):
        raise ValueError("a box is empty")
    return rows[full], int((~full).sum())


def check_pair(name: str, folder: Path, rules: Rules) -> Check:
    """Check one image and its label file.

    Args:
        name: File name of the image.
        folder: Folder that contains "images" and "labels".
        rules: Rules of the filter.

    Returns:
        The boxes, or the reason of a refusal.
    """
    label_path = folder / "labels" / f"{Path(name).stem}.txt"
    rows = np.zeros((0, 5), dtype=np.float32)
    ignored = 0
    reason = ""
    try:
        rows, ignored = read_labels(label_path, rules)
        # Only a complete reading reveals a file that was cut.
        with Image.open(folder / "images" / name) as image:
            image.convert("RGB")
    except FileNotFoundError:
        reason = "the label file is missing"
    except Exception as error:  # A broken file can raise almost any error.
        reason = str(error) or type(error).__name__
    return Check(name, rows, reason, ignored)


def leave_keyboard() -> None:
    """Let the main program alone react when the user presses Ctrl-C."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def check_all(
    names: list[str], folder: Path, rules: Rules, workers: int
) -> list[Check]:
    """Check all the pairs with several processes and a progress bar.

    Args:
        names: File names of the images.
        folder: Folder that contains "images" and "labels".
        rules: Rules of the filter.
        workers: Number of processes.

    Returns:
        One result per image, in the same order.
    """
    check = partial(check_pair, folder=folder, rules=rules)
    results = []
    with get_context("fork").Pool(max(workers, 1), leave_keyboard) as pool:
        # One group of names per message keeps the processes busy.
        results = list(
            tqdm(
                pool.imap(check, names, chunksize=32),
                total=len(names),
                desc=f"Filter {folder.name}",
                unit="image",
                dynamic_ncols=True,
            )
        )
    return results


def build_list(folder: Path, results: list[Check]) -> ImageList:
    """Group the pairs that work in compact tables.

    Args:
        folder: Folder that contains "images" and "labels".
        results: Results of `check_all`.

    Returns:
        The list of the images that work.
    """
    kept = [result for result in results if not result.reason]
    paths = [os.fsencode(f"images/{result.name}") for result in kept]
    rows = [np.zeros((0, 5), np.float32), *(result.rows for result in kept)]
    starts = np.cumsum([len(part) for part in rows])
    names = np.array(paths, "S")
    return ImageList(folder, names, starts, np.concatenate(rows))


def save_cache(images: ImageList, path: Path, signature: str) -> None:
    """Write a cache in the folder of the dataset.

    The file gets its final name at the end, so a stopped program never leaves
    half a cache.

    Args:
        images: Images that work.
        path: File to write.
        signature: State of the dataset.
    """
    draft = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    log = get_logger("filter")
    try:
        np.savez_compressed(
            draft,
            signature=signature,
            paths=images.paths,
            starts=images.starts,
            rows=images.rows,
        )
        draft.replace(path)
        log.info(f"The cache {path} was saved.")
    except OSError as error:
        draft.unlink(missing_ok=True)
        log.warning(f"The cache {path} cannot be written: {error}")


def load_cache(path: Path, signature: str) -> ImageList | None:
    """Read a cache if it matches the current state of the dataset.

    Args:
        path: File to read, in the folder of the dataset.
        signature: Current state of the dataset.

    Returns:
        The list of images, or None when the cache must be built again.
    """
    images = None
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["signature"]) == signature:
                images = ImageList(
                    path.parent,
                    cache["paths"],
                    cache["starts"],
                    cache["rows"],
                )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        get_logger("filter").warning(f"The cache cannot be read: {error}")
    return images


def report_refusals(results: list[Check]) -> None:
    """Say which images were refused, and why.

    Args:
        results: Results of `check_all`.
    """
    refused = [result for result in results if result.reason]
    ignored = sum(result.ignored for result in results)
    log = get_logger("filter")
    if ignored:
        log.warning(f"{ignored} empty boxes were ignored.")
    if refused:
        log.warning(f"{len(refused)} images were refused.")
    for place, result in enumerate(refused):
        # The file receives all the names, but the terminal only the first.
        log.log(
            "WARNING" if place < 5 else "DEBUG",
            f"{result.name}: {result.reason}.",
        )


def check_until(
    names: list[str], folder: Path, rules: Rules, workers: int, choice: Choice
) -> list[Check]:
    """Check only as many images as the settings ask for.

    A refused image is replaced by the next one of the draw.

    Args:
        names: File names of the images.
        folder: Folder that contains "images" and "labels".
        rules: Rules of the filter.
        workers: Number of processes that check the files.
        choice: Images to use. Its limit is a number.

    Returns:
        One result per checked image, in alphabetical order.
    """
    order = sorted(names, key=lambda name: draw_number(name, choice.seed))
    results = []
    missing = choice.limit
    while missing > 0 and len(results) < len(order):
        results += check_all(
            order[len(results) : len(results) + missing],
            folder,
            rules,
            workers,
        )
        missing = choice.limit - sum(
            not result.reason and (choice.keep_empty or len(result.rows) > 0)
            for result in results
        )
    return sorted(results, key=lambda result: result.name)


def check_folder(
    folder: Path, names: list[str], rules: Rules, workers: int, choice: Choice
) -> ImageList:
    """Check the images of a folder and report the refusals.

    Args:
        folder: Folder that contains "images" and "labels".
        names: File names of the images.
        rules: Rules of the filter.
        workers: Number of processes that check the files.
        choice: Images to use. Without any limit, all of them are checked.

    Returns:
        The images that work.
    """
    log = get_logger("filter")
    results = []
    if choice.limit is None:
        log.info(f"{len(names)} images of {folder} will be checked.")
        results = check_all(names, folder, rules, workers)
    else:
        log.info(f"{choice.limit} images of {folder} are needed.")
        results = check_until(names, folder, rules, workers, choice)
    report_refusals(results)
    return build_list(folder, results)


def describe_folder(folder: Path, rules: Rules) -> tuple[list[str], str]:
    """List the images of a folder and summarise its state.

    Args:
        folder: Folder that contains "images" and "labels".
        rules: Rules of the filter.

    Returns:
        File names of the images, in alphabetical order, and a text that
        changes when any file or any rule changes.
    """
    images = list_files(folder / "images")
    labels = list_files(folder / "labels")
    names = [
        name for name in images if Path(name).suffix.lower() in IMAGE_ENDINGS
    ]
    return names, compute_signature(images, labels, rules)


def load_images(
    folder: Path, rules: Rules, workers: int, choice: Choice = Choice()
) -> ImageList:
    """Return the images to use in one folder of the dataset.

    Args:
        folder: Folder that contains "images" and "labels".
        rules: Rules of the filter.
        workers: Number of processes that check the files.
        choice: Images to use among those that work.

    Returns:
        The images to use, read in a cache when it is still valid.
    """
    names, signature = describe_folder(folder, rules)
    path = folder / CACHE_NAME
    images = load_cache(path, signature)
    if images is None and choice.limit is not None:
        path = folder / LIMITED_CACHE_NAME
        signature = f"{signature} {tuple(choice)}"
        images = load_cache(path, signature)
    if images is None:
        images = check_folder(folder, names, rules, workers, choice)
        save_cache(images, path, signature)
    images = choose_images(images, choice)
    if not len(images):
        raise ValueError(f"No image works in {folder}.")
    get_logger("filter").info(
        f"{len(images)} of the {len(names)} images of {folder} are used."
    )
    return images
