"""Read the images, change them at random and group them in batches.

    training    file --> augmentation --> batch --> preprocessor
    other uses  file -------------------> batch --> preprocessor

The preprocessor belongs to the model, so it is not called here.
"""

import resource
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import yaml
from PIL import Image
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler

from picxel.config import AugmentConfig, DataConfig
from picxel.model import stack_images
from picxel.scan import Choice, ImageList, Rules, load_images

# Importance of red, green and blue in the light of a pixel.
LIGHT_WEIGHTS = (0.299, 0.587, 0.114)


class Batch(NamedTuple):
    """Images and boxes that travel together.

    Attributes:
        images: RGB images (B, 3, H, W), from 0 to 255.
        sizes: True height and width of each image (B, 2).
        boxes: Corners (N, 4) as (x1, y1, x2, y2), in source pixels.
        labels: Class of each box (N,).
        owners: Number of the image of each box in the batch (N,).
        indices: Number of each image in the dataset (B,).
    """

    images: Tensor
    sizes: Tensor
    boxes: Tensor
    labels: Tensor
    owners: Tensor
    indices: Tensor

    def move(self, device: torch.device) -> "Batch":
        """Return the same batch on another device."""
        return Batch(*(part.to(device, non_blocking=True) for part in self))


def read_class_names(path: Path) -> list[str]:
    """Read the names of the classes.

    Args:
        path: YAML file with a key "names", such as the file data.yaml of a
            dataset.

    Returns:
        The names, in the order of the class numbers.
    """
    text = Path(path).read_text(encoding="utf-8")
    names = yaml.safe_load(text)["names"]
    if isinstance(names, dict):
        names = [names[number] for number in sorted(names)]
    return [str(name) for name in names]


def read_folder(
    folder: str,
    limit: int | None,
    data: DataConfig,
    class_count: int,
    workers: int,
) -> ImageList:
    """List the images of a folder that can be used.

    Args:
        folder: Folder that contains "images" and "labels".
        limit: Largest number of images, or None to use them all.
        data: Section "data" of the settings.
        class_count: Number of classes.
        workers: Number of processes that check the files.

    Returns:
        The images to use.
    """
    rules = Rules(class_count, data.filter.ignore_empty_boxes)
    choice = Choice(data.filter.keep_empty, limit, data.split_seed)
    return load_images(Path(folder), rules, workers, choice)


def read_train_images(
    data: DataConfig, class_count: int, workers: int
) -> ImageList:
    """List the training images, at most "data.max_train_samples" of them.

    Args:
        data: Section "data" of the settings.
        class_count: Number of classes.
        workers: Number of processes that check the files.

    Returns:
        The images to use.
    """
    return read_folder(
        data.train_data, data.max_train_samples, data, class_count, workers
    )


def read_test_images(
    data: DataConfig, class_count: int, workers: int
) -> ImageList:
    """List the test images, at most "data.max_test_samples" of them.

    Args:
        data: Section "data" of the settings.
        class_count: Number of classes.
        workers: Number of processes that check the files.

    Returns:
        The images to use. The validation takes its share of them.
    """
    return read_folder(
        data.test_data, data.max_test_samples, data, class_count, workers
    )


class Augmenter:
    """Change an image and its boxes at random.

        flip --> colours --> blur --> slant --> zoom and stretch --> noise

    The result has the size that the preprocessor wants. The image is therefore
    resized at most once, and not at all when it already has the right size
    and receives no zoom.
    """

    def __init__(
        self, settings: AugmentConfig, band_level: int, side: int
    ) -> None:
        """Store the settings.

        Args:
            settings: Strength of each change.
            band_level: Grey level around an image that looks smaller.
            side: Longest side of the result, in pixels.
        """
        self.settings = settings
        self.band_level = band_level
        self.side = side

    def flip(
        self, image: Image.Image, boxes: np.ndarray, rng: np.random.Generator
    ) -> tuple[Image.Image, np.ndarray]:
        """Mirror the image from left to right, from time to time.

        Args:
            image: Source image.
            boxes: Corners (n, 4) in pixels.
            rng: Source of random numbers.

        Returns:
            The image and its boxes.
        """
        mirrored = boxes.copy()
        if rng.random() >= self.settings.flip_probability:
            return image, boxes
        # The left side becomes the right side, so x1 and x2 change places.
        mirrored[:, [0, 2]] = image.width - boxes[:, [2, 0]]
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mirrored

    def choose_window(
        self, size: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw the window through which the image is seen.

        Args:
            size: Width and height of the image (2,).
            rng: Source of random numbers.

        Returns:
            The top left corner and the size of the window, in pixels of the
            image, and the horizontal and vertical enlargement of its content.
            Without any change, the window is the image.
        """
        low, high = self.settings.scale
        shape = np.array([rng.uniform(*self.settings.stretch), 1.0])
        factor = 1.0
        window = size
        space = size
        if rng.random() < self.settings.scale_probability:
            # Objects twice as large are seen through half of the image.
            factor = rng.uniform(1 / high, 1 / low)
        window = np.maximum(np.round(size * factor), 1)
        space = size - window
        return (
            np.round(rng.uniform(np.minimum(space, 0), np.maximum(space, 0))),
            window,
            shape * self.side / (window * shape).max(),
        )

    def zoom(
        self, image: Image.Image, boxes: np.ndarray, rng: np.random.Generator
    ) -> tuple[Image.Image, np.ndarray]:
        """Look at the image through a smaller or larger window.

        The window keeps the proportions of the image, unless "stretch"
        changes them. A window larger than the image is completed with grey,
        so the objects look smaller.

        Args:
            image: Source image.
            boxes: Corners (n, 4) in pixels.
            rng: Source of random numbers.

        Returns:
            The content of the window, with the right size, and the moved
            boxes.
        """
        size = np.array(image.size, dtype=np.float64)
        corner, window, scale = self.choose_window(size, rng)
        low = np.maximum(corner, 0)
        high = np.minimum(corner + window, size)
        start = np.round((low - corner) * scale).astype(int)
        end = np.round((high - corner) * scale).astype(int)
        shape = np.maximum(np.round(window * scale), 1).astype(int).tolist()
        view = image
        if (scale != 1).any() or (window != size).any():
            view = Image.new("RGB", shape, (self.band_level,) * 3)
            image = image.resize(
                np.maximum(end - start, 1).tolist(),
                Image.Resampling.BILINEAR,
                (*low, *high),
            )
            view.paste(image, tuple(start.tolist()))
        moved = (boxes - np.tile(corner, 2)) * np.tile(scale, 2)
        return view, moved.astype(np.float32)

    def recolour(
        self, image: Image.Image, rng: np.random.Generator
    ) -> Image.Image:
        """Change the light, the contrast and the strength of the colours.

        These changes, and the exchange of dark and light, are weighted sums
        of red, green and blue. One table of weights makes them all at once.

        Args:
            image: Source image.
            rng: Source of random numbers.

        Returns:
            The new image.
        """
        settings = self.settings
        limits = (settings.brightness, settings.contrast, settings.saturation)
        light, contrast, colour = (1 + rng.uniform(-x, x) for x in limits)
        inverted = rng.random() < settings.invert_probability
        mean = light * np.asarray(image.convert("L")).mean()
        greyness = np.tile((1 - colour) * np.array(LIGHT_WEIGHTS), (3, 1))
        weights = light * contrast * (colour * np.eye(3) + greyness)
        # The contrast moves the pixels away from the mean light.
        shift = np.full((3, 1), (1 - contrast) * mean)
        table = np.hstack((weights, shift))
        if inverted:
            table = np.array([0, 0, 0, 255]) - table
        if any(limits) or inverted:
            image = image.convert("RGB", table.ravel().tolist())
        return image

    def blur(
        self, image: Image.Image, rng: np.random.Generator
    ) -> Image.Image:
        """Remove the small details, from time to time.

        The image becomes smaller, then takes its size back. Its boxes do not
        move.

        Args:
            image: Source image.
            rng: Source of random numbers.

        Returns:
            The image, or its blurred copy.
        """
        factor = rng.uniform(*self.settings.blur_factor)
        size = np.maximum(np.array(image.size) / factor, 1).astype(int)
        if rng.random() >= self.settings.blur_probability:
            return image
        return image.resize(size.tolist(), Image.Resampling.BOX).resize(
            image.size, Image.Resampling.BILINEAR
        )

    def slant(
        self, image: Image.Image, boxes: np.ndarray, rng: np.random.Generator
    ) -> tuple[Image.Image, np.ndarray]:
        """Lean the image to one side, as in italic writing.

        The rows stay level. The middle row does not move, and each new box
        surrounds the whole slanted box.

        Args:
            image: Source image.
            boxes: Corners (n, 4) in pixels.
            rng: Source of random numbers.

        Returns:
            The image and its boxes.
        """
        largest = self.settings.shear
        slope = np.tan(np.radians(rng.uniform(-largest, largest)))
        middle = image.height / 2
        moves = (boxes[:, [1, 3]] - middle) * slope
        moved = boxes.copy()
        if largest == 0:
            return image, boxes
        moved[:, 0] += moves.min(1)
        moved[:, 2] += moves.max(1)
        # PIL asks where each new pixel comes from, so the move is reversed.
        view = image.transform(
            image.size,
            Image.Transform.AFFINE,
            (1, -slope, slope * middle, 0, 1, 0),
            Image.Resampling.BILINEAR,
            fillcolor=(self.band_level,) * 3,
        )
        return view, moved

    def add_noise(
        self, image: Image.Image, rng: np.random.Generator
    ) -> Image.Image:
        """Add a random grain, as in a photo taken in the dark.

        Args:
            image: Source image.
            rng: Source of random numbers.

        Returns:
            The new image. The strength of the grain is drawn for each image.
        """
        strength = 255 * rng.uniform(0, self.settings.noise)
        grain = np.zeros(0, np.float32)
        if strength == 0:
            return image
        grain = rng.standard_normal((image.height, image.width, 3), np.float32)
        grain = np.asarray(image) + strength * grain
        return Image.fromarray(grain.clip(0, 255).astype(np.uint8))

    def __call__(
        self,
        image: Image.Image,
        boxes: np.ndarray,
        labels: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        """Apply all the changes.

        Args:
            image: Source image.
            boxes: Corners (n, 4) in pixels.
            labels: Class of each box (n,).
            rng: Source of random numbers.

        Returns:
            The new image, with the boxes and labels that are still visible.
        """
        image, boxes = self.flip(image, boxes, rng)
        # The colours change first, so the added grey stays that of the bands.
        image = self.blur(self.recolour(image, rng), rng)
        image, boxes = self.slant(image, boxes, rng)
        image, boxes = self.zoom(image, boxes, rng)
        image = self.add_noise(image, rng)
        boxes, kept = clip_boxes(
            boxes, image.size, self.settings.visible_share
        )
        return image, boxes[kept], labels[kept]


def clip_boxes(
    boxes: np.ndarray, size: tuple[int, int], visible_share: float
) -> tuple[np.ndarray, np.ndarray]:
    """Cut the boxes at the border of the image.

    Args:
        boxes: Corners (n, 4) in pixels.
        size: Width and height of the image.
        visible_share: Share of the area that must still be visible.

    Returns:
        The cut boxes, and a mark (n,) that is true for the boxes that are
        still visible enough.
    """
    limits = np.array([*size, *size], dtype=np.float32)
    clipped = np.clip(boxes, 0, limits)
    before = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    sides = clipped[:, 2:] - clipped[:, :2]
    kept = (sides.prod(1) >= visible_share * before) & (sides > 1).all(1)
    return clipped, kept


class DetectionDataset(Dataset):
    """Give one image, its boxes and its labels."""

    def __init__(
        self, images: ImageList, augmenter: Augmenter | None, seed: int
    ) -> None:
        """Store the images to read.

        Args:
            images: Images that work.
            augmenter: Random changes, or None to keep the images as they are.
            seed: First number of the random changes.
        """
        self.images = images
        self.augmenter = augmenter
        self.seed = seed

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.images)

    def __getitem__(
        self, key: tuple[int, int]
    ) -> tuple[Tensor, Tensor, Tensor, int]:
        """Read one image.

        Args:
            key: Epoch and number of the image. The same key always gives the
                same random changes.

        Returns:
            Pixels (3, H, W), corners (n, 4) in pixels, labels (n,) and number
            of the image.
        """
        epoch, index = key
        rows = self.images.labels(index)
        halves = rows[:, 3:] / 2
        shares = np.hstack((rows[:, 1:3] - halves, rows[:, 1:3] + halves))
        labels = rows[:, 0].astype(np.int64)
        rng = np.random.default_rng((self.seed, epoch, index))
        image = Image.new("RGB", (1, 1))
        # The file is closed at once, so open files never pile up.
        with Image.open(self.images.path(index)) as file:
            image = file.convert("RGB")
        boxes = shares * np.tile(np.array(image.size, np.float32), 2)
        if self.augmenter is not None:
            image, boxes, labels = self.augmenter(image, boxes, labels, rng)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        return pixels, torch.from_numpy(boxes), torch.from_numpy(labels), index


def group_samples(samples: list[tuple]) -> Batch:
    """Join several images of different sizes into one batch.

    Args:
        samples: Results of `DetectionDataset`.

    Returns:
        The batch.
    """
    pixels, boxes, labels, indices = zip(*samples)
    images, sizes = stack_images(list(pixels))
    counts = torch.tensor([len(part) for part in labels])
    owners = torch.arange(len(samples)).repeat_interleave(counts)
    return Batch(
        images,
        sizes,
        torch.cat(boxes).float(),
        torch.cat(labels),
        owners,
        torch.tensor(indices),
    )


class EpochSampler(Sampler):
    """Choose the images of each epoch.

    The epoch travels with the number of the image. The reading processes can
    therefore stay alive and still draw new random changes at each epoch.
    """

    def __init__(
        self, chosen: np.ndarray, count: int | None, shuffle: bool, seed: int
    ) -> None:
        """Store the numbers of the images.

        Args:
            chosen: Numbers of the images that may be read.
            count: Number of images in one epoch, or None for all of them.
            shuffle: Change the order at each epoch.
            seed: First number of the random order.
        """
        self.chosen = chosen
        self.count = min(count or len(chosen), len(chosen))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        """Return the number of images in one epoch."""
        return self.count

    def __iter__(self) -> Iterator[tuple[int, int]]:
        """Give the epoch and the number of each image."""
        order = np.arange(len(self.chosen))
        if self.shuffle:
            order = np.random.default_rng((self.seed, self.epoch)).permutation(
                len(self.chosen)
            )
        for place in order[: self.count]:
            yield self.epoch, int(self.chosen[place])


def allow_many_files() -> None:
    """Avoid the error "too many open files".

    By default, PyTorch keeps one open file for each tensor that a reading
    process sends. Here the tensors are shared by name instead, and the limit
    of the system is raised as far as it allows.
    """
    _, highest = resource.getrlimit(resource.RLIMIT_NOFILE)
    torch.multiprocessing.set_sharing_strategy("file_system")
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (highest, highest))
    except (OSError, ValueError):
        # Some systems refuse. The first protection is then enough.
        pass


def build_loader(
    dataset: DetectionDataset,
    sampler: EpochSampler,
    batch_size: int,
    workers: int,
    keep_workers: bool,
) -> DataLoader:
    """Build the object that reads the batches in the background.

    Args:
        dataset: Images to read.
        sampler: Order of the images.
        batch_size: Number of images in a batch.
        workers: Number of reading processes.
        keep_workers: Keep the processes alive between two epochs. An
            incomplete last batch is also left out, because the normalisation
            layers learn badly from very few images.

    Returns:
        The loader.
    """
    drop_last = keep_workers and len(sampler) >= batch_size
    return DataLoader(
        dataset,
        batch_sampler=BatchSampler(sampler, batch_size, drop_last),
        num_workers=workers,
        collate_fn=group_samples,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=keep_workers and workers > 0,
    )


def choose_validation(count: int, share: float, seed: int) -> np.ndarray:
    """Draw the validation images from the test images.

    Args:
        count: Number of test images.
        share: Share of these images that the validation uses.
        seed: First number of the draw. The same seed gives the same images.

    Returns:
        Numbers of the chosen images, in rising order.
    """
    order = np.random.default_rng(seed).permutation(count)
    return np.sort(order[: max(round(count * share), 1)])
