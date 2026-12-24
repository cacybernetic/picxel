"""Read the settings of a training from a YAML file.

Each section of the file becomes one small class, and each key becomes one
attribute with a known type:

    data:                          config.data.preprocess.input_size
      preprocess:         ----->
        input_size: 640            is the whole number 640
"""

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass(frozen=True)
class PreprocessConfig:
    """Settings of the preprocessor. See `picxel.prepare.Preprocessor`."""

    input_size: int = 640
    reduction: int = 1
    colour_reduction: int = 1
    edge_factor: float = 2.0
    colour_factor: float = 2.5
    colour_weights: tuple = (0.5, 1.0, 1.0)
    colour_floor: float = 0.02
    band_level: int = 114
    strip_rows: int = 16


@dataclass(frozen=True)
class AugmentConfig:
    """Random changes of the training images."""

    flip: float = 0.5
    zoom: tuple = (0.6, 1.3)
    zoom_chance: float = 0.5
    brightness: float = 0.3
    contrast: float = 0.3
    saturation: float = 0.4
    visible_share: float = 0.25


@dataclass(frozen=True)
class DataConfig:
    """Place and use of the dataset."""

    root: str = ""
    train: str = "train"
    test: str = "test"
    ignore_empty_boxes: bool = True
    validation_images: int = 1000
    workers: int = 4
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)


@dataclass(frozen=True)
class ModelConfig:
    """Size of the network and settings of the postprocessor."""

    first_width: int = 8
    widths: tuple = (24, 32, 64, 96)
    depths: tuple = (1, 2, 2)
    kernels: tuple = (3, 5, 5)
    neck_kernel: int = 5
    shrink_kernel: int = 5
    hidden: int = 48
    max_detections: int = 100
    overlap_limit: float = 0.6
    suppression_rounds: int = 5


@dataclass(frozen=True)
class TrainConfig:
    """Settings of the training loop."""

    epochs: int = 100
    batch_size: int = 32
    images_per_epoch: int | None = None
    learning_rate: float = 0.004
    final_ratio: float = 0.02
    warmup_epochs: float = 1.0
    weight_decay: float = 0.01
    gradient_limit: float = 10.0
    average_decay: float = 0.9998
    momentum: float = 0.9
    label_smoothing: float = 0.05
    mixed_precision: bool = True
    device: str = "auto"
    seed: int = 0


@dataclass(frozen=True)
class LossConfig:
    """Importance and shape of each error."""

    heat: float = 1.0
    size: float = 1.0
    offset: float = 0.5
    class_name: float = 0.5
    level_limits: tuple = (96.0, 256.0)
    spread: float = 0.09
    smallest_spread: float = 0.35
    empty_power: float = 4.0
    focus_power: float = 2.0


@dataclass(frozen=True)
class OutputConfig:
    """Place and number of the files that the programs write."""

    folder: str = "runs"
    name: str = "picxel"
    keep_checkpoints: int = 3
    render_images: int = 8


@dataclass(frozen=True)
class Config:
    """All the settings."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict:
        """Return plain dictionaries, ready to be saved."""
        return asdict(self)


def convert_value(hint: Any, value: Any, name: str) -> Any:
    """Give one value the type that its section expects.

    Args:
        hint: Expected type.
        value: Value read in the file.
        name: Full name of the key, for the error message.

    Returns:
        The converted value.
    """
    message = f"The key '{name}' has a wrong value: {value}."
    if is_dataclass(hint):
        return build_section(hint, value or {}, name)
    if hint == (int | None):
        return None if value is None else int(value)
    if hint is bool and not isinstance(value, bool):
        raise ValueError(f"The key '{name}' must be true or false.")
    try:
        # YAML reads 1e-3 as a text, so the conversion is necessary.
        return hint(value)
    except (TypeError, ValueError) as error:
        raise ValueError(message) from error


def build_section(kind: type, values: dict, name: str) -> Any:
    """Build one section and refuse the keys that do not exist.

    Args:
        kind: Class of the section.
        values: Keys and values read in the file.
        name: Name of the section, for the error messages.

    Returns:
        An object of the class `kind`.
    """
    hints = get_type_hints(kind)
    unknown = sorted(set(values) - set(hints))
    settings = {}
    if unknown:
        raise ValueError(
            f"The section '{name}' does not know these keys: {unknown}."
        )
    for key, value in values.items():
        settings[key] = convert_value(hints[key], value, f"{name}.{key}")
    return kind(**settings)


def check_config(config: Config) -> None:
    """Refuse the settings that would fail later in a less clear way.

    Args:
        config: Settings to check.
    """
    rules = {
        "model.widths needs four numbers": len(config.model.widths) == 4,
        "model.widths needs even numbers": not any(
            width % 2 for width in config.model.widths
        ),
        "model.depths needs three numbers": len(config.model.depths) == 3,
        "model.kernels needs three odd numbers": (
            len(config.model.kernels) == 3
            and all(kernel % 2 for kernel in config.model.kernels)
        ),
        "model.neck_kernel must be odd": config.model.neck_kernel % 2 == 1,
        "model.shrink_kernel must be odd": (
            config.model.shrink_kernel % 2 == 1
        ),
        "loss.level_limits needs two rising numbers": (
            len(config.loss.level_limits) == 2
            and config.loss.level_limits[0] < config.loss.level_limits[1]
        ),
        "data.preprocess.colour_weights needs three numbers": (
            len(config.data.preprocess.colour_weights) == 3
        ),
        "train.epochs must be positive": config.train.epochs > 0,
        "train.batch_size must be above 1": config.train.batch_size > 1,
        "train.images_per_epoch must be positive": (
            config.train.images_per_epoch is None
            or config.train.images_per_epoch > 0
        ),
        "data.validation_images must be positive": (
            config.data.validation_images > 0
        ),
        "data.augment.zoom needs two rising numbers above 0": (
            len(config.data.augment.zoom) == 2
            and 0 < config.data.augment.zoom[0] <= config.data.augment.zoom[1]
        ),
        "output.keep_checkpoints must be positive": (
            config.output.keep_checkpoints > 0
        ),
        "output.render_images must be positive": (
            config.output.render_images > 0
        ),
    }
    broken = [rule for rule, respected in rules.items() if not respected]
    if broken:
        raise ValueError("Wrong settings: " + "; ".join(broken) + ".")


def config_from_dict(values: dict) -> Config:
    """Build the settings from plain dictionaries.

    Args:
        values: Sections, keys and values.

    Returns:
        The complete and checked settings.
    """
    config = build_section(Config, values, "config")
    check_config(config)
    return config


def load_config(path: Path) -> Config:
    """Read the settings in a YAML file.

    Args:
        path: Path of the file.

    Returns:
        The complete and checked settings.
    """
    text = Path(path).read_text(encoding="utf-8")
    return config_from_dict(yaml.safe_load(text) or {})


def save_config(config: Config, path: Path) -> None:
    """Write all the settings in a YAML file, to remember them.

    Args:
        config: Settings to save.
        path: File to write.
    """
    values = json.loads(json.dumps(config.to_dict()))
    # Going through JSON turns the tuples into the simple lists of YAML.
    text = yaml.safe_dump(values, sort_keys=False)
    path.write_text(text, encoding="utf-8")
