"""Read the settings of an experiment from a YAML file.

Each section of the file becomes one small class, and each key becomes one
attribute with a known type:

    model:                         config.model.preprocess.input_size
      preprocess:         ----->
        input_size: 640            is the whole number 640

A value can also be changed from the command line:

    --set train.epochs=5 train.optimizer.learning_rate=0.002
"""

import argparse
import json
import re
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_type_hints

import yaml

# The names of the measure that chooses the best model, and their columns in
# the history.
BEST_METRICS = {"map50": "map50", "map50_95": "map"}

# The names of the devices. "cuda:1" is the second graphics card.
DEVICE_NAMES = r"auto|cpu|(cuda|rocm)(:\d+)?"
DEVICE_RULE = "must be auto, cpu, cuda or rocm"

# These settings of the model can change between two starts, because the
# weights keep their size and their meaning.
FREE_SETTINGS = (
    "model.max_detections",
    "model.preprocess.strip_rows",
    "model.box_regressor.",
    "model.classifier.dropout",
    "model.postprocess.",
)


@dataclass(frozen=True)
class ShapeConfig:
    """Settings of the shape channel."""

    edge_factor: float = 2.0


@dataclass(frozen=True)
class ColourConfig:
    """Settings of the colour channel."""

    reduction: int = 1
    factor: float = 2.5
    weights: tuple = (0.5, 1.0, 1.0)
    floor: float = 0.02


@dataclass(frozen=True)
class PreprocessConfig:
    """Settings of the preprocessor. See `picxel.model.Preprocessor`."""

    input_size: int = 640
    reduction: int = 1
    band_level: int = 114
    strip_rows: int = 16
    shape: ShapeConfig = field(default_factory=ShapeConfig)
    colour: ColourConfig = field(default_factory=ColourConfig)


@dataclass(frozen=True)
class AugmentConfig:
    """Random changes of the training images."""

    flip_probability: float = 0.5
    scale: tuple = (0.77, 1.67)
    scale_probability: float = 0.5
    stretch: tuple = (1.0, 1.0)
    shear: float = 0.0
    brightness: float = 0.3
    contrast: float = 0.3
    saturation: float = 0.4
    noise: float = 0.0
    invert_probability: float = 0.0
    blur_probability: float = 0.0
    blur_factor: tuple = (2.0, 4.5)
    visible_share: float = 0.25


@dataclass(frozen=True)
class FilterConfig:
    """Images and boxes that are left out at the start."""

    keep_empty: bool = True
    ignore_empty_boxes: bool = True


@dataclass(frozen=True)
class DataConfig:
    """Place and use of the dataset."""

    classes_file: str = ""
    train_data: str = ""
    test_data: str = ""
    max_train_samples: int | None = None
    max_test_samples: int | None = None
    val_from_test: float = 0.2
    split_seed: int = 0
    sample_pictures: int = 8
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)


@dataclass(frozen=True)
class BackboneConfig:
    """Settings of the backbone. See `picxel.model.Backbone`."""

    channels: tuple = (8, 24, 32, 64, 96)
    blocks: tuple = (0, 1, 2, 2)
    kernels: tuple = (3, 3, 5, 5)
    shrink_kernels: tuple = (3, 5, 5, 5)
    stem_stride: int = 4


@dataclass(frozen=True)
class NeckConfig:
    """Settings of the neck. See `picxel.model.Neck`."""

    channels: int = 32
    kernel: int = 5


@dataclass(frozen=True)
class BoxRegressorConfig:
    """Settings of the regressor. See `picxel.model.BoxRegressor`."""

    first_confidence: float = 0.01
    first_size: float = 7.4


@dataclass(frozen=True)
class ClassifierConfig:
    """Settings of the classifier. See `picxel.model.Classifier`."""

    hidden: int = 48
    dropout: float = 0.0
    leak: float = 0.0


@dataclass(frozen=True)
class PostprocessConfig:
    """Settings of the suppression. See `picxel.model.Postprocessor`."""

    nms_iou: float = 0.6
    nms_rounds: int = 5


@dataclass(frozen=True)
class ModelConfig:
    """One section for each part of the detector, in the order of the work.

    Several parts use "max_detections", so it belongs to none of them.
    """

    max_detections: int = 100
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    neck: NeckConfig = field(default_factory=NeckConfig)
    box_regressor: BoxRegressorConfig = field(
        default_factory=BoxRegressorConfig
    )
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)


@dataclass(frozen=True)
class LoaderConfig:
    """How the images are served to the model."""

    batch_size: int = 32
    workers: int = 4


@dataclass(frozen=True)
class OptimizerConfig:
    """Settings of AdamW, which corrects the weights."""

    learning_rate: float = 0.004
    weight_decay: float = 0.01
    momentum: float = 0.9
    gradient_limit: float = 10.0


@dataclass(frozen=True)
class SchedulerConfig:
    """Change of the learning rate during the training."""

    warmup_epochs: float = 1.0
    warmup_start_learning_rate: float = 0.00008
    min_learning_rate: float = 0.00008


@dataclass(frozen=True)
class EmaConfig:
    """Moving average of the weights."""

    decay: float = 0.9998


@dataclass(frozen=True)
class LossConfig:
    """Importance and shape of each error."""

    heat: float = 1.0
    size: float = 1.0
    offset: float = 0.5
    # "class" is a reserved word in Python, so the attribute ends with "_".
    class_: float = 0.5
    level_limits: tuple = (96.0, 256.0)
    spread: float = 0.09
    smallest_spread: float = 0.35
    empty_power: float = 4.0
    focus_power: float = 2.0
    box_radius: int = 1
    box_jitter: float = 0.0
    label_smoothing: float = 0.05


@dataclass(frozen=True)
class CheckpointConfig:
    """What is saved, and from where a training starts."""

    resume: bool = True
    start_from: str | None = None
    keep: int | None = 3
    best_metric: str = "map50_95"


@dataclass(frozen=True)
class TrainConfig:
    """Settings of the training."""

    device: str = "auto"
    epochs: int = 100
    images_per_epoch: int | None = None
    threads: int | None = None
    seed: int = 0
    mixed_precision: bool = True
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    ema: EmaConfig = field(default_factory=EmaConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)


@dataclass(frozen=True)
class EvalConfig:
    """Settings of the measures and of the pictures of results."""

    device: str = "auto"
    score_minimum: float = 0.0
    score_threshold: float | None = None
    examples: int = 8
    epoch_pictures: int = 8


@dataclass(frozen=True)
class OutputConfig:
    """Place of the files that the programs write."""

    folder: str = "runs/picxel"


@dataclass(frozen=True)
class Config:
    """All the settings."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict:
        """Return plain dictionaries, with the names of the YAML file."""
        return rename_keys(asdict(self))


def rename_keys(values: dict) -> dict:
    """Give to each key the name that it has in the YAML file.

    Args:
        values: Attributes of the settings. "class_" is the only one with
            another name than its key.

    Returns:
        The same values, with the names of the file.
    """
    return {
        key.rstrip("_"): rename_keys(value)
        if isinstance(value, dict)
        else value
        for key, value in values.items()
    }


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
    if type(None) in get_args(hint):
        # The type is written "int | None", and null is accepted.
        return (
            None
            if value is None
            else convert_value(get_args(hint)[0], value, name)
        )
    if value is None:
        raise ValueError(message)
    if hint is bool and not isinstance(value, bool):
        raise ValueError(f"The key '{name}' must be true or false.")
    try:
        # YAML reads 1e-3 as a text, so the conversion is necessary.
        return hint(value)
    except (TypeError, ValueError) as error:
        raise ValueError(message) from error


def build_section(kind: type, values: Any, name: str) -> Any:
    """Build one section and refuse the keys that do not exist.

    Args:
        kind: Class of the section.
        values: Keys and values read in the file.
        name: Name of the section, for the error messages.

    Returns:
        An object of the class `kind`.
    """
    hints = get_type_hints(kind)
    attributes = {key.rstrip("_"): key for key in hints}
    unknown = []
    settings = {}
    if not isinstance(values, dict):
        raise ValueError(f"The key '{name}' is a section, not a value.")
    unknown = sorted(set(values) - set(attributes))
    if unknown:
        raise ValueError(
            f"The section '{name or 'top'}' does not know these keys: "
            f"{unknown}. "
            f"It knows these ones: {sorted(attributes)}."
        )
    for key, value in values.items():
        settings[attributes[key]] = convert_value(
            hints[attributes[key]], value, f"{name}.{key}".lstrip(".")
        )
    return kind(**settings)


def is_range(values: tuple, lowest: float = 0.0) -> bool:
    """Say whether a setting holds two rising numbers above a limit."""
    return len(values) == 2 and lowest < values[0] <= values[1]


def are_odd(values: tuple, count: int) -> bool:
    """Say whether a setting holds the right number of odd numbers."""
    return len(values) == count and all(value % 2 == 1 for value in values)


def data_rules(data: DataConfig) -> dict[str, bool]:
    """List the rules of the section "data".

    Args:
        data: Settings to check.

    Returns:
        Each rule, and whether it is respected.
    """
    augment = data.augment
    limits = (data.max_train_samples, data.max_test_samples)
    chances = (
        augment.flip_probability,
        augment.scale_probability,
        augment.invert_probability,
        augment.blur_probability,
    )
    return {
        "data.max_train_samples and data.max_test_samples must be positive, "
        "or null": all(limit is None or limit > 0 for limit in limits),
        "data.val_from_test must be above 0 and at most 1": (
            0 < data.val_from_test <= 1
        ),
        "data.sample_pictures cannot be negative": data.sample_pictures >= 0,
        "data.augment.scale needs two rising numbers above 0": is_range(
            augment.scale
        ),
        "data.augment.stretch needs two rising numbers above 0": is_range(
            augment.stretch
        ),
        "data.augment.blur_factor needs two rising numbers from 1": is_range(
            augment.blur_factor, 0.999
        ),
        "data.augment.shear must be between 0 and 45": (
            0 <= augment.shear <= 45
        ),
        "the probabilities of data.augment must be between 0 and 1": all(
            0 <= chance <= 1 for chance in chances
        ),
    }


def model_rules(model: ModelConfig) -> dict[str, bool]:
    """List the rules of the section "model".

    Args:
        model: Settings to check.

    Returns:
        Each rule, and whether it is respected.
    """
    backbone, regressor = model.backbone, model.box_regressor
    return {
        "model.max_detections must be positive": model.max_detections > 0,
        "model.preprocess.colour.weights needs three numbers": (
            len(model.preprocess.colour.weights) == 3
        ),
        "model.backbone.channels needs five even numbers": (
            len(backbone.channels) == 5
            and not any(width % 2 for width in backbone.channels)
        ),
        "model.backbone.blocks needs four numbers": len(backbone.blocks) == 4,
        "model.backbone.kernels needs four odd numbers": are_odd(
            backbone.kernels, 4
        ),
        "model.backbone.shrink_kernels needs four odd numbers": are_odd(
            backbone.shrink_kernels, 4
        ),
        "model.backbone.stem_stride must be 2, 4 or 8": (
            backbone.stem_stride in (2, 4, 8)
        ),
        "model.neck.channels must be even": model.neck.channels % 2 == 0,
        "model.neck.kernel must be odd": model.neck.kernel % 2 == 1,
        "model.box_regressor.first_confidence must be between 0 and 1": (
            0 < regressor.first_confidence < 1
        ),
        "model.box_regressor.first_size must be positive": (
            regressor.first_size > 0
        ),
        "model.classifier.dropout must be at least 0 and below 1": (
            0 <= model.classifier.dropout < 1
        ),
        "model.postprocess.nms_iou must be between 0 and 1": (
            0 <= model.postprocess.nms_iou <= 1
        ),
        "model.postprocess.nms_rounds must be positive": (
            model.postprocess.nms_rounds > 0
        ),
    }


def train_rules(train: TrainConfig) -> dict[str, bool]:
    """List the rules of the section "train".

    Args:
        train: Settings to check.

    Returns:
        Each rule, and whether it is respected.
    """
    limits = train.loss.level_limits
    counts = (train.images_per_epoch, train.threads, train.checkpoint.keep)
    return {
        f"train.device {DEVICE_RULE}": bool(
            re.fullmatch(DEVICE_NAMES, train.device)
        ),
        "train.epochs must be positive": train.epochs > 0,
        "train.images_per_epoch, train.threads and train.checkpoint.keep must "
        "be positive, or null": all(
            count is None or count > 0 for count in counts
        ),
        "train.loader.batch_size must be above 1": train.loader.batch_size > 1,
        "train.loader.workers cannot be negative": train.loader.workers >= 0,
        "train.loss.level_limits needs two rising numbers": (
            len(limits) == 2 and limits[0] < limits[1]
        ),
        "train.loss.box_radius cannot be negative": train.loss.box_radius >= 0,
        f"train.checkpoint.best_metric must be one of {list(BEST_METRICS)}": (
            train.checkpoint.best_metric in BEST_METRICS
        ),
    }


def eval_rules(settings: EvalConfig) -> dict[str, bool]:
    """List the rules of the section "eval".

    Args:
        settings: Settings to check.

    Returns:
        Each rule, and whether it is respected.
    """
    return {
        f"eval.device {DEVICE_RULE}": bool(
            re.fullmatch(DEVICE_NAMES, settings.device)
        ),
        "eval.examples and eval.epoch_pictures cannot be negative": (
            min(settings.examples, settings.epoch_pictures) >= 0
        ),
    }


def check_config(config: Config) -> None:
    """Refuse the settings that would fail later in a less clear way.

    Args:
        config: Settings to check.
    """
    rules = {
        **data_rules(config.data),
        **model_rules(config.model),
        **train_rules(config.train),
        **eval_rules(config.eval),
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
    config = build_section(Config, values, "")
    check_config(config)
    return config


def list_settings(values: dict, start: str = "") -> dict[str, Any]:
    """Write the full name of each setting beside its value.

    Args:
        values: Sections, keys and values.
        start: Name of the section that contains them, with a final point.

    Returns:
        Names such as "train.loader.workers", and their values.
    """
    settings = {}
    for key, value in values.items():
        if isinstance(value, dict):
            settings.update(list_settings(value, f"{start}{key}."))
        else:
            settings[start + key] = value
    return settings


def find_changes(old: dict, now: dict) -> dict[str, str]:
    """Compare two groups of settings.

    Args:
        old: Sections, keys and values of a checkpoint.
        now: Those of the present start.

    Returns:
        The names of the settings that differ, and a text such as
        "train.epochs: 100 -> 50" for each of them.
    """
    before, after = list_settings(old), list_settings(now)
    return {
        name: f"{name}: {before.get(name)} -> {after.get(name)}"
        for name in {**before, **after}
        if before.get(name) != after.get(name)
    }


def change_values(values: dict, changes: list[str]) -> None:
    """Apply the changes asked on the command line.

    Args:
        values: Sections, keys and values of the file. They are changed.
        changes: Texts such as "train.epochs=5".
    """
    place = values
    sections, key = [], ""
    name, sign, text = "", "", ""
    for change in changes:
        name, sign, text = change.partition("=")
        if not sign:
            raise ValueError(f"'{change}' must look like train.epochs=5.")
        *sections, key = name.strip().split(".")
        place = values
        for section in sections:
            place = place.setdefault(section, {})
            if not isinstance(place, dict):
                raise ValueError(f"'{name}' does not exist in the settings.")
        place[key] = yaml.safe_load(text)


def load_config(path: Path, changes: list[str] | None = None) -> Config:
    """Read the settings in a YAML file.

    Args:
        path: Path of the file.
        changes: Changes asked on the command line, which win over the file.

    Returns:
        The complete and checked settings.
    """
    text = Path(path).read_text(encoding="utf-8")
    values = yaml.safe_load(text) or {}
    change_values(values, changes or [])
    return config_from_dict(values)


def add_config_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that every program needs to read the settings.

    Args:
        parser: Parser to complete.
    """
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("configs/cocov2.yaml"),
        help="YAML file with the settings.",
    )
    parser.add_argument(
        "--set",
        dest="changes",
        metavar="KEY=VALUE",
        nargs="+",
        action="extend",
        help='Change some settings, for example "--set train.epochs=5".',
    )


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
