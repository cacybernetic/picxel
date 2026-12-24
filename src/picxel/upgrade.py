"""Read the checkpoints written by the older versions of the program.

The next versions only had some settings at another place. `NEW_PLACES` says
where each of them is now.

The first version kept the backbone, the neck and the regressor in one module
called "network", and it arranged the settings in another way. The numbers are
the same, so only the names change:

    network.stem.0 ...      ->  backbone.first ...
    network.stages.0 ...    ->  backbone.stages.1 ...
    network.joins.0 ...     ->  neck.joins.0 ...
    network.heads.0 ...     ->  regressor.heads.0 ...
"""

import copy
import re

from picxel.config import config_from_dict

# Start of each old name, and start of the new one.
NEW_NAMES = {
    "network.stem.0.": "backbone.first.",
    "network.stem.1.": "backbone.stages.0.0.",
    "network.stem.2.": "backbone.stages.0.1.",
    "network.stages.0.": "backbone.stages.1.",
    "network.stages.1.": "backbone.stages.2.",
    "network.stages.2.": "backbone.stages.3.",
    "network.from_deep.": "neck.from_deep.",
    "network.from_middle.": "neck.from_middle.",
    "network.joins.": "neck.joins.",
    "network.heads.": "regressor.heads.",
    "classifier.layers.2.": "classifier.layers.3.",
}

# Old place of each setting that has moved, and its new place.
NEW_PLACES = {
    "data.preprocess": "model.preprocess",
    "model.channels": "model.backbone.channels",
    "model.blocks": "model.backbone.blocks",
    "model.kernels": "model.backbone.kernels",
    "model.shrink_kernels": "model.backbone.shrink_kernels",
    "model.stem_stride": "model.backbone.stem_stride",
    "model.neck_channels": "model.neck.channels",
    "model.neck_kernel": "model.neck.kernel",
    "eval.nms_iou": "model.postprocess.nms_iou",
    "eval.nms_rounds": "model.postprocess.nms_rounds",
}


def rename_weight(name: str) -> str:
    """Give its new name to one group of weights.

    Args:
        name: Old name. The names of the moving average start with "module.".

    Returns:
        The new name, or the same name when it did not change.
    """
    start, rest = re.fullmatch(r"(module\.)?(.*)", name).groups()
    for old, new in NEW_NAMES.items():
        if rest.startswith(old):
            return (start or "") + new + rest[len(old) :]
    return name


def upgrade_preprocess(old: dict) -> dict:
    """Arrange the old settings of the preprocessor in the new way.

    Args:
        old: Old section "data.preprocess".

    Returns:
        The new section "model.preprocess".
    """
    same = ("input_size", "reduction", "band_level", "strip_rows")
    return {
        **{key: old[key] for key in same if key in old},
        "shape": {"edge_factor": old["edge_factor"]},
        "colour": {
            "reduction": old["colour_reduction"],
            "factor": old["colour_factor"],
            "weights": old["colour_weights"],
            "floor": old["colour_floor"],
        },
    }


def upgrade_data(old: dict) -> dict:
    """Arrange the old section "data" in the new way.

    Args:
        old: All the old settings.

    Returns:
        The new section. The old number of validation images is not a share,
        so it is left out.
    """
    data, augment = old["data"], old["data"]["augment"]
    low, high = augment["zoom"]
    kept = ("brightness", "contrast", "saturation", "visible_share")
    return {
        "classes_file": f"{data['root']}/data.yaml",
        "train_data": f"{data['root']}/{data['train']}",
        "test_data": f"{data['root']}/{data['test']}",
        "split_seed": old["train"]["seed"],
        "sample_pictures": old["output"]["render_images"],
        "augment": {
            **{key: augment[key] for key in kept},
            "flip_probability": augment["flip"],
            "scale": (1 / high, 1 / low),
            "scale_probability": augment.get("zoom_chance", 1.0),
        },
        "filter": {"ignore_empty_boxes": data["ignore_empty_boxes"]},
    }


def upgrade_model(old: dict) -> dict:
    """Arrange the old section "model" in the new way.

    Args:
        old: All the old settings.

    Returns:
        The new section.
    """
    model = old["model"]
    return {
        "preprocess": upgrade_preprocess(old["data"]["preprocess"]),
        "channels": (model["first_width"], *model["widths"]),
        "blocks": (0, *model["depths"]),
        "kernels": (3, *model["kernels"]),
        "shrink_kernels": (3, *[model["shrink_kernel"]] * 3),
        "neck_channels": model["widths"][1],
        "neck_kernel": model["neck_kernel"],
        "classifier": {"hidden": model["hidden"]},
        "max_detections": model["max_detections"],
    }


def upgrade_train(old: dict) -> dict:
    """Arrange the old sections "train" and "loss" in the new way.

    Args:
        old: All the old settings.

    Returns:
        The new section.
    """
    train, loss = old["train"], dict(old["loss"])
    rate = train["learning_rate"]
    same = ("epochs", "images_per_epoch", "seed", "device", "mixed_precision")
    loss["class"] = loss.pop("class_name")
    return {
        **{key: train[key] for key in same},
        "loader": {
            "batch_size": train["batch_size"],
            "workers": old["data"]["workers"],
        },
        "optimizer": {
            key: train[key]
            for key in (
                "learning_rate",
                "weight_decay",
                "momentum",
                "gradient_limit",
            )
        },
        "scheduler": {
            "warmup_epochs": train["warmup_epochs"],
            "warmup_start_learning_rate": 0.02 * rate,
            "min_learning_rate": train["final_ratio"] * rate,
        },
        "ema": {"decay": train["average_decay"]},
        "loss": {**loss, "label_smoothing": train["label_smoothing"]},
        "checkpoint": {"keep": old["output"]["keep_checkpoints"]},
    }


def upgrade_config(old: dict) -> dict:
    """Arrange all the old settings in the new way.

    Args:
        old: Settings saved by the first version.

    Returns:
        The same settings, at the places of the second version.
    """
    model, output = old["model"], old["output"]
    return {
        "data": upgrade_data(old),
        "model": upgrade_model(old),
        "train": upgrade_train(old),
        "eval": {
            "nms_iou": model["overlap_limit"],
            "nms_rounds": model["suppression_rounds"],
            "examples": output["render_images"],
            "epoch_pictures": output["render_images"],
        },
        "output": {"folder": f"{output['folder']}/{output['name']}"},
    }


def move_settings(old: dict) -> dict:
    """Put each setting at its present place.

    Args:
        old: Settings saved by any version after the first one.

    Returns:
        The same settings. Those of the present version do not change.
    """
    values = copy.deepcopy(old)
    section, key, place = "", "", values
    for before, after in NEW_PLACES.items():
        section, key = before.split(".")
        if key in values.get(section, {}):
            place = values
            for name in after.split(".")[:-1]:
                place = place.setdefault(name, {})
            place[after.split(".")[-1]] = values[section].pop(key)
    return values


def upgrade_state(state: dict) -> dict:
    """Make the content of an old file usable by the present detector.

    Args:
        state: Values of a checkpoint or of a file best.pt.

    Returns:
        The same values with the new names. A recent file does not change. The
        optimiser numbers the weights by their order, which did not change.
    """
    config = state.get("config", {})
    first = "loss" in config
    moved = move_settings(upgrade_config(config) if first else config)
    if moved == config:
        return state
    state = {**state, "config": config_from_dict(moved).to_dict()}
    if not first:
        return state
    for part in ("model", "detector", "average"):
        if part in state:
            state[part] = {
                rename_weight(name): value
                for name, value in state[part].items()
            }
    return state
