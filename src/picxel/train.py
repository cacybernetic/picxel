"""Train the picxel detector.

    filter the files --> show samples --> epoch 1 --> epoch 2 --> ...
                                             |
                    train --> validate --> best.pt? --> checkpoint, curves

The program continues the newest run if it has a checkpoint. Otherwise, it
starts a new run.

Example:
    .venv/bin/python src/picxel/train.py -c configs/cocov2.yaml
    .venv/bin/python src/picxel/train.py --set train.epochs=5
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import torchinfo
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

# Python must know the "src" folder to find picxel when this file is run alone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from picxel import engine, render  # noqa: E402
from picxel.checkpoint import (  # noqa: E402
    choose_run,
    load_newest,
    load_state,
    save_checkpoint,
    save_state,
)
from picxel.config import (  # noqa: E402
    BEST_METRICS,
    FREE_SETTINGS,
    Config,
    add_config_options,
    find_changes,
    load_config,
    save_config,
)
from picxel.curves import save_curves  # noqa: E402
from picxel.dataset import (  # noqa: E402
    Augmenter,
    Batch,
    DetectionDataset,
    EpochSampler,
    allow_many_files,
    build_loader,
    choose_validation,
    read_class_names,
    read_test_images,
    read_train_images,
)
from picxel.history import (  # noqa: E402
    describe_epoch,
    make_row,
    save_history,
)
from picxel.logs import get_logger, show_text, start_logs  # noqa: E402
from picxel.loss import LOSS_NAMES, DetectionLoss  # noqa: E402
from picxel.metrics import measure  # noqa: E402
from picxel.model import Detector  # noqa: E402
from picxel.schedule import average_weights, learning_rate_at  # noqa: E402

log = get_logger("train")


def group_weights(detector: nn.Module, decay: float) -> list[dict]:
    """Separate the weights that shrink a little at each step.

    Args:
        detector: Detector to train.
        decay: Strength of the shrinking.

    Returns:
        Two groups for the optimiser. The filters shrink, but the shifts and
        the normalisation layers do not.
    """
    weights = list(detector.parameters())
    return [
        {"params": [w for w in weights if w.ndim > 1], "weight_decay": decay},
        {"params": [w for w in weights if w.ndim <= 1], "weight_decay": 0.0},
    ]


def check_changes(changes: dict[str, str]) -> None:
    """Refuse the changes that would make the saved weights useless.

    Args:
        changes: Result of `find_changes`.
    """
    refused = [
        text
        for name, text in changes.items()
        if name.startswith("model.") and not name.startswith(FREE_SETTINGS)
    ]
    if refused:
        raise ValueError(
            "The weights of the checkpoint need the old value of these "
            f"settings: {'; '.join(refused)}. Put it back, or use --new-run "
            "to start again."
        )


class Trainer:
    """Repeat the epochs and save what they produce."""

    def __init__(
        self,
        config: Config,
        detector: Detector,
        loaders: tuple[DataLoader, DataLoader],
        names: list[str],
        run: Path,
        device: torch.device,
    ) -> None:
        """Prepare the tools of the training.

        Args:
            config: All the settings.
            detector: Detector to train.
            loaders: Batches of the training and of the validation.
            names: Names of the classes.
            run: Folder that receives the files.
            device: Device that does the work.
        """
        settings = config.train
        self.config = config
        self.device = device
        self.names = names
        self.run = run
        self.train_loader, self.valid_loader = loaders
        self.detector = detector.to(device)
        # The average of the last weights detects better than the last ones.
        self.average = AveragedModel(
            self.detector,
            multi_avg_fn=average_weights(settings.ema.decay),
            use_buffers=True,
        )
        self.optimiser = torch.optim.AdamW(
            group_weights(self.detector, settings.optimizer.weight_decay),
            lr=settings.optimizer.learning_rate,
            betas=(settings.optimizer.momentum, 0.999),
            fused=True,
        )
        self.mixed = settings.mixed_precision and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.mixed)
        self.criterion = DetectionLoss(settings.loss).to(device)
        self.rows: list[dict] = []

    def state(self) -> dict:
        """Return all that a resumed training needs."""
        return {
            "epoch": len(self.rows),
            "detector": self.detector.state_dict(),
            "average": self.average.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rows": self.rows,
            "config": self.config.to_dict(),
            "names": self.names,
        }

    def resume(self, state: dict) -> None:
        """Continue from a checkpoint.

        Args:
            state: Values saved by a previous training.
        """
        changes = find_changes(state["config"], self.config.to_dict())
        check_changes(changes)
        if state["names"] != self.names:
            raise ValueError(
                "The checkpoint has other classes. Use --new-run to start "
                "again."
            )
        self.detector.load_state_dict(state["detector"])
        self.average.load_state_dict(state["average"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.scaler.load_state_dict(state["scaler"])
        self.rows = state["rows"]
        if changes:
            log.warning(
                "These settings have changed since the checkpoint: "
                f"{'; '.join(changes.values())}."
            )
        log.info(f"The training continues after epoch {state['epoch']}.")

    def set_learning_rate(self, epoch: int, step: int) -> float:
        """Apply the learning rate of one step.

        Args:
            epoch: Number of the epoch, from 1.
            step: Number of the batch in the epoch, from 0.

        Returns:
            The learning rate.
        """
        progress = epoch - 1 + step / len(self.train_loader)
        rate = learning_rate_at(progress, self.config.train)
        for group in self.optimiser.param_groups:
            group["lr"] = rate
        return rate

    def learn_batch(self, batch: Batch, meter: engine.SpeedMeter) -> Tensor:
        """Correct the weights once.

        Args:
            batch: Images and true boxes, on the right device.
            meter: Counter of the time.

        Returns:
            The five errors, on the processor.
        """
        channels = batch.images
        features = None
        errors = torch.zeros(len(LOSS_NAMES))
        with meter.measure("prepare"), torch.no_grad():
            channels = self.detector.preprocessor(batch.images, batch.sizes)
        with meter.measure("model"):
            with torch.autocast(self.device.type, enabled=self.mixed):
                features = self.detector.read_channels(channels)
            errors = engine.measure_errors(
                self.detector, self.criterion, features, batch
            )
            self.correct_weights(errors[0])
        meter.images += len(batch.sizes)
        return errors.detach().cpu()

    def correct_weights(self, error: Tensor) -> None:
        """Move the weights in the direction that reduces the error.

        Args:
            error: Total error of the batch.
        """
        weights = list(self.detector.parameters())
        limit = self.config.train.optimizer.gradient_limit
        self.optimiser.zero_grad(set_to_none=True)
        if not torch.isfinite(error):
            log.warning("The error is not a number, so this batch is skipped.")
            return
        self.scaler.scale(error).backward()
        self.scaler.unscale_(self.optimiser)
        nn.utils.clip_grad_norm_(weights, limit)
        self.scaler.step(self.optimiser)
        self.scaler.update()
        self.average.update_parameters(self.detector)

    def learn_epoch(self, epoch: int) -> engine.PassResult:
        """Read the training images once.

        Args:
            epoch: Number of the epoch, from 1.

        Returns:
            The mean errors and the speed.
        """
        meter = engine.SpeedMeter(self.device)
        errors = engine.ErrorMeter()
        bar = engine.open_bar(self.train_loader, self.title(epoch, "train"))
        self.train_loader.batch_sampler.sampler.epoch = epoch
        self.detector.train()
        for step, batch in enumerate(bar):
            self.set_learning_rate(epoch, step)
            errors.add(self.learn_batch(batch.move(self.device), meter))
            engine.show_progress(bar, meter.fps, errors.means())
        return engine.PassResult(errors.means(), meter.summary(), [])

    def title(self, epoch: int, name: str) -> str:
        """Return the text on the left of a progress bar."""
        return f"Epoch {epoch}/{self.config.train.epochs} {name}"

    def run_epoch(self, epoch: int) -> None:
        """Train, validate, save and explain one epoch.

        Args:
            epoch: Number of the epoch, from 1.
        """
        start = time.perf_counter()
        learnt = self.learn_epoch(epoch)
        checked = engine.run_detection(
            self.average.module.fuse(),
            self.criterion,
            self.valid_loader,
            self.device,
            self.title(epoch, "valid"),
            self.config.eval.score_minimum,
        )
        measures, _ = measure(
            checked.images, len(self.names), self.config.eval.score_threshold
        )
        rate = self.optimiser.param_groups[0]["lr"]
        passes = {"train": learnt, "valid": checked}
        name = BEST_METRICS[self.config.train.checkpoint.best_metric]
        best = max((row[name] for row in self.rows), default=-1.0)
        seconds = time.perf_counter() - start
        self.rows.append(make_row(epoch, seconds, rate, passes, measures))
        if measures[name] > best:
            self.save_best(epoch, checked)
        else:
            log.info("The best model did not change.")
        self.finish_epoch(epoch)

    def finish_epoch(self, epoch: int) -> None:
        """Save the checkpoint and the history, then show the results.

        Args:
            epoch: Number of the epoch, from 1.
        """
        keep = self.config.train.checkpoint.keep
        save_checkpoint(self.state(), self.run, epoch, keep)
        save_history(self.rows, self.run / "history.csv")
        save_curves(self.rows, self.run / "curves.png")
        log.info("The results of the epoch follow.")
        show_text(describe_epoch(self.rows, self.config.train.epochs))

    def save_best(self, epoch: int, checked: engine.PassResult) -> None:
        """Save the best weights and a picture of what they find.

        Args:
            epoch: Number of the epoch, from 1.
            checked: Result of the validation.
        """
        dataset = self.valid_loader.dataset
        count = self.config.eval.epoch_pictures
        metric = self.config.train.checkpoint.best_metric
        chosen = self.valid_loader.batch_sampler.sampler.chosen
        state = {
            "epoch": epoch,
            "model": self.average.module.state_dict(),
            "config": self.config.to_dict(),
            "names": self.names,
            "measures": self.rows[-1],
            "validation": [dataset.images.path(i).name for i in chosen],
        }
        save_state(state, self.run / "best.pt")
        log.success(f"The {metric} is the best so far, so best.pt was saved.")
        if count == 0:
            return
        render.save_results(
            dataset,
            checked.images[:count],
            self.names,
            self.rows[-1]["threshold"],
            copy.deepcopy(self.detector.preprocessor).cpu(),
            self.run / "renders" / f"best_epoch_{epoch:04d}.jpg",
        )

    def fit(self) -> None:
        """Run all the epochs that are left."""
        epochs = self.config.train.epochs
        if len(self.rows) >= epochs:
            log.info(
                f"The {epochs} epochs of {self.run} are already done. Raise "
                "train.epochs to continue, or use --new-run to start again."
            )
        for epoch in range(len(self.rows) + 1, epochs + 1):
            self.run_epoch(epoch)
        log.success(f"The training is finished. See the folder {self.run}.")


def build_loaders(
    config: Config, class_count: int
) -> tuple[DataLoader, DataLoader]:
    """Filter the files and prepare the batches.

    Args:
        config: All the settings.
        class_count: Number of classes.

    Returns:
        The batches of the training, and those of the validation. The
        validation images come from the test set.
    """
    data, settings = config.data, config.train
    preprocess = config.model.preprocess
    size, workers = settings.loader.batch_size, settings.loader.workers
    learnt = read_train_images(data, class_count, workers)
    tested = read_test_images(data, class_count, workers)
    chosen = choose_validation(
        len(tested), data.val_from_test, data.split_seed
    )
    order = EpochSampler(
        torch.arange(len(learnt)).numpy(),
        settings.images_per_epoch,
        True,
        settings.seed,
    )
    changes = Augmenter(
        data.augment, preprocess.band_level, preprocess.input_size
    )
    train_set = DetectionDataset(learnt, changes, settings.seed)
    valid_set = DetectionDataset(tested, None, settings.seed)
    valid_order = EpochSampler(chosen, None, False, settings.seed)
    return (
        build_loader(train_set, order, size, workers, True),
        build_loader(valid_set, valid_order, size, workers, False),
    )


def show_samples(
    loaders: tuple[DataLoader, DataLoader],
    detector: Detector,
    names: list[str],
    config: Config,
    run: Path,
) -> None:
    """Draw some images before the training, to check them by eye.

    Args:
        loaders: Batches of the training and of the validation.
        detector: Detector whose preprocessor is shown.
        names: Names of the classes.
        config: All the settings.
        run: Folder that receives the pictures.
    """
    folder = run / "samples"
    count = config.data.sample_pictures
    chosen = []
    if count == 0:
        return
    for name, loader in zip(("train", "valid"), loaders):
        chosen = [index for _, index in loader.batch_sampler.sampler]
        render.save_samples(
            loader.dataset,
            chosen[:count],
            detector.preprocessor,
            names,
            folder / f"samples_{name}",
        )
    log.info(f"The samples were drawn in {folder}. Look at them first.")


def describe_parts(summary: torchinfo.ModelStatistics) -> str:
    """Write the size and the cost of each part of the detector.

    Args:
        summary: Description of all the layers, in the order of the work.

    Returns:
        The lines of a table.
    """
    lines = ["part".ljust(16) + f"{'weights':>10}{'multiply-adds':>16}"]
    name = ""
    costs, weights = {}, {}
    for layer in summary.summary_list:
        if layer.depth == 1:
            name = layer.class_name
            costs[name], weights[name] = 0, layer.num_params
        elif layer.depth > 1 and layer.is_leaf_layer:
            costs[name] += layer.macs
    for name, cost in costs.items():
        lines.append(
            f"  {name}".ljust(16)
            + f"{weights[name]:>10,}"
            + f"{cost / 1e6:>14.1f} M"
        )
    return "\n".join(lines)


def show_network(detector: Detector, input_size: int) -> None:
    """Display every layer of the detector.

    Args:
        detector: Detector to describe, on the processor.
        input_size: Side of the image given as an example.
    """
    image = torch.zeros(1, 3, input_size, input_size, dtype=torch.uint8)
    size = torch.tensor([[input_size, input_size]])
    summary = torchinfo.summary(
        detector,
        input_data=(image, size),
        depth=6,
        col_names=("input_size", "output_size", "num_params", "mult_adds"),
        row_settings=("depth", "var_names"),
        verbose=0,
    )
    log.info("The architecture of the detector follows.")
    show_text(str(summary))
    show_text(describe_parts(summary))
    log.info(
        f"The layers need {summary.total_mult_adds / 1e6:.1f} million "
        "multiply-adds for each image."
    )


def build_parser() -> argparse.ArgumentParser:
    """Describe the options of the command line.

    Returns:
        Parser that reads the settings file and the choice of the run.
    """
    parser = argparse.ArgumentParser(description="Train the detector.")
    add_config_options(parser)
    parser.add_argument(
        "--new-run",
        action="store_true",
        help="Start a new run even if a checkpoint exists.",
    )
    return parser


def load_first_weights(detector: Detector, path: Path) -> None:
    """Start from the weights of another training.

    Args:
        detector: Detector to change.
        path: File best.pt of the other training. Its weights are used where
            they have the right size. With other classes, only the last layer
            of the classifier starts from random numbers.
    """
    fresh = detector.state_dict()
    saved = load_state(path)["model"]
    kept = {
        name: value
        for name, value in saved.items()
        if name in fresh and value.shape == fresh[name].shape
    }
    detector.load_state_dict({**fresh, **kept})
    log.info(
        f"{len(kept)} of {len(fresh)} groups of weights come from {path}."
    )


def make_first_detector(
    config: Config, class_count: int, continues: bool
) -> Detector:
    """Build the detector with its first weights.

    Args:
        config: All the settings.
        class_count: Number of classes.
        continues: A checkpoint will replace these weights, so
            "train.checkpoint.start_from" is not used.

    Returns:
        The detector to train.
    """
    first = config.train.checkpoint.start_from
    torch.manual_seed(config.train.seed)
    detector = engine.make_detector(config, class_count)
    if first and not continues:
        load_first_weights(detector, Path(first))
    return detector


def prepare_trainer(config: Config, run: Path) -> Trainer:
    """Build all that the training needs, and show it.

    Args:
        config: All the settings.
        run: Folder that receives the files.

    Returns:
        The trainer, which continues from the last checkpoint if there is one.
    """
    names = read_class_names(Path(config.data.classes_file))
    device = engine.choose_device(config.train.device)
    state = load_newest(run)
    loaders = build_loaders(config, len(names))
    detector = make_first_detector(config, len(names), state is not None)
    show_samples(loaders, detector, names, config, run)
    show_network(detector, config.model.preprocess.input_size)
    trainer = Trainer(config, detector, loaders, names, run, device)
    log.info(f"The device is {device}, and the results go to {run}.")
    if state is None:
        log.info("There is no checkpoint, so a new run starts.")
    else:
        trainer.resume(state)
    return trainer


def start_training(options: argparse.Namespace) -> None:
    """Prepare the folder of the run, then train.

    Args:
        options: Options of the command line.
    """
    config = load_config(options.config, options.changes)
    fresh = options.new_run or not config.train.checkpoint.resume
    run = choose_run(Path(config.output.folder), fresh)
    start_logs(run / "train.log")
    allow_many_files()
    engine.set_threads(config.train.threads)
    save_config(config, run / "config.yaml")
    prepare_trainer(config, run).fit()


def main() -> None:
    """Read the command line and train the detector."""
    options = build_parser().parse_args()
    start_logs()
    try:
        start_training(options)
    except (OSError, ValueError) as error:
        log.error(f"{error}")
        sys.exit(1)
    except KeyboardInterrupt:
        log.warning("The training was stopped. Start it again to continue.")
        sys.exit(130)


if __name__ == "__main__":
    main()
