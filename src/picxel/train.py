"""Train the picxel detector.

    filter the files --> show samples --> epoch 1 --> epoch 2 --> ...
                                             |
                    train --> validate --> best.pt? --> checkpoint, curves

The program continues the newest run if it has a checkpoint. Otherwise, it
starts a new run.

Example:
    .venv/bin/python src/picxel/train.py -c configs/cocov2.yaml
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
    save_checkpoint,
    save_state,
)
from picxel.config import Config, load_config, save_config  # noqa: E402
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
from picxel.scan import Rules, load_images  # noqa: E402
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
            multi_avg_fn=average_weights(settings.average_decay),
            use_buffers=True,
        )
        self.optimiser = torch.optim.AdamW(
            group_weights(self.detector, settings.weight_decay),
            lr=settings.learning_rate,
            betas=(settings.momentum, 0.999),
            fused=True,
        )
        self.mixed = settings.mixed_precision and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.mixed)
        self.criterion = DetectionLoss(config.loss, settings.label_smoothing)
        self.criterion.to(device)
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
        now = self.config.to_dict()
        old = state["config"]
        if (
            state["names"] != self.names
            or old["model"] != now["model"]
            or old["data"]["preprocess"] != now["data"]["preprocess"]
        ):
            raise ValueError(
                "The checkpoint has other classes, or another 'model' or "
                "'data.preprocess' section. Use --new-run to start again."
            )
        self.detector.load_state_dict(state["detector"])
        self.average.load_state_dict(state["average"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.scaler.load_state_dict(state["scaler"])
        self.rows = state["rows"]
        if old != now:
            log.warning("Some settings have changed since the checkpoint.")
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
                features = self.detector.network(channels)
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
        limit = self.config.train.gradient_limit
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
        )
        measures, _ = measure(checked.images, len(self.names))
        rate = self.optimiser.param_groups[0]["lr"]
        passes = {"train": learnt, "valid": checked}
        best = max((row["map"] for row in self.rows), default=-1.0)
        seconds = time.perf_counter() - start
        self.rows.append(make_row(epoch, seconds, rate, passes, measures))
        if measures["map"] > best:
            self.save_best(epoch, checked)
        else:
            log.info("The best model did not change.")
        self.finish_epoch(epoch)

    def finish_epoch(self, epoch: int) -> None:
        """Save the checkpoint and the history, then show the results.

        Args:
            epoch: Number of the epoch, from 1.
        """
        keep = self.config.output.keep_checkpoints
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
        log.success(
            "The mAP@0.5:0.95 is the best so far, so best.pt was saved."
        )
        render.save_results(
            dataset,
            checked.images[: self.config.output.render_images],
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
    root = Path(data.root)
    rules = Rules(class_count, data.ignore_empty_boxes)
    learnt = load_images(root / data.train, rules, data.workers)
    tested = load_images(root / data.test, rules, data.workers)
    chosen = choose_validation(
        len(tested), data.validation_images, settings.seed
    )
    order = EpochSampler(
        torch.arange(len(learnt)).numpy(),
        settings.images_per_epoch,
        True,
        settings.seed,
    )
    changes = Augmenter(
        data.augment, data.preprocess.band_level, data.preprocess.input_size
    )
    train_set = DetectionDataset(learnt, changes, settings.seed)
    valid_set = DetectionDataset(tested, None, settings.seed)
    valid_order = EpochSampler(chosen, None, False, settings.seed)
    size, workers = settings.batch_size, data.workers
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
    folder = run / "renders"
    chosen = []
    folder.mkdir(exist_ok=True)
    for name, loader in zip(("train", "valid"), loaders):
        chosen = [index for _, index in loader.batch_sampler.sampler]
        render.save_samples(
            loader.dataset,
            chosen[: config.output.render_images],
            detector.preprocessor,
            names,
            folder / f"samples_{name}",
        )
    log.info(f"The samples were drawn in {folder}. Look at them first.")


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
        verbose=0,
    )
    log.info("The architecture of the detector follows.")
    show_text(str(summary))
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
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("configs/cocov2.yaml"),
        help="YAML file with the settings.",
    )
    parser.add_argument(
        "--new-run",
        action="store_true",
        help="Start a new run even if a checkpoint exists.",
    )
    return parser


def prepare_trainer(config: Config, run: Path) -> Trainer:
    """Build all that the training needs, and show it.

    Args:
        config: All the settings.
        run: Folder that receives the files.

    Returns:
        The trainer, which continues from the last checkpoint if there is one.
    """
    names = read_class_names(Path(config.data.root))
    device = engine.choose_device(config.train.device)
    state = load_newest(run)
    loaders = build_loaders(config, len(names))
    torch.manual_seed(config.train.seed)
    detector = engine.make_detector(config, len(names))
    show_samples(loaders, detector, names, config, run)
    show_network(detector, config.data.preprocess.input_size)
    trainer = Trainer(config, detector, loaders, names, run, device)
    log.info(f"The device is {device}, and the results go to {run}.")
    if state is None:
        log.info("There is no checkpoint, so a new run starts.")
    else:
        trainer.resume(state)
    return trainer


def main() -> None:
    """Read the command line and train the detector."""
    parser = build_parser()
    options = parser.parse_args()
    config = Config()
    run = Path()
    try:
        config = load_config(options.config)
        run = choose_run(
            Path(config.output.folder) / config.output.name, options.new_run
        )
        start_logs(run / "train.log")
        allow_many_files()
        save_config(config, run / "config.yaml")
        prepare_trainer(config, run).fit()
    except (OSError, ValueError) as error:
        log.error(f"{error}")
        sys.exit(1)
    except KeyboardInterrupt:
        log.warning("The training was stopped. Start it again to continue.")
        sys.exit(130)


if __name__ == "__main__":
    main()
