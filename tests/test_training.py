"""Tests of the complete programs on a very small dataset."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from picxel.checkpoint import (
    choose_run,
    list_checkpoints,
    load_newest,
    save_checkpoint,
)
from picxel.config import (
    OptimizerConfig,
    SchedulerConfig,
    TrainConfig,
    config_from_dict,
    find_changes,
)
from picxel.history import format_time
from picxel.schedule import learning_rate_at
from picxel.train import check_changes

PROGRAMS = Path(__file__).resolve().parents[1] / "src" / "picxel"


def run_program(name: str, *options: object) -> subprocess.CompletedProcess:
    """Run one program of the project and return what it wrote."""
    return subprocess.run(
        [sys.executable, PROGRAMS / name, *map(str, options)],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_checkpoints_rotate(tmp_path: Path) -> None:
    """Only the newest checkpoints stay, and a damaged one is skipped."""
    run = choose_run(tmp_path, False)
    for epoch in range(1, 6):
        save_checkpoint({"epoch": epoch}, run, epoch, 2)
    names = [path.name for path in list_checkpoints(run)]
    assert names == ["epoch_0004.pt", "epoch_0005.pt"]
    assert load_newest(run) == {"epoch": 5}
    list_checkpoints(run)[-1].write_bytes(b"damaged")
    assert load_newest(run) == {"epoch": 4}
    save_checkpoint({"epoch": 6}, run, 6, None)
    assert len(list_checkpoints(run)) == 3


def test_choice_of_the_run(tmp_path: Path) -> None:
    """A run continues if it has a checkpoint, unless a new one is asked."""
    first = choose_run(tmp_path, False)
    assert first.name == "run001" and load_newest(first) is None
    assert choose_run(tmp_path, True) == first
    save_checkpoint({"epoch": 1}, first, 1, 2)
    assert choose_run(tmp_path, False) == first
    assert choose_run(tmp_path, True).name == "run002"


def test_weights_refuse_another_network() -> None:
    """Another dropout or suppression is accepted, but not another neck."""
    free = {"classifier": {"dropout": 0.1}, "postprocess": {"nms_iou": 0.5}}
    old = config_from_dict({}).to_dict()
    now = config_from_dict({"model": free}).to_dict()
    other = config_from_dict({"model": {"neck": {"kernel": 3}}}).to_dict()
    changes = find_changes(old, now)
    assert find_changes(old, old) == {}
    assert list(changes) == [
        "model.classifier.dropout",
        "model.postprocess.nms_iou",
    ]
    check_changes(changes)
    with pytest.raises(ValueError, match="model.neck.kernel: 5 -> 3"):
        check_changes(find_changes(old, other))


def test_learning_rate_rises_then_falls() -> None:
    """The rate reaches its top after the warm-up and ends very low."""
    settings = TrainConfig(
        epochs=10,
        optimizer=OptimizerConfig(learning_rate=1.0),
        scheduler=SchedulerConfig(1.0, 0.02, 0.1),
    )
    assert learning_rate_at(0.0, settings) == pytest.approx(0.02)
    assert learning_rate_at(0.5, settings) == pytest.approx(0.51)
    assert learning_rate_at(1.0, settings) == pytest.approx(1.0)
    assert learning_rate_at(10.0, settings) == pytest.approx(0.1)


def test_times_are_written_in_words() -> None:
    """The lengths of time are easy to read."""
    assert format_time(39.2) == "39 s"
    assert format_time(125) == "2 min 05 s"
    assert format_time(7380) == "2 h 03 min"


def write_settings(values: dict, epochs: int, path: Path) -> Path:
    """Write the settings of a small training.

    Args:
        values: All the settings.
        epochs: Number of epochs.
        path: YAML file to write.

    Returns:
        The path of the file.
    """
    train = {**values["train"], "epochs": epochs}
    path.write_text(yaml.safe_dump({**values, "train": train}))
    return path


@pytest.fixture
def trained(small_values: dict, tmp_path: Path) -> tuple[Path, Path]:
    """Train for two epochs, and give the settings file and the run folder."""
    path = write_settings(small_values, 2, tmp_path / "toy.yaml")
    done = run_program("train.py", "-c", path)
    assert done.returncode == 0, done.stderr
    assert "There is no checkpoint, so a new run starts." in done.stderr
    assert "info    [checkpoint]: The checkpoint of epoch 2" in done.stderr
    assert "Epoch 2/2 valid 100%" in done.stderr
    for part in ("Backbone", "Neck", "BoxRegressor", "Classifier"):
        assert f"\n  {part} " in done.stdout + done.stderr
    return path, tmp_path / "runs" / "toy" / "run001"


def test_training_continues(
    trained: tuple[Path, Path], small_values: dict
) -> None:
    """A second start continues, and every expected file exists."""
    path, run = trained
    write_settings(small_values, 3, path)
    done = run_program(
        "train.py", "-c", path, "--set", "model.classifier.dropout=0.1"
    )
    assert done.returncode == 0, done.stderr
    assert "The training continues after epoch 2." in done.stderr
    assert "model.classifier.dropout: 0.0 -> 0.1" in done.stderr
    assert len(load_newest(run)["rows"]) == 3
    assert len(list_checkpoints(run)) == 2
    assert len((run / "history.csv").read_text().splitlines()) == 4
    assert (run / "curves.png").exists()
    for name in ("train_resized.jpg", "valid_channels.png"):
        assert (run / "samples" / f"samples_{name}").exists()
    # The samples and the results stay in two different folders.
    assert list((run / "renders").glob("best_epoch_*.jpg"))
    assert not list((run / "renders").glob("samples_*"))


def test_evaluation_and_prediction(
    trained: tuple[Path, Path], dataset_root: Path, tmp_path: Path
) -> None:
    """The best weights can be evaluated and used on a photo."""
    path, run = trained
    photo = dataset_root / "test" / "images" / "000.jpg"
    test = run_program("evaluate.py", "-c", path, "--set", "eval.examples=1")
    found = run_program("predict.py", photo, "-c", path, "-o", tmp_path)
    assert test.returncode == 0, test.stderr
    assert "unseen (3)" in (run / "evaluation" / "report.txt").read_text()
    assert (run / "samples" / "samples_test_channels.png").exists()
    assert (run / "renders" / "test_results.jpg").exists()
    assert found.returncode == 0, found.stderr
    assert (tmp_path / "000_boxes.jpg").exists()


def test_new_training_starts_from_a_model(trained: tuple[Path, Path]) -> None:
    """The command line can start a new run from the best weights."""
    path, run = trained
    done = run_program(
        "train.py",
        "-c",
        path,
        "--set",
        "train.checkpoint.resume=false",
        f"train.checkpoint.start_from={run / 'best.pt'}",
        "train.epochs=1",
        "data.sample_pictures=0",
        "eval.epoch_pictures=0",
    )
    fresh = run.parent / "run002"
    assert done.returncode == 0, done.stderr
    assert "groups of weights come from" in done.stderr
    assert (fresh / "best.pt").exists()
    assert not (fresh / "samples").exists()
    assert not (fresh / "renders").exists()
