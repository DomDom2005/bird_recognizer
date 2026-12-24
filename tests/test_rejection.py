"""Open-set rejection: threshold choice, calibration file and "nie wiem" (APP_SPEC FR-B)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from bird_recognizer import demo
from bird_recognizer.cli import main
from bird_recognizer.config import RejectionConfig, load_config
from bird_recognizer.errors import ConfigError, DataError
from bird_recognizer.eval.evaluate import RunBundle, load_run
from bird_recognizer.rejection import (
    CALIBRATION_FILENAME,
    Threshold,
    choose_threshold,
    resolve_threshold,
    threshold_grid,
)
from support import make_catalog_with_audio, write_wav

BUNDLED = Path(__file__).resolve().parents[1] / "artifacts" / "demo-model"


def _scores(confidences: list[float]) -> np.ndarray:
    """Three-class rows that always predict class 0 with the given confidence."""
    return np.array([[value, (1 - value) / 2, (1 - value) / 2] for value in confidences])


def _argv(tmp_dir: Path, *rest: str) -> list[str]:
    return [
        "--env-file", str(tmp_dir / "nonexistent.env"),
        "--data-dir", str(tmp_dir / "data"),
        "--runs-dir", str(tmp_dir / "runs"),
        "--device", "cpu",
        *rest,
    ]  # fmt: skip


@pytest.fixture
def bundle(tmp_dir: Path) -> RunBundle:
    """Bundled CNN whose run directory is a temporary one without calibration."""
    run = load_run(load_config(env_file=None), BUNDLED, device=torch.device("cpu"))
    return replace(run, directory=tmp_dir)


# --------------------------------------------------------------------------- #
# Threshold choice
# --------------------------------------------------------------------------- #
def test_lowest_threshold_reaching_the_target_is_chosen() -> None:
    # Mistakes at 0.40 and 0.60; accuracy reaches 1.0 only above 0.60, where 6/8 remain.
    scores = _scores([0.40, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    result = choose_threshold([1, 1, 0, 0, 0, 0, 0, 0], scores, RejectionConfig())
    assert result["default_threshold"] == pytest.approx(0.61)
    assert result["target_met"] is True
    assert result["accuracy"] == 1.0
    assert result["coverage"] == 0.75
    assert result["n"] == 8


def test_unreachable_target_falls_back_to_best_covered_threshold() -> None:
    # Coverage of at least 0.5 keeps the mistake at 0.90, so accuracy peaks at 2/3 (3 of 4 left).
    scores = _scores([0.40, 0.70, 0.80, 0.90])
    result = choose_threshold([1, 0, 0, 1], scores, RejectionConfig())
    assert result["target_met"] is False
    assert result["default_threshold"] == pytest.approx(0.41)
    assert result["accuracy"] == pytest.approx(2 / 3, abs=1e-6)
    assert result["coverage"] == 0.75


def test_very_unsure_model_uses_the_lowest_candidate() -> None:
    scores = np.full((4, 12), 1 / 12)
    result = choose_threshold([0, 0, 0, 0], scores, RejectionConfig())
    assert result["default_threshold"] == 0.3
    assert result["target_met"] is False
    assert result["accuracy"] is None
    json.dumps(result, allow_nan=False)


def test_empty_validation_split_is_rejected() -> None:
    with pytest.raises(DataError, match="co najmniej jednego"):
        choose_threshold([], np.zeros((0, 3)), RejectionConfig())


def test_grid_covers_the_requested_range() -> None:
    grid = threshold_grid(0.3)
    assert grid[0] == 0.3
    assert grid[-1] == 0.99
    assert len(grid) == 70


# --------------------------------------------------------------------------- #
# Where the threshold comes from
# --------------------------------------------------------------------------- #
def test_threshold_sources_have_the_documented_priority(bundle: RunBundle) -> None:
    assert resolve_threshold(bundle) == Threshold(0.5, "fallback")
    (bundle.directory / CALIBRATION_FILENAME).write_text('{"default_threshold": 0.64}')
    assert resolve_threshold(bundle) == Threshold(0.64, "calibration")
    assert resolve_threshold(bundle, 0.8) == Threshold(0.8, "manual")
    assert resolve_threshold(bundle, 0.0) == Threshold(0.0, "manual")


@pytest.mark.parametrize(
    "text", ["to nie json", "[]", "{}", '{"default_threshold": 1.5}', '{"default_threshold": "a"}']
)
def test_broken_calibration_is_a_readable_error(bundle: RunBundle, text: str) -> None:
    (bundle.directory / CALIBRATION_FILENAME).write_text(text)
    with pytest.raises(DataError, match=CALIBRATION_FILENAME):
        resolve_threshold(bundle)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_manual_threshold_outside_range_is_rejected(bundle: RunBundle, value: float) -> None:
    with pytest.raises(ConfigError, match="próg"):
        resolve_threshold(bundle, value)


# --------------------------------------------------------------------------- #
# Demo answers
# --------------------------------------------------------------------------- #
def test_confidence_equal_to_the_threshold_is_accepted() -> None:
    assert Threshold(0.5, "manual").accepts(0.5)
    assert not Threshold(0.5, "manual").accepts(0.499999)


def test_rejected_note_never_shows_confidence_equal_to_the_threshold() -> None:
    note = demo.decision_note([("kos", 0.4999), ("rudzik", 0.3)], Threshold(0.5, "manual"), 12)
    assert "pewność to 49%, a próg 50%" in note


def test_unsure_recording_gets_nie_wiem_with_hints(bundle: RunBundle, tmp_dir: Path) -> None:
    audio = write_wav(tmp_dir / "ton.wav", seconds=6.0, freq=1000.0)
    label, figure, message = demo.predict_for_ui(bundle, str(audio), 0.99)
    assert label == "nie wiem"
    assert figure is not None
    assert "Najbliższe, ale niepewne" in message
    assert "eksperymentalny" in message


def test_confident_recording_keeps_top3(bundle: RunBundle, tmp_dir: Path) -> None:
    audio = write_wav(tmp_dir / "ton.wav", seconds=6.0, freq=1000.0)
    label, _figure, message = demo.predict_for_ui(bundle, str(audio), 0.0)
    assert isinstance(label, dict) and len(label) == 3
    assert "Najbliżej" in message
    assert "Nie wiem" not in message


def test_missing_calibration_is_stated_in_the_answer(bundle: RunBundle, tmp_dir: Path) -> None:
    audio = write_wav(tmp_dir / "ton.wav", seconds=6.0, freq=1000.0)
    assert "Próg jest tymczasowy" in demo.predict_for_ui(bundle, str(audio))[2]
    (tmp_dir / CALIBRATION_FILENAME).write_text('{"default_threshold": 0.99}')
    label, _figure, message = demo.predict_for_ui(bundle, str(audio))
    assert label == "nie wiem"
    assert "Próg jest tymczasowy" not in message


def test_switching_the_model_recomputes_the_answer(bundle: RunBundle, tmp_dir: Path) -> None:
    audio = str(write_wav(tmp_dir / "ton.wav", seconds=6.0, freq=1000.0))
    strict_dir = tmp_dir / "strict"
    strict_dir.mkdir()
    (strict_dir / CALIBRATION_FILENAME).write_text('{"default_threshold": 1.0}')
    (tmp_dir / CALIBRATION_FILENAME).write_text('{"default_threshold": 0.0}')
    app = demo.build_app({"a": bundle, "b": replace(bundle, directory=strict_dir)})
    event = next(item for item in app.fns.values() if item.name == "run")
    assert len(event.targets) == 2, "nagranie i wybór modelu"
    switch = event.fn
    assert isinstance(switch(audio, "a")[0], dict)
    assert switch(audio, "b")[0] == "nie wiem"
    label, figure, message = switch(None, "b")
    assert label == {} and figure is None
    assert "Model" in message


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_calibrate_writes_a_file_the_demo_uses(tmp_dir: Path, capsys) -> None:
    make_catalog_with_audio(tmp_dir / "data", per_species=4)
    assert main(_argv(tmp_dir, "prep", "cache")) == 0
    assert main(_argv(tmp_dir, "data", "split")) == 0
    assert main(_argv(tmp_dir, "--smoke", "train", "cnn")) == 0
    run_dir = next(path for path in (tmp_dir / "runs").iterdir() if path.is_dir())
    assert main(_argv(tmp_dir, "calibrate", "--run", run_dir.name)) == 0
    payload = json.loads((run_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8"))
    assert payload["split"] == "val"
    assert payload["n"] > 0
    assert not (run_dir / "eval_test").exists()
    capsys.readouterr()
    assert main(_argv(tmp_dir, "demo", "--run", run_dir.name, "--smoke")) == 0
    assert "źródło: calibration" in capsys.readouterr().out


def test_cli_demo_threshold_override(tmp_dir: Path, capsys) -> None:
    assert main(_argv(tmp_dir, "demo", "--smoke", "--threshold", "1")) == 0
    assert "odpowiedź: nie wiem" in capsys.readouterr().out
    assert main(_argv(tmp_dir, "demo", "--smoke", "--threshold", "2")) == 1


def test_calibrate_without_data_is_a_readable_error(tmp_dir: Path, capsys) -> None:
    run_dir = tmp_dir / "runs" / "r1"
    run_dir.mkdir(parents=True)
    for name in ("best.pt", "config.yaml"):
        (run_dir / name).write_bytes((BUNDLED / name).read_bytes())
    metrics = {"model": "cnn", "data_dir": str(tmp_dir / "brak")}
    (run_dir / "metrics.json").write_text(json.dumps(metrics))
    assert main(_argv(tmp_dir, "calibrate", "--run", "r1")) == 3
    assert "BŁĄD" in capsys.readouterr().err
    assert not (run_dir / CALIBRATION_FILENAME).exists()
