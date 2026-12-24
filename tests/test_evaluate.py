"""Evaluation CLI: eval, aggregate and error-analysis on a real tiny run (FR-10/12)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from bird_recognizer.cli import main
from bird_recognizer.eval.evaluate import load_run
from bird_recognizer.eval.report import render_report
from bird_recognizer.models.mfcc_baseline import MFCCBaseline
from support import make_catalog_with_audio, write_wav


def _argv(tmp_dir: Path, *rest: str) -> list[str]:
    return [
        "--env-file",
        str(tmp_dir / "nonexistent.env"),
        "--data-dir",
        str(tmp_dir / "data"),
        "--runs-dir",
        str(tmp_dir / "runs"),
        "--device",
        "cpu",
        *rest,
    ]


def _seed_run(tmp_dir: Path) -> str:
    data_dir = tmp_dir / "data"
    make_catalog_with_audio(data_dir, per_species=4)
    assert main(_argv(tmp_dir, "prep", "cache")) == 0
    assert main(_argv(tmp_dir, "data", "split")) == 0
    assert main(_argv(tmp_dir, "--smoke", "train", "cnn")) == 0
    return next(path.name for path in (tmp_dir / "runs").iterdir() if path.is_dir())


def test_eval_writes_metrics_confusion_and_predictions(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    assert main(_argv(tmp_dir, "eval", "--run", run_id, "--split", "test")) == 0
    out_dir = tmp_dir / "runs" / run_id / "eval_test"
    for name in (
        "metrics.json",
        "per_class.csv",
        "confusion_matrix.csv",
        "confusion_matrix.png",
        "predictions.csv",
    ):
        assert (out_dir / name).is_file(), name
    payload = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert payload["split"] == "test"
    assert payload["n_recordings"] > 0
    assert payload["n_windows"] >= payload["n_recordings"]
    assert 0.0 <= payload["recording"]["macro_f1"] <= 1.0
    assert 0.0 <= payload["vote"]["macro_f1"] <= 1.0
    assert payload["recording"]["aggregation"] == "mean"
    assert payload["coverage"][0]["coverage"] == 1.0


def test_aggregate_writes_comparison_and_coverage(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    assert main(_argv(tmp_dir, "aggregate", "--run", run_id, "--method", "vote")) == 0
    out_dir = tmp_dir / "runs" / run_id / "eval_test"
    aggregation = (out_dir / "aggregation.csv").read_text(encoding="utf-8")
    coverage = (out_dir / "coverage.csv").read_text(encoding="utf-8")
    assert "mean,vote" not in aggregation  # one row per method, not a joined string
    assert "mean" in aggregation and "vote" in aggregation
    assert "threshold" in coverage


def test_error_analysis_writes_reports(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    assert main(_argv(tmp_dir, "error-analysis", "--run", run_id)) == 0
    out_dir = tmp_dir / "runs" / run_id / "analysis"
    for name in ("errors.md", "pairs.csv", "per_species.csv", "worst_recordings.csv"):
        assert (out_dir / name).is_file(), name
    markdown = (out_dir / "errors.md").read_text(encoding="utf-8")
    assert "Najczęstsze pary" in markdown
    assert "Recall i F1 per gatunek" in markdown
    assert "Nagrania z największą stratą" in markdown


def test_eval_own_split_uses_own_recordings(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    own_dir = tmp_dir / "data" / "own" / "kos"
    own_dir.mkdir(parents=True)
    write_wav(own_dir / "ptak.wav", seconds=6.0, freq=800.0)
    assert main(_argv(tmp_dir, "eval", "--run", run_id, "--split", "own")) == 0
    metrics = json.loads(
        (tmp_dir / "runs" / run_id / "eval_own" / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["split"] == "own"
    assert metrics["n_recordings"] == 1
    assert metrics["window"]["n"] > 0


def test_eval_own_without_data_exits_three(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    assert main(_argv(tmp_dir, "eval", "--run", run_id, "--split", "own")) == 3


def test_report_includes_pairs_and_own_sections(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    assert main(_argv(tmp_dir, "eval", "--run", run_id, "--split", "test")) == 0
    own_dir = tmp_dir / "data" / "own" / "kos"
    own_dir.mkdir(parents=True)
    write_wav(own_dir / "ptak.wav", seconds=6.0, freq=800.0)
    assert main(_argv(tmp_dir, "eval", "--run", run_id, "--split", "own")) == 0
    out = tmp_dir / "docs" / "experiments.md"
    assert main(_argv(tmp_dir, "report", "--runs", run_id, "--out", str(out))) == 0
    text = out.read_text(encoding="utf-8")
    assert "kos-spiewak" in text, "sekcja par mylących ma F1 per gatunek z eval_test"
    assert "own_delta" in text


def test_eval_unknown_run_exits_three(tmp_dir: Path) -> None:
    _seed_run(tmp_dir)
    assert main(_argv(tmp_dir, "eval", "--run", "nie-ma-takiego-runu")) == 3


@pytest.mark.parametrize("clf", ["svm", "rf"])
def test_eval_scores_mfcc_run_like_training_did(tmp_dir: Path, clf: str) -> None:
    make_catalog_with_audio(tmp_dir / "data", per_species=4)
    assert main(_argv(tmp_dir, "prep", "cache")) == 0
    assert main(_argv(tmp_dir, "data", "split")) == 0
    assert main(_argv(tmp_dir, "--smoke", "train", "mfcc", "--clf", clf)) == 0
    run_dir = next((tmp_dir / "runs").glob(f"*-mfcc-{clf}-s42"))
    assert main(_argv(tmp_dir, "eval", "--run", run_dir.name)) == 0
    trained = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["test"]
    evaluated = json.loads(
        (run_dir / "eval_test" / "metrics.json").read_text(encoding="utf-8")
    )
    assert evaluated["n_recordings"] == trained["recording_n"]
    assert evaluated["recording"]["top1"] == trained["recording_top1"]
    assert evaluated["aug"] == "none"
    assert bool(evaluated["coverage"]) == (clf == "rf"), "SVM nie zwraca prawdopodobieństw"
    # Commands that need spectrogram models or calibrated confidence still refuse.
    assert main(_argv(tmp_dir, "aggregate", "--run", run_dir.name)) == 4
    assert main(_argv(tmp_dir, "error-analysis", "--run", run_dir.name)) == 4
    own = _argv(tmp_dir, "eval", "--run", run_dir.name, "--split", "own")
    assert main(own) == 4


def test_svm_scores_use_the_fitted_scaler() -> None:
    """Regression: raw features reached the SVM, so it always answered one class."""
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1, 2], 20)
    features = rng.normal(size=(60, 4)) + labels[:, None] * 5.0
    features = features * 100.0 - 4000.0
    model = MFCCBaseline.fit(features, labels, kind="svm")
    assert model.predict(features).tolist() == model.model.predict(features).tolist()
    assert (model.predict(features) == labels).mean() > 0.95


def test_mfcc_scores_put_unseen_classes_last() -> None:
    features = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    labels = np.array([1, 1, 3, 3])
    for kind in ("svm", "rf"):
        model = MFCCBaseline.fit(features, labels, kind=kind)
        scores = model.class_scores(features, 5)
        assert scores.shape == (4, 5)
        assert scores.argmax(axis=1).tolist() == model.predict(features).tolist()
        assert (scores[:, [0, 2, 4]].max(axis=1) <= scores[:, [1, 3]].min(axis=1)).all()


def test_eval_without_checkpoint_exits_four(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    (tmp_dir / "runs" / run_id / "best.pt").unlink()
    assert main(_argv(tmp_dir, "eval", "--run", run_id)) == 4


def test_own_split_skips_unknown_species_and_broken_audio(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    own_dir = tmp_dir / "data" / "own"
    (own_dir / "kos").mkdir(parents=True)
    write_wav(own_dir / "kos" / "dobry.wav", seconds=6.0, freq=800.0)
    (own_dir / "kos" / "zly.wav").write_bytes(b"to nie jest audio")
    (own_dir / "nieznany").mkdir()
    write_wav(own_dir / "nieznany" / "x.wav", seconds=6.0)
    assert main(_argv(tmp_dir, "eval", "--run", run_id, "--split", "own")) == 0
    metrics = json.loads(
        (tmp_dir / "runs" / run_id / "eval_own" / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["n_recordings"] == 1


def test_report_marks_missing_eval_sections(tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    out = tmp_dir / "docs" / "experiments.md"
    assert main(_argv(tmp_dir, "report", "--runs", run_id, "--out", str(out))) == 0
    text = out.read_text(encoding="utf-8")
    assert "per_class.csv" in text, "brak eval_test musi być jawnie zaznaczony"
    assert "brak nagrań własnych" in text
    assert "eval_own" in text


def test_load_run_restores_seed_gating_and_augmentation(config, tmp_dir: Path) -> None:
    run_id = _seed_run(tmp_dir)
    config_file = tmp_dir / "runs" / run_id / "config.yaml"
    snapshot = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    snapshot["seed"] = 7
    snapshot["augment"]["preset"] = "full"
    snapshot["gating"].update(abs_floor=0.02, rel_floor=0.3, percentile=80.0)
    config_file.write_text(yaml.safe_dump(snapshot, allow_unicode=True), encoding="utf-8")
    bundle = load_run(config, run_id, device=torch.device("cpu"), runs_dir=tmp_dir / "runs")
    assert bundle.config.seed == 7
    assert bundle.config.augment.preset == "full"
    gating = bundle.config.gating
    assert (gating.abs_floor, gating.rel_floor, gating.percentile) == (0.02, 0.3, 80.0)


def test_report_reads_former_species_name_from_older_runs(tmp_dir: Path) -> None:
    out_dir = tmp_dir / "runs" / "stary" / "eval_test"
    out_dir.mkdir(parents=True)
    (out_dir / "per_class.csv").write_text(
        "species,f1\nkos,0.5\nkwiczoł,0.75\n", encoding="utf-8"
    )
    text = render_report(
        [{"run_id": "stary"}],
        runs_dir=tmp_dir / "runs",
        species_pairs={"kos-spiewak": ("kos", "śpiewak")},
    )
    assert "| kos-spiewak | śpiewak | 0.750 |" in text
