"""Pretrained embeddings: cache, classifier, cutoff split and CLI (offline, fake encoder)."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bird_recognizer import embeddings, embeddings_cli
from bird_recognizer.cli import main
from bird_recognizer.config import Config, EmbeddingsConfig
from bird_recognizer.data.dataset import build_cache, build_window_index
from bird_recognizer.errors import DataError, ModelError
from support import make_catalog_with_audio, write_catalog, write_wav

CUTOFF = embeddings.BIRDNET_V3.xeno_canto_cutoff


class FakeEncoder:
    """Frequency-band energies: enough to separate the synthetic tones."""

    info = embeddings.BIRDNET_V3

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.windows = 0

    def __enter__(self) -> FakeEncoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def encode(self, windows: np.ndarray) -> np.ndarray:
        self.windows += windows.shape[0]
        spectrum = np.abs(np.fft.rfft(windows, axis=1))
        return np.stack(
            [part.mean(axis=1) for part in np.array_split(spectrum, 160, axis=1)[:12]], axis=1
        ).astype(np.float32)


@pytest.fixture
def data_dir(tmp_dir: Path, config: Config) -> Path:
    """Two species, three recordings each, one per split."""
    path = tmp_dir / "data"
    entries = make_catalog_with_audio(path, per_species=3, seconds=4.0)
    build_cache(config, path)
    splits = {
        name: [item["id"] for item in entries[index::3]]
        for index, name in enumerate(("train", "val", "test"))
    }
    (path / "splits.json").write_text(
        json.dumps({"version": 1, "seed": 42, "splits": splits}), encoding="utf-8"
    )
    return path


def _argv(tmp_dir: Path, *rest: str) -> list[str]:
    return [
        "--env-file", str(tmp_dir / "none.env"),
        "--data-dir", str(tmp_dir / "data"),
        "--runs-dir", str(tmp_dir / "runs"),
        *rest,
    ]  # fmt: skip


def _build(config: Config, data_dir: Path, encoder: FakeEncoder) -> embeddings.EmbeddingReport:
    refs = build_window_index(config, data_dir)
    pending, _ = embeddings.pending_recordings(config, data_dir, encoder.info, refs)
    return embeddings.build_embeddings(config, data_dir, encoder, refs, pending)


# --------------------------------------------------------------------------- #
# Vector cache
# --------------------------------------------------------------------------- #
def test_build_keeps_window_order_and_resumes(data_dir: Path, config: Config) -> None:
    encoder = FakeEncoder()
    refs = build_window_index(config, data_dir)
    report = _build(config, data_dir, encoder)
    assert (report.processed, report.windows) == (6, len(refs))

    features, labels, groups = embeddings.load_features(config, data_dir, encoder.info, refs)
    assert features.shape == (len(refs), 12)
    assert groups == [ref.recording_id for ref in refs]
    assert labels.tolist() == [ref.label for ref in refs]
    # Recordings are encoded together; each must get back its own vectors.
    last = refs[-1]
    meta = json.loads((last.cache_dir / "meta.json").read_text(encoding="utf-8"))
    audio_file = data_dir / "raw" / f"{last.recording_id}.wav"
    alone = FakeEncoder().encode(embeddings._recording_windows(config, audio_file, meta))
    assert np.array_equal(features[-alone.shape[0] :], alone)

    before = encoder.windows
    assert _build(config, data_dir, encoder).processed == 0
    assert encoder.windows == before


def test_short_last_window_is_zero_padded(data_dir: Path, config: Config) -> None:
    ref = build_window_index(config, data_dir)[0]
    meta = json.loads((ref.cache_dir / "meta.json").read_text(encoding="utf-8"))
    audio_file = data_dir / "raw" / f"{ref.recording_id}.wav"
    windows = embeddings._recording_windows(config, audio_file, meta)
    assert windows.shape[1] == 96000
    last = meta["lengths"][-1]
    assert last < 96000
    assert np.any(windows[-1, :last]) and not np.any(windows[-1, last:])


def test_changed_audio_invalidates_vectors(data_dir: Path, config: Config) -> None:
    encoder = FakeEncoder()
    _build(config, data_dir, encoder)
    ref = build_window_index(config, data_dir)[0]
    meta_file = ref.cache_dir / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["sha256_audio"] = "changed"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(DataError, match="embeddings build"):
        embeddings.load_features(config, data_dir, encoder.info, [ref])


def test_cache_from_other_config_is_rejected(data_dir: Path, config: Config) -> None:
    ref = build_window_index(config, data_dir)[0]
    meta_file = ref.cache_dir / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["config_hash"] = "other"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(DataError, match="prep cache"):
        embeddings.pending_recordings(config, data_dir, embeddings.BIRDNET_V3, [ref])


def test_missing_audio_is_reported_not_skipped(data_dir: Path, config: Config) -> None:
    refs = build_window_index(config, data_dir)
    lost = refs[0].recording_id
    (data_dir / "raw" / f"{lost}.wav").unlink()
    report = _build(config, data_dir, FakeEncoder())
    assert [error["id"] for error in report.errors] == [lost]
    with pytest.raises(DataError, match="1 nagrań"):
        embeddings.load_features(config, data_dir, embeddings.BIRDNET_V3, refs)


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
def _blobs(labels: list[int], seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    y = np.repeat(labels, 10)
    x = rng.normal(size=(y.size, 6)).astype(np.float32)
    x[np.arange(y.size), y] += 8.0
    return x, y, [f"r{index // 5}" for index in range(y.size)]


def test_head_keeps_column_of_class_missing_from_training() -> None:
    x, y, _ = _blobs([0, 2, 5], seed=0)
    head, history = embeddings.fit_head(
        (x, y), _blobs([0, 2, 5], seed=1), EmbeddingsConfig(c_steps=3), n_classes=6
    )
    probabilities = head.probabilities(x)
    assert probabilities.shape == (30, 6)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert not probabilities[:, [1, 3, 4]].any()
    assert (probabilities.argmax(axis=1) == y).all()
    assert len(history) == 3
    assert head.c in {row["c"] for row in history}


def test_head_needs_two_classes() -> None:
    data = _blobs([1], seed=0)
    with pytest.raises(ModelError, match="2 klas"):
        embeddings.fit_head(data[:2], data, EmbeddingsConfig(), n_classes=6)


# --------------------------------------------------------------------------- #
# Recordings newer than the encoder's training data
# --------------------------------------------------------------------------- #
def test_cutoff_split_counts_boundary_day_as_possibly_seen() -> None:
    predictions = {
        "old": ("kos", "kos"),
        "edge": ("kos", "rudzik"),
        "new": ("rudzik", "rudzik"),
        "undated": ("rudzik", "kos"),
    }
    catalog = {
        "old": {"uploaded": "2019-05-01"},
        "edge": {"uploaded": CUTOFF.isoformat()},
        "new": {"uploaded": "2026-01-07"},
        "undated": {"uploaded": ""},
    }
    result = embeddings.upload_cutoff_metrics(
        predictions, sorted(predictions), catalog, date(2026, 1, 6)
    )
    assert {name: row["n"] for name, row in result.items()} == {
        "all": 4, "until_cutoff": 2, "after_cutoff": 1, "unknown_date": 1,
    }  # fmt: skip
    assert result["until_cutoff"]["accuracy"] == 0.5
    assert result["after_cutoff"]["macro_f1"] == 1.0


def test_empty_subset_has_no_score() -> None:
    result = embeddings.upload_cutoff_metrics({"a": ("kos", "kos")}, ["a"], {}, CUTOFF)
    assert result["after_cutoff"] == {
        "n": 0, "n_species": 0, "accuracy": None, "macro_f1": None,
    }  # fmt: skip


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_build_train_compare_predict(
    tmp_dir: Path,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(embeddings_cli, "BirdNETEncoder", FakeEncoder)
    assert main(_argv(tmp_dir, "embeddings", "train")) == 3  # vectors not built yet
    assert main(_argv(tmp_dir, "embeddings", "build")) == 0
    assert main(_argv(tmp_dir, "embeddings", "train")) == 0

    run = next(path for path in (tmp_dir / "runs").iterdir() if path.is_dir())
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test"]["recording_n"] == 2
    assert metrics["encoder"]["license"].startswith("Apache-2.0")
    with (tmp_dir / "runs" / "index.csv").open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert (row["model"], row["pretrained"]) == ("embeddings", "birdnet-3.0-fp32")
    assert float(row["test_top1"]) == metrics["test"]["recording_top1"]

    capsys.readouterr()
    assert main(_argv(tmp_dir, "embeddings", "compare", "--runs", run.name)) == 0
    # support.entry() dates every upload 2024-05-02, before the cutoff.
    output = capsys.readouterr().out
    assert "mógł je znać: n=2" in output
    assert "brak takich nagrań" in output

    sample = write_wav(tmp_dir / "ptak.wav", seconds=6.0, freq=1200.0)
    argv = _argv(tmp_dir, "embeddings", "predict", "--run", run.name, str(sample))
    assert main(argv) == 0
    assert "ptak.wav: bogatka" in capsys.readouterr().out
    assert main(_argv(tmp_dir, "eval", "--run", run.name)) == 4


def test_compare_without_catalog_fails(tmp_dir: Path) -> None:
    run = tmp_dir / "runs" / "r" / "eval_test"
    run.mkdir(parents=True)
    (run / "predictions.csv").write_text(
        "recording_id,truth,predicted,confidence,p_true\na,kos,kos,1,1\n", encoding="utf-8"
    )
    write_catalog(tmp_dir / "data" / "catalog.jsonl", [])
    assert main(_argv(tmp_dir, "embeddings", "compare", "--runs", "r")) == 3
