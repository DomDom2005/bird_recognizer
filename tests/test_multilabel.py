"""Several species at once: mixtures, unknown labels, thresholds and old-run compatibility."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from bird_recognizer import demo
from bird_recognizer.cli import main
from bird_recognizer.config import load_config
from bird_recognizer.data.multilabel import (
    background_labels,
    build_mixtures,
    load_mixtures,
    load_split,
    mix_windows,
)
from bird_recognizer.data.splits import load_splits, splits_path
from bird_recognizer.errors import DataError, ModelError
from bird_recognizer.eval.evaluate import load_run, split_recording_scores
from bird_recognizer.eval.multilabel import (
    ScoredItems,
    background_recall,
    calibrate_thresholds,
    multilabel_metrics,
    top_windows_mean,
)
from bird_recognizer.train.multilabel import masked_bce
from support import make_catalog_with_audio, write_catalog, write_wav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTENDED = REPO_ROOT / "configs" / "species-extended.yaml"
SPECIES = (("kos", "Turdus merula"), ("bogatka", "Parus major"), ("sroka", "Pica pica"))


def _argv(tmp_dir: Path, *rest: str, species: Path = EXTENDED) -> list[str]:
    return [
        "--env-file", str(tmp_dir / "nonexistent.env"),
        "--species-config", str(species),
        "--data-dir", str(tmp_dir / "data"),
        "--runs-dir", str(tmp_dir / "runs"),
        "--device", "cpu",
        *rest,
    ]  # fmt: skip


def _config(tmp_dir: Path, **multilabel: object):
    config = load_config(species_path=EXTENDED, env_file=None)
    return replace(
        config,
        multilabel=replace(config.multilabel, **multilabel),
        paths=replace(config.paths, data_dir=tmp_dir / "data", runs_dir=tmp_dir / "runs"),
    )


def _prepare(tmp_dir: Path) -> Path:
    """Three species, one of them outside the original twelve; kos hears bogatka behind it."""
    data_dir = tmp_dir / "data"
    entries = make_catalog_with_audio(data_dir, species=SPECIES, per_species=4)
    for entry in entries:
        if entry["species_pl"] == "kos":
            entry["also"] = ["Parus major major", "Corvus corax"]
    write_catalog(data_dir / "catalog.jsonl", entries)
    assert main(_argv(tmp_dir, "prep", "cache")) == 0
    assert main(_argv(tmp_dir, "data", "split")) == 0
    return data_dir


def _items(scores, targets, known=None, mixture=False) -> ScoredItems:
    scores = np.asarray(scores, dtype=float)
    return ScoredItems(
        ids=[str(row) for row in range(len(scores))],
        scores=scores,
        targets=np.asarray(targets, dtype=float),
        known=np.ones_like(scores) if known is None else np.asarray(known, dtype=float),
        is_mixture=np.full(len(scores), mixture),
    )


# --------------------------------------------------------------------------- #
# Species list
# --------------------------------------------------------------------------- #
def test_extended_list_starts_with_the_original_species(config) -> None:
    extended = load_config(species_path=EXTENDED, env_file=None)
    assert extended.species[: len(config.species)] == config.species
    assert len(extended.species) > len(config.species)
    assert len(extended.species_labels()) == len(extended.species)


@pytest.mark.parametrize("name", ["demo-model", "demo-model-crnn"])
def test_twelve_species_model_loads_with_extended_config(name: str) -> None:
    device = torch.device("cpu")
    run = REPO_ROOT / "artifacts" / name
    default = load_run(load_config(env_file=None), run, device=device)
    extended = load_run(load_config(species_path=EXTENDED, env_file=None), run, device=device)
    assert extended.config.species == default.config.species
    assert len(extended.config.species) == 12
    assert extended.task == "multiclass"


def test_old_run_keeps_its_species_under_the_corrected_name(tmp_dir: Path) -> None:
    source = REPO_ROOT / "artifacts" / "demo-model"
    run = tmp_dir / "old-run"
    run.mkdir()
    for name in ("best.pt", "metrics.json"):
        (run / name).write_bytes((source / name).read_bytes())
    snapshot = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    for item in snapshot["species"]:
        if item["latin"] == "Turdus philomelos":
            item["pl"] = "kwiczoł"
    (run / "config.yaml").write_text(yaml.safe_dump(snapshot), encoding="utf-8")
    bundle = load_run(load_config(env_file=None), run, device=torch.device("cpu"))
    assert "śpiewak" in bundle.config.species_labels()
    assert "kwiczoł" not in bundle.config.species_labels()


# --------------------------------------------------------------------------- #
# Mixtures
# --------------------------------------------------------------------------- #
def test_mix_contains_both_birds_within_the_loudness_range() -> None:
    timeline = np.arange(32000) / 32000
    low = np.sin(2 * np.pi * 1000 * timeline).astype(np.float32)
    high = 0.01 * np.sin(2 * np.pi * 4000 * timeline).astype(np.float32)
    mixed = mix_windows([low, high], 10.0, np.random.default_rng(0))
    spectrum = np.abs(np.fft.rfft(mixed))
    difference_db = 20 * np.log10(spectrum[1000] / spectrum[4000])
    assert 0.0 <= difference_db <= 10.0
    assert np.abs(mixed).max() == pytest.approx(0.5, abs=1e-4)


def test_mixtures_stay_within_split_and_have_distinct_species(tmp_dir: Path) -> None:
    data_dir = _prepare(tmp_dir)
    config = _config(tmp_dir)
    plan = load_splits(splits_path(data_dir))
    for split in ("train", "val", "test"):
        count, created = build_mixtures(config, data_dir, split=split)
        assert created and count == 12 * len(plan.splits[split])
        index = data_dir / "mixtures" / split / "index.json"
        for row in json.loads(index.read_text(encoding="utf-8"))["mixtures"]:
            assert set(row["sources"]) <= set(plan.splits[split])
            assert len(row["labels"]) == len(set(row["labels"])) == len(row["sources"]) >= 2
            assert not set(row["labels"]) & set(row["unknown"])
    assert build_mixtures(config, data_dir, split="train")[1] is False


def test_outdated_or_missing_mixtures_are_refused(tmp_dir: Path) -> None:
    data_dir = _prepare(tmp_dir)
    with pytest.raises(DataError, match="prep mix"):
        load_mixtures(_config(tmp_dir), data_dir, "train")
    build_mixtures(_config(tmp_dir), data_dir, split="train")
    with pytest.raises(DataError, match="innych danych lub ustawień"):
        load_mixtures(_config(tmp_dir, max_attenuation_db=3.0), data_dir, "train")


def test_background_species_are_unknown_not_negative(tmp_dir: Path) -> None:
    data_dir = _prepare(tmp_dir)
    config = _config(tmp_dir)
    labels = config.species_labels()
    background = background_labels(config, data_dir)
    assert background["XC100"] == {labels["bogatka"]}
    build_mixtures(config, data_dir, split="train")
    dataset = load_split(config, data_dir, "train")
    row = next(i for i, ref in enumerate(dataset.windows.refs) if ref.species_pl == "kos")
    _mel, target, known, _valid = dataset[row]
    assert target[labels["kos"]] == 1 and target.sum() == 1
    assert known[labels["bogatka"]] == 0 and known.sum() == len(labels) - 1


# --------------------------------------------------------------------------- #
# Loss, thresholds, metrics
# --------------------------------------------------------------------------- #
def test_unknown_labels_do_not_change_the_loss() -> None:
    targets, known = torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])
    weight = torch.ones(2)
    quiet = masked_bce(torch.tensor([[2.0, -5.0]]), targets, known, weight)
    loud = masked_bce(torch.tensor([[2.0, 5.0]]), targets, known, weight)
    assert quiet.item() == pytest.approx(loud.item())


def test_one_loud_window_is_enough_for_detection() -> None:
    probabilities = np.array([[0.9], [0.8], *([[0.0]] * 18)])
    assert top_windows_mean(probabilities, 2)[0] == pytest.approx(0.85)
    assert top_windows_mean(probabilities[:1], 2)[0] == pytest.approx(0.9)


def test_calibration_separates_classes_and_falls_back() -> None:
    items = _items(
        [[0.3, 0.9], [0.3, 0.1], [0.1, 0.1], [0.1, 0.1]],
        [[1, 1], [1, 0], [0, 0], [0, 0]],
    )
    thresholds = calibrate_thresholds(items, default=0.5, min_positives=2)
    assert 0.1 < thresholds[0] <= 0.3
    assert thresholds[1] == 0.5


def test_metrics_count_every_species_and_skip_unknown() -> None:
    items = _items(
        [[0.9, 0.9, 0.1], [0.9, 0.1, 0.9]],
        [[1, 1, 0], [1, 1, 0]],
        [[1, 1, 1], [1, 1, 0]],
        mixture=True,
    )
    metrics = multilabel_metrics(items, np.full(3, 0.5), ["a", "b", "c"])
    assert metrics["per_class"][0]["f1"] == 1.0
    assert metrics["per_class"][1]["recall"] == 0.5
    assert metrics["exact_match"] == 0.5
    assert metrics["false_species_per_item"] == 0.0
    assert metrics["all_species_found"] == {"2": {"n": 2, "share": 0.5}}
    assert background_recall(items, np.full(3, 0.5)) == {"n_listed": 1, "recall": 1.0}


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backbone", ["cnn", "crnn"])
def test_cli_trains_evaluates_and_shows_several_species(
    tmp_dir: Path, capsys, backbone: str
) -> None:
    data_dir = _prepare(tmp_dir)
    assert main(_argv(tmp_dir, "prep", "mix")) == 0
    assert main(_argv(tmp_dir, "--smoke", "train", "multilabel", "--backbone", backbone)) == 0
    run_dir = next(path for path in (tmp_dir / "runs").iterdir() if path.is_dir())
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["task"] == "multilabel"
    assert len(metrics["thresholds"]) == 24

    # The run remembers its own species, so the default 12-species config is enough.
    default = REPO_ROOT / "configs" / "species.yaml"
    assert main(_argv(tmp_dir, "eval", "--run", run_dir.name, species=default)) == 0
    saved = json.loads(
        (run_dir / "eval_test" / "multilabel_metrics.json").read_text(encoding="utf-8")
    )
    assert saved["mixtures"]["n"] > 0
    assert saved["recordings"]["n"] == len(load_splits(splits_path(data_dir)).splits["test"])

    bundle = load_run(_config(tmp_dir), run_dir.name, device=torch.device("cpu"))
    with pytest.raises(ModelError, match="wielogatunkowy"):
        split_recording_scores(bundle, "test")

    audio = write_wav(tmp_dir / "ptak.wav")
    everything = replace(bundle, thresholds=(0.0,) * 24)
    label, figure, message = demo.predict_for_ui(everything, str(audio))
    assert len(label) == 24 and figure is not None
    assert "Wykryte gatunki (24)" in message
    nothing = replace(bundle, thresholds=(1.1,) * 24)
    label, _figure, message = demo.predict_for_ui(nothing, str(audio))
    assert label == {} and "Nie wykryto" in message

    capsys.readouterr()
    assert main(_argv(tmp_dir, "demo", "--run", run_dir.name, "--smoke")) == 0
    assert "Demo smoke" in capsys.readouterr().out
