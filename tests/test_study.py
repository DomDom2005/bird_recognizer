"""Multi-seed study: planning, resuming, selection by validation and the report."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from bird_recognizer import ablation, study
from bird_recognizer.cli import main
from bird_recognizer.data.splits import load_splits, splits_path
from bird_recognizer.errors import DataError
from bird_recognizer.train.runner import load_index
from support import make_catalog_with_audio


def _result(seed: int, val: float, test: float, **changes) -> study.SeedResult:
    values = {
        "seed": seed,
        "run_id": f"run-{val}-{test}-s{seed}",
        "device": "cpu",
        "val_f1": val,
        "test_f1": test,
        "test_top1": test,
        "test_top3": None,
        "n_val": 20,
        "n_test": 30,
        "species_f1": {"kos": test},
    }
    return study.SeedResult(**{**values, **changes})


def _summaries(cnn: list[tuple[float, float]], gru: list[tuple[float, float]]):
    configs = {item.members[0]: item for item in study.unique_configs(["rnn"])}
    return [
        study.ConfigSummary(
            configs[name], tuple(_result(42 + i, *pair) for i, pair in enumerate(values))
        )
        for name, values in (("rnn-cnn", cnn), ("rnn-crnn-gru", gru))
    ]


def _render(summaries, seeds=(42, 43), **changes) -> str:
    values = {
        "groups": ["rnn"],
        "seeds": seeds,
        "split_version": "v2-abc",
        "split_counts": {"train": {"recordings": 10, "groups": 4}},
        "epochs": 15,
        "species": ["kos"],
    }
    return study.render_study(summaries, **{**values, **changes})


def test_shared_variants_are_planned_once() -> None:
    configs = study.unique_configs(list(ablation.GROUPS))
    total = sum(len(variants) for variants in ablation.GROUPS.values())
    assert total == 17
    assert len(configs) == 13
    plain_cnn = next(item for item in configs if item.members[0] == "rnn-cnn")
    assert set(plain_cnn.members) == {"rnn-cnn", "window-3s", "aug-basic", "recordists-all"}


def test_study_key_changes_with_everything_that_changes_the_result(config) -> None:
    cnn, gru = ablation.GROUPS["rnn"][:2]
    base = {"training": config.training, "split_version": "v1", "limit_per_species": None}
    key = study.study_key(config, cnn, **base)
    assert study.study_key(config, cnn, **base) == key
    others = [
        study.study_key(replace(config, seed=43), cnn, **base),
        study.study_key(config, gru, **base),
        study.study_key(config, ablation.GROUPS["recordists"][1], **base),
        study.study_key(config, cnn, **{**base, "split_version": "v2"}),
        study.study_key(config, cnn, **{**base, "limit_per_species": 2}),
        study.study_key(config, cnn, **{**base, "training": replace(config.training, epochs=1)}),
    ]
    assert len({key, *others}) == len(others) + 1
    moved = replace(config, paths=replace(config.paths, runs_dir=Path("gdzie-indziej")))
    assert study.study_key(moved, cnn, **base) == key


def test_model_is_chosen_by_validation_not_by_test() -> None:
    summaries = _summaries(cnn=[(0.60, 0.90), (0.62, 0.92)], gru=[(0.70, 0.50), (0.72, 0.52)])
    best = study.ranked(summaries, (42, 43))[0]
    assert best.config.members[0] == "rnn-crnn-gru"
    section = _render(summaries).split("## 2.")[1].split("## 3.")[0]
    assert "crnn-gru-mean" in section
    assert "0,510 ± 0,014" in section
    assert "0,910" not in section


def test_incomplete_configuration_cannot_be_chosen() -> None:
    summaries = _summaries(cnn=[(0.60, 0.60), (0.62, 0.62)], gru=[(0.99, 0.99)])
    assert [item.config.members[0] for item in study.ranked(summaries, (42, 43))] == ["rnn-cnn"]
    assert "| 1/2 |" in _render(summaries)


def test_differences_are_paired_by_seed() -> None:
    summaries = _summaries(cnn=[(0.6, 0.50), (0.6, 0.70)], gru=[(0.6, 0.55), (0.6, 0.69)])
    section = _render(summaries).split("## 4.")[1].split("## 5.")[0]
    assert "| `rnn` | crnn-gru − cnn | +0,020 ± 0,042 | +0,050 | -0,010 | 1/2 |" in section


def test_report_flags_different_evaluation_sets_and_leaves_conclusions_open() -> None:
    summaries = _summaries(cnn=[(0.6, 0.5), (0.6, 0.5)], gru=[(0.6, 0.5), (0.6, 0.5)])
    assert "**Uwaga:**" not in _render(summaries)
    odd = replace(summaries[0], results=(_result(42, 0.6, 0.5, n_val=19), summaries[0].results[1]))
    text = _render([odd, summaries[1]], failures=["seed 43: brak pamięci"])
    assert "**Uwaga:**" in text
    assert "brak pamięci" in text
    assert "uzupełnia człowiek" in text


def test_render_without_results_is_an_error() -> None:
    with pytest.raises(DataError, match="brak ukończonych"):
        _render(_summaries(cnn=[], gru=[]))


# --------------------------------------------------------------------------- #
# CLI end-to-end (offline, smoke)
# --------------------------------------------------------------------------- #
def _argv(tmp_dir: Path, *rest: str) -> list[str]:
    return [
        "--env-file", str(tmp_dir / "nonexistent.env"),
        "--data-dir", str(tmp_dir / "data"),
        "--runs-dir", str(tmp_dir / "runs"),
        "--device", "cpu",
        *rest,
    ]  # fmt: skip


@pytest.fixture
def trainable(tmp_dir: Path) -> Path:
    make_catalog_with_audio(tmp_dir / "data", per_species=6)
    assert main(_argv(tmp_dir, "prep", "cache")) == 0
    assert main(_argv(tmp_dir, "data", "split")) == 0
    return tmp_dir


STUDY = ("study", "--smoke", "--seeds", "1", "2", "--groups", "mfcc", "window")


def test_study_runs_resumes_and_writes_report(trainable: Path, capsys) -> None:
    assert main(_argv(trainable, *STUDY)) == 0
    rows = load_index(trainable / "runs")
    assert len(rows) == 10, "5 konfiguracji x 2 seedy"
    assert {row["seed"] for row in rows} == {"1", "2"}
    version = load_splits(splits_path(trainable / "data")).split_version
    assert {row["split_version"] for row in rows} == {version}
    text = (trainable / "runs" / "study-smoke.md").read_text(encoding="utf-8")
    assert "Przebieg techniczny" in text
    assert "mfcc-svm" in text and "okno 10 s" in text
    assert all(row["run_id"] in text for row in rows)

    # Resuming: nothing is retrained, only a run with a missing model is repeated.
    assert main(_argv(trainable, *STUDY)) == 0
    assert len(load_index(trainable / "runs")) == 10
    victim = next(row["run_id"] for row in rows if row["model"] == "cnn")
    (trainable / "runs" / victim / "best.pt").unlink()
    capsys.readouterr()
    assert main(_argv(trainable, *STUDY, "--plan")) == 0
    assert "do policzenia 1;" in capsys.readouterr().out
    assert len(load_index(trainable / "runs")) == 10, "--plan niczego nie trenuje"
    assert main(_argv(trainable, *STUDY)) == 0
    assert len(load_index(trainable / "runs")) == 11


def test_study_reports_a_failed_run_and_keeps_the_rest(trainable: Path, monkeypatch) -> None:
    from bird_recognizer import cli

    original = cli.run_neural

    def broken_lstm(*args, **kwargs):
        if kwargs["options"].get("rnn") == "lstm":
            raise RuntimeError("CUDA out of memory\nszczegóły")
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "run_neural", broken_lstm)
    argv = _argv(trainable, "study", "--smoke", "--seeds", "1", "--groups", "rnn")
    assert main(argv) == 4
    text = (trainable / "runs" / "study-smoke.md").read_text(encoding="utf-8")
    assert "**Nieudany run:** seed 1, crnn-lstm-mean" in text
    assert "CUDA out of memory" in text


def test_study_refuses_a_leaking_split(trainable: Path, capsys) -> None:
    path = splits_path(trainable / "data")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["splits"]["train"].append(payload["splits"]["test"][0])
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert main(_argv(trainable, *STUDY)) == 3
    assert "przecieka" in capsys.readouterr().err
    assert load_index(trainable / "runs") == []


def test_recordists_group_needs_a_wider_train(trainable: Path, capsys) -> None:
    argv = _argv(trainable, "study", "--smoke", "--groups", "recordists", "mfcc", "--plan")
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "pomijam grupę `recordists`" in out
    assert "2 konfiguracji" in out


def test_recordists_variant_trains_only_on_the_most_prolific(
    trainable: Path, monkeypatch
) -> None:
    from bird_recognizer.xc.catalog import load_catalog

    everyone, top7 = ablation.GROUPS["recordists"]
    top1 = replace(top7, label="top1", train_recordists=1)
    monkeypatch.setitem(ablation.GROUPS, "recordists", (everyone, top1))
    data_dir = trainable / "data"
    # One recordist with two training recordings stands out from the single-recording ones.
    train = load_splits(splits_path(data_dir)).splits["train"]
    entries = load_catalog(data_dir / "catalog.jsonl")
    for item in entries:
        if item["id"] in train[:2]:
            item["rec"] = "najwiekszy"
    (data_dir / "catalog.jsonl").write_text(
        "\n".join(json.dumps(item) for item in entries), encoding="utf-8"
    )
    assert main(_argv(trainable, "ablate", "--group", "recordists", "--epochs", "1")) == 0
    rows = {row["notes"]: row for row in load_index(trainable / "runs")}
    full, limited = rows["recordists:all"], rows["recordists:top1"]
    assert int(limited["n_train"]) * len(train) == int(full["n_train"]) * 2
    assert limited["n_test"] == full["n_test"]
