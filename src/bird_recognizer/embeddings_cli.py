"""``bird_recognizer embeddings …``: build vectors, train, compare, predict (SPEC §8)."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from .config import Config
from .data.dataset import build_window_index
from .embeddings import (
    BIRDNET_V3,
    MODEL_FILENAME,
    BirdNETEncoder,
    EmbeddingHead,
    build_embeddings,
    fit_head,
    load_features,
    pending_recordings,
    predict_file,
    read_predictions,
    recording_truth,
    upload_cutoff_metrics,
)
from .errors import DataError, ModelError
from .eval import evaluate as evaluate_module
from .eval.metrics import aggregate_by_group
from .train.runner import Run, base_index_row
from .xc.catalog import catalog_path, load_catalog

LOGGER = logging.getLogger(__name__)

MODEL_NAME = "embeddings"
SMOKE_LIMIT_PER_SPECIES = 2
_SUBSET_TITLES = {
    "all": "wszystkie",
    "until_cutoff": "BirdNET mógł je znać",
    "after_cutoff": "nowsze niż dane BirdNET",
    "unknown_date": "bez daty dodania",
}


def add_parser(sub: Any) -> None:
    """Register the ``embeddings`` command group."""
    group = sub.add_parser(
        MODEL_NAME, help="gotowy model ptasi (BirdNET 3.0) + mały klasyfikator"
    ).add_subparsers(dest="embeddings_command", required=True)

    build = group.add_parser("build", help="policz cechy BirdNET dla okien z cache")
    build.add_argument("--force", action="store_true", help="przelicz także aktualne cechy")
    train = group.add_parser("train", help="wytrenuj klasyfikator na cechach")
    for command in (build, train):
        command.add_argument(
            "--smoke",
            action="store_true",
            default=argparse.SUPPRESS,
            help="szybki przebieg na podzbiorze (także po podkomendzie)",
        )

    compare = group.add_parser(
        "compare", help="wyniki testowe osobno dla nagrań, których BirdNET nie mógł znać"
    )
    compare.add_argument("--runs", nargs="+", required=True, help="runy z eval_test/")

    predict = group.add_parser("predict", help="top-3 gatunki dla plików audio")
    predict.add_argument("--run", required=True)
    predict.add_argument("files", nargs="+", type=Path)


def run_command(config: Config, args: argparse.Namespace) -> int:
    commands: dict[str, Callable[[Config, argparse.Namespace], int]] = {
        "build": _build,
        "train": _train,
        "compare": _compare,
        "predict": _predict,
    }
    return commands[args.embeddings_command](config, args)


def _encoder(config: Config, args: argparse.Namespace) -> BirdNETEncoder:
    # CPU unless asked for: CUDA additionally needs the onnxruntime-gpu package.
    return BirdNETEncoder(
        config.audio.window_s,
        batch_size=config.embeddings.batch_size,
        device="GPU" if args.device == "cuda" else "CPU",
    )


def _split_refs(config: Config, args: argparse.Namespace) -> dict[str, list]:
    limit = SMOKE_LIMIT_PER_SPECIES if args.smoke else None
    return {
        split: build_window_index(
            config, config.paths.data_dir, split=split, limit_per_species=limit
        )
        for split in ("train", "val", "test")
    }


def _build(config: Config, args: argparse.Namespace) -> int:
    data_dir = config.paths.data_dir
    refs = [ref for split in _split_refs(config, args).values() for ref in split]
    if not refs:
        raise DataError("brak okien — uruchom `bird_recognizer prep cache`")
    pending, ready = pending_recordings(config, data_dir, BIRDNET_V3, refs, force=args.force)
    print(f"Cechy {BIRDNET_V3.name}: do policzenia {len(pending)} nagrań, gotowe {ready}")
    if not pending:
        return 0
    started = time.perf_counter()
    with _encoder(config, args) as encoder:
        report = build_embeddings(config, data_dir, encoder, refs, pending)
    seconds = time.perf_counter() - started
    print(
        f"  policzone: {report.processed} nagrań, {report.windows} okien "
        f"w {seconds:.0f} s; błędy: {len(report.errors)}"
    )
    for error in report.errors[:10]:
        print(f"  BŁĄD {error['id']}: {error['reason']}")
    return 3 if report.errors else 0


def _recording_scores(
    head: EmbeddingHead, features: Any, labels: Any, groups: list[str]
) -> evaluate_module.RecordingScores:
    windows = head.probabilities(features)
    order, scores = aggregate_by_group(windows, groups)
    return evaluate_module.RecordingScores(
        order=order,
        scores=scores,
        truth=recording_truth(labels, groups, order),
        window_scores=windows,
        window_groups=groups,
        window_truth=[int(label) for label in labels],
    )


def _metrics(scores: evaluate_module.RecordingScores, labels: list[int]) -> dict[str, Any]:
    recording = evaluate_module._recording_metrics(scores.truth, scores.scores, labels=labels)
    window = evaluate_module._window_metrics(
        scores.window_truth, scores.window_scores, labels=labels
    )
    return {
        "recording_n": recording["n"],
        "recording_macro_f1": recording["macro_f1"],
        "recording_top1": recording["top1"],
        "recording_top3": recording["top3"],
        "window_n": window["n"],
        "window_macro_f1": window["macro_f1"],
    }


def _write_test_outputs(
    run: Run, config: Config, scores: evaluate_module.RecordingScores, metrics: dict[str, Any]
) -> None:
    """Same files as ``eval --split test``, so ``report`` and ``compare`` can read them."""
    labels = list(range(len(config.species)))
    names = evaluate_module.species_names(config)
    predictions = scores.scores.argmax(axis=1)
    evaluate_module._write_outputs(
        run.path("eval_test"),
        payload={
            "run_id": run.run_id,
            "split": "test",
            "model": MODEL_NAME,
            "seed": config.seed,
            "window_s": config.audio.window_s,
            "n_recordings": metrics["recording_n"],
            "n_windows": metrics["window_n"],
            "recording": {
                **evaluate_module._recording_metrics(scores.truth, scores.scores, labels=labels),
                "aggregation": "mean",
            },
        },
        per_class=evaluate_module.per_class_metrics(
            scores.truth, predictions, labels=labels, names=names
        ),
        matrix=evaluate_module.confusion(scores.truth, predictions, labels=labels),
        names=names,
        scores=scores,
    )


def _train(config: Config, args: argparse.Namespace) -> int:
    data_dir = config.paths.data_dir
    refs = _split_refs(config, args)
    data = {
        split: load_features(config, data_dir, BIRDNET_V3, refs[split])
        for split in ("train", "val", "test")
    }
    n_classes = len(config.species)
    started = time.perf_counter()
    head, history = fit_head(
        data["train"][:2], data["val"], config.embeddings, n_classes=n_classes
    )
    duration = time.perf_counter() - started

    run = Run.create(config, model=MODEL_NAME, tag=BIRDNET_V3.name, device="cpu")
    head.save(run.path(MODEL_FILENAME))
    labels = list(range(n_classes))
    val = _metrics(_recording_scores(head, *data["val"]), labels)
    test_scores = _recording_scores(head, *data["test"])
    test = _metrics(test_scores, labels)
    _write_test_outputs(run, config, test_scores, test)
    run.save_metrics(
        {
            "model": MODEL_NAME,
            "encoder": {**asdict(BIRDNET_V3), "xeno_canto_cutoff": str(_cutoff())},
            "c": head.c,
            "c_search": history,
            "n_train_windows": int(data["train"][0].shape[0]),
            "val": val,
            "test": test,
            "duration_s": round(duration, 2),
            "data_dir": str(data_dir),
            "smoke": bool(args.smoke),
        }
    )
    run.append_index(
        base_index_row(
            run,
            config,
            pretrained=BIRDNET_V3.name,
            aug="none",
            n_train=len(refs["train"]),
            n_val=len(refs["val"]),
            n_test=len(refs["test"]),
            val_macro_f1=val["recording_macro_f1"],
            test_macro_f1=test["recording_macro_f1"],
            test_top1=test["recording_top1"],
            test_top3="" if test["recording_top3"] is None else test["recording_top3"],
            duration_s=round(duration, 2),
            notes=f"C={head.c:g}; test z xeno-canto" + ("; smoke" if args.smoke else ""),
        )
    )
    print(f"Klasyfikator na cechach {BIRDNET_V3.name}: run={run.run_id} (C={head.c:g})")
    for name, metrics in (("val", val), ("test", test)):
        print(
            f"  {name}: recording macro-F1={metrics['recording_macro_f1']:.3f} "
            f"top1={metrics['recording_top1']:.3f} (n={metrics['recording_n']})"
        )
    print(
        "  UWAGA: BirdNET uczył się na xeno-canto, więc wynik testowy może być zawyżony.\n"
        f"  Sprawdź: bird_recognizer embeddings compare --runs {run.run_id} RUN_CNN"
    )
    return 0


def _cutoff():
    return BIRDNET_V3.xeno_canto_cutoff


def _compare(config: Config, args: argparse.Namespace) -> int:
    runs = {
        run: read_predictions(evaluate_module.resolve_run_dir(config.paths.runs_dir, run))
        for run in args.runs
    }
    common = sorted(set.intersection(*(set(rows) for rows in runs.values())))
    if not common:
        raise DataError("runy nie mają wspólnych nagrań testowych")
    path = catalog_path(config.paths.data_dir)
    catalog = {str(entry["id"]): entry for entry in load_catalog(path)}
    if not catalog:
        raise DataError(f"brak katalogu {path} — bez dat dodania nie da się podzielić testu")
    skipped = max(len(rows) for rows in runs.values()) - len(common)
    print(
        f"Wspólne nagrania testowe: {len(common)}"
        + (f" (pominięte, bo brak ich w części runów: {skipped})" if skipped else "")
    )
    print(f"Dane xeno-canto w BirdNET 3.0: do {_cutoff()}")
    for run, predictions in runs.items():
        print(run)
        for name, row in upload_cutoff_metrics(predictions, common, catalog, _cutoff()).items():
            if row["n"]:
                print(
                    f"  {_SUBSET_TITLES[name]}: n={row['n']}, gatunki={row['n_species']}, "
                    f"macro-F1={row['macro_f1']:.3f}, top1={row['accuracy']:.3f}"
                )
            elif name == "after_cutoff":
                print(f"  {_SUBSET_TITLES[name]}: brak takich nagrań w teście")
    return 0


def _load_run(config: Config, run: str) -> tuple[Config, EmbeddingHead]:
    directory = evaluate_module.resolve_run_dir(config.paths.runs_dir, run)
    try:
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        snapshot = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataError(f"{directory}: niekompletny run: {exc}") from exc
    if metrics.get("model") != MODEL_NAME:
        raise ModelError(f"{directory.name} nie jest runem `embeddings train`")
    if (metrics.get("encoder") or {}).get("name") != BIRDNET_V3.name:
        raise ModelError(f"{directory.name} używa innego modelu cech niż {BIRDNET_V3.name}")
    head = EmbeddingHead.load(directory / MODEL_FILENAME)
    if head.n_classes != len(config.species):
        raise ModelError(
            f"run ma {head.n_classes} klas, a configs/species.yaml {len(config.species)}"
        )
    return evaluate_module._apply_snapshot(config, snapshot or {}, config.paths.data_dir), head


def _predict(config: Config, args: argparse.Namespace) -> int:
    run_config, head = _load_run(config, args.run)
    names = evaluate_module.species_names(run_config)
    failures = 0
    with _encoder(run_config, args) as encoder:
        for path in args.files:
            try:
                scores = predict_file(run_config, encoder, head, path)
            except DataError as exc:
                failures += 1
                print(f"{path}: BŁĄD: {exc}")
                continue
            top = ", ".join(f"{names[i]} {scores[i]:.2f}" for i in scores.argsort()[::-1][:3])
            print(f"{path}: {top}")
    return 3 if failures else 0
