"""Decisions and metrics for runs that recognise several species at once.

Two kinds of evaluation items are never averaged together:

* ``recordings`` — real recordings. Only the main species is certain; species from
  ``also`` are ignored, and any other bird the recordist did not list counts as a
  false positive even if it is really there.
* ``mixtures`` — synthetic overlaps with a fully known set of species.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader

from ..config import Config
from ..data.multilabel import MultiLabelDataset, load_split
from ..errors import ModelError
from ..train.loop import forward_logits
from .evaluate import RunBundle

THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


@dataclass(frozen=True)
class ScoredItems:
    """One row per recording or mixture."""

    ids: list[str]
    scores: np.ndarray
    targets: np.ndarray
    known: np.ndarray
    is_mixture: np.ndarray

    def subset(self, mask: np.ndarray) -> ScoredItems:
        return ScoredItems(
            [item for item, keep in zip(self.ids, mask, strict=True) if keep],
            self.scores[mask],
            self.targets[mask],
            self.known[mask],
            self.is_mixture[mask],
        )


def top_windows_mean(probabilities: np.ndarray, count: int) -> np.ndarray:
    """Per-class mean of the best ``count`` windows.

    A plain mean would lose a bird that sings in one window of a long recording.
    """
    ordered = np.sort(probabilities, axis=0)[::-1]
    return ordered[:count].mean(axis=0)


def predict_items(
    model: nn.Module,
    dataset: MultiLabelDataset,
    device: torch.device,
    *,
    top_windows: int,
    batch_size: int = 64,
) -> ScoredItems:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, _targets, _known, lengths in DataLoader(dataset, batch_size=batch_size):
            logits = forward_logits(model, inputs.unsqueeze(1).to(device), lengths)
            chunks.append(torch.sigmoid(logits).cpu().numpy())
    probabilities = np.concatenate(chunks)
    rows: dict[str, list[int]] = {}
    for row, group in enumerate(dataset.groups()):
        rows.setdefault(group, []).append(row)
    first = [indices[0] for indices in rows.values()]
    return ScoredItems(
        ids=list(rows),
        scores=np.stack(
            [top_windows_mean(probabilities[indices], top_windows) for indices in rows.values()]
        ),
        targets=dataset.targets[first],
        known=dataset.known[first],
        is_mixture=np.asarray([row >= len(dataset.windows) for row in first]),
    )


def _counts(
    predicted: np.ndarray, targets: np.ndarray, known: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class true positives, false positives and false negatives."""
    visible = known > 0
    positive = targets > 0
    return (
        (predicted & positive & visible).sum(axis=0),
        (predicted & ~positive & visible).sum(axis=0),
        (~predicted & positive & visible).sum(axis=0),
    )


def _ratio(numerator: Any, denominator: Any) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
    )


def calibrate_thresholds(items: ScoredItems, *, default: float, min_positives: int) -> np.ndarray:
    """Per-class threshold with the best F1; use on validation data only."""
    thresholds = np.full(items.scores.shape[1], default, dtype=np.float64)
    f1 = np.stack(
        [
            _ratio(2 * tp, 2 * tp + fp + fn)
            for tp, fp, fn in (
                _counts(items.scores >= value, items.targets, items.known)
                for value in THRESHOLD_GRID
            )
        ]
    )
    positives = ((items.targets > 0) & (items.known > 0)).sum(axis=0)
    for label in np.flatnonzero(positives >= min_positives):
        best = THRESHOLD_GRID[np.isclose(f1[:, label], f1[:, label].max())]
        thresholds[label] = best[np.argmin(np.abs(best - default))]
    return thresholds


def average_precisions(items: ScoredItems) -> list[float | None]:
    """Threshold-free quality per class; ``None`` when it cannot be measured."""
    values: list[float | None] = []
    for label in range(items.scores.shape[1]):
        visible = items.known[:, label] > 0
        truth = items.targets[visible, label] > 0
        measurable = truth.any() and not truth.all()
        values.append(
            float(average_precision_score(truth, items.scores[visible, label]))
            if measurable
            else None
        )
    return values


def mean_average_precision(items: ScoredItems) -> float | None:
    values = [value for value in average_precisions(items) if value is not None]
    return float(np.mean(values)) if values else None


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 6)


def multilabel_metrics(
    items: ScoredItems, thresholds: np.ndarray, names: Sequence[str]
) -> dict[str, Any]:
    predicted = items.scores >= thresholds
    visible = items.known > 0
    positive = items.targets > 0
    tp, fp, fn = _counts(predicted, items.targets, items.known)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    ap = average_precisions(items)
    all_found = (predicted | ~positive).all(axis=1)
    exact = ((predicted == positive) | ~visible).all(axis=1)
    species_count = positive.sum(axis=1)
    return {
        "n": len(items.ids),
        # Classes without examples count as 0 in macro-F1, as in the single-species metrics.
        "classes_with_examples": int(((tp + fn) > 0).sum()),
        "macro_f1": _round(f1.mean()),
        "micro_f1": _round(_ratio(2 * tp.sum(), (2 * tp + fp + fn).sum())),
        "mean_average_precision": _round(mean_average_precision(items)),
        "exact_match": _round(exact.mean()),
        "false_species_per_item": _round((predicted & ~positive & visible).sum(axis=1).mean()),
        "all_species_found": {
            str(int(count)): {
                "n": int((species_count == count).sum()),
                "share": _round(all_found[species_count == count].mean()),
            }
            for count in np.unique(species_count)
        },
        "per_class": [
            {
                "species": name,
                "threshold": _round(thresholds[label]),
                "precision": _round(precision[label]),
                "recall": _round(recall[label]),
                "f1": _round(f1[label]),
                "average_precision": _round(ap[label]),
                "support": int(tp[label] + fn[label]),
            }
            for label, name in enumerate(names)
        ],
    }


def background_recall(items: ScoredItems, thresholds: np.ndarray) -> dict[str, Any]:
    """How many species from ``also`` are detected in real recordings.

    The only measurement on real overlaps. Background birds can be very faint, so a low
    value is not necessarily an error of the model.
    """
    listed = items.known == 0
    found = (items.scores >= thresholds) & listed
    total = int(listed.sum())
    return {"n_listed": total, "recall": _round(found.sum() / total) if total else None}


def summarise(items: ScoredItems, thresholds: np.ndarray, config: Config) -> dict[str, Any]:
    names = [species.pl for species in config.species]
    recordings = items.subset(~items.is_mixture)
    main_species = recordings.targets.argmax(axis=1)
    payload: dict[str, Any] = {
        "recordings": {
            **multilabel_metrics(recordings, thresholds, names),
            "main_species_top1": _round(
                (recordings.scores.argmax(axis=1) == main_species).mean()
            ),
            "background_species": background_recall(recordings, thresholds),
        }
    }
    if items.is_mixture.any():
        payload["mixtures"] = multilabel_metrics(
            items.subset(items.is_mixture), thresholds, names
        )
    return payload


def evaluate_multilabel(bundle: RunBundle, split: str) -> dict[str, Any]:
    """Evaluate a saved multi-label run; writes ``runs/<run>/eval_<split>/multilabel_*``."""
    if split == "own":
        raise ModelError(
            f"{bundle.run_id}: zbiór własny ma jeden gatunek na katalog, więc nie ocenia "
            "runu wielogatunkowego — użyj --split val albo test"
        )
    dataset = load_split(bundle.config, bundle.data_dir, split)
    items = predict_items(
        bundle.model,
        dataset,
        bundle.device,
        top_windows=bundle.config.multilabel.top_windows,
    )
    summary = summarise(items, np.asarray(bundle.thresholds), bundle.config)
    out_dir = bundle.directory / f"eval_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": bundle.run_id, "split": split, "task": bundle.task, **summary}
    (out_dir / "multilabel_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "multilabel_per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        rows = [
            {"items": kind, **row} for kind in summary for row in summary[kind]["per_class"]
        ]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return payload
