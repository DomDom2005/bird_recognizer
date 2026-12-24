"""Open-set rejection: when the demo answers "nie wiem" (APP_SPEC FR-B1..FR-B5).

The confidence of a recording is the highest window-averaged softmax probability. Below
the threshold the demo refuses to name a species. The threshold is chosen on the
**validation** split and stored in the run as ``calibration.json``; the test split stays
untouched, so test metrics are not tuned by this choice. A run without calibration uses
the provisional ``rejection.fallback_threshold`` and says so.

A threshold cannot catch every foreign sound: softmax may be confidently wrong.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import RejectionConfig
from .errors import ConfigError, DataError
from .eval.aggregate import coverage_curve
from .eval.evaluate import RunBundle, split_recording_scores

CALIBRATION_FILENAME = "calibration.json"
CALIBRATION_SPLIT = "val"
THRESHOLD_STEP = 0.01


@dataclass(frozen=True)
class Threshold:
    """Decision threshold and where it came from: calibration, fallback or manual."""

    value: float
    source: str

    def accepts(self, confidence: float) -> bool:
        return confidence >= self.value


def threshold_grid(minimum: float) -> tuple[float, ...]:
    """Candidate thresholds from ``minimum`` up to 0.99."""
    steps = math.floor((0.99 - minimum) / THRESHOLD_STEP + 1e-9)
    return tuple(round(minimum + index * THRESHOLD_STEP, 6) for index in range(steps + 1))


def choose_threshold(
    truth: Sequence[int], scores: np.ndarray, settings: RejectionConfig
) -> dict[str, Any]:
    """Lowest threshold that reaches the target accuracy and keeps enough recordings.

    The lowest one keeps the most correct answers. When no candidate reaches the target
    at the required coverage, the most accurate candidate with that coverage wins and
    ``target_met`` is false. If even the lowest candidate keeps too few recordings, that
    lowest candidate is used.
    """
    if len(truth) == 0:
        raise DataError("kalibracja progu wymaga co najmniej jednego nagrania")
    curve = coverage_curve(truth, scores, threshold_grid(settings.min_threshold))
    covered = [
        row
        for row in curve
        if row["accuracy"] is not None and row["coverage"] >= settings.min_coverage
    ]
    reaching = [row for row in covered if row["accuracy"] >= settings.target_accuracy]
    if reaching:
        chosen = reaching[0]
    elif covered:
        chosen = max(covered, key=lambda row: (row["accuracy"], row["coverage"]))
    else:
        chosen = curve[0]
    return {
        "default_threshold": chosen["threshold"],
        "target_met": bool(reaching),
        "accuracy": chosen["accuracy"],
        "coverage": chosen["coverage"],
        "n": len(truth),
        "target_accuracy": settings.target_accuracy,
        "min_coverage": settings.min_coverage,
        "curve": curve,
    }


def calibrate_run(bundle: RunBundle) -> tuple[dict[str, Any], Path]:
    """Choose the threshold on the validation split and store it in the run directory."""
    scores = split_recording_scores(bundle, CALIBRATION_SPLIT)
    payload = {
        "run_id": bundle.run_id,
        "split": CALIBRATION_SPLIT,
        **choose_threshold(scores.truth, scores.scores, bundle.config.rejection),
    }
    path = bundle.directory / CALIBRATION_FILENAME
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload, path


def resolve_threshold(bundle: RunBundle, override: float | None = None) -> Threshold:
    """Manual override first, then the run's calibration, then the provisional value."""
    if override is not None:
        if not 0 <= override <= 1:
            raise ConfigError("próg pewności musi być w zakresie [0, 1]")
        return Threshold(float(override), "manual")
    path = bundle.directory / CALIBRATION_FILENAME
    if not path.is_file():
        return Threshold(bundle.config.rejection.fallback_threshold, "fallback")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))["default_threshold"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataError(f"{path}: niepoprawny plik kalibracji progu") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise DataError(f"{path}: default_threshold musi być liczbą w zakresie [0, 1]")
    return Threshold(float(value), "calibration")
