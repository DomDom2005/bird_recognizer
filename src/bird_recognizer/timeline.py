"""Species timeline of one recording, e.g. "0–10 s kos, 10–20 s rudzik".

Built from the per-window probabilities the model already returns, so it needs no
extra training. Windows overlap (hop < window), so the recording is cut at the window
starts and every piece averages all windows that cover it. A piece touched by a window
that failed silence gating is reported as silence instead of a species.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .data.windows import WindowPlan

SILENCE_LABEL = "cisza"


@dataclass(frozen=True)
class Segment:
    """A stretch of the recording with one leading class (``None`` = silence)."""

    start_s: float
    end_s: float
    label: int | None
    probability: float | None


def build_timeline(
    plan: WindowPlan, probabilities: np.ndarray, *, total_samples: int
) -> list[Segment]:
    """Merge window scores into consecutive segments covering the whole signal.

    ``probabilities`` has one row per *kept* window, in plan order. The probability of
    a segment is the time-weighted mean for its leading class.
    """
    if len(probabilities) != plan.n_kept:
        raise ValueError(
            f"{len(probabilities)} rows of probabilities for {plan.n_kept} kept windows"
        )
    row_of: dict[int, int] = {}
    for index, keep in enumerate(plan.kept):
        if keep:
            row_of[index] = len(row_of)

    # (start, end, label, probability * length), merged as we go
    merged: list[tuple[int, int, int | None, float]] = []
    bounds = [*plan.starts, total_samples]
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        covering = [
            index
            for index, (first, length) in enumerate(zip(plan.starts, plan.lengths, strict=True))
            if first <= start < first + length
        ]
        label: int | None = None
        weight = 0.0
        if all(plan.kept[index] for index in covering):
            mean = probabilities[[row_of[index] for index in covering]].mean(axis=0)
            label = int(mean.argmax())
            weight = float(mean[label]) * (end - start)
        if merged and merged[-1][2] == label:
            previous = merged.pop()
            start, weight = previous[0], previous[3] + weight
        merged.append((start, end, label, weight))
    return [
        Segment(
            start_s=start / plan.sample_rate,
            end_s=end / plan.sample_rate,
            label=label,
            probability=None if label is None else weight / (end - start),
        )
        for start, end, label, weight in merged
    ]


def _seconds(value: float) -> str:
    return f"{round(value, 1):g}".replace(".", ",")


def format_timeline(segments: Sequence[Segment], names: dict[int, str]) -> str:
    """One Polish line: ``0–10 s kos (81%), 10–20 s rudzik (64%)``."""
    parts = []
    for segment in segments:
        span = f"{_seconds(segment.start_s)}–{_seconds(segment.end_s)} s"
        if segment.label is None:
            parts.append(f"{span} {SILENCE_LABEL}")
        else:
            parts.append(f"{span} {names[segment.label]} ({segment.probability:.0%})")
    return ", ".join(parts)
