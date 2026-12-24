"""Species timeline: merging window scores into segments (pure functions)."""

from __future__ import annotations

import numpy as np
import pytest

from bird_recognizer.data.windows import WindowPlan
from bird_recognizer.timeline import Segment, build_timeline, format_timeline

NAMES = {0: "kos", 1: "rudzik"}


def _plan(kept: tuple[bool, ...], *, total_s: int, window_s: int = 10, hop_s: int = 5):
    """Plan at 10 samples per second."""
    starts = tuple(index * hop_s * 10 for index in range(len(kept)))
    return WindowPlan(
        starts=starts,
        lengths=tuple(min(window_s * 10, total_s * 10 - start) for start in starts),
        rms=(0.1,) * len(kept),
        kept=kept,
        window_samples=window_s * 10,
        hop_samples=hop_s * 10,
        sample_rate=10,
    )


def test_merges_neighbours_and_averages_overlapping_windows() -> None:
    plan = _plan((True,) * 4, total_s=20)
    probs = np.array([[0.9, 0.1], [0.7, 0.3], [0.1, 0.9], [0.2, 0.8]])
    segments = build_timeline(plan, probs, total_samples=200)
    # pieces: 0.9 | (0.9+0.7)/2 | (0.3+0.9)/2 | (0.9+0.8)/2
    assert [(s.start_s, s.end_s, s.label) for s in segments] == [(0, 10, 0), (10, 20, 1)]
    assert segments[0].probability == pytest.approx(0.85)
    assert segments[1].probability == pytest.approx(0.725)
    assert format_timeline(segments, NAMES) == "0–10 s kos (85%), 10–20 s rudzik (72%)"


def test_silent_windows_become_silence_and_rows_stay_aligned() -> None:
    plan = _plan((True, True, False, False, True), total_s=25)
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7]])
    segments = build_timeline(plan, probs, total_samples=250)
    assert [(s.start_s, s.end_s, s.label) for s in segments] == [(0, 10, 0), (10, 25, None)]
    assert segments[1].probability is None


def test_without_overlap_every_window_is_its_own_piece() -> None:
    plan = _plan((True, False, True), total_s=15, window_s=5)
    segments = build_timeline(plan, np.array([[1.0, 0.0], [0.0, 1.0]]), total_samples=150)
    assert format_timeline(segments, NAMES) == (
        "0–5 s kos (100%), 5–10 s cisza, 10–15 s rudzik (100%)"
    )


def test_segments_cover_the_whole_signal_without_gaps() -> None:
    rng = np.random.default_rng(0)
    kept = tuple(bool(value) for value in rng.random(20) > 0.3)
    plan = _plan(kept, total_s=98)
    probs = rng.dirichlet(np.ones(4), size=plan.n_kept)
    segments = build_timeline(plan, probs, total_samples=980)
    assert segments[0].start_s == 0 and segments[-1].end_s == 98
    for left, right in zip(segments[:-1], segments[1:], strict=True):
        assert left.end_s == right.start_s
        assert left.label != right.label


def test_rejects_probabilities_that_do_not_match_the_plan() -> None:
    with pytest.raises(ValueError):
        build_timeline(_plan((True, True), total_s=10), np.ones((1, 2)), total_samples=100)


def test_format_uses_a_decimal_comma() -> None:
    assert format_timeline([Segment(0.0, 1.5, 0, 0.5)], NAMES) == "0–1,5 s kos (50%)"
