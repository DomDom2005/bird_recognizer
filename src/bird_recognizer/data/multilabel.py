"""Data for recognising several species at once.

Xeno-canto recordings carry one main species, so overlapping birds are made here:
windows of different species are summed **as waveforms** and only then turned into a
log-mel map, exactly like real audio at prediction time. (The spectrogram cache cannot
be mixed: it is normalised per window, so the relative loudness is already gone.)
Sources of one mixture always come from the same split, which keeps the recordist-level
split leak-proof.

Species listed in ``also`` are audible somewhere in the recording, but nobody marked
where. They are therefore *unknown* for its windows: neither a positive nor a negative.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config
from ..errors import DataError
from ..xc.catalog import catalog_path, load_catalog
from .audio import load_audio
from .dataset import WindowDataset, WindowRef, build_window_index, raw_audio_path
from .spectrogram import config_hash, mel_spectrogram
from .splits import SPLIT_NAMES, load_splits, splits_path
from .windows import plan_windows, valid_frames

LOGGER = logging.getLogger(__name__)

MIXTURES_DIRNAME = "mixtures"
INDEX_FILENAME = "index.json"
#: Recordings decoded together; mixtures are drawn within one shard to bound memory.
SHARD_RECORDINGS = 32
#: Windows kept in memory per recording while its shard is being mixed.
WINDOWS_PER_RECORDING = 12
PEAK = 0.5


@dataclass(frozen=True)
class MixtureRef:
    """One synthetic mixture stored in a shard file."""

    id: str
    shard: Path
    row: int
    labels: tuple[int, ...]
    unknown: tuple[int, ...]
    valid_frames: int


def mixtures_dir(data_dir: Path, split: str) -> Path:
    return Path(data_dir) / MIXTURES_DIRNAME / split


def background_labels(config: Config, data_dir: Path) -> dict[str, frozenset[int]]:
    """Recording id -> classes named in its ``also`` field (main species excluded)."""
    by_latin = {species.latin: index for index, species in enumerate(config.species)}
    result: dict[str, frozenset[int]] = {}
    for entry in load_catalog(catalog_path(data_dir)):
        main = by_latin.get(str(entry.get("species_latin", "")))
        listed = {
            by_latin[name]
            for name in (_binomial(item) for item in entry.get("also") or [])
            if name in by_latin
        }
        result[str(entry["id"])] = frozenset(listed - {main})
    return result


def _binomial(name: Any) -> str:
    """``Genus species`` without a subspecies, so ``also`` matches the species list."""
    return " ".join(str(name).split()[:2])


def _signature(config: Config, recording_ids: Iterable[str]) -> dict[str, Any]:
    """Everything that, when changed, makes stored mixtures out of date."""
    settings = asdict(config.multilabel)
    ids = "\n".join(sorted(recording_ids))
    return {
        "config_hash": config_hash(config),
        "species": [species.latin for species in config.species],
        "recordings": hashlib.sha256(ids.encode("utf-8")).hexdigest()[:16],
        "mixing": {
            key: settings[key]
            for key in ("mix_seed", "mixes_per_recording", "max_sources", "max_attenuation_db")
        },
    }


def mix_windows(
    windows: Sequence[np.ndarray],
    max_attenuation_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sum equally long windows; every bird after the first is 0..max dB quieter."""
    mixed = np.zeros_like(windows[0], dtype=np.float32)
    for position, window in enumerate(windows):
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
        if rms <= 0.0:
            raise DataError("nie można mieszać okna z samą ciszą")
        attenuation = 0.0 if position == 0 else float(rng.uniform(0.0, max_attenuation_db))
        mixed += window * np.float32(10.0 ** (-attenuation / 20.0) / rms)
    return mixed * np.float32(PEAK / np.abs(mixed).max())


def _source_windows(
    config: Config, path: Path, rng: np.random.Generator
) -> list[tuple[np.ndarray, int]]:
    """Random windows from the louder half of a recording, where the bird most likely sings."""
    signal = load_audio(path, config.audio)
    plan = plan_windows(signal, config.audio, config.gating)
    kept = [index for index, keep in enumerate(plan.kept) if keep]
    if not kept:
        return []
    median = float(np.median([plan.rms[index] for index in kept]))
    loud = [index for index in kept if plan.rms[index] >= median]
    count = min(WINDOWS_PER_RECORDING, len(loud))
    windows: list[tuple[np.ndarray, int]] = []
    for index in rng.choice(loud, size=count, replace=False):
        start, length = plan.starts[index], plan.lengths[index]
        window = np.zeros(plan.window_samples, dtype=np.float32)
        window[:length] = signal[start : start + length]
        windows.append((window, length))
    return windows


def _shards(ids: Sequence[str]) -> list[list[str]]:
    shards = [list(ids[i : i + SHARD_RECORDINGS]) for i in range(0, len(ids), SHARD_RECORDINGS)]
    # A tiny last shard could hold a single species, which cannot be mixed.
    if len(shards) > 1 and len(shards[-1]) < SHARD_RECORDINGS // 2:
        shards[-2].extend(shards.pop())
    return shards


def build_mixtures(
    config: Config, data_dir: Path, *, split: str, force: bool = False
) -> tuple[int, bool]:
    """Create mixtures of one split; returns ``(count, created)``."""
    recordings = {
        ref.recording_id: ref.label for ref in build_window_index(config, data_dir, split=split)
    }
    if len(set(recordings.values())) < 2:
        raise DataError(
            f"podział '{split}' ma mniej niż 2 gatunki w cache — nie ma czego mieszać"
        )
    signature = _signature(config, recordings)
    directory = mixtures_dir(data_dir, split)
    if not force:
        payload = _read_index(directory)
        if payload is not None and payload.get("signature") == signature:
            return len(payload["mixtures"]), False
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)

    background = background_labels(config, data_dir)
    rng = np.random.default_rng([config.multilabel.mix_seed, SPLIT_NAMES.index(split)])
    order = [str(item) for item in rng.permutation(sorted(recordings))]
    rows: list[dict[str, Any]] = []
    shards = _shards(order)
    for number, shard in enumerate(shards):
        sources = _load_shard(config, data_dir, shard, recordings, rng)
        if len(sources) < 2:
            LOGGER.warning("mieszanki %s: pomijam porcję %s (jeden gatunek)", split, number)
            continue
        name = f"shard-{number:04d}.npy"
        maps: list[np.ndarray] = []
        for _ in range(config.multilabel.mixes_per_recording * len(shard)):
            mel, row = _one_mixture(config, sources, background, rng)
            rows.append({"id": f"mix-{split}-{len(rows):06d}", "shard": name,
                         "row": len(maps), **row})  # fmt: skip
            maps.append(mel)
        np.save(directory / name, np.stack(maps).astype(np.float16))
        LOGGER.info("mieszanki %s: porcja %s/%s", split, number + 1, len(shards))
    if not rows:
        raise DataError(f"nie powstała żadna mieszanka w podziale '{split}' — sprawdź data/raw")
    # Written last: an interrupted build has no index and is rebuilt next time.
    (directory / INDEX_FILENAME).write_text(
        json.dumps({"signature": signature, "mixtures": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    return len(rows), True


def _load_shard(
    config: Config,
    data_dir: Path,
    shard: Sequence[str],
    recordings: Mapping[str, int],
    rng: np.random.Generator,
) -> dict[int, dict[str, list[tuple[np.ndarray, int]]]]:
    sources: dict[int, dict[str, list[tuple[np.ndarray, int]]]] = defaultdict(dict)
    for recording_id in shard:
        path = raw_audio_path(data_dir, recording_id)
        if path is None:
            LOGGER.warning("%s: brak pliku w data/raw, pomijam w mieszankach", recording_id)
            continue
        try:
            windows = _source_windows(config, path, rng)
        except DataError as exc:
            LOGGER.warning("%s: %s", recording_id, exc)
            continue
        if windows:
            sources[recordings[recording_id]][recording_id] = windows
    return dict(sources)


def _one_mixture(
    config: Config,
    sources: Mapping[int, Mapping[str, list[tuple[np.ndarray, int]]]],
    background: Mapping[str, frozenset[int]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw distinct species first, so rare species appear as often as common ones."""
    size = int(rng.integers(2, min(config.multilabel.max_sources, len(sources)) + 1))
    labels = [int(value) for value in rng.choice(sorted(sources), size=size, replace=False)]
    chosen: list[tuple[np.ndarray, int]] = []
    used: list[str] = []
    for label in labels:
        recording_id = str(rng.choice(sorted(sources[label])))
        windows = sources[label][recording_id]
        chosen.append(windows[int(rng.integers(len(windows)))])
        used.append(recording_id)
    signal = mix_windows(
        [window for window, _ in chosen], config.multilabel.max_attenuation_db, rng
    )
    unknown = frozenset().union(*(background.get(item, frozenset()) for item in used))
    row = {
        "labels": sorted(labels),
        "unknown": sorted(unknown - set(labels)),
        "sources": used,
        "valid_frames": valid_frames(
            max(length for _, length in chosen), config.spectrogram.hop_length
        ),
    }
    return mel_spectrogram(signal, config.audio.sample_rate, config.spectrogram), row


def _read_index(directory: Path) -> dict[str, Any] | None:
    path = directory / INDEX_FILENAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"{path}: niepoprawny JSON: {exc}") from exc


def load_mixtures(config: Config, data_dir: Path, split: str) -> list[MixtureRef]:
    """Read the mixtures of a split; refuse ones built for other data or settings."""
    directory = mixtures_dir(data_dir, split)
    payload = _read_index(directory)
    if payload is None:
        raise DataError(f"brak mieszanek w {directory} — uruchom `bird_recognizer prep mix`")
    recordings = {ref.recording_id for ref in build_window_index(config, data_dir, split=split)}
    if payload.get("signature") != _signature(config, recordings):
        raise DataError(
            f"mieszanki w {directory} powstały dla innych danych lub ustawień — "
            "uruchom ponownie `bird_recognizer prep mix`"
        )
    return [
        MixtureRef(
            id=row["id"],
            shard=directory / row["shard"],
            row=int(row["row"]),
            labels=tuple(row["labels"]),
            unknown=tuple(row["unknown"]),
            valid_frames=int(row["valid_frames"]),
        )
        for row in payload["mixtures"]
    ]


class MultiLabelDataset:
    """Single-species windows followed by mixtures.

    Each item is ``(mel, target, known, valid_frames)``; ``known`` is 0 for classes that
    may or may not be audible, and those are skipped by the loss and the metrics.
    """

    def __init__(
        self,
        refs: list[WindowRef],
        mixtures: list[MixtureRef],
        background: Mapping[str, frozenset[int]],
        n_classes: int,
    ) -> None:
        self.windows = WindowDataset(refs, with_lengths=True)
        self.mixtures = list(mixtures)
        self.targets = np.zeros((len(self), n_classes), dtype=np.float32)
        self.known = np.ones((len(self), n_classes), dtype=np.float32)
        for index, ref in enumerate(refs):
            self.targets[index, ref.label] = 1.0
            self.known[index, list(background.get(ref.recording_id, ()))] = 0.0
        for index, mixture in enumerate(self.mixtures, start=len(refs)):
            self.targets[index, list(mixture.labels)] = 1.0
            self.known[index, list(mixture.unknown)] = 0.0
        self._shards: dict[Path, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.windows) + len(self.mixtures)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        if index < len(self.windows):
            mel, _label, valid = self.windows[index]
        else:
            mixture = self.mixtures[index - len(self.windows)]
            if mixture.shard not in self._shards:
                self._shards[mixture.shard] = np.load(mixture.shard, mmap_mode="r")
            mel = np.asarray(self._shards[mixture.shard][mixture.row], dtype=np.float32)
            valid = min(mixture.valid_frames, mel.shape[-1])
        return mel, self.targets[index], self.known[index], valid

    def groups(self) -> list[str]:
        """Recording id of a window or the id of a mixture, aligned with item order."""
        return self.windows.groups() + [mixture.id for mixture in self.mixtures]


def load_split(
    config: Config,
    data_dir: Path,
    split: str,
    *,
    limit_per_species: int | None = None,
    limit_mixtures: int | None = None,
) -> MultiLabelDataset:
    load_splits(splits_path(data_dir))  # readable error when the split is missing
    refs = build_window_index(
        config, data_dir, split=split, limit_per_species=limit_per_species
    )
    if not refs:
        raise DataError(f"brak okien w podziale '{split}' — uruchom `bird_recognizer prep cache`")
    mixtures = load_mixtures(config, data_dir, split)[:limit_mixtures]
    return MultiLabelDataset(
        refs, mixtures, background_labels(config, data_dir), len(config.species)
    )
