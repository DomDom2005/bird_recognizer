"""Embeddings from a pretrained bird model plus a small classifier (SPEC D12, §15.14).

The encoder is frozen: it turns every window into one vector, and only a logistic
regression is trained on the project's own split. Windows, silence gating and the
high-pass filter are the ones of the log-mel cache, so a run is comparable with the
CNN/CRNN/MFCC runs on the same split.

BirdNET was trained on xeno-canto, which is also where the test split comes from.
``upload_cutoff_metrics`` therefore scores separately the recordings uploaded after the
encoder's training data was collected (see ``docs/modele-ptasie.md``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config, EmbeddingsConfig
from .data.audio import load_audio
from .data.dataset import META_FILENAME, WindowRef, kept_windows, raw_audio_path
from .data.spectrogram import config_hash
from .data.windows import iter_window_signals, plan_windows
from .errors import DataError, ModelError
from .eval.metrics import accuracy, aggregate_by_group, macro_f1

LOGGER = logging.getLogger(__name__)

EMBEDDINGS_DIRNAME = "embeddings"
MODEL_FILENAME = "model.joblib"
#: Windows sent to the encoder at once; bounds memory, does not change the vectors.
CHUNK_WINDOWS = 512


@dataclass(frozen=True)
class EncoderInfo:
    """Facts about pretrained weights, recorded in every run."""

    name: str
    weights: str
    license: str
    sample_rate: int
    #: Last day of xeno-canto uploads that may be in the encoder's training data.
    xeno_canto_cutoff: date


#: Source of every field: https://zenodo.org/records/24362980 (read 2026-12-24).
BIRDNET_V3 = EncoderInfo(
    name="birdnet-3.0-fp32",
    weights="https://zenodo.org/records/24362980",
    license="Apache-2.0 + BirdNET V3.0 Acceptable Use Policy",
    sample_rate=32000,
    xeno_canto_cutoff=date(2026, 1, 6),
)


class Encoder(Protocol):
    """Anything that maps equally long windows to one vector each."""

    info: EncoderInfo

    def encode(self, windows: np.ndarray) -> np.ndarray:
        """``(n, samples)`` audio -> ``(n, dim)`` float32 vectors."""
        ...


class BirdNETEncoder:
    """BirdNET 3.0 through the optional ``birdnet`` package; use as a context manager.

    The weights (345 MB) are downloaded once by the package, which also checks their
    SHA-256. Inference runs in processes the package starts.
    """

    info = BIRDNET_V3

    def __init__(self, window_s: float, *, batch_size: int, device: str = "CPU") -> None:
        try:
            import birdnet
        except ImportError as exc:
            raise ModelError(
                "brak pakietu birdnet — zainstaluj: pip install -r requirements-embeddings.txt"
            ) from exc
        self._window_samples = int(round(window_s * self.info.sample_rate))
        try:
            model = birdnet.load("acoustic", "3.0", "onnx", precision="fp32")
            self._session = model.encode_session(
                batch_size=batch_size,
                segment_size_s=window_s,
                device=device,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelError(f"nie mogę wczytać BirdNET 3.0: {exc}") from exc

    def __enter__(self) -> BirdNETEncoder:
        try:
            self._session.__enter__()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelError(f"nie mogę uruchomić BirdNET 3.0: {exc}") from exc
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._session.__exit__(*exc_info)

    def encode(self, windows: np.ndarray) -> np.ndarray:
        if windows.ndim != 2 or windows.shape[1] != self._window_samples:
            raise ModelError(
                f"okna mają kształt {windows.shape}, oczekiwano (n, {self._window_samples})"
            )
        # One long array cut back into consecutive segments: one input per call instead
        # of one per window. Segments do not overlap, so windows stay independent.
        signal = np.ascontiguousarray(windows, dtype=np.float32).reshape(-1)
        try:
            result = self._session.run_arrays((signal, self.info.sample_rate))
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelError(f"BirdNET 3.0 przerwał obliczenia: {exc}") from exc
        valid = ~result.embeddings_masked[0, :, 0]
        vectors = np.asarray(result.embeddings[0][valid], dtype=np.float32)
        if vectors.shape[0] != windows.shape[0]:
            raise ModelError(
                f"BirdNET zwrócił {vectors.shape[0]} wektorów dla {windows.shape[0]} okien"
            )
        return vectors


# --------------------------------------------------------------------------- #
# Vector cache: data/embeddings/<encoder>/<recording id>.npz
# --------------------------------------------------------------------------- #
@dataclass
class EmbeddingReport:
    """Outcome of one ``embeddings build``."""

    processed: int = 0
    up_to_date: int = 0
    windows: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)


def embeddings_dir(data_dir: Path, info: EncoderInfo) -> Path:
    return Path(data_dir) / EMBEDDINGS_DIRNAME / info.name


def _read_cache_meta(config: Config, cache_dir: Path) -> dict[str, Any]:
    path = Path(cache_dir) / META_FILENAME
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"nie mogę odczytać {path}: {exc}") from exc
    if meta.get("config_hash") != config_hash(config):
        raise DataError(
            f"{cache_dir}: cache okien powstał z innym configiem — "
            "uruchom `bird_recognizer prep cache`"
        )
    return meta


def _fingerprint(info: EncoderInfo, meta: dict[str, Any]) -> str:
    """Changes whenever the encoder, the audio file or the kept windows change."""
    payload = {
        "encoder": info.name,
        "config_hash": meta.get("config_hash"),
        "sha256_audio": meta.get("sha256_audio"),
        "windows": kept_windows(meta),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_vectors(path: Path, fingerprint: str) -> np.ndarray | None:
    """Stored vectors, or ``None`` when they are missing or stale."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            if str(stored["fingerprint"]) != fingerprint:
                return None
            return np.asarray(stored["embeddings"], dtype=np.float32)
    except (OSError, ValueError, KeyError) as exc:
        LOGGER.warning("%s: uszkodzony plik cech (%s)", path, exc)
        return None


def _write_vectors(path: Path, vectors: np.ndarray, fingerprint: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    with tmp.open("wb") as handle:
        np.savez(handle, embeddings=vectors, fingerprint=np.array(fingerprint))
    os.replace(tmp, path)


def _group_refs(refs: Iterable[WindowRef]) -> dict[str, list[WindowRef]]:
    grouped: dict[str, list[WindowRef]] = defaultdict(list)
    for ref in refs:
        grouped[ref.recording_id].append(ref)
    return grouped


def _recording_windows(config: Config, audio_file: Path, meta: dict[str, Any]) -> np.ndarray:
    """Kept windows of one recording, zero-padded to the full window length."""
    signal = load_audio(audio_file, config.audio)
    target = int(meta["window_samples"])
    geometry = kept_windows(meta)
    windows = np.zeros((len(geometry), target), dtype=np.float32)
    for row, (start, length) in enumerate(geometry):
        part = signal[start : start + length]
        if part.size != length:
            raise DataError(f"{audio_file.name}: plik audio nie zgadza się z cache okien")
        windows[row, :length] = part
    return windows


def _encode_in_chunks(encoder: Encoder, windows: np.ndarray) -> np.ndarray:
    chunks = [
        encoder.encode(windows[start : start + CHUNK_WINDOWS])
        for start in range(0, windows.shape[0], CHUNK_WINDOWS)
    ]
    return np.concatenate(chunks)


def pending_recordings(
    config: Config, data_dir: Path, info: EncoderInfo, refs: list[WindowRef], *, force: bool = False
) -> tuple[list[str], int]:
    """Recording ids without current vectors, and how many are already up to date."""
    pending: list[str] = []
    ready = 0
    for recording_id, group in sorted(_group_refs(refs).items()):
        meta = _read_cache_meta(config, group[0].cache_dir)
        path = embeddings_dir(data_dir, info) / f"{recording_id}.npz"
        if not force and _read_vectors(path, _fingerprint(info, meta)) is not None:
            ready += 1
        else:
            pending.append(recording_id)
    return pending, ready


def build_embeddings(
    config: Config,
    data_dir: Path,
    encoder: Encoder,
    refs: list[WindowRef],
    recording_ids: Sequence[str],
) -> EmbeddingReport:
    """Encode the given recordings; finished batches are saved, so a rerun resumes."""
    if encoder.info.sample_rate != config.audio.sample_rate:
        raise ModelError(
            f"{encoder.info.name} wymaga {encoder.info.sample_rate} Hz, "
            f"a audio.sample_rate = {config.audio.sample_rate}"
        )
    grouped = _group_refs(refs)
    report = EmbeddingReport()
    batch: list[tuple[str, dict[str, Any], np.ndarray]] = []

    def flush() -> None:
        """Encode the collected recordings together: a call per recording is much slower."""
        if not batch:
            return
        vectors = _encode_in_chunks(encoder, np.concatenate([item[2] for item in batch]))
        start = 0
        for recording_id, meta, windows in batch:
            stop = start + windows.shape[0]
            _write_vectors(
                embeddings_dir(data_dir, encoder.info) / f"{recording_id}.npz",
                vectors[start:stop],
                _fingerprint(encoder.info, meta),
            )
            start = stop
        report.processed += len(batch)
        report.windows += start
        batch.clear()
        LOGGER.info("cechy: %s/%s nagrań", report.processed, len(recording_ids))

    for recording_id in recording_ids:
        meta = _read_cache_meta(config, grouped[recording_id][0].cache_dir)
        audio_file = raw_audio_path(data_dir, recording_id)
        try:
            if audio_file is None:
                raise DataError("brak pliku audio w data/raw")
            batch.append((recording_id, meta, _recording_windows(config, audio_file, meta)))
        except DataError as exc:
            report.errors.append({"id": recording_id, "reason": str(exc)})
            LOGGER.warning("%s: %s", recording_id, exc)
            continue
        if sum(item[2].shape[0] for item in batch) >= CHUNK_WINDOWS:
            flush()
    flush()
    return report


def load_features(
    config: Config, data_dir: Path, info: EncoderInfo, refs: list[WindowRef]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Vectors, labels and recording ids of ``refs``.

    Missing vectors are an error rather than a skip: silently dropping recordings would
    change the test split and make the run incomparable with the others.
    """
    if not refs:
        raise DataError("brak okien — uruchom `bird_recognizer prep cache`")
    features: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []
    missing: list[str] = []
    for recording_id, group in sorted(_group_refs(refs).items()):
        meta = _read_cache_meta(config, group[0].cache_dir)
        path = embeddings_dir(data_dir, info) / f"{recording_id}.npz"
        vectors = _read_vectors(path, _fingerprint(info, meta))
        if vectors is None:
            missing.append(recording_id)
            continue
        rows = [ref.window for ref in group]
        features.append(vectors[rows])
        labels.extend(int(ref.label) for ref in group)
        groups.extend([recording_id] * len(rows))
    if missing:
        raise DataError(
            f"brak aktualnych cech dla {len(missing)} nagrań (np. {', '.join(missing[:3])}) — "
            "uruchom `bird_recognizer embeddings build`"
        )
    return np.concatenate(features), np.asarray(labels, dtype=np.int64), groups


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
@dataclass
class EmbeddingHead:
    """Standardisation + logistic regression over all project classes."""

    model: Pipeline
    n_classes: int
    c: float

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """``(n, n_classes)``; a class absent from training always gets 0."""
        full = np.zeros((features.shape[0], self.n_classes), dtype=np.float64)
        full[:, self.model.classes_] = self.model.predict_proba(features)
        return full

    def save(self, path: Path) -> None:
        joblib.dump({"model": self.model, "n_classes": self.n_classes, "c": self.c}, path)

    @classmethod
    def load(cls, path: Path) -> EmbeddingHead:
        if not path.is_file():
            raise ModelError(f"brak {path}")
        return cls(**joblib.load(path))


def recording_truth(labels: np.ndarray, groups: list[str], order: list[str]) -> list[int]:
    by_recording = dict(zip(groups, labels.tolist(), strict=True))
    return [int(by_recording[recording]) for recording in order]


def fit_head(
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray, list[str]],
    settings: EmbeddingsConfig,
    *,
    n_classes: int,
) -> tuple[EmbeddingHead, list[dict[str, float]]]:
    """Fit one head per regularisation strength; keep the best **validation** macro-F1.

    The test split is never seen here. Ties go to the stronger regularisation.
    """
    x_train, y_train = train
    x_val, y_val, groups_val = val
    if len(np.unique(y_train)) < 2:
        raise ModelError("klasyfikator potrzebuje co najmniej 2 klas w trainie")
    scaler = StandardScaler().fit(x_train)
    scaled = scaler.transform(x_train)
    best: EmbeddingHead | None = None
    best_score = -1.0
    history: list[dict[str, float]] = []
    for c in np.geomspace(settings.c_min, settings.c_max, settings.c_steps):
        classifier = LogisticRegression(
            C=float(c), class_weight="balanced", max_iter=settings.max_iter
        ).fit(scaled, y_train)
        head = EmbeddingHead(
            Pipeline([("scaler", scaler), ("clf", classifier)]), n_classes, float(c)
        )
        order, scores = aggregate_by_group(head.probabilities(x_val), groups_val)
        score = macro_f1(
            recording_truth(y_val, groups_val, order),
            scores.argmax(axis=1),
            labels=list(range(n_classes)),
        )
        history.append({"c": float(c), "val_macro_f1": round(float(score), 6)})
        LOGGER.info("C=%g: val macro-F1=%.3f", c, score)
        if score > best_score:
            best, best_score = head, float(score)
    assert best is not None  # c_steps >= 1 is validated in config
    return best, history


# --------------------------------------------------------------------------- #
# Prediction for single files
# --------------------------------------------------------------------------- #
def predict_file(
    config: Config, encoder: Encoder, head: EmbeddingHead, path: Path
) -> np.ndarray:
    """Mean class probabilities over the kept windows of one audio file."""
    signal = load_audio(path, config.audio)
    plan = plan_windows(signal, config.audio, config.gating)
    windows = [window for _, window in iter_window_signals(signal, plan)]
    if not windows:
        raise DataError(f"{path.name}: brak okien po bramkowaniu ciszy")
    vectors = _encode_in_chunks(encoder, np.stack(windows))
    return head.probabilities(vectors).mean(axis=0)


# --------------------------------------------------------------------------- #
# Recordings the encoder cannot have seen
# --------------------------------------------------------------------------- #
def read_predictions(run_dir: Path) -> dict[str, tuple[str, str]]:
    """``recording id -> (truth, predicted)`` from ``eval_test/predictions.csv``."""
    path = Path(run_dir) / "eval_test" / "predictions.csv"
    if not path.is_file():
        raise DataError(
            f"brak {path} — uruchom `bird_recognizer eval --run {Path(run_dir).name}`"
        )
    with path.open(encoding="utf-8", newline="") as handle:
        return {
            row["recording_id"]: (row["truth"], row["predicted"])
            for row in csv.DictReader(handle)
        }


def _upload_date(entry: dict[str, Any] | None) -> date | None:
    try:
        return date.fromisoformat(str((entry or {}).get("uploaded") or "")[:10])
    except ValueError:
        return None


def _subsets(
    recordings: list[str], catalog: dict[str, dict[str, Any]], cutoff: date
) -> Iterator[tuple[str, list[str]]]:
    dates = {recording: _upload_date(catalog.get(recording)) for recording in recordings}
    yield "all", recordings
    yield "until_cutoff", [r for r in recordings if (d := dates[r]) and d <= cutoff]
    yield "after_cutoff", [r for r in recordings if (d := dates[r]) and d > cutoff]
    yield "unknown_date", [r for r in recordings if dates[r] is None]


def upload_cutoff_metrics(
    predictions: dict[str, tuple[str, str]],
    recordings: list[str],
    catalog: dict[str, dict[str, Any]],
    cutoff: date,
) -> dict[str, dict[str, Any]]:
    """Recording metrics split by whether the encoder may have trained on the recording.

    Macro-F1 averages over the species present in each subset, so it is comparable
    between runs on one subset, not between subsets.
    """
    result: dict[str, dict[str, Any]] = {}
    for name, subset in _subsets(recordings, catalog, cutoff):
        truth = [predictions[recording][0] for recording in subset]
        predicted = [predictions[recording][1] for recording in subset]
        species = sorted(set(truth))
        result[name] = {
            "n": len(subset),
            "n_species": len(species),
            "accuracy": round(accuracy(truth, predicted), 6) if subset else None,
            "macro_f1": (
                round(macro_f1(truth, predicted, labels=species), 6) if subset else None
            ),
        }
    return result
