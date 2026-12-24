"""Audio loading and conditioning (SPEC FR-4, §10.1).

Decoding uses ``soundfile`` (libsndfile reads wav/flac/ogg **and mp3**); AAC containers
such as phone ``.m4a`` files, which libsndfile cannot read, go through ffmpeg. Resampling
uses ``torchaudio.functional.resample``. The high-pass filter removes wind rumble
below 100 Hz with a Butterworth filter applied forward-backward (zero phase).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as torchaudio_functional
from scipy.signal import butter, filtfilt

from ..config import AudioConfig
from ..errors import DataError

LOGGER = logging.getLogger(__name__)

#: Formats libsndfile cannot decode; ffmpeg handles them instead.
FFMPEG_SUFFIXES = (".m4a", ".aac", ".wma")
FFMPEG_SAMPLE_RATE = 48000
FFMPEG_TIMEOUT_S = 300


def _read_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Decode a local file to mono float32 with ffmpeg."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise DataError(
            f"nie mogę odczytać audio {path.name}: format {path.suffix} wymaga ffmpeg w PATH "
            "(albo przekonwertuj plik do wav/mp3)"
        )
    command = [
        executable, "-nostdin", "-v", "error",
        "-protocol_whitelist", "file",
        "-i", str(path.resolve()),
        "-vn", "-ac", "1", "-ar", str(FFMPEG_SAMPLE_RATE),
        "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    try:
        completed = subprocess.run(
            command, capture_output=True, check=True, timeout=FFMPEG_TIMEOUT_S
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", errors="replace").strip()
        raise DataError(f"nie mogę odczytać audio {path.name}: {detail}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DataError(f"nie mogę odczytać audio {path.name}: {exc}") from exc
    signal = np.frombuffer(completed.stdout, dtype="<f4").astype(np.float32)
    if signal.size == 0:
        raise DataError(f"pusty plik audio: {path.name}")
    return signal, FFMPEG_SAMPLE_RATE


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Decode a file to ``(mono float32, sample_rate)``; raise :class:`DataError`."""
    if path.suffix.lower() in FFMPEG_SUFFIXES:
        return _read_with_ffmpeg(path)
    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except (RuntimeError, OSError) as exc:
        raise DataError(f"nie mogę odczytać audio {path.name}: {exc}") from exc
    if data.size == 0:
        raise DataError(f"pusty plik audio: {path.name}")
    mono = data.mean(axis=1).astype(np.float32, copy=False)
    return mono, int(sample_rate)


def resample(signal: np.ndarray, sample_rate: int, target_rate: int) -> np.ndarray:
    """Resample to ``target_rate`` with torchaudio's polyphase filter."""
    if sample_rate == target_rate:
        return np.ascontiguousarray(signal, dtype=np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(signal, dtype=np.float32))
    resampled = torchaudio_functional.resample(tensor, sample_rate, target_rate)
    return resampled.numpy().astype(np.float32, copy=False)


def highpass(
    signal: np.ndarray,
    sample_rate: int,
    cutoff_hz: float,
    order: int,
) -> np.ndarray:
    """Zero-phase Butterworth high-pass; returns the signal unchanged if too short."""
    if cutoff_hz <= 0:
        return np.ascontiguousarray(signal, dtype=np.float32)
    nyquist = sample_rate / 2.0
    if not 0 < cutoff_hz < nyquist:
        raise DataError(
            f"highpass_hz={cutoff_hz} musi być w zakresie (0, {nyquist}) Hz"
        )
    numerator, denominator = butter(order, cutoff_hz / nyquist, btype="high")
    padlen = 3 * (max(len(numerator), len(denominator)) - 1)
    if signal.size <= padlen:
        LOGGER.debug("Sygnał za krótki na filtr (%s <= %s) — pomijam HPF", signal.size, padlen)
        return np.ascontiguousarray(signal, dtype=np.float32)
    filtered = filtfilt(numerator, denominator, signal)
    return np.ascontiguousarray(filtered, dtype=np.float32)


def load_audio(path: Path, audio: AudioConfig) -> np.ndarray:
    """Read, mix to mono, resample to the configured rate and high-pass filter."""
    signal, sample_rate = read_audio(path)
    signal = resample(signal, sample_rate, audio.sample_rate)
    signal = highpass(
        signal,
        sample_rate=audio.sample_rate,
        cutoff_hz=audio.highpass_hz,
        order=audio.highpass_order,
    )
    LOGGER.debug(
        "%s: %.1f s @ %s Hz -> %.1f s @ %s Hz",
        path.name,
        signal.size / audio.sample_rate,
        sample_rate,
        signal.size / audio.sample_rate,
        audio.sample_rate,
    )
    return signal
