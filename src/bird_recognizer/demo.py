"""Gradio demo: record or upload a recording, get top-3 species and the spectrogram (FR-13).

Runs on CPU, without network. The model is loaded from a training run exactly like
``eval`` does (run's own config and checkpoint). ``--smoke`` never starts the server:
it scores a synthetic tone and checks that the whole path returns a top-3, which is
enough to prove the demo wiring works without pretending the tone is a bird.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

from .data.audio import load_audio
from .data.spectrogram import mel_spectrogram
from .data.windows import iter_window_signals, plan_windows, valid_frames
from .errors import DataError
from .eval.evaluate import RunBundle, model_probs, species_names
from .eval.multilabel import top_windows_mean

LOGGER = logging.getLogger(__name__)

DISCLAIMER = (
    "**To wynik eksperymentalny.** Model rozpoznaje tylko gatunki ze swojej listy "
    "(liczba gatunków: {count}), uczony na nagraniach z xeno-canto (jeden kraj, mikrofony "
    "kierunkowe). Nie służy do identyfikacji gatunków chronionych ani do decyzji terenowych."
)


def ranking(bundle: RunBundle, probabilities: np.ndarray, top: int = 3) -> list[tuple[str, float]]:
    names = species_names(bundle.config)
    scored = [
        (names[index], float(probabilities[index])) for index in range(len(probabilities))
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top]


def score_file(
    bundle: RunBundle, path: Path
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Window probabilities, kept-window starts and the raw signal of one audio file."""
    signal = load_audio(Path(path), bundle.config.audio)
    plan = plan_windows(signal, bundle.config.audio, bundle.config.gating)
    frames: list[np.ndarray] = []
    lengths: list[int] = []
    starts: list[float] = []
    for index, window in iter_window_signals(signal, plan, only_kept=True):
        frames.append(
            mel_spectrogram(window, bundle.config.audio.sample_rate, bundle.config.spectrogram)
        )
        lengths.append(valid_frames(plan.lengths[index], bundle.config.spectrogram.hop_length))
        starts.append(round(plan.starts[index] / bundle.config.audio.sample_rate, 3))
    if not frames:
        raise DataError("nagranie nie ma okien, które przeszły bramkowanie ciszy")
    probabilities = model_probs(
        bundle.model,
        np.stack(frames).astype(np.float32),
        lengths,
        bundle.device,
        activation=bundle.activation,
    )
    return probabilities, starts, signal


def predict_file(
    bundle: RunBundle, path: Path
) -> tuple[list[tuple[str, float]], list[float], np.ndarray]:
    """Score one audio file; returns top-3, kept-window starts and the raw signal."""
    probabilities, starts, signal = score_file(bundle, path)
    return ranking(bundle, probabilities.mean(axis=0)), starts, signal


def detected_species(
    bundle: RunBundle, probabilities: np.ndarray
) -> list[tuple[str, float, float]]:
    """``(species, score, threshold)`` of every species above its own threshold."""
    names = species_names(bundle.config)
    scores = top_windows_mean(probabilities, bundle.config.multilabel.top_windows)
    found = [
        (names[index], float(score), bundle.thresholds[index])
        for index, score in enumerate(scores)
        if score >= bundle.thresholds[index]
    ]
    return sorted(found, key=lambda item: item[1], reverse=True)


def detection_text(bundle: RunBundle, found: list[tuple[str, float, float]]) -> str:
    if not found:
        return (
            f"**Nie wykryto żadnego z gatunków, które zna model "
            f"(liczba gatunków: {len(bundle.config.species)}).**"
        )
    listed = ", ".join(
        f"{name} {score:.0%} (próg {threshold:.0%})" for name, score, threshold in found
    )
    return f"**Wykryte gatunki ({len(found)}):** {listed}"


def render_spectrogram(bundle: RunBundle, signal: np.ndarray, starts: list[float]):
    """Matplotlib figure of the log-mel map with kept windows marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mel = mel_spectrogram(signal, bundle.config.audio.sample_rate, bundle.config.spectrogram)
    frames_per_second = (
        bundle.config.audio.sample_rate / bundle.config.spectrogram.hop_length
    )
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.imshow(mel, origin="lower", aspect="auto", cmap="magma")
    for start in starts:
        axis.axvline(
            start * frames_per_second,
            color="cyan",
            linewidth=0.8,
            alpha=0.9,
        )
    axis.set_xlabel("czas [s]")
    axis.set_ylabel("pasmo mel")
    axis.set_title("log-mel; pionowe linie = zachowane okna")
    figure.tight_layout()
    return figure


def model_card(bundle: RunBundle) -> str:
    options = ", ".join(f"{key}={value}" for key, value in bundle.options.items()) or "—"
    metrics_file = bundle.directory / "metrics.json"
    parameters = ""
    if metrics_file.is_file():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        if metrics.get("parameters"):
            parameters = f", {int(metrics['parameters'])} parametrów"
    return (
        f"**Model:** `{bundle.model_name}` ({options}){parameters} · run `{bundle.run_id}` "
        f"· seed {bundle.config.seed} · okno {bundle.config.audio.window_s:g} s "
        f"· urządzenie {bundle.device}\n\n{DISCLAIMER.format(count=len(bundle.config.species))}"
    )


def model_label(bundle: RunBundle) -> str:
    """Human label for the model selector: name, window and test score."""
    name = bundle.model_name.upper()
    if bundle.model_name == "crnn":
        name = f"CRNN-{str(bundle.options.get('rnn', 'gru')).upper()}"
    if bundle.task == "multilabel":
        return (
            f"{name}, okno {bundle.config.audio.window_s:g} s — kilka gatunków naraz "
            f"(liczba gatunków: {len(bundle.config.species)})"
        )
    score = ""
    metrics_file = bundle.directory / "metrics.json"
    if metrics_file.is_file():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        value = (metrics.get("test") or {}).get("recording_macro_f1")
        if value is not None:
            score = f" — test macro-F1 {value:.3f}".replace(".", ",")
    return f"{name}, okno {bundle.config.audio.window_s:g} s{score}"


def predict_for_ui(bundle: RunBundle, path: str | None):
    """Gradio callback: never raises — returns a readable message instead."""
    if not path:
        return {}, None, "Wgraj plik audio (wav, mp3, ogg, flac, m4a)."
    summary = ""
    try:
        if bundle.task == "multilabel":
            probabilities, starts, signal = score_file(bundle, Path(path))
            found = detected_species(bundle, probabilities)
            top = [(name, score) for name, score, _threshold in found]
            summary = detection_text(bundle, found) + "\n\n"
        else:
            top, starts, signal = predict_file(bundle, Path(path))
    except (DataError, OSError) as exc:
        return {}, None, f"**BŁĄD:** {exc}"
    figure = render_spectrogram(bundle, signal, starts)
    return {name: probability for name, probability in top}, figure, summary + model_card(bundle)


def build_app(bundles: dict[str, RunBundle]):
    """Build (but do not launch) the Gradio Blocks app for one or more models."""
    # Gradio pings analytics endpoints on launch; the demo must stay offline (FR-13).
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    names = list(bundles)
    first = bundles[names[0]]

    def run(path: str | None, name: str):
        bundle = bundles.get(name, first)
        species, figure, message = predict_for_ui(bundle, path)
        if bundle.task != "multilabel":
            return gr.Label(species, num_top_classes=3, label="Top-3 gatunki"), figure, message
        # Every detected species is shown, not only the best three.
        shown = gr.Label(
            species, num_top_classes=len(bundle.config.species), label="Wykryte gatunki"
        )
        return shown, figure, message

    with gr.Blocks(title="bird_recognizer") as app:
        gr.Markdown(
            "# bird_recognizer — demo\n"
            "Nagraj ptaka mikrofonem albo wgraj plik; model zwraca top-3 gatunki "
            "i spektrogram z oknami. Wybierz model, żeby porównać CNN z CRNN."
        )
        model_choice = gr.Radio(choices=names, value=names[0], label="Model")
        audio = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Nagraj lub wybierz nagranie (wav / mp3 / ogg / flac / m4a)",
        )
        with gr.Row():
            label = gr.Label(num_top_classes=3, label="Top-3 gatunki")
            plot = gr.Plot(label="Spektrogram")
        info = gr.Markdown(model_card(first))
        audio.change(fn=run, inputs=[audio, model_choice], outputs=[label, plot, info])
        model_choice.change(
            fn=lambda name: model_card(bundles.get(name, first)),
            inputs=model_choice,
            outputs=info,
        )
    return app


def launch(bundles: dict[str, RunBundle], *, port: int = 7860) -> None:
    app = build_app(bundles)
    app.launch(server_port=port, show_error=True)


def _synthetic_wav(path: Path) -> Path:
    """Deterministic 6 s tone; only for ``--smoke``, never presented as a bird."""
    import soundfile as sf

    sample_rate = 32000
    timeline = np.arange(int(6.0 * sample_rate), dtype=np.float64) / sample_rate
    signal = (0.3 * np.sin(2.0 * np.pi * 1000.0 * timeline)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, signal, sample_rate)
    return path


def smoke_check(bundle: RunBundle) -> int:
    """Score a synthetic tone and print its top-3; proves the demo path works."""
    target = Path(bundle.config.paths.data_dir) / ".demo_smoke.wav"
    try:
        path = _synthetic_wav(target)
        probabilities, starts, _signal = score_file(bundle, path)
    finally:
        target.unlink(missing_ok=True)
    print(f"Demo smoke (run {bundle.run_id}, device={bundle.device}):")
    print(f"  plik syntetyczny: 6 s ton 1000 Hz, okien: {len(starts)}")
    if bundle.task == "multilabel":
        print("  " + detection_text(bundle, detected_species(bundle, probabilities)))
    else:
        for name, probability in ranking(bundle, probabilities.mean(axis=0)):
            print(f"  {name}: {probability:.3f}")
    print("  UWAGA: to nie jest wynik badania — test okablowania demo.")
    return 0
