"""Repeat the experiment matrix over several seeds and summarise it (SPEC §11.1).

One seed cannot separate a real effect from training noise, and a model picked by its
test score makes that score optimistic. This module therefore plans every unique
configuration once per seed, recognises runs that are already finished, ranks
configurations by the mean **validation** score and reports the test score only as the
outcome of that choice. Training itself lives in the CLI; nothing here touches a model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from .ablation import GROUPS, Variant, config_for_variant
from .config import Config, TrainingConfig
from .data.splits import SPLIT_NAMES
from .errors import DataError
from .train.runner import config_to_dict

DEFAULT_SEEDS = (42, 43, 44)
MODEL_FILES = ("best.pt", "model.joblib")


@dataclass(frozen=True)
class StudyConfig:
    """One unique configuration; ``members`` lists the groups that use it."""

    variant: Variant
    members: tuple[str, ...]

    @property
    def label(self) -> str:
        return variant_label(self.variant)


def variant_label(variant: Variant) -> str:
    parts = [variant.architecture(), f"okno {variant.window_s:g} s", f"aug {variant.aug}"]
    if variant.train_recordists is not None:
        parts.append(f"max {variant.train_recordists} nagrywających")
    return ", ".join(parts)


def unique_configs(groups: Sequence[str]) -> list[StudyConfig]:
    """Merge variants shared by several groups, so each one is trained once per seed."""
    unknown = [group for group in groups if group not in GROUPS]
    if unknown:
        raise DataError(f"nieznane grupy {unknown}; dostępne: {sorted(GROUPS)}")
    merged: dict[str, StudyConfig] = {}
    for group in dict.fromkeys(groups):
        for variant in GROUPS[group]:
            label = variant_label(variant)
            known = merged.get(label)
            members = (*(known.members if known else ()), variant.tag(group))
            merged[label] = StudyConfig(known.variant if known else variant, members)
    return list(merged.values())


def study_key(
    config: Config,
    variant: Variant,
    *,
    training: TrainingConfig,
    split_version: str,
    limit_per_species: int | None,
) -> str:
    """Fingerprint of everything that determines a run's numbers, except the code version."""
    settings = config_to_dict(replace(config_for_variant(config, variant), training=training))
    for irrelevant in ("paths", "api", "config_path"):
        settings.pop(irrelevant)
    if variant.model == "mfcc":
        settings.pop("training")
    payload = {
        "settings": settings,
        "model": variant.model,
        "options": variant.options,
        "train_recordists": variant.train_recordists,
        "split_version": split_version,
        "limit_per_species": limit_per_species,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def finished_runs(runs_dir: Path) -> dict[str, Path]:
    """Completed study runs by key; ``metrics.json`` is written last, after the model."""
    found: dict[str, Path] = {}
    if not Path(runs_dir).is_dir():
        return found
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        try:
            key = json.loads(path.read_text(encoding="utf-8")).get("study_key")
        except (OSError, json.JSONDecodeError):
            continue
        if key and any((path.parent / name).is_file() for name in MODEL_FILES):
            found[str(key)] = path.parent
    return found


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SeedResult:
    """Recording-level numbers of one finished run."""

    seed: int
    run_id: str
    device: str
    val_f1: float
    test_f1: float
    test_top1: float
    test_top3: float | None
    n_val: int
    n_test: int
    species_f1: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ConfigSummary:
    config: StudyConfig
    results: tuple[SeedResult, ...]

    def values(self, name: str) -> list[float]:
        return [value for item in self.results if (value := getattr(item, name)) is not None]

    @property
    def mean_val(self) -> float:
        return statistics.fmean(self.values("val_f1"))


def read_result(run_dir: Path, seed: int) -> SeedResult:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    val, test = metrics["val"], metrics["test"]
    if not test:
        raise DataError(f"{run_dir.name}: run nie ma wyników na zbiorze testowym")
    with (run_dir / "eval_test" / "per_class.csv").open(encoding="utf-8", newline="") as handle:
        species_f1 = {row["species"]: float(row["f1"]) for row in csv.DictReader(handle)}
    return SeedResult(
        seed=seed,
        run_id=run_dir.name,
        device=str(metrics.get("device", "?")),
        val_f1=val["recording_macro_f1"],
        test_f1=test["recording_macro_f1"],
        test_top1=test["recording_top1"],
        test_top3=test["recording_top3"],
        n_val=val["recording_n"],
        n_test=test["recording_n"],
        species_f1=species_f1,
    )


def ranked(summaries: Sequence[ConfigSummary], seeds: Sequence[int]) -> list[ConfigSummary]:
    """Configurations with every seed finished, best mean validation score first."""
    complete = [item for item in summaries if len(item.results) == len(seeds)]
    return sorted(complete, key=lambda item: item.mean_val, reverse=True)


def _num(value: float | None, digits: int = 3, *, sign: bool = False) -> str:
    if value is None:
        return "n/d"
    return f"{value:{'+' if sign else ''}.{digits}f}".replace(".", ",")


def mean_sd(values: Sequence[float], *, sign: bool = False) -> str:
    if not values:
        return "n/d"
    mean = _num(statistics.fmean(values), sign=sign)
    return f"{mean} ± {_num(statistics.stdev(values))}" if len(values) > 1 else mean


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join([*lines, *("| " + " | ".join(row) + " |" for row in rows)])


def _selection_section(order: Sequence[ConfigSummary]) -> str:
    if not order:
        return "_(żadna konfiguracja nie ma jeszcze kompletu seedów — wybór niemożliwy)_"
    best = order[0]
    lines = [
        f"Najwyższa średnia walidacja: **{best.config.label}** "
        f"(val {mean_sd(best.values('val_f1'))}). Wynik testowy tej konfiguracji: "
        f"**{mean_sd(best.values('test_f1'))}**.",
        "Zbiór testowy nie bierze udziału w wyborze. Wyższy wynik testowy innej konfiguracji "
        "nie zmienia wyboru, bo wybieranie według testu zawyża raportowany wynik.",
    ]
    if len(order) > 1:
        gap = best.mean_val - order[1].mean_val
        lines.append(
            f"Przewaga nad drugą konfiguracją ({order[1].config.label}) na walidacji: {_num(gap)}."
        )
    return "\n\n".join(lines)


def _comparison_section(
    summaries: Sequence[ConfigSummary], groups: Sequence[str], seeds: Sequence[int]
) -> str:
    by_label = {item.config.label: item for item in summaries}
    rows: list[list[str]] = []
    for group in groups:
        reference = by_label.get(variant_label(GROUPS[group][0]))
        for variant in GROUPS[group][1:]:
            other = by_label.get(variant_label(variant))
            if reference is None or other is None:
                continue
            base = {item.seed: item.test_f1 for item in reference.results}
            deltas = {
                item.seed: item.test_f1 - base[item.seed]
                for item in other.results
                if item.seed in base
            }
            if not deltas:
                continue
            values = list(deltas.values())
            rows.append(
                [
                    f"`{group}`",
                    f"{variant.label} − {GROUPS[group][0].label}",
                    mean_sd(values, sign=True),
                    *(_num(deltas.get(seed), sign=True) for seed in seeds),
                    f"{sum(value > 0 for value in values)}/{len(values)}",
                ]
            )
    if not rows:
        return "_(brak par do porównania)_"
    header = ["grupa", "różnica", "Δ test macro-F1", *(f"seed {seed}" for seed in seeds)]
    return _table([*header, "Δ > 0"], rows)


def render_study(
    summaries: Sequence[ConfigSummary],
    *,
    groups: Sequence[str],
    seeds: Sequence[int],
    split_version: str,
    split_counts: dict[str, dict[str, int]],
    epochs: int,
    species: Sequence[str],
    failures: Sequence[str] = (),
    smoke: bool = False,
) -> str:
    """Markdown summary; every number comes from run directories."""
    done = [item for item in summaries if item.results]
    if not done:
        raise DataError("brak ukończonych runów do podsumowania")
    order = ranked(done, seeds)
    shown = [*order, *(item for item in done if item not in order)]
    results = [result for item in done for result in item.results]
    test_sizes = sorted({result.n_test for result in results})
    val_sizes = sorted({result.n_val for result in results})

    conditions = [
        f"- Seedy: {', '.join(str(seed) for seed in seeds)}; budżet {epochs} epok "
        "(nie dotyczy MFCC); urządzenie: "
        + ", ".join(sorted({result.device for result in results}))
        + ".",
        f"- Podział `{split_version}`: "
        + ", ".join(
            f"{name} {counts.get('recordings', '?')} nagrań / {counts.get('groups', '?')} "
            "nagrywających"
            for name in SPLIT_NAMES
            if (counts := split_counts.get(name))
        )
        + ".",
        f"- Nagrania ocenione: val {'/'.join(map(str, val_sizes))}, "
        f"test {'/'.join(map(str, test_sizes))}.",
    ]
    if len(val_sizes) > 1 or len(test_sizes) > 1:
        conditions.append(
            "- **Uwaga:** liczba ocenionych nagrań różni się między konfiguracjami "
            "(bramka ciszy zależy od długości okna albo brakuje plików audio)."
        )
    if smoke:
        conditions.insert(0, "- **Przebieg techniczny (`--smoke`) — to nie są wyniki badania.**")
    conditions.extend(f"- **Nieudany run:** {failure}" for failure in failures)

    main_rows = [
        [
            item.config.label,
            f"{len(item.results)}/{len(seeds)}",
            mean_sd(item.values("val_f1")),
            mean_sd(item.values("test_f1")),
            f"{_num(min(item.values('test_f1')))}–{_num(max(item.values('test_f1')))}",
            mean_sd(item.values("test_top1")),
            mean_sd(item.values("test_top3")),
        ]
        for item in shown
    ]
    species_rows = [
        [
            name,
            *(
                mean_sd([r.species_f1[name] for r in item.results if name in r.species_f1])
                for item in shown
            ),
        ]
        for name in species
    ]
    run_rows = [
        [f"`{r.run_id}`", item.config.label, str(r.seed), _num(r.val_f1), _num(r.test_f1)]
        for item in shown
        for r in item.results
    ]
    return "\n\n".join(
        [
            "# Eksperymenty na kilku seedach",
            "> **Plik generowany przez `bird_recognizer study` — nie edytuj tabel ręcznie.** "
            "Sekcję „Wnioski” uzupełnia człowiek.",
            "## 1. Warunki\n\n" + "\n".join(conditions),
            "## 2. Wybór modelu\n\n" + _selection_section(order),
            "## 3. Wszystkie konfiguracje\n\nKolejność według średniej walidacji. "
            "`±` to odchylenie standardowe między seedami.\n\n"
            + _table(
                [
                    "konfiguracja",
                    "seedy",
                    "val macro-F1",
                    "test macro-F1",
                    "test min–max",
                    "test top-1",
                    "test top-3",
                ],
                main_rows,
            ),
            "## 4. Porównania w grupach\n\nRóżnice liczone parami dla tego samego seeda.\n\n"
            + _comparison_section(done, groups, seeds),
            "## 5. F1 per gatunek (test)\n\n"
            + _table(["gatunek", *(item.config.label for item in shown)], species_rows),
            "## 6. Runy\n\n"
            + _table(["run", "konfiguracja", "seed", "val", "test"], run_rows),
            "## 7. Jak czytać\n\n"
            "Rozrzut między seedami mierzy tylko losowość treningu. Nie obejmuje niepewności "
            "wynikającej z małego zbioru testowego, więc zgodny znak na wszystkich seedach nie "
            "jest testem istotności. Gatunki z kilkoma nagraniami testowymi mocno wahają macro-F1.",
            "## 8. Wnioski\n\n_(uzupełnia człowiek — SPEC §11.3; agent nie wymyśla wniosków)_",
        ]
    ) + "\n"


def write_study(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path
