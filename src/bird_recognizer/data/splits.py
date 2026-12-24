"""Leak-proof train/val/test split (SPEC FR-3, §7.2, §15.7).

The split groups *whole recordings* and keeps every recordist (`rec`) in exactly
one split. It also checks file hashes, because xeno-canto sometimes hosts the same
file twice under different catalogue numbers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..errors import DataError
from ..xc.catalog import catalog_path, load_catalog

LOGGER = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "val", "test")
SPLITS_FILENAME = "splits.json"
MIN_TEST_PER_SPECIES = 3
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
#: ``widen_train`` never lowers a species below this many validation recordings.
MIN_VAL_PER_SPECIES = 5
DEFAULT_STRATEGY = {"by": "recording", "group": "recordist", "stratify": "species"}


def splits_path(data_dir: Path) -> Path:
    return data_dir / SPLITS_FILENAME


def group_key(entry: dict[str, Any]) -> str:
    """Recordist is the grouping key; fall back to the recording id."""
    recordist = str(entry.get("rec") or "").strip()
    return recordist if recordist else f"id:{entry['id']}"


# --------------------------------------------------------------------------- #
# Plan model
# --------------------------------------------------------------------------- #
@dataclass
class SplitPlan:
    """Result of split construction, serialisable to ``splits.json``."""

    splits: dict[str, list[str]]
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    seed: int = 42
    created_at: str = ""
    version: int = 1
    strategy: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_STRATEGY))

    @property
    def split_version(self) -> str:
        """Identity of the assignment itself; runs are comparable only when it matches."""
        content = json.dumps(
            {name: sorted(self.splits.get(name, [])) for name in SPLIT_NAMES}, sort_keys=True
        )
        return f"v{self.version}-{hashlib.sha256(content.encode('utf-8')).hexdigest()[:8]}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "seed": self.seed,
            "created_at": self.created_at or _now(),
            "strategy": dict(self.strategy),
            "splits": {name: list(self.splits.get(name, [])) for name in SPLIT_NAMES},
            "counts": self.counts,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SplitPlan:
        splits = payload.get("splits")
        if not isinstance(splits, dict):
            raise DataError("splits.json: brak sekcji 'splits'")
        return cls(
            splits={name: [str(x) for x in splits.get(name, [])] for name in SPLIT_NAMES},
            counts=payload.get("counts") or {},
            warnings=list(payload.get("warnings") or []),
            seed=int(payload.get("seed", 42)),
            created_at=str(payload.get("created_at", "")),
            version=int(payload.get("version", 1)),
            strategy=dict(payload.get("strategy") or DEFAULT_STRATEGY),
        )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def save_splits(path: Path, plan: SplitPlan) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(
        json.dumps(plan.as_dict(), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_splits(path: Path) -> SplitPlan:
    if not path.exists():
        raise DataError(f"Brak pliku {path}. Uruchom `bird_recognizer data split`.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"{path}: niepoprawny JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataError(f"{path}: oczekiwano obiektu JSON")
    return SplitPlan.from_dict(payload)


# --------------------------------------------------------------------------- #
# Split construction
# --------------------------------------------------------------------------- #
def _group_sizes(entries: list[dict[str, Any]]) -> dict[str, int]:
    sizes: dict[str, int] = defaultdict(int)
    for entry in entries:
        sizes[group_key(entry)] += 1
    return dict(sizes)


def _group_species(entries: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    species: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for entry in entries:
        species[group_key(entry)][str(entry.get("species_pl", ""))] += 1
    return {key: dict(value) for key, value in species.items()}


def _split_species_counts(
    split_of: dict[str, str],
    group_species: dict[str, dict[str, int]],
    split: str,
) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for group, assigned in split_of.items():
        if assigned == split:
            for species, number in group_species[group].items():
                counts[species] += number
    return dict(counts)


def _can_move(
    group: str,
    split_of: dict[str, str],
    group_species: dict[str, dict[str, int]],
) -> bool:
    """Refuse a move that would empty the source split of any species."""
    source = split_of[group]
    source_counts = _split_species_counts(split_of, group_species, source)
    for species, number in group_species[group].items():
        if source_counts.get(species, 0) - number < 1:
            return False
    return True


def make_split(
    entries: list[dict[str, Any]],
    *,
    seed: int = 42,
    min_test_per_species: int = MIN_TEST_PER_SPECIES,
) -> SplitPlan:
    """Assign whole recordist groups to train/val/test, then repair coverage."""
    usable = [entry for entry in entries if not entry.get("redacted")]
    if not usable:
        raise DataError("Katalog nie zawiera nagrań nadających się do podziału")

    group_sizes = _group_sizes(usable)
    group_species = _group_species(usable)
    all_species = sorted({str(entry.get("species_pl", "")) for entry in usable})
    total = len(usable)

    rng = random.Random(seed)
    targets = {
        "train": total * TRAIN_RATIO,
        "val": total * VAL_RATIO,
        "test": total * (1.0 - TRAIN_RATIO - VAL_RATIO),
    }

    def _shuffled(groups: list[str]) -> list[str]:
        return sorted(groups, key=lambda group: (group_sizes[group], rng.random()))

    # Fill val/test from the *small* groups first: it maximises how many different
    # recordists land in the evaluation splits (xeno-canto has recordists with
    # hundreds of files, and a one-recordist test set would measure one session).
    # Both evaluation splits are filled together so neither is left with a handful
    # of huge groups; leftovers go to train, which needs the most minutes anyway.
    split_of: dict[str, str] = {}
    budgets = {name: targets[name] for name in ("val", "test")}
    remaining: list[str] = []
    for group in _shuffled(list(group_sizes)):
        size = group_sizes[group]
        candidates = [name for name in ("val", "test") if budgets[name] >= size]
        if not candidates:
            remaining.append(group)
            continue
        chosen = max(candidates, key=lambda name: budgets[name])
        split_of[group] = chosen
        budgets[chosen] -= size
    for group in remaining:
        split_of[group] = "train"

    # Repair: every species needs >=1 recording in val and >=min in test, while
    # train must keep >=1 recording of every species it had.
    required = {"val": 1, "test": max(1, min_test_per_species)}
    for _ in range(len(group_sizes) + 1):
        moved = False
        for split in ("test", "val"):
            counts = _split_species_counts(split_of, group_species, split)
            for species in all_species:
                if counts.get(species, 0) >= required[split]:
                    continue
                donors = [
                    group
                    for group, assigned_to in split_of.items()
                    if assigned_to == "train" and species in group_species[group]
                ]
                donors.sort(key=lambda group: (group_sizes[group], group))
                for donor in donors:
                    if not _can_move(donor, split_of, group_species):
                        continue
                    split_of[donor] = split
                    moved = True
                    counts = _split_species_counts(split_of, group_species, split)
                    break
        if not moved:
            break

    splits = {
        name: sorted(
            entry["id"] for entry in usable if split_of[group_key(entry)] == name
        )
        for name in SPLIT_NAMES
    }

    warnings: list[str] = []
    test_counts = _split_species_counts(split_of, group_species, "test")
    val_counts = _split_species_counts(split_of, group_species, "val")
    train_counts = _split_species_counts(split_of, group_species, "train")
    for species in all_species:
        if train_counts.get(species, 0) == 0:
            warnings.append(f"{species}: brak nagrań w train")
        if val_counts.get(species, 0) < 1:
            warnings.append(f"{species}: brak nagrań w val")
        if test_counts.get(species, 0) < min_test_per_species:
            warnings.append(
                f"{species}: test ma {test_counts.get(species, 0)} "
                f"< {min_test_per_species} nagrań"
            )
    for warning in warnings:
        LOGGER.warning(warning)

    counts: dict[str, dict[str, int]] = {}
    for name in SPLIT_NAMES:
        ids = set(splits[name])
        species_in_split = {
            str(entry.get("species_pl", "")) for entry in usable if entry["id"] in ids
        }
        groups_in_split = {group_key(entry) for entry in usable if entry["id"] in ids}
        counts[name] = {
            "recordings": len(ids),
            "species": len(species_in_split),
            "groups": len(groups_in_split),
        }

    plan = SplitPlan(
        splits=splits,
        counts=counts,
        warnings=warnings,
        seed=seed,
        created_at=_now(),
    )
    LOGGER.info(
        "Podział: train=%s, val=%s, test=%s (seed=%s)",
        counts["train"]["recordings"],
        counts["val"]["recordings"],
        counts["test"]["recordings"],
        seed,
    )
    return plan


def make_and_save(
    data_dir: Path,
    *,
    seed: int = 42,
    force: bool = False,
    min_test_per_species: int = MIN_TEST_PER_SPECIES,
) -> SplitPlan:
    """Build the split from ``catalog.jsonl``; keep an existing one without ``force``."""
    path = splits_path(data_dir)
    if path.exists() and not force:
        plan = load_splits(path)
        LOGGER.warning(
            "%s już istnieje (seed=%s) — zachowuję. Użyj --force, by przeliczyć.",
            path,
            plan.seed,
        )
        return plan
    entries = load_catalog(catalog_path(data_dir))
    if not entries:
        raise DataError(
            f"Brak katalogu w {data_dir}. Najpierw uruchom `bird_recognizer data catalog`."
        )
    plan = make_split(entries, seed=seed, min_test_per_species=min_test_per_species)
    save_splits(path, plan)
    LOGGER.info("Zapisano %s", path)
    return plan


# --------------------------------------------------------------------------- #
# More recordists in train, same test set
# --------------------------------------------------------------------------- #
def _linked_groups(entries: list[dict[str, Any]]) -> list[list[str]]:
    """Recordists that share an identical audio file must always move together."""
    parent = {group_key(entry): group_key(entry) for entry in entries}

    def root(group: str) -> str:
        while parent[group] != group:
            group = parent[group]
        return group

    owner_of_file: dict[str, str] = {}
    for entry in entries:
        digest = str(entry.get("sha256_audio") or "")
        if digest:
            group = root(group_key(entry))
            parent[root(owner_of_file.setdefault(digest, group))] = group
    units: dict[str, list[str]] = defaultdict(list)
    for group in sorted(parent):
        units[root(group)].append(group)
    return list(units.values())


def widen_train(
    entries: list[dict[str, Any]],
    plan: SplitPlan,
    *,
    min_val_per_species: int = MIN_VAL_PER_SPECIES,
) -> SplitPlan:
    """Move about half of the validation recordists to train; test stays untouched.

    ``make_split`` fills val/test with small recordists first, so train ends up with a
    few prolific ones. Validation recordists are paired by size and one of each pair
    moves, which keeps large and small recordists on both sides.
    """
    if plan.version != 1:
        raise DataError(
            f"podział {plan.split_version} jest już poszerzony — drugi raz oddałby do train "
            "kolejną część walidacji"
        )
    problems = check_leakage(entries, plan)
    if problems:
        raise DataError(f"podział wyjściowy ma błędy, np.: {problems[0]}")

    catalog = {str(entry["id"]): entry for entry in entries}
    val_entries = [catalog[recording_id] for recording_id in plan.splits["val"]]
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in val_entries:
        by_group[group_key(entry)].append(entry)

    def species_of(unit: list[str]) -> Counter[str]:
        return Counter(
            str(entry.get("species_pl", "")) for group in unit for entry in by_group[group]
        )

    left = Counter(str(entry.get("species_pl", "")) for entry in val_entries)
    rng = random.Random(plan.seed)
    units = sorted(
        _linked_groups(val_entries),
        key=lambda unit: (-sum(len(by_group[group]) for group in unit), unit),
    )
    moved: set[str] = set()
    for start in range(0, len(units) - 1, 2):
        pair = units[start : start + 2]
        rng.shuffle(pair)
        for unit in pair:
            species = species_of(unit)
            if all(left[name] - n >= min_val_per_species for name, n in species.items()):
                left -= species
                moved.update(unit)
                break
    if not moved:
        raise DataError(
            "walidacja jest za mała, żeby oddać nagrywających do train "
            f"(minimum {min_val_per_species} nagrań na gatunek w val)"
        )

    moved_ids = {str(entry["id"]) for group in moved for entry in by_group[group]}
    splits = {
        "train": sorted([*plan.splits["train"], *moved_ids]),
        "val": sorted(set(plan.splits["val"]) - moved_ids),
        "test": list(plan.splits["test"]),
    }
    counts = {
        name: {
            "recordings": len(ids),
            "species": len({str(catalog[item].get("species_pl", "")) for item in ids}),
            "groups": len({group_key(catalog[item]) for item in ids}),
        }
        for name, ids in splits.items()
    }
    widened = SplitPlan(
        splits=splits,
        counts=counts,
        warnings=list(plan.warnings),
        seed=plan.seed,
        created_at=_now(),
        version=2,
        strategy={
            **plan.strategy,
            "widened_from": plan.split_version,
            "moved_val_to_train": {"groups": len(moved), "recordings": len(moved_ids)},
        },
    )
    problems = check_leakage(entries, widened)
    if problems:
        raise DataError(f"poszerzony podział przecieka: {problems[0]}")
    return widened


def widen_and_save(data_dir: Path) -> tuple[SplitPlan, SplitPlan, Path]:
    """Replace ``splits.json`` with the widened split; the previous file is kept."""
    path = splits_path(data_dir)
    before = load_splits(path)
    after = widen_train(load_catalog(catalog_path(data_dir)), before)
    backup = path.with_name(f"splits-{before.split_version}.json")
    shutil.copy2(path, backup)
    save_splits(path, after)
    return before, after, backup


def recordist_counts(data_dir: Path, recording_ids: list[str]) -> Counter[str]:
    """Number of the given recordings per recordist, from the catalog."""
    wanted = set(recording_ids)
    return Counter(
        group_key(entry)
        for entry in load_catalog(catalog_path(data_dir))
        if str(entry["id"]) in wanted
    )


def recordings_of_top_recordists(
    data_dir: Path, recording_ids: list[str], limit: int
) -> set[str]:
    """Recordings made by the ``limit`` most prolific recordists among the given ids."""
    counts = recordist_counts(data_dir, recording_ids)
    if len(counts) <= limit:
        raise DataError(
            f"train ma {len(counts)} nagrywających, więc wariant z {limit} niczego nie zmienia; "
            "najpierw uruchom `bird_recognizer data split --widen-train`"
        )
    top = set(sorted(counts, key=lambda group: (-counts[group], group))[:limit])
    wanted = set(recording_ids)
    return {
        str(entry["id"])
        for entry in load_catalog(catalog_path(data_dir))
        if str(entry["id"]) in wanted and group_key(entry) in top
    }


# --------------------------------------------------------------------------- #
# Leakage check (used by scripts/check_leakage.py and tests)
# --------------------------------------------------------------------------- #
def check_leakage(
    entries: list[dict[str, Any]],
    plan: SplitPlan,
) -> list[str]:
    """Return human-readable violations of the three disjointness rules."""
    violations: list[str] = []
    catalog = {str(entry["id"]): entry for entry in entries}
    seen: dict[str, str] = {}

    for split in SPLIT_NAMES:
        for recording_id in plan.splits.get(split, []):
            if recording_id in seen:
                violations.append(
                    f"nagranie {recording_id} występuje w {seen[recording_id]} i {split}"
                )
            else:
                seen[recording_id] = split

    for recording_id, split in seen.items():
        if recording_id not in catalog:
            violations.append(f"nagranie {recording_id} ({split}) nie istnieje w katalogu")

    rec_split: dict[str, str] = {}
    sha_split: dict[str, str] = {}
    for recording_id, split in seen.items():
        entry = catalog.get(recording_id)
        if entry is None:
            continue
        recordist = group_key(entry)
        previous = rec_split.get(recordist)
        if previous is not None and previous != split:
            violations.append(
                f"nagrywający '{recordist}' występuje w {previous} i {split}"
            )
        else:
            rec_split[recordist] = split
        digest = str(entry.get("sha256_audio") or "")
        if digest:
            previous_sha = sha_split.get(digest)
            if previous_sha is not None and previous_sha != split:
                violations.append(
                    f"ten sam plik (sha256 {digest[:12]}…) jest w {previous_sha} i {split}"
                )
            else:
                sha_split[digest] = split

    extra = set(plan.splits) - set(SPLIT_NAMES)
    if extra:
        violations.append(f"nieznane sekcje podziału: {sorted(extra)}")
    return violations
