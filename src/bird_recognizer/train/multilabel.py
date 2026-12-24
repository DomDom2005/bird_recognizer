"""Training a model that recognises several species at once.

Same architectures, optimiser and augmentation as the single-species runs; the
differences are a sigmoid per species, binary cross-entropy that skips unknown labels,
synthetic mixtures in the training set and one calibrated threshold per species.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader

from ..config import Config, TrainingConfig
from ..data.multilabel import MultiLabelDataset, load_split
from ..eval.multilabel import (
    calibrate_thresholds,
    mean_average_precision,
    predict_items,
    summarise,
)
from ..models_registry import build_model
from .loop import _augment_batch, _copy_state, forward_logits, set_seed
from .runner import Run, base_index_row

LOGGER = logging.getLogger(__name__)

SMOKE_MIXTURES = 32


@dataclass
class MultiLabelRun:
    run: Run
    parameters: int
    epochs_run: int
    duration_s: float
    val: dict[str, Any]
    test: dict[str, Any]


def positive_weights(dataset: MultiLabelDataset, limit: float) -> torch.Tensor:
    """Negatives per positive for each class, clipped to ``1..limit``."""
    positives = (dataset.targets * dataset.known).sum(axis=0)
    negatives = ((1.0 - dataset.targets) * dataset.known).sum(axis=0)
    weights = np.clip(negatives / np.maximum(positives, 1.0), 1.0, limit)
    return torch.tensor(weights, dtype=torch.float32)


def masked_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    known: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy averaged over the labels we actually know."""
    losses = binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    return (losses * known).sum() / known.sum().clamp(min=1.0)


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    pos_weight: torch.Tensor,
    config: Config,
    device: torch.device,
    rng: np.random.Generator,
) -> float:
    model.train()
    losses: list[float] = []
    for inputs, targets, known, lengths in loader:
        augmented = _augment_batch(inputs, config, rng).unsqueeze(1).to(device)
        logits = forward_logits(model, augmented, lengths)
        loss = masked_bce(logits, targets.to(device), known.to(device), pos_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def run_multilabel(
    config: Config,
    data_dir: Path,
    *,
    device: torch.device,
    model_name: str,
    options: dict[str, object],
    training: TrainingConfig,
    limit_per_species: int | None = None,
    smoke: bool = False,
) -> MultiLabelRun:
    """Train, calibrate on validation data, test once and write the run directory."""
    config = replace(config, training=training)
    settings = config.multilabel
    datasets = {
        split: load_split(
            config,
            data_dir,
            split,
            limit_per_species=limit_per_species,
            limit_mixtures=SMOKE_MIXTURES if smoke else None,
        )
        for split in ("train", "val", "test")
    }
    set_seed(config.seed)
    model = build_model(model_name, len(config.species), **options).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    run = Run.create(config, model=model_name, tag="multilabel", device=str(device))
    run.record_parameters(parameters)

    started = time.perf_counter()
    loader = DataLoader(
        datasets["train"],
        batch_size=training.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    rng = np.random.default_rng(config.seed)
    pos_weight = positive_weights(datasets["train"], settings.pos_weight_max).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training.lr, weight_decay=training.weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training.epochs)
        if training.scheduler == "cosine"
        else None
    )
    best_score, best_epoch, best_state = -1.0, 0, _copy_state(model)
    history: list[dict[str, Any]] = []
    for epoch in range(1, training.epochs + 1):
        epoch_started = time.perf_counter()
        lr = float(optimizer.param_groups[0]["lr"])
        loss = _train_epoch(model, loader, optimizer, pos_weight, config, device, rng)
        items = predict_items(model, datasets["val"], device, top_windows=settings.top_windows)
        score = mean_average_precision(items) or 0.0
        record = {
            "epoch": epoch,
            "train_loss": round(loss, 6),
            "val_mean_average_precision": round(score, 6),
            "lr": lr,
            "seconds": round(time.perf_counter() - epoch_started, 3),
        }
        history.append(record)
        run.log_epoch(record)
        LOGGER.info("epoka %s/%s: loss=%.4f val mAP=%.4f", epoch, training.epochs, loss, score)
        if score > best_score + training.early_stopping_min_delta:
            best_score, best_epoch, best_state = score, epoch, _copy_state(model)
        elif epoch - best_epoch >= max(1, training.early_stopping_patience):
            LOGGER.info("early stopping po epoce %s", epoch)
            break
        if scheduler is not None:
            scheduler.step()

    torch.save(best_state, run.path("best.pt"))
    model.load_state_dict(best_state)
    val_items = predict_items(model, datasets["val"], device, top_windows=settings.top_windows)
    thresholds = calibrate_thresholds(
        val_items,
        default=settings.default_threshold,
        min_positives=settings.min_calibration_positives,
    )
    test_items = predict_items(model, datasets["test"], device, top_windows=settings.top_windows)
    val, test = (summarise(items, thresholds, config) for items in (val_items, test_items))
    duration = time.perf_counter() - started
    run.save_metrics(
        {
            "model": model_name,
            "task": "multilabel",
            "options": dict(options),
            "parameters": parameters,
            "thresholds": {
                species.latin: float(value)
                for species, value in zip(config.species, thresholds, strict=True)
            },
            "best_epoch": best_epoch,
            "best_val_mean_average_precision": round(best_score, 6),
            "history": history,
            "val": val,
            "test": test,
            "duration_s": round(duration, 2),
            "data_dir": str(data_dir),
            "limit_per_species": limit_per_species,
            "smoke": smoke,
        }
    )
    # The macro-F1 columns stay empty: this task is not comparable with the ablation table.
    run.append_index(
        base_index_row(
            run,
            config,
            pretrained="none",
            pool=str(options.get("pool", "")),
            **{f"n_{split}": len(dataset) for split, dataset in datasets.items()},
            duration_s=round(duration, 2),
            notes=f"multilabel; {len(config.species)} gatunków" + ("; smoke" if smoke else ""),
        )
    )
    return MultiLabelRun(run, parameters, len(history), duration, val, test)
