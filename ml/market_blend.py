"""Optional scalar blend between model and market probabilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_MARKET_BLEND_PATH = Path(__file__).with_name("market_blend_params.json")
LABEL_INDEX = {"home": 0, "draw": 1, "away": 2}


def blend_probabilities(
    model: tuple[float, float, float],
    market: tuple[float, float, float],
    weight: float,
) -> tuple[float, float, float]:
    """Move model probabilities toward market probabilities by ``weight``."""
    clean_weight = float(np.clip(weight, 0.0, 1.0))
    model_values = _normalize(model)
    market_values = _normalize(market)
    blended = (1.0 - clean_weight) * np.array(model_values) + clean_weight * np.array(market_values)
    return tuple(float(value) for value in _normalize(blended))


def fit_market_blend_weight(
    model_predictions: Iterable[tuple[float, float, float]],
    market_predictions: Iterable[tuple[float, float, float]],
    labels: Iterable[str],
) -> float:
    """Fit one blend scalar by minimizing validation-season log-loss."""
    model_rows = list(model_predictions)
    market_rows = list(market_predictions)
    label_rows = list(labels)
    usable = [
        (model, market, label)
        for model, market, label in zip(model_rows, market_rows, label_rows)
        if market is not None and label in LABEL_INDEX
    ]
    if not usable:
        return 0.0

    candidates = np.linspace(0.0, 1.0, 1001)
    model_array = np.asarray([_normalize(model) for model, _, _ in usable], dtype=float)
    market_array = np.asarray([_normalize(market) for _, market, _ in usable], dtype=float)
    label_indexes = np.asarray([LABEL_INDEX[label] for _, _, label in usable], dtype=int)
    blended = (1.0 - candidates[:, None, None]) * model_array[None, :, :]
    blended += candidates[:, None, None] * market_array[None, :, :]
    selected = np.take_along_axis(blended, label_indexes[None, :, None], axis=2).squeeze(axis=2)
    losses = -np.mean(np.log(np.clip(selected, 1e-15, 1.0)), axis=1)
    return float(candidates[int(np.argmin(losses))])


def load_market_blend_weight(path: str | Path | None = None) -> float:
    """Load an optional artifact; missing or invalid artifacts disable blending."""
    artifact_path = Path(path or DEFAULT_MARKET_BLEND_PATH)
    if not artifact_path.exists():
        return 0.0
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        return float(np.clip(float(payload.get("weight", 0.0)), 0.0, 1.0))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return 0.0


def save_market_blend_weight(weight: float, path: str | Path = DEFAULT_MARKET_BLEND_PATH) -> None:
    Path(path).write_text(
        json.dumps({"weight": float(np.clip(weight, 0.0, 1.0))}, indent=2) + "\n",
        encoding="utf-8",
    )


def _normalize(values: Iterable[float]) -> tuple[float, float, float]:
    clean = np.clip(np.asarray(tuple(values), dtype=float), 0.0, 1.0)
    if clean.size != 3 or not np.isfinite(clean).all() or clean.sum() <= 0:
        return (1 / 3, 1 / 3, 1 / 3)
    clean /= clean.sum()
    return tuple(float(value) for value in clean)
