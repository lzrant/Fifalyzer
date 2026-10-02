"""Post-hoc probability calibration and reliability-based confidence."""

from __future__ import annotations

import json
from math import log
import os
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_CALIBRATION_PATH = Path(__file__).with_name("calibration_params.json")
DEFAULT_UPSET_THRESHOLD = 0.35
LABELS = ("home", "draw", "away")
LABEL_INDEX = {label: index for index, label in enumerate(LABELS)}


def calibrate_probabilities(
    probabilities: tuple[float, float, float],
    artifact: dict[str, object] | None,
) -> tuple[float, float, float]:
    """Apply stored temperature scaling, or leave probabilities unchanged."""
    if not artifact:
        return _normalize(probabilities)
    temperature = max(0.05, float(artifact.get("temperature", 1.0)))
    values = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    logits = np.log(values) / temperature
    logits -= np.max(logits)
    scaled = np.exp(logits)
    return _normalize(scaled)


def fit_calibration_artifact(
    probabilities: Iterable[tuple[float, float, float]],
    labels: Iterable[str],
    *,
    bins: int = 10,
    validation_season: str | None = None,
) -> dict[str, object]:
    """Fit temperature, reliability bins, and an F1-selected upset threshold."""
    rows = [(tuple(probability), label) for probability, label in zip(probabilities, labels) if label in LABEL_INDEX]
    if not rows:
        return _empty_artifact(validation_season)

    candidates = np.linspace(0.25, 3.0, 276)
    losses = [
        _log_loss([calibrate_probabilities(probability, {"temperature": float(candidate)}) for probability, _ in rows], [label for _, label in rows])
        for candidate in candidates
    ]
    temperature = float(candidates[int(np.argmin(losses))])
    calibrated = [calibrate_probabilities(probability, {"temperature": temperature}) for probability, _ in rows]
    reliability = _reliability_bins(calibrated, [label for _, label in rows], bins=bins)
    upset_threshold = _fit_upset_threshold(calibrated, [label for _, label in rows])
    return {
        "temperature": temperature,
        "reliability_bins": reliability,
        "upset_threshold": upset_threshold,
        "validation_season": validation_season,
    }


def calibration_error(
    probabilities: Iterable[tuple[float, float, float]],
    labels: Iterable[str],
    *,
    bins: int = 10,
) -> dict[str, float]:
    """Return per-class expected calibration error."""
    rows = list(zip(probabilities, labels))
    errors: dict[str, float] = {}
    for class_index, label in enumerate(LABELS):
        total_error = 0.0
        for bin_index in range(bins):
            lower = bin_index / bins
            upper = (bin_index + 1) / bins
            selected = [
                (probability, actual)
                for probability, actual in rows
                if lower <= probability[class_index] < upper
                or (bin_index == bins - 1 and probability[class_index] == 1.0)
            ]
            if selected:
                predicted = sum(probability[class_index] for probability, _ in selected) / len(selected)
                observed = sum(actual == label for _, actual in selected) / len(selected)
                total_error += len(selected) / max(1, len(rows)) * abs(predicted - observed)
        errors[label] = total_error
    return errors


def confidence_from_reliability(
    probabilities: tuple[float, float, float],
    artifact: dict[str, object] | None,
    *,
    missing_data: bool = False,
) -> float:
    """Map observed calibration-bin reliability into the public confidence range."""
    if not artifact:
        return 0.0
    class_index = int(np.argmax(probabilities))
    label = LABELS[class_index]
    bins = artifact.get("reliability_bins", {})
    class_bins = bins.get(label, []) if isinstance(bins, dict) else []
    probability = probabilities[class_index]
    observed_rate = 0.5
    for calibration_bin in class_bins:
        if calibration_bin["lower"] <= probability < calibration_bin["upper"] or (
            calibration_bin["upper"] == 1.0 and probability == 1.0
        ):
            observed_rate = float(calibration_bin["observed_rate"])
            break
    confidence = 0.25 + 0.70 * float(np.clip(observed_rate, 0.0, 1.0))
    if missing_data:
        confidence -= 0.10
    return round(float(np.clip(confidence, 0.25, 0.95)), 2)


def load_calibration_artifact(path: str | Path | None = None) -> dict[str, object] | None:
    artifact_path = Path(path or os.environ.get("FUTLYZER_CALIBRATION_PARAMS", DEFAULT_CALIBRATION_PATH))
    if not artifact_path.exists():
        return None
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def save_calibration_artifact(artifact: dict[str, object], path: str | Path = DEFAULT_CALIBRATION_PATH) -> None:
    Path(path).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")


def upset_threshold(artifact: dict[str, object] | None) -> float:
    if not artifact:
        return DEFAULT_UPSET_THRESHOLD
    return float(np.clip(float(artifact.get("upset_threshold", DEFAULT_UPSET_THRESHOLD)), 0.0, 1.0))


def _reliability_bins(
    probabilities: list[tuple[float, float, float]],
    labels: list[str],
    *,
    bins: int,
) -> dict[str, list[dict[str, float | int]]]:
    result: dict[str, list[dict[str, float | int]]] = {}
    for class_index, label in enumerate(LABELS):
        rows: list[dict[str, float | int]] = []
        for bin_index in range(bins):
            lower = bin_index / bins
            upper = (bin_index + 1) / bins
            selected = [
                (probability[class_index], actual == label)
                for probability, actual in zip(probabilities, labels)
                if lower <= probability[class_index] < upper
                or (bin_index == bins - 1 and probability[class_index] == 1.0)
            ]
            rows.append({
                "lower": lower,
                "upper": upper,
                "count": len(selected),
                "observed_rate": sum(correct for _, correct in selected) / len(selected) if selected else 0.5,
            })
        result[label] = rows
    return result


def _fit_upset_threshold(probabilities: list[tuple[float, float, float]], labels: list[str]) -> float:
    candidates = sorted({DEFAULT_UPSET_THRESHOLD, *(round(min(probability[0], probability[2]), 4) for probability in probabilities)})
    actual_upsets = [
        label == ("away" if probability[0] <= probability[2] else "home")
        for probability, label in zip(probabilities, labels)
    ]
    best = (0.0, DEFAULT_UPSET_THRESHOLD)
    for threshold in candidates:
        predicted = [min(probability[0], probability[2]) > threshold for probability in probabilities]
        true_positive = sum(predicted[index] and actual_upsets[index] for index in range(len(predicted)))
        false_positive = sum(predicted[index] and not actual_upsets[index] for index in range(len(predicted)))
        false_negative = sum(not predicted[index] and actual_upsets[index] for index in range(len(predicted)))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if score > best[0] or (score == best[0] and abs(threshold - DEFAULT_UPSET_THRESHOLD) < abs(best[1] - DEFAULT_UPSET_THRESHOLD)):
            best = (score, threshold)
    return float(best[1])


def _log_loss(probabilities: list[tuple[float, float, float]], labels: list[str]) -> float:
    return -sum(log(max(probabilities[index][LABEL_INDEX[label]], 1e-15)) for index, label in enumerate(labels)) / len(labels)


def _empty_artifact(validation_season: str | None) -> dict[str, object]:
    return {
        "temperature": 1.0,
        "reliability_bins": {label: [] for label in LABELS},
        "upset_threshold": DEFAULT_UPSET_THRESHOLD,
        "validation_season": validation_season,
    }


def _normalize(values: Iterable[float]) -> tuple[float, float, float]:
    clean = np.clip(np.asarray(tuple(values), dtype=float), 0.0, 1.0)
    total = float(clean.sum())
    if clean.size != 3 or not np.isfinite(clean).all() or total <= 0:
        return (1 / 3, 1 / 3, 1 / 3)
    clean /= total
    return tuple(float(value) for value in clean)
