from __future__ import annotations

import argparse
import csv
import contextlib
import io
import json
from dataclasses import dataclass
from math import exp, log
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    with contextlib.redirect_stderr(io.StringIO()):
        from scipy.optimize import minimize
except Exception:  # pragma: no cover - depends on local compiled scipy availability.
    minimize = None

try:
    from .math_model import BASE_AWAY_GOALS, BASE_HOME_GOALS, DEFAULT_DIXON_COLES_RHO, DEFAULT_WEIGHTS, FEATURE_NAMES, predict_outcome
    from .predictor import MatchFeatures, build_feature_vector
except ImportError:
    from math_model import BASE_AWAY_GOALS, BASE_HOME_GOALS, DEFAULT_DIXON_COLES_RHO, DEFAULT_WEIGHTS, FEATURE_NAMES, predict_outcome
    from predictor import MatchFeatures, build_feature_vector


LABELS = ("home", "draw", "away")


@dataclass(frozen=True)
class TrainingRow:
    feature_vector: np.ndarray
    label: str
    home_goals: int
    away_goals: int


def optimize_weights(rows: Iterable[TrainingRow]) -> dict[str, object]:
    """Optimize transparent coefficients by minimizing historical log-loss.

    This is calibration, not black-box learning. The optimizer can only adjust:
    - the explicit coefficient beside each named football feature
    - the Dixon-Coles rho low-score correlation parameter
    - the base home/away expected-goals rates

    It cannot change the model form, invent interaction trees, or learn hidden
    representations. The prediction path remains fully inspectable.
    """
    training_rows = list(rows)
    if not training_rows:
        raise ValueError("No training rows supplied.")
    if minimize is None:
        return _optimize_base_rates(training_rows)

    initial_params = np.concatenate(
        [
            DEFAULT_WEIGHTS,
            np.array([DEFAULT_DIXON_COLES_RHO, log(BASE_HOME_GOALS), log(BASE_AWAY_GOALS)], dtype=float),
        ]
    )
    bounds = [(-2.0, 2.0) for _ in DEFAULT_WEIGHTS] + [(-0.45, 0.25), (log(0.6), log(2.6)), (log(0.6), log(2.6))]

    result = minimize(
        _objective,
        initial_params,
        args=(training_rows,),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-9},
    )

    optimized_weights = result.x[: len(DEFAULT_WEIGHTS)]
    optimized_rho = float(result.x[len(DEFAULT_WEIGHTS)])
    optimized_base_home_goals = float(exp(result.x[len(DEFAULT_WEIGHTS) + 1]))
    optimized_base_away_goals = float(exp(result.x[len(DEFAULT_WEIGHTS) + 2]))
    return {
        "success": bool(result.success),
        "message": str(result.message),
        "log_loss": float(result.fun),
        "rho": optimized_rho,
        "base_home_goals": optimized_base_home_goals,
        "base_away_goals": optimized_base_away_goals,
        "weights": {name: float(weight) for name, weight in zip(FEATURE_NAMES, optimized_weights)},
    }


def optimize_from_dataframe(dataframe) -> dict[str, object]:
    """Optimize from a Pandas DataFrame-like object.

    The function intentionally avoids importing pandas. Any object with
    ``to_dict("records")`` works, which includes a normal pandas DataFrame.
    """
    records = dataframe.to_dict("records")
    return optimize_weights(_training_rows_from_records(records))


def load_training_rows(path: str | Path) -> list[TrainingRow]:
    """Load a CSV produced by data-ingestion or another historical source.

    Expected columns match ml/evaluate.py: goals, rolling form, rolling goals,
    squad ratings, availability, rest days, and optional xG/xGA. Actual outcome
    is derived from home_goals and away_goals.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return _training_rows_from_records(csv.DictReader(handle))


def _training_rows_from_records(records: Iterable[dict[str, object]]) -> list[TrainingRow]:
    rows: list[TrainingRow] = []
    for row in records:
        home_goals = int(row["home_goals"])
        away_goals = int(row["away_goals"])
        label = _label(home_goals, away_goals)
        features = MatchFeatures(
            home_recent_form_score=float(row["home_recent_form_score"]),
            away_recent_form_score=float(row["away_recent_form_score"]),
            h2h_win_rate_home=float(row["h2h_win_rate_home"]),
            home_avg_goals_scored=float(row["home_avg_goals_scored"]),
            away_avg_goals_conceded=float(row["away_avg_goals_conceded"]),
            home_squad_fifa_avg=float(row["home_squad_fifa_avg"]),
            away_squad_fifa_avg=float(row["away_squad_fifa_avg"]),
            home_key_player_out=_to_bool(row["home_key_player_out"]),
            away_key_player_out=_to_bool(row["away_key_player_out"]),
            home_days_since_last_match=int(row["home_days_since_last_match"]),
            away_days_since_last_match=int(row["away_days_since_last_match"]),
            home_xg_per_game_rolling=_optional_float(row.get("home_xg_per_game_rolling")),
            away_xga_per_game_rolling=_optional_float(row.get("away_xga_per_game_rolling")),
        )
        rows.append(
            TrainingRow(
                feature_vector=build_feature_vector(features),
                label=label,
                home_goals=home_goals,
                away_goals=away_goals,
            )
        )
    return rows


def _objective(params: np.ndarray, rows: list[TrainingRow]) -> float:
    weights = params[: len(DEFAULT_WEIGHTS)]
    rho = float(params[len(DEFAULT_WEIGHTS)])
    base_home_goals = float(exp(params[len(DEFAULT_WEIGHTS) + 1]))
    base_away_goals = float(exp(params[len(DEFAULT_WEIGHTS) + 2]))
    total = 0.0
    for row in rows:
        prediction = predict_outcome(
            row.feature_vector,
            weights=weights,
            rho=rho,
            base_home_goals=base_home_goals,
            base_away_goals=base_away_goals,
        )
        probability = max(prediction.probabilities[row.label], 1e-15)
        total -= np.log(probability)

    # Tiny L2 regularization keeps optimized coefficients near the transparent
    # prior unless historical data provides enough evidence to move them.
    regularization = 0.002 * float(np.sum((weights - DEFAULT_WEIGHTS) ** 2))
    return total / len(rows) + regularization


def _optimize_base_rates(rows: list[TrainingRow]) -> dict[str, object]:
    """Pure-Python fallback when scipy's compiled optimizer is unavailable.

    This keeps calibration usable in lightweight local environments. It fixes
    transparent feature weights at their priors and fits the base rates/rho
    against aggregate training-set outcome rates.
    """
    observed_rates = np.array([sum(1 for row in rows if row.label == label) / len(rows) for label in LABELS], dtype=float)
    base_home = sum(row.home_goals for row in rows) / len(rows)
    base_away = sum(row.away_goals for row in rows) / len(rows)
    rho = DEFAULT_DIXON_COLES_RHO
    best = (float("inf"), base_home, base_away, rho)

    for goal_width, rho_width in ((0.06, 0.08), (0.03, 0.04), (0.015, 0.015)):
        home_candidates = [max(0.6, base_home + offset * goal_width) for offset in (-1, 0, 1)]
        away_candidates = [max(0.6, base_away + offset * goal_width) for offset in (-1, 0, 1)]
        rho_candidates = [_clamp(rho + offset * rho_width, -0.45, 0.25) for offset in (-2, -1, 0, 1, 2)]
        for candidate_home in home_candidates:
            for candidate_away in away_candidates:
                for candidate_rho in rho_candidates:
                    predicted_rates = _mean_predicted_rates(rows, candidate_home, candidate_away, candidate_rho)
                    error = float(np.max(np.abs(predicted_rates - observed_rates)))
                    if error < best[0]:
                        best = (error, candidate_home, candidate_away, candidate_rho)
        _, base_home, base_away, rho = best

    params = np.concatenate(
        [
            DEFAULT_WEIGHTS,
            np.array([rho, log(base_home), log(base_away)], dtype=float),
        ]
    )
    return {
        "success": True,
        "message": "scipy unavailable; calibrated base rates and rho with pure-Python aggregate-rate search",
        "log_loss": float(_objective(params, rows)),
        "rho": float(rho),
        "base_home_goals": float(base_home),
        "base_away_goals": float(base_away),
        "weights": {name: float(weight) for name, weight in zip(FEATURE_NAMES, DEFAULT_WEIGHTS)},
    }


def _mean_predicted_rates(rows: list[TrainingRow], base_home_goals: float, base_away_goals: float, rho: float) -> np.ndarray:
    sums = np.zeros(len(LABELS), dtype=float)
    for row in rows:
        prediction = predict_outcome(
            row.feature_vector,
            weights=DEFAULT_WEIGHTS,
            rho=rho,
            base_home_goals=base_home_goals,
            base_away_goals=base_away_goals,
        )
        sums[0] += prediction.probabilities["home"]
        sums[1] += prediction.probabilities["draw"]
        sums[2] += prediction.probabilities["away"]
    return sums / len(rows)


def _label(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if away_goals > home_goals:
        return "away"
    return "draw"


def _to_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _optional_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(max(value, minimum), maximum)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize transparent Futlyzer math-model weights.")
    parser.add_argument("csv_path", help="Historical match feature CSV path.")
    parser.add_argument("--output", help="Optional JSON artifact path for calibrated model parameters.")
    args = parser.parse_args()

    result = optimize_weights(load_training_rows(args.csv_path))
    print(f"success: {result['success']}")
    print(f"message: {result['message']}")
    print(f"log_loss: {result['log_loss']:.6f}")
    print(f"rho: {result['rho']:.6f}")
    print(f"base_home_goals: {result['base_home_goals']:.6f}")
    print(f"base_away_goals: {result['base_away_goals']:.6f}")
    print("weights:")
    for name, weight in result["weights"].items():
        print(f"  {name}: {weight:.6f}")
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
