from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from scipy.optimize import minimize
except Exception as exc:  # pragma: no cover - exercised only in missing scipy environments.
    raise SystemExit("ml/train_weights.py requires scipy. Install scipy to optimize transparent weights.") from exc

try:
    from .math_model import DEFAULT_DIXON_COLES_RHO, DEFAULT_WEIGHTS, FEATURE_NAMES, predict_outcome
    from .predictor import MatchFeatures, build_feature_vector
except ImportError:
    from math_model import DEFAULT_DIXON_COLES_RHO, DEFAULT_WEIGHTS, FEATURE_NAMES, predict_outcome
    from predictor import MatchFeatures, build_feature_vector


LABELS = ("home", "draw", "away")


@dataclass(frozen=True)
class TrainingRow:
    feature_vector: np.ndarray
    label: str


def optimize_weights(rows: Iterable[TrainingRow]) -> dict[str, object]:
    """Optimize transparent coefficients by minimizing historical log-loss.

    This is calibration, not black-box learning. The optimizer can only adjust:
    - the explicit coefficient beside each named football feature
    - the Dixon-Coles rho low-score correlation parameter

    It cannot change the model form, invent interaction trees, or learn hidden
    representations. The prediction path remains fully inspectable.
    """
    training_rows = list(rows)
    if not training_rows:
        raise ValueError("No training rows supplied.")

    initial_params = np.concatenate([DEFAULT_WEIGHTS, np.array([DEFAULT_DIXON_COLES_RHO], dtype=float)])
    bounds = [(-2.0, 2.0) for _ in DEFAULT_WEIGHTS] + [(-0.45, 0.25)]

    result = minimize(
        _objective,
        initial_params,
        args=(training_rows,),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-9},
    )

    optimized_weights = result.x[:-1]
    optimized_rho = float(result.x[-1])
    return {
        "success": bool(result.success),
        "message": str(result.message),
        "log_loss": float(result.fun),
        "rho": optimized_rho,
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
        rows.append(TrainingRow(feature_vector=build_feature_vector(features), label=label))
    return rows


def _objective(params: np.ndarray, rows: list[TrainingRow]) -> float:
    weights = params[:-1]
    rho = float(params[-1])
    total = 0.0
    for row in rows:
        prediction = predict_outcome(row.feature_vector, weights=weights, rho=rho)
        probability = max(prediction.probabilities[row.label], 1e-15)
        total -= np.log(probability)

    # Tiny L2 regularization keeps optimized coefficients near the transparent
    # prior unless historical data provides enough evidence to move them.
    regularization = 0.002 * float(np.sum((weights - DEFAULT_WEIGHTS) ** 2))
    return total / len(rows) + regularization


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize transparent Futlyzer math-model weights.")
    parser.add_argument("csv_path", help="Historical match feature CSV path.")
    args = parser.parse_args()

    result = optimize_weights(load_training_rows(args.csv_path))
    print(f"success: {result['success']}")
    print(f"message: {result['message']}")
    print(f"log_loss: {result['log_loss']:.6f}")
    print(f"rho: {result['rho']:.6f}")
    print("weights:")
    for name, weight in result["weights"].items():
        print(f"  {name}: {weight:.6f}")


if __name__ == "__main__":
    main()
