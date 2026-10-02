from __future__ import annotations

import argparse
import csv
import contextlib
import io
import json
from dataclasses import dataclass
from datetime import date, datetime
from math import exp, factorial, log
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    with contextlib.redirect_stderr(io.StringIO()):
        from scipy.optimize import minimize
except Exception:  # pragma: no cover - depends on local compiled scipy availability.
    minimize = None

try:
    from .math_model import BASE_AWAY_GOALS, BASE_HOME_GOALS, DEFAULT_DIXON_COLES_RHO, DEFAULT_WEIGHTS, FEATURE_NAMES, MAX_GOALS
    from .predictor import MatchFeatures, build_feature_vector
    from .team_ratings import TeamMatch, TeamRating, walk_forward_ratings
except ImportError:
    from math_model import BASE_AWAY_GOALS, BASE_HOME_GOALS, DEFAULT_DIXON_COLES_RHO, DEFAULT_WEIGHTS, FEATURE_NAMES, MAX_GOALS
    from predictor import MatchFeatures, build_feature_vector
    from team_ratings import TeamMatch, TeamRating, walk_forward_ratings


LABELS = ("home", "draw", "away")
LABEL_INDEX = {label: index for index, label in enumerate(LABELS)}
L2_CANDIDATES = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2)


@dataclass(frozen=True)
class TrainingRow:
    feature_vector: np.ndarray
    label: str
    home_goals: int
    away_goals: int
    season: str = ""


@dataclass(frozen=True)
class TrainingArrays:
    features: np.ndarray
    labels: np.ndarray
    seasons: np.ndarray


def optimize_weights(rows: Iterable[TrainingRow]) -> dict[str, object]:
    """Optimize transparent coefficients by minimizing historical log-loss.

    This is calibration, not black-box learning. The optimizer can only adjust:
    - the explicit coefficient beside each named football feature
    - the Dixon-Coles rho low-score correlation parameter
    - the base home/away expected-goals rates

    Probability calculations in this file are intentionally unrounded. The
    public prediction path can round for display, but the training objective must
    stay smooth for finite-difference optimizers.
    """
    training_rows = list(rows)
    if not training_rows:
        raise ValueError("No training rows supplied.")

    arrays = _to_arrays(training_rows)
    l2_strength = choose_l2_strength(training_rows)
    result = _fit_params(arrays, l2_strength=l2_strength)
    optimized_weights = result["params"][: len(DEFAULT_WEIGHTS)]
    optimized_rho = float(result["params"][len(DEFAULT_WEIGHTS)])
    optimized_base_home_goals = float(exp(result["params"][len(DEFAULT_WEIGHTS) + 1]))
    optimized_base_away_goals = float(exp(result["params"][len(DEFAULT_WEIGHTS) + 2]))

    return {
        "success": bool(result["success"]),
        "message": str(result["message"]),
        "log_loss": float(log_loss_for_rows(
            training_rows,
            weights=optimized_weights,
            rho=optimized_rho,
            base_home_goals=optimized_base_home_goals,
            base_away_goals=optimized_base_away_goals,
        )),
        "l2_strength": float(l2_strength),
        "rho": optimized_rho,
        "base_home_goals": optimized_base_home_goals,
        "base_away_goals": optimized_base_away_goals,
        "weights": {name: float(weight) for name, weight in zip(FEATURE_NAMES, optimized_weights)},
    }


def choose_l2_strength(rows: Iterable[TrainingRow], candidates: tuple[float, ...] = L2_CANDIDATES) -> float:
    """Select L2 strength with walk-forward validation by season."""
    all_rows = list(rows)
    seasons = sorted({row.season for row in all_rows if row.season})
    if len(seasons) < 2:
        return 0.0

    scores: list[tuple[float, float]] = []
    for candidate in candidates:
        fold_losses: list[float] = []
        for index, season in enumerate(seasons[1:], start=1):
            train_rows = [row for row in all_rows if row.season in seasons[:index]]
            validation_rows = [row for row in all_rows if row.season == season]
            if not train_rows or not validation_rows:
                continue
            fit = _fit_params(_to_arrays(train_rows), l2_strength=candidate)
            params = fit["params"]
            fold_losses.append(_objective(params, _to_arrays(validation_rows), l2_strength=0.0))
        if fold_losses:
            scores.append((float(np.mean(fold_losses)), candidate))

    if not scores:
        return 0.0
    return min(scores, key=lambda item: item[0])[1]


def optimize_from_dataframe(dataframe) -> dict[str, object]:
    """Optimize from a Pandas DataFrame-like object."""
    return optimize_weights(_training_rows_from_records(dataframe.to_dict("records")))


def load_training_rows(path: str | Path) -> list[TrainingRow]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return _training_rows_from_records(csv.DictReader(handle))


def log_loss_for_rows(
    rows: Iterable[TrainingRow],
    *,
    weights: np.ndarray | None = None,
    rho: float = DEFAULT_DIXON_COLES_RHO,
    base_home_goals: float = BASE_HOME_GOALS,
    base_away_goals: float = BASE_AWAY_GOALS,
) -> float:
    arrays = _to_arrays(list(rows))
    params = _params_from_values(
        weights=DEFAULT_WEIGHTS if weights is None else weights,
        rho=rho,
        base_home_goals=base_home_goals,
        base_away_goals=base_away_goals,
    )
    return _objective(params, arrays, l2_strength=0.0)


def result_to_params(result: dict[str, object]) -> tuple[np.ndarray, float, float, float]:
    weights = np.array([float(result["weights"][name]) for name in FEATURE_NAMES], dtype=float)
    return (
        weights,
        float(result["rho"]),
        float(result["base_home_goals"]),
        float(result["base_away_goals"]),
    )


def _training_rows_from_records(records: Iterable[dict[str, object]]) -> list[TrainingRow]:
    records = list(records)
    squad_ratings_informative = all(
        len({float(row[key]) for row in records if _optional_float(row.get(key)) is not None}) > 1
        for key in ("home_squad_fifa_avg", "away_squad_fifa_avg")
    )
    key_player_data_informative = any(
        _to_bool(row.get("home_key_player_out", False)) or _to_bool(row.get("away_key_player_out", False))
        for row in records
    )
    rating_snapshots = walk_forward_ratings(
        [
            TeamMatch(
                date=_parse_date(row.get("date", "")),
                home_team=str(row.get("home_team_id", row.get("home_team", "home"))),
                away_team=str(row.get("away_team_id", row.get("away_team", "away"))),
                home_goals=int(row["home_goals"]),
                away_goals=int(row["away_goals"]),
            )
            for row in records
        ]
    )
    rows: list[TrainingRow] = []
    for row, snapshot in zip(records, rating_snapshots):
        home_goals = int(row["home_goals"])
        away_goals = int(row["away_goals"])
        home_rating = snapshot.get(str(row.get("home_team_id", row.get("home_team", "home"))), TeamRating())
        away_rating = snapshot.get(str(row.get("away_team_id", row.get("away_team", "away"))), TeamRating())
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
            home_venue_goals_scored_rolling=_optional_float(row.get("home_venue_goals_scored_rolling")),
            home_venue_goals_conceded_rolling=_optional_float(row.get("home_venue_goals_conceded_rolling")),
            away_venue_goals_scored_rolling=_optional_float(row.get("away_venue_goals_scored_rolling")),
            away_venue_goals_conceded_rolling=_optional_float(row.get("away_venue_goals_conceded_rolling")),
            home_venue_shots_for_rolling=_optional_float(row.get("home_venue_shots_for_rolling")),
            home_venue_shots_against_rolling=_optional_float(row.get("home_venue_shots_against_rolling")),
            away_venue_shots_for_rolling=_optional_float(row.get("away_venue_shots_for_rolling")),
            away_venue_shots_against_rolling=_optional_float(row.get("away_venue_shots_against_rolling")),
            squad_ratings_informative=squad_ratings_informative,
            key_player_data_informative=key_player_data_informative,
            home_team_attack_rating=home_rating.attack,
            home_team_defense_rating=home_rating.defence,
            away_team_attack_rating=away_rating.attack,
            away_team_defense_rating=away_rating.defence,
            team_ratings_informative=home_rating.matches >= 3 and away_rating.matches >= 3,
        )
        rows.append(
            TrainingRow(
                feature_vector=build_feature_vector(features),
                label=_label(home_goals, away_goals),
                home_goals=home_goals,
                away_goals=away_goals,
                season=str(row.get("season", "")),
            )
        )
    return rows


def _fit_params(arrays: TrainingArrays, *, l2_strength: float) -> dict[str, object]:
    initial_params = _params_from_values(
        weights=DEFAULT_WEIGHTS,
        rho=DEFAULT_DIXON_COLES_RHO,
        base_home_goals=BASE_HOME_GOALS,
        base_away_goals=BASE_AWAY_GOALS,
    )
    bounds = [(-2.0, 2.0) for _ in DEFAULT_WEIGHTS] + [
        (-0.45, 0.25),
        (log(0.6), log(2.6)),
        (log(0.6), log(2.6)),
    ]

    if minimize is not None:
        result = minimize(
            _objective,
            initial_params,
            args=(arrays, l2_strength),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        return {
            "success": bool(result.success),
            "message": str(result.message),
            "params": np.asarray(result.x, dtype=float),
        }

    return _coordinate_descent(initial_params, arrays, l2_strength=l2_strength, bounds=bounds)


def _coordinate_descent(
    initial_params: np.ndarray,
    arrays: TrainingArrays,
    *,
    l2_strength: float,
    bounds: list[tuple[float, float]],
) -> dict[str, object]:
    """Deterministic fallback when SciPy is unavailable.

    It is deliberately simple, but it still optimizes the same vectorized,
    unrounded objective and can move feature weights.
    """
    params = initial_params.copy()
    best = _objective(params, arrays, l2_strength)
    for step in (0.16, 0.08, 0.04, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for index, (lower, upper) in enumerate(bounds):
                for direction in (-1.0, 1.0):
                    candidate = params.copy()
                    candidate[index] = float(np.clip(candidate[index] + direction * step, lower, upper))
                    value = _objective(candidate, arrays, l2_strength)
                    if value + 1e-12 < best:
                        params = candidate
                        best = value
                        improved = True
    return {
        "success": True,
        "message": "scipy unavailable; optimized vectorized objective with deterministic coordinate descent",
        "params": params,
    }


def _objective(params: np.ndarray, arrays: TrainingArrays, l2_strength: float) -> float:
    probabilities = _predict_probabilities(params, arrays.features)
    selected = np.clip(probabilities[np.arange(arrays.labels.size), arrays.labels], 1e-15, 1.0)
    log_loss = float(-np.mean(np.log(selected)))
    regularization = float(l2_strength * np.sum((params[: len(DEFAULT_WEIGHTS)] - DEFAULT_WEIGHTS) ** 2))
    return log_loss + regularization


def _predict_probabilities(params: np.ndarray, features: np.ndarray) -> np.ndarray:
    weights = params[: len(DEFAULT_WEIGHTS)]
    rho = float(params[len(DEFAULT_WEIGHTS)])
    base_home_goals = float(exp(params[len(DEFAULT_WEIGHTS) + 1]))
    base_away_goals = float(exp(params[len(DEFAULT_WEIGHTS) + 2]))

    home_lambda, away_lambda = _expected_goals_batch(features, weights, base_home_goals, base_away_goals)
    return _dixon_coles_outcome_probabilities_batch(home_lambda, away_lambda, rho)


def _expected_goals_batch(
    features: np.ndarray,
    weights: np.ndarray,
    base_home_goals: float,
    base_away_goals: float,
) -> tuple[np.ndarray, np.ndarray]:
    idx = {name: index for index, name in enumerate(FEATURE_NAMES)}
    v = features
    w = weights
    live_goal_state = v[:, idx["live_goal_state"]]
    live_home_goals = np.maximum(v[:, idx["live_home_goals"]], 0.0)
    live_away_goals = np.maximum(v[:, idx["live_away_goals"]], 0.0)
    live_time_pressure = np.clip(v[:, idx["live_time_pressure"]], 0.0, 1.0)
    home_trailing = np.where(live_goal_state < 0, np.abs(live_goal_state), -0.35 * np.abs(live_goal_state))
    away_trailing = np.where(live_goal_state > 0, np.abs(live_goal_state), -0.35 * np.abs(live_goal_state))
    home_trailing = np.where(live_goal_state == 0, 0.0, home_trailing)
    away_trailing = np.where(live_goal_state == 0, 0.0, away_trailing)

    home_attack = (
        w[idx["home_attack_form"]] * v[:, idx["home_attack_form"]]
        + w[idx["home_attack_goals"]] * v[:, idx["home_attack_goals"]]
        + w[idx["home_attack_xg"]] * v[:, idx["home_attack_xg"]]
        + w[idx["home_attack_squad"]] * v[:, idx["home_attack_squad"]]
        + w[idx["h2h_home_edge"]] * v[:, idx["h2h_home_edge"]]
        + w[idx["home_availability"]] * v[:, idx["home_availability"]]
        + w[idx["fatigue_edge"]] * v[:, idx["fatigue_edge"]]
        + w[idx["home_advantage"]] * v[:, idx["home_advantage"]]
        + w[idx["live_goal_state"]] * live_goal_state
        + w[idx["live_time_pressure"]] * live_time_pressure * home_trailing
        + w[idx["home_team_attack_rating"]] * v[:, idx["home_team_attack_rating"]]
    )
    away_defense = (
        w[idx["away_defense_form"]] * v[:, idx["away_defense_form"]]
        + w[idx["away_defense_goals_allowed"]] * v[:, idx["away_defense_goals_allowed"]]
        + w[idx["away_defense_xga"]] * v[:, idx["away_defense_xga"]]
        + w[idx["away_defense_squad"]] * v[:, idx["away_defense_squad"]]
        - w[idx["away_availability"]] * v[:, idx["away_availability"]]
        + w[idx["away_team_defense_rating"]] * v[:, idx["away_team_defense_rating"]]
    )
    away_attack = (
        w[idx["away_attack_form"]] * v[:, idx["away_attack_form"]]
        + w[idx["away_attack_goals"]] * v[:, idx["away_attack_goals"]]
        + w[idx["away_attack_xg"]] * v[:, idx["away_attack_xg"]]
        + w[idx["away_attack_squad"]] * v[:, idx["away_attack_squad"]]
        - w[idx["h2h_home_edge"]] * v[:, idx["h2h_home_edge"]]
        + w[idx["away_availability"]] * v[:, idx["away_availability"]]
        - w[idx["fatigue_edge"]] * v[:, idx["fatigue_edge"]]
        - w[idx["home_advantage"]] * v[:, idx["home_advantage"]]
        - w[idx["live_goal_state"]] * live_goal_state
        + w[idx["live_time_pressure"]] * live_time_pressure * away_trailing
        + w[idx["away_team_attack_rating"]] * v[:, idx["away_team_attack_rating"]]
    )
    home_defense = (
        w[idx["home_defense_form"]] * v[:, idx["home_defense_form"]]
        + w[idx["home_defense_goals_allowed"]] * v[:, idx["home_defense_goals_allowed"]]
        + w[idx["home_defense_xga"]] * v[:, idx["home_defense_xga"]]
        + w[idx["home_defense_squad"]] * v[:, idx["home_defense_squad"]]
        - w[idx["home_availability"]] * v[:, idx["home_availability"]]
        + w[idx["home_team_defense_rating"]] * v[:, idx["home_team_defense_rating"]]
    )

    home_lambda = base_home_goals * np.exp(home_attack - away_defense)
    away_lambda = base_away_goals * np.exp(away_attack - home_defense)
    remaining_share = np.maximum(0.05, np.square(1.0 - live_time_pressure))
    is_live = live_time_pressure > 0
    home_lambda = np.where(is_live, home_lambda * remaining_share + live_home_goals, home_lambda)
    away_lambda = np.where(is_live, away_lambda * remaining_share + live_away_goals, away_lambda)
    return np.clip(home_lambda, 0.05, 6.5), np.clip(away_lambda, 0.05, 6.5)


def _dixon_coles_outcome_probabilities_batch(home_lambda: np.ndarray, away_lambda: np.ndarray, rho: float) -> np.ndarray:
    goals = np.arange(MAX_GOALS + 1, dtype=float)
    factorials = np.array([factorial(int(goal)) for goal in goals], dtype=float)
    home_pmf = np.exp(-home_lambda[:, None]) * np.power(home_lambda[:, None], goals[None, :]) / factorials[None, :]
    away_pmf = np.exp(-away_lambda[:, None]) * np.power(away_lambda[:, None], goals[None, :]) / factorials[None, :]
    matrix = home_pmf[:, :, None] * away_pmf[:, None, :]

    matrix[:, 0, 0] *= 1 - home_lambda * away_lambda * rho
    matrix[:, 0, 1] *= 1 + home_lambda * rho
    matrix[:, 1, 0] *= 1 + away_lambda * rho
    matrix[:, 1, 1] *= 1 - rho
    matrix = np.maximum(matrix, 0.0)
    matrix /= np.maximum(matrix.sum(axis=(1, 2), keepdims=True), 1e-15)

    home = np.tril(matrix, -1).sum(axis=(1, 2))
    draw = np.einsum("nii->n", matrix)
    away = np.triu(matrix, 1).sum(axis=(1, 2))
    total = np.maximum(home + draw + away, 1e-15)
    return np.column_stack([home / total, draw / total, away / total])


def _to_arrays(rows: list[TrainingRow]) -> TrainingArrays:
    if not rows:
        raise ValueError("No rows supplied.")
    return TrainingArrays(
        features=np.vstack([row.feature_vector for row in rows]).astype(float),
        labels=np.array([LABEL_INDEX[row.label] for row in rows], dtype=int),
        seasons=np.array([row.season for row in rows], dtype=str),
    )


def _params_from_values(
    *,
    weights: np.ndarray,
    rho: float,
    base_home_goals: float,
    base_away_goals: float,
) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(weights, dtype=float),
            np.array([rho, log(base_home_goals), log(base_away_goals)], dtype=float),
        ]
    )


def _label(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if away_goals > home_goals:
        return "away"
    return "draw"


def _to_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _optional_bool(value: object | None) -> bool | None:
    return None if value is None or str(value).strip() == "" else _to_bool(value)


def _optional_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _parse_date(value: object) -> date:
    text = str(value)
    for date_format in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    raise ValueError(f"Unsupported match date: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize transparent Futlyzer math-model weights.")
    parser.add_argument("csv_path", help="Historical match feature CSV path.")
    parser.add_argument("--output", help="Optional JSON artifact path for calibrated model parameters.")
    args = parser.parse_args()

    result = optimize_weights(load_training_rows(args.csv_path))
    print(f"success: {result['success']}")
    print(f"message: {result['message']}")
    print(f"log_loss: {result['log_loss']:.6f}")
    print(f"l2_strength: {result['l2_strength']:.6g}")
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
