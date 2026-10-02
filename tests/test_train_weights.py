from __future__ import annotations

import numpy as np

from ml.math_model import BASE_AWAY_GOALS, BASE_HOME_GOALS, DEFAULT_DIXON_COLES_RHO, DEFAULT_WEIGHTS
from ml.train_weights import TrainingRow, log_loss_for_rows, optimize_weights, result_to_params


def test_optimized_weights_move_and_holdout_log_loss_is_no_worse() -> None:
    rows = _time_split_fixture()
    train_rows = [row for row in rows if row.season in {"2223", "2324"}]
    holdout_rows = [row for row in rows if row.season == "2425"]

    result = optimize_weights(train_rows)
    weights, rho, base_home_goals, base_away_goals = result_to_params(result)

    default_holdout = log_loss_for_rows(
        holdout_rows,
        weights=DEFAULT_WEIGHTS,
        rho=DEFAULT_DIXON_COLES_RHO,
        base_home_goals=BASE_HOME_GOALS,
        base_away_goals=BASE_AWAY_GOALS,
    )
    optimized_holdout = log_loss_for_rows(
        holdout_rows,
        weights=weights,
        rho=rho,
        base_home_goals=base_home_goals,
        base_away_goals=base_away_goals,
    )

    assert np.max(np.abs(weights - DEFAULT_WEIGHTS)) > 1e-6
    assert optimized_holdout <= default_holdout


def _time_split_fixture() -> list[TrainingRow]:
    rows: list[TrainingRow] = []
    for season, repeats in (("2223", 5), ("2324", 5), ("2425", 3)):
        for _ in range(repeats):
            rows.extend(
                [
                    _row([0.42, 0.38, 0.36, 0.32, -0.18, -0.16, -0.14, -0.10], "home", season),
                    _row([0.36, 0.34, 0.32, 0.28, -0.14, -0.12, -0.10, -0.08], "home", season),
                    _row([-0.24, -0.22, -0.20, -0.18, 0.34, 0.32, 0.30, 0.26], "away", season),
                    _row([0.02, 0.01, 0.0, 0.0, 0.02, 0.01, 0.0, 0.0], "draw", season),
                ]
            )
    return rows


def _row(signal_values: list[float], label: str, season: str) -> TrainingRow:
    feature_vector = np.zeros(len(DEFAULT_WEIGHTS), dtype=float)
    feature_vector[: len(signal_values)] = np.array(signal_values, dtype=float)
    feature_vector[20] = 1.0
    home_goals, away_goals = {
        "home": (2, 0),
        "draw": (1, 1),
        "away": (0, 2),
    }[label]
    return TrainingRow(
        feature_vector=feature_vector,
        label=label,
        home_goals=home_goals,
        away_goals=away_goals,
        season=season,
    )
