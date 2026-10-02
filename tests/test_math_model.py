from __future__ import annotations

from pathlib import Path

import numpy as np

from ml.evaluate import LABELS, load_rows, model_probabilities
from ml.math_model import (
    DEFAULT_WEIGHTS,
    FEATURE_NAMES,
    component_scores,
    dixon_coles_score_matrix,
    entropy_confidence,
    expected_goals,
    modal_scoreline,
    poisson_outcome_probabilities,
    predict_outcome,
)


def test_predict_outcome_probabilities_are_normalized_and_bounded() -> None:
    prediction = predict_outcome(_feature_vector())

    assert round(sum(prediction.probabilities.values()), 6) == 1.0
    assert all(0 <= probability <= 1 for probability in prediction.probabilities.values())


def test_expected_goals_are_always_positive() -> None:
    feature_vector = _feature_vector()
    lambdas = expected_goals(feature_vector, component_scores(feature_vector))

    assert lambdas[0] > 0
    assert lambdas[1] > 0


def test_confidence_is_always_within_declared_bounds() -> None:
    balanced = entropy_confidence({"home": 0.34, "draw": 0.33, "away": 0.33})
    decisive = entropy_confidence({"home": 0.82, "draw": 0.1, "away": 0.08})
    missing_data = entropy_confidence(
        {"home": 0.82, "draw": 0.1, "away": 0.08},
        missing_critical_data=True,
    )

    assert 0.25 <= balanced <= 0.95
    assert 0.25 <= decisive <= 0.95
    assert 0.25 <= missing_data <= 0.95
    assert decisive > balanced
    assert missing_data < decisive


def test_increasing_home_attack_increases_home_win_probability() -> None:
    baseline = _feature_vector()
    stronger_home_attack = baseline.copy()
    stronger_home_attack[FEATURE_NAMES.index("home_attack_goals")] += 0.5
    stronger_home_attack[FEATURE_NAMES.index("home_attack_xg")] += 0.5

    baseline_prediction = predict_outcome(baseline)
    stronger_prediction = predict_outcome(stronger_home_attack)

    assert stronger_prediction.probabilities["home"] > baseline_prediction.probabilities["home"]


def test_increasing_away_defense_reduces_home_expected_goals_and_home_win_probability() -> None:
    baseline = _feature_vector()
    stronger_away_defense = baseline.copy()
    stronger_away_defense[FEATURE_NAMES.index("away_defense_goals_allowed")] += 0.5
    stronger_away_defense[FEATURE_NAMES.index("away_defense_xga")] += 0.5

    baseline_prediction = predict_outcome(baseline)
    stronger_defense_prediction = predict_outcome(stronger_away_defense)

    assert stronger_defense_prediction.expected_home_goals < baseline_prediction.expected_home_goals
    assert stronger_defense_prediction.probabilities["home"] < baseline_prediction.probabilities["home"]


def test_poisson_probabilities_remain_normalized_across_extreme_lambdas() -> None:
    for home_lambda, away_lambda in [(0.05, 0.05), (0.2, 4.5), (5.0, 0.3), (6.5, 6.5)]:
        probabilities = poisson_outcome_probabilities(home_lambda, away_lambda)

        assert round(sum(probabilities.values()), 6) == 1.0
        assert all(0 <= probability <= 1 for probability in probabilities.values())


def test_dixon_coles_adjusts_only_low_score_cells_against_standard_poisson() -> None:
    home_lambda = 1.2
    away_lambda = 1.0
    standard_matrix = dixon_coles_score_matrix(home_lambda, away_lambda, rho=0.0)
    adjusted_matrix = dixon_coles_score_matrix(home_lambda, away_lambda, rho=-0.12)

    assert adjusted_matrix[0, 0] > standard_matrix[0, 0]
    assert adjusted_matrix[1, 1] > standard_matrix[1, 1]
    assert adjusted_matrix[1, 0] < standard_matrix[1, 0]
    assert adjusted_matrix[0, 1] < standard_matrix[0, 1]
    assert adjusted_matrix[2, 2] == standard_matrix[2, 2]


def test_modal_scoreline_uses_most_probable_dixon_coles_cell() -> None:
    assert modal_scoreline(1.6, 0.6) == (1, 0)


def test_weight_vector_matches_feature_contract() -> None:
    assert len(DEFAULT_WEIGHTS) == len(FEATURE_NAMES)


def test_training_set_class_rates_are_calibrated_within_two_points() -> None:
    rows = load_rows(Path(__file__).resolve().parents[1] / "data" / "engineered_matches.csv")
    predictions = [model_probabilities(row) for row in rows]

    for label_index, label in enumerate(LABELS):
        predicted_rate = sum(probabilities[label_index] for probabilities in predictions) / len(predictions)
        observed_rate = sum(1 for row in rows if row.label == label) / len(rows)

        assert abs(predicted_rate - observed_rate) <= 0.02


def _feature_vector() -> np.ndarray:
    values = np.zeros(len(FEATURE_NAMES), dtype=float)
    values[FEATURE_NAMES.index("home_attack_form")] = 0.16
    values[FEATURE_NAMES.index("home_attack_goals")] = 0.22
    values[FEATURE_NAMES.index("home_attack_xg")] = 0.18
    values[FEATURE_NAMES.index("home_attack_squad")] = 0.3
    values[FEATURE_NAMES.index("away_attack_form")] = 0.08
    values[FEATURE_NAMES.index("away_attack_goals")] = 0.12
    values[FEATURE_NAMES.index("away_attack_xg")] = 0.1
    values[FEATURE_NAMES.index("away_attack_squad")] = 0.2
    values[FEATURE_NAMES.index("home_defense_form")] = 0.12
    values[FEATURE_NAMES.index("home_defense_goals_allowed")] = 0.16
    values[FEATURE_NAMES.index("home_defense_xga")] = 0.14
    values[FEATURE_NAMES.index("home_defense_squad")] = 0.3
    values[FEATURE_NAMES.index("away_defense_form")] = 0.02
    values[FEATURE_NAMES.index("away_defense_goals_allowed")] = -0.1
    values[FEATURE_NAMES.index("away_defense_xga")] = -0.08
    values[FEATURE_NAMES.index("away_defense_squad")] = 0.2
    values[FEATURE_NAMES.index("h2h_home_edge")] = 0.04
    values[FEATURE_NAMES.index("home_advantage")] = 1.0
    return values
