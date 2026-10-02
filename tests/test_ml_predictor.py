from __future__ import annotations

from ml.math_model import dixon_coles_tau, entropy_confidence, poisson_outcome_probabilities
from ml.predictor import MatchFeatures, predict_match


def test_predict_match_preserves_probability_contract() -> None:
    prediction = predict_match(_features())

    assert round(prediction.home_win + prediction.draw + prediction.away_win, 3) == 1.0
    assert 0 <= prediction.home_win <= 1
    assert 0 <= prediction.draw <= 1
    assert 0 <= prediction.away_win <= 1
    assert prediction.predicted_scoreline
    assert prediction.model_backend
    assert any("outcome probabilities" in driver for driver in prediction.drivers)


def test_live_state_changes_prediction() -> None:
    baseline = predict_match(_features())
    live = predict_match(_features(minute=75, home_goals=2, away_goals=0))

    assert live.home_win > baseline.home_win


def test_poisson_model_is_normalized() -> None:
    probabilities = poisson_outcome_probabilities(1.6, 1.1)

    assert round(sum(probabilities.values()), 3) == 1.0
    assert probabilities["home"] > probabilities["away"]


def test_dixon_coles_negative_rho_increases_low_score_draw_cells() -> None:
    assert dixon_coles_tau(0, 0, 1.2, 1.0, -0.12) > 1
    assert dixon_coles_tau(1, 1, 1.2, 1.0, -0.12) > 1
    assert dixon_coles_tau(1, 0, 1.2, 1.0, -0.12) < 1


def test_entropy_confidence_penalizes_uncertainty_and_missing_data() -> None:
    uncertain = entropy_confidence({"home": 0.3333, "draw": 0.3334, "away": 0.3333})
    decisive = entropy_confidence({"home": 0.8, "draw": 0.12, "away": 0.08})
    penalized = entropy_confidence({"home": 0.8, "draw": 0.12, "away": 0.08}, missing_critical_data=True)

    assert decisive > uncertain
    assert penalized < decisive


def _features(**overrides: object) -> MatchFeatures:
    values = {
        "home_recent_form_score": 0.78,
        "away_recent_form_score": 0.63,
        "h2h_win_rate_home": 0.54,
        "home_avg_goals_scored": 2.0,
        "away_avg_goals_conceded": 1.2,
        "home_squad_fifa_avg": 84.8,
        "away_squad_fifa_avg": 82.1,
        "home_key_player_out": False,
        "away_key_player_out": True,
        "home_days_since_last_match": 6,
        "away_days_since_last_match": 4,
        "home_xg_per_game_rolling": 1.92,
        "away_xga_per_game_rolling": 1.25,
        "minute": None,
        "home_goals": None,
        "away_goals": None,
    }
    values.update(overrides)
    return MatchFeatures(**values)
