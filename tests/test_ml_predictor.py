from __future__ import annotations

import numpy as np

from ml.math_model import dixon_coles_tau, entropy_confidence, poisson_outcome_probabilities
from ml.predictor import MatchFeatures, _fatigue_edge, _recovery_score, build_feature_vector, predict_match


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


def test_live_probability_path_offsets_remaining_goals_by_current_score() -> None:
    baseline = predict_match(_features())
    minute_zero = predict_match(_features(minute=0, home_goals=0, away_goals=0))
    two_nil_at_75 = predict_match(_features(minute=75, home_goals=2, away_goals=0))
    one_nil_at_90 = predict_match(_features(minute=90, home_goals=1, away_goals=0))

    assert (minute_zero.home_win, minute_zero.draw, minute_zero.away_win) == (
        baseline.home_win,
        baseline.draw,
        baseline.away_win,
    )
    assert two_nil_at_75.home_win > baseline.home_win
    assert one_nil_at_90.home_win > 0.9
    assert round(one_nil_at_90.home_win + one_nil_at_90.draw + one_nil_at_90.away_win, 6) == 1.0


def test_recovery_uses_seven_day_cap_and_neutralizes_large_data_gaps() -> None:
    assert _recovery_score(7) == _recovery_score(30)
    assert _fatigue_edge(813, 5) == 0.0
    assert _fatigue_edge(5, 813) == 0.0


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


def test_venue_stats_replace_form_proxies_without_duplicating_form() -> None:
    features = _features(
        home_venue_goals_conceded_rolling=2.4,
        home_venue_shots_against_rolling=17.0,
        away_venue_goals_scored_rolling=2.1,
        away_venue_shots_for_rolling=16.0,
    )
    vector = build_feature_vector(features)

    assert vector[5] > 0
    assert vector[6] > 0
    assert vector[9] < 0
    assert vector[10] < 0
    assert vector[8] == vector[12] == 0
    assert vector[0] != 0 and vector[4] != 0


def test_venue_stats_are_independent_of_form_when_available() -> None:
    venue_features = _features(
        home_recent_form_score=0.1,
        away_recent_form_score=0.9,
        home_venue_goals_conceded_rolling=2.4,
        home_venue_shots_against_rolling=17.0,
        away_venue_goals_scored_rolling=2.1,
        away_venue_shots_for_rolling=16.0,
    )
    changed_form = _features(
        home_recent_form_score=0.9,
        away_recent_form_score=0.1,
        home_venue_goals_conceded_rolling=2.4,
        home_venue_shots_against_rolling=17.0,
        away_venue_goals_scored_rolling=2.1,
        away_venue_shots_for_rolling=16.0,
    )

    first = build_feature_vector(venue_features)
    second = build_feature_vector(changed_form)

    assert np.array_equal(first[[5, 6, 9, 10]], second[[5, 6, 9, 10]])


def test_missing_venue_stats_use_legacy_proxy_fallback() -> None:
    features = _features(
        home_venue_goals_conceded_rolling=None,
        home_venue_shots_against_rolling=None,
        away_venue_goals_scored_rolling=None,
        away_venue_shots_for_rolling=None,
    )
    vector = build_feature_vector(features)

    assert vector[5] != 0
    assert vector[6] != 0
    assert vector[9] != 0
    assert vector[10] != 0


def test_uninformative_squad_and_availability_signals_are_zero_and_reported() -> None:
    features = _features(
        home_squad_fifa_avg=75.0,
        away_squad_fifa_avg=75.0,
        home_key_player_out=True,
        away_key_player_out=True,
        key_player_data_informative=False,
    )
    vector = build_feature_vector(features)
    prediction = predict_match(features)

    assert all(vector[index] == 0 for index in (3, 7, 11, 15, 17, 18))
    assert any("squad rating" in driver for driver in prediction.drivers)
    assert any("key-player availability" in driver for driver in prediction.drivers)


def test_market_blend_endpoints_and_divergence() -> None:
    features = _features(
        market_home_probability=0.2,
        market_draw_probability=0.3,
        market_away_probability=0.5,
    )

    model = predict_match(features, market_blend_weight=0.0)
    market = predict_match(features, market_blend_weight=1.0)

    assert (model.home_win, model.draw, model.away_win) != (market.home_win, market.draw, market.away_win)
    assert (market.home_win, market.draw, market.away_win) == (0.2, 0.3, 0.5)
    assert round(market.home_win + market.draw + market.away_win, 6) == 1.0
    assert model.model_vs_market_divergence is not None


def test_confidence_decreases_when_xg_inputs_are_missing(monkeypatch, tmp_path) -> None:
    from ml.calibration import save_calibration_artifact

    calibration_path = tmp_path / "calibration.json"
    save_calibration_artifact(
        {
            "temperature": 1.0,
            "reliability_bins": {
                label: [{"lower": 0.0, "upper": 1.0, "observed_rate": 1.0}]
                for label in ("home", "draw", "away")
            },
            "upset_threshold": 0.35,
        },
        calibration_path,
    )
    monkeypatch.setenv("FUTLYZER_CALIBRATION_PARAMS", str(calibration_path))
    complete = predict_match(_features(
        home_team_attack_rating=0.0,
        home_team_defense_rating=0.0,
        away_team_attack_rating=0.0,
        away_team_defense_rating=0.0,
        team_ratings_informative=True,
    ))
    missing = predict_match(_features(
        home_xg_per_game_rolling=None,
        away_xga_per_game_rolling=None,
        home_team_attack_rating=0.0,
        home_team_defense_rating=0.0,
        away_team_attack_rating=0.0,
        away_team_defense_rating=0.0,
        team_ratings_informative=True,
    ))

    assert missing.confidence_score < complete.confidence_score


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
