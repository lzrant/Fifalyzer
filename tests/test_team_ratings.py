from __future__ import annotations

from datetime import date, timedelta

from ml.math_model import predict_outcome
from ml.predictor import MatchFeatures, build_feature_vector, predict_match
from ml.team_ratings import TeamMatch, TeamRating, ratings_as_of


def test_ratings_as_of_excludes_same_day_and_future_results() -> None:
    history = [
        TeamMatch(date(2024, 1, 1), "A", "B", 2, 0),
        TeamMatch(date(2024, 1, 8), "A", "C", 2, 0),
        TeamMatch(date(2024, 1, 15), "D", "A", 0, 1),
        TeamMatch(date(2024, 2, 1), "A", "E", 9, 0),
    ]
    same_day_changed = [*history[:3], TeamMatch(date(2024, 2, 1), "A", "E", 0, 9)]
    future_changed = [*history, TeamMatch(date(2024, 2, 8), "A", "F", 0, 9)]

    original = ratings_as_of(history, date(2024, 2, 1))
    changed_same_day = ratings_as_of(same_day_changed, date(2024, 2, 1))
    changed_future = ratings_as_of(future_changed, date(2024, 2, 1))

    assert original == changed_same_day == changed_future


def test_strong_attack_history_increases_home_expected_goals() -> None:
    matches = []
    for index in range(6):
        kickoff = date(2024, 1, 1) + timedelta(days=index * 7)
        matches.append(TeamMatch(kickoff, "Strong", "Opponent", 4, 0))
        matches.append(TeamMatch(kickoff + timedelta(days=1), "Opponent", "Other", 0, 1))

    ratings = ratings_as_of(matches, date(2024, 4, 1))
    strong = ratings["Strong"]
    neutral = TeamRating()
    strong_features = _features(
        home_team_attack_rating=strong.attack,
        home_team_defense_rating=strong.defence,
        away_team_attack_rating=neutral.attack,
        away_team_defense_rating=neutral.defence,
        team_ratings_informative=True,
    )
    neutral_features = _features(
        home_team_attack_rating=0.0,
        home_team_defense_rating=0.0,
        away_team_attack_rating=0.0,
        away_team_defense_rating=0.0,
        team_ratings_informative=True,
    )

    strong_prediction = predict_outcome(build_feature_vector(strong_features))
    neutral_prediction = predict_outcome(build_feature_vector(neutral_features))

    assert strong.attack > 0
    assert strong_prediction.expected_home_goals > neutral_prediction.expected_home_goals


def test_insufficient_team_history_uses_zero_rating_and_flags_missing_data() -> None:
    prediction = predict_match(_features(
        home_team_attack_rating=0.0,
        home_team_defense_rating=0.0,
        away_team_attack_rating=0.0,
        away_team_defense_rating=0.0,
        team_ratings_informative=False,
    ))

    assert prediction.insufficient_data is True
    assert any("team attack/defence ratings" in driver for driver in prediction.drivers)


def _features(**overrides: object) -> MatchFeatures:
    values = {
        "home_recent_form_score": 0.5,
        "away_recent_form_score": 0.5,
        "h2h_win_rate_home": 0.5,
        "home_avg_goals_scored": 1.35,
        "away_avg_goals_conceded": 1.35,
        "home_squad_fifa_avg": 75.0,
        "away_squad_fifa_avg": 75.0,
        "home_key_player_out": False,
        "away_key_player_out": False,
        "home_days_since_last_match": 5,
        "away_days_since_last_match": 5,
        "home_xg_per_game_rolling": 1.35,
        "away_xga_per_game_rolling": 1.35,
        "home_team_attack_rating": 0.0,
        "home_team_defense_rating": 0.0,
        "away_team_attack_rating": 0.0,
        "away_team_defense_rating": 0.0,
        "team_ratings_informative": True,
    }
    values.update(overrides)
    return MatchFeatures(**values)
