from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np

try:
    from .math_model import FEATURE_NAMES, predict_outcome
except ImportError:
    from math_model import FEATURE_NAMES, predict_outcome


LEAGUE_AVG_GOALS_FOR = 1.35
LEAGUE_AVG_GOALS_AGAINST = 1.35
LEAGUE_AVG_XG = 1.35
LEAGUE_AVG_XGA = 1.35
NEUTRAL_FORM = 0.5
NEUTRAL_SQUAD_RATING = 75.0


@dataclass(frozen=True)
class MatchFeatures:
    home_recent_form_score: float
    away_recent_form_score: float
    h2h_win_rate_home: float
    home_avg_goals_scored: float
    away_avg_goals_conceded: float
    home_squad_fifa_avg: float
    away_squad_fifa_avg: float
    home_key_player_out: bool
    away_key_player_out: bool
    home_days_since_last_match: int
    away_days_since_last_match: int
    home_xg_per_game_rolling: float | None
    away_xga_per_game_rolling: float | None
    minute: int | None = None
    home_goals: int | None = None
    away_goals: int | None = None


@dataclass(frozen=True)
class Prediction:
    home_win: float
    draw: float
    away_win: float
    confidence_score: float
    predicted_scoreline: str
    upset_alert: bool
    insufficient_data: bool
    drivers: list[str]
    model_backend: str


def _normalize(values: tuple[float, float, float]) -> tuple[float, float, float]:
    total = sum(values)
    if total <= 0:
        return (0.3333, 0.3334, 0.3333)
    return tuple(round(value / total, 4) for value in values)


def predict_match(features: MatchFeatures) -> Prediction:
    missing_advanced = (
        features.home_xg_per_game_rolling is None
        or features.away_xga_per_game_rolling is None
    )
    feature_vector = build_feature_vector(features)
    model_prediction = predict_outcome(feature_vector, missing_critical_data=missing_advanced)

    home_win, draw, away_win = _normalize(
        (
            model_prediction.probabilities.get("home", 0.0),
            model_prediction.probabilities.get("draw", 0.0),
            model_prediction.probabilities.get("away", 0.0),
        )
    )
    predicted_scoreline = f"{round(model_prediction.expected_home_goals)}-{round(model_prediction.expected_away_goals)}"
    underdog_win_prob = min(home_win, away_win)

    return Prediction(
        home_win=home_win,
        draw=draw,
        away_win=away_win,
        confidence_score=model_prediction.confidence_score,
        predicted_scoreline=predicted_scoreline,
        upset_alert=underdog_win_prob > 0.35,
        insufficient_data=missing_advanced,
        drivers=_drivers(
            feature_vector=feature_vector,
            missing_advanced=missing_advanced,
            model_backend=model_prediction.backend,
        ),
        model_backend=model_prediction.backend,
    )


def build_feature_vector(features: MatchFeatures) -> np.ndarray:
    """Build transparent football features for attack/defense lambdas.

    The API currently provides a compact set of match features. The home attack
    and away defense are directly observed from goals scored, xG, goals conceded,
    and xGA. The away attack and home defense are conservative proxies from form
    and squad strength until richer upstream data is added.
    """
    home_form = _centered_form(features.home_recent_form_score)
    away_form = _centered_form(features.away_recent_form_score)
    home_squad = _centered_squad(features.home_squad_fifa_avg)
    away_squad = _centered_squad(features.away_squad_fifa_avg)
    home_xg = _rate_edge(features.home_xg_per_game_rolling, LEAGUE_AVG_XG, scale=3.0)
    away_xga_resistance = _rate_edge(
        LEAGUE_AVG_XGA,
        features.away_xga_per_game_rolling,
        scale=3.0,
    ) if features.away_xga_per_game_rolling is not None else 0.0

    # Directly observed from the current schema.
    home_attack_goals = _rate_edge(features.home_avg_goals_scored, LEAGUE_AVG_GOALS_FOR, scale=3.0)
    away_defense_goals_allowed = _rate_edge(LEAGUE_AVG_GOALS_AGAINST, features.away_avg_goals_conceded, scale=3.0)

    # Transparent proxies, not learned hidden values. These keep the four-score
    # model functional with the existing contract and should be replaced by true
    # away-scoring/home-conceding rolling stats when those fields are available.
    away_attack_goals = _clamp(away_form * 0.65 + away_squad * 0.35, -0.6, 0.6)
    away_attack_xg = _clamp(away_form * 0.7 + away_squad * 0.3, -0.6, 0.6)
    home_defense_goals_allowed = _clamp(home_form * 0.45 + home_squad * 0.55, -0.6, 0.6)
    home_defense_xga = _clamp(home_form * 0.35 + home_squad * 0.65, -0.6, 0.6)

    h2h_home_edge = features.h2h_win_rate_home - 0.5
    home_availability = -0.5 if features.home_key_player_out else 0.0
    away_availability = -0.5 if features.away_key_player_out else 0.0
    fatigue_edge = _fatigue_edge(features.home_days_since_last_match, features.away_days_since_last_match)
    home_advantage = 1.0

    live_goal_state = 0.0
    live_time_pressure = 0.0
    if features.minute is not None and features.home_goals is not None and features.away_goals is not None:
        live_goal_state = float(features.home_goals - features.away_goals)
        live_time_pressure = _time_pressure(features.minute)

    return np.array(
        [
            home_form,
            home_attack_goals,
            home_xg,
            home_squad,
            away_form,
            away_attack_goals,
            away_attack_xg,
            away_squad,
            home_form,
            home_defense_goals_allowed,
            home_defense_xga,
            home_squad,
            away_form,
            away_defense_goals_allowed,
            away_xga_resistance,
            away_squad,
            h2h_home_edge,
            home_availability,
            away_availability,
            fatigue_edge,
            home_advantage,
            live_goal_state,
            live_time_pressure,
        ],
        dtype=float,
    )


def _fatigue_edge(home_days: int, away_days: int) -> float:
    """Non-linear rest edge with full recovery at five days.

    The recovery curve is steep from two to three days and flatter from four to
    five days. This mirrors football scheduling: extreme short rest is costly,
    while extra rest after normal recovery adds much less.
    """
    home_recovery = _recovery_score(home_days)
    away_recovery = _recovery_score(away_days)
    return home_recovery - away_recovery


def _recovery_score(days: int) -> float:
    capped_days = _clamp(float(days), 0.0, 5.0)
    return 1.0 - exp(-0.9 * capped_days)


def _time_pressure(minute: int) -> float:
    """Exponential live-match pressure.

    Minute 20 should barely move the model. Minute 80 should matter a lot,
    especially when one team is trailing, so the curve accelerates late.
    """
    normalized_minute = _clamp(float(minute), 0.0, 100.0) / 100
    return (exp(3.2 * normalized_minute) - 1.0) / (exp(3.2) - 1.0)


def _centered_form(value: float) -> float:
    return _clamp(float(value) - NEUTRAL_FORM, -0.5, 0.5)


def _centered_squad(value: float) -> float:
    return _clamp((float(value) - NEUTRAL_SQUAD_RATING) / 20, -0.8, 0.8)


def _rate_edge(value: float | None, baseline: float, *, scale: float) -> float:
    if value is None:
        return 0.0
    return _clamp((float(value) - baseline) / scale, -0.8, 0.8)


def _drivers(
    *,
    feature_vector: np.ndarray,
    missing_advanced: bool,
    model_backend: str,
) -> list[str]:
    values = {name: float(feature_vector[index]) for index, name in enumerate(FEATURE_NAMES)}
    attack_edge = (
        values["home_attack_form"]
        + values["home_attack_goals"]
        + values["home_attack_xg"]
        - values["away_attack_form"]
        - values["away_attack_goals"]
        - values["away_attack_xg"]
    )
    defense_edge = (
        values["home_defense_goals_allowed"]
        + values["home_defense_xga"]
        - values["away_defense_goals_allowed"]
        - values["away_defense_xga"]
    )
    candidates = [
        (abs(attack_edge), "attacking profile favors the home side" if attack_edge >= 0 else "attacking profile favors the away side"),
        (abs(defense_edge), "defensive resistance favors the home side" if defense_edge >= 0 else "defensive resistance favors the away side"),
        (abs(values["h2h_home_edge"]), "head-to-head history is influencing the forecast"),
        (abs(values["fatigue_edge"]), "non-linear rest differential is part of the model signal"),
        (abs(values["live_time_pressure"]), "live time pressure is reshaping expected goals"),
    ]
    ranked = [text for _, text in sorted(candidates, reverse=True)[:3]]
    ranked.append(f"outcome probabilities are produced by {model_backend}")
    if missing_advanced:
        ranked.append("advanced xG inputs are incomplete, so entropy confidence is penalized")
    return ranked


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(max(value, minimum), maximum)
