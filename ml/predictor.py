from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np

try:
    from .math_model import FEATURE_NAMES, modal_scoreline, predict_outcome, remaining_expected_goals
    from .market_blend import blend_probabilities, load_market_blend_weight
    from .calibration import calibrate_probabilities, confidence_from_reliability, load_calibration_artifact, upset_threshold
except ImportError:
    from math_model import FEATURE_NAMES, modal_scoreline, predict_outcome, remaining_expected_goals
    from market_blend import blend_probabilities, load_market_blend_weight
    from calibration import calibrate_probabilities, confidence_from_reliability, load_calibration_artifact, upset_threshold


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
    home_venue_goals_scored_rolling: float | None = None
    home_venue_goals_conceded_rolling: float | None = None
    away_venue_goals_scored_rolling: float | None = None
    away_venue_goals_conceded_rolling: float | None = None
    home_venue_shots_for_rolling: float | None = None
    home_venue_shots_against_rolling: float | None = None
    away_venue_shots_for_rolling: float | None = None
    away_venue_shots_against_rolling: float | None = None
    squad_ratings_informative: bool | None = None
    key_player_data_informative: bool | None = None
    home_team_attack_rating: float | None = None
    home_team_defense_rating: float | None = None
    away_team_attack_rating: float | None = None
    away_team_defense_rating: float | None = None
    team_ratings_informative: bool | None = None
    market_home_probability: float | None = None
    market_draw_probability: float | None = None
    market_away_probability: float | None = None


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
    model_vs_market_divergence: dict[str, float] | None = None


def _normalize(values: tuple[float, float, float]) -> tuple[float, float, float]:
    total = sum(values)
    if total <= 0:
        return (0.3333, 0.3334, 0.3333)
    return tuple(round(value / total, 4) for value in values)


def predict_match(
    features: MatchFeatures,
    *,
    apply_market_blend: bool = True,
    market_blend_weight: float | None = None,
    apply_calibration: bool = True,
) -> Prediction:
    missing_advanced = (
        features.home_xg_per_game_rolling is None
        or features.away_xga_per_game_rolling is None
        or features.team_ratings_informative is False
        or any(
            rating is None
            for rating in (
                features.home_team_attack_rating,
                features.home_team_defense_rating,
                features.away_team_attack_rating,
                features.away_team_defense_rating,
            )
        )
    )
    feature_vector = build_feature_vector(features)
    model_prediction = predict_outcome(feature_vector, missing_critical_data=missing_advanced)
    calibration_artifact = load_calibration_artifact() if apply_calibration else None

    model_probabilities = _normalize(
        (
            model_prediction.probabilities.get("home", 0.0),
            model_prediction.probabilities.get("draw", 0.0),
            model_prediction.probabilities.get("away", 0.0),
        )
    )
    model_probabilities = calibrate_probabilities(model_probabilities, calibration_artifact)
    market_probabilities = _market_probabilities(features)
    blend_weight = load_market_blend_weight() if market_blend_weight is None else market_blend_weight
    if apply_market_blend and market_probabilities is not None and blend_weight > 0:
        probabilities = blend_probabilities(model_probabilities, market_probabilities, blend_weight)
    else:
        probabilities = model_probabilities
    home_win, draw, away_win = _normalize(probabilities)
    remaining_home_goals, remaining_away_goals = remaining_expected_goals(
        feature_vector,
        model_prediction.component_scores,
    )
    modal_home_goals, modal_away_goals = modal_scoreline(
        remaining_home_goals,
        remaining_away_goals,
        rho=model_prediction.rho,
        home_goal_offset=features.home_goals or 0,
        away_goal_offset=features.away_goals or 0,
    )
    predicted_scoreline = f"{modal_home_goals}-{modal_away_goals}"
    underdog_win_prob = min(model_probabilities[0], model_probabilities[2])
    confidence_score = (
        confidence_from_reliability(
            model_probabilities,
            calibration_artifact,
            missing_data=missing_advanced,
        )
        if calibration_artifact
        else model_prediction.confidence_score
    )

    return Prediction(
        home_win=home_win,
        draw=draw,
        away_win=away_win,
        confidence_score=confidence_score,
        predicted_scoreline=predicted_scoreline,
        upset_alert=underdog_win_prob > upset_threshold(calibration_artifact),
        insufficient_data=missing_advanced,
        drivers=_drivers(
            feature_vector=feature_vector,
            missing_advanced=missing_advanced,
            model_backend=model_prediction.backend,
            features=features,
        ),
        model_backend=model_prediction.backend,
        model_vs_market_divergence=(
            {
                "home": round(model_probabilities[0] - market_probabilities[0], 4),
                "draw": round(model_probabilities[1] - market_probabilities[1], 4),
                "away": round(model_probabilities[2] - market_probabilities[2], 4),
            }
            if market_probabilities is not None
            else None
        ),
    )


def build_feature_vector(features: MatchFeatures) -> np.ndarray:
    """Build transparent football features for attack/defense lambdas.

    Venue splits provide the away attack and home defence signals where present.
    Older API callers remain supported through the former proxy fallback.
    """
    home_form = _centered_form(features.home_recent_form_score)
    away_form = _centered_form(features.away_recent_form_score)
    squad_is_placeholder = features.squad_ratings_informative is False or (
        features.home_squad_fifa_avg is None
        or features.away_squad_fifa_avg is None
        or (features.home_squad_fifa_avg == NEUTRAL_SQUAD_RATING and features.away_squad_fifa_avg == NEUTRAL_SQUAD_RATING)
    )
    home_squad = 0.0 if squad_is_placeholder else _centered_squad(features.home_squad_fifa_avg)
    away_squad = 0.0 if squad_is_placeholder else _centered_squad(features.away_squad_fifa_avg)
    home_xg = _rate_edge(features.home_xg_per_game_rolling, LEAGUE_AVG_XG, scale=3.0)
    away_xga_resistance = _rate_edge(
        LEAGUE_AVG_XGA,
        features.away_xga_per_game_rolling,
        scale=3.0,
    ) if features.away_xga_per_game_rolling is not None else 0.0

    # Directly observed from the current schema.
    home_attack_goals = _rate_edge(features.home_avg_goals_scored, LEAGUE_AVG_GOALS_FOR, scale=3.0)
    away_defense_goals_allowed = _rate_edge(LEAGUE_AVG_GOALS_AGAINST, features.away_avg_goals_conceded, scale=3.0)

    away_attack_goals = (
        _rate_edge(features.away_venue_goals_scored_rolling, LEAGUE_AVG_GOALS_FOR, scale=3.0)
        if features.away_venue_goals_scored_rolling is not None
        else _clamp(away_form * 0.65 + away_squad * 0.35, -0.6, 0.6)
    )
    away_attack_xg = (
        _rate_edge(features.away_venue_shots_for_rolling, 13.0, scale=20.0)
        if features.away_venue_shots_for_rolling is not None
        else _clamp(away_form * 0.7 + away_squad * 0.3, -0.6, 0.6)
    )
    home_defense_goals_allowed = (
        _rate_edge(LEAGUE_AVG_GOALS_AGAINST, features.home_venue_goals_conceded_rolling, scale=3.0)
        if features.home_venue_goals_conceded_rolling is not None
        else _clamp(home_form * 0.45 + home_squad * 0.55, -0.6, 0.6)
    )
    home_defense_xga = (
        _rate_edge(12.0, features.home_venue_shots_against_rolling, scale=20.0)
        if features.home_venue_shots_against_rolling is not None
        else _clamp(home_form * 0.35 + home_squad * 0.65, -0.6, 0.6)
    )

    h2h_home_edge = features.h2h_win_rate_home - 0.5
    availability_observed = features.key_player_data_informative is not False
    home_availability = -0.5 if availability_observed and features.home_key_player_out else 0.0
    away_availability = -0.5 if availability_observed and features.away_key_player_out else 0.0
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
            0.0,
            home_defense_goals_allowed,
            home_defense_xga,
            home_squad,
            0.0,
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
            _rating_or_zero(features.home_team_attack_rating),
            _rating_or_zero(features.home_team_defense_rating),
            _rating_or_zero(features.away_team_attack_rating),
            _rating_or_zero(features.away_team_defense_rating),
            float(features.home_goals or 0),
            float(features.away_goals or 0),
        ],
        dtype=float,
    )


def _fatigue_edge(home_days: int, away_days: int) -> float:
    """Non-linear rest edge with full recovery at five days.

    The recovery curve is steep from two to three days and flatter from four to
    five days. This mirrors football scheduling: extreme short rest is costly,
    while extra rest after normal recovery adds much less.
    """
    if home_days > 30 or away_days > 30:
        return 0.0
    home_recovery = _recovery_score(home_days)
    away_recovery = _recovery_score(away_days)
    return home_recovery - away_recovery


def _recovery_score(days: int) -> float:
    capped_days = _clamp(float(days), 0.0, 7.0)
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
    features: MatchFeatures,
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
    if features.squad_ratings_informative is False or _squad_is_placeholder(feature_vector):
        ranked.append("squad rating signal is unavailable or constant and was set to zero")
    if features.key_player_data_informative is False:
        ranked.append("key-player availability is not observed and was set to zero")
    if features.team_ratings_informative is False or any(
        rating is None
        for rating in (
            features.home_team_attack_rating,
            features.home_team_defense_rating,
            features.away_team_attack_rating,
            features.away_team_defense_rating,
        )
    ):
        ranked.append("team attack/defence ratings are unavailable for this fixture")
    ranked.append(f"outcome probabilities are produced by {model_backend}")
    if missing_advanced:
        ranked.append("advanced xG inputs are incomplete, so entropy confidence is penalized")
    return ranked


def _squad_is_placeholder(feature_vector: np.ndarray) -> bool:
    return not np.any(feature_vector[[3, 7, 11, 15]])


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(max(value, minimum), maximum)


def _rating_or_zero(value: float | None) -> float:
    return 0.0 if value is None else _clamp(float(value), -1.5, 1.5)


def _market_probabilities(features: MatchFeatures) -> tuple[float, float, float] | None:
    values = (
        features.market_home_probability,
        features.market_draw_probability,
        features.market_away_probability,
    )
    if any(value is None for value in values):
        return None
    return tuple(float(value) for value in values)  # type: ignore[return-value]
