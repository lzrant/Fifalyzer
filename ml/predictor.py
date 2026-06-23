from __future__ import annotations

from dataclasses import dataclass
from math import exp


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


def _sigmoid(value: float) -> float:
    return 1 / (1 + exp(-value))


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
    xg_edge = 0.0 if missing_advanced else (
        features.home_xg_per_game_rolling - features.away_xga_per_game_rolling
    )
    form_edge = features.home_recent_form_score - features.away_recent_form_score
    squad_edge = (features.home_squad_fifa_avg - features.away_squad_fifa_avg) / 10
    h2h_edge = features.h2h_win_rate_home - 0.5
    goal_edge = (
        features.home_avg_goals_scored - features.away_avg_goals_conceded
    ) / 3
    availability_edge = (
        (-0.12 if features.home_key_player_out else 0.0)
        + (0.12 if features.away_key_player_out else 0.0)
    )
    fatigue_edge = (features.away_days_since_last_match - features.home_days_since_last_match) / 30
    home_advantage = 0.18

    score = (
        1.25 * form_edge
        + 0.65 * squad_edge
        + 0.7 * h2h_edge
        + 0.55 * goal_edge
        + 0.5 * xg_edge
        + availability_edge
        + fatigue_edge
        + home_advantage
    )

    if features.minute is not None and features.home_goals is not None and features.away_goals is not None:
        goal_state = features.home_goals - features.away_goals
        match_time_pressure = min(max(features.minute, 0), 100) / 100
        score += goal_state * (0.45 + match_time_pressure)

    home_raw = _sigmoid(score)
    away_raw = _sigmoid(-score)
    draw_raw = max(0.18, 0.34 - abs(score) * 0.07)
    home_win, draw, away_win = _normalize((home_raw, draw_raw, away_raw))

    confidence = 0.76
    if missing_advanced:
        confidence -= 0.12
    if features.home_key_player_out or features.away_key_player_out:
        confidence -= 0.05
    if features.minute is not None:
        confidence += 0.04
    confidence = round(min(max(confidence, 0.25), 0.95), 2)

    expected_home_goals = max(0, 1.3 + score)
    expected_away_goals = max(0, 1.1 - score * 0.6)
    predicted_scoreline = f"{round(expected_home_goals)}-{round(expected_away_goals)}"

    underdog_win_prob = min(home_win, away_win)
    upset_alert = underdog_win_prob > 0.35
    drivers = _drivers(
        form_edge=form_edge,
        squad_edge=squad_edge,
        h2h_edge=h2h_edge,
        xg_edge=xg_edge,
        availability_edge=availability_edge,
        fatigue_edge=fatigue_edge,
        missing_advanced=missing_advanced,
    )

    return Prediction(
        home_win=home_win,
        draw=draw,
        away_win=away_win,
        confidence_score=confidence,
        predicted_scoreline=predicted_scoreline,
        upset_alert=upset_alert,
        insufficient_data=missing_advanced,
        drivers=drivers,
    )


def _drivers(
    *,
    form_edge: float,
    squad_edge: float,
    h2h_edge: float,
    xg_edge: float,
    availability_edge: float,
    fatigue_edge: float,
    missing_advanced: bool,
) -> list[str]:
    candidates = [
        (abs(form_edge), "recent form edge favors the home side" if form_edge >= 0 else "recent form edge favors the away side"),
        (abs(squad_edge), "FIFA squad-quality aggregate is a meaningful factor"),
        (abs(h2h_edge), "head-to-head history is influencing the forecast"),
        (abs(xg_edge), "rolling xG and xGA create a chance-quality edge"),
        (abs(availability_edge), "key-player availability changes the baseline"),
        (abs(fatigue_edge), "rest differential is part of the model signal"),
    ]
    ranked = [text for _, text in sorted(candidates, reverse=True)[:3]]
    if missing_advanced:
        ranked.append("advanced metrics are incomplete, so confidence is reduced")
    return ranked

