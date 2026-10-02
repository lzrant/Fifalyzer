"""Walk-forward, regularized team attack and defence ratings.

The fit is deliberately small and inspectable: each team's attack and defence
are log-rate adjustments around league goal baselines. Older matches receive
less weight, and ridge regularization keeps ratings near zero until enough
evidence accumulates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import exp, log
from typing import Iterable

import numpy as np


DEFAULT_HOME_GOALS = 1.38
DEFAULT_AWAY_GOALS = 1.12
DEFAULT_HALF_LIFE_DAYS = 180.0
DEFAULT_RIDGE = 0.12
DEFAULT_MIN_HISTORY = 3


@dataclass(frozen=True)
class TeamMatch:
    date: date | datetime
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int


@dataclass(frozen=True)
class TeamRating:
    attack: float = 0.0
    defence: float = 0.0
    matches: int = 0


def ratings_as_of(
    matches: Iterable[TeamMatch],
    as_of: date | datetime,
    *,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    ridge: float = DEFAULT_RIDGE,
    min_history: int = DEFAULT_MIN_HISTORY,
) -> dict[str, TeamRating]:
    """Fit ratings using only matches strictly before ``as_of``.

    Same-day matches are intentionally excluded because football-data.co.uk
    does not provide a reliable kickoff ordering for every row.
    """
    cutoff = _as_date(as_of)
    prior = [match for match in matches if _as_date(match.date) < cutoff]
    if not prior:
        return {}
    return _fit(prior, cutoff, half_life_days=half_life_days, ridge=ridge, min_history=min_history)


def fit_team_ratings(
    matches: Iterable[TeamMatch],
    as_of: date | datetime,
    *,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    ridge: float = DEFAULT_RIDGE,
    min_history: int = DEFAULT_MIN_HISTORY,
) -> dict[str, TeamRating]:
    """Descriptive alias for callers that want an explicit fit operation."""
    return ratings_as_of(
        matches,
        as_of,
        half_life_days=half_life_days,
        ridge=ridge,
        min_history=min_history,
    )


def walk_forward_ratings(
    matches: Iterable[TeamMatch],
    *,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    ridge: float = DEFAULT_RIDGE,
    min_history: int = DEFAULT_MIN_HISTORY,
) -> list[dict[str, TeamRating]]:
    """Return a pre-match rating snapshot for every input match.

    Snapshots are aligned to the input order. Matches on the same date share
    one snapshot, and are all added only after that date has been predicted.
    """
    ordered = list(matches)
    snapshots: list[dict[str, TeamRating]] = []
    for match in ordered:
        snapshots.append(
            ratings_as_of(
                ordered,
                match.date,
                half_life_days=half_life_days,
                ridge=ridge,
                min_history=min_history,
            )
        )
    return snapshots


def _fit(
    matches: list[TeamMatch],
    as_of: date,
    *,
    half_life_days: float,
    ridge: float,
    min_history: int,
) -> dict[str, TeamRating]:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    if ridge < 0:
        raise ValueError("ridge must be non-negative")
    if min_history < 1:
        raise ValueError("min_history must be positive")

    teams = sorted({match.home_team for match in matches} | {match.away_team for match in matches})
    index = {team: position for position, team in enumerate(teams)}
    team_matches = {team: 0 for team in teams}
    for match in matches:
        team_matches[match.home_team] += 1
        team_matches[match.away_team] += 1

    weights = np.array([
        exp(-log(2.0) * max(0, (as_of - _as_date(match.date)).days) / half_life_days)
        for match in matches
    ], dtype=float)
    home_index = np.array([index[match.home_team] for match in matches], dtype=int)
    away_index = np.array([index[match.away_team] for match in matches], dtype=int)
    home_goals = np.array([match.home_goals for match in matches], dtype=float)
    away_goals = np.array([match.away_goals for match in matches], dtype=float)

    attack = np.zeros(len(teams), dtype=float)
    defence = np.zeros(len(teams), dtype=float)
    # A few damped Newton-like gradient steps are enough for this convex-ish
    # regularized Poisson objective and avoid a dependency in the hot path.
    for _ in range(160):
        home_lambda = DEFAULT_HOME_GOALS * np.exp(attack[home_index] - defence[away_index])
        away_lambda = DEFAULT_AWAY_GOALS * np.exp(attack[away_index] - defence[home_index])
        home_residual = weights * (home_lambda - home_goals)
        away_residual = weights * (away_lambda - away_goals)

        gradient_attack = np.zeros(len(teams), dtype=float)
        gradient_defence = np.zeros(len(teams), dtype=float)
        np.add.at(gradient_attack, home_index, home_residual)
        np.add.at(gradient_attack, away_index, away_residual)
        np.add.at(gradient_defence, away_index, -home_residual)
        np.add.at(gradient_defence, home_index, -away_residual)
        gradient_attack += 2.0 * ridge * attack
        gradient_defence += 2.0 * ridge * defence

        gradient_norm = float(np.max(np.abs(np.concatenate([gradient_attack, gradient_defence]))))
        if gradient_norm < 1e-5:
            break
        step = 0.025 / max(1.0, float(np.sum(weights)) / 100.0)
        attack -= step * gradient_attack
        defence -= step * gradient_defence
        attack = np.clip(attack, -1.5, 1.5)
        defence = np.clip(defence, -1.5, 1.5)

    return {
        team: TeamRating(
            attack=float(attack[position]) if team_matches[team] >= min_history else 0.0,
            defence=float(defence[position]) if team_matches[team] >= min_history else 0.0,
            matches=team_matches[team],
        )
        for team, position in index.items()
    }


def _as_date(value: date | datetime) -> date:
    return value.date() if isinstance(value, datetime) else value
