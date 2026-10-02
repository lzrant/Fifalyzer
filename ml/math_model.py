from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from math import exp, factorial, log
import os
from pathlib import Path

import numpy as np


# The feature vector is intentionally semantic rather than anonymous. Each value
# is prepared in ml/predictor.py on a football-sized scale where 0 is roughly
# league average, positive is beneficial to the named team/unit, and negative is
# harmful. This keeps every coefficient auditable.
FEATURE_NAMES = (
    "home_attack_form",
    "home_attack_goals",
    "home_attack_xg",
    "home_attack_squad",
    "away_attack_form",
    "away_attack_goals",
    "away_attack_xg",
    "away_attack_squad",
    "home_defense_form",
    "home_defense_goals_allowed",
    "home_defense_xga",
    "home_defense_squad",
    "away_defense_form",
    "away_defense_goals_allowed",
    "away_defense_xga",
    "away_defense_squad",
    "h2h_home_edge",
    "home_availability",
    "away_availability",
    "fatigue_edge",
    "home_advantage",
    "live_goal_state",
    "live_time_pressure",
    "home_team_attack_rating",
    "home_team_defense_rating",
    "away_team_attack_rating",
    "away_team_defense_rating",
    "live_home_goals",
    "live_away_goals",
)

# Default interpretable coefficients. They are not fitted black-box parameters:
# they are football priors describing how strongly each signal should move an
# attacking or defensive log-rate. ml/train_weights.py can optimize these values
# by minimizing log-loss while preserving this same transparent formula.
DEFAULT_WEIGHTS = np.array(
    [
        0.18,  # home_attack_form
        0.30,  # home_attack_goals
        0.34,  # home_attack_xg
        0.14,  # home_attack_squad
        0.18,  # away_attack_form
        0.30,  # away_attack_goals
        0.34,  # away_attack_xg
        0.14,  # away_attack_squad
        0.14,  # home_defense_form
        0.30,  # home_defense_goals_allowed
        0.34,  # home_defense_xga
        0.16,  # home_defense_squad
        0.14,  # away_defense_form
        0.30,  # away_defense_goals_allowed
        0.34,  # away_defense_xga
        0.16,  # away_defense_squad
        0.08,  # h2h_home_edge
        0.16,  # home_availability
        0.16,  # away_availability
        0.10,  # fatigue_edge
        0.00,  # home_advantage; base home/away goal rates already encode venue advantage.
        0.22,  # live_goal_state
        0.10,  # live_time_pressure
        0.45,  # home_team_attack_rating
        0.45,  # home_team_defense_rating
        0.45,  # away_team_attack_rating
        0.45,  # away_team_defense_rating
        0.00,  # live_home_goals; state offset, not a log-rate feature
        0.00,  # live_away_goals; state offset, not a log-rate feature
    ],
    dtype=float,
)

# Backwards-compatible public name used elsewhere in the project.
WEIGHTS = DEFAULT_WEIGHTS

BASE_HOME_GOALS = 1.38
BASE_AWAY_GOALS = 1.12
MAX_GOALS = 10
DEFAULT_DIXON_COLES_RHO = -0.12
DEFAULT_MODEL_PARAMS_PATH = Path(__file__).with_name("model_params.json")


@dataclass(frozen=True)
class ComponentScores:
    home_attack_score: float
    away_defense_score: float
    away_attack_score: float
    home_defense_score: float


@dataclass(frozen=True)
class ModelParameters:
    weights: np.ndarray
    rho: float = DEFAULT_DIXON_COLES_RHO
    base_home_goals: float = BASE_HOME_GOALS
    base_away_goals: float = BASE_AWAY_GOALS


@dataclass(frozen=True)
class ModelPrediction:
    probabilities: dict[str, float]
    backend: str
    expected_home_goals: float
    expected_away_goals: float
    score: float
    confidence_score: float
    component_scores: ComponentScores
    rho: float


def predict_outcome(
    feature_vector: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    parameters: ModelParameters | None = None,
    rho: float = DEFAULT_DIXON_COLES_RHO,
    base_home_goals: float | None = None,
    base_away_goals: float | None = None,
    missing_critical_data: bool = False,
) -> ModelPrediction:
    """Predict H/D/A probabilities from explicit football mathematics.

    The probability chain is:

    feature vector -> attack/defense log-strength scores -> expected goals
    lambdas -> Dixon-Coles adjusted score matrix -> H/D/A probabilities.

    No model state is learned at prediction time. Passing optimized weights from
    ml/train_weights.py changes the coefficients, not the structure.
    """
    clean_vector = _clean_feature_vector(feature_vector)
    model_parameters = parameters or load_model_parameters()
    clean_weights = np.asarray(weights if weights is not None else model_parameters.weights, dtype=float)
    if clean_weights.shape != clean_vector.shape:
        raise ValueError(f"Expected {len(FEATURE_NAMES)} weights, got {clean_weights.size}.")
    clean_rho = float(rho if parameters is None and weights is not None else model_parameters.rho)
    if parameters is None and weights is None and rho != DEFAULT_DIXON_COLES_RHO:
        clean_rho = float(rho)
    clean_base_home = float(base_home_goals if base_home_goals is not None else model_parameters.base_home_goals)
    clean_base_away = float(base_away_goals if base_away_goals is not None else model_parameters.base_away_goals)

    components = component_scores(clean_vector, clean_weights)
    expected_home, expected_away = expected_goals(
        clean_vector,
        components,
        base_home_goals=clean_base_home,
        base_away_goals=clean_base_away,
    )
    current_home_goals, current_away_goals = _current_score(clean_vector)
    if current_home_goals or current_away_goals or _as_feature_dict(clean_vector)["live_time_pressure"] > 0:
        remaining_home, remaining_away = remaining_expected_goals(
            clean_vector,
            components,
            base_home_goals=clean_base_home,
            base_away_goals=clean_base_away,
        )
        probabilities = poisson_outcome_probabilities(
            remaining_home,
            remaining_away,
            rho=clean_rho,
            home_goals=current_home_goals,
            away_goals=current_away_goals,
        )
    else:
        probabilities = poisson_outcome_probabilities(expected_home, expected_away, rho=clean_rho)
    confidence = entropy_confidence(probabilities, missing_critical_data=missing_critical_data)

    return ModelPrediction(
        probabilities=probabilities,
        backend="mathematical Dixon-Coles Poisson expected-goals model",
        expected_home_goals=expected_home,
        expected_away_goals=expected_away,
        score=components.home_attack_score - components.away_attack_score,
        confidence_score=confidence,
        component_scores=components,
        rho=clean_rho,
    )


def component_scores(feature_vector: np.ndarray, weights: np.ndarray | None = None) -> ComponentScores:
    """Split the feature vector into separate attacking and defensive strengths.

    A defense score is a resistance term. In the lambda formula below it is
    subtracted from the opponent attack score, so a stronger defense lowers the
    opponent's expected goals.
    """
    values = _as_feature_dict(feature_vector)
    coefficients = _as_feature_dict(weights if weights is not None else DEFAULT_WEIGHTS)

    home_attack_score = (
        coefficients["home_attack_form"] * values["home_attack_form"]
        + coefficients["home_attack_goals"] * values["home_attack_goals"]
        + coefficients["home_attack_xg"] * values["home_attack_xg"]
        + coefficients["home_attack_squad"] * values["home_attack_squad"]
        + coefficients["h2h_home_edge"] * values["h2h_home_edge"]
        + coefficients["home_availability"] * values["home_availability"]
        + coefficients["fatigue_edge"] * values["fatigue_edge"]
        + coefficients["home_advantage"] * values["home_advantage"]
        + coefficients["live_goal_state"] * values["live_goal_state"]
        + coefficients["live_time_pressure"] * values["live_time_pressure"] * _trailing_team_multiplier(values["live_goal_state"], home=True)
        + coefficients["home_team_attack_rating"] * values["home_team_attack_rating"]
    )
    away_defense_score = (
        coefficients["away_defense_form"] * values["away_defense_form"]
        + coefficients["away_defense_goals_allowed"] * values["away_defense_goals_allowed"]
        + coefficients["away_defense_xga"] * values["away_defense_xga"]
        + coefficients["away_defense_squad"] * values["away_defense_squad"]
        - coefficients["away_availability"] * values["away_availability"]
        + coefficients["away_team_defense_rating"] * values["away_team_defense_rating"]
    )
    away_attack_score = (
        coefficients["away_attack_form"] * values["away_attack_form"]
        + coefficients["away_attack_goals"] * values["away_attack_goals"]
        + coefficients["away_attack_xg"] * values["away_attack_xg"]
        + coefficients["away_attack_squad"] * values["away_attack_squad"]
        - coefficients["h2h_home_edge"] * values["h2h_home_edge"]
        + coefficients["away_availability"] * values["away_availability"]
        - coefficients["fatigue_edge"] * values["fatigue_edge"]
        - coefficients["home_advantage"] * values["home_advantage"]
        - coefficients["live_goal_state"] * values["live_goal_state"]
        + coefficients["live_time_pressure"] * values["live_time_pressure"] * _trailing_team_multiplier(values["live_goal_state"], home=False)
        + coefficients["away_team_attack_rating"] * values["away_team_attack_rating"]
    )
    home_defense_score = (
        coefficients["home_defense_form"] * values["home_defense_form"]
        + coefficients["home_defense_goals_allowed"] * values["home_defense_goals_allowed"]
        + coefficients["home_defense_xga"] * values["home_defense_xga"]
        + coefficients["home_defense_squad"] * values["home_defense_squad"]
        - coefficients["home_availability"] * values["home_availability"]
        + coefficients["home_team_defense_rating"] * values["home_team_defense_rating"]
    )

    return ComponentScores(
        home_attack_score=float(home_attack_score),
        away_defense_score=float(away_defense_score),
        away_attack_score=float(away_attack_score),
        home_defense_score=float(home_defense_score),
    )


def expected_goals(
    feature_vector: np.ndarray,
    scores: ComponentScores,
    *,
    base_home_goals: float = BASE_HOME_GOALS,
    base_away_goals: float = BASE_AWAY_GOALS,
) -> tuple[float, float]:
    """Translate attack and defense scores into Poisson lambdas.

    The requested core equations are preserved:

    home_lambda = base_goals * exp(home_attack_score - away_defense_score)
    away_lambda = base_goals * exp(away_attack_score - home_defense_score)

    Live states return final expected goals as current score plus remaining
    expected goals. The probability path below keeps those quantities separate
    so the Dixon-Coles matrix is built over remaining goals only.
    """
    remaining_home, remaining_away = remaining_expected_goals(
        feature_vector,
        scores,
        base_home_goals=base_home_goals,
        base_away_goals=base_away_goals,
    )
    current_home_goals, current_away_goals = _current_score(feature_vector)
    return (
        _clamp(remaining_home + current_home_goals, 0.05, 6.5),
        _clamp(remaining_away + current_away_goals, 0.05, 6.5),
    )


def remaining_expected_goals(
    feature_vector: np.ndarray,
    scores: ComponentScores,
    *,
    base_home_goals: float = BASE_HOME_GOALS,
    base_away_goals: float = BASE_AWAY_GOALS,
) -> tuple[float, float]:
    """Return expected goals from now until full time.

    ``live_time_pressure`` retains its non-linear late-match shape and acts as
    the remaining-time share; the actual score is never added to these rates.
    """
    values = _as_feature_dict(feature_vector)
    live_time_pressure = _clamp(values["live_time_pressure"], 0.0, 1.0)

    home_lambda = base_home_goals * exp(scores.home_attack_score - scores.away_defense_score)
    away_lambda = base_away_goals * exp(scores.away_attack_score - scores.home_defense_score)

    if live_time_pressure > 0:
        # Keep the existing exponential time-pressure curve, then square its
        # remaining fraction so late-match probabilities use residual goals.
        remaining_share = max(0.05, (1.0 - live_time_pressure) ** 2)
        home_lambda *= remaining_share
        away_lambda *= remaining_share

    return (_clamp(home_lambda, 0.05, 6.5), _clamp(away_lambda, 0.05, 6.5))


@lru_cache(maxsize=8)
def load_model_parameters(path: str | Path | None = None) -> ModelParameters:
    params_path = Path(path or os.environ.get("FUTLYZER_MODEL_PARAMS", DEFAULT_MODEL_PARAMS_PATH))
    if not params_path.exists():
        return ModelParameters(weights=DEFAULT_WEIGHTS.copy())

    payload = json.loads(params_path.read_text(encoding="utf-8"))
    raw_weights = payload.get("weights", DEFAULT_WEIGHTS)
    if isinstance(raw_weights, dict):
        weights = np.array([float(raw_weights.get(name, DEFAULT_WEIGHTS[index])) for index, name in enumerate(FEATURE_NAMES)], dtype=float)
    else:
        weights = np.asarray(raw_weights, dtype=float)
    if weights.shape != DEFAULT_WEIGHTS.shape:
        raise ValueError(f"Expected {len(FEATURE_NAMES)} weights in {params_path}, got {weights.size}.")

    return ModelParameters(
        weights=weights,
        rho=float(payload.get("rho", DEFAULT_DIXON_COLES_RHO)),
        base_home_goals=float(payload.get("base_home_goals", BASE_HOME_GOALS)),
        base_away_goals=float(payload.get("base_away_goals", BASE_AWAY_GOALS)),
    )


def poisson_outcome_probabilities(
    home_lambda: float,
    away_lambda: float,
    *,
    rho: float = DEFAULT_DIXON_COLES_RHO,
    home_goals: int = 0,
    away_goals: int = 0,
) -> dict[str, float]:
    """Return Home/Draw/Away probabilities from a Dixon-Coles score matrix.

    Standard independent Poisson assumes home and away goals are independent.
    Dixon-Coles keeps that transparency, but applies a small correction to the
    low-score cells where empirical football results show dependence:
    0-0, 1-0, 0-1, and 1-1.
    """
    score_matrix = dixon_coles_score_matrix(home_lambda, away_lambda, rho=rho)
    raw = raw_outcome_probabilities_from_matrix(
        score_matrix,
        home_goal_offset=home_goals,
        away_goal_offset=away_goals,
    )

    home_probability = round(raw["home"], 4)
    draw_probability = round(raw["draw"], 4)
    away_probability = round(1.0 - home_probability - draw_probability, 4)
    return {
        "home": home_probability,
        "draw": draw_probability,
        "away": away_probability,
    }


def raw_poisson_outcome_probabilities(
    home_lambda: float,
    away_lambda: float,
    *,
    rho: float = DEFAULT_DIXON_COLES_RHO,
) -> dict[str, float]:
    """Return unrounded H/D/A probabilities for calibration and scoring.

    Public API responses intentionally round probabilities for readability, but
    optimizers need a smooth objective. This path preserves full floating-point
    precision while using the same Dixon-Coles Poisson score matrix.
    """
    return raw_outcome_probabilities_from_matrix(
        dixon_coles_score_matrix(home_lambda, away_lambda, rho=rho)
    )


def raw_outcome_probabilities_from_matrix(
    score_matrix: np.ndarray,
    *,
    home_goal_offset: int = 0,
    away_goal_offset: int = 0,
) -> dict[str, float]:
    remaining_home, remaining_away = np.indices(score_matrix.shape)
    final_home = remaining_home + home_goal_offset
    final_away = remaining_away + away_goal_offset
    home = float(score_matrix[final_home > final_away].sum())
    draw = float(score_matrix[final_home == final_away].sum())
    away = float(score_matrix[final_home < final_away].sum())
    total = home + draw + away
    if total <= 0:
        return {"home": 1 / 3, "draw": 1 / 3, "away": 1 / 3}
    return {
        "home": home / total,
        "draw": draw / total,
        "away": away / total,
    }


def dixon_coles_score_matrix(
    home_lambda: float,
    away_lambda: float,
    *,
    rho: float = DEFAULT_DIXON_COLES_RHO,
    max_goals: int = MAX_GOALS,
) -> np.ndarray:
    home_pmf = np.array([_poisson_pmf(goal_count, home_lambda) for goal_count in range(max_goals + 1)])
    away_pmf = np.array([_poisson_pmf(goal_count, away_lambda) for goal_count in range(max_goals + 1)])
    matrix = np.outer(home_pmf, away_pmf)

    for home_goals in (0, 1):
        for away_goals in (0, 1):
            matrix[home_goals, away_goals] *= dixon_coles_tau(
                home_goals,
                away_goals,
                home_lambda,
                away_lambda,
                rho,
            )

    matrix = np.maximum(matrix, 0.0)
    matrix_total = float(matrix.sum())
    if matrix_total <= 0:
        return np.full((max_goals + 1, max_goals + 1), 1 / ((max_goals + 1) ** 2))
    return matrix / matrix_total


def modal_scoreline(
    home_lambda: float,
    away_lambda: float,
    *,
    rho: float = DEFAULT_DIXON_COLES_RHO,
    max_goals: int = MAX_GOALS,
    home_goal_offset: int = 0,
    away_goal_offset: int = 0,
) -> tuple[int, int]:
    """Return the most probable final score from a Dixon-Coles score matrix."""
    matrix = dixon_coles_score_matrix(home_lambda, away_lambda, rho=rho, max_goals=max_goals)
    remaining_home_goals, remaining_away_goals = np.unravel_index(int(np.argmax(matrix)), matrix.shape)
    return int(remaining_home_goals + home_goal_offset), int(remaining_away_goals + away_goal_offset)


def dixon_coles_tau(home_goals: int, away_goals: int, home_lambda: float, away_lambda: float, rho: float) -> float:
    """Dixon-Coles low-score correction.

    With negative rho, this increases 0-0 and 1-1 probabilities while reducing
    adjacent 1-0 and 0-1 probabilities, addressing low-scoring draw dependence.
    """
    if home_goals == 0 and away_goals == 0:
        return 1 - home_lambda * away_lambda * rho
    if home_goals == 0 and away_goals == 1:
        return 1 + home_lambda * rho
    if home_goals == 1 and away_goals == 0:
        return 1 + away_lambda * rho
    if home_goals == 1 and away_goals == 1:
        return 1 - rho
    return 1.0


def entropy_confidence(
    probabilities: dict[str, float],
    *,
    missing_critical_data: bool = False,
    minimum: float = 0.25,
    maximum: float = 0.95,
) -> float:
    """Map Shannon entropy to an interpretable confidence score.

    H = -sum(p_i log p_i). For three outcomes, maximum entropy is log(3), which
    means maximum uncertainty and therefore minimum confidence. A very peaked
    distribution approaches zero entropy and maps toward maximum confidence.
    """
    values = np.array([probabilities["home"], probabilities["draw"], probabilities["away"]], dtype=float)
    values = np.clip(values, 1e-15, 1.0)
    entropy = float(-np.sum(values * np.log(values)))
    normalized_uncertainty = entropy / log(3)
    confidence = maximum - normalized_uncertainty * (maximum - minimum)
    if missing_critical_data:
        confidence -= 0.10
    return round(_clamp(confidence, minimum, maximum), 2)


def implied_market_probabilities(home_odds: float, draw_odds: float, away_odds: float) -> dict[str, float]:
    raw = np.array([1 / home_odds, 1 / draw_odds, 1 / away_odds], dtype=float)
    normalized = raw / raw.sum()
    return {
        "home": round(float(normalized[0]), 4),
        "draw": round(float(normalized[1]), 4),
        "away": round(float(normalized[2]), 4),
    }


def log_loss(labels: list[str], probabilities: list[dict[str, float]]) -> float:
    if not labels:
        return 0.0
    total = 0.0
    for label, probability in zip(labels, probabilities):
        total -= log(max(probability[label], 1e-15))
    return total / len(labels)


def _clean_feature_vector(feature_vector: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(feature_vector, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if clean.size != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} features, got {clean.size}.")
    return clean


def _current_score(feature_vector: np.ndarray) -> tuple[int, int]:
    values = _as_feature_dict(feature_vector)
    return (
        max(0, int(round(values["live_home_goals"]))),
        max(0, int(round(values["live_away_goals"]))),
    )


def _as_feature_dict(values: np.ndarray) -> dict[str, float]:
    clean = _clean_feature_vector(values)
    return {name: float(clean[index]) for index, name in enumerate(FEATURE_NAMES)}


def _trailing_team_multiplier(live_goal_state: float, *, home: bool) -> float:
    if live_goal_state == 0:
        return 0.0
    if home and live_goal_state < 0:
        return abs(live_goal_state)
    if not home and live_goal_state > 0:
        return abs(live_goal_state)
    return -0.35 * abs(live_goal_state)


def _poisson_pmf(goal_count: int, expected_goals_for_team: float) -> float:
    return exp(-expected_goals_for_team) * expected_goals_for_team**goal_count / factorial(goal_count)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(max(value, minimum), maximum)
