from __future__ import annotations

import csv
from dataclasses import replace
from dataclasses import dataclass
from datetime import date, datetime
from math import log
import sys
from pathlib import Path
from typing import Iterable

try:
    from .predictor import MatchFeatures, predict_match
    from .market_blend import blend_probabilities, fit_market_blend_weight
    from .team_ratings import TeamMatch, TeamRating, walk_forward_ratings
except ImportError:
    from predictor import MatchFeatures, predict_match
    from market_blend import blend_probabilities, fit_market_blend_weight
    from team_ratings import TeamMatch, TeamRating, walk_forward_ratings


LABELS = ("home", "draw", "away")


@dataclass(frozen=True)
class MatchRow:
    season: str
    label: str
    home_goals: int
    away_goals: int
    features: MatchFeatures
    market_probabilities: tuple[float, float, float] | None
    match_date: date
    home_team_id: str
    away_team_id: str


@dataclass(frozen=True)
class RateComparison:
    label: str
    predicted_rate: float
    observed_rate: float


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float


@dataclass(frozen=True)
class Metrics:
    log_loss: float
    ranked_probability_score: float
    class_rates: list[RateComparison]
    reliability: dict[str, list[ReliabilityBin]]


@dataclass(frozen=True)
class SeasonEvaluation:
    season: str
    train_seasons: tuple[str, ...]
    test_rows: int
    model: Metrics
    blend: Metrics
    climatology: Metrics
    market: Metrics | None


def load_rows(path: str | Path) -> list[MatchRow]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    squad_informative = all(
        len({float(row[key]) for row in records if _optional_float(row.get(key)) is not None}) > 1
        for key in ("home_squad_fifa_avg", "away_squad_fifa_avg")
    )
    key_player_informative = any(
        _to_bool(row.get("home_key_player_out", "false")) or _to_bool(row.get("away_key_player_out", "false"))
        for row in records
    )
    parsed = [
        parse_row(
            row,
            squad_ratings_informative=squad_informative,
            key_player_data_informative=key_player_informative,
        )
        for row in records
    ]
    return attach_walk_forward_ratings(parsed)


def parse_row(
    row: dict[str, str],
    *,
    squad_ratings_informative: bool | None = None,
    key_player_data_informative: bool | None = None,
) -> MatchRow:
    home_goals = int(row["home_goals"])
    away_goals = int(row["away_goals"])
    return MatchRow(
        season=row["season"],
        label=label_from_score(home_goals, away_goals),
        home_goals=home_goals,
        away_goals=away_goals,
        features=MatchFeatures(
            home_recent_form_score=float(row["home_recent_form_score"]),
            away_recent_form_score=float(row["away_recent_form_score"]),
            h2h_win_rate_home=float(row["h2h_win_rate_home"]),
            home_avg_goals_scored=float(row["home_avg_goals_scored"]),
            away_avg_goals_conceded=float(row["away_avg_goals_conceded"]),
            home_squad_fifa_avg=float(row["home_squad_fifa_avg"]),
            away_squad_fifa_avg=float(row["away_squad_fifa_avg"]),
            home_key_player_out=_to_bool(row["home_key_player_out"]),
            away_key_player_out=_to_bool(row["away_key_player_out"]),
            home_days_since_last_match=int(row["home_days_since_last_match"]),
            away_days_since_last_match=int(row["away_days_since_last_match"]),
            home_xg_per_game_rolling=_optional_float(row.get("home_xg_per_game_rolling")),
            away_xga_per_game_rolling=_optional_float(row.get("away_xga_per_game_rolling")),
            home_venue_goals_scored_rolling=_optional_float(row.get("home_venue_goals_scored_rolling")),
            home_venue_goals_conceded_rolling=_optional_float(row.get("home_venue_goals_conceded_rolling")),
            away_venue_goals_scored_rolling=_optional_float(row.get("away_venue_goals_scored_rolling")),
            away_venue_goals_conceded_rolling=_optional_float(row.get("away_venue_goals_conceded_rolling")),
            home_venue_shots_for_rolling=_optional_float(row.get("home_venue_shots_for_rolling")),
            home_venue_shots_against_rolling=_optional_float(row.get("home_venue_shots_against_rolling")),
            away_venue_shots_for_rolling=_optional_float(row.get("away_venue_shots_for_rolling")),
            away_venue_shots_against_rolling=_optional_float(row.get("away_venue_shots_against_rolling")),
            squad_ratings_informative=(
                _optional_bool(row.get("squad_ratings_informative"))
                if squad_ratings_informative is None
                else squad_ratings_informative
            ),
            key_player_data_informative=(
                _optional_bool(row.get("key_player_data_informative"))
                if key_player_data_informative is None
                else key_player_data_informative
            ),
            market_home_probability=(market[0] if (market := _market_probabilities(row)) else None),
            market_draw_probability=(market[1] if market else None),
            market_away_probability=(market[2] if market else None),
        ),
        market_probabilities=_market_probabilities(row),
        match_date=_parse_date(row.get("date", "")),
        home_team_id=str(row.get("home_team_id", row.get("home_team", "home"))),
        away_team_id=str(row.get("away_team_id", row.get("away_team", "away"))),
    )


def attach_walk_forward_ratings(rows: list[MatchRow]) -> list[MatchRow]:
    """Attach ratings available before each row's fixture date."""
    if not rows:
        return []
    snapshots = walk_forward_ratings(
        [
            TeamMatch(
                date=row.match_date,
                home_team=row.home_team_id,
                away_team=row.away_team_id,
                home_goals=row.home_goals,
                away_goals=row.away_goals,
            )
            for row in rows
        ]
    )
    attached: list[MatchRow] = []
    for row, snapshot in zip(rows, snapshots):
        home_rating = snapshot.get(row.home_team_id, TeamRating())
        away_rating = snapshot.get(row.away_team_id, TeamRating())
        informative = home_rating.matches >= 3 and away_rating.matches >= 3
        attached.append(
            replace(
                row,
                features=replace(
                    row.features,
                    home_team_attack_rating=home_rating.attack,
                    home_team_defense_rating=home_rating.defence,
                    away_team_attack_rating=away_rating.attack,
                    away_team_defense_rating=away_rating.defence,
                    team_ratings_informative=informative,
                ),
            )
        )
    return attached


def walk_forward_splits(rows: list[MatchRow]) -> list[tuple[tuple[str, ...], str, list[MatchRow], list[MatchRow]]]:
    seasons = sorted({row.season for row in rows})
    splits = []
    for index, season in enumerate(seasons[1:], start=1):
        train_seasons = tuple(seasons[:index])
        train_rows = [row for row in rows if row.season in train_seasons]
        test_rows = [row for row in rows if row.season == season]
        splits.append((train_seasons, season, train_rows, test_rows))
    return splits


def evaluate_walk_forward(rows: list[MatchRow]) -> list[SeasonEvaluation]:
    if not rows:
        raise ValueError("No rows found. Provide a non-empty historical match CSV.")
    rows = attach_walk_forward_ratings(rows)
    splits = walk_forward_splits(rows)
    if not splits:
        raise ValueError("Need at least two seasons for walk-forward validation.")

    evaluations: list[SeasonEvaluation] = []
    for train_seasons, season, train_rows, test_rows in splits:
        climatology = climatology_probabilities(train_rows)
        evaluations.append(
            _season_evaluation(
                train_seasons=train_seasons,
                season=season,
                train_rows=train_rows,
                test_rows=test_rows,
                climatology=climatology,
            )
        )
    return evaluations


def _season_evaluation(
    *,
    train_seasons: tuple[str, ...],
    season: str,
    train_rows: list[MatchRow],
    test_rows: list[MatchRow],
    climatology: tuple[float, float, float],
) -> SeasonEvaluation:
    labels = [row.label for row in test_rows]
    model_predictions = [model_probabilities(row, apply_market_blend=False) for row in test_rows]
    validation_season = train_seasons[-1] if train_seasons else None
    validation_rows = [row for row in train_rows if row.season == validation_season]
    blend_weight = fit_market_blend_weight(
        [model_probabilities(row, apply_market_blend=False) for row in validation_rows],
        [row.market_probabilities for row in validation_rows],
        [row.label for row in validation_rows],
    )
    blend_predictions = [
        blend_probabilities(model, row.market_probabilities, blend_weight)
        if row.market_probabilities is not None
        else model
        for row, model in zip(test_rows, model_predictions)
    ]
    market_rows = [row for row in test_rows if row.market_probabilities is not None]
    return SeasonEvaluation(
        season=season,
        train_seasons=train_seasons,
        test_rows=len(test_rows),
        model=calculate_metrics(labels, model_predictions),
        blend=calculate_metrics(labels, blend_predictions),
        climatology=calculate_metrics(labels, [climatology for _ in test_rows]),
        market=calculate_metrics(
            [row.label for row in market_rows],
            [row.market_probabilities for row in market_rows if row.market_probabilities is not None],
        )
        if market_rows
        else None,
    )


def calculate_metrics(labels: list[str], predictions: list[tuple[float, float, float]]) -> Metrics:
    if not labels:
        raise ValueError("Cannot calculate metrics for an empty test set.")
    return Metrics(
        log_loss=log_loss(labels, predictions),
        ranked_probability_score=ranked_probability_score(labels, predictions),
        class_rates=class_rate_comparison(labels, predictions),
        reliability=reliability_tables(labels, predictions),
    )


def log_loss(labels: list[str], predictions: list[tuple[float, float, float]]) -> float:
    label_indexes = {label: index for index, label in enumerate(LABELS)}
    total = 0.0
    for label, probabilities in zip(labels, predictions):
        total -= log(max(probabilities[label_indexes[label]], 1e-15))
    return total / len(labels)


def ranked_probability_score(labels: list[str], predictions: list[tuple[float, float, float]]) -> float:
    label_indexes = {label: index for index, label in enumerate(LABELS)}
    total = 0.0
    for label, probabilities in zip(labels, predictions):
        observed = [1.0 if index == label_indexes[label] else 0.0 for index in range(len(LABELS))]
        predicted_cdf = _cumulative(probabilities)
        observed_cdf = _cumulative(observed)
        total += sum(
            (predicted_cdf[index] - observed_cdf[index]) ** 2
            for index in range(len(LABELS) - 1)
        ) / (len(LABELS) - 1)
    return total / len(labels)


def class_rate_comparison(labels: list[str], predictions: list[tuple[float, float, float]]) -> list[RateComparison]:
    return [
        RateComparison(
            label=label,
            predicted_rate=sum(probabilities[index] for probabilities in predictions) / len(predictions),
            observed_rate=sum(1 for actual in labels if actual == label) / len(labels),
        )
        for index, label in enumerate(LABELS)
    ]


def reliability_tables(labels: list[str], predictions: list[tuple[float, float, float]], *, bins: int = 10) -> dict[str, list[ReliabilityBin]]:
    tables: dict[str, list[ReliabilityBin]] = {}
    for label_index, label in enumerate(LABELS):
        rows: list[ReliabilityBin] = []
        for bin_index in range(bins):
            lower = bin_index / bins
            upper = (bin_index + 1) / bins
            indexes = [
                index
                for index, probabilities in enumerate(predictions)
                if lower <= probabilities[label_index] < upper or (bin_index == bins - 1 and probabilities[label_index] == 1.0)
            ]
            if indexes:
                mean_predicted = sum(predictions[index][label_index] for index in indexes) / len(indexes)
                observed_rate = sum(1 for index in indexes if labels[index] == label) / len(indexes)
            else:
                mean_predicted = 0.0
                observed_rate = 0.0
            rows.append(
                ReliabilityBin(
                    lower=lower,
                    upper=upper,
                    count=len(indexes),
                    mean_predicted=mean_predicted,
                    observed_rate=observed_rate,
                )
            )
        tables[label] = rows
    return tables


def climatology_probabilities(rows: list[MatchRow]) -> tuple[float, float, float]:
    if not rows:
        raise ValueError("Cannot fit climatology from an empty training set.")
    return tuple(sum(1 for row in rows if row.label == label) / len(rows) for label in LABELS)


def model_probabilities(
    row: MatchRow,
    *,
    apply_market_blend: bool = False,
    apply_calibration: bool = True,
) -> tuple[float, float, float]:
    prediction = predict_match(
        row.features,
        apply_market_blend=apply_market_blend,
        apply_calibration=apply_calibration,
    )
    return (prediction.home_win, prediction.draw, prediction.away_win)


def label_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if away_goals > home_goals:
        return "away"
    return "draw"


def print_report(evaluations: Iterable[SeasonEvaluation]) -> None:
    for evaluation in evaluations:
        print(f"Season {evaluation.season}")
        print(f"  Train seasons: {', '.join(evaluation.train_seasons)}")
        print(f"  Test rows: {evaluation.test_rows}")
        _print_metric_block("Model", evaluation.model)
        _print_metric_block("Blend", evaluation.blend)
        _print_metric_block("Climatology", evaluation.climatology)
        if evaluation.market is None:
            print("  Market: unavailable")
        else:
            _print_metric_block("Market", evaluation.market)
        print()


def _print_metric_block(name: str, metrics: Metrics) -> None:
    print(f"  {name}:")
    print(f"    Log-loss: {metrics.log_loss:.4f}")
    print(f"    Ranked probability score: {metrics.ranked_probability_score:.4f}")
    print("    Class rates:")
    for rate in metrics.class_rates:
        print(
            f"      {rate.label}: predicted={rate.predicted_rate:.4f} "
            f"observed={rate.observed_rate:.4f}"
        )
    print("    Reliability:")
    for label, rows in metrics.reliability.items():
        print(f"      {label}:")
        for row in rows:
            print(
                f"        {row.lower:.1f}-{row.upper:.1f}: "
                f"count={row.count} mean_predicted={row.mean_predicted:.4f} "
                f"observed={row.observed_rate:.4f}"
            )


def _cumulative(values: Iterable[float]) -> list[float]:
    total = 0.0
    cumulative = []
    for value in values:
        total += value
        cumulative.append(total)
    return cumulative


def _market_probabilities(row: dict[str, str]) -> tuple[float, float, float] | None:
    try:
        values = (
            float(row["market_home_probability"]),
            float(row["market_draw_probability"]),
            float(row["market_away_probability"]),
        )
    except (KeyError, TypeError, ValueError):
        return None
    if any(value <= 0 for value in values):
        return None
    total = sum(values)
    if total <= 0:
        return None
    return tuple(value / total for value in values)


def _optional_float(value: object) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def _to_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _optional_bool(value: object | None) -> bool | None:
    return None if value is None or str(value).strip() == "" else _to_bool(value)


def _parse_date(value: object) -> date:
    text = str(value)
    for date_format in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    raise ValueError(f"Unsupported match date: {value}")




def main(path: str) -> None:
    try:
        evaluations = evaluate_walk_forward(load_rows(path))
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print_report(evaluations)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python ml/evaluate.py data/engineered_matches.csv")
    main(sys.argv[1])
