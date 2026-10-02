from __future__ import annotations

import csv
from dataclasses import dataclass
from math import log
import sys
from pathlib import Path
from typing import Iterable

try:
    from .predictor import MatchFeatures, predict_match
except ImportError:
    from predictor import MatchFeatures, predict_match


LABELS = ("home", "draw", "away")


@dataclass(frozen=True)
class MatchRow:
    season: str
    label: str
    features: MatchFeatures
    market_probabilities: tuple[float, float, float] | None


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
    climatology: Metrics
    market: Metrics | None


def load_rows(path: str | Path) -> list[MatchRow]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [parse_row(row) for row in csv.DictReader(handle)]


def parse_row(row: dict[str, str]) -> MatchRow:
    home_goals = int(row["home_goals"])
    away_goals = int(row["away_goals"])
    return MatchRow(
        season=row["season"],
        label=label_from_score(home_goals, away_goals),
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
        ),
        market_probabilities=_market_probabilities(row),
    )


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
    splits = walk_forward_splits(rows)
    if not splits:
        raise ValueError("Need at least two seasons for walk-forward validation.")

    evaluations: list[SeasonEvaluation] = []
    for train_seasons, season, train_rows, test_rows in splits:
        climatology = climatology_probabilities(train_rows)
        labels = [row.label for row in test_rows]
        model_predictions = [model_probabilities(row) for row in test_rows]
        climatology_predictions = [climatology for _ in test_rows]
        market_rows = [row for row in test_rows if row.market_probabilities is not None]

        evaluations.append(
            SeasonEvaluation(
                season=season,
                train_seasons=train_seasons,
                test_rows=len(test_rows),
                model=calculate_metrics(labels, model_predictions),
                climatology=calculate_metrics(labels, climatology_predictions),
                market=calculate_metrics(
                    [row.label for row in market_rows],
                    [row.market_probabilities for row in market_rows if row.market_probabilities is not None],
                )
                if market_rows
                else None,
            )
        )
    return evaluations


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


def model_probabilities(row: MatchRow) -> tuple[float, float, float]:
    prediction = predict_match(row.features)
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
