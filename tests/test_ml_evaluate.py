from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from ml.evaluate import (
    evaluate_walk_forward,
    load_rows,
    parse_row,
    ranked_probability_score,
    walk_forward_splits,
)


def test_ranked_probability_score_uses_ordered_home_draw_away_cdf() -> None:
    assert ranked_probability_score(["home"], [(1.0, 0.0, 0.0)]) == 0.0
    assert ranked_probability_score(["draw"], [(1.0, 0.0, 0.0)]) == 0.5


def test_walk_forward_split_never_trains_on_test_season() -> None:
    rows = [
        parse_row(_row("2223", "2", "1")),
        parse_row(_row("2324", "1", "1")),
        parse_row(_row("2425", "0", "1")),
    ]

    for train_seasons, test_season, train_rows, test_rows in walk_forward_splits(rows):
        assert test_season not in train_seasons
        assert all(row.season != test_season for row in train_rows)
        assert all(row.season == test_season for row in test_rows)


def test_blank_xg_values_are_parsed_as_missing_data() -> None:
    row = parse_row(_row("2324", "1", "0", home_xg="", away_xga=""))

    assert row.features.home_xg_per_game_rolling is None
    assert row.features.away_xga_per_game_rolling is None


def test_evaluate_script_reports_walk_forward_metrics_and_baselines(tmp_path: Path) -> None:
    csv_path = tmp_path / "matches.csv"
    rows = [
        _row("2223", "2", "1", home_xg="1.8", away_xga="1.1"),
        _row("2223", "0", "1", home_xg="0.9", away_xga="1.7"),
        _row("2324", "1", "1", home_xg="", away_xga=""),
        _row("2324", "3", "1", home_xg="2.2", away_xga="1.4"),
    ]
    _write_csv(csv_path, rows)

    result = subprocess.run(
        [sys.executable, "ml/evaluate.py", str(csv_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Season 2324" in result.stdout
    assert "Model:" in result.stdout
    assert "Climatology:" in result.stdout
    assert "Market:" in result.stdout
    assert "Ranked probability score:" in result.stdout
    assert "Reliability:" in result.stdout


def test_evaluate_walk_forward_calculates_all_baselines(tmp_path: Path) -> None:
    csv_path = tmp_path / "matches.csv"
    _write_csv(
        csv_path,
        [
            _row("2223", "2", "1"),
            _row("2223", "0", "1"),
            _row("2324", "1", "1"),
            _row("2324", "3", "1"),
        ],
    )

    evaluations = evaluate_walk_forward(load_rows(csv_path))

    assert len(evaluations) == 1
    assert evaluations[0].season == "2324"
    assert evaluations[0].market is not None
    assert evaluations[0].model.log_loss > 0
    assert evaluations[0].climatology.log_loss > 0


def _row(
    season: str,
    home_goals: str,
    away_goals: str,
    *,
    home_xg: str = "1.5",
    away_xga: str = "1.2",
) -> dict[str, str]:
    return {
        "season": season,
        "division": "E0",
        "date": "2024-08-01",
        "home_team_id": "home-fc",
        "away_team_id": "away-fc",
        "home_team": "Home FC",
        "away_team": "Away FC",
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_recent_form_score": "0.62",
        "away_recent_form_score": "0.48",
        "h2h_win_rate_home": "0.55",
        "home_avg_goals_scored": "1.7",
        "away_avg_goals_conceded": "1.3",
        "home_squad_fifa_avg": "78.0",
        "away_squad_fifa_avg": "75.0",
        "home_key_player_out": "false",
        "away_key_player_out": "false",
        "home_days_since_last_match": "5",
        "away_days_since_last_match": "4",
        "home_xg_per_game_rolling": home_xg,
        "away_xga_per_game_rolling": away_xga,
        "market_home_probability": "0.45",
        "market_draw_probability": "0.27",
        "market_away_probability": "0.28",
    }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
