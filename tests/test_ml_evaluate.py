from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


def test_evaluate_script_reports_metrics(tmp_path: Path) -> None:
    csv_path = tmp_path / "matches.csv"
    rows = [
        {
            "home_team_id": "ars",
            "away_team_id": "mci",
            "home_goals": "2",
            "away_goals": "1",
            "home_recent_form_score": "0.78",
            "away_recent_form_score": "0.69",
            "h2h_win_rate_home": "0.42",
            "home_avg_goals_scored": "2.0",
            "away_avg_goals_conceded": "0.8",
            "home_squad_fifa_avg": "84.8",
            "away_squad_fifa_avg": "86.7",
            "home_key_player_out": "false",
            "away_key_player_out": "false",
            "home_days_since_last_match": "6",
            "away_days_since_last_match": "4",
            "home_xg_per_game_rolling": "1.92",
            "away_xga_per_game_rolling": "0.86",
        },
        {
            "home_team_id": "liv",
            "away_team_id": "tot",
            "home_goals": "1",
            "away_goals": "1",
            "home_recent_form_score": "0.73",
            "away_recent_form_score": "0.57",
            "h2h_win_rate_home": "0.58",
            "home_avg_goals_scored": "2.1",
            "away_avg_goals_conceded": "1.4",
            "home_squad_fifa_avg": "84.1",
            "away_squad_fifa_avg": "81.6",
            "home_key_player_out": "true",
            "away_key_player_out": "false",
            "home_days_since_last_match": "3",
            "away_days_since_last_match": "7",
            "home_xg_per_game_rolling": "1.98",
            "away_xga_per_game_rolling": "1.38",
        },
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    result = subprocess.run(
        [sys.executable, "ml/evaluate.py", str(csv_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Rows: 2" in result.stdout
    assert "Log-loss:" in result.stdout
    assert "Home-win Brier score:" in result.stdout
