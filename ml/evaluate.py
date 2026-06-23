from __future__ import annotations

import csv
import sys
from pathlib import Path

from sklearn.metrics import brier_score_loss, log_loss

from predictor import MatchFeatures, predict_match


def main(path: str) -> None:
    rows = list(csv.DictReader(Path(path).open()))
    if not rows:
        raise SystemExit("No rows found.")

    y_true: list[str] = []
    y_pred: list[list[float]] = []
    home_win_true: list[int] = []
    home_win_pred: list[float] = []

    for row in rows:
        home_goals = int(row["home_goals"])
        away_goals = int(row["away_goals"])
        label = "home" if home_goals > away_goals else "away" if away_goals > home_goals else "draw"
        prediction = predict_match(
            MatchFeatures(
                home_recent_form_score=float(row["home_recent_form_score"]),
                away_recent_form_score=float(row["away_recent_form_score"]),
                h2h_win_rate_home=float(row["h2h_win_rate_home"]),
                home_avg_goals_scored=float(row["home_avg_goals_scored"]),
                away_avg_goals_conceded=float(row["away_avg_goals_conceded"]),
                home_squad_fifa_avg=float(row["home_squad_fifa_avg"]),
                away_squad_fifa_avg=float(row["away_squad_fifa_avg"]),
                home_key_player_out=row["home_key_player_out"].lower() == "true",
                away_key_player_out=row["away_key_player_out"].lower() == "true",
                home_days_since_last_match=int(row["home_days_since_last_match"]),
                away_days_since_last_match=int(row["away_days_since_last_match"]),
                home_xg_per_game_rolling=float(row["home_xg_per_game_rolling"]),
                away_xga_per_game_rolling=float(row["away_xga_per_game_rolling"]),
            )
        )
        y_true.append(label)
        y_pred.append([prediction.home_win, prediction.draw, prediction.away_win])
        home_win_true.append(1 if label == "home" else 0)
        home_win_pred.append(prediction.home_win)

    print(f"Rows: {len(rows)}")
    print(f"Log-loss: {log_loss(y_true, y_pred, labels=['home', 'draw', 'away']):.4f}")
    print(f"Home-win Brier score: {brier_score_loss(home_win_true, home_win_pred):.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python ml/evaluate.py data/sample_matches.csv")
    main(sys.argv[1])

