from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "data-ingestion" / "football_data_uk.py"
SPEC = importlib.util.spec_from_file_location("football_data_uk", MODULE_PATH)
football_data_uk = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules["football_data_uk"] = football_data_uk
SPEC.loader.exec_module(football_data_uk)


def test_engineers_public_csv_rows_into_model_features() -> None:
    raw_rows = [
        _row("23/09/23", "Arsenal", "Tottenham", 2, 2, 13, 10, 6, 5),
        _row("30/09/23", "Bournemouth", "Arsenal", 0, 4, 8, 15, 1, 8),
        _row("08/10/23", "Arsenal", "Man City", 1, 0, 12, 4, 2, 1),
        _row("09/10/23", "Tottenham", "Liverpool", 2, 1, 14, 11, 6, 4),
        _row("21/10/23", "Chelsea", "Arsenal", 2, 2, 11, 12, 5, 3),
        _row("22/10/23", "Crystal Palace", "Tottenham", 0, 1, 8, 13, 2, 5),
        _row("28/10/23", "Arsenal", "Sheffield United", 5, 0, 18, 5, 8, 1),
        _row("29/10/23", "Tottenham", "Fulham", 2, 0, 15, 7, 6, 2),
        _row("04/11/23", "Newcastle", "Arsenal", 1, 0, 9, 14, 2, 4),
        _row("12/11/23", "Arsenal", "Burnley", 3, 1, 16, 8, 6, 3),
        _row("19/11/23", "Tottenham", "Arsenal", 1, 2, 12, 12, 5, 5),
    ]

    rows = football_data_uk.engineer_match_features(raw_rows)

    assert rows
    assert rows[0]["home_team_id"]
    assert 0 <= rows[0]["home_recent_form_score"] <= 1
    assert "market_home_probability" in rows[0]


def _row(
    date: str,
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    home_shots: int,
    away_shots: int,
    home_shots_on_target: int,
    away_shots_on_target: int,
) -> dict[str, str]:
    return {
        "season": "2324",
        "division": "E0",
        "Date": date,
        "HomeTeam": home,
        "AwayTeam": away,
        "FTHG": str(home_goals),
        "FTAG": str(away_goals),
        "HS": str(home_shots),
        "AS": str(away_shots),
        "HST": str(home_shots_on_target),
        "AST": str(away_shots_on_target),
        "AvgH": "2.10",
        "AvgD": "3.40",
        "AvgA": "3.65",
    }
