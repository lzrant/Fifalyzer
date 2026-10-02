from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any

import httpx


FOOTBALL_DATA_UK_URL = "https://www.football-data.co.uk/mmz4281/{season}/{division}.csv"
DEFAULT_SEASONS = ("2223", "2324", "2425", "2526")
DEFAULT_DIVISION = "E0"


@dataclass(frozen=True)
class ScrapeResult:
    source: str
    status: str
    raw_records: int
    engineered_records: int
    output_path: str | None
    message: str


async def scrape_football_data_uk(
    *,
    seasons: tuple[str, ...] = DEFAULT_SEASONS,
    division: str = DEFAULT_DIVISION,
    output_path: str | Path | None = None,
) -> ScrapeResult:
    raw_rows: list[dict[str, str]] = []
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        for season in seasons:
            url = FOOTBALL_DATA_UK_URL.format(season=season, division=division)
            response = await client.get(url)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            raw_rows.extend(_read_csv(response.text, season=season, division=division))

    engineered_rows = engineer_match_features(raw_rows)
    written_path: str | None = None
    if output_path is not None:
        written_path = str(output_path)
        _write_engineered_csv(engineered_rows, output_path)

    return ScrapeResult(
        source="football-data.co.uk",
        status="ok" if engineered_rows else "unavailable",
        raw_records=len(raw_rows),
        engineered_records=len(engineered_rows),
        output_path=written_path,
        message=f"Downloaded {len(raw_rows)} raw rows and engineered {len(engineered_rows)} model rows.",
    )


def engineer_match_features(raw_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    parsed = [_parse_row(row) for row in raw_rows]
    matches = sorted((row for row in parsed if row is not None), key=lambda row: row["date"])
    state: dict[str, dict[str, Any]] = {}
    h2h: dict[tuple[str, str], list[float]] = {}
    engineered: list[dict[str, Any]] = []

    dates = sorted({match["date"].date() for match in matches})
    for match_date in dates:
        date_matches = [match for match in matches if match["date"].date() == match_date]
        for match in date_matches:
            home = match["home_team"]
            away = match["away_team"]
            home_state = state.setdefault(home, _blank_team_state())
            away_state = state.setdefault(away, _blank_team_state())
            home_days = _days_since(home_state["last_date"], match["date"])
            away_days = _days_since(away_state["last_date"], match["date"])

            if home_state["games"] >= 3 and away_state["games"] >= 3:
                engineered.append(_engineered_row(match, home_state, away_state, home_days, away_days, h2h))

        for match in date_matches:
            _update_team_state(state.setdefault(match["home_team"], _blank_team_state()), match, side="home")
            _update_team_state(state.setdefault(match["away_team"], _blank_team_state()), match, side="away")
            _update_h2h(h2h, match)

    return engineered


def _engineered_row(
    match: dict[str, Any],
    home_state: dict[str, Any],
    away_state: dict[str, Any],
    home_days: int,
    away_days: int,
    h2h: dict[tuple[str, str], list[float]],
) -> dict[str, Any]:
    home = match["home_team"]
    away = match["away_team"]
    return {
        "season": match["season"],
        "division": match["division"],
        "date": match["date"].date().isoformat(),
        "home_team_id": _team_id(home),
        "away_team_id": _team_id(away),
        "home_team": home,
        "away_team": away,
        "home_goals": match["home_goals"],
        "away_goals": match["away_goals"],
        "home_recent_form_score": _recent_average(home_state["points"], fallback=0.5) / 3,
        "away_recent_form_score": _recent_average(away_state["points"], fallback=0.5) / 3,
        "h2h_win_rate_home": _recent_average(h2h.get((home, away), []), fallback=0.5),
        "home_avg_goals_scored": _recent_average(home_state["goals_for"], fallback=1.35),
        "away_avg_goals_conceded": _recent_average(away_state["goals_against"], fallback=1.25),
        "home_squad_fifa_avg": 75.0,
        "away_squad_fifa_avg": 75.0,
        "squad_ratings_informative": "false",
        "home_key_player_out": "false",
        "away_key_player_out": "false",
        "key_player_data_informative": "false",
        "home_days_since_last_match": home_days,
        "away_days_since_last_match": away_days,
        "home_xg_per_game_rolling": _recent_average(home_state["xg_for_proxy"], fallback=1.35),
        "away_xga_per_game_rolling": _recent_average(away_state["xg_against_proxy"], fallback=1.25),
        "home_venue_goals_scored_rolling": _venue_average(home_state, "home", "goals_for"),
        "home_venue_goals_conceded_rolling": _venue_average(home_state, "home", "goals_against"),
        "away_venue_goals_scored_rolling": _venue_average(away_state, "away", "goals_for"),
        "away_venue_goals_conceded_rolling": _venue_average(away_state, "away", "goals_against"),
        "home_venue_shots_for_rolling": _venue_average(home_state, "home", "shots_for"),
        "home_venue_shots_against_rolling": _venue_average(home_state, "home", "shots_against"),
        "away_venue_shots_for_rolling": _venue_average(away_state, "away", "shots_for"),
        "away_venue_shots_against_rolling": _venue_average(away_state, "away", "shots_against"),
        "market_home_probability": match.get("market_home_probability"),
        "market_draw_probability": match.get("market_draw_probability"),
        "market_away_probability": match.get("market_away_probability"),
    }


def _read_csv(text: str, *, season: str, division: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row in csv.DictReader(StringIO(text)):
        if not row.get("HomeTeam") or not row.get("AwayTeam"):
            continue
        row["season"] = season
        row["division"] = division
        rows.append(row)
    return rows


def _parse_row(row: dict[str, str]) -> dict[str, Any] | None:
    try:
        home_goals = int(row["FTHG"])
        away_goals = int(row["FTAG"])
    except (KeyError, TypeError, ValueError):
        return None

    parsed = {
        "season": row["season"],
        "division": row["division"],
        "date": _parse_date(row.get("Date", "")),
        "home_team": row["HomeTeam"].strip(),
        "away_team": row["AwayTeam"].strip(),
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_shots": _optional_float(row.get("HS")),
        "away_shots": _optional_float(row.get("AS")),
        "home_shots_on_target": _optional_float(row.get("HST")),
        "away_shots_on_target": _optional_float(row.get("AST")),
    }
    market = _market_probabilities(row)
    if market:
        parsed.update(market)
    return parsed


def _parse_date(value: str) -> datetime:
    for date_format in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, date_format)
        except ValueError:
            continue
    raise ValueError(f"Unsupported match date: {value}")


def _blank_team_state() -> dict[str, Any]:
    return {
        "games": 0,
        "points": [],
        "goals_for": [],
        "goals_against": [],
        "xg_for_proxy": [],
        "xg_against_proxy": [],
        "venue": {
            "home": {key: [] for key in ("goals_for", "goals_against", "shots_for", "shots_against")},
            "away": {key: [] for key in ("goals_for", "goals_against", "shots_for", "shots_against")},
        },
        "last_date": None,
    }


def _update_team_state(state: dict[str, Any], match: dict[str, Any], *, side: str) -> None:
    is_home = side == "home"
    goals_for = match["home_goals"] if is_home else match["away_goals"]
    goals_against = match["away_goals"] if is_home else match["home_goals"]
    shots_for = match["home_shots"] if is_home else match["away_shots"]
    shots_against = match["away_shots"] if is_home else match["home_shots"]
    shots_on_target_for = match["home_shots_on_target"] if is_home else match["away_shots_on_target"]
    shots_on_target_against = match["away_shots_on_target"] if is_home else match["home_shots_on_target"]

    state["games"] += 1
    state["points"].append(_points(goals_for, goals_against))
    state["goals_for"].append(goals_for)
    state["goals_against"].append(goals_against)
    state["xg_for_proxy"].append(_xg_proxy(shots_for, shots_on_target_for, fallback=goals_for))
    state["xg_against_proxy"].append(_xg_proxy(shots_against, shots_on_target_against, fallback=goals_against))
    venue = state["venue"][side]
    venue["goals_for"].append(float(goals_for))
    venue["goals_against"].append(float(goals_against))
    if shots_for is not None:
        venue["shots_for"].append(shots_for)
    if shots_against is not None:
        venue["shots_against"].append(shots_against)
    state["last_date"] = match["date"]


def _venue_average(state: dict[str, Any], side: str, metric: str) -> float | None:
    values = state["venue"][side][metric]
    return _recent_average(values, fallback=0.0) if values else None


def _update_h2h(h2h: dict[tuple[str, str], list[float]], match: dict[str, Any]) -> None:
    home = match["home_team"]
    away = match["away_team"]
    home_points = _points(match["home_goals"], match["away_goals"])
    away_points = _points(match["away_goals"], match["home_goals"])
    h2h.setdefault((home, away), []).append(home_points / 3)
    h2h.setdefault((away, home), []).append(away_points / 3)


def _points(goals_for: int, goals_against: int) -> int:
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


def _xg_proxy(shots: float | None, shots_on_target: float | None, *, fallback: int) -> float:
    if shots is None or shots_on_target is None:
        return float(fallback)
    return max(0.05, shots * 0.065 + shots_on_target * 0.14)


def _market_probabilities(row: dict[str, str]) -> dict[str, float] | None:
    odds = [_optional_float(row.get(key)) for key in ("AvgH", "AvgD", "AvgA")]
    if any(value is None or value <= 1.0 for value in odds):
        odds = [_optional_float(row.get(key)) for key in ("B365H", "B365D", "B365A")]
    if any(value is None or value <= 1.0 for value in odds):
        return None
    raw_home, raw_draw, raw_away = (1 / odds[0], 1 / odds[1], 1 / odds[2])
    total = raw_home + raw_draw + raw_away
    return {
        "market_home_probability": round(raw_home / total, 4),
        "market_draw_probability": round(raw_draw / total, 4),
        "market_away_probability": round(raw_away / total, 4),
    }


def _optional_float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _recent_average(values: list[float], *, fallback: float, window: int = 5) -> float:
    if not values:
        return fallback
    sample = values[-window:]
    return round(sum(sample) / len(sample), 4)


def _days_since(previous: datetime | None, current: datetime) -> int:
    if previous is None:
        return 7
    return max(0, (current - previous).days)


def _team_id(team: str) -> str:
    return "".join(char.lower() if char.isalnum() else "-" for char in team).strip("-")


def _write_engineered_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
