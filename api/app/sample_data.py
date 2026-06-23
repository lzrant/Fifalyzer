from __future__ import annotations

from datetime import datetime, timedelta, timezone

NOW = datetime.now(timezone.utc).replace(microsecond=0)

TEAMS = {
    "ars": {
        "name": "Arsenal",
        "formation": "4-3-3",
        "recent_results": ["W", "W", "D", "W", "L"],
        "home_recent_form_score": 0.78,
        "away_recent_form_score": 0.69,
        "avg_goals_scored": 2.0,
        "avg_goals_conceded": 0.9,
        "squad_fifa_avg": 84.8,
        "xg_per_game": 1.92,
        "xga_per_game": 0.98,
        "key_player_out": False,
        "days_since_last_match": 6,
        "set_piece_index": 0.74,
        "data_freshness": NOW - timedelta(hours=2),
    },
    "mci": {
        "name": "Manchester City",
        "formation": "3-2-4-1",
        "recent_results": ["W", "D", "W", "W", "W"],
        "home_recent_form_score": 0.84,
        "away_recent_form_score": 0.81,
        "avg_goals_scored": 2.3,
        "avg_goals_conceded": 0.8,
        "squad_fifa_avg": 86.7,
        "xg_per_game": 2.18,
        "xga_per_game": 0.86,
        "key_player_out": False,
        "days_since_last_match": 4,
        "set_piece_index": 0.69,
        "data_freshness": NOW - timedelta(hours=1),
    },
    "liv": {
        "name": "Liverpool",
        "formation": "4-2-3-1",
        "recent_results": ["W", "L", "W", "D", "W"],
        "home_recent_form_score": 0.73,
        "away_recent_form_score": 0.66,
        "avg_goals_scored": 2.1,
        "avg_goals_conceded": 1.1,
        "squad_fifa_avg": 84.1,
        "xg_per_game": 1.98,
        "xga_per_game": 1.12,
        "key_player_out": True,
        "days_since_last_match": 3,
        "set_piece_index": 0.71,
        "data_freshness": NOW - timedelta(hours=3),
    },
    "tot": {
        "name": "Tottenham",
        "formation": "4-2-3-1",
        "recent_results": ["D", "W", "L", "W", "D"],
        "home_recent_form_score": 0.62,
        "away_recent_form_score": 0.57,
        "avg_goals_scored": 1.7,
        "avg_goals_conceded": 1.4,
        "squad_fifa_avg": 81.6,
        "xg_per_game": 1.54,
        "xga_per_game": 1.38,
        "key_player_out": False,
        "days_since_last_match": 7,
        "set_piece_index": 0.61,
        "data_freshness": NOW - timedelta(hours=5),
    },
}

H2H = {
    ("ars", "mci"): 0.42,
    ("mci", "ars"): 0.55,
    ("liv", "tot"): 0.58,
    ("tot", "liv"): 0.33,
    ("ars", "liv"): 0.47,
    ("mci", "tot"): 0.63,
}

PLAYERS = {
    "saka": {
        "name": "Bukayo Saka",
        "team_id": "ars",
        "position": "RW",
        "real_world_form": {
            "goals": 3,
            "assists": 2,
            "xg": 2.4,
            "key_passes": 13,
            "tackles": 6,
            "rating_per_match": 7.8,
        },
        "fifa_attributes": {
            "overall": 86,
            "pace": 85,
            "shooting": 82,
            "passing": 81,
            "dribbling": 88,
            "defending": 60,
            "physicality": 70,
        },
    },
    "haaland": {
        "name": "Erling Haaland",
        "team_id": "mci",
        "position": "ST",
        "real_world_form": {
            "goals": 5,
            "assists": 1,
            "xg": 4.6,
            "key_passes": 4,
            "tackles": 1,
            "rating_per_match": 8.2,
        },
        "fifa_attributes": {
            "overall": 91,
            "pace": 89,
            "shooting": 93,
            "passing": 66,
            "dribbling": 81,
            "defending": 45,
            "physicality": 88,
        },
    },
}

FIXTURES = [
    {
        "id": "fixture-001",
        "kickoff": NOW + timedelta(days=2),
        "competition": "Premier League",
        "home_team_id": "ars",
        "away_team_id": "mci",
    },
    {
        "id": "fixture-002",
        "kickoff": NOW + timedelta(days=3),
        "competition": "Premier League",
        "home_team_id": "liv",
        "away_team_id": "tot",
    },
]

STANDINGS = [
    ("mci", 29, 67),
    ("ars", 29, 64),
    ("liv", 29, 61),
    ("tot", 29, 54),
]

