from __future__ import annotations

from fastapi.testclient import TestClient

from api.app.main import app


def test_custom_prediction_endpoint_accepts_user_match_data() -> None:
    client = TestClient(app)

    response = client.post(
        "/predict/custom",
        json={
            "home_team": "Arsenal",
            "away_team": "Manchester City",
            "home_recent_form_score": 0.78,
            "away_recent_form_score": 0.81,
            "h2h_win_rate_home": 0.42,
            "home_avg_goals_scored": 2.0,
            "away_avg_goals_conceded": 0.8,
            "home_squad_fifa_avg": 87.0,
            "away_squad_fifa_avg": 89.7,
            "home_key_player_out": False,
            "away_key_player_out": False,
            "home_days_since_last_match": 6,
            "away_days_since_last_match": 4,
            "home_xg_per_game_rolling": 1.92,
            "away_xga_per_game_rolling": 0.86,
            "home_formation": "4-3-3",
            "away_formation": "3-2-4-1",
        },
    )

    payload = response.json()
    assert response.status_code == 200
    assert payload["home_team"] == "Arsenal"
    assert payload["away_team"] == "Manchester City"
    assert payload["predicted_scoreline"]
    assert round(sum(payload["probabilities"].values()), 3) == 1.0
