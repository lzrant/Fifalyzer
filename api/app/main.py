from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ml.predictor import MatchFeatures, predict_match

from .models import (
    CustomPredictionRequest,
    Fixture,
    PlayerCard,
    PredictionRequest,
    PredictionResponse,
    ProbabilityBreakdown,
    StandingRow,
    TacticalReport,
    TeamForm,
)
from .sample_data import FIXTURES, H2H, NOW, PLAYERS, STANDINGS, TEAMS

app = FastAPI(title="Futlyzer Football AI Analyzer", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    return _build_prediction(request)


@app.post("/predict/custom", response_model=PredictionResponse)
def predict_custom(request: CustomPredictionRequest) -> PredictionResponse:
    features = MatchFeatures(
        home_recent_form_score=request.home_recent_form_score,
        away_recent_form_score=request.away_recent_form_score,
        h2h_win_rate_home=request.h2h_win_rate_home,
        home_avg_goals_scored=request.home_avg_goals_scored,
        away_avg_goals_conceded=request.away_avg_goals_conceded,
        home_squad_fifa_avg=request.home_squad_fifa_avg,
        away_squad_fifa_avg=request.away_squad_fifa_avg,
        home_key_player_out=request.home_key_player_out,
        away_key_player_out=request.away_key_player_out,
        home_days_since_last_match=request.home_days_since_last_match,
        away_days_since_last_match=request.away_days_since_last_match,
        home_xg_per_game_rolling=request.home_xg_per_game_rolling,
        away_xga_per_game_rolling=request.away_xga_per_game_rolling,
        home_venue_goals_scored_rolling=request.home_venue_goals_scored_rolling,
        home_venue_goals_conceded_rolling=request.home_venue_goals_conceded_rolling,
        away_venue_goals_scored_rolling=request.away_venue_goals_scored_rolling,
        away_venue_goals_conceded_rolling=request.away_venue_goals_conceded_rolling,
        home_venue_shots_for_rolling=request.home_venue_shots_for_rolling,
        home_venue_shots_against_rolling=request.home_venue_shots_against_rolling,
        away_venue_shots_for_rolling=request.away_venue_shots_for_rolling,
        away_venue_shots_against_rolling=request.away_venue_shots_against_rolling,
        squad_ratings_informative=request.squad_ratings_informative,
        key_player_data_informative=request.key_player_data_informative,
        home_team_attack_rating=request.home_team_attack_rating,
        home_team_defense_rating=request.home_team_defense_rating,
        away_team_attack_rating=request.away_team_attack_rating,
        away_team_defense_rating=request.away_team_defense_rating,
        team_ratings_informative=request.team_ratings_informative,
        market_home_probability=request.market_home_probability,
        market_draw_probability=request.market_draw_probability,
        market_away_probability=request.market_away_probability,
        minute=request.minute if request.include_live_state else None,
        home_goals=request.home_goals if request.include_live_state else None,
        away_goals=request.away_goals if request.include_live_state else None,
    )
    prediction = predict_match(features)
    tactical_report = _tactical_report(
        home_name=request.home_team,
        away_name=request.away_team,
        home_formation=request.home_formation or "4-3-3",
        away_formation=request.away_formation or "4-2-3-1",
        home_set_piece=request.home_squad_fifa_avg / 99,
        away_set_piece=request.away_squad_fifa_avg / 99,
    )

    return PredictionResponse(
        match_id=f"custom-{request.home_team.lower().replace(' ', '-')}-{request.away_team.lower().replace(' ', '-')}",
        home_team=request.home_team,
        away_team=request.away_team,
        probabilities=ProbabilityBreakdown(
            home_win=prediction.home_win,
            draw=prediction.draw,
            away_win=prediction.away_win,
        ),
        confidence_score=prediction.confidence_score,
        predicted_scoreline=prediction.predicted_scoreline,
        upset_alert=prediction.upset_alert,
        insufficient_data=prediction.insufficient_data,
        data_freshness=NOW,
        drivers=prediction.drivers,
        tactical_report=tactical_report,
        analyst_summary=_summary(request.home_team, request.away_team, prediction.drivers, prediction.confidence_score),
        model_vs_market_divergence=prediction.model_vs_market_divergence,
    )


@app.get("/fixtures", response_model=list[Fixture])
def fixtures() -> list[Fixture]:
    return [
        Fixture(
            id=fixture["id"],
            kickoff=fixture["kickoff"],
            competition=fixture["competition"],
            home_team_id=fixture["home_team_id"],
            away_team_id=fixture["away_team_id"],
            home_team=TEAMS[fixture["home_team_id"]]["name"],
            away_team=TEAMS[fixture["away_team_id"]]["name"],
            prediction=_build_prediction(
                PredictionRequest(
                    home_team_id=fixture["home_team_id"],
                    away_team_id=fixture["away_team_id"],
                )
            ),
        )
        for fixture in FIXTURES
    ]


@app.get("/player/{player_id}", response_model=PlayerCard)
def player(player_id: str) -> PlayerCard:
    record = PLAYERS.get(player_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Player not found")

    form_rating = record["real_world_form"]["rating_per_match"]
    fifa_overall = record["fifa_attributes"]["overall"]
    form_proxy = min(99, round(form_rating * 11.2))
    delta = form_proxy - fifa_overall
    label = "underrated" if delta >= 4 else "overrated" if delta <= -4 else "aligned"
    impact_score = min(99, round((form_proxy * 0.55) + (fifa_overall * 0.45), 1))

    return PlayerCard(
        id=player_id,
        name=record["name"],
        team_id=record["team_id"],
        position=record["position"],
        real_world_form=record["real_world_form"],
        fifa_attributes=record["fifa_attributes"],
        discrepancy_label=label,
        impact_score=impact_score,
        insufficient_data=False,
    )


@app.get("/team/{team_id}/form", response_model=TeamForm)
def team_form(team_id: str) -> TeamForm:
    team = _team_or_404(team_id)
    return TeamForm(
        id=team_id,
        name=team["name"],
        recent_results=team["recent_results"],
        weighted_form_score=team["home_recent_form_score"],
        squad_fifa_average=team["squad_fifa_avg"],
        xg_per_game=team["xg_per_game"],
        xga_per_game=team["xga_per_game"],
        key_player_out=team["key_player_out"],
        data_freshness=team["data_freshness"],
    )


@app.get("/standings", response_model=list[StandingRow])
def standings() -> list[StandingRow]:
    rows: list[StandingRow] = []
    for rank, (team_id, played, points) in enumerate(STANDINGS, start=1):
        team = TEAMS[team_id]
        projected = points + round((38 - played) * team["home_recent_form_score"] * 2.05)
        rows.append(
            StandingRow(
                rank=rank,
                team_id=team_id,
                team=team["name"],
                played=played,
                points=points,
                projected_points=projected,
                model_note="Projection blends current points, weighted form, and squad FIFA average.",
            )
        )
    return rows


def _build_prediction(request: PredictionRequest) -> PredictionResponse:
    home = _team_or_404(request.home_team_id)
    away = _team_or_404(request.away_team_id)
    h2h_home = H2H.get((request.home_team_id, request.away_team_id), 0.5)
    prediction = predict_match(
        MatchFeatures(
            home_recent_form_score=home["home_recent_form_score"],
            away_recent_form_score=away["away_recent_form_score"],
            h2h_win_rate_home=h2h_home,
            home_avg_goals_scored=home["avg_goals_scored"],
            away_avg_goals_conceded=away["avg_goals_conceded"],
            home_squad_fifa_avg=home["squad_fifa_avg"],
            away_squad_fifa_avg=away["squad_fifa_avg"],
            home_key_player_out=home["key_player_out"],
            away_key_player_out=away["key_player_out"],
            home_days_since_last_match=home["days_since_last_match"],
            away_days_since_last_match=away["days_since_last_match"],
            home_xg_per_game_rolling=home["xg_per_game"],
            away_xga_per_game_rolling=away["xga_per_game"],
            minute=request.minute if request.include_live_state else None,
            home_goals=request.home_goals if request.include_live_state else None,
            away_goals=request.away_goals if request.include_live_state else None,
        )
    )
    tactical_report = _tactical_report(
        home_name=home["name"],
        away_name=away["name"],
        home_formation=request.home_formation or home["formation"],
        away_formation=request.away_formation or away["formation"],
        home_set_piece=home["set_piece_index"],
        away_set_piece=away["set_piece_index"],
    )

    return PredictionResponse(
        match_id=f"{request.home_team_id}-{request.away_team_id}",
        home_team=home["name"],
        away_team=away["name"],
        probabilities=ProbabilityBreakdown(
            home_win=prediction.home_win,
            draw=prediction.draw,
            away_win=prediction.away_win,
        ),
        confidence_score=prediction.confidence_score,
        predicted_scoreline=prediction.predicted_scoreline,
        upset_alert=prediction.upset_alert,
        insufficient_data=prediction.insufficient_data,
        data_freshness=min(home["data_freshness"], away["data_freshness"]),
        drivers=prediction.drivers,
        tactical_report=tactical_report,
        analyst_summary=_summary(home["name"], away["name"], prediction.drivers, prediction.confidence_score),
        model_vs_market_divergence=prediction.model_vs_market_divergence,
    )


def _team_or_404(team_id: str) -> dict:
    team = TEAMS.get(team_id)
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")
    return team


def _tactical_report(
    *,
    home_name: str,
    away_name: str,
    home_formation: str,
    away_formation: str,
    home_set_piece: float,
    away_set_piece: float,
) -> TacticalReport:
    width_note = (
        f"{home_name}'s wide lanes should be productive against {away_formation}"
        if home_formation.startswith("4-3-3")
        else f"{away_name} may compress central zones against {home_formation}"
    )
    midfield_note = f"The {home_formation} vs {away_formation} matchup turns midfield spacing into the main control point."
    set_piece = (
        f"{home_name} carries the stronger set-piece profile."
        if home_set_piece >= away_set_piece
        else f"{away_name} carries the stronger set-piece profile."
    )
    return TacticalReport(
        zone_edges=[width_note, midfield_note],
        key_battles=[
            "Right winger vs left back is the highest-leverage flank battle.",
            "Defensive midfielder pressure resistance will shape transition quality.",
        ],
        set_piece_threat=set_piece,
    )


def _summary(home_name: str, away_name: str, drivers: list[str], confidence: float) -> str:
    lead = drivers[0] if drivers else "balanced team profiles keep the match close"
    support = drivers[1] if len(drivers) > 1 else "the model has limited separation between the teams"
    qualifier = "high" if confidence >= 0.75 else "moderate" if confidence >= 0.55 else "low"
    return (
        f"{home_name} vs {away_name} is primarily shaped by {lead}. "
        f"A secondary signal is that {support}. "
        f"The confidence band is {qualifier}, so the probabilities should be read with the displayed data freshness and missing-data flags."
    )
