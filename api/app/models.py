from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    home_team_id: str
    away_team_id: str
    home_formation: str | None = None
    away_formation: str | None = None
    include_live_state: bool = False
    minute: int | None = Field(default=None, ge=0, le=130)
    home_goals: int | None = Field(default=None, ge=0)
    away_goals: int | None = Field(default=None, ge=0)


class CustomPredictionRequest(BaseModel):
    home_team: str = Field(min_length=1)
    away_team: str = Field(min_length=1)
    home_recent_form_score: float = Field(ge=0, le=1)
    away_recent_form_score: float = Field(ge=0, le=1)
    h2h_win_rate_home: float = Field(ge=0, le=1)
    home_avg_goals_scored: float = Field(ge=0)
    away_avg_goals_conceded: float = Field(ge=0)
    home_squad_fifa_avg: float = Field(ge=0, le=99)
    away_squad_fifa_avg: float = Field(ge=0, le=99)
    home_key_player_out: bool = False
    away_key_player_out: bool = False
    home_days_since_last_match: int = Field(ge=0)
    away_days_since_last_match: int = Field(ge=0)
    home_xg_per_game_rolling: float | None = Field(default=None, ge=0)
    away_xga_per_game_rolling: float | None = Field(default=None, ge=0)
    home_venue_goals_scored_rolling: float | None = Field(default=None, ge=0)
    home_venue_goals_conceded_rolling: float | None = Field(default=None, ge=0)
    away_venue_goals_scored_rolling: float | None = Field(default=None, ge=0)
    away_venue_goals_conceded_rolling: float | None = Field(default=None, ge=0)
    home_venue_shots_for_rolling: float | None = Field(default=None, ge=0)
    home_venue_shots_against_rolling: float | None = Field(default=None, ge=0)
    away_venue_shots_for_rolling: float | None = Field(default=None, ge=0)
    away_venue_shots_against_rolling: float | None = Field(default=None, ge=0)
    squad_ratings_informative: bool | None = None
    key_player_data_informative: bool | None = None
    home_team_attack_rating: float | None = Field(default=None)
    home_team_defense_rating: float | None = Field(default=None)
    away_team_attack_rating: float | None = Field(default=None)
    away_team_defense_rating: float | None = Field(default=None)
    team_ratings_informative: bool | None = None
    market_home_probability: float | None = Field(default=None, ge=0, le=1)
    market_draw_probability: float | None = Field(default=None, ge=0, le=1)
    market_away_probability: float | None = Field(default=None, ge=0, le=1)
    home_formation: str | None = None
    away_formation: str | None = None
    include_live_state: bool = False
    minute: int | None = Field(default=None, ge=0, le=130)
    home_goals: int | None = Field(default=None, ge=0)
    away_goals: int | None = Field(default=None, ge=0)


class ProbabilityBreakdown(BaseModel):
    home_win: float
    draw: float
    away_win: float


class TacticalReport(BaseModel):
    zone_edges: list[str]
    key_battles: list[str]
    set_piece_threat: str


class PredictionResponse(BaseModel):
    match_id: str
    home_team: str
    away_team: str
    probabilities: ProbabilityBreakdown
    confidence_score: float
    predicted_scoreline: str
    upset_alert: bool
    insufficient_data: bool
    data_freshness: datetime
    drivers: list[str]
    tactical_report: TacticalReport
    analyst_summary: str
    model_vs_market_divergence: dict[str, float] | None = None


class Fixture(BaseModel):
    id: str
    kickoff: datetime
    competition: str
    home_team_id: str
    away_team_id: str
    home_team: str
    away_team: str
    prediction: PredictionResponse


class PlayerCard(BaseModel):
    id: str
    name: str
    team_id: str
    position: str
    real_world_form: dict[str, float]
    fifa_attributes: dict[str, int]
    discrepancy_label: Literal["underrated", "overrated", "aligned"]
    impact_score: float
    insufficient_data: bool


class TeamForm(BaseModel):
    id: str
    name: str
    recent_results: list[str]
    weighted_form_score: float
    squad_fifa_average: float
    xg_per_game: float | None
    xga_per_game: float | None
    key_player_out: bool
    data_freshness: datetime


class StandingRow(BaseModel):
    rank: int
    team_id: str
    team: str
    played: int
    points: int
    projected_points: int
    model_note: str
