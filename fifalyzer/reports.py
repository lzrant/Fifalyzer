from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .aggregation import position_summary, team_summary, top_players, value_opportunities
from .cleaning import CleanDataset
from .validation import ValidationReport


@dataclass(frozen=True)
class AnalysisReport:
    validation: ValidationReport
    kpis: dict[str, Any]
    team_summary: list[dict[str, object]]
    position_summary: list[dict[str, object]]
    top_players: list[dict[str, object]]
    value_opportunities: list[dict[str, object]]
    recommendations: list[str]
    visualizations: dict[str, dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["validation"]["passed"] = self.validation.passed
        return payload

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def build_report(dataset: CleanDataset) -> AnalysisReport:
    if not dataset.validation.passed:
        return AnalysisReport(
            validation=dataset.validation,
            kpis={},
            team_summary=[],
            position_summary=[],
            top_players=[],
            value_opportunities=[],
            recommendations=[],
            visualizations={},
        )

    teams = team_summary(dataset)
    positions = position_summary(dataset)
    top = top_players(dataset)
    opportunities = value_opportunities(dataset)
    kpis = _kpis(dataset)
    return AnalysisReport(
        validation=dataset.validation,
        kpis=kpis,
        team_summary=teams,
        position_summary=positions,
        top_players=top,
        value_opportunities=opportunities,
        recommendations=_recommendations(teams, opportunities, kpis),
        visualizations=_visualizations(dataset, teams),
    )


def _kpis(dataset: CleanDataset) -> dict[str, object]:
    columns = dataset.columns
    return {
        "players_analyzed": dataset.row_count - dataset.validation.invalid_row_count,
        "teams_analyzed": int(len(np.unique(columns["team"]))),
        "avg_overall": round(float(np.mean(columns["overall"])), 2),
        "avg_potential": round(float(np.mean(columns["potential"])), 2),
        "total_market_value_eur": round(float(np.sum(columns["value_eur"])), 2),
        "median_player_value_eur": round(float(np.median(columns["value_eur"])), 2),
    }


def _recommendations(
    teams: list[dict[str, object]],
    opportunities: list[dict[str, object]],
    kpis: dict[str, object],
) -> list[str]:
    recommendations: list[str] = []
    if teams:
        strongest = teams[0]
        recommendations.append(
            f"{strongest['team']} has the highest average overall rating ({strongest['avg_overall']}); benchmark squad depth against this profile."
        )
    if opportunities:
        player = opportunities[0]
        recommendations.append(
            f"Prioritize scouting {player['player']} ({player['team']}) because the potential gap and value score are strongest in this dataset."
        )
    if float(kpis.get("avg_potential", 0)) - float(kpis.get("avg_overall", 0)) >= 4:
        recommendations.append("The dataset has meaningful development upside; segment younger players for long-term squad planning.")
    return recommendations


def _visualizations(dataset: CleanDataset, teams: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    columns = dataset.columns
    scatter_indexes = np.argsort(columns["overall"])[::-1][:200]
    return {
        "team_strength_bar": {
            "type": "bar",
            "title": "Average Overall Rating by Team",
            "x": [row["team"] for row in teams],
            "y": [row["avg_overall"] for row in teams],
        },
        "potential_vs_value_scatter": {
            "type": "scatter",
            "title": "Potential vs Market Value",
            "points": [
                {
                    "player": str(columns["player"][index]),
                    "team": str(columns["team"][index]),
                    "potential": float(columns["potential"][index]),
                    "value_eur": float(columns["value_eur"][index]),
                }
                for index in scatter_indexes
            ],
        },
    }
