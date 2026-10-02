from __future__ import annotations

import numpy as np

from .cleaning import CleanDataset


def team_summary(dataset: CleanDataset) -> list[dict[str, object]]:
    columns = dataset.columns
    teams = np.unique(columns["team"])
    rows: list[dict[str, object]] = []
    for team in teams:
        mask = columns["team"] == team
        overall = columns["overall"][mask]
        potential = columns["potential"][mask]
        value = columns["value_eur"][mask]
        age = columns["age"][mask]
        players = columns["player"][mask]
        best_index = int(np.argmax(overall))
        rows.append(
            {
                "team": str(team),
                "players": int(np.sum(mask)),
                "avg_overall": round(float(np.mean(overall)), 2),
                "avg_potential": round(float(np.mean(potential)), 2),
                "avg_age": round(float(np.mean(age)), 2),
                "total_value_eur": round(float(np.sum(value)), 2),
                "best_player": str(players[best_index]),
                "best_player_overall": int(overall[best_index]),
            }
        )
    return sorted(rows, key=lambda row: (-float(row["avg_overall"]), str(row["team"])))


def position_summary(dataset: CleanDataset) -> list[dict[str, object]]:
    columns = dataset.columns
    positions = np.unique(columns["position"])
    rows: list[dict[str, object]] = []
    for position in positions:
        mask = columns["position"] == position
        rows.append(
            {
                "position": str(position),
                "players": int(np.sum(mask)),
                "avg_overall": round(float(np.mean(columns["overall"][mask])), 2),
                "avg_potential": round(float(np.mean(columns["potential"][mask])), 2),
                "avg_value_eur": round(float(np.mean(columns["value_eur"][mask])), 2),
            }
        )
    return sorted(rows, key=lambda row: (-float(row["avg_overall"]), str(row["position"])))


def top_players(dataset: CleanDataset, *, limit: int = 10) -> list[dict[str, object]]:
    order = np.argsort(dataset.columns["overall"])[::-1][:limit]
    return [_player_row(dataset, index) for index in order]


def value_opportunities(dataset: CleanDataset, *, limit: int = 10) -> list[dict[str, object]]:
    columns = dataset.columns
    value = np.maximum(columns["value_eur"], 1.0)
    upside = columns["potential"] - columns["overall"]
    affordability = 1 / np.log10(value + 10)
    score = (upside * 3.0) + ((99 - columns["age"]) * 0.05) + (affordability * 10)
    eligible = (upside >= 4) & (columns["age"] <= 25)
    indexes = np.where(eligible)[0]
    if indexes.size == 0:
        return []
    order = indexes[np.argsort(score[indexes])[::-1]][:limit]
    return [_player_row(dataset, index, value_score=round(float(score[index]), 2)) for index in order]


def _player_row(dataset: CleanDataset, index: int, *, value_score: float | None = None) -> dict[str, object]:
    columns = dataset.columns
    row: dict[str, object] = {
        "player": str(columns["player"][index]),
        "team": str(columns["team"][index]),
        "position": str(columns["position"][index]),
        "age": int(columns["age"][index]),
        "overall": int(columns["overall"][index]),
        "potential": int(columns["potential"][index]),
        "value_eur": round(float(columns["value_eur"][index]), 2),
        "wage_eur": round(float(columns["wage_eur"][index]), 2),
    }
    if value_score is not None:
        row["value_score"] = value_score
    return row
