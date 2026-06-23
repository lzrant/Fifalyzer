from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class SyncResult:
    source: str
    status: str
    records: list[dict[str, Any]]
    message: str


class FootballDataClient:
    base_url = "https://api.football-data.org/v4"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("FOOTBALL_DATA_API_KEY")

    async def fixtures(self, competition: str = "PL") -> SyncResult:
        if not self.api_key:
            return SyncResult("football-data", "unavailable", [], "Missing FOOTBALL_DATA_API_KEY")
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(
                f"{self.base_url}/competitions/{competition}/matches",
                headers={"X-Auth-Token": self.api_key},
            )
            response.raise_for_status()
            payload = response.json()
        return SyncResult("football-data", "ok", payload.get("matches", []), "Fetched fixtures")


class TheSportsDbClient:
    base_url = "https://www.thesportsdb.com/api/v1/json"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("THESPORTSDB_API_KEY") or "3"

    async def team_metadata(self, league: str = "English Premier League") -> SyncResult:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(f"{self.base_url}/{self.api_key}/search_all_teams.php", params={"l": league})
            response.raise_for_status()
            payload = response.json()
        return SyncResult("thesportsdb", "ok", payload.get("teams") or [], "Fetched team metadata")


def load_fifa_ratings_csv(path: str | None) -> SyncResult:
    if not path:
        return SyncResult("fifa-ratings", "unavailable", [], "No ratings file supplied")
    import csv
    from pathlib import Path

    file_path = Path(path)
    if not file_path.exists():
        return SyncResult("fifa-ratings", "unavailable", [], f"File not found: {path}")
    with file_path.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    return SyncResult("fifa-ratings", "ok", records, f"Loaded {len(records)} FIFA rating rows")

