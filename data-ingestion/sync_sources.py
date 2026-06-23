from __future__ import annotations

import argparse
import asyncio
import json

from clients import FootballDataClient, TheSportsDbClient, load_fifa_ratings_csv


async def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Futlyzer data sources")
    parser.add_argument("--source", choices=["football-data", "thesportsdb", "fifa-ratings"], required=True)
    parser.add_argument("--competition", default="PL")
    parser.add_argument("--league", default="English Premier League")
    parser.add_argument("--file")
    args = parser.parse_args()

    if args.source == "football-data":
        result = await FootballDataClient().fixtures(args.competition)
    elif args.source == "thesportsdb":
        result = await TheSportsDbClient().team_metadata(args.league)
    else:
        result = load_fifa_ratings_csv(args.file)

    print(json.dumps(result.__dict__, default=str, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

