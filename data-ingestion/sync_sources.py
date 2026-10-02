from __future__ import annotations

import argparse
import asyncio
import json

from clients import FootballDataClient, TheSportsDbClient, load_fifa_ratings_csv
from football_data_uk import scrape_football_data_uk


async def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Futlyzer data sources")
    parser.add_argument("--source", choices=["football-data", "football-data-uk", "thesportsdb", "fifa-ratings"], required=True)
    parser.add_argument("--competition", default="PL")
    parser.add_argument("--division", default="E0")
    parser.add_argument("--seasons", nargs="+", default=["2223", "2324", "2425", "2526"])
    parser.add_argument("--league", default="English Premier League")
    parser.add_argument("--file")
    parser.add_argument("--output", default="../data/engineered_matches.csv")
    args = parser.parse_args()

    if args.source == "football-data":
        result = await FootballDataClient().fixtures(args.competition)
    elif args.source == "football-data-uk":
        result = await scrape_football_data_uk(
            seasons=tuple(args.seasons),
            division=args.division,
            output_path=args.output,
        )
    elif args.source == "thesportsdb":
        result = await TheSportsDbClient().team_metadata(args.league)
    else:
        result = load_fifa_ratings_csv(args.file)

    print(json.dumps(result.__dict__, default=str, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
