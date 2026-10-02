# Data Ingestion

This folder contains sync entry points for external football and FIFA/EA FC data sources.

The scripts are designed to be conservative: when credentials are missing or a provider does not return data, the sync result contains an explicit unavailable status instead of invented records.

## Commands

```bash
python sync_sources.py --source football-data
python sync_sources.py --source football-data-uk --seasons 2223 2324 2425 2526 --output ../data/engineered_matches.csv
python sync_sources.py --source thesportsdb
python sync_sources.py --source fifa-ratings --file ../data/fifa_ratings.csv
```

`football-data-uk` downloads public CSV files from `football-data.co.uk` using URLs like
`https://www.football-data.co.uk/mmz4281/2526/E0.csv`, then transforms completed match rows into
the ML feature contract used by `ml/evaluate.py` and the API predictor. The engineered file includes
rolling form, rolling goals, rest days, shot-based expected-goals proxies, head-to-head history, and
market-implied probabilities when odds columns are available.

Production deployments should schedule these commands with Celery beat or another scheduler every 15 minutes on match days and less frequently outside live windows.
