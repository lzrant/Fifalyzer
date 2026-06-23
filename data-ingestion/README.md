# Data Ingestion

This folder contains sync entry points for external football and FIFA/EA FC data sources.

The scripts are designed to be conservative: when credentials are missing or a provider does not return data, the sync result contains an explicit unavailable status instead of invented records.

## Commands

```bash
python sync_sources.py --source football-data
python sync_sources.py --source thesportsdb
python sync_sources.py --source fifa-ratings --file ../data/fifa_ratings.csv
```

Production deployments should schedule these commands with Celery beat or another scheduler every 15 minutes on match days and less frequently outside live windows.

