# Futlyzer Football AI Analyzer

Futlyzer is a full-stack football analysis starter app that combines real-world match form with FIFA/EA FC style squad ratings to produce transparent match predictions, player impact signals, tactical notes, and projected league context.

The project is intentionally honest about data quality: predictions include freshness, confidence, missing-data warnings, and clear separation between real-world stats and FIFA attributes.

## Project Layout

```text
api/              FastAPI service and REST endpoints
ml/               Baseline prediction engine and evaluation helpers
data-ingestion/   API client and sync scripts for external data sources
frontend/         React dashboard
```

## Quick Start

### Backend

```bash
cd api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The dashboard expects the API at `http://localhost:8000` by default. Set `VITE_API_BASE_URL` to change it.

### One-command local stack

```bash
docker compose up --build
```

## Environment Variables

Create a local `.env` file or export the variables your data tier supports:

```bash
FOOTBALL_DATA_API_KEY=
API_FOOTBALL_KEY=
THESPORTSDB_API_KEY=
ODDS_API_KEY=
DATABASE_URL=postgresql+psycopg://futlyzer:futlyzer@db:5432/futlyzer
REDIS_URL=redis://redis:6379/0
```

The app runs without keys using bundled sample data. External API sync scripts will mark records as unavailable instead of fabricating data.

## API Endpoints

- `GET /health` - service status
- `POST /predict` - match prediction with tactical and analyst summary
- `GET /fixtures` - upcoming fixtures with precomputed predictions
- `GET /player/{id}` - player profile with FIFA and real-world form
- `GET /team/{id}/form` - team form and squad quality summary
- `GET /standings` - league table with projected points

## Retraining

The baseline model is deterministic and explainable. To evaluate it on historical match rows:

```bash
python ml/evaluate.py data/sample_matches.csv
```

Expected CSV columns:

```text
home_team_id,away_team_id,home_goals,away_goals,home_recent_form_score,away_recent_form_score,h2h_win_rate_home,home_avg_goals_scored,away_avg_goals_conceded,home_squad_fifa_avg,away_squad_fifa_avg,home_key_player_out,away_key_player_out,home_days_since_last_match,away_days_since_last_match,home_xg_per_game_rolling,away_xga_per_game_rolling
```

Evaluate with log-loss and Brier score, then replace `ml/predictor.py` with a trained scikit-learn or XGBoost model while preserving the public `predict_match` contract.

## Data Honesty Rules

- Never blend FIFA ratings and real-world stats without labels.
- Show `insufficient_data` when inputs are missing or stale.
- Surface `data_freshness` and `confidence_score` with every prediction.
- Treat odds-derived value signals as model-market divergence, not betting advice.

