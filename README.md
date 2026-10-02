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

## Fifalyzer CSV Analysis

Futlyzer includes `fifalyzer`, a Python data-analysis pipeline for FIFA/EA FC player stats CSV files. It ingests raw exports, normalizes common FIFA column names, validates data quality, aggregates squad and position trends, and produces report-ready JSON with visualization specs.

```bash
python -m fifalyzer.cli path/to/fifa_stats.csv --output reports/fifa_report.json
```

The pipeline is split into focused modules:

- `fifalyzer.parsing` - CSV ingestion, header normalization, and value parsing such as `€3.5M` or `€250K`
- `fifalyzer.cleaning` - typed NumPy column construction and invalid-row filtering
- `fifalyzer.validation` - required-column, rating-range, age, duplicate, and money checks
- `fifalyzer.aggregation` - team, position, top-player, and scouting-value summaries
- `fifalyzer.reports` - actionable recommendations plus bar/scatter visualization payloads

Supported FIFA-style aliases include `Name`/`Player`, `Club`/`Team`, `OVA`/`Overall`, `POT`/`Potential`, `Value`, `Wage`, `PAC`, `SHO`, `PAS`, `DRI`, `DEF`, and `PHY`. The implementation uses vectorized NumPy operations for validation and scoring, and the automated tests exercise datasets up to 10,000 rows.

Generated reports include:

- Data-quality status, warnings, invalid-row counts, and row totals
- KPI totals such as players analyzed, teams analyzed, average overall, average potential, and market value
- Team and position summaries for squad benchmarking
- Top players and value-opportunity shortlists
- Visualization specs for team strength and potential-versus-value charts

## ML Model

The match predictor keeps a stable `predict_match` Python contract for the API, and its outcome probabilities are produced by transparent football mathematics in `ml/math_model.py`:

- normalized feature edges are combined into a strength score
- expected home and away goals are calculated with positive exponential rates
- home/draw/away probabilities come from an independent Poisson score matrix
- predicted scorelines use the modal cell of the Dixon-Coles score matrix
- rest effects saturate at seven days; gaps over 30 days are treated as missing and contribute a neutral rest edge
- live match state adjusts expected goals by current score and elapsed time

This keeps the prediction layer inspectable and deterministic while still giving probability outputs instead of hard labels.

Historical rows can be pulled from public `football-data.co.uk` CSV files and transformed into the same feature schema:

```bash
cd data-ingestion
python sync_sources.py --source football-data-uk --seasons 2223 2324 2425 2526 --output ../data/engineered_matches.csv
```

The engineered rows include rolling form, rolling goals, venue-specific home/away goals and shot rates, time-decayed team attack/defence ratings, rest days, shot-based expected-goals proxies, head-to-head history, and market-implied probabilities when odds columns are available. Venue-specific values and team ratings are calculated from matches before the fixture date; the fixture itself and later matches are never included.

To evaluate the model on historical match rows:

```bash
python ml/evaluate.py data/engineered_matches.csv
```

Expected CSV columns:

```text
season,home_team_id,away_team_id,home_goals,away_goals,home_recent_form_score,away_recent_form_score,h2h_win_rate_home,home_avg_goals_scored,away_avg_goals_conceded,home_squad_fifa_avg,away_squad_fifa_avg,home_key_player_out,away_key_player_out,home_days_since_last_match,away_days_since_last_match,home_xg_per_game_rolling,away_xga_per_game_rolling,home_venue_goals_scored_rolling,home_venue_goals_conceded_rolling,away_venue_goals_scored_rolling,away_venue_goals_conceded_rolling,home_venue_shots_for_rolling,home_venue_shots_against_rolling,away_venue_shots_for_rolling,away_venue_shots_against_rolling
```

Optional `market_home_probability`, `market_draw_probability`, and `market_away_probability` columns enable the market-implied baseline. Evaluation uses walk-forward validation by season and reports log-loss, ranked probability score, class calibration rates, and 10-bin reliability tables for the model, climatology baseline, and market baseline when available.

An optional `ml/market_blend_params.json` artifact can move model probabilities toward available market-implied probabilities. Its scalar weight is fitted on a validation season; predictions also expose model-minus-market divergence for transparency. This is model-market divergence, not betting advice.

The optional `ml/calibration_params.json` artifact applies temperature scaling learned on a validation season. It also stores observed per-class reliability bins for `confidence_score` and an upset threshold selected by the best F1 score for actual underdog wins on that validation season. Without the artifact, the existing entropy confidence and `0.35` upset threshold remain unchanged.

## Data Honesty Rules

- Never blend FIFA ratings and real-world stats without labels.
- Show `insufficient_data` when inputs are missing or stale.
- Surface `data_freshness` and `confidence_score` with every prediction.
- Treat odds-derived value signals as model-market divergence, not betting advice.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers the Fifalyzer parsing, validation, reporting, CLI behavior, 10k-row processing path, and ML prediction contract.
