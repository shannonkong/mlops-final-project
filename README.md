# Netflix Top 10 Survival — MLOps Pipeline

Predicting whether a title in this week's Netflix global Top 10 will still be in the Top 10 next week, built as a fully automated, reproducible MLOps pipeline: data ingestion and versioning, automated training with experiment tracking, a containerized prediction API, and drift monitoring.

> **Status:** work in progress. Sections marked _TODO_ are filled in as each phase is completed.

---

## Problem statement

Each week, Netflix publishes its global Top 10 lists, but a title's current rank says little about whether its audience will last. For every title in this week's Top 10, we predict the probability that it remains in the Top 10 next week. A streaming programming team could use these predictions to decide which titles keep premium promotional slots.

- **Target:** `1` if the title appears on the same Top 10 list the following week, else `0`
- **Metric:** PR-AUC, compared against a rank-based baseline (titles ranked 1–5 survive)
- **Data:** [Netflix Top 10](https://www.netflix.com/tudum/top10) weekly lists (June 2021 onward), optionally enriched with metadata from the [TMDB API](https://developer.themoviedb.org/)

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Architecture

_TODO: add the architecture diagram image here._

| Stage | Tool |
| --- | --- |
| Ingestion and validation | Python, Pandera |
| Data versioning | DVC |
| Orchestration | Prefect (weekly flow) |
| AutoML and experiment tracking | FLAML, MLflow |
| Model registry | MLflow Model Registry (semantic versions, `champion` / `challenger` aliases) |
| Serving | FastAPI in Docker |
| Monitoring and drift detection | Evidently |
| CI | GitHub Actions (ruff, pytest, Docker build) |

## Repository structure

```
.
├── api/             # FastAPI prediction service and Dockerfile
├── data/            # Raw and processed data (tracked by DVC, not Git)
├── flows/           # Prefect flow that runs the weekly pipeline
├── monitoring/      # Evidently reports, dashboard, drift simulation (corrupt.py)
├── notebooks/       # EDA and experiments
├── src/             # Ingestion, validation, feature building, training code
├── tests/           # Unit, leakage, and API tests
├── .github/         # GitHub Actions workflows
├── requirements.txt
└── README.md
```

## Getting started

### Prerequisites

- Python 3.12
- Git
- Docker (Docker Desktop, or Colima on a Mac)
- Access to the team's DVC remote (ask a teammate for credentials)

### 1. Clone and set up the environment

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --upgrade pyopenssl "cryptography<51"   # works around a DVC Google Drive bug
```

Check that the prompt starts with `(.venv)`. If `pytest` or `dvc` later run from the wrong
environment, run `rehash` (zsh) or open a new terminal.

### 2. Get the data

Set the team's Google Drive credentials first (ask a teammate for the two values; they are
local-only, so never commit them):

```bash
dvc remote modify gdrive --local gdrive_client_id "<client id>"
dvc remote modify gdrive --local gdrive_client_secret "<client secret>"
dvc pull          # a browser opens once for Google sign-in
```

### 3. Set environment variables

Create a `.env` file in the project root (it is ignored by Git, so never commit it):

```
TMDB_API_KEY=your_key_here
MLFLOW_TRACKING_URI=http://127.0.0.1:5000   # 127.0.0.1, not localhost: see "Troubleshooting on a Mac"
# Optional: keep the TMDB response cache outside OneDrive/Dropbox
# TMDB_CACHE_DIR=C:/tmdb_cache
```

Without a TMDB key the pipeline still runs: it skips the TMDB lookup and uses the existing titles table.

### 4. Start the services

With Docker running (Docker Desktop, or `colima start` on a Mac; the first build takes a few minutes):

```bash
docker compose up --build        # add -d to run in the background
```

A new MLflow server starts empty. A model appears in its registry once the weekly flow, or
`python -m src.train`, registers one that beats the baseline (it gets the alias `champion`).
The `api` service starts without a model and answers `503` until a champion exists. After training,
tell it to load the newest champion:

```bash
curl -X POST http://127.0.0.1:8000/model/reload                 # or: docker compose restart api
```

To try the API without a trained model, serve the rank baseline instead:
`MODEL_SOURCE=dummy docker compose up --build`.

| Service | URL |
| --- | --- |
| MLflow UI | http://localhost:5000 |
| Prefect UI | http://localhost:4200 |
| Prediction API docs | http://localhost:8000/docs |
| Monitoring dashboard | _TODO_ |

The `pipeline` container serves the weekly flow on its schedule (Tuesdays 12:00 Chicago time). The containers read and write the `./data` folder on your machine, so DVC keeps working from your normal terminal.

Stop everything with `docker compose down`. Don't add `-v`: that deletes the MLflow and Prefect data, including registered models.

### Troubleshooting on a Mac

- **MLflow answers `403` with an empty reply.** macOS AirPlay Receiver listens on port 5000 and answers
  instead of MLflow (`curl -i http://127.0.0.1:5000/health` shows `Server: AirTunes`). Turn it off in
  System Settings, General, AirDrop & Handoff, AirPlay Receiver, then run `docker compose down` and
  `docker compose up -d`. Use `127.0.0.1` rather than `localhost` in URLs and in `.env`.
- **`pytest` or `src.train` fails with `libomp.dylib` / XGBoost errors.** Run `brew install libomp`.

## Running the pipeline

The Prefect flow in `flows/weekly_flow.py` runs every step in order:

1. **ingest**: download this week's Netflix Top 10 snapshot to `data/raw/` (one per day; reruns reuse it)
2. **tmdb**: look up new titles on TMDB → `data/external/tmdb_titles.parquet`
3. **prepare**: Pandera validation → clean → features → time split → rank baseline → `data/processed/`
4. **dvc**: `dvc add` + `dvc push` the new data versions
5. **train**: FLAML AutoML with MLflow tracking; the model is registered only if it beats the baseline's PR-AUC on the same validation weeks
6. **monitor**: drift report (_TODO: once `src/monitor.py` exists_)
7. **report**: a run summary in the Prefect UI (**Artifacts** tab)

### With Docker

In the Prefect UI (http://localhost:4200), go to **Deployments → netflix-top10-weekly / weekly → Run**, or:

```bash
docker compose exec pipeline python -m flows.weekly_flow --no-dvc
```

### Without Docker

Open three terminals in the repo root, each with the environment activated:

| Terminal | Command |
| --- | --- |
| 1 | `mlflow server --port 5000` |
| 2 | `prefect server start` |
| 3 | `prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api` (once), then `python -m flows.weekly_flow --no-dvc` |

Options:

```bash
python -m flows.weekly_flow                     # with dvc add + dvc push
python -m flows.weekly_flow --time-budget 300   # longer model search (default 60 seconds)
python -m flows.weekly_flow --no-tmdb           # v1.0.0 features only
python -m flows.weekly_flow --serve             # register the weekly schedule and wait for runs
```

### Running one step at a time

```bash
python -m src.ingest       # download this week's snapshot
python -m src.tmdb         # look up new titles on TMDB
python -m src.prepare      # validate, clean, build features, split, baseline
python -m src.train        # FLAML search + MLflow + registry gate
```

### Versioning the data after a run

```bash
dvc add data/raw data/external/tmdb_titles.parquet data/processed
dvc push
```

Then commit the updated `.dvc` pointer files in a pull request, so the code and the data version it used stay together.

## Using the API

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Survival probability for one title |
| `POST /predict/batch` | Survival probabilities for many titles |
| `GET /health` | Service health check |
| `GET /model` | Which model version is serving |
| `POST /model/reload` | Load the current `champion` again (after a promotion) |

A request holds the 12 features of one title-week, built exactly as in `src/features.py`
(`FEATURE_COLUMNS`). `title_key` is optional. Interactive docs: http://localhost:8000/docs

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "title_key": "Films (English) | Animals | N/A",
  "weekly_rank": 1, "prev_rank": 3, "rank_change": 2, "on_list_last_week": 1,
  "log_hours": 17.83, "hours_change": 0.85, "hours_vs_cutoff": 2.29, "list_share": 0.44,
  "weeks_in_top_10": 2, "week_of_year": 42, "is_tv": 0, "is_english": 1
}'
```

```json
{"title_key": "Films (English) | Animals | N/A", "survival_probability": 0.93, "model_version": "1"}
```

(The numbers above are an example.) Anything outside the feature limits, a missing or misspelled
field, or a wrong type gets a `422` and never reaches the model. If no model is loaded the API
answers `503`.

Every prediction is saved as a parquet file, one file per request, with 17 columns: `logged_at`
(UTC time), the 12 features, `title_key` (blank if not sent), `survival_probability`,
`model_version` and `endpoint`. Rejected requests (422) and requests that find no model (503)
are not logged.

- **Under Docker Compose** the files are in the `prediction-logs` volume, at `/app/logs/predictions`
  inside the `api` container. A monitoring container can mount that volume (`prediction-logs:/app/logs:ro`).
  To read them from your own computer, copy them out first:

  ```bash
  mkdir -p monitoring/logs
  docker compose cp api:/app/logs/predictions monitoring/logs/predictions_copy
  ```

  then `pandas.read_parquet("monitoring/logs/predictions_copy")` reads them all as one table.
- **Running the API without Docker** (`uvicorn api.main:app`) writes to `monitoring/logs/predictions/`.

## Monitoring and drift testing

_TODO: describe the clean baseline validation, the drift scenarios in `monitoring/corrupt.py`, and what caught each one._

## Running tests

```bash
pytest
ruff check .
```

## Contributing

- Each team member works on their own branch.
- All changes reach `main` through a pull request with at least one approving review.
- CI (lint, tests, Docker build) must pass before merging.

## Team

| Name | Role |
| --- | --- |
| _TODO_ | Data lead |
| _TODO_ | Modeling lead |
| _TODO_ | Serving lead |
| _TODO_ | Monitoring lead |
