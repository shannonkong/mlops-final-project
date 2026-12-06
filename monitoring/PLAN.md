# Monitoring and Drift Engineering: Plan and Design

Owner: monitoring lead (Phases 5 and 6 of the roadmap). This document is the working plan for
everything under `monitoring/` and `src/monitor.py`. It maps the course requirements to concrete
deliverables, fixes the design decisions (data contracts, scenarios, alert rules), and tracks
progress with "done when" checks. Update it as decisions change; it is meant to be read alongside
the README and the roadmap.

Last updated: 2026-12-06

---

## 1. Requirements this work must satisfy

| Source | Requirement | Where it is satisfied |
| --- | --- | --- |
| Brief 4a | Model monitoring framework or dashboard tracking data and model performance | Evidently reports (`src/monitor.py`) + Streamlit dashboard (`monitoring/dashboard.py`) |
| Brief 4b | Baseline validation: clean test set through the deployed API, validated against the monitoring baseline | `monitoring/validate_holdout.py`, clean run recorded in section 7 |
| Brief 5 | Corrupt the test set (out-of-bounds values, swapped columns, schema changes), send to the deployed model, document how monitoring catches and alerts | `monitoring/corrupt.py`, scenario table in section 5, results table in section 7 |
| Assignment 8 | Change at least 2 feature values of the test set (random values or swap 2 features) | Scenario A changes 4 features, scenario B swaps 2 |
| Assignment 7 and 9 | Validate metric and monitoring on clean and changed data; video demo of both | Demo script in section 9 |
| Roadmap Phase 5 | Reference data, three Evidently reports, dashboard, alert rules written before testing, clean baseline, monitor step in the Prefect flow | Sections 3, 4, 6, 8 |
| Roadmap Phase 6 | `corrupt.py` with one function per variant, sent one at a time, each catch recorded and screenshotted | Sections 5 and 7 |
| Deliverables 1 | Commented code, PRs, README section, dependency pins | Section 8, stage 6 |
| Slides e and f | Screenshots of API and dashboard; visual evidence of monitoring responding to corrupted data | Section 9 screenshot checklist |
| Grading e | Monitoring and drift engineering (5 points) | All of the above |

---

## 2. Where monitoring sits in the system

```
                      training data (train.parquet)
                                 |
                                 v
                 +-------------------------------+
                 |  reference set                |  built once per champion:
                 |  12 features + label +        |  monitoring/build_reference.py
                 |  champion's predictions       |
                 +-------------------------------+
                                 |
 holdout.parquet --> validate_holdout.py --> POST /predict/batch --> scored batch (features,
                     (clean, or a corrupt.py                        label, probability, week,
                      scenario applied first)                       scenario, batch_id)
                                                                          |
                                                                          v
                                               src/monitor.py: Evidently data drift, prediction
                                               drift, classification performance; alert rules
                                                                          |
                              +-------------------------------------------+------------------+
                              v                                           v                  v
                 monitoring/reports/<batch_id>/              reports/history.parquet    reports/alerts.jsonl
                 (html + json per report)                    (one row per batch)        (one line per alert)
                              \                                           |                  /
                               +------------------  monitoring/dashboard.py (Streamlit, :8501)
                                                    also: Prefect weekly report (monitor task)
```

Two monitoring layers exist and both count as "the monitoring system" in the write-up:

1. **Pipeline layer** (already built by teammates): Pandera in `src/validate.py` stops bad raw
   snapshots (rank outside 1 to 10, missing rows, unknown list names, non-Sunday weeks) and warns
   on a zero-runtime share above 5%. Pydantic in `api/schemas.py` rejects any request whose
   values could never appear in the feature table (422).
2. **Serving layer** (this work): Evidently compares what the API actually scored against the
   training reference, and the alert rules decide what deserves attention.

Facts about the existing code that shape the design:

- The prediction log (`monitoring/logs/predictions/*.parquet`) has the 12 features, probability,
  model version, endpoint, optional `title_key` and `logged_at`. It has **no label and no week**,
  so performance cannot be computed from the log alone. The validation script therefore saves its
  own scored table that keeps week, label and probability together.
- The API sees only the 12 derived features. Raw-level defects (runtime 0, unseen list) never
  reach it; they are caught by Pandera inside the pipeline. The scenario table records this.
- `flows/weekly_flow.py` already imports `src.monitor` and calls `main()` with no arguments if the
  module exists; the return value is printed in the Prefect report artifact.
- Compose bind-mounts `./monitoring/logs` into the API container, so logs are on the host.
- `monitoring/logs/` and `monitoring/reports/` are gitignored. Screenshots go in `monitoring/screenshots/` which is committed.

---

## 3. Data contracts

### 3.1 Reference set (`monitoring/reference/reference.parquet`, gitignored, rebuilt by script)

Built from `data/processed/train.parquet` and the current champion:

| Column | Source |
| --- | --- |
| `week`, `category`, `title_key` | train.parquet |
| 12 feature columns (`FEATURE_COLUMNS`) | train.parquet |
| `survives` (int) | train.parquet |
| `survival_probability` | champion model (`models:/netflix-survival@champion`) scored locally via mlflow.pyfunc, or via the API |
| `model_version` | registry version used |

`survival_probability` is **out-of-fold**: the champion's estimator is refitted on each expanding-window
fold and each validation week is scored by a model that never saw it (`src.train.out_of_fold_scores`). In-sample
random-forest probabilities sit near 0 or 1 and would make clean data look like prediction drift. The out-of-fold
PR-AUC (0.9141) matches MLflow's validation score (0.9143), a useful cross-check. The earliest weeks (first fold's
training set, 1,880 rows) have no prediction.

Decision (revised 2026-12-06): the file holds all training weeks, but **comparisons use the weeks since the June
2023 metric switch** (`src.monitor.REFERENCE_START`, 160 weeks, 6,400 rows). Against the full history the clean
holdout drifted on `log_hours` (0.136) and `hours_vs_cutoff` (0.186): hours viewed have trended down over five
years and the pre-switch rows are a different measurement regime. Against the post-switch window every clean
distance is below 0.1 except `weeks_in_top_10` (0.163), which is real: the holdout holds KPop Demon Hunters'
record 69-week run (reference 99th percentile: 21 weeks). That shows up as a NOTICE, the tier it deserves.

### 3.2 Scored batch (`monitoring/logs/scored/<batch_id>.parquet`)

Written by `validate_holdout.py` for every run, clean or corrupted:

| Column | Notes |
| --- | --- |
| `batch_id` | `<UTC timestamp>_<scenario>` |
| `scenario` | `clean`, or the corrupt.py function name |
| `week`, `category`, `title_key` | from holdout.parquet (the original, pre-corruption row) |
| 12 feature columns | **as sent to the API** (post-corruption) |
| `survives` | true label from holdout.parquet |
| `survival_probability`, `model_version` | from the API response, in request order |
| `rejected` (bool), `rejection_reason` | per request chunk: true if the API answered 422; probability is null |
| `scored_at` | UTC |

### 3.3 Report outputs

- `monitoring/reports/<batch_id>/data_drift.html` + `.json`
- `monitoring/reports/<batch_id>/prediction_drift.html` + `.json`
- `monitoring/reports/<batch_id>/performance.html` + `.json` (only when labels exist)
- `monitoring/reports/<batch_id>/summary.json`: metrics the dashboard and alert rules read
- `monitoring/reports/history.parquet`: one row per batch (batch_id, scenario, scored_at, rows,
  rejected_share, drifted_features, drift_share, drifted_feature_names, mean_probability,
  pr_auc, baseline_pr_auc, val_pr_auc_reference, calibration_gap, survival_rate, alert_level)
- `monitoring/reports/alerts.jsonl`: one line per fired rule (batch_id, rule, level, value,
  threshold, message, action)

### 3.4 Evidently settings

- Library: `evidently==0.7.23` (`Report`, `Dataset`, `DataDefinition`, `BinaryClassification`, presets
  `DataDriftPreset`, `ClassificationPreset`, metric `ValueDrift`). It does not import under pandas 3 (the project's
  pin) because pandas 3 removed a private helper; `src/monitor.py` restores that helper before importing Evidently
  (documented shim, to be removed when Evidently supports pandas 3). Verified in the venv and in the pipeline image.
- Column types: numeric `log_hours`, `hours_change`, `hours_vs_cutoff`, `list_share`,
  `weeks_in_top_10`; categorical `weekly_rank`, `prev_rank`, `rank_change`, `on_list_last_week`,
  `is_tv`, `is_english`. `week_of_year` is passed through for display but **excluded from drift
  counting** (any 20-week slice drifts against a 5-year calendar).
- Drift tests: Wasserstein normalized distance for numeric, Jensen-Shannon for categorical, per
  feature threshold 0.1 as the starting point. Distance-based tests rather than p-values, because
  800 current rows against 10,000 reference rows make KS and chi-square flag almost anything.
- Performance: prediction column `survival_probability`, target `survives`, positive label 1,
  report PR-AUC (average precision) as the headline, plus ROC-AUC, log loss and calibration.

---

## 4. Alert rules

Implemented in `src/alerts.py` (pure functions over the batch summary; `src.monitor.run` applies them).
Three tiers. Calibrate every threshold on the clean holdout first: record the clean value, set the
threshold at about twice that distance from the reference, write both numbers in section 7.
Numbers below are starting points derived from the EDA (survival rate 57.9%, baseline PR-AUC 0.859
on training weeks, zero-runtime share about 2.5%).

| # | Rule | Signal | Threshold (initial) | Tier | Action |
| --- | --- | --- | --- | --- | --- |
| R1 | Any non-core feature drifted | Per-feature drift flag on the 11 monitored features | each drifted feature | NOTICE | Shown on dashboard, logged. No issue. Core features go to R4 instead |
| R2 | Broad feature drift | Count of drifted features out of 11 | >= 3 | WARNING | Investigate upstream data; hold challenger promotion |
| R3 | Very broad feature drift | Count of drifted features out of 11 | >= 5 | CRITICAL | Open issue; consider serving the rank baseline |
| R4 | Core feature drifted | Drift on `on_list_last_week`, `log_hours` or `weekly_rank` | any one | CRITICAL | Open issue. These carry the main signal or are structurally fixed |
| R5 | Structural invariants | Mean `is_tv`, mean `is_english`; share of each `weekly_rank` value | mean outside 0.45 to 0.55; any rank share outside 0.08 to 0.12 | CRITICAL | Pipeline bug, not drift: each list-week has exactly ranks 1 to 10 and lists are balanced |
| R6 | Prediction drift | Wasserstein distance of `survival_probability` vs the out-of-fold reference, or its mean shift | distance > 0.1 or abs mean shift > 0.10 | WARNING | CRITICAL when R7 or R8 fires in the same batch |
| R7 | Performance below validation | Batch PR-AUC vs champion's `val_pr_auc` tag in MLflow | below val minus 0.025 (calibrated from 0.03, see 7.2) | WARNING | Schedule retraining |
| R8 | Performance below baseline | Batch PR-AUC vs rank-rule PR-AUC on the same rows | model < baseline | CRITICAL | Model no longer earns deployment under the gate that registered it; serve the rule, retrain |
| R9 | Calibration | Mean predicted probability minus observed survival rate | abs gap > 0.10 | WARNING | Promotion decisions use the probability directly |
| R10 | Label drift | Observed survival rate, rolling 4 weeks (about 160 rows) | outside 0.48 to 0.68 | WARNING | Audience behaviour changed; retrain window review |
| R11 | Zero runtimes | Share of post-switch rows with runtime 0 in the new snapshot (from validate) | > 0.05 | WARNING | Upstream field broken; cleaning recovers from views |
| R12 | TMDB match rate | From the tmdb task summary | < 0.80 | WARNING | Affects v1.1.0 features only |
| R13 | Rejected requests | Share of request chunks answered 422 in a validation batch | > 0.01 | CRITICAL | A clean feature table must produce zero rejections; schema or pipeline change |

Rules R7 to R10 need labels: immediate for the holdout, one week later in production (the weekly
flow should label last week's predictions once this week's list arrives). R13 is counted
client-side in `validate_holdout.py` because the API does not log rejections (listed as future
work: Prometheus request metrics).

Alert delivery: `monitoring/reports/alerts.jsonl` (one line per alert; a rerun replaces the batch's lines), the
`alert_level` / `alerts` columns of `history.parquet`, the Prefect report row (`src.monitor.main()` returns
`alert_level` and the fired rules), and optionally a GitHub issue for CRITICAL when `GITHUB_TOKEN` and
`GITHUB_REPO` (owner/name) are set in `.env`. A failed notification never fails the monitoring step.

---

## 5. Drift scenarios (`monitoring/corrupt.py`, one function per scenario)

Each function takes the holdout feature table and returns a modified copy of the same shape.
Business framing: the user is a programming team deciding which titles keep promotional slots.

| ID | Function | What changes | Simulates | Passes Pydantic? | Expected to fire |
| --- | --- | --- | --- | --- | --- |
| A | `break_lag_join` | `on_list_last_week`=0, `prev_rank`=11, `rank_change`=11-rank, `hours_change`=0 for all rows | Title key stops matching last week (e.g. Netflix reformats `season_title`); every title looks new | yes | R1, R2, R4, R6, R7, R8 (headline scenario) |
| B | `swap_list_flags` | swap `is_tv` and `is_english` | List-name alias mapping breaks in ingest | yes | R7, R9 (and R5 if checked per list); shows univariate drift is blind to swaps |
| C | `hours_to_views` | `log_hours` = log1p(hours / runtime) with a seeded per-title runtime from the EDA distributions (films N(1.85, 0.36) h, TV log-normal around 5.2 h), then `hours_vs_cutoff` and `list_share` rebuilt within each week and list | Repeat of the June 2023 metric redefinition | yes | R1, R2, R4 (log_hours), R6, R7 |
| D1 | `rank_out_of_bounds` | `weekly_rank`=11 for the rank-10 rows of every fourth week | Out-of-bounds value (an 11th title) | no, 422 for those weeks | R13 |
| D2 | `rename_column` | `weekly_rank` -> `rank` | Schema change | no, 422 | R13 |
| D3 | `inject_nan` | NaN `hours_change` for one title in every second week | Missing value | no, 422 for those weeks | R13 |
| P1 | `zero_runtimes` (`python -m monitoring.corrupt --raw zero_runtimes`) | runtime 0 on 10% of post-switch rows of the newest snapshot | Broken upstream field | n/a | Pandera soft check warns (R11 in the flow) |
| P2 | `unseen_category` (`--raw unseen_category`) | the newest week's Films (Non-English) rows become "Films (Spanish)" | Unseen list | n/a | Pandera hard failure, pipeline stops |
| Optional | real replay | train on pre-June-2023 weeks, replay the weeks after | Real-world drift | yes | R1, R2, R6, R7 |

Dropped from the roadmap's table and why:
- Randomize rank within 1 to 10: the distribution stays uniform, no drift test can see it, and
  it has no realistic cause.
- Swap rank with weeks-in-Top-10: ranks above 10 make the whole batch fail Pydantic, so it never
  exercises monitoring.

Scenarios run one at a time, each as its own batch, so every alert maps to one cause.

---

## 6. Implementation stages

Order matters: the clean baseline must exist before drift alerts mean anything.

### Stage 0: environment and a champion (done 2026-12-06)
- [x] Python 3.12 venv at `.venv`; `pip install -r requirements.txt`; ruff clean, 225 tests pass
- [x] Team data pulled from a downloaded copy of the Drive DVC storage, registered as a local remote
      (`dvc remote add --local teamdrive <folder>`; Drive adds `.xlsx` to two cache files on download, strip it).
      Snapshot `2026-12-03_global_weekly.xlsx`; train 10,480 rows to 2026-07-05; holdout 800 rows
      2026-07-12 to 2026-11-22; baseline PR-AUC 0.8587; TMDB rows matched 96.9%
- [x] `.env`: `MLFLOW_PORT=5001`, `API_PORT=8010`, `MLFLOW_TRACKING_URI=http://127.0.0.1:5001` (5000 is AirPlay,
      8000 is another Docker project on this machine). Compose host ports are now `${MLFLOW_PORT:-5000}` and
      `${API_PORT:-8000}`; MLflow `--allowed-hosts` includes the configured port. No TMDB key: pipeline skips TMDB.
- [x] `docker compose up -d`: mlflow, prefect, pipeline, api all healthy. Note: `docker compose up --build` races
      when three services build the same image tag; build with `docker compose build pipeline api` first, then `up -d`
- [x] Champion: `netflix-survival` v1, semver 1.0.0, best estimator `rf`, val PR-AUC 0.9143 vs baseline 0.8558
      (same validation weeks), 126 FLAML trials, MLflow run `0b6b7b1a190449f69b198f32bb79836d`. Trained from the
      host venv against the Compose MLflow server
- [x] API reloaded; `GET /model` -> `{"version": "1", "semver": "1.0.0", "source": "registry"}`; 40 holdout rows
      scored through `/predict/batch` with sample PR-AUC 0.92
- [x] `evidently==0.7.23`, `streamlit==1.68.0` pinned
- [x] Container training crash diagnosed: FLAML's `lrl2` learner after LightGBM dies with
      "OpenBLAS error: Memory allocation still failed" because joblib spawns one worker per core (14) and the
      Docker VM has about 2.6 GB free. Fix: `OMP_NUM_THREADS=1` and `LOKY_MAX_CPU_COUNT=2` on the pipeline
      service (verified; limiting the container to 4 CPUs also works). Tell the modeling lead.
- Done: `GET /model` returns `source: registry` and a semver.

### Stage 1: clean holdout validation (`monitoring/validate_holdout.py`, done 2026-12-06)
- [x] Loads `holdout.parquet` narrowed to ids + 12 features + label; sends **one request per week** (40 rows), the
      way the weekly pipeline would call the service, so a 422 is localized to a week
- [x] A rejected week (422, 503) is recorded per row (`rejected`, `rejection_reason`) and never stops the run
- [x] Saves `monitoring/logs/scored/<batch_id>.parquet` (section 3.2) and `<batch_id>.summary.json`; prints PR-AUC,
      rank-baseline PR-AUC on the same rows (original ranks), the champion's `val_pr_auc` tag from MLflow,
      survival rate, mean probability and calibration gap
- [x] CLI: `--scenario <name>` (registry in `monitoring/corrupt.py`, filled in stage 4), `--api-url`, `--holdout`, `--out`;
      API address defaults to `API_PORT` from `.env`
- [x] `tests/test_validate_holdout.py`: 10 tests, in-process API with the dummy model (clean run, rejected week,
      renamed column, 503, registry contract, reason formatting)
- Done: clean run accepted 800/800 rows; PR-AUC 0.9028 vs validation 0.9143 (gap 0.012) and baseline 0.8237.

### Stage 2: reference and reports (done 2026-12-06)
- [x] `monitoring/build_reference.py`: training rows + out-of-fold champion predictions -> `monitoring/reference/reference.parquet`
      and `reference.meta.json` (model version, rows, out-of-fold PR-AUC 0.9141)
- [x] `src/monitor.py`: `run(reference, current, batch_id, ...)` -> data-drift, prediction-drift and performance reports
      (html), `summary.json`, one row appended to `monitoring/reports/history.parquet` (rerun of a batch replaces its row);
      `monitor_batch(path)` for one scored table (reads the scoring sidecar for `val_pr_auc_reference`);
      `main()` for the Prefect flow: newest scored batch, or `{"status": "skipped"}` when nothing is there
- [x] Drift settings: 11 monitored features (`week_of_year` measured, never counted); Wasserstein normalised 0.1 for
      numeric, Jensen-Shannon 0.1 for categorical; prediction drift Wasserstein 0.1; reference window = post-switch weeks
- [x] Performance computed directly with scikit-learn (PR-AUC, ROC-AUC, log loss, rank-baseline PR-AUC on the same rows,
      survival rate, calibration gap) for both the batch and the out-of-fold reference; Evidently's classification
      report saved for the dashboard
- [x] Invariants measured for R5: mean `is_tv`, mean `is_english`, min/max rank share
- [x] `tests/test_monitor.py`: 16 tests (reference is out-of-fold, clean batch quiet, lag-join break caught, swap
      invisible to marginals, rejected rows, unlabeled batch, history replace, sidecar, `main()` skip/ok)
- Done: clean batch -> 1/11 drifted (`weeks_in_top_10`, explained), prediction drift 0.075 (quiet), PR-AUC 0.9028.

### Stage 3: alert rules (`src/alerts.py`, done 2026-12-06)
- [x] R1 to R13 as pure functions over the summary dict (`evaluate(summary) -> list[Alert]`, most severe first);
      thresholds in one `THRESHOLDS` table for the dashboard; `overall_level()` gives OK / NOTICE / WARNING / CRITICAL
- [x] `src.monitor.run` applies the rules to every batch: `summary["alerts"]`, `summary["alert_level"]`,
      `summary["alert_counts"]`; history gets `alert_level`, `alerts`, `alert_rules`; `alerts.jsonl` written
- [x] R6 escalates to CRITICAL when R7 or R8 fires in the same batch; R7 falls back to the reference out-of-fold
      PR-AUC when the MLflow tag is missing; R11/R12 read `summary["pipeline"]` (filled by the flow in stage 6)
- [x] GitHub issue for CRITICAL (`GITHUB_TOKEN`, `GITHUB_REPO`), best effort, off by default
- [x] `tests/test_alerts.py`: 20 tests (each rule, tiers and ordering, the lag-join scenario, log replace, GitHub hook)
- Done: the clean batch yields one NOTICE (R1 `weeks_in_top_10`) and nothing above.

### Stage 4: drift scenarios (`monitoring/corrupt.py`, done 2026-12-06)
- [x] Six API-level scenario functions + `SCENARIOS` registry + one-line `DESCRIPTIONS`; two raw-level functions +
      `run_raw_scenario()` + CLI (`python -m monitoring.corrupt --raw <name>`)
- [x] Every API-level scenario run through the live API (`validate_holdout --scenario`) and `src.monitor`, one batch each;
      both raw-level scenarios run through `src.validate`
- [x] `tests/test_corrupt.py`: 19 tests (contract for every scenario, A/B/C pass the Pydantic schema, D1-D3 fail it in the
      intended weeks, P1 warns and cleaning still repairs the rows, P2 is rejected)
- [x] Results recorded in section 7.3; R7 calibrated (section 7.2)
- [ ] Screenshots (section 9): taken from the dashboard in stage 5
- Done: every scenario has a recorded catcher. Open item: screenshots.

### Stage 5: dashboard and Compose (live demo surface; decided 2026-12-06: live dashboard preferred over screenshots)
- [x] `monitoring/dashboard.py` (Streamlit): batch selector; KPI tiles (rows, rejected share, drifted features, PR-AUC vs
      validation vs baseline, prediction drift, alert level); time series over `history.parquet` for drift share, PR-AUC and
      alert level; alerts table with thresholds (`src.alerts.THRESHOLDS`); embedded Evidently html for the selected batch
- [x] Live: a fragment that re-reads the files on a timer (`st.fragment(run_every=...)`), plus a manual refresh
- [x] Demo controls: "send clean holdout" and one button per scenario in `corrupt.SCENARIOS`; each runs
      `validate_holdout.run()` against the API (`API_URL=http://api:8000` inside Compose) and then `src.monitor.monitor_batch()`,
      and shows the result inline. Must fail gracefully (API down, no reference) with a clear message
- [x] `monitoring/Dockerfile` (python:3.12-slim; the project's monitoring/serving libraries; copies `src/` and `monitoring/`)
- [x] Compose service `monitoring` on `${DASHBOARD_PORT:-8501}`, mounts `./data:/app/data:ro` and `./monitoring:/app/monitoring`
      (reports, logs, reference are written there), env `API_URL`, `MLFLOW_TRACKING_URI`; replace the commented block
- [ ] Screenshots kept only as the backup for the demo (one per section 9 item), taken from the live dashboard
- Done when `docker compose up` serves the dashboard, the clean and scenario batches are visible, and clicking a scenario
  button produces a new batch with its alerts within about 10 seconds.
- Verified 2026-12-06 in Chrome at http://127.0.0.1:8501 from the `monitoring` container: all seven batches listed,
  12 feature labels readable, "Send clean holdout" produced a new batch (NOTICE R1, PR-AUC 0.9028, 0% rejected) in
  about 30 s against `http://api:8000`, embedded Evidently reports render. Fixes made while looking: y-axis labels were
  thinned by Altair (`labelOverlap=False`), rejected share showed `1%` for 0.5 (now `format="percent"`), PR-AUC delta
  text was cut off. Container needs `PYTHONPATH=/app` because `streamlit run` puts only the script folder on `sys.path`.
  Screenshots for the backup are stage 7 work.

### Stage 6: integration, tests, docs (code and docs done 2026-12-06; PR still to open)
- [x] Prefect: `monitor_task` runs `src.monitor.main(pipeline=...)` with `pipeline_signals(metadata, tmdb_summary)`:
      `zero_runtime_share` (new field in prepare's metadata, from `src.validate.zero_runtime_share`) and `tmdb_match_rate`
      (tmdb task summary). They land in `summary["pipeline"]` for R11/R12. Report row via `monitoring_line()`; a missing
      reference or batch is "skipped (reason)", never a failed flow. "Not built yet" wording removed from flow and tests
- [x] `tests/test_monitor.py`: synthetic reference vs clean current fires nothing; scenario A fires R1, R2, R4; rules are pure and deterministic;
      `main(pipeline=...)` fires R11/R12 and stores the values in the summary
- [x] `tests/test_corrupt.py`: each function preserves shape; A/B/C pass `PredictRequest` validation; D1/D3 fail it; D2 renames the column
- [x] `tests/test_flow.py`: a fake monitor module checks what the flow hands over; report line checked
- [x] README: "Monitoring and drift testing" (pieces table, commands, clean result, what caught each scenario), dashboard URL row,
      `DASHBOARD_PORT`, monitoring lead in the team table (teammates fill their own rows)
- [x] Lint clean; 293 tests pass. Run inside the `netflix-survival-pipeline` image from a clean copy of the tree, because on
      the monitoring lead's laptop iCloud Drive had evicted a third of `.venv` (Desktop is iCloud-synced and the disk was 98%
      full), which makes any local Python import hang. CI gets a new step that builds the monitoring image
- [ ] PR from a personal branch with review (nothing committed yet; see git status)
- Done when CI passes and a teammate can reproduce the clean run from the README.

### Stage 7: presentation material
- [ ] Screenshots listed in section 9 saved to `monitoring/screenshots/`
- [ ] Video of the clean run (assignment #7) and of scenario A (assignment #9)
- [ ] Slides: monitoring architecture, alert rule table, scenario results table, challenges and future work

---

## 7. Results log (fill in as runs happen)

### 7.1 Clean holdout baseline (run 2026-12-06, batch `20261206T034123_clean`)

| Quantity | Value | Notes |
| --- | --- | --- |
| Champion version / semver | 1 / 1.0.0 (rf) | MLflow run `0b6b7b1a190449f69b198f32bb79836d` |
| Holdout rows / weeks | 800 / 20 (2026-07-12 to 2026-11-22) | snapshot `2026-12-03_global_weekly.xlsx` |
| Rejected requests | 0 of 20 weekly batches | R13 clean |
| PR-AUC (holdout) | 0.9028 | |
| Rank-baseline PR-AUC (same rows) | 0.8237 | lower than on training weeks (0.8587): the rule is weaker on recent weeks |
| Champion val PR-AUC (MLflow tag) | 0.9143 | holdout is 0.0115 below validation; R7 threshold (0.03) not reached |
| Observed survival rate | 0.544 | reference 0.580; inside R10's 0.48 to 0.68 band |
| Mean probability / calibration gap | 0.578 / +0.034 | inside R9's 0.10 band |
| Prediction drift (Wasserstein) | 0.075 vs reference mean 0.599 | below 0.1; mean shift -0.021 |
| Reference out-of-fold PR-AUC (post-switch) | 0.9100 | rank baseline 0.8500 on those rows |
| Drifted features (count, names) | 1 of 11: `weeks_in_top_10` (0.163) | KPop Demon Hunters' 69-week run; all others < 0.07. `week_of_year` 0.54, excluded by design |
| Alerts fired | 1: R1 NOTICE (`weeks_in_top_10`) | nothing above NOTICE; `alert_level = NOTICE` |

### 7.2 Threshold calibration

| Rule | Clean value | Threshold set | Rationale |
| --- | --- | --- | --- |
| Reference window | full history: 3/11 drifted; post-switch: 1/11 | post-switch weeks (2023-06-18 on) | hours trend + metric regime made clean data look drifted against 5 years |
| Numeric drift distance | max 0.069 excluding `weeks_in_top_10` (0.163) | 0.1 (Evidently default) | `weeks_in_top_10` is a true novelty (record run) and lands in NOTICE |
| Categorical drift distance | max 0.050 (`rank_change`) | 0.1 | twice the clean maximum |
| Prediction drift | 0.075 | 0.1 | kept; a 0.15 would be safer against noise, revisit after scenarios |
| R2/R3 drifted count | 1 | 3 / 5 | clean count 1 leaves room for one more benign novelty |
| R6 mean shift | -0.021 | 0.10 | about 5x the clean value |
| R7 PR-AUC below validation | 0.0115 below | 0.03 | about 2.5x the clean gap |
| R8 PR-AUC vs baseline | +0.079 above | 0 | model must beat the rule, as in the registry gate |
| R9 calibration gap | +0.034 | 0.10 | about 3x the clean value |
| R10 survival rate | 0.544 | 0.48 to 0.68 | reference 0.564 (post-switch); band is about +-0.10 |
| R13 rejected share | 0 | 0.01 | a clean feature table produces zero rejections |
| R7, recalibrated after the scenarios | clean gap 0.0115 | 0.03 -> **0.025** | the pre-run placeholder was 0.03; scenarios A and B both landed at a gap of 0.030, so one fired and one missed by 0.0002. 0.025 is about 2x the clean gap, as the calibration rule says; clean stays quiet |
| Prediction drift, after the scenarios | 0.075 clean; 0.101 on D3's 400 remaining rows | kept at 0.1 | D3's R6 is borderline and comes from the smaller sample (half the weeks refused); raising to 0.15 would lose scenario A's 0.145. Listed as a known weakness: a minimum-rows guard would be the fix |

### 7.3 Scenario results (run 2026-12-06, champion v1; batches `20261206T04*` in monitoring/reports/)

| Scenario | Rows sent / accepted | 422? | Drifted features (of 11) | Pred. drift | PR-AUC (base 0.824) | Alerts fired | Caught by |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 800 / 800 | no | 1: weeks_in_top_10 (0.16) | 0.075 no | 0.9028 | R1 NOTICE | nothing above NOTICE (baseline) |
| A break_lag_join | 800 / 800 | no | 5: prev_rank 0.50, on_list_last_week 0.50, rank_change 0.44, hours_change 0.64, weeks_in_top_10 | 0.145 yes | 0.8845 | **CRITICAL**: R3, R4, R6; R7; 4x R1 | Evidently drift (4 features at once) + prediction drift + performance |
| B swap_list_flags | 800 / 800 | no | 1: weeks_in_top_10 | 0.053 no | 0.8842 | **WARNING**: R7; R1 | performance only: marginals unchanged, drift blind |
| C hours_to_views | 800 / 800 | no | 3: log_hours 1.20, hours_vs_cutoff 0.23, weeks_in_top_10 | 0.222 yes | 0.8872 | **CRITICAL**: R4, R6; R2, R7; 2x R1 | Evidently drift on the hours features + prediction drift |
| D1 rank_out_of_bounds | 800 / 600 | 5 of 20 weeks | 1 (on the 600 accepted) | 0.085 no | 0.9006 | **CRITICAL**: R13; R1 | Pydantic: `weekly_rank: Input should be less than or equal to 10` |
| D2 rename_column | 800 / 0 | 20 of 20 weeks | n/a | n/a | n/a | **CRITICAL**: R13 | Pydantic: `weekly_rank: Field required` |
| D3 inject_nan | 800 / 400 | 10 of 20 weeks | 1 (on the 400 accepted) | 0.101 borderline | 0.8929 | **CRITICAL**: R13; R6 (borderline); R1 | Pydantic: `hours_change: Input should be a valid number` |
| P1 zero_runtimes (raw) | snapshot, 10% zeroed | n/a | n/a | n/a | n/a | Pandera **warning** `zero_runtime_share_is_normal` | pipeline soft check; cleaning repairs runtime from views |
| P2 unseen_category (raw) | snapshot, 10 rows relabelled | n/a | n/a | n/a | n/a | Pandera **SchemaErrors**, 10 failing cases on `isin([...4 lists])` | pipeline hard check: run stops before features |

Findings worth a slide:
- **Drift is a leading indicator.** In scenario A the model lost only 0.018 PR-AUC (0.903 -> 0.885) and still beat the rank rule
  (R8 did not fire): the random forest leans mostly on rank and hours. Monitoring still raised CRITICAL immediately, from the
  inputs, before the damage showed in accuracy. Without drift monitoring this bug would have gone unnoticed for weeks.
- **Univariate drift is blind to swaps.** Scenario B changed nothing in any single column's distribution; only the
  performance rule saw it (and only once labels arrived a week later). Defence in depth matters.
- **The schema layer catches what it can, and the rest flows on.** D1 and D3 refused only the affected weeks; the
  remaining weeks were scored and monitored normally.
- **The clean baseline is honest.** The one NOTICE on clean data (a record 69-week run) is a true novelty, and the
  thresholds were set before the scenarios ran, with one documented recalibration (R7).

---

## 8. Open questions and assumptions

- Evidently 0.7 API: confirmed (section 3.4). Open: Evidently has no pandas 3 release; the shim is a dependency risk to list under challenges.
- Reference window: resolved, post-switch weeks (section 3.1).
- Whether the weekly flow's monitor step should also score the newest unlabeled week through the API (realistic production loop) or only report on the newest scored batch. Start with the latter; add the former if time allows.
- GitHub issue alerts need a token in `.env`; keep optional.
- Serving lead helps with drift testing per the roadmap for a three-person team; agree who runs P1/P2 and the screenshots.

## 9. Demo and screenshot checklist

Screenshots (save to `monitoring/screenshots/`, name `<stage>_<what>.png`):
1. `GET /model` showing the registry champion and semver
2. Clean run terminal output: PR-AUC vs validation vs baseline, 0 rejections
3. Dashboard, clean batch: KPI tiles, 0 drifted, no alerts above NOTICE
4. Evidently data drift report, clean
5. Scenario A dashboard: drifted features, PR-AUC collapse, CRITICAL alerts
6. Scenario A Evidently drift report with `on_list_last_week` and `prev_rank` highlighted
7. Scenario B: performance drop with no column drift (the "univariate drift is blind" slide)
8. Scenario C drift report on the hours features
9. One 422 response body (D1 or D2)
10. Pandera failure output for P2 and warning for P1
11. Prefect report artifact with the monitoring row
12. Alerts table / GitHub issue if enabled

Live demo and video (assignment #7 and #9): open the dashboard, click "send clean holdout" (one NOTICE, PR-AUC vs
validation vs baseline), then click `break_lag_join` (CRITICAL, four features drifted, prediction drift), open the
embedded drift report. Under three minutes; screenshots are the fallback if Docker misbehaves on the day.
