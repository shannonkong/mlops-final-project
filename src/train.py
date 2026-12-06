"""Phase 3: train with FLAML AutoML, track everything in MLflow, register only if we beat the baseline.

Steps, in order:
    1. load        data/processed/train.parquet + metadata.json (written by prepare.py)
    2. search      FLAML AutoML over LightGBM / L2 logistic regression / random forest, scored by
                   PR-AUC ("ap") with time-ordered cross-validation; every trial becomes an MLflow
                   child run (rebuilt from FLAML's trial log after the search)
    3. baseline    the rank rule scored on exactly the same validation weeks as the model
    4. package     best estimator wrapped in one sklearn Pipeline (select FEATURE_COLUMNS -> model),
                   logged with a signature and an input example
    5. gate        register the model only if its validation PR-AUC beats the baseline's;
                   first version gets alias "champion" and semver tag 1.0.0, later ones "challenger"

The 20-week holdout (holdout.parquet) is never read here: it belongs to Phase 5.

Feature sets:
    v1.0       FEATURE_COLUMNS (12 Netflix-only features): the default, and what the API serves
    v1.1-tmdb  FEATURE_COLUMNS + TMDB_FEATURE_COLUMNS (from prepare.py with the TMDB titles table)
Both are logged to the same experiment with a ``feature_set`` param and tag, so the two can be
compared side by side in the MLflow UI. A v1.1-tmdb model is never made ``champion``: the API only
accepts the 12 v1.0 features, so at most it is registered as ``challenger``.

Usage (from the repo root, with the MLflow server running):
    python -m src.train                    # 60-second search, registers if it wins
    python -m src.train --time-budget 600  # longer search for the final model
    python -m src.train --no-register      # experiment only, never touches the registry
    python -m src.train --with-tmdb --no-register   # v1.1-tmdb experiment

The Prefect flow calls ``main()`` with no arguments.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import skops.io as sio
from dotenv import load_dotenv
from flaml import AutoML
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.baseline import rank_score
from src.features import FEATURE_COLUMNS, LABEL, TMDB_FEATURE_COLUMNS
from src.ingest import REPO_ROOT
from src.validate import METRIC_SWITCH

logger = logging.getLogger(__name__)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"  # overridden by MLFLOW_TRACKING_URI in .env
EXPERIMENT_NAME = "netflix-survival"
MODEL_NAME = "netflix-survival"
ESTIMATORS = ["lgbm", "lrl2", "rf"]
TIME_BUDGET = 60  # seconds; raise it for the final model
N_SPLITS = 5
SEED = 42

FEATURE_SET_V1 = "v1.0"
FEATURE_SET_TMDB = "v1.1-tmdb"
TMDB_COLUMNS = FEATURE_COLUMNS + TMDB_FEATURE_COLUMNS


def feature_set_name(columns: list[str]) -> str:
    if columns == FEATURE_COLUMNS:
        return FEATURE_SET_V1
    if columns == TMDB_COLUMNS:
        return FEATURE_SET_TMDB
    return "custom"


# --------------------------------------------------------------------------------------------
# Time-ordered cross-validation
# --------------------------------------------------------------------------------------------
class WeekTimeSeriesSplit:
    """Expanding-window CV whose folds are whole weeks.

    FLAML's ``split_type="time"`` uses sklearn's ``TimeSeriesSplit`` on *rows*, so a fold boundary
    can cut through a week (some of that week's titles in training, the rest in validation).
    This splitter runs ``TimeSeriesSplit`` on the list of distinct weeks instead, then maps the
    weeks back to rows: each fold trains on all earlier weeks and validates on the next block.

    FLAML accepts any object with ``split`` and ``get_n_splits``. ``shuffle = False`` tells FLAML
    not to reorder the training rows.
    """

    shuffle = False

    def __init__(self, weeks: pd.Series, n_splits: int = N_SPLITS):
        self.weeks = pd.Series(weeks).reset_index(drop=True)
        if not self.weeks.is_monotonic_increasing:
            raise ValueError("Rows must be sorted by week for a time-ordered split")
        self.n_splits = n_splits

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        if X is not None and len(X) != len(self.weeks):
            raise ValueError(f"Splitter built for {len(self.weeks)} rows, got {len(X)}")
        unique_weeks = np.sort(self.weeks.unique())
        for train_w, val_w in TimeSeriesSplit(n_splits=self.n_splits).split(unique_weeks):
            train_idx = np.flatnonzero(self.weeks.isin(unique_weeks[train_w]).to_numpy())
            val_idx = np.flatnonzero(self.weeks.isin(unique_weeks[val_w]).to_numpy())
            yield train_idx, val_idx


# --------------------------------------------------------------------------------------------
# Baseline and model scores on the validation folds
# --------------------------------------------------------------------------------------------
def baseline_cv_score(df: pd.DataFrame, splitter: WeekTimeSeriesSplit) -> float:
    """Rank-rule PR-AUC averaged over the same validation folds FLAML used.

    FLAML's ``best_loss`` is the mean of (1 - AP) over folds, so the baseline is averaged the same
    way. Comparing against ``metadata["baseline_train"]`` (all training weeks) would not be fair:
    the earliest weeks are never validation weeks for the model.
    """
    scores = [
        average_precision_score(df[LABEL].iloc[val].astype(int), rank_score(df.iloc[val]))
        for _, val in splitter.split(df)
    ]
    return float(np.mean(scores))


def out_of_fold_scores(
    estimator, df: pd.DataFrame, splitter: WeekTimeSeriesSplit, columns: list[str] | None = None
) -> pd.Series:
    """Refit the chosen model on each fold's training weeks and predict its validation weeks.

    Used only for reporting (pre/post metric-switch breakdown); the gate uses FLAML's own score.
    Rows that are never in a validation fold (the earliest weeks) are left out.
    ``columns``: the columns the model was fitted on (default FEATURE_COLUMNS).
    """
    X, y = df[columns or FEATURE_COLUMNS], df[LABEL].astype(int)
    preds = {}
    for train_idx, val_idx in splitter.split(df):
        model = clone(estimator).fit(X.iloc[train_idx], y.iloc[train_idx])
        preds.update(zip(val_idx, model.predict_proba(X.iloc[val_idx])[:, 1], strict=True))
    return pd.Series(preds).sort_index()


def period_metrics(df: pd.DataFrame, oof: pd.Series) -> dict[str, float]:
    """PR-AUC of the model and the baseline, before and after Netflix's June 2023 metric switch.

    Hours-based features mean something different after the switch, so CLAUDE.md asks for the two
    periods to be reported separately. Both scores are computed on the same validation rows.
    """
    val = df.loc[oof.index].assign(model_score=oof.to_numpy())
    out = {}
    for period, rows in [("pre_switch", val[val["week"] < METRIC_SWITCH]),
                         ("post_switch", val[val["week"] >= METRIC_SWITCH])]:
        if rows[LABEL].nunique() < 2:  # AP is undefined with a single class (e.g. tiny test data)
            continue
        y = rows[LABEL].astype(int)
        out[f"model_ap_{period}"] = float(average_precision_score(y, rows["model_score"]))
        out[f"baseline_ap_{period}"] = float(average_precision_score(y, rank_score(rows)))
        out[f"n_val_rows_{period}"] = float(len(rows))
    return out


def log_trials_as_child_runs(trial_log: Path) -> int:
    """Turn FLAML's trial log (one JSON line per trial) into one nested MLflow run per trial.

    Must be called inside the parent run. Each child run gets the learner and its hyperparameters
    as params, and the fold-averaged validation PR-AUC as ``val_pr_auc``, so trials can be sorted
    and compared side by side in the MLflow UI. Returns the number of trials logged.
    """
    records = [json.loads(line) for line in Path(trial_log).read_text().splitlines() if line.strip()]
    trials = [r for r in records if "validation_loss" in r]  # the last line only names the best record
    for t in trials:
        with mlflow.start_run(run_name=f"trial-{t['record_id']:03d}-{t['learner']}", nested=True):
            mlflow.log_params({"learner": t["learner"], **t["config"]})
            mlflow.log_metrics(
                {
                    "val_pr_auc": 1 - t["validation_loss"],
                    "trial_time_s": t["trial_time"],
                    "wall_clock_time_s": t["wall_clock_time"],
                }
            )
    return len(trials)


# --------------------------------------------------------------------------------------------
# Model artifact
# --------------------------------------------------------------------------------------------
def build_pipeline(estimator, X: pd.DataFrame, columns: list[str] | None = None) -> Pipeline:
    """One sklearn Pipeline: keep only the model's columns (in a fixed order), then predict.

    Serving can send the whole feature-table row (ids, extra columns, any column order) and the
    pipeline applies exactly the steps used in training. ``estimator`` is already fitted by FLAML,
    so only the column selector is fitted here. ``columns`` defaults to FEATURE_COLUMNS; pass the
    columns FLAML actually fitted on, since it drops columns that hold a single value.
    """
    select = ColumnTransformer(
        [("features", "passthrough", columns or FEATURE_COLUMNS)],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")  # keep column names so the model sees what it was trained on
    select.fit(X)
    return Pipeline([("select_features", select), ("model", estimator)])


# --------------------------------------------------------------------------------------------
# Registry gate
# --------------------------------------------------------------------------------------------
def _next_semver(client: MlflowClient, name: str) -> str:
    """1.0.0 for the first version; afterwards bump the minor number of the highest existing tag."""
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except MlflowException:
        versions = []
    tags = [v.tags.get("semver") for v in versions if v.tags.get("semver")]
    if not tags:
        return "1.0.0"
    major, minor, _ = max(tuple(int(p) for p in t.split(".")) for t in tags)
    return f"{major}.{minor + 1}.0"


def _has_champion(client: MlflowClient, name: str) -> bool:
    try:
        return "champion" in client.get_registered_model(name).aliases
    except MlflowException:  # model not registered yet
        return False


def register_if_better(
    model_uri: str,
    model_score: float,
    baseline_score: float,
    model_name: str = MODEL_NAME,
    client: MlflowClient | None = None,
    feature_set: str = FEATURE_SET_V1,
    champion_allowed: bool = True,
) -> dict | None:
    """The registry gate. Returns the new version's details, or None if the model didn't win.

    MLflow numbers versions 1, 2, 3...; the semantic version lives in the ``semver`` tag.
    The first registered version becomes ``champion``. Later winners become ``challenger``:
    replacing the champion is a separate, deliberate step (after checking on fresh weeks).
    ``champion_allowed=False`` (v1.1-tmdb models, which the API can't serve) always gives ``challenger``.
    """
    if not model_score > baseline_score:
        logger.info("Gate: model %.4f <= baseline %.4f, not registering", model_score, baseline_score)
        return None

    client = client or MlflowClient()
    semver = _next_semver(client, model_name)
    alias = "champion" if champion_allowed and not _has_champion(client, model_name) else "challenger"

    mv = mlflow.register_model(model_uri, model_name)
    client.set_model_version_tag(model_name, mv.version, "semver", semver)
    client.set_model_version_tag(model_name, mv.version, "feature_set", feature_set)
    client.set_model_version_tag(model_name, mv.version, "val_pr_auc", f"{model_score:.4f}")
    client.set_model_version_tag(model_name, mv.version, "baseline_val_pr_auc", f"{baseline_score:.4f}")
    client.set_registered_model_alias(model_name, alias, mv.version)
    logger.info("Gate: registered %s v%s (semver %s) as @%s", model_name, mv.version, semver, alias)
    return {"name": model_name, "version": int(mv.version), "semver": semver, "alias": alias}


# --------------------------------------------------------------------------------------------
# Training run
# --------------------------------------------------------------------------------------------
@dataclass
class TrainResult:
    run_id: str
    best_estimator: str
    model_score: float  # validation PR-AUC = 1 - automl.best_loss
    baseline_score: float  # rank rule on the same validation weeks
    model_uri: str
    registered: dict | None


def train(
    train_df: pd.DataFrame,
    metadata: dict | None = None,
    time_budget: float = TIME_BUDGET,
    n_splits: int = N_SPLITS,
    estimator_list: list[str] | None = None,
    register: bool = True,
    experiment_name: str = EXPERIMENT_NAME,
    model_name: str = MODEL_NAME,
    max_iter: int | None = None,
    feature_columns: list[str] | None = None,
) -> TrainResult:
    """Run the AutoML search inside one MLflow run, log the Pipeline, and apply the registry gate.

    Uses whatever MLflow tracking URI is already set (``main`` sets it from the environment).
    ``feature_columns`` defaults to FEATURE_COLUMNS (v1.0); TMDB_COLUMNS gives the v1.1-tmdb run.
    """
    metadata = metadata or {}
    columns = list(feature_columns or FEATURE_COLUMNS)
    feature_set = feature_set_name(columns)
    missing = [c for c in columns if c not in train_df.columns]
    if missing:
        raise ValueError(f"train data has no {missing[:5]}{'...' if len(missing) > 5 else ''}: "
                         "rerun src.prepare (with the TMDB titles table for TMDB features)")
    df = train_df.sort_values("week", kind="stable").reset_index(drop=True)
    X, y = df[columns], df[LABEL].astype(int)
    splitter = WeekTimeSeriesSplit(df["week"], n_splits=n_splits)
    val_weeks = df["week"].iloc[np.concatenate([v for _, v in splitter.split(df)])]

    mlflow.set_experiment(experiment_name)
    run_name = "flaml-automl" if feature_set == FEATURE_SET_V1 else f"flaml-automl-{feature_set}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("feature_set", feature_set)
        mlflow.log_params(
            {
                "source_snapshot": metadata.get("source_snapshot", "unknown"),
                "source_md5": metadata.get("source_md5", "unknown"),
                "train_rows": len(df),
                "train_weeks": f"{df['week'].min().date()} to {df['week'].max().date()}",
                "val_weeks": f"{val_weeks.min().date()} to {val_weeks.max().date()}",
                "cv": f"expanding window, {n_splits} folds of whole weeks",
                "time_budget_s": time_budget,
                "feature_set": feature_set,
                "n_features": len(columns),
                "feature_columns": json.dumps(columns),
            }
        )

        automl = AutoML()
        with tempfile.TemporaryDirectory() as tmp:
            trial_log = Path(tmp) / "flaml_trials.jsonl"
            automl.fit(
                X_train=X,
                y_train=y,
                task="classification",
                metric="ap",  # average precision = PR-AUC; FLAML minimises loss = 1 - ap
                estimator_list=estimator_list or ESTIMATORS,
                eval_method="cv",
                split_type=splitter,  # time-ordered, week-aligned (see WeekTimeSeriesSplit)
                time_budget=time_budget,
                max_iter=max_iter,
                seed=SEED,
                log_file_name=str(trial_log),
                log_type="all",  # one line per trial, not only the improving ones
                # FLAML's built-in MLflow logging is off: with MLflow 3 it fails to save its own model
                # and can end our parent run. We log the trials ourselves from the trial log instead.
                mlflow_logging=False,
                verbose=1,
            )
            n_trials = log_trials_as_child_runs(trial_log)
            mlflow.log_artifact(str(trial_log))

        model_score = 1 - automl.best_loss
        baseline_score = baseline_cv_score(df, splitter)
        estimator = automl.model.estimator  # the fitted sklearn/LightGBM model, retrained on all weeks
        # FLAML drops columns that hold a single value; the pipeline must select exactly what it kept
        used = [str(c) for c in automl.feature_names_in_]

        pipeline = build_pipeline(estimator, X, used)
        # Guard: the Pipeline must give the same answers as FLAML's own predict_proba.
        if not np.allclose(pipeline.predict_proba(df)[:, 1], automl.predict_proba(X)[:, 1]):
            raise RuntimeError("Pipeline predictions differ from FLAML's; check FLAML's preprocessing")

        mlflow.log_params({"best_estimator": automl.best_estimator,
                           **{f"best_{k}": v for k, v in automl.best_config.items()}})
        mlflow.log_metrics(
            {
                "n_trials": n_trials,
                "n_features_used": len(used),
                "val_pr_auc": model_score,
                "baseline_val_pr_auc": baseline_score,
                "val_pr_auc_lift": model_score - baseline_score,
                "baseline_train_pr_auc": metadata.get("baseline_train", {}).get("pr_auc", np.nan),
                **period_metrics(df, out_of_fold_scores(estimator, df, splitter, used)),
            }
        )

        example = X[used].head(5)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=infer_signature(example, pipeline.predict_proba(example)),
            input_example=example,
            pyfunc_predict_fn="predict_proba",  # pyfunc returns [P(drops out), P(survives)]
            # MLflow 3 saves sklearn models with skops (safer than pickle), which refuses classes
            # it doesn't know (e.g. LightGBM's) unless they are listed as trusted.
            skops_trusted_types=sio.get_untrusted_types(data=sio.dumps(pipeline)),
        )

        registered = None
        if register:
            registered = register_if_better(
                model_info.model_uri, model_score, baseline_score, model_name,
                feature_set=feature_set, champion_allowed=feature_set == FEATURE_SET_V1,
            )
        mlflow.set_tags(
            {
                "gate": "registered" if registered else ("skipped" if not register else "rejected"),
                **({"registered_version": registered["version"]} if registered else {}),
            }
        )

    result = TrainResult(
        run_id=run.info.run_id,
        best_estimator=automl.best_estimator,
        model_score=model_score,
        baseline_score=baseline_score,
        model_uri=model_info.model_uri,
        registered=registered,
    )
    logger.info("Result: %s", asdict(result))
    return result


def main(time_budget: float = TIME_BUDGET, register: bool = True, with_tmdb: bool = False) -> TrainResult:
    """Train on data/processed/ with default settings. Callable with no arguments (Prefect flow).

    ``with_tmdb=True`` trains the v1.1-tmdb experiment (FEATURE_COLUMNS + TMDB_FEATURE_COLUMNS).
    """
    load_dotenv(REPO_ROOT / ".env")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    metadata = json.loads((PROCESSED_DIR / "metadata.json").read_text())
    if metadata["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("metadata.json feature list differs from FEATURE_COLUMNS; rerun src.prepare")
    columns = FEATURE_COLUMNS
    if with_tmdb:
        if metadata.get("tmdb_feature_columns") != TMDB_FEATURE_COLUMNS:
            raise ValueError("metadata.json has no (or outdated) TMDB features: run python -m src.tmdb, "
                             "then python -m src.prepare")
        columns = TMDB_COLUMNS
    return train(train_df, metadata, time_budget=time_budget, register=register, feature_columns=columns)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="FLAML search + MLflow tracking + registry gate.")
    parser.add_argument("--time-budget", type=float, default=TIME_BUDGET, help="Search time in seconds")
    parser.add_argument("--no-register", action="store_true", help="Never register, just log the run")
    parser.add_argument("--with-tmdb", action="store_true",
                        help="v1.1-tmdb experiment: add the TMDB features (never becomes champion)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    r = main(time_budget=args.time_budget, register=not args.no_register, with_tmdb=args.with_tmdb)
    print(f"Feature set:    {FEATURE_SET_TMDB if args.with_tmdb else FEATURE_SET_V1}")
    print(f"Best estimator: {r.best_estimator}")
    print(f"Val PR-AUC:     model {r.model_score:.4f} vs baseline {r.baseline_score:.4f} (same weeks)")
    print(f"Registered:     {r.registered or 'no'}")
    print(f"MLflow run:     {r.run_id}")


if __name__ == "__main__":
    _cli()
