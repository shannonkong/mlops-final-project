"""Build the monitoring reference set: the training data plus the champion's out-of-fold predictions.

Monitoring compares every new batch of predictions against "what normal looks like". For the
features and the label, normal is the training table. For the predictions it is not enough to
score the training rows with the final model: a random forest fitted on those very rows gives
probabilities close to 0 or 1, so honest out-of-sample predictions would look like drift. Instead
the champion's estimator is refitted on each expanding-window fold (the same week-aligned folds
training used) and each validation week is scored by a model that never saw it. These out-of-fold
probabilities match what the model does on new weeks, and their PR-AUC is a cross-check of the
validation score MLflow recorded.

Output (monitoring/reference/, ignored by Git; rebuild whenever the champion changes):
    reference.parquet      week, category, title_key, 12 features, survives, survival_probability
                           (NaN for the earliest weeks, which are never a validation fold),
                           model_version
    reference.meta.json    which model and data it came from, row counts, out-of-fold PR-AUC

Usage (from the repo root, with the MLflow server running):
    python -m monitoring.build_reference
    python -m monitoring.build_reference --model-uri models:/netflix-survival@champion
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import average_precision_score

from src.features import FEATURE_COLUMNS, LABEL
from src.ingest import REPO_ROOT
from src.train import DEFAULT_TRACKING_URI, N_SPLITS, WeekTimeSeriesSplit, out_of_fold_scores

logger = logging.getLogger(__name__)

TRAIN_PATH = REPO_ROOT / "data" / "processed" / "train.parquet"
REFERENCE_DIR = REPO_ROOT / "monitoring" / "reference"
REFERENCE_PATH = REFERENCE_DIR / "reference.parquet"
META_PATH = REFERENCE_DIR / "reference.meta.json"
DEFAULT_MODEL_URI = "models:/netflix-survival@champion"
ID_COLUMNS = ["week", "category", "title_key"]


def load_champion(model_uri: str = DEFAULT_MODEL_URI) -> tuple[object, str]:
    """The champion as the sklearn Pipeline training logged, plus its registry version number."""
    import mlflow
    from mlflow.tracking import MlflowClient

    pipeline = mlflow.sklearn.load_model(model_uri)
    name, alias = model_uri.removeprefix("models:/").split("@", 1)
    version = MlflowClient().get_model_version_by_alias(name, alias).version
    return pipeline, str(version)


def build_reference(train: pd.DataFrame, pipeline, model_version: str, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Training rows + out-of-fold champion predictions (NaN where no fold validates the row)."""
    df = train.sort_values("week", kind="stable").reset_index(drop=True)
    estimator = pipeline.named_steps["model"]  # the fitted LightGBM / sklearn model inside the Pipeline
    splitter = WeekTimeSeriesSplit(df["week"], n_splits=n_splits)
    oof = out_of_fold_scores(estimator, df, splitter)  # indexed by row; only validation rows

    out = df[ID_COLUMNS + FEATURE_COLUMNS + [LABEL]].copy()
    out["survival_probability"] = oof.reindex(out.index)
    out["model_version"] = model_version
    return out


def main(model_uri: str = DEFAULT_MODEL_URI, train_path: Path = TRAIN_PATH, out_dir: Path = REFERENCE_DIR) -> dict:
    load_dotenv(REPO_ROOT / ".env")
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))

    train = pd.read_parquet(train_path)
    pipeline, version = load_champion(model_uri)
    logger.info("Champion version %s; refitting %s on %d folds for out-of-fold predictions",
                version, type(pipeline.named_steps["model"]).__name__, N_SPLITS)
    reference = build_reference(train, pipeline, version)

    scored = reference.dropna(subset=["survival_probability"])
    meta = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_uri": model_uri,
        "model_version": version,
        "train_path": str(train_path),
        "rows": len(reference),
        "rows_with_oof_prediction": len(scored),
        "weeks": [str(reference["week"].min().date()), str(reference["week"].max().date())],
        "oof_pr_auc": round(float(average_precision_score(scored[LABEL].astype(int), scored["survival_probability"])), 4),
        "survival_rate": round(float(reference[LABEL].astype(int).mean()), 4),
        "mean_oof_probability": round(float(scored["survival_probability"].mean()), 4),
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reference.to_parquet(out_dir / "reference.parquet", index=False)
    (out_dir / "reference.meta.json").write_text(json.dumps(meta, indent=2))
    logger.info("Saved %s (%d rows, %d with predictions, out-of-fold PR-AUC %.4f)",
                out_dir / "reference.parquet", meta["rows"], meta["rows_with_oof_prediction"], meta["oof_pr_auc"])
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build monitoring/reference/ from the training data and the champion.")
    parser.add_argument("--model-uri", default=DEFAULT_MODEL_URI)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--out", type=Path, default=REFERENCE_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(main(args.model_uri, args.train, args.out), indent=2))
