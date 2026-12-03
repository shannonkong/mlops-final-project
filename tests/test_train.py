"""Tests for Phase 3 training: time-ordered CV, the Pipeline artifact, and the registry gate.

Everything runs on the synthetic fixture data against a throwaway MLflow (SQLite file in a
temp folder), so no server, no DVC data and only a few seconds of FLAML search are needed.
"""

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.baseline import rank_score
from src.clean import clean
from src.features import FEATURE_COLUMNS, LABEL, build_features
from src.train import (
    WeekTimeSeriesSplit,
    baseline_cv_score,
    build_pipeline,
    register_if_better,
    train,
)
from src.validate import validate
from tests.conftest import make_raw


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    """40 synthetic weeks (39 labeled) spanning the June 2023 metric switch."""
    return build_features(clean(validate(make_raw(n_weeks=40))))


@pytest.fixture
def tracking(tmp_path):
    """Point MLflow at a fresh SQLite store for one test, then restore the previous URI."""
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    # Create the experiment up front so artifacts go to tmp_path, not ./mlruns in the repo.
    mlflow.create_experiment("test-exp", artifact_location=(tmp_path / "artifacts").as_uri())
    yield MlflowClient()
    mlflow.set_tracking_uri(previous)


# ---- time-ordered CV --------------------------------------------------------------------------
def test_split_folds_are_whole_weeks_and_in_time_order(features):
    splitter = WeekTimeSeriesSplit(features["week"], n_splits=3)
    folds = list(splitter.split(features))
    assert len(folds) == splitter.get_n_splits() == 3
    for train_idx, val_idx in folds:
        train_weeks = set(features["week"].iloc[train_idx])
        val_weeks = set(features["week"].iloc[val_idx])
        assert max(train_weeks) < min(val_weeks)  # validate only on the future
        # every row of a validation week is in the fold (no week cut in half)
        assert len(val_idx) == features["week"].isin(val_weeks).sum()


def test_split_rejects_unsorted_rows(features):
    with pytest.raises(ValueError, match="sorted by week"):
        WeekTimeSeriesSplit(features["week"].iloc[::-1])


def test_baseline_cv_score_averages_the_validation_folds(features):
    splitter = WeekTimeSeriesSplit(features["week"], n_splits=3)
    expected = np.mean(
        [
            average_precision_score(features[LABEL].iloc[v].astype(int), rank_score(features.iloc[v]))
            for _, v in splitter.split(features)
        ]
    )
    assert baseline_cv_score(features, splitter) == pytest.approx(expected)


# ---- Pipeline artifact ------------------------------------------------------------------------
def test_pipeline_accepts_feature_columns_in_any_order_plus_extras(features):
    X, y = features[FEATURE_COLUMNS], features[LABEL].astype(int)
    model = LogisticRegression(max_iter=500).fit(X, y)
    pipeline = build_pipeline(model, X)

    expected = model.predict_proba(X)[:, 1]
    shuffled = features[list(reversed(FEATURE_COLUMNS))]  # same columns, different order
    with_extras = features  # ids, label and cleaning columns included

    np.testing.assert_allclose(pipeline.predict_proba(shuffled)[:, 1], expected)
    np.testing.assert_allclose(pipeline.predict_proba(with_extras)[:, 1], expected)
    with pytest.raises((KeyError, ValueError)):
        pipeline.predict_proba(features.drop(columns=["log_hours"]))  # a missing feature must fail


# ---- registry gate ----------------------------------------------------------------------------
def _log_tiny_model(features) -> str:
    X, y = features[FEATURE_COLUMNS], features[LABEL].astype(int)
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(LogisticRegression(max_iter=500).fit(X, y), name="model")
    return info.model_uri


def test_gate_registers_champion_then_challenger_and_rejects_losers(features, tracking):
    mlflow.set_experiment("test-exp")
    name = "gate-test"

    first = register_if_better(_log_tiny_model(features), 0.90, 0.85, model_name=name)
    assert first == {"name": name, "version": 1, "semver": "1.0.0", "alias": "champion"}

    second = register_if_better(_log_tiny_model(features), 0.92, 0.85, model_name=name)
    assert second == {"name": name, "version": 2, "semver": "1.1.0", "alias": "challenger"}

    # Losing or tying the baseline must not create a version.
    assert register_if_better(_log_tiny_model(features), 0.80, 0.85, model_name=name) is None
    assert register_if_better(_log_tiny_model(features), 0.85, 0.85, model_name=name) is None

    assert len(tracking.search_model_versions(f"name='{name}'")) == 2
    aliases = tracking.get_registered_model(name).aliases
    assert {k: int(v) for k, v in aliases.items()} == {"champion": 1, "challenger": 2}
    assert tracking.get_model_version(name, "1").tags["semver"] == "1.0.0"


# ---- end to end -------------------------------------------------------------------------------
def test_train_end_to_end(features, tracking):
    result = train(
        features,
        metadata={"source_snapshot": "synthetic", "baseline_train": {"pr_auc": 0.5}},
        time_budget=5,
        max_iter=3,
        n_splits=3,
        estimator_list=["lrl2"],
        experiment_name="test-exp",
        model_name="e2e-test",
    )

    # The gate's decision matches the scores it was given.
    assert (result.registered is not None) == (result.model_score > result.baseline_score)

    run = tracking.get_run(result.run_id)
    assert run.data.metrics["val_pr_auc"] == pytest.approx(result.model_score)
    assert run.data.metrics["baseline_val_pr_auc"] == pytest.approx(result.baseline_score)
    # Synthetic validation weeks all fall after the June 2023 switch, so only "post" exists here.
    assert {"model_ap_post_switch", "baseline_ap_post_switch"} <= set(run.data.metrics)

    # Every FLAML trial was logged as a child run.
    children = tracking.search_runs(
        [run.info.experiment_id], f"tags.mlflow.parentRunId = '{result.run_id}'"
    )
    assert len(children) == run.data.metrics["n_trials"] > 0

    # The logged model loads back and scores the feature columns.
    model = mlflow.pyfunc.load_model(result.model_uri)
    proba = np.asarray(model.predict(features[FEATURE_COLUMNS].head(5)))
    assert proba.shape == (5, 2)
    assert ((proba >= 0) & (proba <= 1)).all()
