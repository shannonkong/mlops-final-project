"""Tests for src/monitor.py (Evidently reports, summary, history) and monitoring/build_reference.py.

Everything runs on the synthetic fixture data with a small logistic regression standing in for the
champion, so no MLflow server, API or DVC data is needed. Evidently itself runs for real.
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from monitoring.build_reference import build_reference
from src import monitor
from src.clean import clean
from src.features import FEATURE_COLUMNS, LABEL, build_features, time_split
from src.train import build_pipeline
from src.validate import validate
from tests.conftest import make_raw


@pytest.fixture(scope="module")
def data():
    """A synthetic train/holdout split and a fitted stand-in champion Pipeline."""
    # 60 weeks: a 15-week (600-row) holdout keeps the sampling noise of the drift distances well
    # under the 0.1 threshold; with 200 rows a stationary process can show distances near 0.19.
    features = build_features(clean(validate(make_raw(n_weeks=60))))
    train, holdout = time_split(features, holdout_weeks=15)
    X, y = train[FEATURE_COLUMNS], train[LABEL].astype(int)
    pipeline = build_pipeline(LogisticRegression(max_iter=500).fit(X, y), X)
    return train, holdout, pipeline


@pytest.fixture(scope="module")
def reference(data):
    train, _, pipeline = data
    return build_reference(train, pipeline, model_version="7", n_splits=3)


def scored(holdout: pd.DataFrame, pipeline, scenario="clean", batch_id="20260101T000000_test") -> pd.DataFrame:
    """A table shaped like validate_holdout.py's output."""
    out = holdout[["week", "category", "title_key", *FEATURE_COLUMNS, LABEL]].copy()
    out.insert(0, "batch_id", batch_id)
    out.insert(1, "scenario", scenario)
    out["survival_probability"] = pipeline.predict_proba(holdout)[:, 1]
    out["model_version"] = "7"
    out["rejected"] = False
    return out


# ---- reference --------------------------------------------------------------------------------
def test_reference_has_out_of_fold_predictions_for_later_weeks_only(reference, data):
    train, _, _ = data
    assert len(reference) == len(train)
    assert set(reference.columns) == {"week", "category", "title_key", *FEATURE_COLUMNS, LABEL,
                                      "survival_probability", "model_version"}
    has_pred = reference["survival_probability"].notna()
    assert 0 < has_pred.sum() < len(reference)  # the first fold's training weeks have none
    assert reference.loc[~has_pred, "week"].max() < reference.loc[has_pred, "week"].min()
    assert reference.loc[has_pred, "survival_probability"].between(0, 1).all()
    assert (reference["model_version"] == "7").all()


def test_out_of_fold_predictions_are_not_in_sample(reference, data):
    train, _, pipeline = data
    has_pred = reference["survival_probability"].notna()
    in_sample = pipeline.predict_proba(train.loc[has_pred])[:, 1]
    assert not np.allclose(reference.loc[has_pred, "survival_probability"], in_sample)


# ---- a clean batch ----------------------------------------------------------------------------
def test_clean_batch_is_quiet_and_fully_reported(reference, data, tmp_path):
    _, holdout, pipeline = data
    current = scored(holdout, pipeline)
    s = monitor.run(reference, current, "20260101T000000_test", tmp_path, extra={"val_pr_auc_reference": 0.9})

    assert s["rows"] == s["rows_scored"] == len(holdout) and s["rejected_share"] == 0
    # The synthetic generator has a burn-in (early weeks are all new titles), so one hours feature
    # sits just over the threshold against the reference; nothing else may drift.
    assert s["drift"]["drifted_count"] <= 1
    assert not any(s["drift"]["columns"][c]["drifted"] for c in ["weekly_rank", "prev_rank", "on_list_last_week",
                                                                  "is_tv", "is_english", "weeks_in_top_10"])
    assert set(s["drift"]["columns"]) == set(FEATURE_COLUMNS)
    assert "week_of_year" not in s["drift"]["monitored_columns"]
    assert s["drift"]["excluded_columns"] == ["week_of_year"]
    # Prediction drift on this synthetic holdout is not asserted here: the out-of-fold reference comes from
    # fold models fitted on fewer (burn-in) weeks than the final model. The same-distribution test below
    # checks that identical data is quiet.
    assert s["prediction_drift"]["score"] is not None and s["prediction_drift"]["threshold"] == 0.1
    perf = s["performance"]
    assert 0 < perf["pr_auc"] <= 1 and 0 < perf["baseline_pr_auc"] <= 1
    window = reference[reference["week"] >= monitor.REFERENCE_START]
    assert s["reference_rows"] == len(window) < s["reference_rows_total"] == len(reference)
    assert perf["reference"]["rows"] == window["survival_probability"].notna().sum()
    assert s["invariants"]["mean_is_tv"] == 0.5 and s["invariants"]["ranks_present"] == 10
    assert s["val_pr_auc_reference"] == 0.9

    batch_dir = tmp_path / "20260101T000000_test"
    for name in ["data_drift.html", "prediction_drift.html", "performance.html", "summary.json"]:
        assert (batch_dir / name).stat().st_size > 0
    assert json.loads((batch_dir / "summary.json").read_text())["batch_id"] == "20260101T000000_test"

    history = pd.read_parquet(tmp_path / "history.parquet")
    assert len(history) == 1 and history.loc[0, "pr_auc"] == perf["pr_auc"]


# ---- drift is seen ----------------------------------------------------------------------------
def test_broken_lag_join_is_caught_as_drift(reference, data, tmp_path):
    _, holdout, pipeline = data
    broken = holdout.copy()
    broken["on_list_last_week"] = 0
    broken["prev_rank"] = 11
    broken["rank_change"] = 11 - broken["weekly_rank"]
    broken["hours_change"] = 0.0
    current = scored(broken, pipeline, scenario="break_lag_join")
    s = monitor.run(reference, current, "20260101T000001_lag", tmp_path, scenario="break_lag_join")

    assert {"on_list_last_week", "prev_rank", "rank_change", "hours_change"} <= set(s["drift"]["drifted_columns"])
    assert s["drift"]["drifted_count"] >= 4
    assert "weekly_rank" not in s["drift"]["drifted_columns"]  # untouched columns stay quiet


def test_swapped_flags_break_the_invariants_not_the_marginals(reference, data, tmp_path):
    _, holdout, pipeline = data
    swapped = holdout.copy()
    swapped["is_tv"], swapped["is_english"] = holdout["is_english"], holdout["is_tv"]
    s = monitor.run(reference, scored(swapped, pipeline), "20260101T000002_swap", tmp_path)
    assert "is_tv" not in s["drift"]["drifted_columns"]  # both still 50/50
    assert s["invariants"]["mean_is_tv"] == 0.5


# ---- rejected rows and missing labels ---------------------------------------------------------
def test_rejected_rows_are_excluded_and_counted(reference, data, tmp_path):
    _, holdout, pipeline = data
    current = scored(holdout, pipeline)
    first_week = current["week"] == current["week"].min()
    current.loc[first_week, ["rejected"]] = True
    current.loc[first_week, "survival_probability"] = np.nan
    s = monitor.run(reference, current, "20260101T000003_rej", tmp_path)
    assert s["rejected_share"] == pytest.approx(1 / 15, abs=1e-4)  # the summary rounds to 4 decimals
    assert s["rows_scored"] == len(holdout) - first_week.sum()


def test_fully_rejected_batch_is_recorded_without_reports(reference, data, tmp_path):
    _, holdout, pipeline = data
    current = scored(holdout, pipeline)
    current["rejected"] = True
    current["survival_probability"] = np.nan
    s = monitor.run(reference, current, "20260101T000004_all", tmp_path)
    assert s["rejected_share"] == 1.0 and s["drift"] is None and s["performance"] is None
    assert pd.read_parquet(tmp_path / "history.parquet")["drifted_count"].isna().all()


def test_unlabeled_batch_skips_performance(reference, data, tmp_path):
    _, holdout, pipeline = data
    current = scored(holdout, pipeline).drop(columns=[LABEL])
    s = monitor.run(reference, current, "20260101T000005_nolabel", tmp_path)
    assert s["performance"] is None and s["drift"] is not None
    assert "performance" not in s["reports"]


# ---- history and entry points -----------------------------------------------------------------
def test_rerunning_a_batch_replaces_its_history_row(reference, data, tmp_path):
    _, holdout, pipeline = data
    current = scored(holdout, pipeline)
    monitor.run(reference, current, "b1", tmp_path)
    monitor.run(reference, current, "b1", tmp_path)
    monitor.run(reference, current, "b2", tmp_path)
    assert list(pd.read_parquet(tmp_path / "history.parquet")["batch_id"]) == ["b1", "b2"]


def test_monitor_batch_reads_the_scoring_sidecar(reference, data, tmp_path):
    _, holdout, pipeline = data
    ref_path = tmp_path / "reference.parquet"
    reference.to_parquet(ref_path, index=False)
    batch = tmp_path / "20260101T000006_clean.parquet"
    scored(holdout, pipeline, batch_id="20260101T000006_clean").to_parquet(batch, index=False)
    batch.with_name(f"{batch.stem}.summary.json").write_text(json.dumps({"val_pr_auc_reference": 0.91,
                                                                            "rejection_reasons": []}))
    s = monitor.monitor_batch(batch, ref_path, tmp_path / "reports")
    assert s["batch_id"] == "20260101T000006_clean" and s["val_pr_auc_reference"] == 0.91


def test_newest_scored_batch_sorts_by_timestamp(tmp_path):
    for name in ["20260102T000000_clean", "20260101T000000_clean", "20260103T000000_x"]:
        (tmp_path / f"{name}.parquet").write_bytes(b"")
    assert monitor.newest_scored_batch(tmp_path).stem == "20260103T000000_x"
    with pytest.raises(FileNotFoundError, match="validate_holdout"):
        monitor.newest_scored_batch(tmp_path / "empty")


def test_missing_reference_points_to_the_builder(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_reference"):
        monitor.load_reference(tmp_path / "nope.parquet")


def test_reference_window_can_be_turned_off(reference, data, tmp_path):
    _, holdout, pipeline = data
    s = monitor.run(reference, scored(holdout, pipeline), "nowindow", tmp_path, reference_start=None)
    assert s["reference_rows"] == s["reference_rows_total"] == len(reference)


def test_a_sample_of_the_reference_itself_shows_no_drift(reference, tmp_path):
    window = reference[reference["week"] >= monitor.REFERENCE_START].dropna(subset=["survival_probability"])
    current = window.sample(600, random_state=0).assign(rejected=False, model_version="7")
    s = monitor.run(reference, current, "same_distribution", tmp_path)
    assert s["drift"]["drifted_count"] == 0
    assert not s["prediction_drift"]["drifted"]


def test_main_skips_cleanly_when_nothing_to_monitor(tmp_path):
    out = monitor.main(scored_dir=tmp_path / "scored", reference_path=tmp_path / "ref.parquet", out_dir=tmp_path)
    assert out["status"] == "skipped" and "validate_holdout" in out["reason"]


def test_main_reports_the_newest_batch(reference, data, tmp_path):
    _, holdout, pipeline = data
    reference.to_parquet(tmp_path / "reference.parquet", index=False)
    scored_dir = tmp_path / "scored"
    scored_dir.mkdir()
    scored(holdout, pipeline, batch_id="20260101T000007_clean").to_parquet(scored_dir / "20260101T000007_clean.parquet", index=False)
    out = monitor.main(scored_dir=scored_dir, reference_path=tmp_path / "reference.parquet", out_dir=tmp_path / "reports")
    assert out["status"] == "ok" and out["batch_id"] == "20260101T000007_clean"
    assert out["drifted_features"].endswith("/11") and out["pr_auc"] is not None


def test_main_passes_pipeline_values_to_the_alert_rules(reference, data, tmp_path):
    _, holdout, pipeline = data
    reference.to_parquet(tmp_path / "reference.parquet", index=False)
    scored_dir = tmp_path / "scored"
    scored_dir.mkdir()
    scored(holdout, pipeline, batch_id="20260101T000008_clean").to_parquet(scored_dir / "20260101T000008_clean.parquet", index=False)
    out = monitor.main(scored_dir=scored_dir, reference_path=tmp_path / "reference.parquet", out_dir=tmp_path / "reports",
                       pipeline={"zero_runtime_share": 0.2, "tmdb_match_rate": 0.5})
    assert "R11 WARNING" in out["alerts"] and "R12 WARNING" in out["alerts"]
    summary = json.loads((tmp_path / "reports" / "20260101T000008_clean" / "summary.json").read_text())
    assert summary["pipeline"] == {"zero_runtime_share": 0.2, "tmdb_match_rate": 0.5}
