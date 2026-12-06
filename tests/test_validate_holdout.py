"""Tests for monitoring/validate_holdout.py.

The API is called in-process (FastAPI's TestClient with the rank-baseline dummy model), so the
tests need no server, no MLflow and no DVC data. The holdout comes from the synthetic fixture.
"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.model import ModelHolder, dummy_model
from monitoring import corrupt
from monitoring import validate_holdout as vh
from src.clean import clean
from src.features import FEATURE_COLUMNS, LABEL, build_features, time_split
from src.validate import validate
from tests.conftest import make_raw


@pytest.fixture(scope="module")
def holdout_path(tmp_path_factory):
    """A 5-week synthetic holdout saved like prepare.py would save it (extra columns included)."""
    features = build_features(clean(validate(make_raw(n_weeks=30))))
    _, holdout = time_split(features, holdout_weeks=5)
    path = tmp_path_factory.mktemp("processed") / "holdout.parquet"
    holdout.to_parquet(path, index=False)
    return path


@pytest.fixture
def post(tmp_path):
    """An in-process stand-in for ``post_batch``: same signature, same (status, body) answer."""
    client = TestClient(create_app(ModelHolder(dummy_model), tmp_path / "api-log"))
    with client:

        def _post(api_url, items):
            r = client.post("/predict/batch", json={"items": items})
            return r.status_code, r.json()

        yield _post


# ---- input ------------------------------------------------------------------------------------
def test_load_holdout_keeps_only_ids_features_and_label(holdout_path):
    df = vh.load_holdout(holdout_path)
    assert list(df.columns) == vh.ID_COLUMNS + FEATURE_COLUMNS + [LABEL]
    assert df["week"].is_monotonic_increasing
    assert df.groupby("week").size().eq(40).all()


def test_items_carry_features_and_title_key_but_not_ids_or_label(holdout_path):
    df = vh.load_holdout(holdout_path).head(3)
    items = vh.to_items(df)
    assert len(items) == 3
    assert set(items[0]) == {*FEATURE_COLUMNS, "title_key"}
    assert items[0]["title_key"] == df["title_key"].iloc[0]


# ---- a clean run ------------------------------------------------------------------------------
def test_clean_run_scores_every_row_and_saves_outputs(holdout_path, post, tmp_path):
    path, summary = vh.run("clean", "http://unused", holdout_path, tmp_path / "scored", post=post)

    scored = pd.read_parquet(path)
    assert len(scored) == 200  # 5 weeks x 40 rows
    assert not scored["rejected"].any()
    assert scored["survival_probability"].between(0, 1).all()
    assert (scored["model_version"] == "dummy").all()
    assert {"batch_id", "scenario", "week", "title_key", LABEL, "scored_at", *FEATURE_COLUMNS} <= set(scored.columns)
    assert path.name.endswith("_clean.parquet")

    assert summary["rejected_rows"] == 0 and summary["rejected_share"] == 0
    assert summary["rows"] == 200 and summary["weeks"] == 5
    assert 0 < summary["pr_auc"] <= 1
    # The dummy model *is* the rank rule, so the two PR-AUCs must agree exactly.
    assert summary["pr_auc"] == summary["baseline_pr_auc"]
    assert summary["val_pr_auc_reference"] is None  # the dummy model has no MLflow version
    assert summary["calibration_gap"] == pytest.approx(summary["mean_probability"] - summary["survival_rate"])

    saved = json.loads((path.parent / f"{summary['batch_id']}.summary.json").read_text())
    assert saved["pr_auc"] == summary["pr_auc"]


# ---- rejections are results, not crashes ------------------------------------------------------
def test_rejected_week_is_recorded_and_the_rest_is_scored(holdout_path, post, tmp_path, monkeypatch):
    def rank_11_in_first_week(df):
        first = df["week"] == df["week"].min()
        df.loc[first & (df["weekly_rank"] == 10), "weekly_rank"] = 11
        return df

    monkeypatch.setitem(corrupt.SCENARIOS, "rank_11", rank_11_in_first_week)
    path, summary = vh.run("rank_11", "http://unused", holdout_path, tmp_path / "scored", post=post)

    scored = pd.read_parquet(path)
    assert summary["rejected_weeks"] == 1 and summary["rejected_rows"] == 40
    assert scored.loc[scored["rejected"], "survival_probability"].isna().all()
    assert scored.loc[~scored["rejected"], "survival_probability"].notna().all()
    assert summary["rejection_reasons"][0].startswith("422") and "weekly_rank" in summary["rejection_reasons"][0]
    assert summary["pr_auc"] is not None  # computed on the 4 accepted weeks


def test_renamed_column_rejects_everything_without_crashing(holdout_path, post, tmp_path, monkeypatch):
    monkeypatch.setitem(corrupt.SCENARIOS, "renamed", lambda df: df.rename(columns={"weekly_rank": "rank"}))
    _, summary = vh.run("renamed", "http://unused", holdout_path, tmp_path / "scored", post=post)
    assert summary["rejected_share"] == 1.0
    assert summary["pr_auc"] is None and summary["model_version"] is None


def test_no_model_loaded_is_recorded_as_503(holdout_path, tmp_path):
    def broken():
        raise ConnectionError("registry down")

    with TestClient(create_app(ModelHolder(broken), tmp_path / "api-log")) as client:
        def post(api_url, items):
            r = client.post("/predict/batch", json={"items": items})
            return r.status_code, r.json()

        _, summary = vh.run("clean", "http://unused", holdout_path, tmp_path / "scored", post=post)
    assert summary["rejected_share"] == 1.0
    assert summary["rejection_reasons"][0].startswith("503")


# ---- the scenario registry --------------------------------------------------------------------
def test_unknown_scenario_lists_the_choices():
    with pytest.raises(KeyError, match="Unknown scenario"):
        corrupt.apply("nope", pd.DataFrame({"a": [1]}))


def test_scenario_must_keep_the_row_count(monkeypatch):
    monkeypatch.setitem(corrupt.SCENARIOS, "drops_rows", lambda df: df.head(1))
    with pytest.raises(ValueError, match="row count"):
        corrupt.apply("drops_rows", pd.DataFrame({"a": [1, 2]}))


def test_rejection_reason_is_short_and_names_the_field():
    body = {"detail": [{"loc": ["body", "items", 3, "weekly_rank"], "msg": "Input should be <= 10", "type": "x"},
                       {"loc": ["body", "items", 7, "weekly_rank"], "msg": "Input should be <= 10", "type": "x"}]}
    assert vh.rejection_reason(422, body) == "422 items.3.weekly_rank: Input should be <= 10 (+1 more)"
    assert vh.rejection_reason(503, {"detail": "No model loaded"}) == "503 No model loaded"
    assert vh.rejection_reason(500, "<html>boom</html>").startswith("500 <html>")


def test_default_api_url_uses_api_port(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    monkeypatch.setenv("API_PORT", "8010")
    assert vh.default_api_url() == "http://127.0.0.1:8010"
    monkeypatch.setenv("API_URL", "http://api:8000")
    assert vh.default_api_url() == "http://api:8000"
