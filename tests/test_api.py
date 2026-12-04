"""Tests for the prediction API.

Contract tests: bad requests are rejected with 422 and never reach the model.
Behaviour tests: single and batch predictions, the 503 case, the prediction log.
Regression test: the API's answers equal the registered model's answers on a fixed sample,
using a throwaway MLflow (SQLite file in a temp folder), so no server or DVC data is needed.
"""

import json

import mlflow
import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from fastapi.testclient import TestClient
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from api.main import create_app
from api.model import ModelHolder, dummy_model, load_registry_model, parse_model_uri
from api.schemas import FEATURES
from src.clean import clean
from src.features import FEATURE_COLUMNS, LABEL, build_features
from src.train import build_pipeline
from src.validate import validate
from tests.conftest import make_raw

# A valid request: rank 4 this week, rank 3 last week (rank_change = 3 - 4 = -1).
VALID = {
    "weekly_rank": 4,
    "prev_rank": 3,
    "rank_change": -1,
    "on_list_last_week": 1,
    "log_hours": 16.5,
    "hours_change": 0.1,
    "hours_vs_cutoff": 1.2,
    "list_share": 0.12,
    "weeks_in_top_10": 3,
    "week_of_year": 42,
    "is_tv": 0,
    "is_english": 1,
}


@pytest.fixture
def log_dir(tmp_path):
    return tmp_path / "predictions"


@pytest.fixture
def client(log_dir):
    """An API serving the rank baseline, logging into a temp folder."""
    holder = ModelHolder(dummy_model)
    with TestClient(create_app(holder, log_dir)) as c:  # `with` runs the startup load
        yield c


def test_model_uri_is_split_into_name_and_alias():
    assert parse_model_uri("models:/netflix-survival@champion") == ("netflix-survival", "champion")
    for bad in ["netflix-survival@champion", "models:/netflix-survival", "models:/@champion", "models:/x@"]:
        with pytest.raises(ValueError, match="MODEL_URI"):
            parse_model_uri(bad)


def test_api_features_match_the_training_features():
    # The API does not import src (its Docker image has no src), so guard against the lists drifting apart.
    assert FEATURES == FEATURE_COLUMNS


# ---- small endpoints --------------------------------------------------------------------------
def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model").json()
    assert body["source"] == "dummy"
    assert body["version"] == "dummy"


# ---- predictions ------------------------------------------------------------------------------
def test_predict_returns_a_probability(client):
    r = client.post("/predict", json={**VALID, "title_key": "Films (English) | X | N/A"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["survival_probability"] <= 1
    assert body["model_version"] == "dummy"
    assert body["title_key"] == "Films (English) | X | N/A"


def test_batch_keeps_the_request_order(client):
    items = [{**VALID, "weekly_rank": rank, "rank_change": 3 - rank} for rank in (1, 5, 10)]
    r = client.post("/predict/batch", json={"items": items})
    assert r.status_code == 200
    probs = [p["survival_probability"] for p in r.json()["predictions"]]
    assert len(probs) == 3
    assert probs[0] > probs[1] > probs[2]  # the rank baseline: better rank, higher score


# ---- contract: bad input is rejected ----------------------------------------------------------
@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("weekly_rank", 11),
        ("weekly_rank", 0),
        ("weekly_rank", "four"),
        ("prev_rank", 12),
        ("rank_change", 11),
        ("on_list_last_week", 2),
        ("log_hours", 0),
        ("log_hours", -3.0),
        ("log_hours", "abc"),
        ("hours_vs_cutoff", -0.1),
        ("list_share", 0),
        ("list_share", 1.5),
        ("weeks_in_top_10", 0),
        ("week_of_year", 54),
        ("is_tv", 2),
        ("is_english", -1),
    ],
)
def test_out_of_range_or_wrong_type_is_rejected(client, field, bad_value):
    r = client.post("/predict", json={**VALID, field: bad_value})
    assert r.status_code == 422


@pytest.mark.parametrize("field", FEATURES)
def test_missing_field_is_rejected(client, field):
    payload = {k: v for k, v in VALID.items() if k != field}
    assert client.post("/predict", json=payload).status_code == 422


def test_renamed_field_is_rejected(client):
    payload = {("weekly_rnk" if k == "weekly_rank" else k): v for k, v in VALID.items()}
    assert client.post("/predict", json=payload).status_code == 422


def test_unknown_extra_field_is_rejected(client):
    assert client.post("/predict", json={**VALID, "views": 123}).status_code == 422


def test_nan_is_rejected(client):
    # Python's JSON parser accepts the bare word NaN; the schema must not.
    body = json.dumps(VALID).replace('"hours_change": 0.1', '"hours_change": NaN')
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_batch_with_one_bad_item_is_rejected_whole(client):
    r = client.post("/predict/batch", json={"items": [VALID, {**VALID, "weekly_rank": 11}]})
    assert r.status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


# ---- no model loaded --------------------------------------------------------------------------
def test_503_when_no_model_is_loaded(log_dir):
    def broken():
        raise ConnectionError("registry is down")

    with TestClient(create_app(ModelHolder(broken), log_dir)) as c:
        assert c.get("/health").json() == {"status": "ok", "model_loaded": False}  # the API itself is up
        assert c.post("/predict", json=VALID).status_code == 503
        assert c.get("/model").status_code == 503
        assert c.post("/model/reload").status_code == 503


def test_failed_reload_keeps_the_serving_model(log_dir):
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] > 1:
            raise ConnectionError("registry went away")
        return dummy_model()

    with TestClient(create_app(ModelHolder(flaky), log_dir)) as c:
        assert c.post("/model/reload").status_code == 503
        assert c.post("/predict", json=VALID).status_code == 200  # still serving the old model


# ---- prediction log ---------------------------------------------------------------------------
def test_predictions_are_logged(client, log_dir):
    client.post("/predict", json={**VALID, "title_key": "T1"})
    client.post("/predict/batch", json={"items": [VALID, VALID]})

    logged = pd.read_parquet(log_dir)
    assert len(logged) == 3
    assert set(FEATURES) <= set(logged.columns)
    assert {"logged_at", "endpoint", "title_key", "survival_probability", "model_version"} <= set(logged.columns)
    assert set(logged["endpoint"]) == {"/predict", "/predict/batch"}
    assert (logged["model_version"] == "dummy").all()


def test_log_folder_stays_readable_when_title_key_is_sometimes_missing(client, log_dir):
    # The first file has no title_key at all, the second has one: all files must share one column type.
    client.post("/predict", json=VALID)
    client.post("/predict", json={**VALID, "title_key": "Films (English) | X | N/A"})

    logged = pd.read_parquet(log_dir)  # fails if the title_key column types differ between files
    assert len(logged) == 2
    assert logged["title_key"].isna().sum() == 1


def test_rejected_requests_are_not_logged(client, log_dir):
    client.post("/predict", json={**VALID, "weekly_rank": 11})
    assert not log_dir.exists() or not list(log_dir.glob("*.parquet"))


def test_a_logging_failure_does_not_break_the_prediction(tmp_path):
    blocked = tmp_path / "not_a_folder"
    blocked.write_text("a file where the log folder should be")
    with TestClient(create_app(ModelHolder(dummy_model), blocked)) as c:
        assert c.post("/predict", json=VALID).status_code == 200


# ---- regression: the API serves exactly the registered model ----------------------------------
@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return build_features(clean(validate(make_raw(n_weeks=40))))


@pytest.fixture
def tracking(tmp_path):
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.create_experiment("api-test", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment("api-test")
    yield MlflowClient()
    mlflow.set_tracking_uri(previous)


def test_api_matches_the_registered_champion(features, tracking, log_dir):
    X, y = features[FEATURE_COLUMNS], features[LABEL].astype(int)
    pipeline = build_pipeline(LogisticRegression(max_iter=500).fit(X, y), X)

    # Register it the same way src/train.py does: predict_proba as the pyfunc function, alias "champion".
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=infer_signature(X.head(5), pipeline.predict_proba(X.head(5))),
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=sio.get_untrusted_types(data=sio.dumps(pipeline)),
        )
    version = mlflow.register_model(info.model_uri, "api-test-model")
    tracking.set_registered_model_alias("api-test-model", "champion", version.version)
    tracking.set_model_version_tag("api-test-model", version.version, "semver", "1.0.0")

    uri = mlflow.get_tracking_uri()
    holder = ModelHolder(lambda: load_registry_model("api-test-model", "champion", uri))
    sample = features.sample(25, random_state=0)
    items = json.loads(sample[FEATURE_COLUMNS].to_json(orient="records"))

    with TestClient(create_app(holder, log_dir)) as c:
        info_body = c.get("/model").json()
        assert info_body["source"] == "registry"
        assert info_body["version"] == str(version.version)
        assert info_body["semver"] == "1.0.0"

        r = c.post("/predict/batch", json={"items": items})
        assert r.status_code == 200
        api_probs = [p["survival_probability"] for p in r.json()["predictions"]]
        single = c.post("/predict", json=items[0]).json()["survival_probability"]

    expected = pipeline.predict_proba(sample[FEATURE_COLUMNS])[:, 1]
    np.testing.assert_allclose(api_probs, expected, rtol=1e-6)
    assert single == pytest.approx(expected[0])
