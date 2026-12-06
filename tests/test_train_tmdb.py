"""Tests for the v1.1.0 (TMDB features) option in src/train.py, on synthetic data with a throwaway
SQLite MLflow. Kept apart from tests/test_train.py so the v1.0.0 tests stay as they were."""

import json

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyClassifier

from src import train as tr
from src.clean import clean
from src.features import FEATURE_COLUMNS, TMDB_FEATURE_COLUMNS, build_features
from src.validate import validate
from tests.conftest import make_raw, make_titles

TMDB_COLUMNS = FEATURE_COLUMNS + TMDB_FEATURE_COLUMNS


@pytest.fixture(scope="module")
def train_df():
    raw = make_raw(n_weeks=40)
    titles = make_titles(raw)
    return build_features(clean(validate(raw), titles), titles=titles)


@pytest.fixture
def tracking(tmp_path, monkeypatch, request):
    """A throwaway MLflow (SQLite + local artifacts) and an experiment of our own."""
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    name = f"test-{request.node.name}"
    mlflow.create_experiment(name, artifact_location=(tmp_path / "artifacts").as_uri())
    yield name
    mlflow.set_tracking_uri(None)


def quick_train(df, experiment, **kwargs):
    return tr.train(
        df, time_budget=10, max_iter=2, n_splits=3, estimator_list=["lgbm"],
        experiment_name=experiment, model_name=f"{experiment}-model", **kwargs,
    )


def test_tmdb_run_uses_and_logs_the_wider_feature_set(train_df, tracking):
    result = quick_train(train_df, tracking, feature_columns=TMDB_COLUMNS, register=False)
    run = MlflowClient().get_run(result.run_id)
    assert run.data.params["feature_set"] == "v1.1-tmdb"
    assert run.data.params["n_features"] == str(len(TMDB_COLUMNS))
    assert json.loads(run.data.params["feature_columns"]) == TMDB_COLUMNS
    assert run.data.tags["feature_set"] == "v1.1-tmdb" and run.data.tags["gate"] == "skipped"
    model = mlflow.sklearn.load_model(result.model_uri)
    used = list(model.named_steps["select_features"].get_feature_names_out())
    # FLAML drops single-value columns (several TMDB flags are constant in this small synthetic set);
    # the pipeline keeps exactly the columns the model was fitted on, in order
    assert used == [c for c in TMDB_COLUMNS if c in used] and set(FEATURE_COLUMNS) <= set(used)
    assert run.data.metrics["n_features_used"] == len(used)
    full_rows = train_df.head(3)  # serving sends whole rows; the pipeline picks its columns
    assert model.predict_proba(full_rows).shape == (3, 2)


def test_default_is_still_the_v1_feature_set(train_df, tracking):
    result = quick_train(train_df, tracking, register=False)
    run = MlflowClient().get_run(result.run_id)
    assert run.data.params["feature_set"] == "v1.0"
    assert json.loads(run.data.params["feature_columns"]) == FEATURE_COLUMNS


def test_tmdb_model_is_never_made_champion(tracking):
    client = MlflowClient()
    name = f"{tracking}-model"

    def log_dummy():
        model = DummyClassifier().fit([[0], [1]], [0, 1])
        with mlflow.start_run(experiment_id=mlflow.get_experiment_by_name(tracking).experiment_id):
            return mlflow.sklearn.log_model(sk_model=model, name="model").model_uri

    tmdb = tr.register_if_better(log_dummy(), 0.9, 0.8, name, client, feature_set="v1.1-tmdb",
                                 champion_allowed=False)
    assert tmdb["alias"] == "challenger" and tmdb["semver"] == "1.0.0"  # no champion yet, still challenger
    v1 = tr.register_if_better(log_dummy(), 0.9, 0.8, name, client)
    assert v1["alias"] == "champion" and v1["semver"] == "1.1.0"
    assert client.get_model_version(name, str(tmdb["version"])).tags["feature_set"] == "v1.1-tmdb"


def test_missing_tmdb_columns_is_a_clear_error(train_df, tracking):
    with pytest.raises(ValueError, match="rerun src.prepare"):
        quick_train(train_df.drop(columns=["genre_drama"]), tracking, feature_columns=TMDB_COLUMNS)


def test_main_refuses_tmdb_without_tmdb_metadata(tmp_path, monkeypatch, train_df):
    train_df.to_parquet(tmp_path / "train.parquet", index=False)
    (tmp_path / "metadata.json").write_text(json.dumps({"feature_columns": FEATURE_COLUMNS,
                                                        "tmdb_feature_columns": []}))
    monkeypatch.setattr(tr, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(tr, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(ValueError, match="no \\(or outdated\\) TMDB features"):
        tr.main(with_tmdb=True)
