"""Tests for flows/weekly_flow.py. Runs the real flow on synthetic data against a temporary Prefect
server; the slow or outside-world steps (download, TMDB, DVC, the model search) are stood in for."""

import pytest
from prefect.testing.utilities import prefect_test_harness

from flows import weekly_flow as wf
from src import prepare as prepare_mod
from tests.conftest import make_raw

FAKE_TRAIN = {
    "run_id": "abc123",
    "best_estimator": "lgbm",
    "model_score": 0.91,
    "baseline_score": 0.86,
    "model_uri": "models:/m-1",
    "registered": {"name": "netflix-survival", "version": 1, "semver": "1.0.0", "alias": "champion"},
}


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Point every step at temporary folders; record what ran."""
    snapshot = tmp_path / "raw" / "2026-12-01_global_weekly.xlsx"
    snapshot.parent.mkdir()
    make_raw(n_weeks=30).to_excel(snapshot, index=False)
    calls = []

    monkeypatch.setattr(wf.ingest_mod, "ingest", lambda source=None: calls.append("ingest") or snapshot)
    real_prepare = prepare_mod.prepare
    monkeypatch.setattr(
        wf.prepare_mod, "prepare",
        lambda raw_path, titles_path: real_prepare(raw_path=raw_path, processed_dir=tmp_path / "processed",
                                                   holdout_weeks=5, titles_path=None),
    )

    def fake_training(time_budget, register):
        calls.append(("train", time_budget, register))
        return FAKE_TRAIN | ({} if register else {"registered": None})

    monkeypatch.setattr(wf, "_run_training", fake_training)
    monkeypatch.setattr(wf, "_run", lambda cmd: calls.append(cmd) or "")
    monkeypatch.setattr(wf.shutil, "which", lambda name: "/usr/bin/dvc")
    monkeypatch.setattr(wf, "MONITOR_MODULE", "src.monitor_not_built_yet")
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setattr(wf, "load_dotenv", lambda *a, **k: None)  # ignore a real .env
    return calls


def test_full_run(pipeline):
    out = wf.weekly_flow(time_budget=5)
    assert pipeline[0] == "ingest"
    assert ["dvc", "push"] in pipeline
    dvc_add = next(c for c in pipeline if isinstance(c, list) and c[:2] == ["dvc", "add"])
    assert all(t in wf.DVC_TARGETS for t in dvc_add[2:])
    assert ("train", 5, True) in pipeline
    assert out["train"]["registered"]["alias"] == "champion"
    assert out["metadata"]["train"]["rows"] > 0
    assert out["tmdb"] is None  # no TMDB key: skipped, not failed
    assert out["monitoring"] is None  # no src/monitor.py yet


def test_options_skip_steps(pipeline):
    out = wf.weekly_flow(use_tmdb=False, push_to_dvc=False, train_model=False)
    assert not any(isinstance(c, list) for c in pipeline)  # no dvc commands
    assert not any(isinstance(c, tuple) for c in pipeline)  # no training
    assert out["train"] is None


def test_no_register_is_passed_through(pipeline):
    out = wf.weekly_flow(push_to_dvc=False, register_model=False)
    assert ("train", 60, False) in pipeline and out["train"]["registered"] is None


def test_report_shows_the_gate_result(pipeline):
    out = wf.weekly_flow(push_to_dvc=False)
    report = wf.build_report(out["metadata"], None, out["train"], None)
    assert "0.9100 vs 0.8600" in report and "registered v1 (semver 1.0.0) as @champion" in report
    assert "not built yet" in report
    rejected = wf.build_report(out["metadata"], None, FAKE_TRAIN | {"registered": None}, None)
    assert "not registered" in rejected


def test_missing_dvc_is_a_clear_error(pipeline, monkeypatch):
    monkeypatch.setattr(wf.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="--no-dvc"):
        wf.weekly_flow(train_model=False)


def test_failed_command_shows_its_error():
    with pytest.raises(RuntimeError, match="failed"):
        wf._run(["python", "-c", "import sys; sys.exit('boom')"])


def test_schedule_is_weekly_on_tuesdays():
    assert wf.SCHEDULE.cron.split()[-1] == "2" and wf.SCHEDULE.timezone == "America/Chicago"
