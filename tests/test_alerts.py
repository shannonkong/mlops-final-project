"""Tests for src/alerts.py: each rule on hand-built summaries, the tiers, the log and the GitHub hook."""

import json

import pytest

from src import alerts
from src.alerts import CRITICAL, NOTICE, WARNING, Alert, evaluate, overall_level

MONITORED = ["weekly_rank", "prev_rank", "rank_change", "on_list_last_week", "log_hours", "hours_change",
             "hours_vs_cutoff", "list_share", "weeks_in_top_10", "is_tv", "is_english"]


def summary(drifted=(), scores=None, pr_auc=0.90, baseline=0.82, val_ref=0.914, gap=0.03, rate=0.55,
            pred_drifted=False, mean_shift=-0.02, rejected=0.0, is_tv=0.5, is_english=0.5, rank_min=0.1,
            rank_max=0.1, ranks=10, pipeline=None, performance=True):
    """A summary shaped like src.monitor.run's output, clean unless told otherwise."""
    scores = scores or {}
    return {
        "batch_id": "b", "scenario": "test", "monitored_at": "2026-01-01T00:00:00+00:00",
        "rejected_share": rejected, "rejection_reasons": ["422 items.0.weekly_rank: too big"] if rejected else [],
        "drift": {
            "columns": {c: {"score": scores.get(c, 0.2 if c in drifted else 0.02), "threshold": 0.1, "drifted": c in drifted}
                        for c in MONITORED},
            "monitored_columns": MONITORED, "drifted_count": len(drifted), "drifted_columns": list(drifted),
        },
        "prediction_drift": {"score": 0.2 if pred_drifted else 0.05, "threshold": 0.1, "drifted": pred_drifted,
                             "mean_shift": mean_shift},
        "performance": {"pr_auc": pr_auc, "baseline_pr_auc": baseline, "calibration_gap": gap, "survival_rate": rate,
                        "mean_probability": round(rate + gap, 4), "reference": {"pr_auc": 0.91}} if performance else None,
        "val_pr_auc_reference": val_ref,
        "invariants": {"mean_is_tv": is_tv, "mean_is_english": is_english, "rank_share_min": rank_min,
                       "rank_share_max": rank_max, "ranks_present": ranks},
        "pipeline": pipeline or {},
    }


def rules(fired):
    return sorted(a.rule for a in fired)


# ---- tiers ------------------------------------------------------------------------------------
def test_clean_summary_fires_nothing():
    fired = evaluate(summary())
    assert fired == [] and overall_level(fired) == "OK"


def test_one_non_core_drifted_feature_is_only_a_notice():
    fired = evaluate(summary(drifted=["weeks_in_top_10"], scores={"weeks_in_top_10": 0.163}))
    assert rules(fired) == ["R1"] and fired[0].level == NOTICE
    assert "weeks_in_top_10" in fired[0].message and fired[0].value == 0.163
    assert overall_level(fired) == NOTICE


def test_three_drifted_features_warn_five_are_critical():
    three = evaluate(summary(drifted=["prev_rank", "rank_change", "hours_change"]))
    assert rules(three) == ["R1", "R1", "R1", "R2"] and overall_level(three) == WARNING
    five = evaluate(summary(drifted=["prev_rank", "rank_change", "hours_change", "list_share", "weeks_in_top_10"]))
    assert "R3" in rules(five) and "R2" not in rules(five) and overall_level(five) == CRITICAL


def test_core_feature_drift_is_critical_and_not_a_notice():
    fired = evaluate(summary(drifted=["log_hours"]))
    assert rules(fired) == ["R4"] and fired[0].level == CRITICAL


def test_alerts_are_ordered_most_severe_first():
    fired = evaluate(summary(drifted=["weeks_in_top_10", "log_hours"], rejected=0.05))
    assert [a.level for a in fired] == [CRITICAL, CRITICAL, NOTICE]
    assert [a.rule for a in fired][:2] == ["R13", "R4"]


# ---- the headline scenario --------------------------------------------------------------------
def test_broken_lag_join_fires_the_expected_rules():
    s = summary(drifted=["on_list_last_week", "prev_rank", "rank_change", "hours_change"], pr_auc=0.70,
                baseline=0.82, pred_drifted=True, mean_shift=-0.25)
    fired = evaluate(s)
    assert set(rules(fired)) == {"R1", "R2", "R4", "R6", "R7", "R8"}
    assert next(a for a in fired if a.rule == "R6").level == CRITICAL  # escalated by R7/R8
    assert overall_level(fired) == CRITICAL


def test_prediction_drift_alone_is_a_warning():
    fired = evaluate(summary(pred_drifted=True))
    assert rules(fired) == ["R6"] and fired[0].level == WARNING
    by_mean = evaluate(summary(mean_shift=0.12))
    assert rules(by_mean) == ["R6"]


# ---- invariants -------------------------------------------------------------------------------
@pytest.mark.parametrize("kwargs", [{"is_tv": 0.6}, {"is_english": 0.3}, {"rank_min": 0.05}, {"rank_max": 0.15}, {"ranks": 9}])
def test_broken_invariants_are_critical(kwargs):
    fired = evaluate(summary(**kwargs))
    assert rules(fired) == ["R5"] and fired[0].level == CRITICAL


# ---- performance ------------------------------------------------------------------------------
def test_performance_rules():
    assert rules(evaluate(summary(pr_auc=0.885))) == ["R7"]  # 0.029 below 0.914
    assert rules(evaluate(summary(pr_auc=0.892))) == []  # 0.022 below: inside the 0.025 margin
    assert rules(evaluate(summary(pr_auc=0.80, baseline=0.82))) == ["R7", "R8"]
    assert rules(evaluate(summary(gap=0.12))) == ["R9"]
    assert rules(evaluate(summary(gap=-0.12))) == ["R9"]
    assert rules(evaluate(summary(rate=0.45))) == ["R10"]
    assert rules(evaluate(summary(rate=0.70))) == ["R10"]


def test_r7_falls_back_to_the_reference_oof_score_when_no_validation_tag():
    assert rules(evaluate(summary(pr_auc=0.88, val_ref=None))) == ["R7"]  # reference pr_auc 0.91


def test_no_labels_skips_performance_rules_but_not_drift():
    fired = evaluate(summary(performance=False, drifted=["log_hours"], pr_auc=0.1))
    assert rules(fired) == ["R4"]


# ---- pipeline-level and rejections -------------------------------------------------------------
def test_pipeline_values_are_optional():
    assert evaluate(summary()) == []
    fired = evaluate(summary(pipeline={"zero_runtime_share": 0.08, "tmdb_match_rate": 0.7}))
    assert rules(fired) == ["R11", "R12"] and {a.level for a in fired} == {WARNING}
    assert evaluate(summary(pipeline={"zero_runtime_share": 0.02, "tmdb_match_rate": 0.95})) == []


def test_rejected_requests_are_critical_and_carry_the_reason():
    fired = evaluate(summary(rejected=0.05))
    assert rules(fired) == ["R13"] and fired[0].level == CRITICAL
    assert "weekly_rank" in fired[0].message
    assert evaluate(summary(rejected=0.005)) == []


def test_fully_rejected_batch_has_only_r13():
    s = summary(rejected=1.0)
    s.update({"drift": None, "prediction_drift": None, "performance": None, "invariants": None})
    assert rules(evaluate(s)) == ["R13"]


# ---- log and notification ---------------------------------------------------------------------
def test_alert_log_appends_and_replaces_a_rerun(tmp_path):
    path = tmp_path / "alerts.jsonl"
    a = Alert("R1", NOTICE, "m", 0.2, 0.1, "act")
    alerts.write_alert_log(path, {"batch_id": "b1", "scenario": "clean", "monitored_at": "t"}, [a])
    alerts.write_alert_log(path, {"batch_id": "b2", "scenario": "x", "monitored_at": "t"}, [a, a])
    alerts.write_alert_log(path, {"batch_id": "b1", "scenario": "clean", "monitored_at": "t"}, [])  # rerun, now quiet
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["batch_id"] for line in lines] == ["b2", "b2"]
    assert lines[0]["rule"] == "R1" and lines[0]["level"] == NOTICE


def test_github_issue_only_for_critical_with_credentials(monkeypatch):
    critical = [Alert("R8", CRITICAL, "m", 0.7, 0.8, "act")]
    s = {"batch_id": "b", "scenario": "x"}
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert alerts.notify_github(s, critical) is None  # no token

    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPO", "team/repo")
    calls = []

    class Response:
        status_code = 201

        def json(self):
            return {"html_url": "https://github.com/team/repo/issues/1"}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    assert alerts.notify_github(s, [Alert("R1", NOTICE, "m", 0, 0, "a")], post=fake_post) is None  # nothing critical
    assert alerts.notify_github(s, critical, post=fake_post) == "https://github.com/team/repo/issues/1"
    url, kwargs = calls[0]
    assert url.endswith("/repos/team/repo/issues") and "R8" in kwargs["json"]["body"]

    def failing_post(url, **kwargs):
        raise ConnectionError("offline")

    assert alerts.notify_github(s, critical, post=failing_post) is None  # never raises
