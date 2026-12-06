"""Alert rules over a monitoring summary (Phase 5, step 3).

``src.monitor.run`` measures a batch and produces a summary dict; this module decides what in that
summary deserves attention. The rules are pure functions of the summary, so they are easy to test,
and the thresholds live in one table (``THRESHOLDS``) that the dashboard shows next to the values.

Three tiers, so a single drifting feature stays visible without drowning the serious signals:
    NOTICE    worth a look on the dashboard; written to the alert log; no issue opened
    WARNING   investigate; hold challenger promotion
    CRITICAL  act now: a pipeline bug, a model that no longer beats the rule it was gated against,
              or requests the service refuses

The rules (numbers match monitoring/PLAN.md, section 4):
    R1  any monitored feature drifted                                  NOTICE (one per feature)
    R2  3 or more of the 11 monitored features drifted                 WARNING
    R3  5 or more drifted                                              CRITICAL
    R4  a core feature drifted (on_list_last_week, log_hours, weekly_rank)   CRITICAL
    R5  a structural invariant broke (list balance, rank shares)       CRITICAL
    R6  prediction distribution drifted, or its mean moved > 0.10      WARNING (CRITICAL with R7/R8)
    R7  PR-AUC more than 0.025 below the champion's validation PR-AUC  WARNING
    R8  PR-AUC below the rank-rule baseline on the same rows           CRITICAL
    R9  |mean probability - survival rate| > 0.10                      WARNING
    R10 observed survival rate outside 0.48 to 0.68                    WARNING
    R11 zero-runtime share in the new snapshot > 5% (from the flow)    WARNING
    R12 TMDB match rate < 80% (from the flow)                          WARNING
    R13 share of rejected requests > 1%                                CRITICAL

R7 to R10 need labels and are skipped when the batch has none. R11 and R12 read values the weekly
flow puts under ``summary["pipeline"]`` and are skipped when they are absent.

Thresholds were calibrated on the clean holdout (monitoring/PLAN.md, section 7.2): the clean batch
must produce nothing above NOTICE.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["THRESHOLDS", "Alert", "asdict", "evaluate", "notify_github", "overall_level", "write_alert_log"]

NOTICE, WARNING, CRITICAL = "NOTICE", "WARNING", "CRITICAL"
LEVELS = {"OK": 0, NOTICE: 1, WARNING: 2, CRITICAL: 3}

CORE_FEATURES = ["on_list_last_week", "log_hours", "weekly_rank"]

THRESHOLDS = {
    "R2_drifted_features_warning": 3,
    "R3_drifted_features_critical": 5,
    "R5_list_balance": (0.45, 0.55),  # mean is_tv and mean is_english
    "R5_rank_share": (0.08, 0.12),  # share of rows at each rank (10% by construction)
    "R6_mean_probability_shift": 0.10,
    "R7_pr_auc_below_validation": 0.025,  # about twice the clean holdout's gap of 0.0115
    "R9_calibration_gap": 0.10,
    "R10_survival_rate": (0.48, 0.68),
    "R11_zero_runtime_share": 0.05,
    "R12_tmdb_match_rate": 0.80,
    "R13_rejected_share": 0.01,
}


@dataclass
class Alert:
    rule: str
    level: str
    message: str
    value: object
    threshold: object
    action: str


# --------------------------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------------------------
def evaluate(summary: dict) -> list[Alert]:
    """All alerts for one batch summary, most severe first."""
    alerts: list[Alert] = []
    drift = summary.get("drift") or {}
    pred = summary.get("prediction_drift") or {}
    perf = summary.get("performance") or {}
    inv = summary.get("invariants") or {}
    pipeline = summary.get("pipeline") or {}
    t = THRESHOLDS

    # R13 first: a refused request is the most direct sign that something changed upstream
    rejected = summary.get("rejected_share")
    if rejected is not None and rejected > t["R13_rejected_share"]:
        reasons = "; ".join(summary.get("rejection_reasons") or [])[:300]
        alerts.append(Alert("R13", CRITICAL, f"{rejected:.1%} of requests were rejected by the API. {reasons}".strip(),
                            rejected, t["R13_rejected_share"], "Schema or feature pipeline changed: compare the request "
                            "fields with api/schemas.py before any retraining"))

    # R1 to R4: feature drift
    drifted = drift.get("drifted_columns") or []
    core = [c for c in drifted if c in CORE_FEATURES]
    for c in drifted:
        score = drift["columns"][c]["score"]
        if c not in core:
            alerts.append(Alert("R1", NOTICE, f"{c} drifted (distance {score})", score, drift["columns"][c]["threshold"],
                                "Look at the column's distribution in the data-drift report; no action unless it persists"))
    n = len(drifted)
    if n >= t["R3_drifted_features_critical"]:
        alerts.append(Alert("R3", CRITICAL, f"{n} of {len(drift.get('monitored_columns', []))} features drifted: "
                            f"{', '.join(drifted)}", n, t["R3_drifted_features_critical"],
                            "Treat the input data as untrusted: open an issue, consider serving the rank baseline"))
    elif n >= t["R2_drifted_features_warning"]:
        alerts.append(Alert("R2", WARNING, f"{n} of {len(drift.get('monitored_columns', []))} features drifted: "
                            f"{', '.join(drifted)}", n, t["R2_drifted_features_warning"],
                            "Investigate the upstream data; hold challenger promotion"))
    for c in core:
        alerts.append(Alert("R4", CRITICAL, f"core feature {c} drifted (distance {drift['columns'][c]['score']})",
                            drift["columns"][c]["score"], drift["columns"][c]["threshold"],
                            "Open an issue: this feature carries the main signal or is fixed by construction"))

    # R5: invariants
    lo, hi = t["R5_list_balance"]
    for key in ("mean_is_tv", "mean_is_english"):
        v = inv.get(key)
        if v is not None and not lo <= v <= hi:
            alerts.append(Alert("R5", CRITICAL, f"{key} = {v}: the four lists are no longer balanced", v, (lo, hi),
                                "Pipeline bug, not drift: check the list-name mapping in src/ingest.py"))
    lo, hi = t["R5_rank_share"]
    if inv.get("ranks_present") not in (None, 10) or (
        inv.get("rank_share_min") is not None and not (lo <= inv["rank_share_min"] and inv["rank_share_max"] <= hi)
    ):
        alerts.append(Alert("R5", CRITICAL, f"rank shares range {inv.get('rank_share_min')} to {inv.get('rank_share_max')} "
                            f"over {inv.get('ranks_present')} ranks: every list-week should hold ranks 1-10 once",
                            (inv.get("rank_share_min"), inv.get("rank_share_max")), (lo, hi),
                            "Pipeline bug, not drift: a week is missing rows or ranks were altered"))

    # R7 to R10: performance (labels needed)
    pr_auc = perf.get("pr_auc")
    perf_fired = False
    if pr_auc is not None:
        reference = summary.get("val_pr_auc_reference") or (perf.get("reference") or {}).get("pr_auc")
        if reference is not None and pr_auc < reference - t["R7_pr_auc_below_validation"]:
            perf_fired = True
            alerts.append(Alert("R7", WARNING, f"PR-AUC {pr_auc} is {reference - pr_auc:.3f} below the champion's "
                                f"validation PR-AUC {reference}", pr_auc, round(reference - t["R7_pr_auc_below_validation"], 4),
                                "Schedule retraining on recent weeks"))
        baseline = perf.get("baseline_pr_auc")
        if baseline is not None and pr_auc < baseline:
            perf_fired = True
            alerts.append(Alert("R8", CRITICAL, f"PR-AUC {pr_auc} is below the rank-rule baseline {baseline} on the same rows",
                                pr_auc, baseline, "The model no longer earns deployment under its registry gate: serve the "
                                "rank rule and retrain"))
        gap = perf.get("calibration_gap")
        if gap is not None and abs(gap) > t["R9_calibration_gap"]:
            alerts.append(Alert("R9", WARNING, f"mean probability {perf.get('mean_probability')} vs survival rate "
                                f"{perf.get('survival_rate')}: gap {gap:+.3f}", gap, t["R9_calibration_gap"],
                                "Probabilities are used directly for promotion decisions: recalibrate or retrain"))
        lo, hi = t["R10_survival_rate"]
        rate = perf.get("survival_rate")
        if rate is not None and not lo <= rate <= hi:
            alerts.append(Alert("R10", WARNING, f"observed survival rate {rate} is outside {lo} to {hi}", rate, (lo, hi),
                                "Audience behaviour changed: review the training window"))

    # R6: prediction drift, escalated when performance also moved
    shift = pred.get("mean_shift")
    if pred.get("drifted") or (shift is not None and abs(shift) > t["R6_mean_probability_shift"]):
        level = CRITICAL if perf_fired else WARNING
        alerts.append(Alert("R6", level, f"prediction distribution drifted (distance {pred.get('score')}, mean shift "
                            f"{shift:+.3f})" if shift is not None else "prediction distribution drifted",
                            pred.get("score"), pred.get("threshold"),
                            "Compare with the feature drift report; if performance also dropped, retrain"))

    # R11, R12: pipeline-level values the weekly flow passes through
    z = pipeline.get("zero_runtime_share")
    if z is not None and z > t["R11_zero_runtime_share"]:
        alerts.append(Alert("R11", WARNING, f"{z:.1%} of post-switch rows have runtime 0 in the new snapshot", z,
                            t["R11_zero_runtime_share"], "Upstream field broken; cleaning recovers runtime from views"))
    m = pipeline.get("tmdb_match_rate")
    if m is not None and m < t["R12_tmdb_match_rate"]:
        alerts.append(Alert("R12", WARNING, f"TMDB match rate {m:.1%} is below {t['R12_tmdb_match_rate']:.0%}", m,
                            t["R12_tmdb_match_rate"], "Check the TMDB lookups and overrides; affects v1.1.0 features only"))

    alerts.sort(key=lambda a: (-LEVELS[a.level], a.rule))
    return alerts


def overall_level(alerts: list[Alert]) -> str:
    return max((a.level for a in alerts), key=LEVELS.get, default="OK")


# --------------------------------------------------------------------------------------------
# Recording and notifying
# --------------------------------------------------------------------------------------------
def write_alert_log(path: Path | str, summary: dict, alerts: list[Alert]) -> None:
    """Append one JSON line per alert; a rerun of the same batch replaces its earlier lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    if path.exists():
        kept = [line for line in path.read_text().splitlines()
                if line.strip() and json.loads(line).get("batch_id") != summary["batch_id"]]
    new = [json.dumps({"batch_id": summary["batch_id"], "scenario": summary.get("scenario"),
                       "monitored_at": summary.get("monitored_at"), **asdict(a)}, default=str) for a in alerts]
    path.write_text("\n".join(kept + new) + ("\n" if kept or new else ""))


def notify_github(summary: dict, alerts: list[Alert], post=None) -> str | None:
    """Open a GitHub issue for CRITICAL alerts when GITHUB_TOKEN and GITHUB_REPO (owner/name) are set.

    Returns the issue URL, or None when nothing was sent (no token, no CRITICAL alert, or an error:
    a notification failure must never fail the monitoring step).
    """
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPO")
    critical = [a for a in alerts if a.level == CRITICAL]
    if not (token and repo and critical):
        return None
    if post is None:
        import requests

        post = requests.post
    rows = "\n".join(f"| {a.rule} | {a.level} | {a.message} | {a.action} |" for a in alerts)
    body = (f"Monitoring batch `{summary['batch_id']}` (scenario: {summary.get('scenario')}) raised "
            f"{len(critical)} CRITICAL alert(s).\n\n| Rule | Level | Finding | Action |\n|---|---|---|---|\n{rows}\n")
    try:
        r = post(f"https://api.github.com/repos/{repo}/issues",
                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                 json={"title": f"[monitoring] CRITICAL: {summary['batch_id']}", "body": body, "labels": ["monitoring"]},
                 timeout=30)
        if r.status_code >= 300:
            logger.warning("GitHub issue not created (%s): %s", r.status_code, r.text[:200])
            return None
        return r.json().get("html_url")
    except Exception as exc:  # noqa: BLE001  notifications are best effort
        logger.warning("GitHub issue not created: %s", exc)
        return None
