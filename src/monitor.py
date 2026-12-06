"""Phase 5: monitoring. Compare a batch of predictions against the training reference with Evidently.

What runs for one batch (a scored table from monitoring/validate_holdout.py, or in production
the newest week's predictions):

    1. data drift         each of the 11 monitored features vs the reference: Wasserstein distance
                          (normalised) for numeric columns, Jensen-Shannon distance for categorical
                          ones, drifted when the distance is above 0.1. ``week_of_year`` is shown
                          but never counted: any 20-week batch is a narrow slice of the calendar
                          and would always "drift" against years of reference.

The reference window. The reference file holds every training week, but comparisons use only the
weeks since Netflix's June 2023 metric switch (``REFERENCE_START``): hours viewed have trended down
over five years and the pre-switch rows describe a different measurement regime, so against the
full history the clean holdout itself looks drifted on the hours features. The post-switch window
is "normal" as the service experiences it today, and every row in it has an out-of-fold prediction.
    2. prediction drift   the survival probability vs the champion's out-of-fold probabilities
    3. performance        when the batch has labels: PR-AUC (the project metric), ROC-AUC, log loss,
                          the rank-rule baseline on the same rows, survival rate, calibration
    4. invariants         facts that hold for every real week by construction: each list has ranks
                          1-10 exactly once, and the four lists are balanced. A break is a pipeline
                          bug, not drift.
    5. alerts             the rules in src/alerts.py read the numbers above and decide the tier
                          (NOTICE, WARNING, CRITICAL); CRITICAL can open a GitHub issue.

Outputs (monitoring/reports/, ignored by Git):
    <batch_id>/data_drift.html, prediction_drift.html, performance.html   Evidently reports
    <batch_id>/summary.json          every number above, read by the alert rules and the dashboard
    history.parquet                  one row per batch, for the dashboard's time series
    alerts.jsonl                     one line per fired alert rule

Usage (from the repo root):
    python -m src.monitor                       # newest scored batch in monitoring/logs/scored/
    python -m src.monitor --batch <path.parquet>

The Prefect flow calls ``main()`` with no arguments after the weekly training step.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src import alerts as alert_rules
from src.baseline import rank_score
from src.features import FEATURE_COLUMNS, LABEL
from src.ingest import REPO_ROOT
from src.validate import METRIC_SWITCH

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------
# Evidently + pandas 3 compatibility
# --------------------------------------------------------------------------------------------
def _patch_pandas_for_evidently() -> None:
    """Restore a private pandas 2 helper that Evidently 0.7 still imports.

    pandas 3 removed ``pandas.core.dtypes.common.infer_dtype_from_object`` and Evidently 0.7.23
    (the newest release) fails at import without it. The project is pinned to pandas 3.1.2 because
    the champion was trained and is served with it, so instead of downgrading pandas the helper is
    put back here: it returns the numpy scalar type for a dtype-like object, which is all Evidently
    uses it for. Remove this once Evidently supports pandas 3.
    """
    from pandas.core.dtypes import common

    if hasattr(common, "infer_dtype_from_object"):
        return

    def infer_dtype_from_object(dtype):
        if isinstance(dtype, type) and issubclass(dtype, np.generic):
            return dtype
        try:
            return pd.api.types.pandas_dtype(dtype).type
        except TypeError:
            return np.dtype(dtype).type

    common.infer_dtype_from_object = infer_dtype_from_object


_patch_pandas_for_evidently()

from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import ClassificationPreset, DataDriftPreset

# --------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------
REFERENCE_PATH = REPO_ROOT / "monitoring" / "reference" / "reference.parquet"
SCORED_DIR = REPO_ROOT / "monitoring" / "logs" / "scored"
REPORTS_DIR = REPO_ROOT / "monitoring" / "reports"
HISTORY_PATH = REPORTS_DIR / "history.parquet"
ALERTS_PATH = REPORTS_DIR / "alerts.jsonl"

PREDICTION = "survival_probability"
REFERENCE_START = METRIC_SWITCH  # compare against weeks from here on (see module docstring)
EXCLUDED_FROM_DRIFT = ["week_of_year"]  # measured and shown, never counted (see module docstring)
MONITORED_COLUMNS = [c for c in FEATURE_COLUMNS if c not in EXCLUDED_FROM_DRIFT]
NUMERIC_COLUMNS = ["log_hours", "hours_change", "hours_vs_cutoff", "list_share", "weeks_in_top_10"]
CATEGORICAL_COLUMNS = [c for c in FEATURE_COLUMNS if c not in NUMERIC_COLUMNS]  # ranks, flags, week_of_year
NUMERIC_METHOD, NUMERIC_THRESHOLD = "wasserstein", 0.1  # normalised distance; drift if above
CATEGORICAL_METHOD, CATEGORICAL_THRESHOLD = "jensenshannon", 0.1
PREDICTION_METHOD, PREDICTION_THRESHOLD = "wasserstein", 0.1


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def load_reference(path: Path | str = REFERENCE_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No reference set at {path}. Run: python -m monitoring.build_reference")
    return pd.read_parquet(path)


def newest_scored_batch(scored_dir: Path | str = SCORED_DIR) -> Path:
    """The most recent scored table (names start with a UTC timestamp, so sorting by name works)."""
    files = sorted(Path(scored_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No scored batch in {scored_dir}. Run: python -m monitoring.validate_holdout")
    return files[-1]


def _data_definition(with_labels: bool) -> DataDefinition:
    classification = [BinaryClassification(target=LABEL, prediction_probas=PREDICTION)] if with_labels else []
    return DataDefinition(
        numerical_columns=NUMERIC_COLUMNS + [PREDICTION],
        categorical_columns=CATEGORICAL_COLUMNS,
        classification=classification,
    )


def _dataset(df: pd.DataFrame, with_labels: bool) -> Dataset:
    cols = FEATURE_COLUMNS + [PREDICTION] + ([LABEL] if with_labels else [])
    frame = df[cols].copy()
    if with_labels:
        frame[LABEL] = frame[LABEL].astype(int)
    return Dataset.from_pandas(frame, data_definition=_data_definition(with_labels))


# --------------------------------------------------------------------------------------------
# Reading Evidently's results
# --------------------------------------------------------------------------------------------
def _metric_records(snapshot) -> list[dict]:
    """Flatten a snapshot into [{type, column, value, config}] so values can be looked up by name."""
    records = []
    for m in snapshot.dict()["metrics"]:
        cfg = m.get("config", {})
        records.append({"type": cfg.get("type", "").split(":")[-1], "column": cfg.get("column"),
                        "value": m.get("value"), "config": cfg})
    return records


def column_drift(snapshot, columns: list[str], thresholds: dict[str, float]) -> dict[str, dict]:
    """Per-column drift score and flag from a report that contains a ValueDrift per column."""
    scores = {r["column"]: r["value"] for r in _metric_records(snapshot) if r["type"] == "ValueDrift"}
    out = {}
    for c in columns:
        score = scores.get(c)
        score = None if score is None or not np.isfinite(score) else float(score)
        out[c] = {"score": None if score is None else round(score, 4), "threshold": thresholds[c],
                  "drifted": bool(score is not None and score > thresholds[c])}
    return out


# --------------------------------------------------------------------------------------------
# Measurements that don't need Evidently
# --------------------------------------------------------------------------------------------
def performance(df: pd.DataFrame) -> dict:
    """Model and rank-baseline quality on the labeled, scored rows of ``df``."""
    rows = df.dropna(subset=[PREDICTION, LABEL])
    y = rows[LABEL].astype(int)
    p = rows[PREDICTION].astype(float).clip(1e-6, 1 - 1e-6)
    if len(rows) == 0 or y.nunique() < 2:
        return {"rows": len(rows)}
    out = {
        "rows": len(rows),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "baseline_pr_auc": round(float(average_precision_score(y, rank_score(rows))), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "survival_rate": round(float(y.mean()), 4),
        "mean_probability": round(float(p.mean()), 4),
    }
    out["calibration_gap"] = round(out["mean_probability"] - out["survival_rate"], 4)
    out["pr_auc_lift_over_baseline"] = round(out["pr_auc"] - out["baseline_pr_auc"], 4)
    return out


def invariants(df: pd.DataFrame) -> dict:
    """Facts true of every real week: balanced lists and each rank used equally often."""
    rank_share = df["weekly_rank"].value_counts(normalize=True)
    return {
        "mean_is_tv": round(float(df["is_tv"].mean()), 4),
        "mean_is_english": round(float(df["is_english"].mean()), 4),
        "rank_share_min": round(float(rank_share.min()), 4),
        "rank_share_max": round(float(rank_share.max()), 4),
        "ranks_present": int(rank_share.size),
    }


# --------------------------------------------------------------------------------------------
# One batch
# --------------------------------------------------------------------------------------------
def run(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    batch_id: str,
    out_dir: Path | str = REPORTS_DIR,
    scenario: str = "clean",
    extra: dict | None = None,
    history_path: Path | str | None = None,
    reference_start: pd.Timestamp | None = REFERENCE_START,
) -> dict:
    """Measure one batch against the reference, save the reports, return (and save) the summary.

    ``current`` is a scored table (features + survival_probability, optionally the label and a
    ``rejected`` column). Rejected rows carry no prediction and are left out of every comparison;
    their share is reported. ``extra`` is merged into the summary (e.g. the validation PR-AUC the
    scoring script read from MLflow). ``history_path`` defaults to <out_dir>/history.parquet.
    ``reference_start`` keeps only reference weeks from that date (None: use every row).
    """
    out_dir = Path(out_dir)
    batch_dir = out_dir / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    history_path = Path(history_path) if history_path else out_dir / "history.parquet"

    rejected_share = float(current["rejected"].mean()) if "rejected" in current else 0.0
    cur = current[~current["rejected"]] if "rejected" in current else current
    cur = cur.dropna(subset=[PREDICTION])
    ref = reference
    if reference_start is not None and "week" in reference:
        ref = reference[reference["week"] >= pd.Timestamp(reference_start)]
    ref_pred = ref.dropna(subset=[PREDICTION])  # the earliest weeks have no out-of-fold prediction
    with_labels = LABEL in cur and cur[LABEL].notna().all() and cur[LABEL].nunique() == 2

    summary = {
        "batch_id": batch_id,
        "scenario": scenario,
        "monitored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": len(current),
        "rows_scored": len(cur),
        "rejected_share": round(rejected_share, 4),
        "reference_rows": len(ref),
        "reference_rows_total": len(reference),
        "reference_window": [str(ref["week"].min().date()), str(ref["week"].max().date())] if "week" in ref else None,
        "weeks": [str(current["week"].min().date()), str(current["week"].max().date())] if "week" in current else None,
        "model_version": str(cur["model_version"].iloc[0]) if "model_version" in cur and len(cur) else None,
        "reports": {},
    }
    if len(cur) == 0:  # everything rejected: nothing to compare, but the batch is still recorded
        summary.update({"drift": None, "prediction_drift": None, "performance": None, "invariants": None})
        summary.update(extra or {})
        _finish(summary, batch_dir, history_path)
        return summary

    # 1. feature drift (all 12 features measured; week_of_year reported separately)
    thresholds = {c: (NUMERIC_THRESHOLD if c in NUMERIC_COLUMNS else CATEGORICAL_THRESHOLD) for c in FEATURE_COLUMNS}
    drift_report = Report([DataDriftPreset(columns=FEATURE_COLUMNS, method=NUMERIC_METHOD, cat_method=CATEGORICAL_METHOD,
                                           threshold=NUMERIC_THRESHOLD, cat_threshold=CATEGORICAL_THRESHOLD)])
    drift_snap = drift_report.run(_dataset(cur, False), _dataset(ref, False))
    per_column = column_drift(drift_snap, FEATURE_COLUMNS, thresholds)
    drifted = [c for c in MONITORED_COLUMNS if per_column[c]["drifted"]]
    summary["drift"] = {
        "columns": per_column,
        "monitored_columns": MONITORED_COLUMNS,
        "excluded_columns": EXCLUDED_FROM_DRIFT,
        "drifted_count": len(drifted),
        "drift_share": round(len(drifted) / len(MONITORED_COLUMNS), 4),
        "drifted_columns": drifted,
    }
    drift_snap.save_html(str(batch_dir / "data_drift.html"))
    summary["reports"]["data_drift"] = str(batch_dir / "data_drift.html")

    # 2. prediction drift
    pred_report = Report([ValueDrift(column=PREDICTION, method=PREDICTION_METHOD, threshold=PREDICTION_THRESHOLD)])
    pred_snap = pred_report.run(_dataset(cur, False), _dataset(ref_pred, False))
    pred = column_drift(pred_snap, [PREDICTION], {PREDICTION: PREDICTION_THRESHOLD})[PREDICTION]
    pred["mean_probability"] = round(float(cur[PREDICTION].mean()), 4)
    pred["reference_mean_probability"] = round(float(ref_pred[PREDICTION].mean()), 4)
    pred["mean_shift"] = round(pred["mean_probability"] - pred["reference_mean_probability"], 4)
    summary["prediction_drift"] = pred
    pred_snap.save_html(str(batch_dir / "prediction_drift.html"))
    summary["reports"]["prediction_drift"] = str(batch_dir / "prediction_drift.html")

    # 3. performance (needs labels)
    if with_labels:
        perf = performance(cur)
        perf["reference"] = performance(ref_pred)  # out-of-fold, so comparable to the batch
        perf_report = Report([ClassificationPreset()])
        perf_snap = perf_report.run(_dataset(cur, True), _dataset(ref_pred, True))
        perf_snap.save_html(str(batch_dir / "performance.html"))
        summary["reports"]["performance"] = str(batch_dir / "performance.html")
        summary["performance"] = perf
    else:
        summary["performance"] = None

    # 4. invariants
    summary["invariants"] = invariants(cur)
    summary["invariants"]["reference"] = invariants(ref)

    summary.update(extra or {})
    _finish(summary, batch_dir, history_path)
    logger.info("Batch %s: %d/%d features drifted (%s); prediction drift %s; PR-AUC %s; alert level %s",
                batch_id, len(drifted), len(MONITORED_COLUMNS), ", ".join(drifted) or "none",
                "yes" if pred["drifted"] else "no", (summary["performance"] or {}).get("pr_auc", "n/a"),
                summary["alert_level"])
    return summary


def _finish(summary: dict, batch_dir: Path, history_path: Path) -> None:
    """Apply the alert rules, then save everything (summary, history row, alert log, GitHub issue)."""
    fired = alert_rules.evaluate(summary)
    summary["alerts"] = [alert_rules.asdict(a) for a in fired]
    summary["alert_level"] = alert_rules.overall_level(fired)
    summary["alert_counts"] = {lvl: sum(a.level == lvl for a in fired) for lvl in (alert_rules.NOTICE, alert_rules.WARNING,
                                                                                  alert_rules.CRITICAL)}
    for a in fired:
        logger.log(logging.WARNING if a.level != alert_rules.NOTICE else logging.INFO, "%s %s: %s", a.level, a.rule, a.message)
    _save(summary, batch_dir, history_path)
    alert_rules.write_alert_log(history_path.with_name("alerts.jsonl"), summary, fired)
    url = alert_rules.notify_github(summary, fired)
    if url:
        summary["github_issue"] = url
        logger.warning("Opened GitHub issue %s", url)


def history_row(summary: dict) -> dict:
    """The flat line the dashboard plots for this batch."""
    drift, pred, perf, inv = (summary.get(k) or {} for k in ("drift", "prediction_drift", "performance", "invariants"))
    return {
        "batch_id": summary["batch_id"],
        "scenario": summary["scenario"],
        "monitored_at": summary["monitored_at"],
        "model_version": summary.get("model_version"),
        "rows": summary["rows"],
        "rows_scored": summary["rows_scored"],
        "rejected_share": summary["rejected_share"],
        "drifted_count": drift.get("drifted_count"),
        "drift_share": drift.get("drift_share"),
        "drifted_columns": ",".join(drift.get("drifted_columns", [])),
        "prediction_drift_score": pred.get("score"),
        "prediction_drifted": pred.get("drifted"),
        "mean_probability": pred.get("mean_probability"),
        "pr_auc": perf.get("pr_auc"),
        "baseline_pr_auc": perf.get("baseline_pr_auc"),
        "val_pr_auc_reference": summary.get("val_pr_auc_reference"),
        "survival_rate": perf.get("survival_rate"),
        "calibration_gap": perf.get("calibration_gap"),
        "mean_is_tv": inv.get("mean_is_tv"),
        "mean_is_english": inv.get("mean_is_english"),
        "rank_share_min": inv.get("rank_share_min"),
        "rank_share_max": inv.get("rank_share_max"),
        "alert_level": summary.get("alert_level"),
        "alerts": len(summary.get("alerts") or []),
        "alert_rules": ",".join(sorted({a["rule"] for a in summary.get("alerts") or []})),
    }


def _save(summary: dict, batch_dir: Path, history_path: Path) -> None:
    (batch_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    row = pd.DataFrame([history_row(summary)])
    if history_path.exists():
        old = pd.read_parquet(history_path)
        row = pd.concat([old[old["batch_id"] != summary["batch_id"]], row], ignore_index=True)  # rerun replaces
    row.to_parquet(history_path, index=False)


# --------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------
def monitor_batch(batch_path: Path | str, reference_path: Path | str = REFERENCE_PATH,
                  out_dir: Path | str = REPORTS_DIR, pipeline: dict | None = None) -> dict:
    """Run monitoring on one scored table written by monitoring/validate_holdout.py.

    ``pipeline`` carries values only the weekly flow knows (``zero_runtime_share``,
    ``tmdb_match_rate``); they are stored under ``summary["pipeline"]`` for rules R11 and R12.
    """
    batch_path = Path(batch_path)
    current = pd.read_parquet(batch_path)
    batch_id = str(current["batch_id"].iloc[0]) if "batch_id" in current else batch_path.stem
    scenario = str(current["scenario"].iloc[0]) if "scenario" in current else "clean"

    extra = {}
    sidecar = batch_path.with_name(f"{batch_path.stem}.summary.json")  # written by the scoring script
    if sidecar.exists():
        scoring = json.loads(sidecar.read_text())
        extra = {"val_pr_auc_reference": scoring.get("val_pr_auc_reference"),
                 "rejection_reasons": scoring.get("rejection_reasons", [])}
    if pipeline:
        extra["pipeline"] = {k: v for k, v in pipeline.items() if v is not None}
    return run(load_reference(reference_path), current, batch_id, out_dir, scenario, extra)


def main(scored_dir: Path | str = SCORED_DIR, reference_path: Path | str = REFERENCE_PATH,
         out_dir: Path | str = REPORTS_DIR, pipeline: dict | None = None) -> dict:
    """Monitor the newest scored batch. Called by the Prefect flow after training.

    ``pipeline`` is what the flow learned this week (zero-runtime share from prepare, TMDB match
    rate from the tmdb task); see ``monitor_batch``. If there is no reference set or no scored
    batch yet (a fresh clone before ``monitoring/build_reference.py`` and ``validate_holdout.py``
    have run), the step reports that it was skipped instead of failing the flow.
    """
    try:
        summary = monitor_batch(newest_scored_batch(scored_dir), reference_path, out_dir, pipeline)
    except FileNotFoundError as exc:
        logger.warning("Monitoring skipped: %s", exc)
        return {"status": "skipped", "reason": str(exc)}
    drift = summary.get("drift") or {}
    perf = summary.get("performance") or {}
    return {  # short form for the Prefect report table
        "status": "ok",
        "batch_id": summary["batch_id"],
        "drifted_features": f"{drift.get('drifted_count', 'n/a')}/{len(MONITORED_COLUMNS)}",
        "prediction_drift": (summary.get("prediction_drift") or {}).get("drifted"),
        "pr_auc": perf.get("pr_auc"),
        "rejected_share": summary["rejected_share"],
        "alert_level": summary["alert_level"],
        "alerts": ", ".join(f"{a['rule']} {a['level']}" for a in summary["alerts"]) or "none",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evidently drift and performance reports for one scored batch.")
    parser.add_argument("--batch", type=Path, help="Scored parquet (default: newest in monitoring/logs/scored/)")
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = monitor_batch(args.batch or newest_scored_batch(), args.reference, args.out)
    print(json.dumps({k: v for k, v in s.items() if k not in ("reports",)}, indent=2, default=str))
