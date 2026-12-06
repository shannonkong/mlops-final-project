"""Send the holdout through the deployed API and save a scored table that monitoring can read.

This is the "baseline validation" step of the brief: the 20 clean holdout weeks go through the
real prediction service, and the answers are checked against the labels and against the score
MLflow recorded for the champion. With ``--scenario`` the same path sends a corrupted copy of the
holdout (monitoring/corrupt.py), so the drift tests use exactly the same code.

Why a separate scored table? The API's own prediction log (one parquet file per request) has no
label and no week, so performance cannot be computed from it. This script keeps the week, the
title key, the label, the features *as sent* and the API's answer side by side.

How the rows are sent
    One request per holdout week, the way the weekly pipeline would call the service. A request
    that the API rejects (422: a value outside the schema, a renamed field, NaN) marks that week's
    rows as ``rejected`` with the reason and never stops the run: a rejection is a result, not an
    error. A 503 (no model loaded) is recorded the same way.

Outputs (monitoring/logs/scored/, ignored by Git)
    <batch_id>.parquet        one row per holdout row, see the column list in ``score``
    <batch_id>.summary.json   the numbers printed at the end (PR-AUC, baseline, rejections, ...)

Usage (from the repo root, with the API running):
    python -m monitoring.validate_holdout                      # clean holdout
    python -m monitoring.validate_holdout --scenario break_lag_join
    python -m monitoring.validate_holdout --api-url http://127.0.0.1:8010

The API address comes from --api-url, else the API_URL variable, else API_PORT in .env
(http://127.0.0.1:<API_PORT>), else http://127.0.0.1:8000.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.metrics import average_precision_score

from monitoring import corrupt
from src.baseline import rank_score
from src.features import FEATURE_COLUMNS, LABEL
from src.ingest import REPO_ROOT

logger = logging.getLogger(__name__)

HOLDOUT_PATH = REPO_ROOT / "data" / "processed" / "holdout.parquet"
SCORED_DIR = REPO_ROOT / "monitoring" / "logs" / "scored"
ID_COLUMNS = ["week", "category", "title_key"]  # identify a row; never sent as features
MODEL_NAME = "netflix-survival"
REQUEST_TIMEOUT = 120  # seconds; one week is 40 rows, so this is generous

# What one call of the API looks like to this module: items in, (status code, response body) out.
# Tests pass a function that calls the FastAPI app in-process instead of going over the network.
PostBatch = Callable[[str, list[dict]], tuple[int, object]]


# --------------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------------
def load_holdout(path: Path | str = HOLDOUT_PATH) -> pd.DataFrame:
    """The holdout narrowed to ids + the 12 features + the label, sorted by week, list and rank.

    ``holdout.parquet`` also holds raw, cleaning and TMDB columns; the API accepts only the 12
    v1.0.0 features, so everything else is dropped here (a scenario can then rename or drop a
    feature without extra columns getting in the way).
    """
    df = pd.read_parquet(path)
    df = df[ID_COLUMNS + FEATURE_COLUMNS + [LABEL]]
    return df.sort_values(["week", "category", "weekly_rank"], kind="stable").reset_index(drop=True)


def to_items(frame: pd.DataFrame) -> list[dict]:
    """Request items: every non-id, non-label column, plus ``title_key`` for the API's log.

    Going through JSON text turns NaN into null and numpy types into plain numbers, so the payload
    is exactly what an HTTP client would send.
    """
    payload_columns = [c for c in frame.columns if c not in ID_COLUMNS and c != LABEL]
    items = json.loads(frame[payload_columns].to_json(orient="records"))
    for item, key in zip(items, frame["title_key"], strict=True):
        item["title_key"] = key
    return items


# --------------------------------------------------------------------------------------------
# Calling the API
# --------------------------------------------------------------------------------------------
def post_batch(api_url: str, items: list[dict]) -> tuple[int, object]:
    """POST one batch; return the status code and the decoded body (text if it isn't JSON)."""
    response = requests.post(f"{api_url.rstrip('/')}/predict/batch", json={"items": items}, timeout=REQUEST_TIMEOUT)
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, response.text


def rejection_reason(status: int, body: object) -> str:
    """A short, human-readable reason for a failed request, e.g. '422 items.3.weekly_rank: ...'."""
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list) and detail:  # Pydantic's list of errors: show the first one
        first = detail[0]
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        msg = first.get("msg", "")
        more = f" (+{len(detail) - 1} more)" if len(detail) > 1 else ""
        return f"{status} {loc}: {msg}{more}"
    return f"{status} {str(detail)[:200]}"


def score(frame: pd.DataFrame, api_url: str, post: PostBatch = post_batch) -> pd.DataFrame:
    """Send ``frame`` to the API one week at a time and return it with the answers attached.

    Added columns:
        survival_probability   the API's answer (NaN if the week was rejected)
        model_version          from the API's reply (None if rejected)
        rejected               True if the API refused the whole week's request
        rejection_reason       why (empty string if accepted)
    """
    out = frame.copy()
    out["survival_probability"] = float("nan")
    out["model_version"] = pd.array([None] * len(out), dtype="string")
    out["rejected"] = False
    out["rejection_reason"] = pd.array([""] * len(out), dtype="string")

    for week, group in frame.groupby("week", sort=True):
        status, body = post(api_url, to_items(group))
        if status == 200 and isinstance(body, dict):
            predictions = body["predictions"]
            if len(predictions) != len(group):  # should never happen: the API keeps the order
                raise RuntimeError(f"{week.date()}: sent {len(group)} rows, got {len(predictions)} predictions")
            out.loc[group.index, "survival_probability"] = [p["survival_probability"] for p in predictions]
            out.loc[group.index, "model_version"] = str(body["model_version"])
            logger.info("%s: %d rows scored", week.date(), len(group))
        else:
            reason = rejection_reason(status, body)
            out.loc[group.index, "rejected"] = True
            out.loc[group.index, "rejection_reason"] = reason
            logger.warning("%s: request rejected: %s", week.date(), reason)
    return out


# --------------------------------------------------------------------------------------------
# Checking the answers
# --------------------------------------------------------------------------------------------
def champion_val_pr_auc(model_version: str | None, model_name: str = MODEL_NAME) -> float | None:
    """The validation PR-AUC the training run recorded for this model version (a registry tag).

    Returns None if MLflow can't be reached or the version has no tag (e.g. the dummy model), so
    the comparison is skipped rather than failing the run.
    """
    if not model_version or not model_version.isdigit():
        return None
    try:
        from mlflow.tracking import MlflowClient

        tags = MlflowClient().get_model_version(model_name, model_version).tags
        return float(tags["val_pr_auc"]) if "val_pr_auc" in tags else None
    except Exception as exc:  # noqa: BLE001  a missing reference number must not fail the validation
        logger.warning("Could not read the champion's validation score from MLflow: %s", exc)
        return None


def summarize(scored: pd.DataFrame, original: pd.DataFrame, scenario: str, batch_id: str) -> dict:
    """The numbers that matter: how much was scored, how good it was, and how it compares.

    PR-AUC uses the rows the API accepted. The rank baseline is scored on the *original* ranks of
    those same rows (a scenario may have corrupted the rank that was sent), so the comparison is
    the business rule against the model on identical rows.
    """
    accepted = ~scored["rejected"]
    labeled = accepted & scored[LABEL].notna()
    y = scored.loc[labeled, LABEL].astype(int)
    probs = scored.loc[labeled, "survival_probability"].astype(float)
    versions = scored.loc[accepted, "model_version"].dropna().unique()
    model_version = str(versions[0]) if len(versions) else None
    two_classes = y.nunique() == 2

    summary = {
        "batch_id": batch_id,
        "scenario": scenario,
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": len(scored),
        "weeks": int(scored["week"].nunique()),
        "week_range": [str(scored["week"].min().date()), str(scored["week"].max().date())],
        "rejected_rows": int(scored["rejected"].sum()),
        "rejected_weeks": int(scored.loc[scored["rejected"], "week"].nunique()),
        "rejected_share": round(float(scored["rejected"].mean()), 4),
        "rejection_reasons": sorted(set(scored.loc[scored["rejected"], "rejection_reason"])),
        "model_version": model_version,
        "pr_auc": round(float(average_precision_score(y, probs)), 4) if two_classes else None,
        "baseline_pr_auc": (
            round(float(average_precision_score(y, rank_score(original.loc[labeled]))), 4) if two_classes else None
        ),
        "val_pr_auc_reference": champion_val_pr_auc(model_version),
        "survival_rate": round(float(y.mean()), 4) if len(y) else None,
        "mean_probability": round(float(probs.mean()), 4) if len(probs) else None,
    }
    if summary["survival_rate"] is not None and summary["mean_probability"] is not None:
        summary["calibration_gap"] = round(summary["mean_probability"] - summary["survival_rate"], 4)
    return summary


def print_summary(s: dict) -> None:
    ref = s["val_pr_auc_reference"]
    print(f"Batch:      {s['batch_id']}  (scenario: {s['scenario']})")
    print(f"Rows:       {s['rows']:,} in {s['weeks']} weeks, {s['week_range'][0]} to {s['week_range'][1]}")
    print(f"Rejected:   {s['rejected_rows']:,} rows in {s['rejected_weeks']} weeks ({s['rejected_share']:.1%})")
    for reason in s["rejection_reasons"][:5]:
        print(f"            {reason}")
    print(f"Model:      version {s['model_version']}")
    if s["pr_auc"] is not None:
        print(f"PR-AUC:     {s['pr_auc']:.4f}  (rank baseline on the same rows: {s['baseline_pr_auc']:.4f}; "
              f"champion's validation PR-AUC: {f'{ref:.4f}' if ref is not None else 'n/a'})")
        print(f"Calibration: mean probability {s['mean_probability']:.3f} vs survival rate {s['survival_rate']:.3f}")
    else:
        print("PR-AUC:     n/a (no accepted, labeled rows)")


# --------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------
def run(
    scenario: str = "clean",
    api_url: str = "http://127.0.0.1:8000",
    holdout_path: Path | str = HOLDOUT_PATH,
    out_dir: Path | str = SCORED_DIR,
    post: PostBatch = post_batch,
) -> tuple[Path, dict]:
    """Load, (corrupt,) send, save. Returns the parquet path and the summary dict."""
    original = load_holdout(holdout_path)
    frame = original.copy() if scenario == "clean" else corrupt.apply(scenario, original)

    batch_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{scenario}"
    scored = score(frame, api_url, post)
    scored.insert(0, "batch_id", batch_id)
    scored.insert(1, "scenario", scenario)
    scored["scored_at"] = pd.Timestamp(datetime.now(UTC))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{batch_id}.parquet"
    scored.to_parquet(path, index=False)

    summary = summarize(scored, original, scenario, batch_id)
    summary["path"] = str(path)
    (out_dir / f"{batch_id}.summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Saved %s", path)
    return path, summary


def default_api_url() -> str:
    """--api-url > API_URL > API_PORT from .env > the Compose default."""
    if os.getenv("API_URL"):
        return os.environ["API_URL"]
    return f"http://127.0.0.1:{os.getenv('API_PORT', '8000')}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Send the holdout through the prediction API and check the results.")
    parser.add_argument("--scenario", default="clean", help="clean (default) or a function name from monitoring/corrupt.py")
    parser.add_argument("--api-url", help="Prediction API, e.g. http://127.0.0.1:8010")
    parser.add_argument("--holdout", type=Path, default=HOLDOUT_PATH, help="Holdout table to send")
    parser.add_argument("--out", type=Path, default=SCORED_DIR, help="Folder for the scored table")
    parser.add_argument("--quiet", action="store_true", help="Only print the summary")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")  # API_PORT, MLFLOW_TRACKING_URI (real env vars win)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(levelname)s %(message)s")
    _, summary = run(args.scenario, args.api_url or default_api_url(), args.holdout, args.out)
    print()
    print_summary(summary)


if __name__ == "__main__":
    main()
