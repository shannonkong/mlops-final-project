"""The weekly pipeline as one Prefect flow: new Netflix data in, retrained (and maybe registered) model out.

Steps, in order (each is a Prefect task, so the UI shows which one failed and its logs):
    1. ingest     download this week's Netflix Top 10 snapshot to data/raw/ (retries: network)
    2. tmdb       look up new titles on TMDB -> data/external/tmdb_titles.parquet (retries: network)
                  skipped with a warning if there's no TMDB_API_KEY
    3. prepare    validate -> clean -> features -> time split -> baseline -> data/processed/
    4. dvc        dvc add the raw, TMDB and processed data, then dvc push (retries: network)
    5. train      FLAML search + MLflow tracking + registry gate (src/train.py)
    6. monitor    Evidently drift and performance reports on the newest scored batch (src/monitor.py),
                  plus the pipeline-level alert rules (zero runtimes, TMDB match rate)
    7. report     a summary table in the Prefect UI (Artifacts tab)

Netflix publishes the Top 10 on Tuesdays, so the schedule runs every Tuesday at noon Chicago time.

Usage (from the repo root, with the MLflow server running):
    python -m flows.weekly_flow                    # run once now
    python -m flows.weekly_flow --no-dvc           # run once, without dvc add/push
    python -m flows.weekly_flow --time-budget 300  # longer model search
    python -m flows.weekly_flow --serve            # register the weekly schedule and wait for runs

To see runs in the Prefect UI, start a server in another terminal first:
    prefect server start
    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api   # once
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.schedules import Cron

from src import ingest as ingest_mod
from src import prepare as prepare_mod
from src import tmdb as tmdb_mod
from src.ingest import REPO_ROOT

SCHEDULE = Cron("0 12 * * 2", timezone="America/Chicago")  # Tuesdays, 12:00
DEPLOYMENT_NAME = "weekly"
# Everything the flow writes that DVC versions. Git only gets the small .dvc pointer files.
DVC_TARGETS = ["data/raw", "data/external/tmdb_titles.parquet", "data/processed"]
MONITOR_MODULE = "src.monitor"


# =============================================================================
# Tasks
# =============================================================================


@task(name="ingest", retries=2, retry_delay_seconds=60)
def ingest_task(source: str | None = None) -> str:
    """This week's snapshot (reused if it was already downloaded today)."""
    path = ingest_mod.ingest(source=source)
    get_run_logger().info("Snapshot: %s", path.name)
    return str(path)


@task(name="tmdb", retries=2, retry_delay_seconds=120)
def tmdb_task(raw_path: str) -> dict | None:
    """Look up titles TMDB hasn't seen yet. Cached responses make reruns cheap."""
    logger = get_run_logger()
    if not os.getenv("TMDB_API_KEY"):
        logger.warning("No TMDB_API_KEY in .env: skipping TMDB (prepare uses the existing titles table, if any)")
        return None
    raw = ingest_mod.load_raw(raw_path)
    existing = pd.read_parquet(tmdb_mod.TITLES_PATH) if tmdb_mod.TITLES_PATH.exists() else None
    client = tmdb_mod.TMDBClient(cache_dir=Path(os.getenv("TMDB_CACHE_DIR", tmdb_mod.CACHE_DIR)))
    table = tmdb_mod.update_titles_table(
        raw, existing, client, validate=False, overrides=tmdb_mod.load_overrides()
    )
    table = tmdb_mod.save_table(table, tmdb_mod.TITLES_PATH)  # Pandera check; a failed copy is kept if it fails
    summary = tmdb_mod.summarize(table)
    summary["new_requests"] = client.stats["network"]
    logger.info("TMDB: %d titles, %d new requests, match rate %s",
                len(table), client.stats["network"], summary["match_rate"])
    return summary


@task(name="prepare")
def prepare_task(raw_path: str, use_tmdb: bool = True) -> dict:
    """Validate, clean, build features, split and score the baseline. Stops the flow on bad data."""
    titles_path = tmdb_mod.TITLES_PATH if use_tmdb else None
    metadata = prepare_mod.prepare(raw_path=raw_path, titles_path=titles_path)
    get_run_logger().info("Train %d rows, holdout %d rows, baseline PR-AUC %s",
                          metadata["train"]["rows"], metadata["holdout"]["rows"],
                          metadata["baseline_train"]["pr_auc"])
    return metadata


def _run(cmd: list[str]) -> str:
    """Run a command in the repo root; raise with its error output if it fails."""
    done = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{done.stderr or done.stdout}")
    return done.stdout


@task(name="dvc add")
def dvc_add_task() -> list[str]:
    """Record the new data versions in the .dvc pointer files."""
    if shutil.which("dvc") is None:
        raise RuntimeError("dvc isn't installed here: run with --no-dvc, or install it (pip install dvc dvc-gdrive)")
    targets = [t for t in DVC_TARGETS if (REPO_ROOT / t).exists()]
    _run(["dvc", "add", *targets])
    get_run_logger().info(
        "Updated DVC pointers for %s. Commit the changed .dvc files with Git (on a branch, then a PR).", targets
    )
    return targets


@task(name="dvc push", retries=2, retry_delay_seconds=60)
def dvc_push_task() -> None:
    """Upload the new data versions to the Google Drive remote."""
    get_run_logger().info(_run(["dvc", "push"]).strip() or "dvc push: nothing new to upload")


def _run_training(time_budget: float, register: bool) -> dict:
    # Imported here so the flow loads quickly and tests can stand in for the (slow) model search
    from src import train

    return asdict(train.main(time_budget=time_budget, register=register))


@task(name="train", retries=1, retry_delay_seconds=60)
def train_task(time_budget: float, register: bool) -> dict:
    """FLAML search, MLflow logging and the registry gate (all in src/train.py)."""
    result = _run_training(time_budget, register)
    logger = get_run_logger()
    logger.info("Best %s: PR-AUC %.4f vs baseline %.4f", result["best_estimator"],
                result["model_score"], result["baseline_score"])
    if result["registered"]:
        r = result["registered"]
        logger.info("Registered %s v%s (semver %s) as @%s", r["name"], r["version"], r["semver"], r["alias"])
    else:
        logger.info("Not registered (didn't beat the baseline, or registering was off)")
    return result


def pipeline_signals(metadata: dict, tmdb_summary: dict | None) -> dict:
    """The two numbers only the flow knows, for the monitor's alert rules R11 and R12."""
    return {
        "zero_runtime_share": metadata.get("zero_runtime_share"),
        "tmdb_match_rate": tmdb_summary.get("match_rate") if tmdb_summary else None,
    }


@task(name="monitor")
def monitor_task(signals: dict | None = None) -> dict | None:
    """Run src/monitor.py on the newest scored batch; a no-op if the module is missing.

    The monitor reports ``status: skipped`` (not a failure) when there is no reference set or no
    scored batch, so a fresh clone still gets through the flow.
    """
    logger = get_run_logger()
    if importlib.util.find_spec(MONITOR_MODULE) is None:
        logger.info("No %s: monitoring step skipped", MONITOR_MODULE)
        return None
    module = importlib.import_module(MONITOR_MODULE)
    if not hasattr(module, "main"):
        logger.warning("%s has no main(): monitoring step skipped", MONITOR_MODULE)
        return None
    result = module.main(pipeline=signals or {})
    if result.get("status") == "ok":
        logger.info("Monitoring: batch %s, alert level %s (%s)", result["batch_id"], result["alert_level"], result["alerts"])
    else:
        logger.warning("Monitoring skipped: %s", result.get("reason"))
    return result


# =============================================================================
# Report
# =============================================================================


def monitoring_line(monitoring: dict | None) -> str:
    """One cell for the report table from what monitor_task returned."""
    if not monitoring:
        return "skipped (no src/monitor.py)"
    if monitoring.get("status") != "ok":
        return f"skipped ({monitoring.get('reason', 'no reason given')})"
    return (f"batch {monitoring['batch_id']}: alert level **{monitoring['alert_level']}**, "
            f"{monitoring['drifted_features']} features drifted, PR-AUC {monitoring['pr_auc']}, "
            f"alerts: {monitoring['alerts']}")


def build_report(metadata: dict, tmdb_summary: dict | None, train_result: dict | None, monitoring) -> str:
    """Markdown summary of one run, shown in the Prefect UI's Artifacts tab."""
    def span(part: str) -> str:
        info = metadata[part]
        return f"{info['rows']:,} ({info['weeks'][0]} to {info['weeks'][1]})"

    rows = [
        ("Snapshot", metadata["source_snapshot"]),
        ("Training rows", span("train")),
        ("Holdout rows", span("holdout")),
        ("Rank baseline PR-AUC (all training weeks)", metadata["baseline_train"]["pr_auc"]),
    ]
    if tmdb_summary:
        rows.append(("TMDB titles / match rate / new requests",
                     f"{tmdb_summary['titles']:,} / {tmdb_summary['match_rate']} / {tmdb_summary['new_requests']:,}"))
    if metadata.get("tmdb"):
        rows.append(("Weekly rows with a TMDB match", f"{metadata['tmdb']['rows_matched']:.1%}"))
    if train_result:
        rows += [
            ("Best model", train_result["best_estimator"]),
            ("Validation PR-AUC: model vs baseline (same weeks)",
             f"{train_result['model_score']:.4f} vs {train_result['baseline_score']:.4f}"),
            ("MLflow run", train_result["run_id"]),
        ]
        r = train_result["registered"]
        rows.append(("Registry gate", f"registered v{r['version']} (semver {r['semver']}) as @{r['alias']}"
                     if r else "not registered"))
    else:
        rows.append(("Training", "skipped"))
    rows.append(("Monitoring", monitoring_line(monitoring)))
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return f"# Weekly pipeline run\n\n| Step | Result |\n|---|---|\n{table}\n"


# =============================================================================
# The flow
# =============================================================================


@flow(name="netflix-top10-weekly")
def weekly_flow(
    source: str | None = None,
    use_tmdb: bool = True,
    push_to_dvc: bool = True,
    train_model: bool = True,
    time_budget: float = 60,
    register_model: bool = True,
) -> dict:
    """ingest -> tmdb -> prepare -> dvc -> train -> monitor -> report.

    ``source``: a local .xlsx to use instead of downloading (e.g. for a demo).
    """
    load_dotenv(REPO_ROOT / ".env")  # TMDB_API_KEY, MLFLOW_TRACKING_URI, ... (real env vars win)

    raw_path = ingest_task(source)
    tmdb_summary = tmdb_task(raw_path) if use_tmdb else None
    metadata = prepare_task(raw_path, use_tmdb)
    if push_to_dvc:
        dvc_add_task()
        dvc_push_task()
    train_result = train_task(time_budget, register_model) if train_model else None
    monitoring = monitor_task(pipeline_signals(metadata, tmdb_summary))

    report = build_report(metadata, tmdb_summary, train_result, monitoring)
    create_markdown_artifact(key="weekly-report", markdown=report, description="Summary of this week's run")
    return {"metadata": metadata, "tmdb": tmdb_summary, "train": train_result, "monitoring": monitoring}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the weekly pipeline once, or serve it on a schedule.")
    parser.add_argument("--serve", action="store_true", help="Register the weekly schedule and wait for runs")
    parser.add_argument("--source", help="Local .xlsx to use instead of downloading")
    parser.add_argument("--no-tmdb", action="store_true", help="Skip TMDB (v1.0.0 features only)")
    parser.add_argument("--no-dvc", action="store_true", help="Skip dvc add / dvc push")
    parser.add_argument("--no-train", action="store_true", help="Stop after preparing the data")
    parser.add_argument("--no-register", action="store_true", help="Train and log, but never register")
    parser.add_argument("--time-budget", type=float, default=60, help="Model search time in seconds")
    args = parser.parse_args()

    params = {
        "source": args.source,
        "use_tmdb": not args.no_tmdb,
        "push_to_dvc": not args.no_dvc,
        "train_model": not args.no_train,
        "time_budget": args.time_budget,
        "register_model": not args.no_register,
    }
    if args.serve:
        weekly_flow.serve(name=DEPLOYMENT_NAME, schedules=[SCHEDULE], parameters=params)
    else:
        weekly_flow(**params)


if __name__ == "__main__":
    main()
