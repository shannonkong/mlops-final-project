"""Phase 2 in one command: raw snapshot -> validated, cleaned, labeled, split data + baseline.

Steps, in order:
    1. load_raw       read the newest snapshot in data/raw/ (ingest.py)
    2. validate       Pandera checks on the raw values; stops here if any rule breaks (validate.py)
    3. load titles    the TMDB titles table (data/external/tmdb_titles.parquet), checked by its own
                      Pandera schema; skipped with a warning if the file isn't there (run src.tmdb)
    4. clean          recover broken or missing runtimes and views (clean.py)
    5. build_features label + features (+ TMDB features), checked by Pandera schemas (features.py)
    6. time_split     last 20 weeks become the holdout, untouched until production validation
    7. rank_baseline  PR-AUC of the rank rule on the training weeks (baseline.py)
    8. save           data/processed/train.parquet, holdout.parquet, metadata.json

The saved tables hold both feature sets: ``feature_columns`` (v1.0.0) and
``tmdb_feature_columns`` (extra columns for v1.1.0 experiments), both listed in metadata.json.

metadata.json records which snapshot the data came from (name and MD5 hash),
row counts, date ranges, the feature list and the baseline score, so every
model trained later can be traced back to its exact data.

Usage (from the repo root):
    python -m src.ingest      # get this week's snapshot (optional)
    python -m src.tmdb        # look up new titles on TMDB (optional, recommended)
    python -m src.prepare     # build data/processed/
    python -m src.prepare --no-tmdb   # v1.0.0 features only
    dvc add data/processed    # version the outputs, then commit data/processed.dvc
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.baseline import rank_baseline
from src.clean import clean, runtime_source_summary
from src.features import FEATURE_COLUMNS, LABEL, TMDB_FEATURE_COLUMNS, build_features, time_split
from src.ingest import REPO_ROOT, latest_snapshot, load_raw
from src.tmdb import TITLES_PATH, titles_schema
from src.validate import validate, zero_runtime_share

logger = logging.getLogger(__name__)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
HOLDOUT_WEEKS = 20


def _md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _date_range(df) -> list[str]:
    return [str(df["week"].min().date()), str(df["week"].max().date())]


def load_titles(path: Path | str | None = TITLES_PATH) -> pd.DataFrame | None:
    """The TMDB titles table, validated; None (with a warning) if the file doesn't exist."""
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        logger.warning("No TMDB titles table at %s: building v1.0.0 features only (run python -m src.tmdb)", path)
        return None
    return titles_schema.validate(pd.read_parquet(path), lazy=True)


def _tmdb_summary(features: pd.DataFrame, titles: pd.DataFrame, path: Path) -> dict:
    return {
        "titles_file": path.name,
        "titles_md5": _md5(path),
        "titles_in_table": len(titles),
        # Share of weekly rows (not titles) with a trusted TMDB match
        "rows_matched": round(float(features["tmdb_matched"].mean()), 4),
        "rows_matched_by_list": {
            k: round(float(v), 4) for k, v in features.groupby("category")["tmdb_matched"].mean().items()
        },
    }


def prepare(
    raw_path: Path | str | None = None,
    processed_dir: Path = PROCESSED_DIR,
    holdout_weeks: int = HOLDOUT_WEEKS,
    titles_path: Path | str | None = TITLES_PATH,
) -> dict:
    """Run every Phase 2 step and save the outputs. Returns the metadata that was saved.

    ``titles_path=None`` skips TMDB (v1.0.0 features only).
    """
    raw_path = Path(raw_path) if raw_path else latest_snapshot()
    logger.info("Loading %s", raw_path.name)

    raw = load_raw(raw_path)
    validated = validate(raw)  # raises pandera.errors.SchemaErrors if the data breaks a rule
    titles = load_titles(titles_path)
    cleaned = clean(validated, titles)
    features = build_features(cleaned, titles=titles)  # validated again by the feature schemas
    train, holdout = time_split(features, holdout_weeks)
    baseline = rank_baseline(train)

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(processed_dir / "train.parquet", index=False)
    holdout.to_parquet(processed_dir / "holdout.parquet", index=False)

    metadata = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_snapshot": raw_path.name,
        "source_md5": _md5(raw_path),
        "holdout_weeks": holdout_weeks,
        "train": {"rows": len(train), "weeks": _date_range(train)},
        "holdout": {"rows": len(holdout), "weeks": _date_range(holdout)},
        "label": LABEL,
        "feature_columns": FEATURE_COLUMNS,
        "tmdb_feature_columns": TMDB_FEATURE_COLUMNS if titles is not None else [],
        "tmdb": _tmdb_summary(features, titles, Path(titles_path)) if titles is not None else None,
        "runtime_sources": {k: int(v) for k, v in runtime_source_summary(cleaned).items()},
        "zero_runtime_share": round(zero_runtime_share(validated), 4),  # read by the monitoring step (alert R11)
        "views_sources": {k: int(v) for k, v in cleaned["views_source"].value_counts().items()},
        "baseline_train": baseline,
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    logger.info("Saved train (%d rows) and holdout (%d rows) to %s", len(train), len(holdout), processed_dir)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/processed/ from the newest raw snapshot.")
    parser.add_argument("--raw", type=Path, help="Snapshot to use (default: newest in data/raw/)")
    parser.add_argument("--holdout-weeks", type=int, default=HOLDOUT_WEEKS)
    parser.add_argument("--titles", type=Path, default=TITLES_PATH, help="TMDB titles table")
    parser.add_argument("--no-tmdb", action="store_true", help="Skip TMDB: v1.0.0 features only")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    meta = prepare(raw_path=args.raw, holdout_weeks=args.holdout_weeks, titles_path=None if args.no_tmdb else args.titles)
    b = meta["baseline_train"]
    print(f"Source:   {meta['source_snapshot']}")
    print(f"Train:    {meta['train']['rows']:,} rows, {meta['train']['weeks'][0]} to {meta['train']['weeks'][1]}")
    print(f"Holdout:  {meta['holdout']['rows']:,} rows, {meta['holdout']['weeks'][0]} to {meta['holdout']['weeks'][1]}")
    print(f"Baseline: PR-AUC {b['pr_auc']} (random guessing: {b['positive_rate']})")
    print(f"Runtime:  {meta['runtime_sources']}")
    if meta["tmdb"]:
        print(f"TMDB:     {meta['tmdb']['rows_matched']:.1%} of weekly rows matched, "
              f"{len(meta['tmdb_feature_columns'])} extra feature columns")
    else:
        print("TMDB:     not used (v1.0.0 features only)")


if __name__ == "__main__":
    main()
