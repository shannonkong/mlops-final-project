"""Drift scenarios: controlled corruptions of the holdout, one function each (Phase 6).

Each API-level scenario takes the narrowed holdout table (id columns + the 12 features + the label,
as ``monitoring.validate_holdout.load_holdout`` returns it) and returns a modified copy of the same
length. ``python -m monitoring.validate_holdout --scenario <name>`` applies one before sending the
rows to the API, so every scenario is tested through the real deployed service, and
``python -m src.monitor`` then reports what the monitoring layer sees.

Each scenario stands for a failure a streaming programming team could really meet. Which layer is
expected to catch it is in monitoring/PLAN.md, section 5; what actually caught it is in section 7.3.

API-level scenarios (``SCENARIOS``)
    break_lag_join       the week-over-week join fails (e.g. Netflix reformats season titles), so every
                         title looks new: on_list_last_week 0, prev_rank 11, rank_change, hours_change 0.
                         All values valid. Expected: data drift + prediction drift + PR-AUC collapse.
    swap_list_flags      is_tv and is_english exchanged (a broken list-name mapping in ingest). The
                         marginal distributions are unchanged, so only performance can see it.
    hours_to_views       Netflix publishes views instead of hours (as it did in June 2023) and the
                         pipeline treats them as hours: hours / runtime, with a realistic per-title
                         runtime. log_hours, hours_vs_cutoff and list_share all move; ranks don't.
    rank_out_of_bounds   an 11th title in every fourth week: weekly_rank 11. Expected: 422 for those weeks.
    rename_column        weekly_rank arrives as "rank" (a schema change). Expected: 422 for every week.
    inject_nan           a missing hours_change in every second week. Expected: 422 for those weeks.

Raw-level scenarios (``RAW_SCENARIOS``) never reach the API: they corrupt a raw Netflix snapshot and
are caught (or not) by ``src.validate`` inside the pipeline. Run them with:
    python -m monitoring.corrupt --raw zero_runtimes
    python -m monitoring.corrupt --raw unseen_category

Contract for an API-level scenario function:
    - never change the row count or the row order (rows stay aligned with the original table,
      which is how labels and the rank baseline are matched back after scoring)
    - may change feature values, rename or drop a feature column, or add a column
    - must not touch the id columns (week, category, title_key) or the label
"""

from __future__ import annotations

import argparse
import logging
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

Scenario = Callable[[pd.DataFrame], pd.DataFrame]
SEED = 42

# Typical Netflix runtimes in hours from the EDA (films: mean 1.85, sd 0.36; TV seasons: median 5.2,
# heavy right tail). Used by hours_to_views to turn hours into views the way Netflix defines them.
FILM_RUNTIME = (1.85, 0.36)  # normal, hours
TV_RUNTIME_LOG = (np.log(5.2), 0.6)  # log-normal, hours
MIN_RUNTIME = 0.45  # shortest runtime in the data


# --------------------------------------------------------------------------------------------
# A, B, C: valid values, wrong meaning (only monitoring can catch these)
# --------------------------------------------------------------------------------------------
def break_lag_join(df: pd.DataFrame) -> pd.DataFrame:
    """Every title looks new: the four 'last week' features take their not-on-the-list values."""
    out = df.copy()
    out["on_list_last_week"] = np.int64(0)
    out["prev_rank"] = np.int64(11)
    out["rank_change"] = (11 - out["weekly_rank"]).astype("int64")
    out["hours_change"] = 0.0
    return out


def swap_list_flags(df: pd.DataFrame) -> pd.DataFrame:
    """is_tv and is_english exchanged: a TV (English) title now looks like a Film (Non-English) one."""
    out = df.copy()
    out["is_tv"], out["is_english"] = df["is_english"].to_numpy(), df["is_tv"].to_numpy()
    return out


def hours_to_views(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Hours viewed replaced by views (hours / runtime), then the hours features rebuilt from them.

    Netflix defines views = hours viewed / runtime. If the published metric changed and the pipeline
    kept reading the column as hours, every hours-based feature would shift: ``log_hours`` by about
    log(runtime), and ``hours_vs_cutoff`` and ``list_share`` by the spread of runtimes inside a list.
    Runtimes are drawn per title from the EDA's film and TV distributions (seeded, so repeatable).
    """
    out = df.copy()
    rng = np.random.default_rng(seed)
    is_tv = out["is_tv"].to_numpy() == 1
    runtime = np.where(
        is_tv,
        np.exp(rng.normal(TV_RUNTIME_LOG[0], TV_RUNTIME_LOG[1], len(out))),
        rng.normal(FILM_RUNTIME[0], FILM_RUNTIME[1], len(out)),
    ).clip(MIN_RUNTIME, None)
    hours = np.expm1(out["log_hours"].to_numpy())  # undo log1p
    views = hours / runtime

    out["log_hours"] = np.log1p(views)
    group = out.groupby(["week", "category"])["log_hours"]
    out["hours_vs_cutoff"] = (out["log_hours"] - group.transform("min")).clip(lower=0.0)
    out["list_share"] = views / pd.Series(views, index=out.index).groupby([out["week"], out["category"]]).transform("sum")
    return out


# --------------------------------------------------------------------------------------------
# D1-D3: values the schema forbids (the API must refuse them)
# --------------------------------------------------------------------------------------------
def rank_out_of_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """An 11th rank in every fourth week: the rank-10 rows of those weeks become rank 11."""
    out = df.copy()
    weeks = np.sort(out["week"].unique())
    hit = out["week"].isin(weeks[::4]) & (out["weekly_rank"] == 10)
    out.loc[hit, "weekly_rank"] = np.int64(11)
    return out


def rename_column(df: pd.DataFrame) -> pd.DataFrame:
    """The upstream feature table calls the rank column 'rank'."""
    return df.rename(columns={"weekly_rank": "rank"})


def inject_nan(df: pd.DataFrame) -> pd.DataFrame:
    """hours_change is missing for one title in every second week."""
    out = df.copy()
    weeks = np.sort(out["week"].unique())
    first_row_of_week = out.groupby("week").head(1).index
    hit = out.index.isin(first_row_of_week) & out["week"].isin(weeks[::2])
    out.loc[hit, "hours_change"] = np.nan
    return out


SCENARIOS: dict[str, Scenario] = {
    "break_lag_join": break_lag_join,
    "swap_list_flags": swap_list_flags,
    "hours_to_views": hours_to_views,
    "rank_out_of_bounds": rank_out_of_bounds,
    "rename_column": rename_column,
    "inject_nan": inject_nan,
}

# One line each, for the dashboard and the README.
DESCRIPTIONS = {
    "clean": "The untouched holdout: the baseline every scenario is compared with.",
    "break_lag_join": "Week-over-week join broken: every title looks new (4 features, all valid values).",
    "swap_list_flags": "is_tv and is_english swapped: marginals unchanged, meaning wrong.",
    "hours_to_views": "Hours replaced by views (the June 2023 metric switch, repeated): hours features shift.",
    "rank_out_of_bounds": "weekly_rank 11 in every fourth week: schema violation.",
    "rename_column": "weekly_rank renamed to rank: schema change.",
    "inject_nan": "NaN hours_change in every second week: missing value.",
}


def apply(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Run one registered scenario on a copy of ``frame``; unknown names list the choices."""
    if name not in SCENARIOS:
        choices = ", ".join(sorted(SCENARIOS)) or "(none registered yet)"
        raise KeyError(f"Unknown scenario {name!r}. Choices: {choices}")
    out = SCENARIOS[name](frame.copy())
    if len(out) != len(frame):
        raise ValueError(f"Scenario {name!r} changed the row count ({len(frame)} -> {len(out)})")
    return out


# --------------------------------------------------------------------------------------------
# P1, P2: raw snapshot corruptions, caught by Pandera in the pipeline
# --------------------------------------------------------------------------------------------
def zero_runtimes(raw: pd.DataFrame, share: float = 0.10, seed: int = SEED) -> pd.DataFrame:
    """Runtime 0 on ``share`` of the rows after the metric switch: a broken upstream field."""
    from src.validate import METRIC_SWITCH

    out = raw.copy()
    after = out.index[out["week"] >= METRIC_SWITCH]
    hit = np.random.default_rng(seed).choice(after, size=int(len(after) * share), replace=False)
    out.loc[hit, "runtime"] = 0.0
    return out


def unseen_category(raw: pd.DataFrame) -> pd.DataFrame:
    """A fifth list appears: the newest week's Films (Non-English) rows are relabelled 'Films (Spanish)'."""
    out = raw.copy()
    newest = out["week"] == out["week"].max()
    out.loc[newest & (out["category"] == "Films (Non-English)"), "category"] = "Films (Spanish)"
    return out


RAW_SCENARIOS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "zero_runtimes": zero_runtimes,
    "unseen_category": unseen_category,
}


def run_raw_scenario(name: str, raw: pd.DataFrame) -> dict:
    """Corrupt a raw snapshot and run it through ``src.validate``; report what Pandera did.

    Returns {"scenario", "outcome": "rejected" | "warned" | "passed", "detail"}.
    """
    from pandera.errors import SchemaErrors

    from src.validate import validate

    corrupted = RAW_SCENARIOS[name](raw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            validate(corrupted)
        except SchemaErrors as exc:
            failures = exc.failure_cases
            checks = sorted(set(failures["check"].astype(str))) if "check" in failures else []
            return {"scenario": name, "outcome": "rejected", "detail": f"{len(failures)} failing cases; checks: {checks}"}
    messages = [str(w.message) for w in caught if "zero_runtime" in str(w.message) or "Check" in str(w.message)]
    if messages:
        return {"scenario": name, "outcome": "warned", "detail": messages[0][:300]}
    return {"scenario": name, "outcome": "passed", "detail": "no validation error or warning"}


def main() -> None:
    parser = argparse.ArgumentParser(description="List the API-level scenarios, or run a raw-level one through src.validate.")
    parser.add_argument("--raw", choices=sorted(RAW_SCENARIOS), help="Raw snapshot scenario to validate")
    args = parser.parse_args()
    if args.raw:
        from src.ingest import latest_snapshot, load_raw

        path = latest_snapshot()
        result = run_raw_scenario(args.raw, load_raw(path))
        print(f"Snapshot: {path.name}")
        print(f"Scenario: {result['scenario']}\nOutcome:  {result['outcome']}\nDetail:   {result['detail']}")
    else:
        for name, text in DESCRIPTIONS.items():
            print(f"{name:20s} {text}")


if __name__ == "__main__":
    main()
