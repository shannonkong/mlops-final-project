"""Cleaning: repair known problems in validated data, without changing the raw values.

Runs after validation in the pipeline:
    ingest -> load_raw -> validate -> clean -> build_features -> ...

Runtime repair
--------------
Netflix's ``runtime`` is the total length of a film or of a whole TV season, in
hours. The EDA found 172 rows (all TV) where it's 0, which is wrong: e.g. a
40-episode drama at 45 minutes an episode should be about 30 hours. Those rows
still have ``weekly_views``, and Netflix defines views = hours viewed / runtime,
so runtime can be recovered as hours viewed / views.

Rather than overwrite ``runtime``, two columns are added, so it's always clear
where a number came from:

- ``runtime_filled``: best available runtime in hours
- ``runtime_source``: one of
    "netflix"               runtime as published (above 0)
    "derived_from_views"    hours viewed / weekly views, same row
    "same_title_other_week" Netflix's runtime for the same title in another week
    "tmdb"                  TMDB's runtime (only when the TMDB titles table is passed in)
    "missing"               no runtime available

TMDB runtimes are used only when the match is trustworthy (see ``usable_tmdb_runtime``).
TMDB and Netflix runtimes agree closely when both exist (median ratio 1.0), so no
adjustment is applied. One known gap: for weekly-release shows before June 2023, TMDB
counts the whole season while Netflix's would have counted only the episodes out so far.

Views repair
------------
Weekly views only exist from June 2023. Before that, ``weekly_views_filled`` =
hours viewed / ``runtime_filled``, the same formula Netflix uses, so the views
measure covers the whole history. ``views_source`` says which rows were derived.

Views are published rounded to the nearest 100,000, so a derived runtime can be
off by a few percent for titles with fewer views. That's fine for a model
feature, and the source column lets anyone exclude derived values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import TRUSTED_TMDB_CONFIDENCE, add_title_key

TITLE_KEY = ["category", "show_title", "season_title"]

SOURCE_NETFLIX = "netflix"
SOURCE_DERIVED = "derived_from_views"
SOURCE_OTHER_WEEK = "same_title_other_week"
SOURCE_TMDB = "tmdb"
SOURCE_MISSING = "missing"
SOURCE_DERIVED_FROM_RUNTIME = "derived_from_runtime"

# TMDB counts a whole season; Netflix's "Part 2" or "Volume 1" is only part of it
WHOLE_SEASON_PATTERNS = {"Part N", "Volume N"}


def usable_tmdb_runtime(titles: pd.DataFrame) -> pd.Series:
    """TMDB runtime per title_key, only where it can stand in for Netflix's runtime:
    a trusted match, not flagged as 2x away from Netflix's, and not a Part/Volume of a season."""
    ok = (
        (titles["lookup_status"] == "matched")
        & titles["match_confidence"].isin(TRUSTED_TMDB_CONFIDENCE)
        & titles["tmdb_runtime_h"].notna()
        & titles["runtime_mismatch"].fillna(0).ne(1)
        & ~titles["season_pattern"].isin(WHOLE_SEASON_PATTERNS)
    )
    return titles.loc[ok].set_index("title_key")["tmdb_runtime_h"]


def fill_runtime(df: pd.DataFrame, titles: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with ``runtime_filled`` and ``runtime_source`` added.

    Fills in this order, using each method only where the earlier ones found nothing:
    1. Netflix's runtime, when it's above 0
    2. hours viewed / weekly views from the same row
    3. Netflix's runtime for the same title in another week (median, if it varies)
    4. TMDB's runtime, if the TMDB titles table is given
    """
    out = df.copy()
    published = out["runtime"].where(out["runtime"] > 0)

    views = out["weekly_views"].where(out["weekly_views"] > 0)
    derived = out["weekly_hours_viewed"] / views

    # Median published runtime per title, for titles with a usable value in some week.
    # season_title is blank for films, so fill it before grouping.
    keys = out[TITLE_KEY].assign(season_title=out["season_title"].astype(object).fillna("N/A"))
    other_week = published.groupby([keys[c] for c in TITLE_KEY]).transform("median")

    if titles is not None:
        title_keys = add_title_key(out[TITLE_KEY])["title_key"]
        tmdb = title_keys.map(usable_tmdb_runtime(titles)).astype(float)
    else:
        tmdb = pd.Series(np.nan, index=out.index)

    out["runtime_filled"] = published.fillna(derived).fillna(other_week).fillna(tmdb)
    out["runtime_source"] = np.select(
        [published.notna(), derived.notna(), other_week.notna(), tmdb.notna()],
        [SOURCE_NETFLIX, SOURCE_DERIVED, SOURCE_OTHER_WEEK, SOURCE_TMDB],
        default=SOURCE_MISSING,
    )
    return out


def fill_views(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``weekly_views_filled`` (Netflix's views, else hours viewed / runtime_filled) and ``views_source``."""
    out = df.copy()
    published = out["weekly_views"].where(out["weekly_views"] > 0)
    runtime = out["runtime_filled"].where(out["runtime_filled"] > 0)
    derived = out["weekly_hours_viewed"] / runtime
    out["weekly_views_filled"] = published.fillna(derived)
    out["views_source"] = np.select(
        [published.notna(), derived.notna()], [SOURCE_NETFLIX, SOURCE_DERIVED_FROM_RUNTIME], default=SOURCE_MISSING
    )
    return out


def runtime_source_summary(df: pd.DataFrame) -> pd.Series:
    """Row counts per runtime source: a quick check for the logs, the README, or a slide."""
    return df["runtime_source"].value_counts()


def clean(df: pd.DataFrame, titles: pd.DataFrame | None = None) -> pd.DataFrame:
    """All cleaning steps, in order. ``titles`` is the TMDB titles table (optional)."""
    return fill_views(fill_runtime(df, titles))
