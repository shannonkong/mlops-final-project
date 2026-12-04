"""Shared test data: a small synthetic dataset shaped like Netflix's global weekly file.

It follows the same rules as the real data, so it passes validation: Sunday weeks,
4 lists x 10 ranks per week, hours falling with rank, and runtime/views blank
before the June 2023 metric switch.
"""

import numpy as np
import pandas as pd
import pytest

CATEGORIES = ["Films (English)", "Films (Non-English)", "TV (English)", "TV (Non-English)"]
SWITCH = pd.Timestamp("2023-06-18")


def make_raw(n_weeks: int = 30, start: str = "2023-04-02", seed: int = 0) -> pd.DataFrame:
    """Synthetic raw data in the shape ``load_raw`` returns. ``start`` must be a Sunday."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start, periods=n_weeks, freq="7D")
    rows, next_id = [], 0
    for category in CATEGORIES:
        is_tv = category.startswith("TV")
        active: dict[str, int] = {}  # title -> weeks on chart so far
        for week in weeks:
            # Each title stays with a probability that falls as it ages; new titles fill the gaps.
            kept = {t: age for t, age in active.items() if rng.random() < max(0.2, 0.8 - 0.1 * age)}
            while len(kept) < 10:
                kept[f"{category[:5]} title {next_id}"] = 0
                next_id += 1
            kept = dict(list(kept.items())[:10])
            hours = {t: float(rng.lognormal(15 - 0.2 * age, 0.6)) for t, age in kept.items()}
            for rank, title in enumerate(sorted(hours, key=hours.get, reverse=True), start=1):
                after = week >= SWITCH
                runtime = (8.0 if is_tv else 2.0) if after else np.nan
                rows.append(
                    {
                        "week": week,
                        "category": category,
                        "weekly_rank": rank,
                        "show_title": title,
                        "season_title": f"{title}: Season 1" if is_tv else np.nan,
                        "weekly_hours_viewed": round(hours[title]),
                        "runtime": runtime,
                        "weekly_views": round(hours[title] / runtime, -5) if after else np.nan,
                        "cumulative_weeks_in_top_10": kept[title] + 1,
                    }
                )
            active = {t: age + 1 for t, age in kept.items()}
    return pd.DataFrame(rows)


@pytest.fixture
def raw_df():
    return make_raw()


def make_titles(raw: pd.DataFrame) -> pd.DataFrame:
    """A TMDB titles table for ``raw``, shaped like src.tmdb's output and passing its schema.

    Every third title is unmatched, every fifth matched one is low confidence; matched
    titles are dramas rated "teen", released 30 days before they first charted.
    """
    from src import tmdb

    records = []
    for i, (_, title) in enumerate(tmdb.titles_from_raw(raw).iterrows()):
        rec = tmdb._empty_record(title)
        if i % 3 == 0:
            rec.update(lookup_status="no_match", match_rule="no results")
        else:
            rec.update(
                lookup_status="matched",
                match_rule=tmdb.RULE_EXACT,
                match_confidence="low" if i % 5 == 0 else "high",
                tmdb_id=1000 + i,
                tmdb_name=title["show_title"],
                rating_group="teen",
                is_netflix_original=1,
                **{**dict.fromkeys(tmdb.GENRE_COLUMNS, 0), "genre_drama": 1},
                **dict.fromkeys(tmdb.KEYWORD_COLUMNS, 0),
                tmdb_runtime_h=8.0 if title["is_tv"] else 2.0,
                release_date=title["first_week"] - pd.Timedelta(days=30),
            )
            if title["is_tv"]:
                rec.update(season_pattern="Season N", season_number=1, season_resolved=True,
                           episode_count=8, episodes_missing_runtime=0, avg_episode_minutes=60.0)
        records.append(rec)
    return tmdb.titles_schema.validate(tmdb._to_table(records), lazy=True)


@pytest.fixture
def titles_df(raw_df):
    return make_titles(raw_df)
