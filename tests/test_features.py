"""Tests for src/features.py: the label, each feature, the leakage guard, and the time split."""

import itertools

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src import features as feat
from src import tmdb
from src.clean import clean
from src.features import (
    FEATURE_COLUMNS,
    LABEL,
    NOT_ON_LIST_RANK,
    TMDB_FEATURE_COLUMNS,
    build_features,
    time_split,
)
from src.validate import validate


@pytest.fixture
def cleaned(raw_df):
    return clean(validate(raw_df))


def one_title(features, title, week):
    match = features[(features["show_title"] == title) & (features["week"] == pd.Timestamp(week))]
    assert len(match) == 1
    return match.iloc[0]


def test_synthetic_data_passes_validation(raw_df):
    validate(raw_df)  # if this fails, the shared test data no longer looks like the real file


def test_newest_week_dropped_for_training(cleaned):
    features = build_features(cleaned)
    assert features["week"].max() < cleaned["week"].max()
    assert features[LABEL].notna().all()


def test_newest_week_kept_unlabeled_for_scoring(cleaned):
    features = build_features(cleaned, drop_unlabeled=False)
    newest = features[features["week"] == cleaned["week"].max()]
    assert len(newest) == 40
    assert newest[LABEL].isna().all()


def test_label_matches_next_weeks_list(cleaned):
    features = build_features(cleaned)
    row = features.iloc[0]
    next_week = cleaned[cleaned["week"] == row["week"] + pd.Timedelta(days=7)]
    on_next_list = (
        (next_week["category"] == row["category"]) & (next_week["show_title"] == row["show_title"])
    ).any()
    assert row[LABEL] == int(on_next_list)


def test_features_have_no_blanks(cleaned):
    features = build_features(cleaned)
    assert not features[FEATURE_COLUMNS].isna().any().any()


def test_previous_week_features():
    df = pd.DataFrame(
        [
            # Film A: rank 3 in week 1, rank 1 in week 2. Film B: only in week 2.
            {"week": "2023-04-02", "show_title": "Film A", "weekly_rank": 3, "weekly_hours_viewed": 1_000_000},
            {"week": "2023-04-09", "show_title": "Film A", "weekly_rank": 1, "weekly_hours_viewed": 4_000_000},
            {"week": "2023-04-09", "show_title": "Film B", "weekly_rank": 2, "weekly_hours_viewed": 2_000_000},
            {"week": "2023-04-16", "show_title": "Film A", "weekly_rank": 1, "weekly_hours_viewed": 3_000_000},
        ]
    ).assign(
        week=lambda d: pd.to_datetime(d["week"]),
        category="Films (English)",
        season_title=np.nan,
        cumulative_weeks_in_top_10=1,
    )
    f = build_features(df)

    a = one_title(f, "Film A", "2023-04-09")
    assert a["prev_rank"] == 3
    assert a["rank_change"] == 2  # moved up from 3 to 1
    assert a["on_list_last_week"] == 1
    assert a["hours_change"] == pytest.approx(np.log1p(4e6) - np.log1p(1e6))
    assert a[LABEL] == 1  # on the list again on 2023-04-16

    b = one_title(f, "Film B", "2023-04-09")
    assert b["prev_rank"] == NOT_ON_LIST_RANK
    assert b["on_list_last_week"] == 0
    assert b["hours_change"] == 0.0
    assert b[LABEL] == 0  # gone by 2023-04-16


def test_cutoff_and_share_features(cleaned):
    f = build_features(cleaned)
    one_list = f[(f["week"] == f["week"].min()) & (f["category"] == "TV (English)")]
    assert one_list.loc[one_list["weekly_rank"] == 10, "hours_vs_cutoff"].iloc[0] == pytest.approx(0)
    assert one_list["list_share"].sum() == pytest.approx(1.0)


def test_list_flags(cleaned):
    f = build_features(cleaned)
    flags = f.groupby("category")[["is_tv", "is_english"]].first()
    assert flags.loc["TV (English)"].tolist() == [1, 1]
    assert flags.loc["Films (Non-English)"].tolist() == [0, 0]


def test_no_future_leakage(cleaned):
    """Changing next week's data must not change this week's features (only the label may change)."""
    weeks = np.sort(cleaned["week"].unique())
    cut = weeks[len(weeks) // 2]
    before = build_features(cleaned, drop_unlabeled=False)

    tampered = cleaned.copy()
    future = tampered["week"] > cut
    tampered.loc[future, "weekly_hours_viewed"] *= 10
    tampered.loc[future, "show_title"] = tampered.loc[future, "show_title"] + " (changed)"
    after = build_features(tampered, drop_unlabeled=False)

    keep = ["title_key", "week", *FEATURE_COLUMNS]
    old = before.loc[before["week"] <= cut, keep].reset_index(drop=True)
    new = after.loc[after["week"] <= cut, keep].reset_index(drop=True)
    pd.testing.assert_frame_equal(old, new)


def test_feature_schema_catches_bad_values(cleaned):
    f = build_features(cleaned)
    f.loc[0, "list_share"] = 1.5
    from src.features import feature_schema

    with pytest.raises(SchemaErrors):
        feature_schema.validate(f, lazy=True)


def test_time_split(cleaned):
    f = build_features(cleaned)
    train, holdout = time_split(f, holdout_weeks=5)
    assert holdout["week"].nunique() == 5
    assert train["week"].max() < holdout["week"].min()
    assert len(train) + len(holdout) == len(f)


def test_time_split_needs_enough_weeks(cleaned):
    with pytest.raises(ValueError):
        time_split(build_features(cleaned), holdout_weeks=500)


# =============================================================================
# TMDB features (v1.1.0)
# =============================================================================


@pytest.fixture
def with_tmdb(raw_df, titles_df):
    return build_features(clean(validate(raw_df), titles_df), titles=titles_df)


def title_row(titles, i):
    return titles.sort_values("title_key").iloc[i]


def test_v1_feature_list_is_unchanged():
    # v1.0.0 models depend on exactly these columns; TMDB features go in their own list
    assert FEATURE_COLUMNS == [
        "weekly_rank", "prev_rank", "rank_change", "on_list_last_week", "log_hours", "hours_change",
        "hours_vs_cutoff", "list_share", "weeks_in_top_10", "week_of_year", "is_tv", "is_english",
    ]
    assert not set(FEATURE_COLUMNS) & set(TMDB_FEATURE_COLUMNS)


def test_tmdb_column_lists_match_the_tmdb_module():
    assert feat.TMDB_GENRE_COLUMNS == tmdb.GENRE_COLUMNS
    assert feat.TMDB_KEYWORD_COLUMNS == tmdb.KEYWORD_COLUMNS
    assert set(feat.RATING_GROUPS) == set(tmdb.RATING_GROUPS.values())


def test_tmdb_features_have_no_blanks_and_keep_every_row(with_tmdb, cleaned):
    assert not with_tmdb[TMDB_FEATURE_COLUMNS].isna().any().any()
    assert len(with_tmdb) == len(build_features(cleaned))


def test_v1_features_unaffected_by_tmdb(with_tmdb, cleaned):
    plain = build_features(cleaned)
    pd.testing.assert_frame_equal(with_tmdb[FEATURE_COLUMNS], plain[FEATURE_COLUMNS])


def test_trusted_match_gets_details(with_tmdb, titles_df):
    trusted = titles_df[(titles_df["lookup_status"] == "matched") & (titles_df["match_confidence"] == "high")]
    rows = with_tmdb[with_tmdb["title_key"].isin(trusted["title_key"])]
    assert (rows["tmdb_matched"] == 1).all() and (rows["genre_drama"] == 1).all()
    assert (rows["rating_teen"] == 1).all() and (rows["release_known"] == 1).all()
    tv = rows[rows["is_tv"] == 1]
    assert np.allclose(tv["log_episode_count"], np.log1p(8)) and (tv["avg_episode_minutes"] == 60).all()


def test_unmatched_and_low_confidence_count_as_unmatched(with_tmdb, titles_df):
    untrusted = titles_df[(titles_df["lookup_status"] != "matched") | (titles_df["match_confidence"] == "low")]
    rows = with_tmdb[with_tmdb["title_key"].isin(untrusted["title_key"])]
    assert len(rows) and (rows["tmdb_matched"] == 0).all()
    assert (rows[feat.TMDB_GENRE_COLUMNS + ["release_known", "is_netflix_original"]] == 0).all().all()


def test_titles_missing_from_the_table_count_as_unmatched(raw_df, titles_df):
    partial = titles_df.iloc[: len(titles_df) // 2]
    f = build_features(clean(validate(raw_df), partial), titles=partial)
    missing = f[~f["title_key"].isin(partial["title_key"])]
    assert len(missing) and (missing["tmdb_matched"] == 0).all()


def test_days_since_release_grows_each_week(with_tmdb):
    one = with_tmdb[(with_tmdb["tmdb_matched"] == 1)].sort_values("week")
    key = one["title_key"].value_counts().idxmax()  # a title that charted several weeks
    days = np.expm1(one.loc[one["title_key"] == key, "log_days_since_release"]).round().tolist()
    assert days[0] == 30 and all(b - a == 7 for a, b in itertools.pairwise(days))


def test_runtime_and_views_features(with_tmdb):
    before = with_tmdb[with_tmdb["week"] < pd.Timestamp("2023-06-18")]
    matched = before[before["tmdb_matched"] == 1]
    # Before June 2023 Netflix has no runtime: trusted TMDB matches fill it, and views are derived from it
    assert (matched["runtime_known"] == 1).all() and (matched["views_known"] == 1).all()
    assert (matched["runtime_source"] != "missing").all()


def test_new_episodes_flag():
    rows = [
        ("2024-01-07", 1, 4.0),  # weekly release: 4 episodes out
        ("2024-01-14", 2, 6.0),  # two more episodes: runtime grew
        ("2024-01-21", 3, 6.0),  # no change
    ]
    df = pd.DataFrame(
        [{"week": pd.Timestamp(w), "show_title": "K-Drama", "weekly_rank": r, "weekly_hours_viewed": 9_000_000 - r,
          "runtime": rt, "weekly_views": 1_000_000} for w, r, rt in rows]
    ).assign(category="TV (Non-English)", season_title="K-Drama: Season 1", cumulative_weeks_in_top_10=1)
    cleaned = clean(df)
    titles = tmdb._to_table([tmdb._empty_record(t) | {"lookup_status": "no_match"}
                             for _, t in tmdb.titles_from_raw(df).iterrows()])
    f = build_features(cleaned, drop_unlabeled=False, titles=titles)
    assert f.sort_values("week")["new_episodes"].tolist() == [0, 1, 0]


def test_tmdb_features_do_not_leak_the_future(raw_df, titles_df):
    """Changing next week's data must not change this week's TMDB features either."""
    cleaned = clean(validate(raw_df), titles_df)
    cut = np.sort(cleaned["week"].unique())[15]
    before = build_features(cleaned, drop_unlabeled=False, titles=titles_df)
    tampered = cleaned.copy()
    future = tampered["week"] > cut
    tampered.loc[future, ["weekly_hours_viewed", "runtime", "runtime_filled"]] *= 3
    after = build_features(tampered, drop_unlabeled=False, titles=titles_df)
    keep = ["title_key", "week", *TMDB_FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(
        before.loc[before["week"] <= cut, keep].reset_index(drop=True),
        after.loc[after["week"] <= cut, keep].reset_index(drop=True),
    )


def test_tmdb_schema_catches_two_rating_groups(with_tmdb):
    bad = with_tmdb.copy()
    bad.loc[0, ["rating_kids", "rating_teen"]] = 1
    with pytest.raises(SchemaErrors):
        feat.tmdb_feature_schema.validate(bad, lazy=True)
