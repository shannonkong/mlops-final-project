"""Tests for monitoring/corrupt.py: every scenario keeps the contract, and each lands in the layer it targets."""

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors
from pydantic import ValidationError

from api.schemas import PredictRequest
from monitoring import corrupt
from monitoring.validate_holdout import ID_COLUMNS, to_items
from src.clean import clean
from src.features import FEATURE_COLUMNS, LABEL, build_features, time_split
from src.validate import METRIC_SWITCH, validate
from tests.conftest import make_raw


@pytest.fixture(scope="module")
def raw():
    return make_raw(n_weeks=40)


@pytest.fixture(scope="module")
def holdout(raw):
    """The narrowed holdout, as validate_holdout.load_holdout returns it."""
    _, h = time_split(build_features(clean(validate(raw))), holdout_weeks=8)
    return h[ID_COLUMNS + FEATURE_COLUMNS + [LABEL]].reset_index(drop=True)


def schema_rejects(frame: pd.DataFrame) -> pd.Series:
    """True for each row the API's Pydantic schema would refuse."""
    flags = []
    for item in to_items(frame):
        try:
            PredictRequest(**item)
            flags.append(False)
        except ValidationError:
            flags.append(True)
    return pd.Series(flags, index=frame.index)


# ---- the contract -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(corrupt.SCENARIOS))
def test_every_scenario_keeps_rows_ids_and_label(holdout, name):
    out = corrupt.apply(name, holdout)
    assert len(out) == len(holdout)
    assert list(out.index) == list(holdout.index)
    pd.testing.assert_frame_equal(out[ID_COLUMNS + [LABEL]], holdout[ID_COLUMNS + [LABEL]])
    assert name in corrupt.DESCRIPTIONS


def test_apply_does_not_modify_the_input(holdout):
    before = holdout.copy()
    corrupt.apply("break_lag_join", holdout)
    pd.testing.assert_frame_equal(holdout, before)


# ---- A, B, C pass the schema: only monitoring can see them ------------------------------------
@pytest.mark.parametrize("name", ["break_lag_join", "swap_list_flags", "hours_to_views"])
def test_meaning_scenarios_pass_the_api_schema(holdout, name):
    assert not schema_rejects(corrupt.apply(name, holdout)).any()


def test_break_lag_join_makes_every_title_look_new(holdout):
    out = corrupt.apply("break_lag_join", holdout)
    assert (out["on_list_last_week"] == 0).all() and (out["prev_rank"] == 11).all()
    assert (out["rank_change"] == 11 - out["weekly_rank"]).all() and (out["hours_change"] == 0).all()
    for c in ["weekly_rank", "log_hours", "list_share", "weeks_in_top_10", "is_tv"]:
        assert (out[c] == holdout[c]).all()  # nothing else moves
    assert out["prev_rank"].dtype == "int64" and out["rank_change"].dtype == "int64"


def test_swap_list_flags_is_a_pure_swap(holdout):
    out = corrupt.apply("swap_list_flags", holdout)
    assert (out["is_tv"] == holdout["is_english"]).all() and (out["is_english"] == holdout["is_tv"]).all()
    assert out["is_tv"].mean() == holdout["is_tv"].mean() == 0.5  # marginals unchanged


def test_hours_to_views_shifts_hours_features_and_keeps_ranks(holdout):
    out = corrupt.apply("hours_to_views", holdout)
    assert (out["log_hours"] < holdout["log_hours"]).mean() > 0.9  # views are fewer than hours for most titles
    assert not np.allclose(out["hours_vs_cutoff"], holdout["hours_vs_cutoff"])
    assert not np.allclose(out["list_share"], holdout["list_share"])
    # still internally consistent: share sums to 1 per list-week, cutoff is 0 for the weakest title
    assert np.allclose(out.groupby(["week", "category"])["list_share"].sum(), 1.0)
    assert np.allclose(out.groupby(["week", "category"])["hours_vs_cutoff"].min(), 0.0)
    for c in ["weekly_rank", "prev_rank", "rank_change", "on_list_last_week", "hours_change", "weeks_in_top_10"]:
        assert (out[c] == holdout[c]).all()
    pd.testing.assert_frame_equal(out, corrupt.apply("hours_to_views", holdout))  # seeded: repeatable


# ---- D1-D3 are refused by the schema -----------------------------------------------------------
def test_rank_out_of_bounds_hits_every_fourth_week_only(holdout):
    out = corrupt.apply("rank_out_of_bounds", holdout)
    rejected_weeks = out.loc[schema_rejects(out), "week"].unique()
    weeks = np.sort(holdout["week"].unique())
    assert set(rejected_weeks) == set(weeks[::4])
    assert (out["weekly_rank"] == 11).sum() == 4 * len(weeks[::4])  # one per list in each hit week


def test_rename_column_is_refused_everywhere(holdout):
    out = corrupt.apply("rename_column", holdout)
    assert "rank" in out and "weekly_rank" not in out
    assert schema_rejects(out).all()


def test_inject_nan_hits_every_second_week(holdout):
    out = corrupt.apply("inject_nan", holdout)
    weeks = np.sort(holdout["week"].unique())
    assert set(out.loc[out["hours_change"].isna(), "week"]) == set(weeks[::2])
    assert set(out.loc[schema_rejects(out), "week"]) == set(weeks[::2])


# ---- P1, P2: raw-level, caught by Pandera ------------------------------------------------------
def test_zero_runtimes_only_warns(raw):
    result = corrupt.run_raw_scenario("zero_runtimes", raw)
    assert result["outcome"] == "warned" and "zero_runtime" in result["detail"]
    # Cleaning still recovers a runtime for those rows from views (the defence behind the warning).
    repaired = clean(corrupt.zero_runtimes(raw))
    after = repaired["week"] >= METRIC_SWITCH  # pre-switch rows never had a runtime to begin with
    assert repaired.loc[after, "runtime_filled"].notna().all() and (repaired.loc[after, "runtime_filled"] > 0).all()


def test_unseen_category_is_rejected(raw):
    result = corrupt.run_raw_scenario("unseen_category", raw)
    assert result["outcome"] == "rejected" and "isin" in result["detail"]
    with pytest.raises(SchemaErrors):
        validate(corrupt.unseen_category(raw))


def test_clean_raw_passes(raw):
    assert corrupt.run_raw_scenario.__doc__  # the runner exists
    assert validate(raw) is not None
