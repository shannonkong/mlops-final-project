"""Request and response shapes for the prediction API (Pydantic).

A request carries the 12 finished features of ONE title in ONE week: the same columns that
``src/features.py`` builds (``FEATURE_COLUMNS``). Every field has the same limits as
``features.feature_schema``, so a value that could never appear in the real feature table is
rejected here with a 422 before the model runs.

This file does not import from ``src`` on purpose: the API's Docker image holds only ``api/``.
``tests/test_api.py`` checks that FEATURES still matches ``src.features.FEATURE_COLUMNS``.
"""

from pydantic import BaseModel, ConfigDict, Field

# Same names and order as src.features.FEATURE_COLUMNS.
FEATURES = [
    "weekly_rank",
    "prev_rank",
    "rank_change",
    "on_list_last_week",
    "log_hours",
    "hours_change",
    "hours_vs_cutoff",
    "list_share",
    "weeks_in_top_10",
    "week_of_year",
    "is_tv",
    "is_english",
]

# The saved model checks column types, so the API builds its table with these exact types
# (the same ones the training table has).
FEATURE_DTYPES = {
    "weekly_rank": "int64",
    "prev_rank": "int64",
    "rank_change": "int64",
    "on_list_last_week": "int64",
    "log_hours": "float64",
    "hours_change": "float64",
    "hours_vs_cutoff": "float64",
    "list_share": "float64",
    "weeks_in_top_10": "int64",
    "week_of_year": "int64",
    "is_tv": "int64",
    "is_english": "int64",
}


class PredictRequest(BaseModel):
    """One title-week. ``title_key`` is optional: it is only copied to the log and the reply."""

    model_config = ConfigDict(extra="forbid")  # a misspelled or unknown field is an error

    title_key: str | None = Field(default=None, description="Optional label, e.g. 'Films (English) | Animals | N/A'")
    weekly_rank: int = Field(ge=1, le=10, description="Rank this week (1 = top)")
    prev_rank: int = Field(ge=1, le=11, description="Rank last week; 11 if not on the list last week")
    rank_change: int = Field(ge=-9, le=10, description="prev_rank - weekly_rank")
    on_list_last_week: int = Field(ge=0, le=1)
    log_hours: float = Field(gt=0, allow_inf_nan=False, description="log(1 + hours viewed)")
    hours_change: float = Field(allow_inf_nan=False, description="Change in log hours since last week")
    hours_vs_cutoff: float = Field(ge=0, allow_inf_nan=False, description="Log hours above the #10 title")
    list_share: float = Field(gt=0, le=1, allow_inf_nan=False, description="Share of the list's total hours")
    weeks_in_top_10: int = Field(ge=1, description="Weeks on the chart so far")
    week_of_year: int = Field(ge=1, le=53, description="ISO week number")
    is_tv: int = Field(ge=0, le=1)
    is_english: int = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    title_key: str | None = None
    survival_probability: float = Field(ge=0, le=1, description="Estimated chance the title is on the same list next week")
    model_version: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[PredictRequest] = Field(min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    model_version: str
    predictions: list[PredictResponse]  # same order as the request


class ModelInfo(BaseModel):
    name: str
    alias: str
    version: str
    semver: str | None = None
    source: str  # "registry" or "dummy"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
