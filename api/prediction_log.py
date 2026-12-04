"""Prediction log: one parquet file per request, in a folder that Evidently reads as one table.

Each file holds the inputs, the prediction and the model version for every title scored in
that request, plus a UTC timestamp and which endpoint was called. Writing a new file each time
(not appending) is safe when several requests arrive at once. Read everything back with:

    pandas.read_parquet("monitoring/logs/predictions")

The folder is ignored by Git. Under Docker Compose it is shared with the host, so the
monitoring lead can read it from outside the container.
"""

import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def write_log(log_dir: Path, rows: pd.DataFrame) -> Path:
    """Save ``rows`` (features + title_key + survival_probability + model_version + endpoint)."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(UTC)
    out = rows.copy()
    out.insert(0, "logged_at", pd.Timestamp(now))

    name = f"{now:%Y%m%dT%H%M%S%f}-{uuid.uuid4().hex[:8]}.parquet"
    tmp = log_dir / f".{name}.tmp"
    out.to_parquet(tmp, index=False)
    final = log_dir / name
    tmp.rename(final)  # a reader never sees a half-written file
    return final
