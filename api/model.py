"""Loading the model the API serves.

Normal mode: ask the MLflow registry for whichever version holds the ``champion`` alias
(``models:/netflix-survival@champion``). Promoting a new model therefore needs no code change.
Set MODEL_SOURCE=dummy to serve the rank baseline instead (no MLflow needed): useful for
development and for tests.

Settings come from environment variables:
    MLFLOW_TRACKING_URI   where the MLflow server is (default http://127.0.0.1:5000)
    MODEL_URI             e.g. models:/netflix-survival@champion (wins over the next two if set)
    MODEL_NAME            registered model name (default netflix-survival)
    MODEL_ALIAS           alias to serve (default champion)
    MODEL_SOURCE          "registry" (default) or "dummy"
"""

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger("api.model")

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
DEFAULT_MODEL_NAME = "netflix-survival"
DEFAULT_ALIAS = "champion"
RETRY_SECONDS = 10  # when no model is loaded, retry at most this often


@dataclass
class ServedModel:
    """A loaded model plus the facts ``GET /model`` reports about it."""

    predict: Callable[[pd.DataFrame], np.ndarray]  # feature table -> P(survives), one per row
    name: str
    alias: str
    version: str
    semver: str | None
    source: str


def dummy_model() -> ServedModel:
    """The rank baseline as a model: a better rank gives a higher score (rank 1 -> 1.0, rank 10 -> 0.1)."""

    def predict(df: pd.DataFrame) -> np.ndarray:
        return ((11 - df["weekly_rank"].to_numpy(dtype=float)) / 10).clip(0, 1)

    return ServedModel(predict, "rank-baseline", "dummy", "dummy", None, "dummy")


def load_registry_model(name: str, alias: str, tracking_uri: str) -> ServedModel:
    """Load ``models:/<name>@<alias>`` from the MLflow registry.

    The training code logs the model with ``pyfunc_predict_fn="predict_proba"``, so the loaded
    model returns two columns: [P(drops out), P(survives)]. We keep the second.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    version = MlflowClient().get_model_version_by_alias(name, alias)
    pyfunc = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")

    def predict(df: pd.DataFrame) -> np.ndarray:
        return np.asarray(pyfunc.predict(df))[:, 1]

    return ServedModel(predict, name, alias, str(version.version), (version.tags or {}).get("semver"), "registry")


def parse_model_uri(uri: str) -> tuple[str, str]:
    """Split ``models:/netflix-survival@champion`` into ("netflix-survival", "champion").

    Only the alias form is accepted, because serving "whichever version is champion" is the point.
    """
    prefix = "models:/"
    if not uri.startswith(prefix) or "@" not in uri:
        raise ValueError(f"MODEL_URI must look like models:/<name>@<alias>, got {uri!r}")
    name, alias = uri[len(prefix):].split("@", 1)
    if not name or not alias:
        raise ValueError(f"MODEL_URI must look like models:/<name>@<alias>, got {uri!r}")
    return name, alias


def default_loader() -> ServedModel:
    """Build the model from environment settings."""
    if os.getenv("MODEL_SOURCE", "registry") == "dummy":
        return dummy_model()
    if os.getenv("MODEL_URI"):  # one setting instead of two; takes priority over MODEL_NAME/MODEL_ALIAS
        name, alias = parse_model_uri(os.environ["MODEL_URI"])
    else:
        name = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
        alias = os.getenv("MODEL_ALIAS", DEFAULT_ALIAS)
    return load_registry_model(
        name=name,
        alias=alias,
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )


class ModelHolder:
    """Holds the current model. Loads it once at startup and again on request, never per prediction."""

    def __init__(self, loader: Callable[[], ServedModel] = default_loader):
        self._loader = loader
        self.model: ServedModel | None = None
        self.error: str | None = None
        self._last_try = float("-inf")

    def load(self) -> bool:
        """Try to (re)load. Returns True only if the load itself worked.

        A failed reload returns False but keeps the model that is already serving.
        """
        self._last_try = time.monotonic()
        try:
            self.model = self._loader()
            self.error = None
            logger.info("Loaded model %s v%s (%s)", self.model.name, self.model.version, self.model.source)
            return True
        except Exception as exc:  # noqa: BLE001  the API must stay up even if the registry is down
            self.error = f"{type(exc).__name__}: {exc}"
            logger.error("Could not load model: %s", self.error)
            return False

    def get(self) -> ServedModel | None:
        """The current model. If none is loaded yet (registry was down at startup), retry now and then."""
        if self.model is None and time.monotonic() - self._last_try >= RETRY_SECONDS:
            self.load()
        return self.model
