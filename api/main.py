"""Prediction API: survival probability for titles in this week's Netflix Top 10.

Endpoints
    GET  /health           is the API up, and is a model loaded
    GET  /model            which model version is serving
    POST /model/reload     load the current `champion` again (after a promotion)
    POST /predict          one title -> survival probability
    POST /predict/batch    many titles -> survival probabilities, same order

Request flow: Pydantic checks the fields (bad input -> 422) -> the model scores -> the request and
prediction are logged to parquet -> the reply goes back. Interactive docs are at /docs.

Run locally (from the repo root):
    MODEL_SOURCE=dummy uvicorn api.main:app --reload     # rank baseline, no MLflow needed
    uvicorn api.main:app --reload                        # champion model from the MLflow registry
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.model import ModelHolder, ServedModel
from api.prediction_log import write_log
from api.schemas import (
    FEATURE_DTYPES,
    FEATURES,
    BatchRequest,
    BatchResponse,
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger("api")

DEFAULT_LOG_DIR = "monitoring/logs/predictions"


def to_frame(items: list[PredictRequest]) -> pd.DataFrame:
    """The feature table the model expects: 12 columns with the training types."""
    rows = [item.model_dump(include=set(FEATURES)) for item in items]
    return pd.DataFrame(rows, columns=FEATURES).astype(FEATURE_DTYPES)


def create_app(holder: ModelHolder | None = None, log_dir: str | Path | None = None) -> FastAPI:
    """Build the app. Tests pass their own ``holder`` and ``log_dir``; production uses the defaults."""
    holder = holder or ModelHolder()
    log_path = Path(log_dir or os.getenv("PREDICTION_LOG_DIR", DEFAULT_LOG_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        holder.load()  # once, at startup (never inside a request)
        yield

    app = FastAPI(title="Netflix Top 10 survival API", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        """Reply 422 with what was wrong, but without echoing the bad input back.

        FastAPI's default reply includes the rejected value. A value such as NaN cannot be written
        as JSON, so the default reply itself would crash with a 500.
        """
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    def score(items: list[PredictRequest], endpoint: str) -> tuple[ServedModel, np.ndarray]:
        model = holder.get()
        if model is None:
            raise HTTPException(status_code=503, detail=f"No model loaded. Last error: {holder.error}")

        frame = to_frame(items)
        try:
            probs = np.asarray(model.predict(frame), dtype=float)
        except Exception:
            logger.exception("Model failed to score a request")
            raise HTTPException(status_code=500, detail="The model could not score this request") from None
        if probs.shape != (len(items),) or not np.isfinite(probs).all():
            raise HTTPException(status_code=500, detail="The model returned an invalid score")

        try:  # a logging problem must never break a prediction
            logged = frame.assign(
                # Always a string column, even if every title_key is missing: otherwise such a file
                # stores the column as "null" and the log folder can no longer be read as one table.
                title_key=pd.array([item.title_key for item in items], dtype="string"),
                survival_probability=probs,
                model_version=model.version,
                endpoint=endpoint,
            )
            write_log(log_path, logged)
        except Exception:
            logger.exception("Could not write the prediction log")
        return model, probs

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(status="ok", model_loaded=holder.model is not None)

    @app.get("/model", response_model=ModelInfo)
    def model_info():
        model = holder.get()
        if model is None:
            raise HTTPException(status_code=503, detail=f"No model loaded. Last error: {holder.error}")
        return ModelInfo(
            name=model.name, alias=model.alias, version=model.version, semver=model.semver, source=model.source
        )

    @app.post("/model/reload", response_model=ModelInfo)
    def reload_model():
        if not holder.load():
            still = " Still serving the previous model." if holder.model else ""
            raise HTTPException(status_code=503, detail=f"Could not reload the model: {holder.error}.{still}")
        model = holder.model
        return ModelInfo(
            name=model.name, alias=model.alias, version=model.version, semver=model.semver, source=model.source
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        model, probs = score([req], "/predict")
        return PredictResponse(
            title_key=req.title_key, survival_probability=float(probs[0]), model_version=model.version
        )

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest):
        model, probs = score(req.items, "/predict/batch")
        return BatchResponse(
            model_version=model.version,
            predictions=[
                PredictResponse(title_key=item.title_key, survival_probability=float(p), model_version=model.version)
                for item, p in zip(req.items, probs, strict=True)
            ],
        )

    return app


app = create_app()
