"""Favorita demand forecasting API.

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.predictor import get_forecaster
from app.schemas import (
    APIInfo,
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
)
from src.utils import get_logger, resolve_path

logger = get_logger(__name__)

_DESCRIPTION = "Daily grocery demand forecasts (Corporación Favorita) from a PyTorch LSTM."


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the model at startup so the first request isn't slow (and bad
    deployments fail fast)."""
    get_forecaster()
    yield


app = FastAPI(title="Favorita Demand Forecasting API", version="1.0.0",
              description=_DESCRIPTION, lifespan=lifespan)


@app.get("/", response_model=APIInfo)
def root() -> APIInfo:
    """API information."""
    return APIInfo(
        name=app.title,
        version=app.version,
        description=_DESCRIPTION,
        docs="/docs",
        endpoints={
            "GET /health": "service health",
            "POST /predict": "predict sales for one store/item/date",
            "POST /batch_predict": "CSV upload -> CSV of predictions",
            "GET /metrics": "validation metrics and model metadata",
        },
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Service and model health."""
    forecaster = get_forecaster()
    return HealthResponse(
        status="ok", model_loaded=True, history_end=str(forecaster.history_end.date())
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Predicted unit sales for a single (store, item, date)."""
    try:
        prediction = get_forecaster().predict(**request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PredictResponse(predicted_sales=round(prediction, 2))


@app.post("/batch_predict")
async def batch_predict(file: UploadFile = File(...)) -> StreamingResponse:
    """CSV in (store_nbr, item_nbr, date [, onpromotion, transactions,
    oil_price]) -> CSV out with a predicted_sales column; row-level failures
    carry an error column instead of aborting the batch."""
    try:
        frame = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as exc:  # malformed upload
        raise HTTPException(status_code=400, detail=f"could not parse CSV: {exc}") from exc
    missing = {"store_nbr", "item_nbr", "date"} - set(frame.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"CSV missing columns: {sorted(missing)}")

    results = pd.DataFrame(get_forecaster().predict_batch(frame))
    return StreamingResponse(
        io.StringIO(results.to_csv(index=False)),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    """Validation metrics of the deployed model (written by src.evaluate)."""
    path = resolve_path("outputs/metrics.json")
    if not path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found — run python -m src.evaluate")
    return MetricsResponse(**json.loads(path.read_text()))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000)
