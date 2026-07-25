"""Pydantic request/response models for the forecasting API."""

from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Single-day demand prediction request."""

    store_nbr: int = Field(ge=1, description="Favorita store number", examples=[1])
    item_nbr: int = Field(ge=1, description="Item number", examples=[96995])
    date: dt.date = Field(description="Target day", examples=["2017-08-10"])
    onpromotion: bool = Field(False, description="Whether the item is on promotion that day")
    transactions: float | None = Field(
        None, ge=0, description="Expected store transactions; store median when omitted"
    )
    oil_price: float | None = Field(
        None, gt=0, description="WTI oil price; last known value when omitted"
    )
    is_holiday: bool | None = Field(
        None, description="Holiday override; looked up from the holiday calendar when omitted"
    )


class PredictResponse(BaseModel):
    """Predicted unit sales."""

    predicted_sales: float = Field(examples=[18.74])


class HealthResponse(BaseModel):
    """Service liveness and model status."""

    status: str
    model_loaded: bool
    history_end: str

    model_config = ConfigDict(protected_namespaces=())


class APIInfo(BaseModel):
    """Root endpoint payload."""

    name: str
    version: str
    description: str
    docs: str
    endpoints: dict[str, str]


class MetricsResponse(BaseModel):
    """Validation metrics and checkpoint metadata (from src.evaluate)."""

    model: dict[str, Any]
    seasonal_naive_baseline: dict[str, Any]
    val_window: dict[str, Any]
    checkpoint: dict[str, Any]

    model_config = ConfigDict(protected_namespaces=())
