"""Process-wide Forecaster singleton for the API."""

from __future__ import annotations

from functools import lru_cache

from src.inference import Forecaster


@lru_cache(maxsize=1)
def get_forecaster() -> Forecaster:
    """Load the model + artifacts once per process."""
    return Forecaster()
