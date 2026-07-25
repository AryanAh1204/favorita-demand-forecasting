"""Integration tests for the Forecaster (skipped until a model is trained)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.utils import PROJECT_ROOT

pytestmark = pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "best_model.pt").exists(),
    reason="requires a trained checkpoint (python -m src.train)",
)


@pytest.fixture(scope="module")
def forecaster():
    from src.inference import Forecaster

    return Forecaster()


@pytest.fixture(scope="module")
def known_series(forecaster) -> tuple[int, int]:
    store, item = forecaster._history.index[0]
    return int(store), int(item)


def test_predict_in_sample(forecaster, known_series) -> None:
    store, item = known_series
    pred = forecaster.predict(store, item, forecaster.history_end, onpromotion=False)
    assert isinstance(pred, float) and pred >= 0


def test_predict_one_day_ahead(forecaster, known_series) -> None:
    store, item = known_series
    next_day = forecaster.history_end + pd.Timedelta(days=1)
    assert forecaster.predict(store, item, next_day) >= 0


def test_covariates_change_prediction(forecaster, known_series) -> None:
    store, item = known_series
    when = forecaster.history_end
    base = forecaster.predict(store, item, when, onpromotion=False)
    promo = forecaster.predict(store, item, when, onpromotion=True)
    assert base != promo  # the promotion flag must reach the model


def test_unknown_series_rejected(forecaster) -> None:
    with pytest.raises(ValueError, match="no sales history"):
        forecaster.predict(999, 123456789, forecaster.history_end)


def test_far_future_rejected(forecaster, known_series) -> None:
    store, item = known_series
    with pytest.raises(ValueError, match="past available history"):
        forecaster.predict(store, item, forecaster.history_end + pd.Timedelta(days=10))


def test_batch_mixes_good_and_bad_rows(forecaster, known_series) -> None:
    store, item = known_series
    frame = pd.DataFrame(
        [
            {"store_nbr": store, "item_nbr": item, "date": str(forecaster.history_end.date())},
            {"store_nbr": 999, "item_nbr": 1, "date": str(forecaster.history_end.date())},
        ]
    )
    results = forecaster.predict_batch(frame)
    assert results[0]["predicted_sales"] >= 0
    assert results[1]["predicted_sales"] is None and "error" in results[1]
