"""FastAPI endpoint tests (skipped until a model is trained)."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from src.utils import PROJECT_ROOT

pytestmark = pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "best_model.pt").exists(),
    reason="requires a trained checkpoint (python -m src.train)",
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def known_series() -> tuple[int, int, str]:
    from app.predictor import get_forecaster

    forecaster = get_forecaster()
    store, item = forecaster._history.index[0]
    return int(store), int(item), str(forecaster.history_end.date())


def test_root(client) -> None:
    body = client.get("/").json()
    assert body["name"] and "/docs" in body["docs"]
    assert "POST /predict" in body["endpoints"]


def test_health(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict(client, known_series) -> None:
    store, item, date = known_series
    resp = client.post(
        "/predict",
        json={"store_nbr": store, "item_nbr": item, "date": date, "onpromotion": True},
    )
    assert resp.status_code == 200
    assert resp.json()["predicted_sales"] >= 0


def test_predict_validation_error(client) -> None:
    resp = client.post("/predict", json={"store_nbr": -1, "item_nbr": 1, "date": "not-a-date"})
    assert resp.status_code == 422  # pydantic rejects before the model sees it


def test_predict_unknown_series_is_400(client, known_series) -> None:
    _, _, date = known_series
    resp = client.post("/predict", json={"store_nbr": 999, "item_nbr": 42, "date": date})
    assert resp.status_code == 400
    assert "no sales history" in resp.json()["detail"]


def test_batch_predict_roundtrip(client, known_series) -> None:
    store, item, date = known_series
    csv_bytes = pd.DataFrame(
        [
            {"store_nbr": store, "item_nbr": item, "date": date},
            {"store_nbr": 999, "item_nbr": 42, "date": date},
        ]
    ).to_csv(index=False).encode()

    resp = client.post("/batch_predict", files={"file": ("batch.csv", csv_bytes, "text/csv")})
    assert resp.status_code == 200
    out = pd.read_csv(io.BytesIO(resp.content))
    assert len(out) == 2
    assert out["predicted_sales"].iloc[0] >= 0
    assert pd.isna(out["predicted_sales"].iloc[1]) and isinstance(out["error"].iloc[1], str)


def test_batch_predict_missing_columns_is_400(client) -> None:
    resp = client.post(
        "/batch_predict", files={"file": ("bad.csv", b"foo,bar\n1,2\n", "text/csv")}
    )
    assert resp.status_code == 400


def test_metrics(client) -> None:
    resp = client.get("/metrics")
    if not (PROJECT_ROOT / "outputs" / "metrics.json").exists():
        assert resp.status_code == 404
    else:
        body = resp.json()
        assert resp.status_code == 200
        assert {"mae", "rmse", "mape", "r2"} <= set(body["model"])
