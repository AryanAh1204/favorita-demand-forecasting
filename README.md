# Favorita Demand Forecasting

End-to-end daily demand forecasting on the [Corporación Favorita Grocery Sales
Forecasting](https://www.kaggle.com/c/favorita-grocery-sales-forecasting)
dataset: a PyTorch recurrent network (GRU/LSTM) with categorical embeddings, a
leak-free feature pipeline, and a FastAPI service for single and batch
predictions. The deployed GRU beats a seasonal-naive baseline by **33% RMSE**
with **R² 0.59** on a 30-day holdout.

## Architecture

```mermaid
flowchart LR
    subgraph raw [data/raw]
        A[train.csv 125M rows] & B[stores / items] & C[holidays / oil / transactions]
    end
    raw --> P[src/preprocessing.py<br/>clean, merge, dense daily grid]
    P --> S[(sales.parquet)]
    S --> F[src/feature_engineering.py<br/>calendar + lags + rolling, fit scaler/vocabs]
    F --> FT[(features.parquet)] & AR[(artifacts.json)]
    FT --> D[src/dataset.py<br/>windowed tensors] --> T[src/train.py<br/>LSTM + embeddings]
    T --> M[(best_model.pt)]
    M --> E[src/evaluate.py<br/>metrics + plots]
    M & AR & S --> I[src/inference.py Forecaster]
    I --> API[app/ FastAPI<br/>/predict /batch_predict /metrics]
```

**Model** (`src/model.py`): the numeric feature sequence (lags, rolling stats,
calendar, oil, transactions, promo/holiday flags) runs through a multi-layer
recurrent encoder (GRU deployed; LSTM via `model.rnn_type: lstm`); the last
hidden state is concatenated with learned embeddings of the series' static
categoricals (store, item, family, store type, cluster) and a small MLP head
outputs one value. The target is `log1p(unit_sales)` **centered by each
series' training-period mean**, so one network serves series spanning three
orders of magnitude; predictions are inverted with `expm1` and clipped at 0.

## Key design decisions

- **One global model, not 9,774 per-series models** — store/item embeddings
  let scarce series borrow statistical strength from the rest.
- **Dense daily grid** — train.csv omits zero-sale days; lags and windows are
  only meaningful after explicitly re-inserting those zeros.
- **Leak-free by construction** — lags/rolling stats are shifted so row *t*
  sees only *< t*; the validation split is by date (last 30 days), and the
  scaler/vocabularies are fitted on the training period only.
- **Train/serve consistency** — inference replays the *same* feature
  functions with the *same* fitted artifacts (`models/artifacts.json`); the
  API cannot drift from training.
- **Config-driven scale** — the default config trains on 2016+ / top-200
  items so everything runs on a laptop; set `top_n_items: null` for the full
  dataset on bigger hardware.

## Dataset

Six Kaggle files under `data/raw/`: `train.csv` (125M rows of daily
store-item sales, 2013–2017), `stores.csv` (54 stores: city, state, type,
cluster), `items.csv` (~4k items: family, class, perishable),
`holidays_events.csv` (locale-aware holidays incl. transfers),
`oil.csv` (daily WTI price — Ecuador is oil-dependent), `transactions.csv`
(store-day transaction counts).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the competition data (requires accepting the rules on Kaggle) and
extract the CSVs into `data/raw/`.

## Usage

```bash
python -m src.preprocessing          # raw CSVs -> data/processed/sales.parquet
python -m src.feature_engineering    # -> features.parquet + models/artifacts.json
python -m src.train                  # -> models/best_model.pt (+ TensorBoard logs)
python -m src.evaluate               # -> outputs/metrics.json + outputs/plots/
pytest                               # unit + integration tests
tensorboard --logdir outputs/tensorboard
```

Every hyperparameter (sequence length, hidden size, layers, dropout, batch
size, LR, epochs, lags, windows, validation horizon) lives in
[`configs/config.yaml`](configs/config.yaml).

## API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000     # or: docker compose up
```

| Endpoint | Description |
|---|---|
| `GET /` | API information |
| `GET /health` | service + model health |
| `POST /predict` | predicted sales for one store/item/date |
| `POST /batch_predict` | CSV upload → CSV of predictions |
| `GET /metrics` | validation metrics + model metadata |
| `GET /docs` | interactive OpenAPI docs |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"store_nbr": 44, "item_nbr": 364606, "date": "2017-08-10",
       "onpromotion": true, "transactions": 1800, "oil_price": 46.8}'
# -> {"predicted_sales": 63.03}
```

`transactions`, `oil_price` and `is_holiday` are optional — omitted values
fall back to the store's median transactions, the last known oil price and
the holiday calendar. Requests are validated by Pydantic; unknown series or
dates without enough history return a descriptive `400`.

## Results

30-day holdout (2017-07-17 → 2017-08-15): 291,810 one-day-ahead predictions
across 9,762 store-item series. All metrics in real units; MAPE on non-zero
actuals.

| Model | MAE ↓ | RMSE ↓ | MAPE ↓ | R² ↑ |
|---|---|---|---|---|
| **GRU (deployed)** | **8.34** | **34.67** | **55.7%** | **0.591** |
| LSTM | 9.96 | 40.21 | 61.2% | 0.451 |
| Seasonal naive (t−7) | 12.36 | 51.85 | 97.6% | 0.086 |

Both encoders share the identical pipeline, features and budget; the GRU also
converges with essentially no train/val gap (0.388 / 0.385 centered-log MSE)
where the LSTM plateaus higher — the win is optimization, not capacity.

**Iteration history** (validation R², same holdout): 0.14 with a naive first
pipeline → 0.45 after trimming fabricated pre-launch zeros (10% of series) and
per-series target centering → 0.45 but with a working promotion covariate
after fixing a silent `onpromotion` parsing bug that had zeroed the feature
(caught by a unit test asserting covariates change predictions) → **0.59**
with the GRU encoder.

### Plots

Regenerated by `python -m src.evaluate` into `outputs/plots/` (copies in
`assets/`):

| | |
|---|---|
| ![Forecasts](assets/forecast_examples.png) | |
| ![Loss](assets/loss_curves.png) | ![Scatter](assets/pred_vs_actual.png) |

Plus `residuals.png` and an interactive Plotly page
(`outputs/plots/forecast_interactive.html`).

## Testing

30 tests cover the dense grid, holiday locale/transfer logic, lag/rolling
correctness (including leakage and series-boundary checks), window purity,
the model forward/backward pass, the Forecaster contract and every API
endpoint (`tests/`). Integration tests skip automatically until a checkpoint
exists.

## Project structure

```
app/            FastAPI service (main, schemas, predictor singleton)
assets/         evaluation plots embedded above
configs/        config.yaml — every knob
data/           raw/ (Kaggle CSVs) and processed/ (parquet), git-ignored
models/         best_model.pt, artifacts.json, history.json
outputs/        plots/, predictions/, metrics.json, tensorboard/
src/            preprocessing, feature_engineering, dataset, model,
                train, evaluate, inference, utils
tests/          pytest suite
```

## Future improvements

- Recursive multi-step forecasting (feed predictions back as lags) for
  horizons beyond one day past history.
- Attention pooling over LSTM states instead of last-hidden-state.
- Optuna hyperparameter search; MLflow experiment tracking.
- Cold-start fallback (family-level averages) for unseen store/item pairs.
- ONNX export for lighter serving images.
