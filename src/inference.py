"""Inference: predict demand for a (store, item, date) from saved artifacts.

The Forecaster rebuilds the model from the best checkpoint and replays the
exact training-time transforms (same functions, same fitted vocabularies and
scaler statistics from artifacts.json) on the tail of the series' history, so
there is no train/serve skew.

Supported dates: anywhere inside the processed history, or exactly one day
past its end. Lag features need real observed sales, so cold-start series
(unknown store/item pair) and dates further in the future are rejected with
a clear error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json

import numpy as np
import pandas as pd
import torch

from src.feature_engineering import (
    add_calendar_features,
    add_lag_rolling_features,
    encode_categoricals,
    lag_rolling_columns,
    scale_numerics,
    CAT_FEATURES,
    SERIES_MEAN,
)
from src.model import build_model
from src.preprocessing import build_holiday_flags, load_dimensions
from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

_STATIC_COLS = ["family", "store_type", "cluster", "perishable"]
# everything the feature transforms need; other history columns are dead weight here
_FRAME_COLS = ["date", "unit_sales", "onpromotion", "transactions", "dcoilwtico",
               "is_holiday", *_STATIC_COLS]


class Forecaster:
    """Loads model + artifacts once; serves single and batch predictions."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()
        models_dir = resolve_path(self.config["paths"]["models_dir"])
        self.artifacts: dict[str, Any] = json.loads((models_dir / "artifacts.json").read_text())

        # CPU is plenty for single-window inference and avoids device quirks
        self.device = torch.device("cpu")
        checkpoint = torch.load(models_dir / "best_model.pt", map_location=self.device, weights_only=False)
        self.model = build_model(checkpoint["config"], self.artifacts)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.checkpoint_meta = {"epoch": checkpoint["epoch"], "val_loss": checkpoint["val_loss"]}
        self.seq_len = int(checkpoint["config"]["model"]["sequence_length"])
        self.max_lag = max(self.artifacts["features_config"]["lags"])

        history = pd.read_parquet(
            resolve_path(self.config["data"]["processed_dir"]) / "sales.parquet"
        )
        self.history_end: pd.Timestamp = history["date"].max()
        # oil fallback and per-store typical transactions, for requests that omit them
        self._oil = history.groupby("date")["dcoilwtico"].first().sort_index()
        open_days = history[history["transactions"] > 0]
        self._store_median_transactions = open_days.groupby("store_nbr")["transactions"].median()
        self._history = history.set_index(["store_nbr", "item_nbr"]).sort_index()

        raw_dir = resolve_path(self.config["data"]["raw_dir"])
        stores, _ = load_dimensions(raw_dir)
        flags = build_holiday_flags(raw_dir, stores)
        self._holidays = set(zip(flags["date"], flags["store_nbr"]))
        logger.info(
            "forecaster ready: history to %s, %d series",
            self.history_end.date(), self._history.index.nunique(),
        )

    def predict(
        self,
        store_nbr: int,
        item_nbr: int,
        date: str | pd.Timestamp,
        onpromotion: bool = False,
        transactions: float | None = None,
        oil_price: float | None = None,
        is_holiday: bool | None = None,
    ) -> float:
        """Predicted unit sales for one (store, item, day).

        Raises ValueError when the series is unknown or the date has no
        usable history window.
        """
        when = pd.Timestamp(date)
        if when > self.history_end + pd.Timedelta(days=1):
            raise ValueError(
                f"date {when.date()} is more than one day past available history "
                f"({self.history_end.date()}); recursive multi-step forecasting is not supported"
            )
        try:
            series = self._history.loc[(store_nbr, item_nbr)]
        except KeyError:
            raise ValueError(
                f"no sales history for store {store_nbr} / item {item_nbr}; "
                "cold-start prediction is not supported"
            ) from None

        hist = series[series["date"] < when]
        need = self.seq_len + self.max_lag
        if len(hist) < need or hist["date"].iloc[-1] != when - pd.Timedelta(days=1):
            raise ValueError(
                f"need {need} consecutive days of history ending {when.date() - pd.Timedelta(days=1)} "
                f"for store {store_nbr} / item {item_nbr}"
            )

        frame = self._build_frame(hist.tail(need), when, store_nbr, onpromotion,
                                  transactions, oil_price, is_holiday)
        return self._run_model(frame, store_nbr, item_nbr)

    def predict_batch(self, requests: pd.DataFrame) -> list[dict[str, Any]]:
        """Predict per row of a frame with columns store_nbr, item_nbr, date
        (+ optional onpromotion, transactions, oil_price). Row-level failures
        come back as predicted_sales=None with an error message."""
        # ponytail: row loop, ~ms per row; vectorise per-series if throughput matters
        results: list[dict[str, Any]] = []
        for row in requests.to_dict("records"):
            out = {k: row.get(k) for k in ("store_nbr", "item_nbr", "date")}
            try:
                out["predicted_sales"] = self.predict(
                    store_nbr=int(row["store_nbr"]),
                    item_nbr=int(row["item_nbr"]),
                    date=row["date"],
                    onpromotion=bool(row.get("onpromotion") or False),
                    transactions=_optional_float(row.get("transactions")),
                    oil_price=_optional_float(row.get("oil_price")),
                )
            except (ValueError, KeyError) as exc:
                out["predicted_sales"] = None
                out["error"] = str(exc)
            results.append(out)
        return results

    def _build_frame(
        self,
        hist: pd.DataFrame,
        when: pd.Timestamp,
        store_nbr: int,
        onpromotion: bool,
        transactions: float | None,
        oil_price: float | None,
        is_holiday: bool | None,
    ) -> pd.DataFrame:
        """History tail + one synthetic row for the target day."""
        static = hist.iloc[-1]
        if transactions is None:
            transactions = float(self._store_median_transactions.get(store_nbr, 0.0))
        if oil_price is None:
            prior = self._oil[self._oil.index <= when]
            oil_price = float(prior.iloc[-1] if len(prior) else self._oil.iloc[0])
        if is_holiday is None:
            is_holiday = (when, store_nbr) in self._holidays

        target_row = {
            "date": when,
            # the target day's own sales feed no feature (lags/rollings are
            # shifted); 0.0 instead of NaN keeps pandas concat dtype-clean
            "unit_sales": 0.0,
            "onpromotion": int(onpromotion),
            "transactions": float(transactions),
            "dcoilwtico": float(oil_price),
            "is_holiday": int(is_holiday),
            **{c: static[c] for c in _STATIC_COLS},
        }
        frame = pd.concat(
            [hist[_FRAME_COLS].reset_index(drop=True), pd.DataFrame([target_row])],
            ignore_index=True,
        )
        return frame

    def _run_model(self, frame: pd.DataFrame, store_nbr: int, item_nbr: int) -> float:
        """Replay training transforms on the small frame and run the model."""
        fcfg = self.artifacts["features_config"]
        series_mean = float(
            self.artifacts["series_means"].get(
                f"{store_nbr}_{item_nbr}", self.artifacts["global_mean_log"]
            )
        )
        frame = frame.copy()
        frame["store_nbr"], frame["item_nbr"] = store_nbr, item_nbr
        frame[SERIES_MEAN] = np.float32(series_mean)
        frame = add_calendar_features(frame)
        frame = add_lag_rolling_features(
            frame, fcfg["lags"], fcfg["rolling_mean_windows"], fcfg["rolling_std_windows"]
        )
        frame = frame.dropna(subset=lag_rolling_columns(fcfg)).reset_index(drop=True)
        if len(frame) < self.seq_len:
            raise ValueError("history window too short after feature warm-up")
        frame = encode_categoricals(frame, self.artifacts["vocabs"])
        frame = scale_numerics(frame, self.artifacts["scaler"])

        window = frame.tail(self.seq_len)
        x_num = torch.from_numpy(
            window[self.artifacts["num_features"]].to_numpy(np.float32)
        ).unsqueeze(0)
        x_cat = torch.from_numpy(
            window[[f"{c}_idx" for c in CAT_FEATURES]].iloc[-1].to_numpy(np.int64)
        ).unsqueeze(0)
        with torch.no_grad():
            pred_centered = self.model(x_num, x_cat).item()
        return float(max(np.expm1(pred_centered + series_mean), 0.0))


def _optional_float(value: Any) -> float | None:
    """None for missing/NaN, float otherwise."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)
