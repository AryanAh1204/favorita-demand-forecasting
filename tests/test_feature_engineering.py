"""Unit tests for feature engineering: calendar, lags/rolling (leakage),
encoding and scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    add_calendar_features,
    add_lag_rolling_features,
    encode_categoricals,
    fit_scaler,
    fit_vocabs,
    scale_numerics,
)


def _series(store: int = 1, item: int = 10, n: int = 40, mean: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "store_nbr": store,
            "item_nbr": item,
            "date": pd.date_range("2017-01-01", periods=n),
            "unit_sales": np.arange(n, dtype="float32"),
            "series_mean": np.float32(mean),
        }
    )


def test_calendar_features() -> None:
    df = add_calendar_features(_series())
    first = df.iloc[0]  # 2017-01-01 was a Sunday
    assert (first.day, first.month, first.year) == (1, 1, 2017)
    assert first.day_of_week == 6 and first.is_weekend == 1
    assert first.quarter == 1 and first.week == 52  # ISO week of Jan 1 2017

    monday = df.iloc[1]
    assert monday.day_of_week == 0 and monday.is_weekend == 0


def test_lag_values_and_no_leakage() -> None:
    df = add_lag_rolling_features(_series(), lags=[1, 7], mean_windows=[7], std_windows=[7])
    t = 20
    log = np.log1p(df.unit_sales.to_numpy())

    assert df.sales_lag_1.iloc[t] == pytest.approx(log[t - 1])
    assert df.sales_lag_7.iloc[t] == pytest.approx(log[t - 7])
    # rolling stats at t summarise t-7..t-1 and must exclude day t itself
    assert df.rolling_mean_7.iloc[t] == pytest.approx(log[t - 7 : t].mean(), rel=1e-5)
    assert df.rolling_std_7.iloc[t] == pytest.approx(log[t - 7 : t].std(ddof=1), rel=1e-4)
    # warm-up rows are NaN, not fabricated
    assert df.sales_lag_7.iloc[:7].isna().all()


def test_lags_are_centered_by_series_mean() -> None:
    df = add_lag_rolling_features(_series(mean=2.0), lags=[1], mean_windows=[7], std_windows=[7])
    t = 10
    expected = np.log1p(df.unit_sales.iloc[t - 1]) - 2.0
    assert df.sales_lag_1.iloc[t] == pytest.approx(expected)
    assert df.sales_centered.iloc[t] == pytest.approx(np.log1p(df.unit_sales.iloc[t]) - 2.0)


def test_lags_do_not_cross_series_boundaries() -> None:
    df = pd.concat([_series(store=1), _series(store=2)], ignore_index=True)
    df = df.sort_values(["store_nbr", "item_nbr", "date"]).reset_index(drop=True)
    df = add_lag_rolling_features(df, lags=[1], mean_windows=[7], std_windows=[7])

    second_series_start = 40
    assert np.isnan(df.sales_lag_1.iloc[second_series_start])
    assert np.isnan(df.rolling_mean_7.iloc[second_series_start])


def test_encode_unknown_maps_to_zero() -> None:
    df = _series()
    df["family"], df["store_type"], df["cluster"] = "GROCERY I", "A", 1
    vocabs = fit_vocabs(df)
    assert min(vocabs["item_nbr"].values()) == 1  # 0 stays reserved

    new = df.copy()
    new["item_nbr"] = 99999  # unseen item
    encoded = encode_categoricals(new, vocabs)
    assert (encoded["item_nbr_idx"] == 0).all()
    assert (encode_categoricals(df.copy(), vocabs)["item_nbr_idx"] == vocabs["item_nbr"]["10"]).all()


def test_scaler_fits_on_train_rows_only() -> None:
    df = _series()
    train_mask = df["date"] <= pd.Timestamp("2017-01-20")
    stats = fit_scaler(df, ["unit_sales"], train_mask)
    scaled = scale_numerics(df.copy(), stats)

    train_scaled = scaled.loc[train_mask, "unit_sales"]
    assert train_scaled.mean() == pytest.approx(0.0, abs=1e-6)
    # later (val) rows are shifted by the same train statistics, not re-centred
    assert scaled.loc[~train_mask, "unit_sales"].mean() > 0
