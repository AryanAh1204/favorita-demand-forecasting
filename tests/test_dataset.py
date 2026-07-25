"""Unit tests for the windowed dataset: shapes, split, ragged series, purity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dataset import build_datasets

SEQ_LEN = 5
CUTOFF = "2017-02-05"
END = "2017-02-09"
LENGTHS = {1: 40, 2: 30}  # ragged: series 2 launched 10 days later


@pytest.fixture()
def frame() -> pd.DataFrame:
    """Two unequal-length series whose features equal the series id."""
    parts = []
    for sid, ((store, item), n) in enumerate(
        zip([(1, 10), (2, 20)], LENGTHS.values()), start=1
    ):
        parts.append(
            pd.DataFrame(
                {
                    "store_nbr": store,
                    "item_nbr": item,
                    "date": pd.date_range(end=END, periods=n),
                    "unit_sales": float(sid),
                    "sales_centered": float(sid),
                    "f1": float(sid),
                    "f2": float(sid),
                    "store_nbr_idx": sid,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture()
def config() -> dict:
    return {"model": {"sequence_length": SEQ_LEN}}


@pytest.fixture()
def artifacts() -> dict:
    return {
        "num_features": ["f1", "f2"],
        "cat_features": ["store_nbr"],
        "target": "sales_centered",
        "unit_target": "unit_sales",
        "val_cutoff": CUTOFF,
    }


def test_window_counts_and_shapes(frame, config, artifacts) -> None:
    train_ds, val_ds, meta = build_datasets(frame, config, artifacts)

    expected_windows = sum(n - SEQ_LEN + 1 for n in LENGTHS.values())
    assert len(train_ds) + len(val_ds) == expected_windows
    n_val_days = (pd.Timestamp(END) - pd.Timestamp(CUTOFF)).days
    assert len(val_ds) == 2 * n_val_days  # both series live through validation

    x_num, x_cat, y = train_ds[0]
    assert x_num.shape == (SEQ_LEN, 2)
    assert x_cat.shape == (1,)
    assert y.ndim == 0
    assert meta["units"].shape == (len(frame),)
    assert meta["series_start_rows"].tolist() == [0, LENGTHS[1]]


def test_windows_never_mix_series(frame, config, artifacts) -> None:
    train_ds, val_ds, _ = build_datasets(frame, config, artifacts)
    for ds in (train_ds, val_ds):
        for i in range(len(ds)):
            x_num, x_cat, y = ds[i]
            values = np.unique(x_num.numpy())
            assert len(values) == 1, "window mixes rows from different series"
            assert float(values[0]) == float(y) == float(x_cat[0])


def test_early_rows_of_each_series_are_not_targets(frame, config, artifacts) -> None:
    train_ds, val_ds, meta = build_datasets(frame, config, artifacts)
    targets = np.concatenate([train_ds.target_rows, val_ds.target_rows])
    for start in meta["series_start_rows"]:
        assert not np.isin(np.arange(start, start + SEQ_LEN - 1), targets).any()


def test_val_targets_all_after_cutoff(frame, config, artifacts) -> None:
    _, val_ds, meta = build_datasets(frame, config, artifacts)
    val_dates = meta["dates"].iloc[val_ds.target_rows]
    assert (val_dates > pd.Timestamp(CUTOFF)).all()
