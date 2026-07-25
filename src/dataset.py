"""PyTorch datasets: sliding windows over flat per-series feature arrays.

The (sorted) feature table becomes flat contiguous arrays
    x_num      [N, F]  numeric features per row (float32)
    x_cat      [S, C]  static categorical indices per series (int64)
    series_id  [N]     row -> series lookup (int32)
    y          [N]     centered log target
A sample is addressed by its target row r and is just two numpy slices:
rows r-L+1..r of x_num plus the series' static categoricals. A row is a
valid target only when it has L-1 predecessors *within its own series*, so
windows never cross series boundaries and series may have unequal lengths
(each starts at its first real sale).

The train/validation split is by target date (last ``val_days`` days are
validation); validation windows may reach back into the training period,
which is standard and leak-free.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from src.utils import get_logger

logger = get_logger(__name__)


class WindowedSalesDataset(Dataset):
    """Sliding-window dataset addressed by flat target-row indices."""

    def __init__(
        self,
        x_num: np.ndarray,
        x_cat: np.ndarray,
        series_id: np.ndarray,
        y: np.ndarray,
        target_rows: np.ndarray,
        seq_len: int,
    ) -> None:
        self.x_num, self.x_cat, self.series_id, self.y = x_num, x_cat, series_id, y
        self.target_rows = target_rows
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.target_rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = int(self.target_rows[i])
        window = self.x_num[r - self.seq_len + 1 : r + 1]
        return (
            torch.from_numpy(window),
            torch.from_numpy(self.x_cat[self.series_id[r]]),
            torch.tensor(self.y[r]),
        )


def build_datasets(
    df: pd.DataFrame, config: dict[str, Any], artifacts: dict[str, Any]
) -> tuple[WindowedSalesDataset, WindowedSalesDataset, dict[str, Any]]:
    """Flat arrays + time-split datasets, plus a meta dict for evaluation.

    Expects df sorted by (store_nbr, item_nbr, date) — series contiguous.
    """
    seq_len = int(config["model"]["sequence_length"])

    series_id, _ = pd.factorize(
        pd.MultiIndex.from_frame(df[["store_nbr", "item_nbr"]]), sort=False
    )
    series_id = series_id.astype(np.int32)
    series_start_rows = np.r_[0, np.flatnonzero(np.diff(series_id)) + 1]

    x_num = df[artifacts["num_features"]].to_numpy(np.float32)
    idx_cols = [f"{c}_idx" for c in artifacts["cat_features"]]
    x_cat = df[idx_cols].to_numpy(np.int64)[series_start_rows]
    y = df[artifacts["target"]].to_numpy(np.float32)

    # a row can be a target only with seq_len-1 predecessors in its series
    row_in_series = np.arange(len(df)) - series_start_rows[series_id]
    eligible = row_in_series >= seq_len - 1
    dates = df["date"].to_numpy()
    is_val = dates > np.datetime64(artifacts["val_cutoff"])

    train_ds = WindowedSalesDataset(
        x_num, x_cat, series_id, y, np.flatnonzero(eligible & ~is_val), seq_len
    )
    val_ds = WindowedSalesDataset(
        x_num, x_cat, series_id, y, np.flatnonzero(eligible & is_val), seq_len
    )
    logger.info(
        "arrays: %d series, %d rows, %d features | windows: %d train / %d val",
        len(series_start_rows), len(df), x_num.shape[1], len(train_ds), len(val_ds),
    )

    meta = {
        "series_id": series_id,
        "series_start_rows": series_start_rows,
        "dates": df["date"],
        "units": df[artifacts["unit_target"]].to_numpy(np.float32),
    }
    return train_ds, val_ds, meta


def make_loaders(
    train_ds: WindowedSalesDataset,
    val_ds: WindowedSalesDataset,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    """Training loader (random subsample per epoch) and sequential val loader."""
    tcfg = config["training"]
    n_samples = min(int(tcfg["samples_per_epoch"]), len(train_ds))
    sampler = RandomSampler(train_ds, replacement=True, num_samples=n_samples)
    common: dict[str, Any] = {
        "num_workers": int(tcfg["num_workers"]),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        train_ds, batch_size=int(tcfg["batch_size"]), sampler=sampler, **common
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(tcfg["batch_size"]) * 2, shuffle=False, **common
    )
    return train_loader, val_loader
