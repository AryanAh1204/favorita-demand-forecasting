"""Turn the dense sales table into model-ready features plus fitted artifacts.

Reads <processed_dir>/sales.parquet, writes <processed_dir>/features.parquet
and <models_dir>/artifacts.json — the latter holds everything inference must
replay: categorical vocabularies, scaler statistics, feature lists and the
train/validation cutoff.

Every lag/rolling feature is computed on log1p(unit_sales) and shifted so a
row only ever sees strictly-past information (no leakage). The same functions
are reused by inference to guarantee train/serve consistency.

Run:
    python -m src.feature_engineering [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

TARGET = "sales_log"          # log1p(unit_sales)
CENTERED = "sales_centered"   # TARGET minus the series' train-period mean — what the model predicts
SERIES_MEAN = "series_mean"   # per-series mean of TARGET over the training period
UNIT_TARGET = "unit_sales"    # kept alongside for evaluation in real units
KEY_COLS = ["store_nbr", "item_nbr", "date"]
CAT_FEATURES = ["store_nbr", "item_nbr", "family", "store_type", "cluster"]
BINARY_FEATURES = ["onpromotion", "is_holiday", "is_weekend", "perishable"]
CALENDAR_NUMERIC = ["day", "month", "year", "day_of_week", "week", "quarter"]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add day/month/year/day_of_week/week/quarter/is_weekend from `date`."""
    d = df["date"].dt
    df["day"] = d.day.astype("int8")
    df["month"] = d.month.astype("int8")
    df["year"] = d.year.astype("int16")
    df["day_of_week"] = d.dayofweek.astype("int8")
    df["week"] = d.isocalendar().week.astype("int8")
    df["quarter"] = d.quarter.astype("int8")
    df["is_weekend"] = (d.dayofweek >= 5).astype("int8")
    return df


def add_lag_rolling_features(
    df: pd.DataFrame,
    lags: list[int],
    mean_windows: list[int],
    std_windows: list[int],
) -> pd.DataFrame:
    """Per-series lags and shifted rolling stats on the centered log target.

    Expects df sorted by (store_nbr, item_nbr, date) with a SERIES_MEAN
    column already attached. Rolling windows are applied to the 1-day-shifted
    series, so the stat at row t summarises days t-w .. t-1 and never
    includes t itself.
    """
    df[TARGET] = np.log1p(df[UNIT_TARGET]).astype("float32")
    df[CENTERED] = (df[TARGET] - df[SERIES_MEAN]).astype("float32")
    g = df.groupby(["store_nbr", "item_nbr"], sort=False)[CENTERED]
    for k in lags:
        df[f"sales_lag_{k}"] = g.shift(k).astype("float32")

    shifted = g.shift(1)
    sg = shifted.groupby([df["store_nbr"], df["item_nbr"]], sort=False)
    for w in mean_windows:
        df[f"rolling_mean_{w}"] = (
            sg.rolling(w).mean().reset_index(level=[0, 1], drop=True).astype("float32")
        )
    for w in std_windows:
        df[f"rolling_std_{w}"] = (
            sg.rolling(w).std().reset_index(level=[0, 1], drop=True).astype("float32")
        )
    return df


def lag_rolling_columns(features_cfg: dict[str, Any]) -> list[str]:
    """Names of the lag/rolling columns produced for a given features config."""
    return (
        [f"sales_lag_{k}" for k in features_cfg["lags"]]
        + [f"rolling_mean_{w}" for w in features_cfg["rolling_mean_windows"]]
        + [f"rolling_std_{w}" for w in features_cfg["rolling_std_windows"]]
    )


def fit_vocabs(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Build a value->index vocabulary per categorical (0 reserved for unknown)."""
    return {
        col: {str(v): i + 1 for i, v in enumerate(sorted(df[col].unique()))}
        for col in CAT_FEATURES
    }


def encode_categoricals(df: pd.DataFrame, vocabs: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Map categorical columns to `<col>_idx` embedding indices (unknown -> 0)."""
    for col, vocab in vocabs.items():
        df[f"{col}_idx"] = df[col].astype(str).map(vocab).fillna(0).astype("int64")
    return df


def fit_scaler(
    df: pd.DataFrame, cols: list[str], train_mask: pd.Series
) -> dict[str, dict[str, float]]:
    """Mean/std per column, fitted on training-period rows only."""
    stats: dict[str, dict[str, float]] = {}
    for col in cols:
        s = df.loc[train_mask, col]
        std = float(s.std())
        stats[col] = {"mean": float(s.mean()), "std": std if std > 1e-8 else 1.0}
    return stats


def scale_numerics(df: pd.DataFrame, stats: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Standardise columns in-place using previously fitted statistics."""
    for col, st in stats.items():
        df[col] = ((df[col] - st["mean"]) / st["std"]).astype("float32")
    return df


def engineer_features(config: dict[str, Any]) -> pd.DataFrame:
    """Run the full feature pipeline; write features.parquet + artifacts.json."""
    fcfg = config["features"]
    processed_dir = resolve_path(config["data"]["processed_dir"])

    df = pd.read_parquet(processed_dir / "sales.parquet")
    df = df.sort_values(KEY_COLS[:2] + ["date"]).reset_index(drop=True)
    logger.info("loaded %d rows", len(df))

    cutoff = df["date"].max() - pd.Timedelta(days=config["training"]["val_days"])
    train_mask = df["date"] <= cutoff

    # per-series level (train period only): the model predicts deviations
    # from it, so one network can serve series spanning orders of magnitude
    log_sales = np.log1p(df[UNIT_TARGET])
    means = log_sales[train_mask].groupby(
        [df.loc[train_mask, "store_nbr"], df.loc[train_mask, "item_nbr"]]
    ).mean()
    global_mean = float(log_sales[train_mask].mean())
    keys = pd.MultiIndex.from_frame(df[["store_nbr", "item_nbr"]])
    df[SERIES_MEAN] = means.reindex(keys).to_numpy()
    df[SERIES_MEAN] = df[SERIES_MEAN].fillna(global_mean).astype("float32")

    df = add_calendar_features(df)
    df = add_lag_rolling_features(
        df, fcfg["lags"], fcfg["rolling_mean_windows"], fcfg["rolling_std_windows"]
    )
    history_cols = lag_rolling_columns(fcfg)
    df = df.dropna(subset=history_cols).reset_index(drop=True)
    logger.info("after lag warm-up drop: %d rows", len(df))

    vocabs = fit_vocabs(df)
    df = encode_categoricals(df, vocabs)

    num_features = CALENDAR_NUMERIC + ["dcoilwtico", "transactions"] + history_cols
    scaler = fit_scaler(df, num_features, df["date"] <= cutoff)
    df = scale_numerics(df, scaler)

    model_num_features = num_features + BINARY_FEATURES
    idx_cols = [f"{c}_idx" for c in CAT_FEATURES]
    out = df[KEY_COLS + [UNIT_TARGET, CENTERED, SERIES_MEAN] + model_num_features + idx_cols]

    artifacts = {
        "target": CENTERED,
        "unit_target": UNIT_TARGET,
        "series_mean_col": SERIES_MEAN,
        "num_features": model_num_features,
        "cat_features": CAT_FEATURES,
        "vocab_sizes": {c: len(v) for c, v in vocabs.items()},
        "vocabs": vocabs,
        "scaler": scaler,
        "series_means": {f"{s}_{i}": round(float(v), 6) for (s, i), v in means.items()},
        "global_mean_log": global_mean,
        "val_cutoff": str(cutoff.date()),
        "features_config": fcfg,
    }
    models_dir = resolve_path(config["paths"]["models_dir"], mkdir=True)
    artifacts_path = models_dir / "artifacts.json"
    artifacts_path.write_text(json.dumps(artifacts, indent=2))

    out_path = processed_dir / "features.parquet"
    out.to_parquet(out_path, index=False)
    logger.info(
        "wrote %s (%d rows x %d cols) and %s | val cutoff %s",
        out_path, len(out), out.shape[1], artifacts_path, cutoff.date(),
    )
    return out


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build model features")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    args = parser.parse_args()
    engineer_features(load_config(args.config))


if __name__ == "__main__":
    main()
