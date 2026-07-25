"""Load, clean and merge the raw Favorita CSVs into one dense daily sales table.

train.csv only contains rows for days on which an item actually sold, so the
data is re-indexed onto a dense (store, item, date) grid with unit_sales = 0
on the missing days — lag features and LSTM windows need those explicit zeros.

Output: <data.processed_dir>/sales.parquet

Run:
    python -m src.preprocessing [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

_CHUNK_ROWS = 5_000_000


def load_train(
    raw_dir: Path,
    start_date: str | None = None,
    stores: list[int] | None = None,
) -> pd.DataFrame:
    """Stream train.csv, keeping rows on/after ``start_date`` (and given stores).

    Cleans as it goes: negative unit_sales (returns) are clipped to 0, NaN
    onpromotion (unknown promo state) becomes 0, and duplicate
    (date, store, item) rows keep the last occurrence.
    """
    cutoff = pd.Timestamp(start_date) if start_date else None
    chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(
        raw_dir / "train.csv",
        usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
        dtype={
            "store_nbr": "int8",
            "item_nbr": "int32",
            "unit_sales": "float32",
            "onpromotion": "object",  # empty/True/False mix; resolved via .eq(True)
        },
        parse_dates=["date"],
        chunksize=_CHUNK_ROWS,
    )
    # ponytail: holds all post-cutoff rows in RAM (~2 GB for 2016+); switch to
    # a two-pass chunked filter if this ever OOMs
    for chunk in reader:
        if cutoff is not None:
            chunk = chunk[chunk["date"] >= cutoff]
        if stores:
            chunk = chunk[chunk["store_nbr"].isin(stores)]
        if chunk.empty:
            continue
        chunk = chunk.copy()
        # dtype=object keeps the raw "True"/"False" strings; cover bools too
        chunk["onpromotion"] = chunk["onpromotion"].isin([True, "True"]).astype("int8")
        chunk["unit_sales"] = chunk["unit_sales"].clip(lower=0)
        chunks.append(chunk)

    train = pd.concat(chunks, ignore_index=True)
    train = train.drop_duplicates(subset=["date", "store_nbr", "item_nbr"], keep="last")
    logger.info(
        "train: %d rows, %s to %s",
        len(train), train["date"].min().date(), train["date"].max().date(),
    )
    return train


def filter_top_items(train: pd.DataFrame, top_n: int | None) -> pd.DataFrame:
    """Keep only the ``top_n`` items by total units sold (None = keep all)."""
    if not top_n:
        return train
    top = train.groupby("item_nbr")["unit_sales"].sum().nlargest(top_n).index
    out = train[train["item_nbr"].isin(top)]
    logger.info("top-%d items filter: %d -> %d rows", top_n, len(train), len(out))
    return out


def build_dense_grid(train: pd.DataFrame) -> pd.DataFrame:
    """Expand each observed (store, item) pair to a gap-free daily calendar.

    Days without a sales row get unit_sales = 0 and onpromotion = 0. Each
    series starts at its own first recorded sale: zeros before that are not
    real demand (item not launched / store not open yet) and would teach the
    model that live series sell nothing. Series may therefore have different
    lengths. Pairs that never sold in the window are not invented.
    """
    pairs = train[["store_nbr", "item_nbr"]].drop_duplicates()
    dates = pd.DataFrame(
        {"date": pd.date_range(train["date"].min(), train["date"].max(), freq="D")}
    )
    grid = pairs.merge(dates, how="cross")
    grid = grid.merge(train, on=["store_nbr", "item_nbr", "date"], how="left")

    first_sale = (
        train[train["unit_sales"] > 0]
        .groupby(["store_nbr", "item_nbr"])["date"]
        .min()
        .rename("first_sale")
    )
    grid = grid.join(first_sale, on=["store_nbr", "item_nbr"])
    grid = grid[grid["date"] >= grid["first_sale"]].drop(columns="first_sale")

    grid["unit_sales"] = grid["unit_sales"].fillna(0).astype("float32")
    grid["onpromotion"] = grid["onpromotion"].fillna(0).astype("int8")
    logger.info(
        "dense grid: %d pairs, %d rows (%.1f%% zero-sale days)",
        len(pairs), len(grid), 100 * (grid["unit_sales"] == 0).mean(),
    )
    return grid


def load_dimensions(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load stores.csv and items.csv (store 'type' renamed to store_type)."""
    stores = pd.read_csv(raw_dir / "stores.csv", dtype={"store_nbr": "int8", "cluster": "int8"})
    stores = stores.rename(columns={"type": "store_type"}).drop_duplicates("store_nbr")
    items = pd.read_csv(
        raw_dir / "items.csv",
        dtype={"item_nbr": "int32", "class": "int16", "perishable": "int8"},
    ).drop_duplicates("item_nbr")
    return stores, items


def load_oil(raw_dir: Path, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily WTI oil price on the full calendar; gaps (weekends) ffill/bfill."""
    oil = pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"]).drop_duplicates("date")
    oil = oil.set_index("date").reindex(dates)
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill().astype("float32")
    return oil.rename_axis("date").reset_index()


def load_transactions(raw_dir: Path) -> pd.DataFrame:
    """Daily store-level transaction counts."""
    return pd.read_csv(
        raw_dir / "transactions.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int8", "transactions": "int32"},
    ).drop_duplicates(subset=["date", "store_nbr"])


def build_holiday_flags(raw_dir: Path, stores: pd.DataFrame) -> pd.DataFrame:
    """Binary per-(date, store) holiday flag honouring locale and transfers.

    A row counts as celebrated when type != 'Work Day' and it was not
    transferred away (moved holidays are re-listed under type 'Transfer' on
    the day they are actually observed). National events hit every store,
    Regional the stores of that state, Local the stores of that city.
    """
    hol = pd.read_csv(raw_dir / "holidays_events.csv", parse_dates=["date"])
    hol = hol[(hol["type"] != "Work Day") & ~hol["transferred"]]

    national = hol.loc[hol["locale"] == "National", ["date"]].merge(
        stores[["store_nbr"]], how="cross"
    )
    regional = hol.loc[hol["locale"] == "Regional", ["date", "locale_name"]].merge(
        stores[["store_nbr", "state"]], left_on="locale_name", right_on="state"
    )[["date", "store_nbr"]]
    local = hol.loc[hol["locale"] == "Local", ["date", "locale_name"]].merge(
        stores[["store_nbr", "city"]], left_on="locale_name", right_on="city"
    )[["date", "store_nbr"]]

    flags = pd.concat([national, regional, local]).drop_duplicates()
    flags["is_holiday"] = np.int8(1)
    return flags


def preprocess(config: dict[str, Any]) -> pd.DataFrame:
    """Run the full preprocessing pipeline and write sales.parquet."""
    data_cfg = config["data"]
    raw_dir = resolve_path(data_cfg["raw_dir"])

    train = load_train(raw_dir, data_cfg.get("start_date"), data_cfg.get("stores"))
    train = filter_top_items(train, data_cfg.get("top_n_items"))
    grid = build_dense_grid(train)
    del train

    stores, items = load_dimensions(raw_dir)
    grid = grid.merge(stores, on="store_nbr", how="left")
    grid = grid.merge(items, on="item_nbr", how="left")

    dates = pd.date_range(grid["date"].min(), grid["date"].max(), freq="D")
    grid = grid.merge(load_oil(raw_dir, dates), on="date", how="left")

    grid = grid.merge(load_transactions(raw_dir), on=["date", "store_nbr"], how="left")
    grid["transactions"] = grid["transactions"].fillna(0).astype("int32")

    grid = grid.merge(build_holiday_flags(raw_dir, stores), on=["date", "store_nbr"], how="left")
    grid["is_holiday"] = grid["is_holiday"].fillna(0).astype("int8")

    for col in ("city", "state", "store_type", "family"):
        grid[col] = grid[col].astype("category")
    grid = grid.sort_values(["store_nbr", "item_nbr", "date"]).reset_index(drop=True)

    out_dir = resolve_path(data_cfg["processed_dir"], mkdir=True)
    out_path = out_dir / "sales.parquet"
    grid.to_parquet(out_path, index=False)
    logger.info(
        "wrote %s: %d rows x %d cols, %.0f MB",
        out_path, len(grid), grid.shape[1], out_path.stat().st_size / 1e6,
    )
    return grid


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Preprocess raw Favorita CSVs")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    args = parser.parse_args()
    preprocess(load_config(args.config))


if __name__ == "__main__":
    main()
