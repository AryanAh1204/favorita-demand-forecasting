"""Unit tests for preprocessing: dense grid and holiday-flag logic."""

from __future__ import annotations

import pandas as pd

from src.preprocessing import build_dense_grid, build_holiday_flags, load_train


def test_load_train_parses_onpromotion_strings(tmp_path) -> None:
    """Regression: onpromotion arrives as 'True'/'False' strings (dtype pin);
    a naive == True comparison silently zeroes the whole feature."""
    csv = tmp_path / "train.csv"
    csv.write_text(
        "id,date,store_nbr,item_nbr,unit_sales,onpromotion\n"
        "0,2017-01-01,1,10,5.0,True\n"
        "1,2017-01-02,1,10,3.0,False\n"
        "2,2017-01-03,1,10,-2.0,\n"
    )
    train = load_train(tmp_path)
    assert train["onpromotion"].tolist() == [1, 0, 0]
    assert train["unit_sales"].tolist() == [5.0, 3.0, 0.0]  # returns clipped


def test_dense_grid_fills_missing_days_with_zero() -> None:
    train = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-01", "2017-01-03", "2017-01-01"]),
            "store_nbr": [1, 1, 2],
            "item_nbr": [10, 10, 10],
            "unit_sales": [5.0, 7.0, 3.0],
            "onpromotion": [0, 1, 0],
        }
    )
    grid = build_dense_grid(train)

    assert len(grid) == 6  # 2 observed pairs x 3 calendar days
    s1 = grid[(grid.store_nbr == 1) & (grid.item_nbr == 10)].sort_values("date")
    assert s1.unit_sales.tolist() == [5.0, 0.0, 7.0]
    assert s1.onpromotion.tolist() == [0, 0, 1]


def test_dense_grid_trims_pre_launch_zeros() -> None:
    train = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-01", "2017-01-03", "2017-01-03"]),
            "store_nbr": [1, 1, 2],
            "item_nbr": [10, 10, 20],
            "unit_sales": [1.0, 2.0, 3.0],
            "onpromotion": [0, 0, 0],
        }
    )
    grid = build_dense_grid(train)
    # series (2, 20) first sold on Jan 3 -> no fabricated zeros before launch
    s2 = grid[(grid.store_nbr == 2) & (grid.item_nbr == 20)]
    assert s2.date.min() == pd.Timestamp("2017-01-03") and len(s2) == 1
    # series (1, 10) still spans its own full range with the gap zero-filled
    assert len(grid[(grid.store_nbr == 1) & (grid.item_nbr == 10)]) == 3


def test_dense_grid_does_not_invent_unseen_pairs() -> None:
    train = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-01", "2017-01-02"]),
            "store_nbr": [1, 2],
            "item_nbr": [10, 20],
            "unit_sales": [1.0, 2.0],
            "onpromotion": [0, 0],
        }
    )
    grid = build_dense_grid(train)
    pairs = set(map(tuple, grid[["store_nbr", "item_nbr"]].drop_duplicates().to_numpy()))
    assert pairs == {(1, 10), (2, 20)}  # not the full 2x2 cross


def test_holiday_flags_locale_transfer_and_workday(tmp_path) -> None:
    holidays = pd.DataFrame(
        {
            "date": ["2017-01-01", "2017-01-02", "2017-01-03", "2017-01-04", "2017-01-05", "2017-01-06"],
            "type": ["Holiday", "Holiday", "Transfer", "Work Day", "Holiday", "Event"],
            "locale": ["National", "National", "National", "National", "Regional", "Local"],
            "locale_name": ["Ecuador", "Ecuador", "Ecuador", "Ecuador", "StateA", "CityB"],
            "description": ["new year", "moved away", "observed here", "make-up day", "regional", "city fest"],
            "transferred": [False, True, False, False, False, False],
        }
    )
    holidays.to_csv(tmp_path / "holidays_events.csv", index=False)
    stores = pd.DataFrame(
        {"store_nbr": [1, 2], "city": ["CityA", "CityB"], "state": ["StateA", "StateB"]}
    )

    flags = build_holiday_flags(tmp_path, stores)
    got = set(zip(flags["date"].dt.strftime("%Y-%m-%d"), flags["store_nbr"]))

    assert got == {
        ("2017-01-01", 1), ("2017-01-01", 2),  # national hits all stores
        ("2017-01-03", 1), ("2017-01-03", 2),  # transfer = actually observed
        ("2017-01-05", 1),                     # regional -> matching state only
        ("2017-01-06", 2),                     # local -> matching city only
    }
    # transferred-away day and Work Day never appear
    assert "2017-01-02" not in flags["date"].dt.strftime("%Y-%m-%d").values
    assert "2017-01-04" not in flags["date"].dt.strftime("%Y-%m-%d").values
