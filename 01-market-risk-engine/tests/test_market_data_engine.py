"""Offline unit tests for the Market Data Extraction Engine."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import market_data_engine as mde


def _imported_module_names(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.update(node.module.split("."))
    return names


def test_clean_drops_all_nan_rows_and_preserves_asset_order() -> None:
    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    raw = pd.DataFrame(
        {
            "MSFT": [100.0, 101.0, np.nan, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, np.nan],
            "AAPL": [200.0, 202.0, np.nan, 204.0, 205.0, 206.0, 207.0, 208.0, 209.0, np.nan],
        },
        index=dates,
    )

    result = mde.clean_price_data(raw, assets=["AAPL", "MSFT"], min_observations=5)
    assert list(result.prices.columns) == ["AAPL", "MSFT"]
    assert result.report.raw_rows == 10
    assert result.report.dropped_all_nan_rows == 2
    assert result.report.cleaned_rows == 8
    assert not result.prices.isna().any().any()


def test_clean_sorts_dates_and_deduplicates_keeping_last() -> None:
    raw = pd.DataFrame(
        {
            "AAPL": [103.0, 100.0, 101.5, 102.0, 101.0],
        },
        index=[
            "2025-01-06",
            "2025-01-02",
            "2025-01-03",
            "2025-01-04",
            "2025-01-03",
        ],
    )
    # Using tz-aware index on second check isn't needed here; check sort + keep='last'.
    result = mde.clean_price_data(raw, assets=["AAPL"], min_observations=3)
    assert list(result.prices.index.strftime("%Y-%m-%d")) == [
        "2025-01-02",
        "2025-01-03",
        "2025-01-04",
        "2025-01-06",
    ]
    assert result.report.duplicate_dates_removed == 1
    # Because mergesort is stable, the later appearance (101.0) on 2025-01-03 is kept.
    assert result.prices.loc[pd.Timestamp("2025-01-03"), "AAPL"] == pytest.approx(101.0)


def test_clean_nullifies_non_positive_ffills_short_gaps_and_drops_incomplete() -> None:
    dates = pd.date_range("2025-01-01", periods=12, freq="B")
    aapl = [np.nan, 100.0, 101.0, 0.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0]
    msft = [200.0, 201.0, 202.0, 203.0, np.nan, np.nan, np.nan, np.nan, 208.0, 209.0, 210.0, -5.0]
    raw = pd.DataFrame({"AAPL": aapl, "MSFT": msft}, index=dates)

    result = mde.clean_price_data(
        raw,
        assets=["AAPL", "MSFT"],
        max_ffill_days=2,
        min_observations=5,
    )
    # Non-positive values: AAPL 0.0 and MSFT -5.0 -> 2 entries nullified
    assert result.report.non_positive_entries_nullified == 2
    # Forward-fills: AAPL gap of 1 cell filled; MSFT interior gap of 4 filled for first 2,
    # and trailing -5.0 nullified cell filled by 1 (total = 4 cells).
    assert result.report.forward_filled_cells == 4
    # Remaining incomplete rows dropped: leading row (AAPL NaN) + 2 days where MSFT exceeded limit=2
    assert result.report.dropped_incomplete_rows == 3
    assert result.report.cleaned_rows == 9
    assert (result.prices > 0.0).all().all()
    assert result.prices.loc[dates[3], "AAPL"] == pytest.approx(101.0)


def test_clean_raises_on_missing_ticker_or_insufficient_rows() -> None:
    dates = pd.date_range("2025-01-01", periods=5, freq="B")
    raw = pd.DataFrame({"AAPL": [100, 101, 102, 103, 104]}, index=dates)

    with pytest.raises(ValueError, match="Missing requested ticker"):
        mde.clean_price_data(raw, assets=["AAPL", "GOOG"], min_observations=3)

    with pytest.raises(ValueError, match="Insufficient clean price observations"):
        mde.clean_price_data(raw, assets=["AAPL"], min_observations=10)


def test_extract_and_clean_csv_round_trip(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw_prices.csv"
    out_csv = tmp_path / "cleaned_prices.csv"

    dates = pd.date_range("2025-01-01", periods=35, freq="B")
    raw = pd.DataFrame(
        {
            "MSFT": np.linspace(300.0, 320.0, 35),
            "AAPL": np.linspace(150.0, 165.0, 35),
        },
        index=dates,
    )
    raw.to_csv(raw_csv, index_label="Date")

    result = mde.extract_and_clean_prices(
        assets=["AAPL", "MSFT"],
        source="csv",
        csv_path=raw_csv,
        min_observations=30,
        output_csv=out_csv,
    )
    assert out_csv.exists()
    assert result.report.source == "csv"
    assert result.report.is_synthetic is False
    assert list(result.prices.columns) == ["AAPL", "MSFT"]
    reloaded = pd.read_csv(out_csv, index_col=0, parse_dates=True)
    pd.testing.assert_frame_equal(result.prices, reloaded, check_freq=False)


def test_companion_module_does_not_import_var_engine() -> None:
    imports = _imported_module_names(SRC_DIR / "market_data_engine.py")
    assert "var_engine" not in imports


def test_csv_cutoff_excludes_future_and_never_backfills(tmp_path, caplog):
    path = tmp_path / "prices.csv"
    path.write_text(
        "Date,A,B\n2024-01-01,10,\n2024-01-02,20,2\n2024-01-03,,3\n2024-01-04,900,900\n"
    )

    def snapshot():
        return mde.extract_and_clean_prices(
            ["A", "B"], source="csv", csv_path=path, end_date="2024-01-04", min_observations=2
        )

    result = snapshot()
    assert result.prices.values.tolist() == [[20, 2], [20, 3]]
    assert result.report.forward_filled_cells == 1
    assert "forward_filled_cells" in caplog.text
    path.write_text(path.read_text().replace("900,900", "1,1"))
    pd.testing.assert_frame_equal(snapshot().prices, result.prices)


def test_synthetic_seed_and_exclusive_end():
    result = mde.extract_and_clean_prices(
        ["A"], source="synthetic", end_date="2024-01-04", min_observations=2
    )
    expected = mde.generate_synthetic_raw_prices(["A"], seed=42).iloc[:3]
    pd.testing.assert_frame_equal(result.prices, expected)


def test_yahoo_unavailable_never_falls_back(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(download=lambda *a, **kw: pd.DataFrame())
    )
    with pytest.raises(RuntimeError, match="no price data"):
        mde.extract_and_clean_prices(["A"], source="yahoo")


@pytest.mark.parametrize("bad", [np.inf, "oops", -np.inf])
def test_malformed_prices_rejected(bad):
    raw = pd.DataFrame({"A": [1, bad, 2]}, index=pd.date_range("2024-01-01", periods=3))
    with pytest.raises(ValueError):
        mde.clean_price_data(raw, ["A"], min_observations=2)


def test_duplicate_headers_rejected(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("Date,A,A\n2024-01-01,1,2\n")
    with pytest.raises(ValueError, match="unique"):
        mde.load_csv_raw_prices(path)
