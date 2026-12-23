"""Companion Model: Market Data Extraction Engine.

Standalone module responsible solely for pulling and cleaning historical daily
closing prices for a list of assets. It contains no portfolio holdings or Value
at Risk logic and does not import ``var_engine``.
"""

from __future__ import annotations

import argparse
import logging
import csv
from datetime import date
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CleaningReport:
    """Audit summary of raw-to-cleaned daily price processing."""

    source: str
    is_synthetic: bool
    assets: list[str]
    raw_rows: int
    cleaned_rows: int
    dropped_all_nan_rows: int
    duplicate_dates_removed: int
    non_positive_entries_nullified: int
    forward_filled_cells: int
    dropped_incomplete_rows: int
    start_date: str
    end_date: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractionResult:
    """Cleaned historical daily closing prices plus cleaning metadata."""

    prices: pd.DataFrame
    report: CleaningReport


def _validate_assets(assets: Sequence[str]) -> list[str]:
    if not isinstance(assets, Sequence) or isinstance(assets, str) or not assets:
        raise ValueError("assets must be a non-empty sequence of ticker symbols.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in assets:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Invalid ticker symbol: {raw!r}.")
        symbol = raw.strip()
        if symbol in seen:
            raise ValueError(f"Duplicate ticker symbol in assets: {symbol!r}.")
        cleaned.append(symbol)
        seen.add(symbol)
    return cleaned


def _dates(start, end=None):
    for value in (start, end):
        if value is not None and (
            not isinstance(value, str) or date.fromisoformat(value).isoformat() != value
        ):
            raise ValueError("Expected YYYY-MM-DD dates.")
    if end and start and end <= start:
        raise ValueError("end_date must be after start_date.")


def _integer(value, minimum, name):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Expected a non-empty CSV path.")
    return Path(value)


def pull_yahoo_raw_prices(
    assets: Sequence[str],
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download auto-adjusted daily closing prices from Yahoo Finance.

    Raises RuntimeError if Yahoo Finance fails or returns no data. Never falls
    back silently to synthetic prices.
    """
    tickers = _validate_assets(assets)
    if start_date is None:
        raise ValueError("start_date is required.")
    _dates(start_date, end_date)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is required for --source yahoo. Install dependencies from "
            "requirements.txt, or pass --source csv --csv-path <file> or "
            "--source synthetic."
        ) from exc

    try:
        raw = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"Failed to download historical prices from Yahoo Finance for {tickers}: {exc}. "
            "No automatic fallback was used. Re-run with --source csv --csv-path <file> "
            "or --source synthetic if offline."
        ) from exc

    if raw is None or raw.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no price data for {tickers} "
            f"(start={start_date!r}, end={end_date!r}). "
            "Re-run with --source csv --csv-path <file> or --source synthetic if offline."
        )

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        if "Close" not in level_0:
            raise RuntimeError(
                f"Expected 'Close' price level in Yahoo Finance response; got {list(level_0.unique())}."
            )
        close = raw["Close"]
    else:
        if "Close" in raw.columns and len(tickers) == 1:
            close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        else:
            close = raw

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    else:
        close = close.copy()

    if any(t not in close or close[t].isna().all() for t in tickers):
        raise RuntimeError(f"Yahoo Finance returned incomplete symbols for {tickers}.")
    return close


def load_csv_raw_prices(csv_path: str | Path) -> pd.DataFrame:
    """Load raw daily closing prices from a CSV file.

    Uses a ``Date`` column if present; otherwise uses the first column as the
    date index.
    """
    path = _path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Price CSV file not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        try:
            header = next(csv.reader(stream), [])
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV header in {path}: {exc}") from exc
    if len(header) < 2 or len(set(header)) != len(header):
        raise ValueError("Expected a date and unique asset columns in price CSV.")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Price CSV file is empty: {path}")
    if "Date" in df.columns:
        df = df.set_index("Date")
    else:
        df = df.set_index(df.columns[0])
    return df


def generate_synthetic_raw_prices(
    assets: Sequence[str],
    start_date: str = "2024-01-01",
    num_days: int = 504,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate explicitly-synthetic correlated GBM daily prices.

    Intended strictly for offline demos or ``--source synthetic`` runs. These
    are NOT real market prices.
    """
    tickers = _validate_assets(assets)
    _integer(num_days, 2, "num_days")
    _integer(seed, 0, "seed")
    if start_date is None:
        raise ValueError("start_date is required.")
    _dates(start_date)

    rng = np.random.default_rng(seed)
    n_assets = len(tickers)
    dates = pd.bdate_range(start=start_date, periods=num_days, name="Date")

    # Build a deterministic positive-definite correlation matrix.
    base_corr = np.full((n_assets, n_assets), 0.35, dtype=np.float64)
    np.fill_diagonal(base_corr, 1.0)
    daily_vols = rng.uniform(0.010, 0.022, size=n_assets)
    cov = np.outer(daily_vols, daily_vols) * base_corr
    annual_drifts = rng.uniform(0.05, 0.12, size=n_assets)
    daily_means = annual_drifts / 252.0 - 0.5 * daily_vols**2

    log_returns = rng.multivariate_normal(
        mean=daily_means,
        cov=cov,
        size=num_days - 1,
        method="eigh",
    )
    initial_prices = rng.uniform(80.0, 320.0, size=n_assets)

    prices = np.empty((num_days, n_assets), dtype=np.float64)
    prices[0] = initial_prices
    prices[1:] = initial_prices * np.exp(np.cumsum(log_returns, axis=0))

    return pd.DataFrame(prices, index=dates, columns=tickers)


def clean_price_data(
    raw_prices: pd.DataFrame,
    assets: Sequence[str],
    max_ffill_days: int = 3,
    min_observations: int = 30,
    source: str = "custom",
    is_synthetic: bool = False,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> ExtractionResult:
    """Clean, align, and validate raw daily closing prices.

    Steps performed:
    1. Validate all requested tickers are present and reorder columns to match
       ``assets``.
    2. Parse index as timezone-naive calendar dates, sort ascending, and remove
       duplicate dates (keeping the latest row).
    3. Coerce all values to numeric and nullify non-positive (``<= 0``) prices.
    4. Drop rows where every asset is ``NaN`` (e.g., market holidays or
       unsettled trailing rows).
    5. Forward-fill short single-asset gaps up to ``max_ffill_days``.
    6. Drop any remaining incomplete rows (e.g., pre-inception leading ``NaN``s
       or gaps exceeding ``max_ffill_days``).
    7. Confirm at least ``min_observations`` clean daily rows remain.
    """
    tickers = _validate_assets(assets)
    if not isinstance(raw_prices, pd.DataFrame):
        raise ValueError("raw_prices must be a pandas DataFrame.")
    _integer(max_ffill_days, 0, "max_ffill_days")
    _integer(min_observations, 2, "min_observations")
    _dates(start_date, end_date)
    if not isinstance(source, str) or not source.strip() or type(is_synthetic) is not bool:
        raise ValueError("Expected source name and boolean is_synthetic.")
    if raw_prices.empty or not raw_prices.columns.is_unique or raw_prices.columns.nlevels != 1:
        raise ValueError("Expected non-empty prices with unique asset columns.")
    if raw_prices.index.inferred_type not in {"string", "date", "datetime", "datetime64"}:
        raise ValueError("Expected calendar dates in price index.")

    missing = [ticker for ticker in tickers if ticker not in raw_prices.columns]
    if missing:
        raise ValueError(
            f"Missing requested ticker(s) in raw price data: {missing}. "
            f"Available columns: {list(raw_prices.columns)}"
        )

    df = raw_prices.loc[:, tickers].copy()

    # Normalize index to sorted, timezone-naive daily calendar timestamps.
    parsed_index = pd.to_datetime(df.index, errors="raise")
    if not isinstance(parsed_index, pd.DatetimeIndex) or parsed_index.hasnans:
        raise ValueError("Missing or inconsistent price dates.")
    if parsed_index.tz is not None:
        parsed_index = parsed_index.tz_localize(None)
    df.index = parsed_index.normalize()
    df.index.name = "Date"
    if start_date:
        df = df.loc[df.index >= pd.Timestamp(start_date)]
    if end_date:
        df = df.loc[df.index < pd.Timestamp(end_date)]
    raw_rows = len(df)
    df = df.sort_index(kind="mergesort")

    dup_mask = df.index.duplicated(keep="last")
    duplicate_dates_removed = int(dup_mask.sum())
    df = df.loc[~dup_mask]

    # Coerce columns to float and nullify invalid non-positive prices.
    for col in tickers:
        if df[col].dtype.kind in "bcMm":
            raise ValueError(f"Invalid price type for {col}.")
        df[col] = pd.to_numeric(df[col], errors="raise")
    numeric_values = df.to_numpy(dtype=np.float64)
    if np.isinf(numeric_values).any():
        raise ValueError("Infinite prices are invalid.")
    non_positive_mask = np.isfinite(numeric_values) & (numeric_values <= 0.0)
    non_positive_entries_nullified = int(non_positive_mask.sum())
    if non_positive_entries_nullified > 0:
        df = df.mask(df <= 0.0)

    # Drop days where no asset has a valid price (e.g., holiday or unsettled day).
    before_all_nan = len(df)
    df = df.dropna(how="all")
    dropped_all_nan_rows = before_all_nan - len(df)

    # Forward-fill short holiday gaps up to max_ffill_days.
    nans_before_ffill = int(df.isna().sum().sum())
    if max_ffill_days > 0:
        df = df.ffill(limit=max_ffill_days)
    nans_after_ffill = int(df.isna().sum().sum())
    forward_filled_cells = nans_before_ffill - nans_after_ffill

    # Drop any remaining incomplete rows (leading NaNs or gaps > max_ffill_days).
    before_incomplete = len(df)
    df = df.dropna(how="any")
    dropped_incomplete_rows = before_incomplete - len(df)

    if len(df) < min_observations:
        raise ValueError(
            f"Insufficient clean price observations ({len(df)} < {min_observations}) "
            f"for assets {tickers} after cleaning."
        )

    cleaned = df.astype(np.float64)
    report = CleaningReport(
        source=source,
        is_synthetic=is_synthetic,
        assets=tickers,
        raw_rows=raw_rows,
        cleaned_rows=len(cleaned),
        dropped_all_nan_rows=dropped_all_nan_rows,
        duplicate_dates_removed=duplicate_dates_removed,
        non_positive_entries_nullified=non_positive_entries_nullified,
        forward_filled_cells=forward_filled_cells,
        dropped_incomplete_rows=dropped_incomplete_rows,
        start_date=cleaned.index[0].strftime("%Y-%m-%d"),
        end_date=cleaned.index[-1].strftime("%Y-%m-%d"),
    )
    if raw_rows != len(cleaned) or forward_filled_cells or non_positive_entries_nullified:
        logging.warning("Price adjustments %s", report.to_dict())
    return ExtractionResult(prices=cleaned, report=report)


def extract_and_clean_prices(
    assets: Sequence[str],
    source: str = "yahoo",
    start_date: str | None = None,
    end_date: str | None = None,
    csv_path: str | Path | None = None,
    max_ffill_days: int = 3,
    min_observations: int = 30,
    seed: int = 42,
    output_csv: str | Path | None = None,
) -> ExtractionResult:
    """Pull raw historical prices from the requested source and clean them."""
    tickers = _validate_assets(assets)
    if not isinstance(source, str):
        raise ValueError("source must be a string.")
    _dates(start_date, end_date)
    _integer(seed, 0, "seed")
    _integer(max_ffill_days, 0, "max_ffill_days")
    _integer(min_observations, 2, "min_observations")
    normalized_source = source.strip().lower()

    if start_date is None and normalized_source != "csv":
        start_date = "2024-01-01"
        _dates(start_date, end_date)
    if normalized_source == "yahoo":
        raw = pull_yahoo_raw_prices(tickers, start_date=start_date, end_date=end_date)
        report_source = "yahoo"
        is_synthetic = False
    elif normalized_source == "csv":
        if csv_path is None:
            raise ValueError("csv_path must be provided when source='csv'.")
        raw = load_csv_raw_prices(csv_path)
        report_source = "csv"
        is_synthetic = False
    elif normalized_source == "synthetic":
        raw = generate_synthetic_raw_prices(
            tickers,
            start_date=start_date,
            num_days=504,
            seed=seed,
        )
        report_source = "synthetic_sample"
        is_synthetic = True
    else:
        raise ValueError(
            f"Unsupported source {source!r}. Expected one of: 'yahoo', 'csv', 'synthetic'."
        )

    result = clean_price_data(
        raw_prices=raw,
        assets=tickers,
        max_ffill_days=max_ffill_days,
        min_observations=min_observations,
        source=report_source,
        is_synthetic=is_synthetic,
        start_date=start_date,
        end_date=end_date,
    )

    if output_csv is not None:
        out_path = _path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result.prices.to_csv(out_path, index_label="Date")

    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Market Data Extraction Engine: pull and clean historical daily prices."
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        required=True,
        help="Ticker symbols to extract (e.g., AAPL MSFT JPM GLD).",
    )
    parser.add_argument(
        "--source",
        choices=("yahoo", "csv", "synthetic"),
        default="yahoo",
        help="Data source (default: yahoo).",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="Start date in YYYY-MM-DD format (default: CSV beginning or 2024-01-01).",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Exclusive end date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Path to raw price CSV when --source csv.",
    )
    parser.add_argument(
        "--max-ffill-days",
        type=int,
        default=3,
        help="Max consecutive NaN days to forward-fill (default: 3).",
    )
    parser.add_argument(
        "--min-observations",
        type=int,
        default=30,
        help="Minimum required clean daily observations (default: 30).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed when --source synthetic (default: 42).",
    )
    parser.add_argument(
        "--output",
        default="output/cleaned_prices.csv",
        help="Output CSV path for cleaned prices (default: output/cleaned_prices.csv).",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    result = extract_and_clean_prices(
        assets=args.assets,
        source=args.source,
        start_date=args.start,
        end_date=args.end,
        csv_path=args.csv_path,
        max_ffill_days=args.max_ffill_days,
        min_observations=args.min_observations,
        seed=args.seed,
        output_csv=args.output,
    )
    report = result.report
    if report.is_synthetic:
        logging.warning("SYNTHETIC SAMPLE DATA — NOT REAL MARKET PRICES")
    print(f"Source: {report.source}")
    print(f"Assets: {', '.join(report.assets)}")
    print(f"Date range: {report.start_date} to {report.end_date}")
    print(
        f"Rows: {report.raw_rows} raw -> {report.cleaned_rows} cleaned "
        f"(all-NaN dropped: {report.dropped_all_nan_rows}, "
        f"duplicates removed: {report.duplicate_dates_removed}, "
        f"non-positive nullified: {report.non_positive_entries_nullified}, "
        f"forward-filled cells: {report.forward_filled_cells}, "
        f"incomplete dropped: {report.dropped_incomplete_rows})"
    )
    print(f"Saved cleaned prices to: {Path(args.output)}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting %s with %s", __file__, vars(args))
    try:
        _run(args)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        ArithmeticError,
        csv.Error,
    ) as exc:
        logging.error("Failed %s: %s", __file__, exc)
        raise SystemExit(1) from None
    logging.info("Completed %s", __file__)


if __name__ == "__main__":
    main()
