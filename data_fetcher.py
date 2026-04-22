import argparse
import logging
from datetime import datetime, timedelta, time

import numpy as np
import pandas as pd


NSE_SESSION_START = time(9, 15)
NSE_SESSION_END = time(15, 30)
# 375 minutes per trading session (09:15-15:30 inclusive of start, exclusive of 15:30)
MINUTES_PER_SESSION = 375


def _nse_session_index(days: int, end: datetime | None = None) -> pd.DatetimeIndex:
    """Build a minute-resolution index covering NSE equity/F&O sessions only.

    Weekdays only (no holiday calendar — callers should drop known holidays
    separately if needed). 09:15:00 .. 15:29:00 inclusive, per minute.
    """
    end = end or datetime.now()
    days_back = int(days * 1.5) + 10  # oversample to cover weekends before filtering
    start = end - timedelta(days=days_back)
    all_days = pd.date_range(start=start.date(), end=end.date(), freq="B")  # business days
    timestamps = []
    for day in all_days[-int(days * 5 / 7) - 5:]:  # rough weekday window
        session_start = datetime.combine(day.date(), NSE_SESSION_START)
        session = pd.date_range(start=session_start, periods=MINUTES_PER_SESSION, freq="1min")
        timestamps.append(session)
    idx = pd.DatetimeIndex([]).append(timestamps) if timestamps else pd.DatetimeIndex([])
    return idx[-(days * MINUTES_PER_SESSION):]


def generate_sample_options_data(days: int = 365, symbol: str = "NIFTY",
                                 initial_price: float = 25000.0,
                                 annual_vol: float = 0.20,
                                 seed: int | None = None) -> pd.DataFrame:
    """Generate a NSE-session-aligned 1-minute OHLC underlying series via GBM.

    Options pricing is NOT baked into this CSV; the `OptionsChain` module
    consumes the underlying series and prices option legs on-the-fly.
    """
    rng = np.random.default_rng(seed)
    idx = _nse_session_index(days)
    n = len(idx)
    if n == 0:
        raise RuntimeError("Empty session index; requested too few days.")

    minutes_per_year = MINUTES_PER_SESSION * 252
    drift = 0.05 / minutes_per_year
    vol_per_min = annual_vol / np.sqrt(minutes_per_year)
    returns = np.exp(drift - 0.5 * vol_per_min ** 2 + vol_per_min * rng.standard_normal(n))
    closes = initial_price * returns.cumprod()

    df = pd.DataFrame({"close": closes}, index=idx)
    df.index.name = "timestamp"
    df["open"] = df["close"].shift(1).fillna(initial_price)
    noise_hi = rng.uniform(0.0, 5.0, size=n)
    noise_lo = rng.uniform(0.0, 5.0, size=n)
    df["high"] = np.maximum(df["open"], df["close"]) + noise_hi
    df["low"] = np.minimum(df["open"], df["close"]) - noise_lo
    df["volume"] = 0
    df["openinterest"] = 0

    filepath = f"{symbol.lower()}_options_data.csv"
    df.to_csv(filepath)
    logging.info(f"Sample data saved to {filepath} ({n} rows, {days} requested days)")
    return df


def load_historical_data(filepath: str) -> pd.DataFrame:
    logging.info(f"Loading historical data from {filepath}")
    df = pd.read_csv(filepath, index_col="timestamp", parse_dates=True)
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from {filepath}")
    if "volume" not in df.columns:
        df["volume"] = 0
    if "openinterest" not in df.columns:
        df["openinterest"] = 0
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    parser = argparse.ArgumentParser(description="Data Fetcher Utility")
    parser.add_argument("--generate-sample-data", action="store_true")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--symbol", default="NIFTY")
    parser.add_argument("--initial-price", type=float, default=25000.0)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.generate_sample_data:
        generate_sample_options_data(days=args.days, symbol=args.symbol,
                                     initial_price=args.initial_price, seed=args.seed)
