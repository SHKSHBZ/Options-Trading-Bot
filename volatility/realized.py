"""Realized volatility estimators.

Notation (daily variance, t indexes trading days):

    RV_t^(d) = Σ_{i=1}^{N_t} r_{t,i}^2                 # intraday sum of squared log-returns
    RV_t^(w) = (1/5)  Σ_{k=0}^{4}  RV_{t-k}^(d)         # 5-day mean
    RV_t^(m) = (1/22) Σ_{k=0}^{21} RV_{t-k}^(d)         # 22-day mean

Returned series is variance (not vol). Caller annualizes:
    σ_annual = sqrt(252 · RV)

The overnight return is excluded by default (intraday-only RV). If
`include_overnight=True`, close-to-open is added as an extra squared return
per day. The overnight process has different statistical properties from
intraday diffusion; default to the cleaner estimator and let the user
override explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


def log_returns(prices: pd.Series) -> pd.Series:
    """Close-to-close log returns."""
    return np.log(prices).diff().dropna()


def daily_realized_variance(
    bars: pd.DataFrame,
    price_col: str = "close",
    include_overnight: bool = False,
) -> pd.Series:
    """Sum of squared intraday log returns per trading day.

    Args:
        bars: DataFrame indexed by timezone-naive timestamps, sampled at a
              fixed intraday frequency (typically 5min). Must contain `price_col`.
        price_col: price column to build returns from.
        include_overnight: include the close_{t-1} → open_t return as an
                           additional squared term on day t.

    Returns:
        Series of daily realized variance, indexed by date (DatetimeIndex at
        00:00 of each trading day).
    """
    if bars.empty:
        return pd.Series(dtype=float, name="rv_d")

    px = bars[price_col].astype(float)
    intraday_sq_log_returns = np.log(px).diff().pow(2)
    # Drop the first return of each day — it's a close_{t-1}→open_t jump.
    day_key = bars.index.normalize()
    first_of_day_mask = day_key != day_key.to_series().shift(1).values
    if not include_overnight:
        intraday_sq_log_returns = intraday_sq_log_returns.mask(first_of_day_mask, 0.0)

    rv_d = intraday_sq_log_returns.groupby(day_key).sum()
    rv_d.name = "rv_d"
    rv_d.index.name = "date"
    return rv_d


@dataclass
class HARFeatures:
    """Multi-horizon realized variance features aligned on the same index."""
    rv_d: pd.Series
    rv_w: pd.Series
    rv_m: pd.Series

    def as_frame(self) -> pd.DataFrame:
        return pd.concat([self.rv_d, self.rv_w, self.rv_m], axis=1)


def har_features(rv_d: pd.Series, w: int = 5, m: int = 22) -> HARFeatures:
    """Build the (RV^d, RV^w, RV^m) design features from a daily RV series.

    Uses trailing means that include day t (the HAR convention):
        RV_t^(w) = mean(RV_{t-4..t}^(d))
        RV_t^(m) = mean(RV_{t-21..t}^(d))
    """
    if not isinstance(rv_d, pd.Series):
        raise TypeError("rv_d must be a pd.Series")
    rv_d = rv_d.astype(float).rename("rv_d")
    rv_w = rv_d.rolling(window=w, min_periods=w).mean().rename("rv_w")
    rv_m = rv_d.rolling(window=m, min_periods=m).mean().rename("rv_m")
    return HARFeatures(rv_d=rv_d, rv_w=rv_w, rv_m=rv_m)


def annualized_vol_from_variance(rv_daily: float | np.ndarray) -> np.ndarray:
    """Convert daily variance to annualized volatility (in decimal, e.g. 0.18 = 18%)."""
    return np.sqrt(np.clip(rv_daily, 0.0, None) * TRADING_DAYS_PER_YEAR)


def resample_to_5min(bars_1min: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Downsample 1-minute OHLC to 5-minute OHLC keeping session boundaries."""
    if bars_1min.empty:
        return bars_1min.copy()
    ohlc = bars_1min[price_col].resample("5min", label="right", closed="right").ohlc()
    # Drop empty buckets that fall across session gaps (weekend/overnight).
    ohlc = ohlc.dropna(subset=["close"])
    return ohlc
