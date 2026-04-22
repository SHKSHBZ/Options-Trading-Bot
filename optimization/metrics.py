"""Out-of-sample performance metrics.

All functions accept either a returns series (periodic, arithmetic) or an
equity curve, as documented per function. Periodic returns convention:
    r_t = equity_t / equity_{t-1} - 1

Annualization factor (`periods_per_year`) depends on bar size:
    daily   → 252
    1min    → 252 · 375 = 94,500  (NSE session minutes)
    5min    → 252 · 75  = 18,900
"""
from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def max_drawdown(equity: pd.Series) -> float:
    """Return max peak-to-trough drawdown as a positive decimal (e.g. 0.18 = 18%)."""
    if len(equity) == 0:
        return 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0, np.nan)
    return float(-dd.min()) if dd.notna().any() else 0.0


def sharpe_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS,
                 rf: float = 0.0) -> float:
    """Annualized Sharpe. rf expressed in the same periodicity as `returns`."""
    r = returns.dropna().astype(float) - rf
    if len(r) < 2:
        return 0.0
    std = r.std(ddof=1)
    if not np.isfinite(std) or std < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * r.mean() / std)


def sortino_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS,
                  target: float = 0.0) -> float:
    r = returns.dropna().astype(float) - target
    downside = r[r < 0]
    if len(r) < 2 or len(downside) == 0:
        return 0.0
    downside_std = np.sqrt((downside ** 2).mean())
    if downside_std == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * r.mean() / downside_std)


def calmar_ratio(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualized return / max drawdown."""
    if len(equity) < 2:
        return 0.0
    total_return = float(equity.iloc[-1] / equity.iloc[0]) - 1.0
    n_periods = len(equity) - 1
    years = n_periods / periods_per_year if periods_per_year else 0.0
    if years <= 0:
        return 0.0
    annual_return = (1 + total_return) ** (1 / years) - 1
    mdd = max_drawdown(equity)
    return float(annual_return / mdd) if mdd > 0 else 0.0


def profit_factor(trade_pnls: pd.Series | np.ndarray) -> float:
    """Σ wins / |Σ losses|. Returns inf if no losses, 0 if no wins."""
    p = np.asarray(trade_pnls, dtype=float)
    if p.size == 0:
        return 0.0
    gross_win = float(p[p > 0].sum())
    gross_loss = float(-p[p < 0].sum())
    if gross_loss == 0:
        return float("inf") if gross_win > 0 else 0.0
    return gross_win / gross_loss


def hit_rate(trade_pnls: pd.Series | np.ndarray) -> float:
    p = np.asarray(trade_pnls, dtype=float)
    if p.size == 0:
        return 0.0
    return float((p > 0).mean())


def equity_to_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def summarize(equity: pd.Series, trade_pnls: pd.Series | None = None,
              periods_per_year: int = TRADING_DAYS) -> dict:
    returns = equity_to_returns(equity)
    out = {
        "cagr": _cagr(equity, periods_per_year),
        "sharpe": sharpe_ratio(returns, periods_per_year),
        "sortino": sortino_ratio(returns, periods_per_year),
        "max_drawdown": max_drawdown(equity),
        "calmar": calmar_ratio(equity, periods_per_year),
    }
    if trade_pnls is not None:
        out["profit_factor"] = profit_factor(trade_pnls)
        out["hit_rate"] = hit_rate(trade_pnls)
        out["n_trades"] = int(len(trade_pnls))
    return out


def _cagr(equity: pd.Series, periods_per_year: int) -> float:
    if len(equity) < 2 or periods_per_year <= 0:
        return 0.0
    n_periods = len(equity) - 1
    years = n_periods / periods_per_year
    if years <= 0:
        return 0.0
    total = float(equity.iloc[-1] / equity.iloc[0])
    if total <= 0:
        return -1.0
    return total ** (1 / years) - 1
