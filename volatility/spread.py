"""Implied-realized spread → short-vol entry signal.

Given:
    σ_IV       = ATM implied vol (annualized, decimal) from the chain
    σ_RV_hat   = HAR-RV-forecast realized vol (annualized, decimal)

Vol-space premium:
    p_vol = (σ_IV - σ_RV_hat) / σ_RV_hat
Variance-space premium (more theoretically correct for variance-swap pricing):
    p_var = (σ_IV^2 - σ_RV_hat^2) / σ_RV_hat^2

Signals:
    SHORT_VOL  if p_vol ≥ threshold (default 0.15)
    LONG_VOL   if p_vol ≤ -threshold
    FLAT       otherwise
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class VolSignal(str, Enum):
    SHORT_VOL = "SHORT_VOL"
    LONG_VOL = "LONG_VOL"
    FLAT = "FLAT"


@dataclass
class SpreadReading:
    timestamp: datetime
    iv_annual: float              # σ_IV
    rv_forecast_annual: float     # σ_RV_hat
    premium_vol: float            # p_vol
    premium_variance: float       # p_var
    signal: VolSignal


def compute_spread(
    timestamp: datetime,
    iv_annual: float,
    rv_forecast_annual: float,
    short_threshold: float = 0.15,
    long_threshold: float = 0.15,
) -> SpreadReading:
    if rv_forecast_annual <= 0 or not math.isfinite(rv_forecast_annual):
        return SpreadReading(
            timestamp=timestamp,
            iv_annual=float(iv_annual),
            rv_forecast_annual=float(rv_forecast_annual),
            premium_vol=float("nan"),
            premium_variance=float("nan"),
            signal=VolSignal.FLAT,
        )

    p_vol = (iv_annual - rv_forecast_annual) / rv_forecast_annual
    p_var = (iv_annual ** 2 - rv_forecast_annual ** 2) / (rv_forecast_annual ** 2)

    if p_vol >= short_threshold:
        sig = VolSignal.SHORT_VOL
    elif p_vol <= -long_threshold:
        sig = VolSignal.LONG_VOL
    else:
        sig = VolSignal.FLAT

    return SpreadReading(
        timestamp=timestamp,
        iv_annual=float(iv_annual),
        rv_forecast_annual=float(rv_forecast_annual),
        premium_vol=float(p_vol),
        premium_variance=float(p_var),
        signal=sig,
    )
