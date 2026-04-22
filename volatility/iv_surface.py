"""ATM implied volatility extraction from an OptionsChain.

Two estimators:
  - atm_iv_simple:         nearest-strike call IV (or put, or their mean)
  - atm_iv_interpolated:   linear interp in log-moneyness between the two
                           strikes bracketing the spot, per right

Expiry selection is configurable via `expiry_offset_days` (chain picks the
expiry whose offset is closest to the target).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np

from options_chain import OptionsChain


Right = Literal["CE", "PE", "mean"]


@dataclass
class ATMQuote:
    timestamp: datetime
    spot: float
    expiry: datetime
    call_iv: float
    put_iv: float
    call_mid: float
    put_mid: float
    strike: float

    @property
    def iv_mean(self) -> float:
        return 0.5 * (self.call_iv + self.put_iv)


def atm_iv_simple(chain: OptionsChain, ts: datetime,
                  expiry_offset_days: int = 7) -> ATMQuote:
    """Pull ATM call + put IVs at the closest-to-target expiry."""
    call = chain.atm(ts, right="CE", expiry_offset_days=expiry_offset_days)
    put = chain.atm(ts, right="PE", expiry_offset_days=expiry_offset_days)
    c_bid, c_ask, c_iv = chain.price(call, ts)
    p_bid, p_ask, p_iv = chain.price(put, ts)
    # Chain's internal _spot_at is the cleanest reference
    spot = chain._spot_at(ts) if hasattr(chain, "_spot_at") else call.strike
    return ATMQuote(
        timestamp=ts,
        spot=float(spot),
        expiry=call.expiry,
        call_iv=float(c_iv),
        put_iv=float(p_iv),
        call_mid=0.5 * (c_bid + c_ask),
        put_mid=0.5 * (p_bid + p_ask),
        strike=float(call.strike),
    )


def put_call_parity_forward(call_mid: float, put_mid: float, strike: float,
                            ttm_years: float, r: float = 0.07) -> float:
    """Implied forward from put-call parity: F = K + e^{rT}·(C - P)."""
    return float(strike + np.exp(r * ttm_years) * (call_mid - put_mid))
