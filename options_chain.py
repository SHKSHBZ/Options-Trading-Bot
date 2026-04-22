"""Options chain abstractions.

`OptionsChain` is the interface the rest of the platform talks to. Two
implementations are provided:

- `SyntheticChainBuilder` — prices every leg on the fly via Black-Scholes with
  a simple IV skew surface. Deterministic (seedable), zero-cost, good enough
  to develop strategy logic against. Phase-2 goal.
- `NSEHistoricalChain` — reads a pre-ingested CSV of real bhavcopy/vendor
  option prices. Same interface so strategies don't care where data comes
  from. Stubbed here; ingestion is phase-2b work.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta

import backtrader as bt
import numpy as np
import pandas as pd

from financial_math import black_scholes_greeks


# ---------------------------------------------------------------------------
# Instrument model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OptionInstrument:
    symbol: str          # e.g. "NIFTY"
    expiry: datetime     # expiry date (end of trading day 15:30)
    strike: float
    right: str           # "CE" or "PE"
    lot_size: int
    tick_size: float = 0.05

    @property
    def name(self) -> str:
        """Trading-symbol-style identifier, e.g. NIFTY25APR2422500CE."""
        return (
            f"{self.symbol}"
            f"{self.expiry.strftime('%y%b%d').upper()}"
            f"{int(self.strike)}{self.right}"
        )


# ---------------------------------------------------------------------------
# Backtrader feed with Greeks as extra lines
# ---------------------------------------------------------------------------
class OptionPandasFeed(bt.feeds.PandasData):
    lines = ("iv", "delta", "gamma", "vega", "theta", "strike", "expiry_days")
    params = (
        ("iv", -1),
        ("delta", -1),
        ("gamma", -1),
        ("vega", -1),
        ("theta", -1),
        ("strike", -1),
        ("expiry_days", -1),
    )


# ---------------------------------------------------------------------------
# Chain interface
# ---------------------------------------------------------------------------
class OptionsChain(ABC):
    @abstractmethod
    def as_of(self, ts: datetime) -> list[OptionInstrument]: ...

    @abstractmethod
    def price(self, instrument: OptionInstrument, ts: datetime) -> tuple[float, float, float]:
        """Return (bid, ask, iv) for an instrument at a given timestamp."""

    @abstractmethod
    def atm(self, as_of: datetime, right: str, expiry_offset_days: int = 0) -> OptionInstrument: ...

    @abstractmethod
    def iter_feeds(self): ...


# ---------------------------------------------------------------------------
# Synthetic BSM-priced chain
# ---------------------------------------------------------------------------
class SyntheticChainBuilder(OptionsChain):
    """Builds a chain of OptionInstruments pre-priced via Black-Scholes with
    a simple parabolic skew + term-structure IV surface:

        iv(K, T) = base_iv + skew * (K/S - 1)**2 + term * sqrt(T)

    Pre-computes per-minute OHLC + Greek series for every (strike, expiry, right)
    so backtrader can treat each leg as a regular PandasData feed.
    """

    def __init__(
        self,
        underlying: pd.DataFrame,
        symbol: str,
        strike_step: float,
        lot_size: int,
        risk_free_rate: float = 0.07,
        base_iv: float = 0.15,
        skew: float = 1.5,
        term: float = 0.05,
        num_strikes_each_side: int = 7,
        expiry_offsets_days: tuple[int, ...] = (7, 14, 28),
        tick_size: float = 0.05,
    ):
        if "close" not in underlying.columns:
            raise ValueError("underlying DataFrame must contain a 'close' column")
        self.underlying = underlying.copy()
        self.symbol = symbol
        self.strike_step = strike_step
        self.lot_size = lot_size
        self.r = risk_free_rate
        self.base_iv = base_iv
        self.skew = skew
        self.term = term
        self.num_strikes = num_strikes_each_side
        self.expiry_offsets = expiry_offsets_days
        self.tick_size = tick_size

        ref_price = float(underlying["close"].iloc[0])
        atm_ref = self._round_to_step(ref_price)
        start_ts = underlying.index[0]
        self._expiries = [
            self._next_session_end(start_ts + timedelta(days=offset))
            for offset in self.expiry_offsets
        ]
        self._strike_grid = [
            atm_ref + i * self.strike_step
            for i in range(-self.num_strikes, self.num_strikes + 1)
        ]

        self._instruments: list[OptionInstrument] = []
        for expiry in self._expiries:
            for strike in self._strike_grid:
                for right in ("CE", "PE"):
                    self._instruments.append(OptionInstrument(
                        symbol=symbol, expiry=expiry, strike=strike,
                        right=right, lot_size=lot_size, tick_size=tick_size,
                    ))

        self._feed_cache: dict[str, OptionPandasFeed] = {}

    # ------------------------------------------------------------------
    def _round_to_step(self, x: float) -> float:
        return round(x / self.strike_step) * self.strike_step

    @staticmethod
    def _next_session_end(ts: pd.Timestamp | datetime) -> datetime:
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        return datetime.combine(ts.date(), datetime.min.time()).replace(hour=15, minute=30)

    def _iv_for(self, spot: float, strike: float, ttm_years: float) -> float:
        moneyness = (strike / spot) - 1.0
        iv = self.base_iv + self.skew * moneyness * moneyness + self.term * np.sqrt(max(ttm_years, 1e-6))
        return float(max(iv, 1e-3))

    # ------------------------------------------------------------------
    # OptionsChain interface
    # ------------------------------------------------------------------
    def as_of(self, ts: datetime) -> list[OptionInstrument]:
        return [inst for inst in self._instruments if inst.expiry >= ts]

    def price(self, instrument: OptionInstrument, ts: datetime) -> tuple[float, float, float]:
        spot = self._spot_at(ts)
        ttm = max((instrument.expiry - ts).total_seconds() / (365.0 * 24 * 3600), 1e-6)
        iv = self._iv_for(spot, instrument.strike, ttm)
        greeks = black_scholes_greeks(
            spot, instrument.strike, ttm, self.r, iv,
            option_type=("call" if instrument.right == "CE" else "put"),
        )
        mid = greeks["price"]
        half_spread = max(self.tick_size, mid * 0.002)  # ~20 bps, floored at 1 tick
        return float(mid - half_spread), float(mid + half_spread), iv

    def atm(self, as_of: datetime, right: str = "CE", expiry_offset_days: int = 0) -> OptionInstrument:
        spot = self._spot_at(as_of)
        target_strike = self._round_to_step(spot)
        # Pick the expiry whose offset is closest to expiry_offset_days
        target_ts = as_of + timedelta(days=expiry_offset_days)
        expiry = min(
            (e for e in self._expiries if e >= as_of),
            key=lambda e: abs((e - target_ts).total_seconds()),
        )
        for inst in self._instruments:
            if inst.strike == target_strike and inst.right == right and inst.expiry == expiry:
                return inst
        raise LookupError(f"No ATM {right} at strike {target_strike} for expiry {expiry}")

    def iter_feeds(self):
        for inst in self._instruments:
            yield self._build_feed(inst)

    # ------------------------------------------------------------------
    def _spot_at(self, ts: datetime) -> float:
        ts_pd = pd.Timestamp(ts)
        idx = self.underlying.index
        if ts_pd in idx:
            return float(self.underlying.loc[ts_pd, "close"])
        pos = idx.searchsorted(ts_pd)
        pos = min(max(pos, 0), len(idx) - 1)
        return float(self.underlying["close"].iloc[pos])

    def _build_feed(self, inst: OptionInstrument) -> OptionPandasFeed:
        if inst.name in self._feed_cache:
            return self._feed_cache[inst.name]

        # Truncate to pre-expiry bars only
        mask = self.underlying.index <= pd.Timestamp(inst.expiry)
        sub = self.underlying.loc[mask].copy()
        n = len(sub)
        if n == 0:
            raise RuntimeError(f"No bars before expiry for {inst.name}")

        spot = sub["close"].to_numpy()
        ttm_days = np.array(
            [max((inst.expiry - ts.to_pydatetime()).total_seconds() / 86400.0, 1e-6)
             for ts in sub.index]
        )
        ttm_years = ttm_days / 365.0

        opt = ("call" if inst.right == "CE" else "put")
        prices = np.empty(n)
        ivs = np.empty(n)
        deltas = np.empty(n)
        gammas = np.empty(n)
        vegas = np.empty(n)
        thetas = np.empty(n)
        for i in range(n):
            iv = self._iv_for(spot[i], inst.strike, ttm_years[i])
            g = black_scholes_greeks(float(spot[i]), inst.strike, float(ttm_years[i]),
                                     self.r, iv, option_type=opt)
            prices[i] = g["price"]
            ivs[i] = iv
            deltas[i] = g["delta"]
            gammas[i] = g["gamma"]
            vegas[i] = g["vega"]
            thetas[i] = g["theta"]

        # Construct a DataFrame matching OptionPandasFeed's schema.
        frame = pd.DataFrame({
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": np.zeros(n),
            "openinterest": np.zeros(n),
            "iv": ivs,
            "delta": deltas,
            "gamma": gammas,
            "vega": vegas,
            "theta": thetas,
            "strike": np.full(n, inst.strike),
            "expiry_days": ttm_days,
        }, index=sub.index)

        feed = OptionPandasFeed(dataname=frame)
        feed._name = inst.name
        feed._instrument = inst  # strategies inspect .data._instrument to route orders
        self._feed_cache[inst.name] = feed
        return feed


# ---------------------------------------------------------------------------
# Real historical chain — skeleton for phase-2b
# ---------------------------------------------------------------------------
class NSEHistoricalChain(OptionsChain):
    """Placeholder. Implement against your real data source (NSE bhavcopy,
    GDFL, Truedata) using the same interface as SyntheticChainBuilder.

    Expected CSV columns: timestamp, symbol, expiry, strike, right,
                          open, high, low, close, iv, oi.
    """

    def __init__(self, path: str):
        raise NotImplementedError(
            "NSEHistoricalChain is not yet implemented. Use SyntheticChainBuilder "
            "for now and wire real data in a follow-up phase."
        )

    def as_of(self, ts):  # pragma: no cover
        raise NotImplementedError

    def price(self, instrument, ts):  # pragma: no cover
        raise NotImplementedError

    def atm(self, as_of, right="CE", expiry_offset_days=0):  # pragma: no cover
        raise NotImplementedError

    def iter_feeds(self):  # pragma: no cover
        raise NotImplementedError
