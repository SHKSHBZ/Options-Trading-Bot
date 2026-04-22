"""Shared strategy runner used by paper/live modes.

The backtest path uses `bt.Cerebro` directly (event-driven). This runner is
the equivalent for tick-driven live trading: a tick arrives, we update a
rolling 1-minute bar, and on each new bar we call `step()` which holds the
same decision logic a backtest strategy runs in its `next()`.

This module is intentionally thin — most business logic (entry/exit rules,
multi-leg construction) lives in `strategy_engine.py`. The runner adapts
ticks → bars → leg orders → broker adapter.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from options_chain import OptionInstrument
from portfolio import StaticPortfolio
from risk_management import RiskManager, TradeIntent


log = logging.getLogger(__name__)


@dataclass
class Bar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class LegOrder:
    instrument: OptionInstrument
    side: str       # "buy" or "sell"
    qty: int


class BarBuilder:
    """Aggregates trade ticks into 1-minute OHLC bars."""

    def __init__(self):
        self._current: Bar | None = None

    def on_tick(self, ts: datetime, price: float, volume: float = 0.0) -> Bar | None:
        minute = ts.replace(second=0, microsecond=0)
        if self._current is None:
            self._current = Bar(minute, price, price, price, price, volume)
            return None
        if minute != self._current.timestamp:
            closed = self._current
            self._current = Bar(minute, price, price, price, price, volume)
            return closed
        self._current.high = max(self._current.high, price)
        self._current.low = min(self._current.low, price)
        self._current.close = price
        self._current.volume += volume
        return None


@dataclass
class StrategyRunner:
    """Glue layer. Subclass or inject `decision_fn` for custom strategy logic."""

    strategy_name: str
    symbol: str
    lot_size: int
    risk: RiskManager
    adapter: object  # UpstoxAdapter or fill simulator
    decision_fn: Callable[["StrategyRunner", Bar], list[LegOrder]] = field(
        default=lambda runner, bar: []
    )
    _bars: BarBuilder = field(default_factory=BarBuilder)

    @classmethod
    def from_config(cls, config: dict, strategy: str, symbol: str, adapter) -> "StrategyRunner":
        symbol_cfg = config["symbols"][symbol]
        # In paper/live we don't yet have a broker snapshot; seed with config capital.
        portfolio = StaticPortfolio(cash=config["trading"].get("default_capital", 100_000.0))
        risk = RiskManager(config, portfolio)
        return cls(
            strategy_name=strategy,
            symbol=symbol,
            lot_size=symbol_cfg["lot_size"],
            risk=risk,
            adapter=adapter,
        )

    # ------------------------------------------------------------------
    def on_tick(self, tick):
        bar = self._bars.on_tick(tick["timestamp"], tick["price"], tick.get("volume", 0.0))
        if bar is None:
            return
        self._on_new_bar(bar)

    def _on_new_bar(self, bar: Bar):
        try:
            orders = self.decision_fn(self, bar)
        except Exception as exc:
            log.exception("Strategy decision function raised: %s", exc)
            return
        for order in orders:
            self._route_order(order, bar)

    def _route_order(self, order: LegOrder, bar: Bar):
        # Very rough premium estimate; the adapter will use its own quote.
        est_premium = bar.close * 0.02
        max_loss = est_premium * order.qty * (3.0 if order.side == "sell" else 1.0)
        intent = TradeIntent(
            instrument_name=order.instrument.name,
            side=order.side,
            qty=order.qty,
            estimated_premium=est_premium,
            estimated_max_loss=max_loss,
        )
        allow, reason = self.risk.pre_trade_check(intent)
        if not allow:
            log.warning("RISK_BLOCK (%s): %s", order.instrument.name, reason)
            return
        self.adapter.place_order(order)
