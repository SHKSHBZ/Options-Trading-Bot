"""Portfolio abstraction.

Unified view of account equity / cash / positions / drawdown / VaR that both
backtest and live paths consume. Backtest implementation wraps
`cerebro.broker`; live implementation (future) will wrap Upstox REST snapshots.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Iterable

import numpy as np


class Portfolio(ABC):
    @abstractmethod
    def total_value(self) -> float: ...

    @abstractmethod
    def cash(self) -> float: ...

    @abstractmethod
    def positions(self) -> dict: ...

    @abstractmethod
    def drawdown(self) -> float:
        """Current drawdown from peak equity, as a percentage (0-100)."""

    def var(self, confidence: float = 0.95) -> float:
        """Historical VaR over the rolling equity history."""
        series = self.equity_history()
        if len(series) < 50:
            return 0.0
        series = np.asarray(series, dtype=float)
        returns = np.diff(series) / np.clip(series[:-1], 1e-9, None)
        return float(abs(np.percentile(returns, 100.0 * (1 - confidence))))

    @abstractmethod
    def equity_history(self) -> Iterable[float]: ...


class BacktraderPortfolio(Portfolio):
    """Portfolio backed by a live `bt.broker.BrokerBack` instance.

    Tracks peak equity across calls so `drawdown()` does not depend on
    backtrader's analyzer being attached.
    """

    def __init__(self, broker, history_size: int = 10_000):
        self._broker = broker
        self._peak = float(broker.getvalue())
        self._equity: deque[float] = deque(maxlen=history_size)
        self._equity.append(self._peak)

    def _refresh(self):
        v = float(self._broker.getvalue())
        self._equity.append(v)
        if v > self._peak:
            self._peak = v
        return v

    def total_value(self) -> float:
        return self._refresh()

    def cash(self) -> float:
        return float(self._broker.getcash())

    def positions(self) -> dict:
        positions = {}
        try:
            positions = {
                d._name: self._broker.getposition(d).size
                for d in getattr(self._broker, "datas", [])
                if self._broker.getposition(d).size != 0
            }
        except AttributeError:
            pass
        return positions

    def drawdown(self) -> float:
        v = self._refresh()
        if self._peak <= 0:
            return 0.0
        return max(0.0, 100.0 * (self._peak - v) / self._peak)

    def equity_history(self):
        return list(self._equity)


class StaticPortfolio(Portfolio):
    """In-memory portfolio for unit tests — no broker required."""

    def __init__(self, cash: float = 100_000.0, equity_history=None):
        self._cash = cash
        self._value = cash
        self._peak = cash
        self._positions: dict = {}
        self._equity: deque[float] = deque(equity_history or [cash], maxlen=10_000)

    def set_value(self, value: float):
        self._value = value
        if value > self._peak:
            self._peak = value
        self._equity.append(value)

    def set_positions(self, positions: dict):
        self._positions = dict(positions)

    def total_value(self) -> float:
        return self._value

    def cash(self) -> float:
        return self._cash

    def positions(self) -> dict:
        return dict(self._positions)

    def drawdown(self) -> float:
        if self._peak <= 0:
            return 0.0
        return max(0.0, 100.0 * (self._peak - self._value) / self._peak)

    def equity_history(self):
        return list(self._equity)
