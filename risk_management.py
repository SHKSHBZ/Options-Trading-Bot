"""Pre-trade and portfolio-level risk checks.

Strategies call `RiskManager.pre_trade_check(order)` before placing each leg.
The manager inspects the `Portfolio` it was constructed with and returns
`(allow: bool, reason: str)`. When a circuit breaker or drawdown limit fires,
the manager latches into a blocked state and stops authorizing new orders
until `reset()` is called (intentionally manual — auto-reset hides problems).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

from datetime import datetime

from portfolio import Portfolio


log = logging.getLogger(__name__)


@dataclass
class TradeIntent:
    instrument_name: str
    side: str            # "buy" or "sell"
    qty: int
    estimated_premium: float
    estimated_max_loss: float  # ₹ worst-case loss for this single order
    as_of: datetime | None = None


class RiskManager:
    def __init__(self, config: dict, portfolio: Portfolio, blackout_manager=None):
        self.risk_config = config["risk"]
        self.portfolio = portfolio
        self.blackout_manager = blackout_manager
        self._blocked_reason: str | None = None
        self._recent_underlying_returns: list[float] = []

    # ------------------------------------------------------------------
    def record_underlying_return(self, ret_pct: float, window: int = 20):
        self._recent_underlying_returns.append(ret_pct)
        if len(self._recent_underlying_returns) > window:
            self._recent_underlying_returns.pop(0)

    def reset(self):
        self._blocked_reason = None

    # ------------------------------------------------------------------
    def pre_trade_check(self, intent: TradeIntent) -> tuple[bool, str]:
        if self._blocked_reason:
            return False, f"RISK_BLOCK (latched): {self._blocked_reason}"

        if self.blackout_manager is not None and intent.as_of is not None:
            in_blackout, reason = self.blackout_manager.is_blackout(intent.as_of)
            if in_blackout:
                return False, f"BLACKOUT: {reason}"

        dd = self.portfolio.drawdown()
        if dd > self.risk_config["max_portfolio_drawdown_percent"]:
            reason = f"max drawdown breached: {dd:.2f}%"
            self._blocked_reason = reason
            log.critical("RISK_BLOCK: %s", reason)
            return False, reason

        capital = self.portfolio.total_value()
        max_loss_limit = capital * (self.risk_config["max_trade_risk_percent"] / 100.0)
        if intent.estimated_max_loss > max_loss_limit:
            return False, (
                f"trade max loss {intent.estimated_max_loss:.2f} exceeds per-trade cap "
                f"{max_loss_limit:.2f}"
            )

        if self._recent_underlying_returns:
            biggest_move = max(abs(r) for r in self._recent_underlying_returns)
            breaker = self.risk_config.get("circuit_breaker_threshold_percent", 5.0)
            if biggest_move > breaker:
                reason = f"circuit breaker tripped: {biggest_move:.2f}% > {breaker}%"
                self._blocked_reason = reason
                log.critical("RISK_BLOCK: %s", reason)
                return False, reason

        return True, "ok"

    # ------------------------------------------------------------------
    def portfolio_var(self, confidence: float | None = None) -> float:
        if confidence is None:
            confidence = self.risk_config.get("var_confidence_level", 0.95)
        return self.portfolio.var(confidence=confidence)
