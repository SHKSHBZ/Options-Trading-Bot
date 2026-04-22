"""Backtrader strategies that trade *actual* option legs.

All three strategies inherit from `BaseStrategy`, which exposes
`place_leg(instrument, side, qty)`. Routing to the right per-option data feed
is done by matching `data._instrument.name` (set by `SyntheticChainBuilder`)
with the leg we want to trade — so trade events land on the option, not on
the underlying.

`MultiLegPosition` is the lifecycle primitive. A strategy builds one per
open trade and closes all legs together when its exit condition fires.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import backtrader as bt
import backtrader.indicators as btind

from broker.charges import IndianOptionsCharges
from options_chain import OptionInstrument
from portfolio import BacktraderPortfolio
from risk_management import RiskManager, TradeIntent
from trade_log import get_trade_log


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Multi-leg position lifecycle
# ---------------------------------------------------------------------------
@dataclass
class LegRecord:
    instrument: OptionInstrument
    side: str          # "buy" or "sell"
    qty: int
    entry_price: float
    exit_price: float | None = None


@dataclass
class MultiLegPosition:
    legs: list[LegRecord] = field(default_factory=list)
    entry_ts: datetime | None = None
    credit: float = 0.0   # net premium received (positive) or paid (negative)

    def enter_leg(self, record: LegRecord):
        self.legs.append(record)
        sign = 1 if record.side == "sell" else -1
        self.credit += sign * record.entry_price * record.qty

    def mark_to_market(self, price_lookup) -> float:
        pnl = 0.0
        for leg in self.legs:
            px = price_lookup(leg.instrument)
            if px is None:
                continue
            if leg.side == "sell":
                pnl += (leg.entry_price - px) * leg.qty
            else:
                pnl += (px - leg.entry_price) * leg.qty
        return pnl


# ---------------------------------------------------------------------------
# Base strategy
# ---------------------------------------------------------------------------
class BaseStrategy(bt.Strategy):
    params = (
        ("symbol_config", None),
        ("risk_config", None),
        ("chain", None),
        ("slippage_percent", 0.05),
        ("charges_model", "upstox_options_v1"),
        ("trade_log_path", "trades.csv"),
    )

    def __init__(self):
        if self.p.symbol_config is None or self.p.chain is None:
            raise ValueError(
                "BaseStrategy requires symbol_config and chain kwargs; "
                "pass them via cerebro.addstrategy(..., symbol_config=..., chain=...)."
            )
        self.underlying = self.datas[0]
        self.lot_size = self.p.symbol_config["lot_size"]
        self._feed_by_name: dict[str, bt.feeds.PandasData] = {}
        for d in self.datas[1:]:
            if hasattr(d, "_instrument"):
                self._feed_by_name[d._instrument.name] = d
        self.open_positions: list[MultiLegPosition] = []

        self.portfolio = BacktraderPortfolio(self.broker)
        risk_cfg = self.p.risk_config or {}
        self.risk = RiskManager({"risk": {
            "max_portfolio_drawdown_percent": risk_cfg.get("max_portfolio_drawdown_percent", 10.0),
            "max_trade_risk_percent": risk_cfg.get("max_trade_risk_percent", 2.0),
            "var_confidence_level": risk_cfg.get("var_confidence_level", 0.95),
            "circuit_breaker_threshold_percent": risk_cfg.get("circuit_breaker_threshold_percent", 5.0),
        }}, self.portfolio)
        self._last_underlying_close: float | None = None
        self._charges = IndianOptionsCharges.from_model_name(self.p.charges_model)
        self._trade_log = get_trade_log(self.p.trade_log_path)

    # ------------------------------------------------------------------
    def log(self, txt, dt=None):
        dt = dt or self.datas[0].datetime.datetime(0)
        log.info("%s - %s", dt.isoformat(), txt)

    # ------------------------------------------------------------------
    def _feed_for(self, instrument: OptionInstrument):
        feed = self._feed_by_name.get(instrument.name)
        if feed is None:
            raise KeyError(f"No feed registered for {instrument.name}")
        return feed

    def _apply_slippage(self, price: float, side: str) -> float:
        slip = price * (self.p.slippage_percent / 100.0)
        return price + slip if side == "buy" else price - slip

    def place_leg(self, instrument: OptionInstrument, side: str, qty: int) -> LegRecord | None:
        feed = self._feed_for(instrument)
        mid = float(feed.close[0])
        fill_price = self._apply_slippage(mid, side)

        # Estimated max loss for the risk check. For *long* options it is
        # the premium paid. For *short* options the theoretical max is
        # unbounded; we use a configurable multiple of premium as a
        # risk-capital proxy (the real cap is margin, which lives on the
        # broker and is enforced there).
        short_multiple = float(self.p.risk_config.get("short_premium_loss_multiple", 3.0))
        est_max_loss = fill_price * qty * (short_multiple if side == "sell" else 1.0)
        intent = TradeIntent(
            instrument_name=instrument.name, side=side, qty=qty,
            estimated_premium=fill_price, estimated_max_loss=est_max_loss,
        )
        allow, reason = self.risk.pre_trade_check(intent)
        if not allow:
            self.log(f"RISK_BLOCK leg rejected: {reason}")
            return None

        if side == "buy":
            self.buy(data=feed, size=qty)
        else:
            self.sell(data=feed, size=qty)
        rec = LegRecord(instrument=instrument, side=side, qty=qty, entry_price=fill_price)
        charges = self._charges.compute(side, fill_price, qty).total
        self._trade_log.record(
            ts=self.datas[0].datetime.datetime(0),
            strategy=type(self).__name__,
            instrument=instrument.name,
            side=side,
            qty=qty,
            price=fill_price,
            charges=charges,
            reason="enter",
        )
        self.log(f"LEG {side.upper()} {instrument.name} qty={qty} @ {fill_price:.2f}")
        return rec

    def close_leg(self, record: LegRecord):
        feed = self._feed_for(record.instrument)
        mid = float(feed.close[0])
        opposite = "sell" if record.side == "buy" else "buy"
        fill_price = self._apply_slippage(mid, opposite)
        if opposite == "buy":
            self.buy(data=feed, size=record.qty)
        else:
            self.sell(data=feed, size=record.qty)
        record.exit_price = fill_price
        if record.side == "sell":
            pnl = (record.entry_price - fill_price) * record.qty
        else:
            pnl = (fill_price - record.entry_price) * record.qty
        charges = self._charges.compute(opposite, fill_price, record.qty).total
        self._trade_log.record(
            ts=self.datas[0].datetime.datetime(0),
            strategy=type(self).__name__,
            instrument=record.instrument.name,
            side=opposite,
            qty=record.qty,
            price=fill_price,
            charges=charges,
            pnl=pnl,
            reason="exit",
        )
        self.log(f"CLOSE {record.instrument.name} @ {fill_price:.2f} pnl={pnl:.2f}")

    def close_position(self, position: MultiLegPosition):
        for leg in position.legs:
            if leg.exit_price is None:
                self.close_leg(leg)
        self.open_positions.remove(position)

    # Notify order hook (quiet defaults, subclass-overridable)
    def notify_order(self, order):  # pragma: no cover
        if order.status in (order.Completed,):
            self.log(f"ORDER COMPLETED: {order.data._name} @ {order.executed.price:.2f} size={order.executed.size}")
        elif order.status in (order.Canceled, order.Margin, order.Rejected):
            self.log(f"ORDER {order.getstatusname()}: {order.data._name}")


# ---------------------------------------------------------------------------
# Straddle
# ---------------------------------------------------------------------------
class StraddleStrategy(BaseStrategy):
    """Short ATM straddle, nearest expiry. Exits on stop/target or EOD on
    expiry day. Parametric so the same class can run long by flipping sides.
    """

    params = (
        ("is_short", True),
        ("stop_loss_pct", 50.0),   # % of credit/debit
        ("target_pct", 30.0),
        ("expiry_offset_days", 7),
    )

    def next(self):
        if self.open_positions:
            self._maybe_exit()
            return
        if len(self) < 2:
            return
        now = self.datas[0].datetime.datetime(0)
        try:
            call = self.p.chain.atm(now, right="CE", expiry_offset_days=self.p.expiry_offset_days)
            put = self.p.chain.atm(now, right="PE", expiry_offset_days=self.p.expiry_offset_days)
        except LookupError:
            return

        side = "sell" if self.p.is_short else "buy"
        position = MultiLegPosition(entry_ts=now)
        call_leg = self.place_leg(call, side, self.lot_size)
        if call_leg is None:
            return
        put_leg = self.place_leg(put, side, self.lot_size)
        if put_leg is None:
            # Unwind the call leg we already placed so we don't carry a naked leg.
            self.close_leg(call_leg)
            return
        position.enter_leg(call_leg)
        position.enter_leg(put_leg)
        self.open_positions.append(position)
        self.log(f"STRADDLE {side.upper()} opened credit={position.credit:.2f}")

    def _maybe_exit(self):
        pos = self.open_positions[0]
        current_pnl = pos.mark_to_market(lambda inst: float(self._feed_for(inst).close[0]))
        reference = abs(pos.credit) or 1.0
        pnl_pct = 100.0 * current_pnl / reference

        now = self.datas[0].datetime.datetime(0)
        expiry_day_eod = any(
            now.date() == leg.instrument.expiry.date() and now.hour >= 15
            for leg in pos.legs
        )

        if pnl_pct >= self.p.target_pct or pnl_pct <= -self.p.stop_loss_pct or expiry_day_eod:
            self.log(f"STRADDLE exit: pnl_pct={pnl_pct:.2f}")
            self.close_position(pos)


# ---------------------------------------------------------------------------
# Iron Condor
# ---------------------------------------------------------------------------
class IronCondorStrategy(BaseStrategy):
    """Short iron condor: sell inner strangle, buy outer wings. Range-bound trade."""

    params = (
        ("inner_strike_offset", 1),   # strikes away from ATM for the sold legs
        ("wing_strike_offset", 3),    # strikes away from ATM for the bought legs
        ("expiry_offset_days", 7),
        ("target_pct", 50.0),
        ("stop_loss_pct", 100.0),
    )

    def _pick(self, atm_strike: float, offset: int, right: str, expiry):
        target = atm_strike + (offset if right == "CE" else -offset) * self.p.symbol_config["strike_step"]
        for inst in self.p.chain.as_of(self.datas[0].datetime.datetime(0)):
            if inst.strike == target and inst.right == right and inst.expiry == expiry:
                return inst
        raise LookupError(f"Strike {target} {right} not in chain for {expiry}")

    def next(self):
        if self.open_positions:
            self._maybe_exit()
            return
        if len(self) < 2:
            return
        now = self.datas[0].datetime.datetime(0)
        try:
            atm = self.p.chain.atm(now, right="CE", expiry_offset_days=self.p.expiry_offset_days)
            legs = [
                self._pick(atm.strike, self.p.inner_strike_offset, "CE", atm.expiry),
                self._pick(atm.strike, self.p.wing_strike_offset, "CE", atm.expiry),
                self._pick(atm.strike, self.p.inner_strike_offset, "PE", atm.expiry),
                self._pick(atm.strike, self.p.wing_strike_offset, "PE", atm.expiry),
            ]
        except LookupError:
            return

        sides = ["sell", "buy", "sell", "buy"]
        position = MultiLegPosition(entry_ts=now)
        placed: list = []
        for inst, side in zip(legs, sides):
            rec = self.place_leg(inst, side, self.lot_size)
            if rec is None:
                for prior in placed:
                    self.close_leg(prior)
                return
            placed.append(rec)
            position.enter_leg(rec)
        self.open_positions.append(position)
        self.log(f"IRON CONDOR opened credit={position.credit:.2f}")

    def _maybe_exit(self):
        pos = self.open_positions[0]
        pnl = pos.mark_to_market(lambda inst: float(self._feed_for(inst).close[0]))
        ref = abs(pos.credit) or 1.0
        pnl_pct = 100.0 * pnl / ref
        now = self.datas[0].datetime.datetime(0)
        expiry_eod = any(
            now.date() == leg.instrument.expiry.date() and now.hour >= 15
            for leg in pos.legs
        )
        if pnl_pct >= self.p.target_pct or pnl_pct <= -self.p.stop_loss_pct or expiry_eod:
            self.log(f"IRON CONDOR exit pnl_pct={pnl_pct:.2f}")
            self.close_position(pos)


# ---------------------------------------------------------------------------
# RSI Momentum (directional long-option)
# ---------------------------------------------------------------------------
class RSIMomentumStrategy(BaseStrategy):
    """Buy ATM CE on RSI oversold, PE on RSI overbought; trail a premium stop."""

    params = (
        ("rsi_period", 14),
        ("rsi_overbought", 70),
        ("rsi_oversold", 30),
        ("expiry_offset_days", 7),
        ("trail_pct", 20.0),
    )

    def __init__(self):
        super().__init__()
        self.rsi = btind.RelativeStrengthIndex(self.underlying, period=self.p.rsi_period)
        self._peak_premium = 0.0

    def next(self):
        if self.open_positions:
            self._maybe_exit()
            return
        if len(self) < self.p.rsi_period + 1:
            return

        now = self.datas[0].datetime.datetime(0)
        rsi = float(self.rsi[0])

        if rsi < self.p.rsi_oversold:
            right = "CE"
        elif rsi > self.p.rsi_overbought:
            right = "PE"
        else:
            return

        try:
            inst = self.p.chain.atm(now, right=right, expiry_offset_days=self.p.expiry_offset_days)
        except LookupError:
            return

        pos = MultiLegPosition(entry_ts=now)
        leg = self.place_leg(inst, "buy", self.lot_size)
        if leg is None:
            return
        pos.enter_leg(leg)
        self.open_positions.append(pos)
        self._peak_premium = float(self._feed_for(inst).close[0])
        self.log(f"RSI momentum BUY {right} rsi={rsi:.2f}")

    def _maybe_exit(self):
        pos = self.open_positions[0]
        leg = pos.legs[0]
        current = float(self._feed_for(leg.instrument).close[0])
        self._peak_premium = max(self._peak_premium, current)
        if self._peak_premium <= 0:
            return
        drawdown_pct = 100.0 * (self._peak_premium - current) / self._peak_premium
        if drawdown_pct >= self.p.trail_pct:
            self.log(f"RSI trail stop: drawdown={drawdown_pct:.2f}%")
            self.close_position(pos)
            self._peak_premium = 0.0
