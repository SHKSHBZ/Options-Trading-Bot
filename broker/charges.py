"""Indian options charge models.

Options P&L in India is dominated by a stack of statutory + exchange fees:
  brokerage, STT (sell-side premium), exchange transaction, SEBI fee,
  stamp duty (buy-side notional), and 18% GST on the broker+exchange+SEBI slice.

Getting any of these wrong silently inflates backtest P&L and makes a losing
strategy look profitable. Upstox's published schedule (2025) is encoded in
`upstox_options_v1`; the interface is designed so other brokers can be
slotted in with a different `BrokerageRule`.

Reference: https://upstox.com/brokerage-charges/ (Upstox Options 2025).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import backtrader as bt


# --------------------------------------------------------------------------
# Single-leg charge line items
# --------------------------------------------------------------------------
@dataclass
class ChargeBreakdown:
    brokerage: float = 0.0
    stt: float = 0.0
    exchange_txn: float = 0.0
    sebi_fee: float = 0.0
    stamp_duty: float = 0.0
    gst: float = 0.0

    @property
    def total(self) -> float:
        return (self.brokerage + self.stt + self.exchange_txn
                + self.sebi_fee + self.stamp_duty + self.gst)


# --------------------------------------------------------------------------
# Brokerage rules — one per broker / plan.
# --------------------------------------------------------------------------
@dataclass
class BrokerageRule:
    """Per-order brokerage: min(flat_cap, pct * notional)."""
    flat_cap: float
    pct_of_notional: float

    def compute(self, notional: float) -> float:
        if notional <= 0:
            return 0.0
        return float(min(self.flat_cap, self.pct_of_notional * notional))


# --------------------------------------------------------------------------
# Full charge model
# --------------------------------------------------------------------------
@dataclass
class IndianOptionsCharges:
    """Composable charge model. Rates are fractions (e.g. 0.001 == 0.1%)."""

    brokerage_rule: BrokerageRule
    stt_sell_rate: float = 0.001          # 0.10% on sell premium (options)
    exchange_txn_rate: float = 0.0003503  # 0.03503% of premium (NSE F&O)
    sebi_rate: float = 10.0 / 1_00_00_000  # ₹10 per crore
    stamp_duty_buy_rate: float = 0.00003  # 0.003% on buy notional
    gst_rate: float = 0.18
    model_name: str = "upstox_options_v1"

    # Registry of named presets
    _registry: dict[str, Callable[[], "IndianOptionsCharges"]] = field(
        default_factory=dict, repr=False, compare=False,
    )

    @classmethod
    def from_model_name(cls, name: str) -> "IndianOptionsCharges":
        if name in _MODELS:
            return _MODELS[name]()
        raise KeyError(f"Unknown charges model: {name}. Known: {list(_MODELS)}")

    # ----------------------------------------------------------------------
    def compute(
        self,
        side: str,       # "buy" or "sell"
        premium: float,  # option premium per unit
        qty: int,        # number of units (lots × lot_size)
    ) -> ChargeBreakdown:
        """Charges for a single leg order."""
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if qty <= 0 or premium < 0:
            return ChargeBreakdown()

        notional = premium * qty
        brokerage = self.brokerage_rule.compute(notional)
        stt = notional * self.stt_sell_rate if side == "sell" else 0.0
        exchange = notional * self.exchange_txn_rate
        sebi = notional * self.sebi_rate
        stamp = notional * self.stamp_duty_buy_rate if side == "buy" else 0.0
        gst = (brokerage + exchange + sebi) * self.gst_rate
        return ChargeBreakdown(
            brokerage=brokerage, stt=stt, exchange_txn=exchange,
            sebi_fee=sebi, stamp_duty=stamp, gst=gst,
        )


# --------------------------------------------------------------------------
# Model presets
# --------------------------------------------------------------------------
def _upstox_options_v1() -> IndianOptionsCharges:
    return IndianOptionsCharges(
        brokerage_rule=BrokerageRule(flat_cap=20.0, pct_of_notional=0.0005),
        stt_sell_rate=0.001,
        exchange_txn_rate=0.0003503,
        sebi_rate=10.0 / 1_00_00_000,
        stamp_duty_buy_rate=0.00003,
        gst_rate=0.18,
        model_name="upstox_options_v1",
    )


_MODELS: dict[str, Callable[[], IndianOptionsCharges]] = {
    "upstox_options_v1": _upstox_options_v1,
}


# --------------------------------------------------------------------------
# Backtrader adapter
# --------------------------------------------------------------------------
class OptionsCommInfo(bt.CommInfoBase):
    """Routes backtrader's per-trade commission hook through
    `IndianOptionsCharges.compute`. Attached via
    `cerebro.broker.addcommissioninfo(OptionsCommInfo(charges=...))`.
    """

    params = (
        ("charges", None),
        ("stocklike", False),
        ("commtype", bt.CommInfoBase.COMM_FIXED),
    )

    def _getcommission(self, size, price, pseudoexec):
        charges: IndianOptionsCharges = self.p.charges
        if charges is None:
            return 0.0
        side = "buy" if size > 0 else "sell"
        breakdown = charges.compute(side=side, premium=float(price), qty=abs(int(size)))
        return breakdown.total
