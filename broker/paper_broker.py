"""Local fill simulator for paper trading.

Uses the last quote from the tick stream + configured slippage + the full
`IndianOptionsCharges` model so paper P&L reflects what live P&L would
actually look like after costs.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from broker.charges import ChargeBreakdown, IndianOptionsCharges


log = logging.getLogger(__name__)


@dataclass
class Fill:
    order_id: str
    instrument_name: str
    side: str
    qty: int
    price: float
    charges: ChargeBreakdown


@dataclass
class PaperBroker:
    charges: IndianOptionsCharges
    slippage_percent: float = 0.05
    fills: list[Fill] = field(default_factory=list)
    _last_quotes: dict[str, float] = field(default_factory=dict)

    def update_quote(self, instrument_name: str, mid: float):
        self._last_quotes[instrument_name] = mid

    def place_order(self, order) -> Fill:
        mid = self._last_quotes.get(order.instrument.name)
        if mid is None:
            raise RuntimeError(f"No quote available for {order.instrument.name}")
        slip = mid * (self.slippage_percent / 100.0)
        price = mid + slip if order.side == "buy" else mid - slip
        charges = self.charges.compute(order.side, price, order.qty)
        fill = Fill(
            order_id=f"paper-{uuid.uuid4().hex[:8]}",
            instrument_name=order.instrument.name,
            side=order.side,
            qty=order.qty,
            price=float(price),
            charges=charges,
        )
        self.fills.append(fill)
        log.info("PAPER FILL %s %s qty=%d @ %.2f charges=%.2f",
                 order.side.upper(), order.instrument.name, order.qty, price, charges.total)
        return fill
