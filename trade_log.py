"""Structured trade logger — emits one CSV row per leg fill.

Columns: ts, strategy, instrument, side, qty, price, charges, pnl, reason.
Opened lazily on first write so tests that don't trade don't create stray files.
"""
from __future__ import annotations

import csv
import logging
import threading
from datetime import datetime
from pathlib import Path


COLUMNS = ("ts", "strategy", "instrument", "side", "qty", "price", "charges", "pnl", "reason")


class TradeLog:
    def __init__(self, path: str | Path = "trades.csv"):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._writer = None
        self._fh = None

    def _ensure_open(self):
        if self._writer is None:
            new_file = not self.path.exists()
            self._fh = self.path.open("a", newline="")
            self._writer = csv.DictWriter(self._fh, fieldnames=COLUMNS)
            if new_file:
                self._writer.writeheader()

    def record(self, *, strategy: str, instrument: str, side: str, qty: int,
               price: float, charges: float, pnl: float = 0.0, reason: str = "",
               ts: datetime | None = None):
        row = {
            "ts": (ts or datetime.utcnow()).isoformat(),
            "strategy": strategy,
            "instrument": instrument,
            "side": side,
            "qty": qty,
            "price": f"{price:.4f}",
            "charges": f"{charges:.4f}",
            "pnl": f"{pnl:.4f}",
            "reason": reason,
        }
        with self._lock:
            self._ensure_open()
            self._writer.writerow(row)
            self._fh.flush()

    def close(self):
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
                self._writer = None


_singleton: TradeLog | None = None


def get_trade_log(path: str = "trades.csv") -> TradeLog:
    global _singleton
    if _singleton is None or str(_singleton.path) != path:
        _singleton = TradeLog(path)
    return _singleton
