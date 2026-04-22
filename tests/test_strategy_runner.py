"""Unit tests for the paper/live StrategyRunner glue layer."""
import unittest
from dataclasses import dataclass
from datetime import datetime, timedelta
from unittest.mock import MagicMock

from options_chain import OptionInstrument
from portfolio import StaticPortfolio
from risk_management import RiskManager
from strategy_runner import BarBuilder, LegOrder, StrategyRunner


@dataclass
class FakeTick:
    timestamp: datetime
    price: float
    volume: float = 0.0


class TestBarBuilder(unittest.TestCase):
    def test_emits_bar_on_minute_boundary(self):
        b = BarBuilder()
        t0 = datetime(2025, 4, 1, 9, 15, 10)
        self.assertIsNone(b.on_tick(t0, 100.0))
        self.assertIsNone(b.on_tick(t0 + timedelta(seconds=30), 101.0))
        bar = b.on_tick(t0 + timedelta(minutes=1), 102.0)
        self.assertIsNotNone(bar)
        self.assertEqual(bar.open, 100.0)
        self.assertEqual(bar.high, 101.0)
        self.assertEqual(bar.low, 100.0)
        self.assertEqual(bar.close, 101.0)


class TestStrategyRunner(unittest.TestCase):
    def _make_runner(self, decision_fn):
        pf = StaticPortfolio(cash=1_000_000)
        risk = RiskManager({"risk": {
            "max_portfolio_drawdown_percent": 50.0,
            "max_trade_risk_percent": 50.0,
            "var_confidence_level": 0.95,
            "circuit_breaker_threshold_percent": 50.0,
        }}, pf)
        adapter = MagicMock()
        return StrategyRunner(
            strategy_name="test",
            symbol="NIFTY",
            lot_size=75,
            risk=risk,
            adapter=adapter,
            decision_fn=decision_fn,
        ), adapter

    def test_routes_order_through_adapter_on_new_bar(self):
        inst = OptionInstrument(
            symbol="NIFTY", expiry=datetime(2025, 5, 1, 15, 30),
            strike=25000, right="CE", lot_size=75,
        )

        def decide(runner, bar):
            return [LegOrder(instrument=inst, side="buy", qty=75)]

        runner, adapter = self._make_runner(decide)
        # Feed two ticks in different minutes to trigger a bar close.
        runner.on_tick({"timestamp": datetime(2025, 4, 1, 9, 15, 10), "price": 100.0})
        runner.on_tick({"timestamp": datetime(2025, 4, 1, 9, 16, 5), "price": 101.0})
        adapter.place_order.assert_called_once()

    def test_risk_block_stops_order(self):
        inst = OptionInstrument(
            symbol="NIFTY", expiry=datetime(2025, 5, 1, 15, 30),
            strike=25000, right="CE", lot_size=75,
        )

        def decide(runner, bar):
            return [LegOrder(instrument=inst, side="buy", qty=75)]

        pf = StaticPortfolio(cash=1_000_000)
        pf.set_value(500_000)  # 50% drawdown
        risk = RiskManager({"risk": {
            "max_portfolio_drawdown_percent": 10.0,
            "max_trade_risk_percent": 50.0,
            "var_confidence_level": 0.95,
            "circuit_breaker_threshold_percent": 50.0,
        }}, pf)
        adapter = MagicMock()
        runner = StrategyRunner(
            strategy_name="test", symbol="NIFTY", lot_size=75,
            risk=risk, adapter=adapter, decision_fn=decide,
        )
        runner.on_tick({"timestamp": datetime(2025, 4, 1, 9, 15), "price": 100.0})
        runner.on_tick({"timestamp": datetime(2025, 4, 1, 9, 16), "price": 101.0})
        adapter.place_order.assert_not_called()


if __name__ == "__main__":
    unittest.main()
