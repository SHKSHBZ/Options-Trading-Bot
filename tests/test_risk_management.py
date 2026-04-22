import unittest

from portfolio import StaticPortfolio
from risk_management import RiskManager, TradeIntent


def _cfg(**overrides):
    base = {
        "max_portfolio_drawdown_percent": 10.0,
        "max_trade_risk_percent": 2.0,
        "var_confidence_level": 0.95,
        "circuit_breaker_threshold_percent": 5.0,
    }
    base.update(overrides)
    return {"risk": base}


class TestRiskManager(unittest.TestCase):
    def test_allows_normal_trade(self):
        pf = StaticPortfolio(cash=1_000_000)
        rm = RiskManager(_cfg(), pf)
        intent = TradeIntent("NIFTY22500CE", "buy", 75, estimated_premium=100.0,
                             estimated_max_loss=7500.0)  # 0.75% of capital
        allow, _ = rm.pre_trade_check(intent)
        self.assertTrue(allow)

    def test_blocks_trade_when_per_trade_risk_exceeded(self):
        pf = StaticPortfolio(cash=1_000_000)
        rm = RiskManager(_cfg(max_trade_risk_percent=1.0), pf)
        intent = TradeIntent("NIFTY22500CE", "buy", 75, estimated_premium=200.0,
                             estimated_max_loss=15_000.0)  # 1.5% > 1%
        allow, reason = rm.pre_trade_check(intent)
        self.assertFalse(allow)
        self.assertIn("per-trade cap", reason)

    def test_latches_blocked_after_drawdown_breach(self):
        pf = StaticPortfolio(cash=1_000_000)
        rm = RiskManager(_cfg(max_portfolio_drawdown_percent=5.0), pf)
        pf.set_value(900_000)  # 10% drawdown
        intent = TradeIntent("NIFTY22500CE", "buy", 75, estimated_premium=10.0,
                             estimated_max_loss=750.0)
        allow, _ = rm.pre_trade_check(intent)
        self.assertFalse(allow)

        # Even after portfolio "recovers", the manager stays blocked until reset.
        pf.set_value(1_100_000)
        allow, reason = rm.pre_trade_check(intent)
        self.assertFalse(allow)
        self.assertIn("latched", reason)

        rm.reset()
        allow, _ = rm.pre_trade_check(intent)
        self.assertTrue(allow)

    def test_circuit_breaker_trips_on_large_underlying_move(self):
        pf = StaticPortfolio(cash=1_000_000)
        rm = RiskManager(_cfg(circuit_breaker_threshold_percent=3.0), pf)
        rm.record_underlying_return(-5.5)  # 5.5% > 3%
        intent = TradeIntent("NIFTY22500CE", "buy", 75, estimated_premium=100.0,
                             estimated_max_loss=7500.0)
        allow, reason = rm.pre_trade_check(intent)
        self.assertFalse(allow)
        self.assertIn("circuit breaker", reason)


class TestStaticPortfolio(unittest.TestCase):
    def test_drawdown_tracks_peak(self):
        pf = StaticPortfolio(cash=100_000)
        pf.set_value(110_000)  # new peak
        pf.set_value(99_000)   # drawdown = (110k - 99k) / 110k = 10%
        self.assertAlmostEqual(pf.drawdown(), 10.0, places=2)

    def test_var_returns_zero_on_short_history(self):
        pf = StaticPortfolio(cash=100_000)
        pf.set_value(99_000)
        self.assertEqual(pf.var(), 0.0)


if __name__ == "__main__":
    unittest.main()
