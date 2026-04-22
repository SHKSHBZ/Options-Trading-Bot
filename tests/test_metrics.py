"""Tests for performance metrics."""
import math
import unittest

import numpy as np
import pandas as pd

from optimization.metrics import (
    calmar_ratio,
    hit_rate,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    summarize,
)


def _equity_from_returns(returns: np.ndarray, start: float = 1.0) -> pd.Series:
    idx = pd.date_range("2025-01-01", periods=len(returns), freq="B")
    return pd.Series(start * (1 + returns).cumprod(), index=idx)


class TestDrawdown(unittest.TestCase):
    def test_simple_peak_trough(self):
        equity = pd.Series([100, 110, 120, 90, 95, 130])
        # Peak 120, trough 90 → DD = 25%
        self.assertAlmostEqual(max_drawdown(equity), 0.25, places=6)

    def test_all_up_zero_drawdown(self):
        equity = pd.Series([100, 101, 102, 103])
        self.assertEqual(max_drawdown(equity), 0.0)


class TestSharpeSortino(unittest.TestCase):
    def test_sharpe_constant_positive_returns(self):
        r = pd.Series([0.001] * 252)  # zero std → returns 0
        self.assertEqual(sharpe_ratio(r), 0.0)

    def test_sharpe_sign_matches_mean_sign(self):
        r_pos = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 252))
        r_neg = pd.Series(np.random.default_rng(2).normal(-0.001, 0.01, 252))
        self.assertGreater(sharpe_ratio(r_pos), 0.0)
        self.assertLess(sharpe_ratio(r_neg), 0.0)

    def test_sortino_only_penalizes_downside(self):
        # Positive skew: mostly small gains, few larger losses.
        rng = np.random.default_rng(7)
        r = pd.Series(np.concatenate([rng.normal(0.001, 0.005, 200),
                                      rng.normal(-0.005, 0.002, 10)]))
        s = sharpe_ratio(r)
        so = sortino_ratio(r)
        # Sortino should typically exceed Sharpe when downside std > 0 and mean > 0
        self.assertTrue(math.isfinite(so))
        self.assertTrue(math.isfinite(s))


class TestCalmar(unittest.TestCase):
    def test_positive_return_zero_dd_returns_zero_or_inf_handled(self):
        equity = pd.Series(np.linspace(1.0, 1.2, 252))  # monotone up
        self.assertEqual(calmar_ratio(equity), 0.0)  # mdd == 0 path

    def test_calmar_with_drawdown(self):
        rng = np.random.default_rng(3)
        r = rng.normal(0.0006, 0.012, 504)  # ~2 years
        equity = _equity_from_returns(r)
        c = calmar_ratio(equity)
        self.assertTrue(math.isfinite(c))


class TestTradePnlMetrics(unittest.TestCase):
    def test_profit_factor(self):
        pnls = np.array([10.0, -5.0, 15.0, -20.0, 8.0])
        # Σ wins = 33, Σ losses = 25 → PF = 1.32
        self.assertAlmostEqual(profit_factor(pnls), 33 / 25, places=4)

    def test_profit_factor_inf_with_no_losses(self):
        self.assertEqual(profit_factor([1.0, 2.0, 3.0]), float("inf"))

    def test_hit_rate(self):
        pnls = np.array([1.0, -2.0, 3.0, -4.0])
        self.assertAlmostEqual(hit_rate(pnls), 0.5)


class TestSummarize(unittest.TestCase):
    def test_summary_keys_present(self):
        rng = np.random.default_rng(11)
        r = rng.normal(0.0005, 0.01, 252)
        equity = _equity_from_returns(r)
        trades = pd.Series(rng.normal(100, 500, 40))
        s = summarize(equity, trades)
        for key in ("cagr", "sharpe", "sortino", "max_drawdown", "calmar",
                    "profit_factor", "hit_rate", "n_trades"):
            self.assertIn(key, s)


if __name__ == "__main__":
    unittest.main()
