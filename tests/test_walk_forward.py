"""Tests for the walk-forward optimizer."""
import unittest

import numpy as np
import pandas as pd

from optimization.walk_forward import (
    StrategyRunResult,
    WalkForwardOptimizer,
    generate_windows,
)


def _daily_index(days: int, start="2025-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=days, freq="B")


class TestGenerateWindows(unittest.TestCase):
    def test_window_count_matches_span(self):
        idx = _daily_index(365)
        windows = list(generate_windows(
            idx,
            train_window=pd.Timedelta(days=90),
            test_window=pd.Timedelta(days=30),
        ))
        # (365 - 120) / 30 ≈ 8 windows
        self.assertGreater(len(windows), 5)

    def test_windows_are_non_overlapping_in_test_period_with_default_step(self):
        idx = _daily_index(200)
        windows = list(generate_windows(
            idx,
            train_window=pd.Timedelta(days=60),
            test_window=pd.Timedelta(days=20),
        ))
        for a, b in zip(windows, windows[1:]):
            self.assertLessEqual(a.test_end, b.test_start)

    def test_purge_inserts_gap_between_train_and_test(self):
        idx = _daily_index(200)
        windows = list(generate_windows(
            idx,
            train_window=pd.Timedelta(days=60),
            test_window=pd.Timedelta(days=20),
            purge=pd.Timedelta(days=5),
        ))
        for w in windows:
            self.assertEqual((w.test_start - w.train_end).days, 5)


class _ToyStrategy:
    def __init__(self, params: dict):
        self.alpha = params.get("alpha", 0.001)

    def run(self, data: pd.DataFrame) -> StrategyRunResult:
        # Deterministic: equity grows by alpha on each bar, with a tiny,
        # data-dependent noise term so different alphas produce different scores.
        closes = data["close"].astype(float).values
        n = len(closes)
        if n == 0:
            return StrategyRunResult(equity=pd.Series(dtype=float),
                                     trade_pnls=pd.Series(dtype=float))
        rets = self.alpha + 1e-6 * (closes / closes[0] - 1.0)
        equity = pd.Series(np.cumprod(1.0 + rets), index=data.index)
        trades = pd.Series([self.alpha * 100] * (n // 10), dtype=float)
        return StrategyRunResult(equity=equity, trade_pnls=trades)


class TestWalkForwardOptimizer(unittest.TestCase):
    def _data(self, days=400):
        idx = _daily_index(days)
        rng = np.random.default_rng(99)
        prices = 25000 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, days)))
        return pd.DataFrame({"close": prices}, index=idx)

    def test_runs_and_produces_oos_equity(self):
        data = self._data(400)
        opt = WalkForwardOptimizer(
            train_window=pd.Timedelta(days=90),
            test_window=pd.Timedelta(days=30),
        )
        metric = lambda r: r.equity.iloc[-1] if len(r.equity) else -np.inf
        result = opt.run(
            data,
            strategy_factory=lambda p: _ToyStrategy(p),
            param_grid={"alpha": [0.0005, 0.001, 0.002]},
            metric=metric,
        )
        self.assertGreater(len(result.windows), 3)
        eq = result.oos_equity
        self.assertGreater(len(eq), 0)
        # Larger alpha should win each window (grid search recovers oracle).
        for w in result.windows:
            self.assertEqual(w.best_params["alpha"], 0.002)

    def test_empty_grid_runs_once_with_defaults(self):
        data = self._data(200)
        opt = WalkForwardOptimizer(
            train_window=pd.Timedelta(days=60),
            test_window=pd.Timedelta(days=20),
        )
        result = opt.run(
            data,
            strategy_factory=lambda p: _ToyStrategy(p),
            param_grid={},
            metric=lambda r: 1.0,
        )
        self.assertGreater(len(result.windows), 0)

    def test_raises_when_span_too_short(self):
        idx = _daily_index(30)
        data = pd.DataFrame({"close": np.ones(30)}, index=idx)
        opt = WalkForwardOptimizer(
            train_window=pd.Timedelta(days=60),
            test_window=pd.Timedelta(days=20),
        )
        with self.assertRaises(ValueError):
            opt.run(
                data,
                strategy_factory=lambda p: _ToyStrategy(p),
                param_grid={"alpha": [0.001]},
                metric=lambda r: 0.0,
            )


if __name__ == "__main__":
    unittest.main()
