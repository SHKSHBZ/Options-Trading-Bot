"""Tests for realized-variance + HAR-RV model."""
import unittest
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from volatility.har_rv import HARRVModel
from volatility.realized import (
    annualized_vol_from_variance,
    daily_realized_variance,
    har_features,
)


def _synthetic_5min_bars(days: int = 120, daily_vol: float = 0.012, seed: int = 1) -> pd.DataFrame:
    """Simulated 5-min bars with constant daily vol so RV ≈ daily_vol^2."""
    rng = np.random.default_rng(seed)
    bars_per_day = 75  # 375 session minutes / 5
    sigma_per_bar = daily_vol / np.sqrt(bars_per_day)
    timestamps = []
    prices = []
    price = 25_000.0
    start_date = datetime(2025, 1, 1, 9, 15)
    for d in range(days):
        day_start = start_date + timedelta(days=d)
        # Skip weekends
        if day_start.weekday() >= 5:
            continue
        for i in range(bars_per_day):
            ts = day_start + timedelta(minutes=5 * i)
            ret = sigma_per_bar * rng.standard_normal()
            price = price * np.exp(ret)
            timestamps.append(ts)
            prices.append(price)
    return pd.DataFrame({"close": prices}, index=pd.DatetimeIndex(timestamps))


class TestRealizedVariance(unittest.TestCase):
    def test_daily_rv_matches_known_process(self):
        bars = _synthetic_5min_bars(days=40, daily_vol=0.012, seed=7)
        rv_d = daily_realized_variance(bars)
        self.assertGreater(len(rv_d), 20)
        # Mean daily variance should be close to (0.012)^2 = 1.44e-4
        self.assertAlmostEqual(float(rv_d.mean()), 0.012 ** 2, delta=5e-5)

    def test_har_features_alignment(self):
        bars = _synthetic_5min_bars(days=60, seed=3)
        rv_d = daily_realized_variance(bars)
        feats = har_features(rv_d)
        df = feats.as_frame().dropna()
        # RV^(m) needs 22 days, so first 21 rows are NaN-dropped
        self.assertEqual(len(df), len(rv_d) - 21)
        # RV^(w) = mean of last 5 days of RV^(d)
        idx = df.index[-1]
        expected_w = rv_d.loc[:idx].iloc[-5:].mean()
        self.assertAlmostEqual(df.loc[idx, "rv_w"], expected_w, places=10)

    def test_annualization(self):
        v = annualized_vol_from_variance(0.012 ** 2)
        self.assertAlmostEqual(float(v), 0.012 * np.sqrt(252), places=6)


class TestHARRVModel(unittest.TestCase):
    def test_fit_and_forecast_are_finite_and_positive(self):
        bars = _synthetic_5min_bars(days=120, daily_vol=0.012, seed=11)
        rv_d = daily_realized_variance(bars)
        model = HARRVModel(transform="log")
        fit = model.fit(rv_d)
        self.assertGreater(fit.n_obs, 60)
        self.assertTrue(np.isfinite(fit.r_squared))

        forecast = model.predict_next_day(rv_d)
        self.assertGreater(forecast, 0.0)
        self.assertTrue(np.isfinite(forecast))

        forecast_vol = model.predict_next_day_annualized_vol(rv_d)
        # For constant 1.2% daily vol process, annualized ≈ 0.012 * sqrt(252) ≈ 0.19
        self.assertAlmostEqual(forecast_vol, 0.012 * np.sqrt(252), delta=0.08)

    def test_fit_raises_on_too_few_observations(self):
        bars = _synthetic_5min_bars(days=25, seed=2)
        rv_d = daily_realized_variance(bars)
        model = HARRVModel()
        with self.assertRaises(ValueError):
            model.fit(rv_d)

    def test_invalid_transform_raises(self):
        with self.assertRaises(ValueError):
            HARRVModel(transform="cube_root")

    def test_predict_requires_fit(self):
        model = HARRVModel()
        bars = _synthetic_5min_bars(days=40, seed=4)
        rv_d = daily_realized_variance(bars)
        with self.assertRaises(RuntimeError):
            model.predict_next_day(rv_d)

    def test_log_vs_var_transform_give_same_order_of_magnitude(self):
        bars = _synthetic_5min_bars(days=150, seed=42)
        rv_d = daily_realized_variance(bars)
        m_var = HARRVModel(transform="var")
        m_log = HARRVModel(transform="log")
        m_var.fit(rv_d)
        m_log.fit(rv_d)
        f_var = m_var.predict_next_day_annualized_vol(rv_d)
        f_log = m_log.predict_next_day_annualized_vol(rv_d)
        # Both should produce sensible annualized vols (10% - 40%)
        for f in (f_var, f_log):
            self.assertGreater(f, 0.05)
            self.assertLess(f, 0.60)


if __name__ == "__main__":
    unittest.main()
