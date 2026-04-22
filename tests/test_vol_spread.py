"""Tests for the implied-realized spread signal generator."""
import unittest
from datetime import datetime

from volatility.spread import VolSignal, compute_spread


class TestCompressSpread(unittest.TestCase):
    def test_short_vol_fires_above_threshold(self):
        reading = compute_spread(
            timestamp=datetime(2026, 4, 1),
            iv_annual=0.23,              # 23%
            rv_forecast_annual=0.20,     # 20% → 15% premium
            short_threshold=0.15,
        )
        self.assertEqual(reading.signal, VolSignal.SHORT_VOL)
        self.assertAlmostEqual(reading.premium_vol, 0.15, places=6)

    def test_flat_below_threshold(self):
        reading = compute_spread(
            timestamp=datetime(2026, 4, 1),
            iv_annual=0.21,
            rv_forecast_annual=0.20,     # 5% premium
            short_threshold=0.15,
        )
        self.assertEqual(reading.signal, VolSignal.FLAT)

    def test_long_vol_fires_on_negative_spread(self):
        reading = compute_spread(
            timestamp=datetime(2026, 4, 1),
            iv_annual=0.15,
            rv_forecast_annual=0.20,     # IV at 25% discount to RV
            short_threshold=0.15,
            long_threshold=0.15,
        )
        self.assertEqual(reading.signal, VolSignal.LONG_VOL)

    def test_zero_rv_returns_nan_and_flat(self):
        reading = compute_spread(
            timestamp=datetime(2026, 4, 1),
            iv_annual=0.20,
            rv_forecast_annual=0.0,
            short_threshold=0.15,
        )
        self.assertEqual(reading.signal, VolSignal.FLAT)

    def test_premium_variance_larger_than_premium_vol_when_iv_above_rv(self):
        reading = compute_spread(
            timestamp=datetime(2026, 4, 1),
            iv_annual=0.24,
            rv_forecast_annual=0.20,
            short_threshold=0.15,
        )
        # Variance premium = (0.24^2 - 0.20^2) / 0.20^2 = 0.44, vol premium = 0.20
        self.assertGreater(reading.premium_variance, reading.premium_vol)


if __name__ == "__main__":
    unittest.main()
