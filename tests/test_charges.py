import unittest

from broker.charges import ChargeBreakdown, IndianOptionsCharges, OptionsCommInfo


class TestUpstoxCharges(unittest.TestCase):
    def setUp(self):
        self.charges = IndianOptionsCharges.from_model_name("upstox_options_v1")

    # ------------------------------------------------------------------
    # Worked example: SELL 1 lot NIFTY (qty=75) at premium ₹150
    # ------------------------------------------------------------------
    def test_sell_side_worked_example(self):
        b = self.charges.compute(side="sell", premium=150.0, qty=75)
        notional = 150.0 * 75  # 11,250

        # Brokerage: min(20, 0.05% * 11250) = min(20, 5.625) = 5.625
        self.assertAlmostEqual(b.brokerage, 5.625, places=4)

        # STT: 0.1% of notional on sell
        self.assertAlmostEqual(b.stt, notional * 0.001, places=4)

        # Exchange: 0.03503% of notional
        self.assertAlmostEqual(b.exchange_txn, notional * 0.0003503, places=4)

        # SEBI: 10 per crore
        self.assertAlmostEqual(b.sebi_fee, notional * (10.0 / 1_00_00_000), places=6)

        # Stamp duty is buy-side only — zero here.
        self.assertEqual(b.stamp_duty, 0.0)

        # GST = 18% of (brokerage + exchange + sebi)
        expected_gst = 0.18 * (b.brokerage + b.exchange_txn + b.sebi_fee)
        self.assertAlmostEqual(b.gst, expected_gst, places=6)

    def test_buy_side_has_stamp_duty_no_stt(self):
        b = self.charges.compute(side="buy", premium=150.0, qty=75)
        self.assertEqual(b.stt, 0.0)
        self.assertGreater(b.stamp_duty, 0.0)

    def test_brokerage_caps_at_flat_fee_on_large_orders(self):
        # Notional so large that 0.05% would exceed 20
        b = self.charges.compute(side="buy", premium=200.0, qty=500)  # 100,000
        self.assertAlmostEqual(b.brokerage, 20.0, places=4)

    def test_zero_qty_returns_zero(self):
        b = self.charges.compute(side="sell", premium=150.0, qty=0)
        self.assertEqual(b.total, 0.0)

    def test_invalid_side_raises(self):
        with self.assertRaises(ValueError):
            self.charges.compute(side="banana", premium=100, qty=1)

    def test_round_trip_zero_alpha_loses_to_charges(self):
        # Open @ 150 then close at exactly 150: premium delta = 0, but charges on
        # both legs must still be positive.
        sell = self.charges.compute("sell", 150.0, 75)
        buy = self.charges.compute("buy", 150.0, 75)
        self.assertGreater(sell.total + buy.total, 0.0)


class TestCommInfoAdapter(unittest.TestCase):
    def test_comminfo_positive_size_is_buy(self):
        charges = IndianOptionsCharges.from_model_name("upstox_options_v1")
        comm = OptionsCommInfo(charges=charges)
        fee_buy = comm._getcommission(size=75, price=150.0, pseudoexec=False)
        fee_sell = comm._getcommission(size=-75, price=150.0, pseudoexec=False)
        # Sell side has STT (0.1% * 11250 = 11.25) → sell fees strictly exceed buy fees.
        self.assertGreater(fee_sell, fee_buy)


if __name__ == "__main__":
    unittest.main()
