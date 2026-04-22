import math
import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

from data_fetcher import generate_sample_options_data, NSE_SESSION_END, NSE_SESSION_START
from options_chain import OptionInstrument, SyntheticChainBuilder


def _mk_underlying(days: int = 5, seed: int = 7) -> pd.DataFrame:
    return generate_sample_options_data(days=days, symbol="NIFTY", initial_price=25000.0, seed=seed)


class TestOptionsChain(unittest.TestCase):
    def setUp(self):
        self.underlying = _mk_underlying(days=5)
        self.chain = SyntheticChainBuilder(
            underlying=self.underlying,
            symbol="NIFTY",
            strike_step=50,
            lot_size=75,
            num_strikes_each_side=5,
            expiry_offsets_days=(2, 5),
        )

    def test_chain_snapshot_shape(self):
        ts = self.underlying.index[0].to_pydatetime()
        insts = self.chain.as_of(ts)
        # 2 expiries * (2*5+1) strikes * 2 rights = 44
        self.assertEqual(len(insts), 2 * 11 * 2)

    def test_put_call_parity_holds(self):
        ts = self.underlying.index[0].to_pydatetime()
        call = self.chain.atm(ts, right="CE", expiry_offset_days=5)
        put = self.chain.atm(ts, right="PE", expiry_offset_days=5)
        self.assertEqual(call.strike, put.strike)
        self.assertEqual(call.expiry, put.expiry)
        c_mid = sum(self.chain.price(call, ts)[:2]) / 2
        p_mid = sum(self.chain.price(put, ts)[:2]) / 2
        spot = float(self.underlying.loc[self.underlying.index[0], "close"])
        ttm = (call.expiry - ts).total_seconds() / (365.0 * 24 * 3600)
        rhs = spot - call.strike * math.exp(-0.07 * ttm)
        self.assertAlmostEqual(c_mid - p_mid, rhs, delta=2.0)  # within 2 points / bid-ask noise

    def test_atm_selection_rounds_to_strike_step(self):
        ts = self.underlying.index[0].to_pydatetime()
        inst = self.chain.atm(ts, right="CE")
        self.assertEqual(inst.strike % 50, 0)

    def test_feeds_only_cover_session_minutes(self):
        # Every bar on every feed must fall within NSE session on a weekday.
        for feed in self.chain.iter_feeds():
            idx: pd.DatetimeIndex = feed.p.dataname.index
            for ts in idx:
                self.assertLess(ts.weekday(), 5)
                self.assertGreaterEqual(ts.time(), NSE_SESSION_START)
                self.assertLessEqual(ts.time(), NSE_SESSION_END)

    def test_instrument_name_is_unique_per_leg(self):
        names = {inst.name for inst in self.chain._instruments}
        self.assertEqual(len(names), len(self.chain._instruments))


class TestOptionInstrument(unittest.TestCase):
    def test_name_format(self):
        from datetime import datetime
        inst = OptionInstrument(
            symbol="NIFTY",
            expiry=datetime(2025, 4, 24, 15, 30),
            strike=22500,
            right="CE",
            lot_size=75,
        )
        self.assertIn("NIFTY", inst.name)
        self.assertIn("CE", inst.name)
        self.assertIn("22500", inst.name)


if __name__ == "__main__":
    unittest.main()
