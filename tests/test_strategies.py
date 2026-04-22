import unittest

import backtrader as bt

from broker.charges import IndianOptionsCharges, OptionsCommInfo
from data_fetcher import generate_sample_options_data
from options_chain import SyntheticChainBuilder
from strategy_engine import IronCondorStrategy, RSIMomentumStrategy, StraddleStrategy


def _build(cerebro_cls, strategy_cls, days=3, seed=11, strategy_kwargs=None,
           expiry_offsets_days=(4, 7)):
    underlying = generate_sample_options_data(days=days, symbol="NIFTY", initial_price=25000.0, seed=seed)
    chain = SyntheticChainBuilder(
        underlying=underlying,
        symbol="NIFTY",
        strike_step=50,
        lot_size=75,
        num_strikes_each_side=4,
        expiry_offsets_days=expiry_offsets_days,
    )
    cerebro = cerebro_cls()
    cerebro.broker.setcash(1_000_000)
    cerebro.broker.addcommissioninfo(OptionsCommInfo(
        charges=IndianOptionsCharges.from_model_name("upstox_options_v1")
    ))
    cerebro.adddata(bt.feeds.PandasData(dataname=underlying), name="underlying")
    for feed in chain.iter_feeds():
        cerebro.adddata(feed, name=feed._name)
    symbol_cfg = {"lot_size": 75, "strike_step": 50, "exchange": "NFO"}
    cerebro.addstrategy(
        strategy_cls,
        symbol_config=symbol_cfg,
        risk_config={
            "max_trade_risk_percent": 20.0,
            "max_portfolio_drawdown_percent": 50.0,
            "short_premium_loss_multiple": 1.0,
            "circuit_breaker_threshold_percent": 20.0,
        },
        chain=chain,
        slippage_percent=0.05,
        **(strategy_kwargs or {}),
    )
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trade_analyzer")
    return cerebro


class TestStraddleStrategy(unittest.TestCase):
    def test_opens_two_legs(self):
        cerebro = _build(bt.Cerebro, StraddleStrategy)
        results = cerebro.run()
        trades = results[0].analyzers.trade_analyzer.get_analysis()
        self.assertGreaterEqual(trades.get("total", {}).get("total", 0), 2)


class TestIronCondorStrategy(unittest.TestCase):
    def test_opens_four_legs(self):
        cerebro = _build(bt.Cerebro, IronCondorStrategy)
        results = cerebro.run()
        trades = results[0].analyzers.trade_analyzer.get_analysis()
        self.assertGreaterEqual(trades.get("total", {}).get("total", 0), 4)


class TestRSIMomentumStrategy(unittest.TestCase):
    def test_runs_to_completion(self):
        cerebro = _build(
            bt.Cerebro, RSIMomentumStrategy, days=5,
            strategy_kwargs={"rsi_period": 5, "expiry_offset_days": 4},
            expiry_offsets_days=(4, 7),
        )
        results = cerebro.run()  # Should not raise
        self.assertEqual(len(results), 1)


class TestBaseStrategyContract(unittest.TestCase):
    def test_missing_kwargs_raises(self):
        # Strategy is only instantiated when cerebro has at least one data feed.
        import pandas as pd
        from datetime import datetime, timedelta
        stub = pd.DataFrame(
            {"open": [1, 2], "high": [1, 2], "low": [1, 2], "close": [1, 2],
             "volume": [0, 0], "openinterest": [0, 0]},
            index=pd.DatetimeIndex([datetime(2025, 1, 1, 9, 15),
                                    datetime(2025, 1, 1, 9, 16)]),
        )
        cerebro = bt.Cerebro()
        cerebro.adddata(bt.feeds.PandasData(dataname=stub))
        cerebro.addstrategy(StraddleStrategy)
        with self.assertRaises(ValueError):
            cerebro.run()


if __name__ == "__main__":
    unittest.main()
