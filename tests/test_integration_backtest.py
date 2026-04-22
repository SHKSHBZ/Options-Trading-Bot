"""End-to-end integration: synthetic chain → strategy → charges → trade log.

Runs a short backtest with the Straddle strategy and asserts the pipeline
produces the artifacts a real user would inspect: populated `trades.csv`,
non-NaN metrics, and at least one leg filled. If this test breaks, the
platform is broken.
"""
import os
import tempfile
import unittest

import backtrader as bt

from broker.charges import IndianOptionsCharges, OptionsCommInfo
from data_fetcher import generate_sample_options_data
from options_chain import SyntheticChainBuilder
from strategy_engine import StraddleStrategy
from trade_log import TradeLog


class TestIntegration(unittest.TestCase):
    def test_backtest_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            trade_log_path = os.path.join(tmp, "trades.csv")

            underlying = generate_sample_options_data(
                days=4, symbol="NIFTY", initial_price=25000.0, seed=42,
            )
            chain = SyntheticChainBuilder(
                underlying=underlying,
                symbol="NIFTY",
                strike_step=50,
                lot_size=75,
                num_strikes_each_side=3,
                expiry_offsets_days=(3, 7),
            )

            cerebro = bt.Cerebro()
            cerebro.broker.setcash(1_000_000)
            cerebro.broker.addcommissioninfo(
                OptionsCommInfo(charges=IndianOptionsCharges.from_model_name("upstox_options_v1"))
            )
            cerebro.adddata(bt.feeds.PandasData(dataname=underlying), name="underlying")
            for feed in chain.iter_feeds():
                cerebro.adddata(feed, name=feed._name)
            cerebro.addstrategy(
                StraddleStrategy,
                symbol_config={"lot_size": 75, "strike_step": 50, "exchange": "NFO"},
                risk_config={
                    "max_portfolio_drawdown_percent": 15.0,
                    "max_trade_risk_percent": 5.0,
                    "var_confidence_level": 0.95,
                    "circuit_breaker_threshold_percent": 10.0,
                    "short_premium_loss_multiple": 3.0,
                },
                chain=chain,
                slippage_percent=0.05,
                trade_log_path=trade_log_path,
                expiry_offset_days=3,
            )
            cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trade_analyzer")
            cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")

            initial_value = cerebro.broker.getvalue()
            # Reset the trade-log singleton so the strategy writes to our tmp path.
            from trade_log import get_trade_log
            log = get_trade_log(trade_log_path)
            try:
                results = cerebro.run()
            finally:
                log.close()

            final_value = cerebro.broker.getvalue()
            strat = results[0]
            trades = strat.analyzers.trade_analyzer.get_analysis()
            dd = strat.analyzers.drawdown.get_analysis()

            # At least one leg was filled (straddle opens 2 legs per trade).
            self.assertGreaterEqual(trades.get("total", {}).get("total", 0), 2)
            # trades.csv was populated with at least 3 rows (header + 2 legs).
            with open(trade_log_path) as f:
                lines = f.readlines()
            self.assertGreaterEqual(len(lines), 3)
            self.assertTrue(lines[0].startswith("ts,"))
            # Drawdown recorded and finite.
            self.assertFalse(
                dd.max.drawdown != dd.max.drawdown,  # NaN check
                f"max drawdown was NaN: {dd.max.drawdown}",
            )
            # Broker value moved (trades happened → charges applied).
            self.assertNotEqual(initial_value, final_value)


if __name__ == "__main__":
    unittest.main()
