"""Bridge between backtrader strategies and the walk-forward framework.

`CerebroStrategyRunner` wraps a backtrader cerebro configuration so that
`WalkForwardOptimizer` can call `.run(data)` on it and get back a
`StrategyRunResult`.

Usage:

    def factory(params: dict) -> CerebroStrategyRunner:
        return CerebroStrategyRunner(
            strategy_cls=VolArbStraddleStrategy,
            strategy_kwargs={
                "symbol_config": symbol_cfg,
                "risk_config": risk_cfg,
                "chain": chain,
                "spread_threshold_pct": params["spread_threshold_pct"],
                "har_lookback_days": params["har_lookback_days"],
                "blackout_manager": blackout,
            },
            starting_cash=1_000_000,
            charges_model="upstox_options_v1",
            chain_feeds=list(chain.iter_feeds()),
        )

    opt = WalkForwardOptimizer(
        train_window=pd.Timedelta(days=90),
        test_window=pd.Timedelta(days=30),
    )
    result = opt.run(underlying_df, factory,
                     param_grid={"spread_threshold_pct": [0.10, 0.15, 0.20],
                                 "har_lookback_days": [60, 90, 120]},
                     metric=lambda r: sharpe_ratio(r.equity.pct_change()))
"""
from __future__ import annotations

from typing import Type

import backtrader as bt
import pandas as pd

from broker.charges import IndianOptionsCharges, OptionsCommInfo
from optimization.walk_forward import StrategyRunResult


class CerebroStrategyRunner:
    """Runs a single cerebro configuration over a pandas underlying window
    and emits a `StrategyRunResult` (equity curve + trade PnLs)."""

    def __init__(
        self,
        strategy_cls: Type[bt.Strategy],
        strategy_kwargs: dict,
        starting_cash: float = 1_000_000.0,
        charges_model: str = "upstox_options_v1",
        chain_feeds: list | None = None,
    ):
        self.strategy_cls = strategy_cls
        self.strategy_kwargs = strategy_kwargs
        self.starting_cash = starting_cash
        self.charges = IndianOptionsCharges.from_model_name(charges_model)
        self.chain_feeds = chain_feeds or []

    def run(self, data: pd.DataFrame) -> StrategyRunResult:
        cerebro = bt.Cerebro()
        cerebro.broker.setcash(self.starting_cash)
        cerebro.broker.addcommissioninfo(OptionsCommInfo(charges=self.charges))
        cerebro.adddata(bt.feeds.PandasData(dataname=data), name="underlying")
        for feed in self.chain_feeds:
            cerebro.adddata(feed, name=feed._name)
        cerebro.addstrategy(self.strategy_cls, **self.strategy_kwargs)
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trade_analyzer")
        cerebro.addobserver(bt.observers.Value)

        results = cerebro.run()
        strat = results[0]

        # Equity curve from the Value observer
        values_line = None
        for obs in strat.observers:
            if obs.__class__.__name__.lower() == "value":
                values_line = obs.lines[0]
                break
        if values_line is None:
            equity = pd.Series(dtype=float)
        else:
            equity_values = [float(v) for v in values_line.array if v is not None]
            if len(equity_values) == len(data.index):
                equity = pd.Series(equity_values, index=data.index)
            else:
                equity = pd.Series(equity_values,
                                   index=data.index[-len(equity_values):]
                                   if len(equity_values) <= len(data.index)
                                   else data.index)

        # Trade PnLs from the analyzer
        trade_pnls = []
        try:
            analyzer = strat.analyzers.trade_analyzer.get_analysis()
            # backtrader's AutoOrderedDict → try to pull per-trade pnls if available
            # Fallback: use won/lost totals (aggregated, not per-trade).
            won = analyzer.get("won", {}).get("pnl", {}).get("total", 0.0) or 0.0
            lost = analyzer.get("lost", {}).get("pnl", {}).get("total", 0.0) or 0.0
            if won or lost:
                trade_pnls = [float(won), float(lost)]
        except (AttributeError, KeyError):
            pass

        return StrategyRunResult(
            equity=equity,
            trade_pnls=pd.Series(trade_pnls, dtype=float),
            extras={"final_value": float(cerebro.broker.getvalue())},
        )
