import argparse
import asyncio
import logging
import os
import sys

import backtrader as bt
import yaml

from data_fetcher import load_historical_data
from execution_engine import UpstoxLiveTrader, UpstoxPaperTrader
from options_chain import SyntheticChainBuilder
from strategy_engine import (
    IronCondorStrategy, RSIMomentumStrategy, StraddleStrategy, VolArbStraddleStrategy,
)
from visualizations import generate_backtest_report


STRATEGY_MAP = {
    "straddle": StraddleStrategy,
    "iron_condor": IronCondorStrategy,
    "rsi_momentum": RSIMomentumStrategy,
    "volarb_straddle": VolArbStraddleStrategy,
}


def setup_logging(config):
    log_config = config.get("logging", {})
    level_name = log_config.get("level", "INFO")
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_config.get("file", "trading_platform.log")),
            logging.StreamHandler(sys.stdout),
        ],
    )


def _build_cerebro(config, args):
    from broker.charges import IndianOptionsCharges, OptionsCommInfo

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(args.capital)

    charges = IndianOptionsCharges.from_model_name(config["backtesting"]["charges_model"])
    cerebro.broker.addcommissioninfo(OptionsCommInfo(charges=charges))

    underlying_df = load_historical_data(config["backtesting"]["historical_data_path"])
    underlying_feed = bt.feeds.PandasData(dataname=underlying_df)
    cerebro.adddata(underlying_feed, name="underlying")

    symbol_cfg = config["symbols"][args.symbol]
    chain = SyntheticChainBuilder(
        underlying=underlying_df,
        symbol=args.symbol,
        strike_step=symbol_cfg["strike_step"],
        lot_size=symbol_cfg["lot_size"],
        risk_free_rate=config["backtesting"].get("risk_free_rate", 0.07),
    )
    for feed in chain.iter_feeds():
        cerebro.adddata(feed, name=feed._name)

    StrategyClass = STRATEGY_MAP[args.strategy]
    strategy_kwargs = dict(
        symbol_config=symbol_cfg,
        risk_config=config["risk"],
        chain=chain,
        slippage_percent=config["backtesting"].get("slippage_percent", 0.05),
    )
    if StrategyClass is VolArbStraddleStrategy:
        events_path = config.get("events", {}).get("calendar_path")
        if events_path:
            from events.blackout import BlackoutManager
            from events.calendar import EconomicCalendar
            calendar = EconomicCalendar.from_yaml(events_path)
            strategy_kwargs["blackout_manager"] = BlackoutManager(calendar)
    cerebro.addstrategy(StrategyClass, **strategy_kwargs)

    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe_ratio")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trade_analyzer")
    cerebro.addobserver(bt.observers.Value)
    return cerebro


def run_backtest(config, args):
    logging.info("--- Starting Backtesting Mode ---")
    if args.strategy not in STRATEGY_MAP:
        raise ValueError(f"Strategy '{args.strategy}' not found.")

    cerebro = _build_cerebro(config, args)
    initial_value = cerebro.broker.getvalue()
    results = cerebro.run()
    final_value = cerebro.broker.getvalue()

    strat = results[0]
    trade_analysis = strat.analyzers.trade_analyzer.get_analysis()
    total_trades = trade_analysis.get("total", {}).get("total", 0) or 0
    won_trades = trade_analysis.get("won", {}).get("total", 0) or 0

    metrics = {
        "initial_capital": initial_value,
        "final_capital": final_value,
        "total_return_pct": ((final_value - initial_value) / initial_value) * 100 if initial_value else 0.0,
        "sharpe_ratio": strat.analyzers.sharpe_ratio.get_analysis().get("sharperatio") or 0.0,
        "max_drawdown_pct": strat.analyzers.drawdown.get_analysis().max.drawdown,
        "total_trades": total_trades,
        "win_rate_pct": (won_trades / total_trades * 100) if total_trades else 0.0,
    }

    print("\n--- Backtest Performance Metrics ---")
    for k, v in metrics.items():
        print(f"{k.replace('_', ' ').title()}: {v:.2f}")

    generate_backtest_report(cerebro, metrics, "backtest_report.html")
    logging.info("Report saved to backtest_report.html")
    return metrics


async def run_paper_trading(config, args):
    logging.info("--- Starting Paper Trading Mode (Upstox) ---")
    trader = UpstoxPaperTrader(config, args.strategy, args.symbol, dry_run=True)
    await trader.start()


async def run_live_trading(config, args):
    logging.warning("--- LIVE TRADING MODE ACTIVATED ---")
    if args.dry_run:
        logging.info("Dry-run enabled. No real orders will be placed.")
    else:
        if sys.stdin.isatty():
            confirm = input("Proceed with live trading? (yes/no): ")
            if confirm.lower() != "yes":
                logging.info("Live trading aborted by user.")
                return
        else:
            logging.error("Live trading requires an interactive TTY for confirmation.")
            return
    trader = UpstoxLiveTrader(config, args.strategy, args.symbol, dry_run=args.dry_run)
    await trader.start()


def _load_config(path="config.yaml"):
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"config.yaml not found at {path}. Please create it based on the README.", file=sys.stderr)
        return None


def main():
    parser = argparse.ArgumentParser(description="Options trading platform")
    parser.add_argument("--mode", required=True, choices=["backtest", "paper", "live"])
    parser.add_argument("--strategy", required=True, choices=list(STRATEGY_MAP))
    parser.add_argument("--symbol", default="NIFTY")
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", default=os.environ.get("TRADING_CONFIG", "config.yaml"))
    args = parser.parse_args()

    config = _load_config(args.config)
    if config is None:
        sys.exit(1)

    setup_logging(config)

    if args.mode == "backtest":
        run_backtest(config, args)
    elif args.mode == "paper":
        asyncio.run(run_paper_trading(config, args))
    elif args.mode == "live":
        asyncio.run(run_live_trading(config, args))


if __name__ == "__main__":
    main()
