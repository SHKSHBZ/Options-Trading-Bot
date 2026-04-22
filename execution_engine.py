"""Upstox paper and live execution engines.

The live/paper paths share a common `StrategyRunner` loop so the same
strategy logic runs identically in backtest, paper, and live modes.
Secrets are sourced from environment variables — never from config.yaml.
"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass

from broker.upstox_adapter import UpstoxAdapter
from strategy_runner import StrategyRunner


REQUIRED_ENV_VARS = ("UPSTOX_API_KEY", "UPSTOX_API_SECRET", "UPSTOX_ACCESS_TOKEN")


@dataclass
class UpstoxCredentials:
    api_key: str
    api_secret: str
    access_token: str
    redirect_uri: str | None = None

    @classmethod
    def from_env(cls) -> "UpstoxCredentials":
        missing = [v for v in REQUIRED_ENV_VARS if not os.environ.get(v)]
        if missing:
            raise RuntimeError(
                f"Missing required environment variables for Upstox: {', '.join(missing)}. "
                "Export them before running paper or live mode."
            )
        return cls(
            api_key=os.environ["UPSTOX_API_KEY"],
            api_secret=os.environ["UPSTOX_API_SECRET"],
            access_token=os.environ["UPSTOX_ACCESS_TOKEN"],
            redirect_uri=os.environ.get("UPSTOX_REDIRECT_URI"),
        )


class BaseTrader:
    def __init__(self, config: dict, strategy: str, symbol: str, dry_run: bool = False):
        self.config = config
        self.strategy_name = strategy
        self.symbol = symbol
        self.dry_run = dry_run

        self.credentials = UpstoxCredentials.from_env()
        self.adapter = UpstoxAdapter(
            credentials=self.credentials,
            base_url=config["api"]["upstox"]["base_url"],
            dry_run=dry_run,
        )
        self.runner = StrategyRunner.from_config(config, strategy, symbol, adapter=self.adapter)
        logging.info("Trader initialized for %s / %s (dry_run=%s)", symbol, strategy, dry_run)

    async def start(self):
        logging.info("Connecting to Upstox feed...")
        await self.adapter.connect()
        try:
            async for tick in self.adapter.stream_ticks(self.symbol):
                self.runner.on_tick(tick)
        except asyncio.CancelledError:
            logging.info("Trader cancelled; disconnecting.")
        finally:
            await self.adapter.disconnect()


class UpstoxPaperTrader(BaseTrader):
    """Paper trading: reads the live Upstox tick stream but routes orders to
    a local fill simulator (paper broker) — no real orders placed."""

    def __init__(self, config, strategy, symbol, dry_run: bool = True):
        super().__init__(config, strategy, symbol, dry_run=True)
        logging.info("Paper trader: all orders will be simulated locally.")


class UpstoxLiveTrader(BaseTrader):
    """Live trading: real orders routed via Upstox REST. dry_run=True still
    logs orders without sending them."""

    def __init__(self, config, strategy, symbol, dry_run: bool = False):
        super().__init__(config, strategy, symbol, dry_run=dry_run)
        logging.info("Live trader initialized (dry_run=%s).", dry_run)
