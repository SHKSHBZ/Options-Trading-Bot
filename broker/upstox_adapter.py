"""Upstox REST + WebSocket adapter.

Wraps the official `upstox-python-sdk` (`upstox_client`) behind a narrow
interface that the rest of the platform depends on. The adapter has two
responsibilities:

1. stream ticks for subscribed instruments (`stream_ticks`)
2. place and cancel orders (`place_order`, `cancel_order`)

In `dry_run=True` mode the adapter logs would-be orders but never touches
the Upstox order API. Paper trading always runs in dry_run mode by
construction.

NOTE: The Upstox SDK is pinned in requirements.txt. The tick-stream
implementation here uses the SDK's MarketDataStreamerV3 where available;
where the SDK surface differs, we fall back to raw REST calls. Real
credentials are required for any network path — never for tests.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import AsyncIterator

log = logging.getLogger(__name__)


class UpstoxAdapter:
    def __init__(self, credentials, base_url: str, dry_run: bool = False):
        self.credentials = credentials
        self.base_url = base_url
        self.dry_run = dry_run
        self._client = None
        self._connected = False

    # ------------------------------------------------------------------
    async def connect(self):
        if self._connected:
            return
        try:
            import upstox_client  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "upstox-python-sdk not installed. `pip install upstox-python-sdk`."
            ) from exc

        configuration = upstox_client.Configuration()
        configuration.access_token = self.credentials.access_token
        self._client = upstox_client.ApiClient(configuration)
        self._connected = True
        log.info("Upstox adapter connected (dry_run=%s).", self.dry_run)

    async def disconnect(self):
        if self._client is not None:
            # upstox_client doesn't expose an explicit close; drop the ref.
            self._client = None
        self._connected = False

    # ------------------------------------------------------------------
    async def stream_ticks(self, symbol: str) -> AsyncIterator[dict]:
        """Yield tick dicts `{'timestamp', 'price', 'volume'}`.

        Placeholder streaming: the Upstox SDK exposes MarketDataStreamerV3
        with a callback-based API. Adapting that to an async generator is
        broker-SDK-specific and is left as a phase-6b task.
        """
        if not self._connected:
            raise RuntimeError("Adapter not connected. Call connect() first.")
        raise NotImplementedError(
            "Live tick streaming via Upstox is not yet wired. Use a recorded "
            "tick fixture (tests/fixtures/ticks_sample.jsonl) for paper-mode "
            "dry runs, or implement MarketDataStreamerV3 integration."
        )
        # Unreachable; kept so the signature is a generator for callers.
        yield  # pragma: no cover

    # ------------------------------------------------------------------
    def place_order(self, order) -> str:
        """Place a single leg order. Returns a broker order id (or local id if dry run)."""
        if self.dry_run:
            order_id = f"dry-{uuid.uuid4().hex[:8]}"
            log.info("[DRY RUN] place_order %s %s qty=%d → %s",
                     order.side.upper(), order.instrument.name, order.qty, order_id)
            return order_id
        if self._client is None:
            raise RuntimeError("Adapter not connected.")

        import upstox_client  # type: ignore
        api = upstox_client.OrderApi(self._client)
        body = upstox_client.PlaceOrderRequest(
            quantity=order.qty,
            product="I",
            validity="DAY",
            price=0,
            tag=f"bot-{order.instrument.name}",
            instrument_token=order.instrument.name,  # expects a real Upstox token in prod
            order_type="MARKET",
            transaction_type=("BUY" if order.side == "buy" else "SELL"),
            disclosed_quantity=0,
            trigger_price=0,
            is_amo=False,
        )
        api_response = api.place_order(body, api_version="2.0")
        order_id = api_response.data.order_id
        log.info("Upstox order placed: %s %s qty=%d order_id=%s",
                 order.side.upper(), order.instrument.name, order.qty, order_id)
        return order_id

    def cancel_order(self, order_id: str):
        if self.dry_run:
            log.info("[DRY RUN] cancel_order %s", order_id)
            return
        if self._client is None:
            raise RuntimeError("Adapter not connected.")
        import upstox_client  # type: ignore
        api = upstox_client.OrderApi(self._client)
        api.cancel_order(order_id, api_version="2.0")
        log.info("Upstox order cancelled: %s", order_id)
