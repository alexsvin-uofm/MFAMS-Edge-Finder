# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // TEAMMATE CUSTOM POD TEMPLATE (`DX-01`)    ·░▒▓ ║
# ║ ──── Copy to `strategies_custom/<your_pod>.py` & Set ENABLED = True ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Template Strategy Pod for MFAMS Teammates (`strategies_custom/`).

How to Use:
-----------
1. Copy this file to `strategies_custom/<your_strategy_name>.py` (do NOT prefix
   your working file with `_`; files starting with `_` are ignored by the loader).
2. Choose a unique `STRATEGY_ID` (<= 64 chars, no whitespace, never `POD1..POD6`
   or `AL08_*`).
3. Set `ENABLED = True` once your logic and offline unit test are ready.
4. Keep `on_event` synchronous OR `async def` — `SafeCustomPodAdapter` handles
   both and isolates uncaught exceptions (circuit-breaking after 5 consecutive
   errors) without disturbing core pods or `RiskGuardian`.
5. Never touch `edge_finder/__init__.py` (pinned at 227 exports by CI).

Note: `self.broker` is ALWAYS wrapped by `RiskGuardian` (2% single-market cap,
6% slate cap, 3% daily drawdown kill switch, VPIN pulls). Never bypass it.
"""

from __future__ import annotations

import uuid

from edge_finder.bus import BookTopology, MarketEvent
from edge_finder.maker_sim import BrokerPort
from edge_finder.models import (
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    OrderAction,
    OrderIntent,
    OrderSide,
    TimeInForce,
)
from edge_finder.orderbook import SingleMarketState
from edge_finder.storage import PortfolioLedger


class TemplateCustomPod:
    """Example passive spread-capture pod (`ENABLED = False` template)."""

    STRATEGY_ID = "CUSTOM_TEMPLATE_EXAMPLE"
    ENABLED = False

    def __init__(self, broker: BrokerPort, portfolio: PortfolioLedger) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self._last_action_ns: dict[str, int] = {}
        self.cooldown_ns: int = 5_000_000_000

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        # 1. Never trade synthetic 1m candlestick bars (`Live == Replay` fidelity guard)
        if (
            isinstance(event, (L2SnapshotEvent, L2DeltaEvent))
            and event.fidelity == FidelityTier.BAR_1M_SYNTH
        ):
            return

        # 2. Example: trade standalone single-venue Kalshi books only when synced
        if not isinstance(state, SingleMarketState):
            return
        if not state.book.synced:
            return

        # 3. Respect Michigan sports geofence (never submit sports orders from MI)
        if state.instrument.category.upper() in {"SPORTS", "NCAAB", "NBA", "NFL", "MLB", "NHL", "PGA"}:
            return

        bids = state.book.top_yes_bids(1)
        asks = state.book.top_yes_asks(1)
        if not bids or not asks:
            return

        best_bid, _ = bids[0]
        best_ask, _ = asks[0]
        spread_cents = best_ask - best_bid
        if spread_cents < 6.0:
            return

        market_id = state.instrument.market_id
        now_ns = event.recv_ns
        if now_ns - self._last_action_ns.get(market_id, -10**18) < self.cooldown_ns:
            return
        if self.broker.active_orders(pair_id=market_id, strategy_id=self.STRATEGY_ID):
            return

        mid_cents = (best_bid + best_ask) / 2.0
        target_bid = min(best_ask - 1.0, best_bid + 1.0)
        if target_bid < 1.0 or target_bid >= best_ask:
            return

        # 4. Log calibrated probability forecast for Murphy BSS & Platt-PAVA tracking
        ts_ms = getattr(event, "exchange_ts_ms", None) or getattr(event, "published_ts_ms", 0)
        self.portfolio.store.log_pod_forecast(
            pair_id=market_id,
            strategy_id=self.STRATEGY_ID,
            forecast_prob=max(0.01, min(0.99, mid_cents / 100.0)),
            market_prob=max(0.01, min(0.99, mid_cents / 100.0)),
            ts_ms=int(ts_ms),
        )

        # 5. Submit passive post_only order strictly through RiskGuardian (`self.broker`)
        self._last_action_ns[market_id] = now_ns
        self.broker.submit_order(
            OrderIntent(
                client_order_id=f"CUST-{uuid.uuid4().hex[:12]}",
                strategy_id=self.STRATEGY_ID,
                pair_id=market_id,
                kalshi_ticker=state.instrument.kalshi_ticker,
                venue=state.instrument.venue,
                action=OrderAction.BUY,
                side=OrderSide.YES,
                limit_price_cents=round(target_bid, 1),
                contracts=4,  # C % 4 == 0 avoids Kalshi 1c ceiling-fee sawtooth drag
                tif=TimeInForce.GTC,
                post_only=True,
                submitted_recv_ns=now_ns,
                rationale=f"Template wide-spread passive join ({spread_cents:.1f}c spread)",
            ),
            now_ns=now_ns,
        )
