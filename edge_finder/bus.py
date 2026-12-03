# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // UNIFIED EVENT BUS (LIVE == REPLAY)        ·░▒▓ ║
# ║ ──── Zero-Lookahead Deterministic Dispatch & Live Asyncio Fan-Out   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Central publish/subscribe spine enforcing strict `Live == Replay` parity.

Why Most Student Backtesters Diverge from Live Trading — And How This Fixes It:
-------------------------------------------------------------------------------
In many trading repos, the backtester is written as a vectorized `pandas` script
over CSV columns, while the live bot is a completely separate `while True:` loop.
That split creates two fatal bugs:
  1. Lookahead leakage (accidentally using future row `t+1` or end-of-minute bars).
  2. Logic drift (fixing a fee or VWAP bug in the backtester while forgetting to
     port it to the live script).

Here, `UnifiedEventBus` is the ONLY path to strategy evaluation:
  * Step 1: When `publish(event)` is called, the bus updates the authoritative
    `CrossVenueBookPair` L2 book FIRST.
  * Step 2: If a `SequenceGapError` occurs, the bus aborts dispatch immediately
    so no strategy ever evaluates a corrupted book, and logs the gap for the
    WebSocket supervisor to trigger a fresh snapshot reconnect.
  * Step 3: Every registered subscriber (strategies, FastAPI UI broadcaster,
    metrics loggers) receives `(event, updated_book_pair)` in deterministic
    registration order — supporting both synchronous Python callbacks (fast
    zero-overhead backtesting) and `async def` coroutines (live WebSocket push).
"""

from __future__ import annotations

import inspect
from typing import Awaitable, Callable, Dict, List, Optional, Tuple, Union

from .models import (
    L2DeltaEvent,
    L2SnapshotEvent,
    ResolutionEvent,
    TelemetryEvent,
    TradePrintEvent,
    Venue,
)
from .orderbook import CrossVenueBookPair, EventSlateState, L2OrderBook, SequenceGapError, SingleMarketState

MarketEvent = Union[
    L2SnapshotEvent,
    L2DeltaEvent,
    TradePrintEvent,
    TelemetryEvent,
    ResolutionEvent,
]
BookTopology = Union[CrossVenueBookPair, SingleMarketState, EventSlateState]
EventHandler = Callable[[MarketEvent, CrossVenueBookPair], Union[None, Awaitable[None]]]
UniversalEventHandler = Callable[[MarketEvent, BookTopology], Union[None, Awaitable[None]]]


class UnifiedEventBus:
    """
    Deterministic state-first event bus shared across historical replay and live WebSockets.

    Supports three first-class market topologies simultaneously:
      1. `CrossVenueBookPair`: Paired Kalshi + Polymarket books (`register_pair`).
      2. `SingleMarketState`: Standalone single-venue Kalshi market (`register_market`).
      3. `EventSlateState`: Mutually-exclusive or nested multi-strike slate (`register_slate`).
    """

    def __init__(self) -> None:
        self.books: Dict[str, CrossVenueBookPair] = {}
        self.single_markets: Dict[str, SingleMarketState] = {}
        self.slates: Dict[str, EventSlateState] = {}
        self._leg_to_slate: Dict[str, EventSlateState] = {}
        # Tuple of (callback, accept_all_topologies)
        self._subscribers: List[Tuple[Callable[..., Union[None, Awaitable[None]]], bool]] = []
        self._seq_gap_listeners: List[Callable[[str, int, str], None]] = []
        self.sequence_gaps: List[str] = []
        self.sequence_gap_events: List[Tuple[str, int, str]] = []
        self.events_processed: int = 0

    def register_pair(self, book_pair: CrossVenueBookPair) -> None:
        """Registers a `CrossVenueBookPair` to track incoming L2 snapshots and deltas."""
        self.books[book_pair.pair.pair_id] = book_pair

    def register_market(self, market_state: SingleMarketState) -> None:
        """Registers a standalone single-venue market (`SingleMarketState`)."""
        self.single_markets[market_state.instrument.market_id] = market_state

    def register_slate(self, slate: EventSlateState) -> None:
        """Registers a multi-strike `EventSlateState` and indexes all constituent leg IDs."""
        self.slates[slate.slate_id] = slate
        for leg_id, leg_state in slate.legs.items():
            self._leg_to_slate[leg_id] = slate
            self.single_markets[leg_id] = leg_state

    def resolve_book(self, pair_id: str, venue: Venue) -> Optional[L2OrderBook]:
        """Looks up the authoritative `L2OrderBook` for `(pair_id, venue)` across any topology."""
        if pair_id in self.books:
            return self.books[pair_id].book_for(venue)
        if pair_id in self.single_markets:
            sm = self.single_markets[pair_id]
            if sm.instrument.venue == venue:
                return sm.book
        return None

    def subscribe(
        self,
        handler: Callable[..., Union[None, Awaitable[None]]],
        accept_all_topologies: bool = False,
    ) -> None:
        """
        Attaches an `on_event` callback or async coroutine.
        By default (`accept_all_topologies=False`), legacy two-leg cross-venue strategies
        only receive `(L2/Trade, CrossVenueBookPair)` events so single-market / slate /
        telemetry ticks never break cross-venue-only handlers.
        """
        self._subscribers.append((handler, accept_all_topologies))

    def subscribe_universal(self, handler: UniversalEventHandler) -> None:
        """Convenience alias subscribing `handler` to all topologies, telemetry, and resolutions."""
        self.subscribe(handler, accept_all_topologies=True)

    def attach_recorder(self, recorder: object) -> None:
        """Subscribes a `ParquetTickRecorder` (via `on_event` or `record`) across all bus topologies."""
        on_ev = getattr(recorder, "on_event", None)
        if callable(on_ev):
            self.subscribe_universal(on_ev)  # type: ignore[arg-type]
            return
        rec_fn = getattr(recorder, "record", None)
        if callable(rec_fn):
            self.subscribe_universal(lambda event, _state: rec_fn(event))

    async def _fan_out(self, event: MarketEvent, state: BookTopology, legacy_compatible: bool) -> None:
        for sub, accept_all in self._subscribers:
            if not accept_all and not legacy_compatible:
                continue
            res = sub(event, state)
            if inspect.isawaitable(res):
                await res

    async def publish(self, event: MarketEvent) -> None:
        """
        Mutates L2 / telemetry / resolution state first, guards against sequence gaps,
        and fans out the validated `(event, topology_state)` in deterministic order.
        """
        # 1. Zero-lookahead external sensor / oracle telemetry dispatch
        if isinstance(event, TelemetryEvent):
            targets: List[BookTopology] = []
            if event.pair_id == "*":
                targets.extend(self.books.values())
                targets.extend(self.slates.values())
                for m_id, sm in self.single_markets.items():
                    if m_id not in self._leg_to_slate:
                        targets.append(sm)
            else:
                if event.pair_id in self.books:
                    bp = self.books[event.pair_id]
                    bp.latest_telemetry[event.source] = event
                    targets.append(bp)
                if event.pair_id in self.slates:
                    sl = self.slates[event.pair_id]
                    sl.latest_telemetry[event.source] = event
                    for leg in sl.legs.values():
                        leg.latest_telemetry[event.source] = event
                    targets.append(sl)
                elif event.pair_id in self._leg_to_slate:
                    sl = self._leg_to_slate[event.pair_id]
                    sl.latest_telemetry[event.source] = event
                    self.single_markets[event.pair_id].latest_telemetry[event.source] = event
                    targets.append(sl)
                elif event.pair_id in self.single_markets:
                    sm = self.single_markets[event.pair_id]
                    sm.latest_telemetry[event.source] = event
                    targets.append(sm)

            if not targets:
                return
            self.events_processed += 1
            for st in targets:
                if event.pair_id == "*":
                    st.latest_telemetry[event.source] = event
                    if isinstance(st, EventSlateState):
                        for leg in st.legs.values():
                            leg.latest_telemetry[event.source] = event
                await self._fan_out(event, st, legacy_compatible=False)
            return

        # 2. Terminal contract resolution & settlement dispatch
        if isinstance(event, ResolutionEvent):
            res_targets: List[BookTopology] = []
            if event.pair_id in self.books:
                bp = self.books[event.pair_id]
                bp.resolution = event
                res_targets.append(bp)
            if event.pair_id in self._leg_to_slate:
                sm = self.single_markets[event.pair_id]
                sm.resolution = event
                res_targets.append(self._leg_to_slate[event.pair_id])
            elif event.pair_id in self.single_markets:
                sm = self.single_markets[event.pair_id]
                sm.resolution = event
                res_targets.append(sm)

            if not res_targets:
                return
            self.events_processed += 1
            for st in res_targets:
                await self._fan_out(event, st, legacy_compatible=False)
            return

        # 3. L2 Snapshot / L2 Delta / TradePrint dispatch across paired, slate, or single markets
        book_pair = self.books.get(event.pair_id)
        slate = self._leg_to_slate.get(event.pair_id)
        single_mkt = self.single_markets.get(event.pair_id)

        if book_pair is None and single_mkt is None:
            return

        try:
            if book_pair is not None:
                target_book = book_pair.book_for(event.venue)
                if isinstance(event, L2SnapshotEvent):
                    target_book.apply_snapshot(event)
                elif isinstance(event, L2DeltaEvent):
                    target_book.apply_delta(event)
            if single_mkt is not None and single_mkt.instrument.venue == event.venue:
                if isinstance(event, L2SnapshotEvent):
                    single_mkt.book.apply_snapshot(event)
                elif isinstance(event, L2DeltaEvent):
                    single_mkt.book.apply_delta(event)
        except SequenceGapError as exc:
            # Halt dispatch on dirty book state; notify seq-gap listeners immediately!
            gap_str = str(exc)
            self.sequence_gaps.append(gap_str)
            self.sequence_gap_events.append((event.pair_id, event.recv_ns, gap_str))
            for gap_cb in self._seq_gap_listeners:
                gap_cb(event.pair_id, event.recv_ns, gap_str)
            return

        self.events_processed += 1
        if book_pair is not None:
            await self._fan_out(event, book_pair, legacy_compatible=True)
        if slate is not None:
            await self._fan_out(event, slate, legacy_compatible=False)
        elif single_mkt is not None and book_pair is None:
            await self._fan_out(event, single_mkt, legacy_compatible=False)
