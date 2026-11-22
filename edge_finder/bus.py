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
from typing import Awaitable, Callable, Dict, List, Union

from .models import L2DeltaEvent, L2SnapshotEvent, TradePrintEvent
from .orderbook import CrossVenueBookPair, SequenceGapError

MarketEvent = Union[L2SnapshotEvent, L2DeltaEvent, TradePrintEvent]
EventHandler = Callable[[MarketEvent, CrossVenueBookPair], Union[None, Awaitable[None]]]


class UnifiedEventBus:
    """Deterministic state-first event bus shared across historical replay and live WebSockets."""

    def __init__(self) -> None:
        self.books: Dict[str, CrossVenueBookPair] = {}
        self._subscribers: List[EventHandler] = []
        self.sequence_gaps: List[str] = []
        self.events_processed: int = 0

    def register_pair(self, book_pair: CrossVenueBookPair) -> None:
        """Registers a `CrossVenueBookPair` to track incoming L2 snapshots and deltas."""
        self.books[book_pair.pair.pair_id] = book_pair

    def subscribe(self, handler: EventHandler) -> None:
        """Attaches a strategy `on_event` callback or async UI WebSocket broadcaster."""
        self._subscribers.append(handler)

    async def publish(self, event: MarketEvent) -> None:
        """
        Mutates L2 book state first, guards against sequence gaps, and fans out
        the validated `(event, book_pair)` state to all subscribers in order.
        """
        book_pair = self.books.get(event.pair_id)
        if book_pair is None:
            return

        # 1. Update authoritative L2 order book state BEFORE notifying any strategy
        try:
            if isinstance(event, L2SnapshotEvent):
                book_pair.book_for(event.venue).apply_snapshot(event)
            elif isinstance(event, L2DeltaEvent):
                book_pair.book_for(event.venue).apply_delta(event)
        except SequenceGapError as exc:
            # Halt dispatch on dirty book state; LiveIngestorSupervisor watches `sequence_gaps`
            self.sequence_gaps.append(str(exc))
            return

        # 2. Fan out validated state to strategies and UI subscribers
        self.events_processed += 1
        for sub in self._subscribers:
            res = sub(event, book_pair)
            if inspect.isawaitable(res):
                await res
