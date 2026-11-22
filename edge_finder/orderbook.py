# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // IN-MEMORY LEVEL 2 ORDER BOOK ENGINE       ·░▒▓ ║
# ║ ──── Snapshot + Delta Sync · Seq Gap Watchdog · Multi-Level VWAP    ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Authoritative in-memory Level-2 order book state machine and VWAP depth walker.

Why Top-of-Book (Level 1) Backtests Lie — And Why We Walk Full L2 Depth:
------------------------------------------------------------------------
On mid-major college basketball (`KXNCAAMBGAME`) or city weather markets, the
best ask (`Level 1`) might display a seductive price like `52c`, but with only
`8 contracts` ($4.16) resting there, while `Level 2` sits at `56c`! A naive
top-of-book scanner assumes it can buy `100 contracts` at `52c` and logs fake
paper profits. `L2OrderBook.walk_vwap()` walks down the actual resting ladder
level-by-level to compute the true Volume-Weighted Average Price (`VWAP`) for
your exact clip size (`10`, `50`, `100`, `500` contracts).

Reciprocal Binary Book Equivalence (YES Bids <-> NO Asks):
----------------------------------------------------------
In any collateralized binary market where `YES + NO = $1.00` (`100c`):
  * Taking a resting YES Ask at `p_ask` buys YES for `p_ask` cents.
  * Taking a resting YES Bid at `p_bid` sells YES at `p_bid` — which is
    economically identical to **buying NO at `(100 - p_bid)` cents**!
Storing both sides on the unified YES scale (`yes_bids`, `yes_asks`) lets
`top_no_asks()` derive the exact NO ask ladder in one line without maintaining
duplicate inverted dictionaries that could drift out of sync.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .models import (
    ArbitrageQuote,
    BookSide,
    FeeEngine,
    L2DeltaEvent,
    L2SnapshotEvent,
    MatchedPair,
    OrderSide,
    Venue,
)


class SequenceGapError(RuntimeError):
    """
    Raised when a sequenced exchange stream (Kalshi `seq`) skips an integer or
    delivers an incremental delta before an initial snapshot.

    Why We Refuse to Trade on a Sequence Gap:
      If `seq=104` removes all liquidity at `54c` and that packet is dropped,
      applying `seq=105` leaves a "ghost ask" at `54c` in local RAM forever,
      causing the strategy engine to fire phantom arbitrage signals. Raising
      `SequenceGapError` marks `book.synced = False` and signals the WebSocket
      supervisor to reconnect for a fresh `orderbook_snapshot`.
    """


@dataclass
class VWAPFill:
    """Result of walking L2 liquidity for a requested contract clip."""
    vwap_cents: float             # Volume-weighted execution price in cents (1..99)
    filled_contracts: float       # Contracts available within visible book depth
    exhausted_depth: bool         # True if requested clip exceeded total resting book size


class L2OrderBook:
    """Single-venue Level-2 book maintained on the unified YES price scale (1..99 cents)."""

    def __init__(self, pair_id: str, venue: Venue) -> None:
        self.pair_id = pair_id
        self.venue = venue
        # Map: price_cents (rounded to 0.01c) -> resting contract quantity
        self.yes_bids: Dict[float, float] = {}
        self.yes_asks: Dict[float, float] = {}
        self.last_seq: Optional[int] = None
        self.last_exchange_ts_ms: int = 0
        self.last_recv_ns: int = 0
        self.synced: bool = False

    def apply_snapshot(self, snap: L2SnapshotEvent) -> None:
        """Replaces the entire local book with a fresh authoritative L2 snapshot."""
        self.yes_bids = {round(p, 2): sz for p, sz in snap.yes_bids if sz > 0}
        self.yes_asks = {round(p, 2): sz for p, sz in snap.yes_asks if sz > 0}
        self.last_seq = snap.seq
        self.last_exchange_ts_ms = snap.exchange_ts_ms
        self.last_recv_ns = snap.recv_ns
        self.synced = True

    def apply_delta(self, delta: L2DeltaEvent) -> None:
        """
        Applies a single-level L2 mutation while enforcing strict sequence continuity.
        Supports both absolute level replacement (Polymarket `price_change`) and
        signed relative size deltas (Kalshi `orderbook_delta`).
        """
        if not self.synced:
            raise SequenceGapError(
                f"{self.venue.value} received delta before initial snapshot on {self.pair_id}"
            )

        # Enforce strict sequence continuity on streams carrying monotonic `seq` (Kalshi)
        if delta.seq is not None and self.last_seq is not None:
            if delta.seq <= self.last_seq:
                # Safely ignore duplicate frame re-deliveries
                return
            if delta.seq != self.last_seq + 1:
                self.synced = False
                raise SequenceGapError(
                    f"{self.venue.value} seq gap on {self.pair_id}: "
                    f"expected {self.last_seq + 1}, got {delta.seq}"
                )

        target_side = self.yes_bids if delta.side == BookSide.BID else self.yes_asks
        price = round(delta.price_cents, 2)

        if delta.is_absolute_size:
            updated_qty = delta.new_size
        else:
            updated_qty = target_side.get(price, 0.0) + delta.new_size

        # Delete depleted levels immediately so `top_yes_asks/bids` never sees 0-size ghosts
        if updated_qty <= 1e-9:
            target_side.pop(price, None)
        else:
            target_side[price] = updated_qty

        if delta.seq is not None:
            self.last_seq = delta.seq
        self.last_exchange_ts_ms = delta.exchange_ts_ms
        self.last_recv_ns = delta.recv_ns

    def top_yes_asks(self, depth: int = 5) -> List[Tuple[float, float]]:
        """Returns up to `depth` cheapest YES ask levels `[(price_cents, size), ...]` ascending."""
        return sorted(self.yes_asks.items(), key=lambda kv: kv[0])[:depth]

    def top_yes_bids(self, depth: int = 5) -> List[Tuple[float, float]]:
        """Returns up to `depth` highest YES bid levels `[(price_cents, size), ...]` descending."""
        return sorted(self.yes_bids.items(), key=lambda kv: kv[0], reverse=True)[:depth]

    def top_no_asks(self, depth: int = 5) -> List[Tuple[float, float]]:
        """
        Derives the cheapest NO ask levels `[(no_price_cents, size), ...]` ascending.
        Highest YES bid (e.g. 57c) becomes the cheapest NO ask (`100 - 57 = 43c`).
        """
        bids_desc = self.top_yes_bids(depth=depth)
        return [(round(100.0 - p, 2), sz) for p, sz in bids_desc]

    @property
    def mid_yes_cents(self) -> Optional[float]:
        """Top-of-book midpoint in YES cents, falling back to single-sided quote if one side is empty."""
        asks = self.top_yes_asks(1)
        bids = self.top_yes_bids(1)
        if asks and bids:
            return 0.5 * (asks[0][0] + bids[0][0])
        if asks:
            return asks[0][0]
        if bids:
            return bids[0][0]
        return None

    def walk_vwap(self, side: OrderSide, clip_contracts: int) -> Optional[VWAPFill]:
        """
        Sweeps resting ask levels for `side` (`YES` or `NO`) up to `clip_contracts`,
        returning exact Volume-Weighted Average Price (`VWAP`) in cents.
        """
        levels = self.top_yes_asks(depth=50) if side == OrderSide.YES else self.top_no_asks(depth=50)
        if not levels or clip_contracts <= 0:
            return None

        remaining = float(clip_contracts)
        notional_cents = 0.0
        filled = 0.0

        for price, available_sz in levels:
            take = min(remaining, available_sz)
            notional_cents += take * price
            filled += take
            remaining -= take
            if remaining <= 1e-9:
                break

        exhausted = remaining > 1e-9
        if exhausted:
            # Apply a conservative +3c penalty past the deepest visible level when book is thin
            worst_price = min(99.0, levels[-1][0] + 3.0)
            notional_cents += remaining * worst_price

        return VWAPFill(
            vwap_cents=notional_cents / float(clip_contracts),
            filled_contracts=filled,
            exhausted_depth=exhausted,
        )


class CrossVenueBookPair:
    """
    Pairs the live/replayed Kalshi L2 book and Polymarket L2 book for one `MatchedPair`.

    Arbitrage Evaluation Symmetry:
      To lock a riskless $1.00 (`100c`) payout across two venues, there are
      exactly two candidate synthetic portfolios:
        * Route A: Buy `YES` on Kalshi  +  Buy `NO` on Polymarket
        * Route B: Buy `YES` on Polymarket  +  Buy `NO` on Kalshi
      `best_arbitrage_quote()` walks L2 VWAP depth and computes quadratic taker
      fees on BOTH routes, returning whichever route yields higher net edge
      (while rejecting any route whose resting L2 depth cannot fill `clip_contracts`).
    """

    def __init__(self, pair: MatchedPair, poly_venue: Venue = Venue.POLY_GLOBAL) -> None:
        self.pair = pair
        self.poly_venue = poly_venue
        self.kalshi_book = L2OrderBook(pair.pair_id, Venue.KALSHI)
        self.poly_book = L2OrderBook(pair.pair_id, poly_venue)

    def book_for(self, venue: Venue) -> L2OrderBook:
        return self.kalshi_book if venue == Venue.KALSHI else self.poly_book

    def best_arbitrage_quote(self, clip_contracts: int, recv_ns: int) -> Optional[ArbitrageQuote]:
        """Evaluates both cross-venue hedge directions at `clip_contracts` and returns the best."""
        if not (self.kalshi_book.synced and self.poly_book.synced):
            return None

        # Route A: Buy Kalshi YES + Buy Polymarket NO
        k_yes = self.kalshi_book.walk_vwap(OrderSide.YES, clip_contracts)
        p_no = self.poly_book.walk_vwap(OrderSide.NO, clip_contracts)

        # Route B: Buy Polymarket YES + Buy Kalshi NO
        p_yes = self.poly_book.walk_vwap(OrderSide.YES, clip_contracts)
        k_no = self.kalshi_book.walk_vwap(OrderSide.NO, clip_contracts)

        candidates: List[ArbitrageQuote] = []

        if k_yes and p_no and not (k_yes.exhausted_depth or p_no.exhausted_depth):
            f1 = (FeeEngine.taker_fee_usd(Venue.KALSHI, k_yes.vwap_cents, clip_contracts, self.pair) * 100.0) / clip_contracts
            f2 = (FeeEngine.taker_fee_usd(self.poly_venue, p_no.vwap_cents, clip_contracts, self.pair) * 100.0) / clip_contracts
            gross_a = 100.0 - (k_yes.vwap_cents + p_no.vwap_cents)
            net_a = gross_a - (f1 + f2)
            candidates.append(
                ArbitrageQuote(
                    pair_id=self.pair.pair_id,
                    clip_contracts=clip_contracts,
                    leg1_venue=Venue.KALSHI,
                    leg1_side=OrderSide.YES,
                    leg1_vwap_cents=k_yes.vwap_cents,
                    leg1_fee_cents=f1,
                    leg2_venue=self.poly_venue,
                    leg2_side=OrderSide.NO,
                    leg2_vwap_cents=p_no.vwap_cents,
                    leg2_fee_cents=f2,
                    gross_gap_cents=gross_a,
                    net_edge_cents=net_a,
                    recv_ns=recv_ns,
                )
            )

        if p_yes and k_no and not (p_yes.exhausted_depth or k_no.exhausted_depth):
            f1 = (FeeEngine.taker_fee_usd(self.poly_venue, p_yes.vwap_cents, clip_contracts, self.pair) * 100.0) / clip_contracts
            f2 = (FeeEngine.taker_fee_usd(Venue.KALSHI, k_no.vwap_cents, clip_contracts, self.pair) * 100.0) / clip_contracts
            gross_b = 100.0 - (p_yes.vwap_cents + k_no.vwap_cents)
            net_b = gross_b - (f1 + f2)
            candidates.append(
                ArbitrageQuote(
                    pair_id=self.pair.pair_id,
                    clip_contracts=clip_contracts,
                    leg1_venue=self.poly_venue,
                    leg1_side=OrderSide.YES,
                    leg1_vwap_cents=p_yes.vwap_cents,
                    leg1_fee_cents=f1,
                    leg2_venue=Venue.KALSHI,
                    leg2_side=OrderSide.NO,
                    leg2_vwap_cents=k_no.vwap_cents,
                    leg2_fee_cents=f2,
                    gross_gap_cents=gross_b,
                    net_edge_cents=net_b,
                    recv_ns=recv_ns,
                )
            )

        if not candidates:
            return None
        return max(candidates, key=lambda q: q.net_edge_cents)
