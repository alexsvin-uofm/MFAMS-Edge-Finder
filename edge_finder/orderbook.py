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
import math
from typing import Any, Dict, List, Optional, Tuple

from .fastcore_bridge import (
    FastDeciCentBook,
    _round_ties_even_scaled,
    fast_maker_queue_fill_hazard,
)
from .models import (
    ArbitrageQuote,
    BookSide,
    FeeEngine,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderSide,
    ResolutionEvent,
    TelemetryEvent,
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
    """
    Single-venue Level-2 book maintained on the unified YES price scale (`0.01..99.99` cents),
    accelerated by `FastDeciCentBook` (`mfams_fastcore` Rust bitset or `bisect` parity engine)
    for `O(1)` BBO reads and zero-allocation depth / `LIP` walks.
    """

    def __init__(self, pair_id: str, venue: Venue) -> None:
        self.pair_id = pair_id
        self.venue = venue
        self._fast_book = FastDeciCentBook(pair_id, venue.value)
        # Lazy cached dict proxies: zero Python dict mutations on hot-path snapshots/deltas!
        self._bids_cache: Optional[Dict[float, float]] = {}
        self._asks_cache: Optional[Dict[float, float]] = {}
        self._bids_dirty: bool = False
        self._asks_dirty: bool = False
        self._boundary_bids: Dict[float, float] = {}
        self._boundary_asks: Dict[float, float] = {}
        self.last_seq: Optional[int] = None
        self.last_exchange_ts_ms: int = 0
        self.last_recv_ns: int = 0
        self._synced: bool = False

    @property
    def yes_bids(self) -> Dict[float, float]:
        """Lazy `price_cents -> size` dict materialized on demand from `_fast_book`."""
        if self._bids_dirty or self._bids_cache is None:
            mat = {p: sz for p, sz in self._fast_book.top_yes_bids(10_000)}
            if self._boundary_bids:
                mat.update(self._boundary_bids)
            self._bids_cache = mat
            self._bids_dirty = False
        return self._bids_cache

    @yes_bids.setter
    def yes_bids(self, value: Dict[float, float]) -> None:
        raw_map = dict(value) if value is not None else {}
        self._bids_cache = raw_map
        self._bids_dirty = False
        self._boundary_bids.clear()
        clean_bids: List[Tuple[float, float]] = []
        for raw_p, raw_sz in raw_map.items():
            try:
                p = round(float(raw_p), 2)
                sz = float(raw_sz)
            except (TypeError, ValueError):
                continue
            if math.isfinite(p) and math.isfinite(sz) and 1e-9 < sz <= 1e12:
                if 0.01 <= p <= 99.99:
                    clean_bids.append((p, sz))
                elif 0.0 <= p <= 100.0:
                    self._boundary_bids[p] = sz
        cur_asks = self._fast_book.top_yes_asks(10_000)
        was_synced = self._synced
        self._fast_book.apply_snapshot(
            clean_bids,
            cur_asks,
            self.last_seq,
            self.last_exchange_ts_ms,
            self.last_recv_ns,
        )
        self._synced = was_synced
        self._fast_book.synced = was_synced

    @property
    def yes_asks(self) -> Dict[float, float]:
        """Lazy `price_cents -> size` dict materialized on demand from `_fast_book`."""
        if self._asks_dirty or self._asks_cache is None:
            mat = {p: sz for p, sz in self._fast_book.top_yes_asks(10_000)}
            if self._boundary_asks:
                mat.update(self._boundary_asks)
            self._asks_cache = mat
            self._asks_dirty = False
        return self._asks_cache

    @yes_asks.setter
    def yes_asks(self, value: Dict[float, float]) -> None:
        raw_map = dict(value) if value is not None else {}
        self._asks_cache = raw_map
        self._asks_dirty = False
        self._boundary_asks.clear()
        clean_asks: List[Tuple[float, float]] = []
        for raw_p, raw_sz in raw_map.items():
            try:
                p = round(float(raw_p), 2)
                sz = float(raw_sz)
            except (TypeError, ValueError):
                continue
            if math.isfinite(p) and math.isfinite(sz) and 1e-9 < sz <= 1e12:
                if 0.01 <= p <= 99.99:
                    clean_asks.append((p, sz))
                elif 0.0 <= p <= 100.0:
                    self._boundary_asks[p] = sz
        cur_bids = self._fast_book.top_yes_bids(10_000)
        was_synced = self._synced
        self._fast_book.apply_snapshot(
            cur_bids,
            clean_asks,
            self.last_seq,
            self.last_exchange_ts_ms,
            self.last_recv_ns,
        )
        self._synced = was_synced
        self._fast_book.synced = was_synced

    def has_liquidity(self, side: Optional[BookSide] = None) -> bool:
        """`O(1)` bitset check returning `True` if resting liquidity exists without dict allocation."""
        if side == BookSide.BID:
            return self._fast_book.best_yes_bid() is not None or bool(self._boundary_bids)
        if side == BookSide.ASK:
            return self._fast_book.best_yes_ask() is not None or bool(self._boundary_asks)
        if hasattr(self._fast_book, "has_liquidity"):
            return bool(self._fast_book.has_liquidity()) or bool(self._boundary_bids or self._boundary_asks)
        return (
            self._fast_book.best_yes_bid() is not None
            or self._fast_book.best_yes_ask() is not None
            or bool(self._boundary_bids or self._boundary_asks)
        )

    @property
    def synced(self) -> bool:
        return self._synced

    @synced.setter
    def synced(self, value: bool) -> None:
        bval = bool(value)
        self._synced = bval
        self._fast_book.synced = bval

    def apply_snapshot(self, snap: L2SnapshotEvent) -> None:
        """Replaces the entire local book with a fresh authoritative L2 snapshot (zero dict alloc)."""
        clean_bids: List[Tuple[float, float]] = []
        self._boundary_bids.clear()
        for p, sz in snap.yes_bids:
            if math.isfinite(p) and math.isfinite(sz) and 1e-9 < sz <= 1e12:
                pr = round(p, 2)
                if 0.01 <= pr <= 99.99:
                    clean_bids.append((pr, float(sz)))
                elif 0.0 <= pr <= 100.0:
                    self._boundary_bids[pr] = float(sz)

        clean_asks: List[Tuple[float, float]] = []
        self._boundary_asks.clear()
        for p, sz in snap.yes_asks:
            if math.isfinite(p) and math.isfinite(sz) and 1e-9 < sz <= 1e12:
                pr = round(p, 2)
                if 0.01 <= pr <= 99.99:
                    clean_asks.append((pr, float(sz)))
                elif 0.0 <= pr <= 100.0:
                    self._boundary_asks[pr] = float(sz)

        self._fast_book.apply_snapshot(
            clean_bids,
            clean_asks,
            snap.seq,
            snap.exchange_ts_ms,
            snap.recv_ns,
        )
        self._bids_cache = None
        self._asks_cache = None
        if not self._fast_book.synced:
            self._boundary_bids.clear()
            self._boundary_asks.clear()
            self._bids_dirty = False
            self._asks_dirty = False
            self._bids_cache = {}
            self._asks_cache = {}
            self.last_seq = None
            self._synced = False
            return
        self._bids_dirty = True
        self._asks_dirty = True
        self.last_seq = snap.seq
        self.last_exchange_ts_ms = snap.exchange_ts_ms
        self.last_recv_ns = snap.recv_ns
        self._synced = True

    def apply_delta(self, delta: L2DeltaEvent) -> None:
        """
        Applies a single-level L2 mutation while enforcing strict sequence continuity.
        Supports both absolute level replacement (Polymarket `price_change`) and
        signed relative size deltas (Kalshi `orderbook_delta`, including `0.1c` deci-cents).
        """
        if not self._synced:
            raise SequenceGapError(
                f"{self.venue.value} received delta before initial snapshot on {self.pair_id}"
            )
        if not math.isfinite(delta.price_cents) or not math.isfinite(delta.new_size) or abs(delta.new_size) > 1e12:
            raise ValueError(f"Non-finite or out-of-range delta on {self.pair_id}: px={delta.price_cents}, sz={delta.new_size}")

        # Enforce strict sequence continuity on streams carrying monotonic `seq` (Kalshi)
        if delta.seq is not None:
            if delta.seq < 0 or delta.seq >= (1 << 63) - 1:
                self.synced = False
                raise SequenceGapError(
                    f"{self.venue.value} invalid seq {delta.seq} on {self.pair_id}"
                )
            if self.last_seq is not None:
                if delta.seq <= self.last_seq:
                    # Safely ignore duplicate frame re-deliveries
                    return
                if delta.seq != self.last_seq + 1:
                    self.synced = False
                    raise SequenceGapError(
                        f"{self.venue.value} seq gap on {self.pair_id}: "
                        f"expected {self.last_seq + 1}, got {delta.seq}"
                    )

        price = round(delta.price_cents, 2)
        is_bid = delta.side == BookSide.BID

        try:
            if 0.01 <= price <= 99.99:
                self._fast_book.apply_delta(
                    is_bid,
                    price,
                    delta.new_size,
                    delta.is_absolute_size,
                    delta.seq,
                    delta.exchange_ts_ms,
                    delta.recv_ns,
                )
            else:
                # Boundary 0.0c / 100.0c lock: advance `_fast_book` seq/timestamps with a 0-size no-op
                self._fast_book.apply_delta(
                    is_bid,
                    50.0,
                    0.0,
                    False,
                    delta.seq,
                    delta.exchange_ts_ms,
                    delta.recv_ns,
                )
                b_map = self._boundary_bids if is_bid else self._boundary_asks
                upd = delta.new_size if delta.is_absolute_size else (b_map.get(price, 0.0) + delta.new_size)
                if upd <= 1e-9:
                    b_map.pop(price, None)
                else:
                    b_map[price] = upd
        except RuntimeError as exc:
            self.synced = False
            raise SequenceGapError(str(exc)) from exc

        if is_bid:
            self._bids_dirty = True
            self._bids_cache = None
        else:
            self._asks_dirty = True
            self._asks_cache = None

        if delta.seq is not None:
            self.last_seq = delta.seq
        self.last_exchange_ts_ms = delta.exchange_ts_ms
        self.last_recv_ns = delta.recv_ns

    @property
    def best_yes_bid(self) -> Optional[Tuple[float, float]]:
        """`O(1)` inside YES bid `(price_cents, size)` from bitset index."""
        if not self._boundary_bids:
            return self._fast_book.best_yes_bid()
        top = self.top_yes_bids(1)
        return top[0] if top else None

    @property
    def best_yes_ask(self) -> Optional[Tuple[float, float]]:
        """`O(1)` inside YES ask `(price_cents, size)` from bitset index."""
        if not self._boundary_asks:
            return self._fast_book.best_yes_ask()
        top = self.top_yes_asks(1)
        return top[0] if top else None

    def top_yes_asks(self, depth: int = 5) -> List[Tuple[float, float]]:
        """Returns up to `depth` cheapest YES ask levels `[(price_cents, size), ...]` ascending."""
        if not self._boundary_asks or not self._synced:
            return self._fast_book.top_yes_asks(depth)
        if depth <= 0:
            return []
        merged = list(self._fast_book.top_yes_asks(depth))
        for p, sz in self._boundary_asks.items():
            if sz > 1e-9:
                merged.append((round(p, 2), float(sz)))
        merged.sort(key=lambda item: item[0])
        return merged[:depth]

    def top_yes_bids(self, depth: int = 5) -> List[Tuple[float, float]]:
        """Returns up to `depth` highest YES bid levels `[(price_cents, size), ...]` descending."""
        if not self._boundary_bids or not self._synced:
            return self._fast_book.top_yes_bids(depth)
        if depth <= 0:
            return []
        merged = list(self._fast_book.top_yes_bids(depth))
        for p, sz in self._boundary_bids.items():
            if sz > 1e-9:
                merged.append((round(p, 2), float(sz)))
        merged.sort(key=lambda item: -item[0])
        return merged[:depth]

    def top_no_asks(self, depth: int = 5) -> List[Tuple[float, float]]:
        """
        Derives the cheapest NO ask levels `[(no_price_cents, size), ...]` ascending.
        Highest YES bid (e.g. 57c) becomes the cheapest NO ask (`100 - 57 = 43c`).
        """
        if not self._boundary_bids or not self._synced:
            return self._fast_book.top_no_asks(depth)
        return [(round(100.0 - p, 2), sz) for p, sz in self.top_yes_bids(depth)]

    def resting_size_at(self, side: BookSide, yes_price_cents: float) -> float:
        """Returns exact visible resting contract depth at `(side, yes_price_cents)`."""
        price = round(yes_price_cents, 2)
        if 0.01 <= price <= 99.99:
            return float(self._fast_book.resting_size_at(side == BookSide.BID, price))
        b_map = self._boundary_bids if side == BookSide.BID else self._boundary_asks
        return float(b_map.get(price, 0.0))

    def consume_liquidity_for_sim(self, side: BookSide, yes_price_cents: float, contracts: float) -> float:
        """
        Locally deducts `contracts` from `(side, yes_price_cents)` when `SimulatedBroker`
        sweeps resting depth via an `IOC` / `FOK` order, preventing double-lifts on the same tick.
        """
        if contracts <= 0.0:
            return 0.0
        price = round(yes_price_cents, 2)
        is_bid = side == BookSide.BID
        if 0.01 <= price <= 99.99:
            taken = float(self._fast_book.consume_liquidity(is_bid, price, contracts))
        else:
            b_map = self._boundary_bids if is_bid else self._boundary_asks
            avail = b_map.get(price, 0.0)
            taken = min(avail, float(contracts))
            rem = avail - taken
            if rem <= 1e-9:
                b_map.pop(price, None)
            else:
                b_map[price] = rem
        if is_bid:
            self._bids_dirty = True
            self._bids_cache = None
        else:
            self._asks_dirty = True
            self._asks_cache = None
        return taken

    @property
    def spread_cents(self) -> Optional[float]:
        """`O(1)` inside bid-ask spread in cents (`best_yes_ask - best_yes_bid`), or `None` if one-sided."""
        return self._fast_book.spread_cents()

    @property
    def mid_yes_cents(self) -> Optional[float]:
        """`O(1)` top-of-book midpoint in YES cents, falling back to single-sided quote if one side is empty."""
        return self._fast_book.mid_yes_cents()

    def walk_vwap(self, side: OrderSide, clip_contracts: int) -> Optional[VWAPFill]:
        """
        Sweeps resting ask levels for `side` (`YES` or `NO`) up to `clip_contracts`,
        returning exact Volume-Weighted Average Price (`VWAP`) in cents.
        """
        res = self._fast_book.walk_vwap(side == OrderSide.YES, int(clip_contracts), 50)
        if res is None:
            return None
        return VWAPFill(
            vwap_cents=res[0],
            filled_contracts=res[1],
            exhausted_depth=res[2],
        )

    def queue_ahead_contracts(
        self,
        side: OrderSide,
        limit_price_cents: float,
        own_resting_contracts: float = 0.0,
        own_resting_price_cents: Optional[float] = None,
    ) -> float:
        """
        Returns cumulative resting contracts strictly ahead of (plus ex-self depth at)
        a passive `BUY` quote on `side` (`OrderSide.YES` or `OrderSide.NO`) at `limit_price_cents`,
        deducting `own_resting_contracts` at `own_resting_price_cents` (`limit_price_cents` when `None`)
        whenever our existing order rests at or strictly better than `limit_price_cents`.

        - `OrderSide.YES`: maps to `YES` bid at `limit_price_cents` (`s >= s0`).
        - `OrderSide.NO`: maps to `YES` ask at `round(100.0 - limit_price_cents, 2)` (`s <= s0`).
        """
        if (
            isinstance(limit_price_cents, bool)
            or isinstance(own_resting_contracts, bool)
            or isinstance(own_resting_price_cents, bool)
        ):
            raise ValueError(
                "limit_price_cents, own_resting_contracts, and own_resting_price_cents must be numeric floats, not bool"
            )
        lim_px = float(limit_price_cents)
        own_c = float(own_resting_contracts)
        if not math.isfinite(lim_px) or not math.isfinite(lim_px * 100.0):
            raise ValueError("limit_price_cents must be finite")
        if not math.isfinite(own_c) or not (0.0 <= own_c <= 1e12):
            raise ValueError("own_resting_contracts must be finite and in [0.0, 1e12]")
        if own_resting_price_cents is not None:
            opx_chk = float(own_resting_price_cents)
            if not math.isfinite(opx_chk) or not math.isfinite(opx_chk * 100.0):
                raise ValueError("own_resting_price_cents must be finite when provided")
        if not self._synced:
            return 0.0

        is_yes_bid = side == OrderSide.YES
        yes_px = round(lim_px, 2) if is_yes_bid else round(100.0 - lim_px, 2)
        own_yes_px: Optional[float] = None
        if own_resting_price_cents is not None:
            own_lim = float(own_resting_price_cents)
            own_yes_px = round(own_lim, 2) if is_yes_bid else round(100.0 - own_lim, 2)
        b_map = self._boundary_bids if is_yes_bid else self._boundary_asks

        if not b_map:
            return float(
                self._fast_book.queue_ahead_contracts(is_yes_bid, yes_px, own_c, own_yes_px)
            )

        acc = float(self._fast_book.queue_ahead_contracts(is_yes_bid, yes_px, own_c, own_yes_px))
        eff_own_yes = own_yes_px if own_yes_px is not None else yes_px
        own_amt = max(0.0, own_c)
        if is_yes_bid:
            for bp, sz in b_map.items():
                if bp >= yes_px:
                    acc += max(0.0, sz - own_amt) if (own_amt > 0.0 and bp == eff_own_yes) else sz
        else:
            for ap, sz in b_map.items():
                if ap <= yes_px:
                    acc += max(0.0, sz - own_amt) if (own_amt > 0.0 and ap == eff_own_yes) else sz

        return _round_ties_even_scaled(acc, 1_000_000.0)

    def evaluate_maker_queue_hazard(
        self,
        side: OrderSide,
        limit_price_cents: float,
        order_contracts: float,
        horizon_sec: float = 30.0,
        uninformed_rate_per_sec: float = 3.5,
        own_resting_contracts: float = 0.0,
        cancel_rate_per_sec: float = 0.5,
        ck_depletion_eta: float = 0.5,
        vpin: float = 0.25,
        vpin_warn_threshold: float = 0.55,
        toxic_arrival_psi: float = 2.0,
        gross_edge_or_half_spread_cents: float = 1.0,
        maker_rebate_cents: float = 0.0,
        maker_fee_cents: float = 0.0,
        toxic_jump_cents: float = 3.5,
        own_resting_price_cents: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates Cont-Kukanov queue depletion + VPIN toxic sweep fill-hazard EV for a passive
        `BUY` quote on `side` (`YES` or `NO`) at `limit_price_cents` (`maker_rebate_cents` defaults
        to `0.0`). Uses the fused zero-dict `FastDeciCentBook.evaluate_queue_hazard_ev` C kernel
        (`< 75 ns`) whenever `_boundary_bids`/`_boundary_asks` are empty.
        """
        numeric_args = (
            limit_price_cents,
            order_contracts,
            horizon_sec,
            uninformed_rate_per_sec,
            own_resting_contracts,
            cancel_rate_per_sec,
            ck_depletion_eta,
            vpin,
            vpin_warn_threshold,
            toxic_arrival_psi,
            gross_edge_or_half_spread_cents,
            maker_rebate_cents,
            maker_fee_cents,
            toxic_jump_cents,
        )
        if any(isinstance(x, bool) for x in numeric_args) or isinstance(
            own_resting_price_cents, bool
        ):
            raise ValueError("All evaluate_maker_queue_hazard numeric inputs must be floats, not bool")
        lim_px = float(limit_price_cents)
        own_c = float(own_resting_contracts)
        if not math.isfinite(lim_px) or not math.isfinite(lim_px * 100.0):
            raise ValueError("limit_price_cents must be finite")
        if not math.isfinite(own_c) or not (0.0 <= own_c <= 1e12):
            raise ValueError("own_resting_contracts must be finite and in [0.0, 1e12]")
        if own_resting_price_cents is not None:
            opx_chk = float(own_resting_price_cents)
            if not math.isfinite(opx_chk) or not math.isfinite(opx_chk * 100.0):
                raise ValueError("own_resting_price_cents must be finite when provided")

        is_yes_bid = side == OrderSide.YES
        yes_px = round(lim_px, 2) if is_yes_bid else round(100.0 - lim_px, 2)
        own_yes_px: Optional[float] = None
        if own_resting_price_cents is not None:
            own_lim = float(own_resting_price_cents)
            own_yes_px = round(own_lim, 2) if is_yes_bid else round(100.0 - own_lim, 2)
        b_map = self._boundary_bids if is_yes_bid else self._boundary_asks

        if not b_map:
            q_a_r, fill_prob_r, toxic_share_r, net_ev_c_r, should_quote = (
                self._fast_book.evaluate_queue_hazard_ev(
                    is_yes_bid,
                    yes_px,
                    own_c,
                    float(order_contracts),
                    float(horizon_sec),
                    float(uninformed_rate_per_sec),
                    float(cancel_rate_per_sec),
                    float(ck_depletion_eta),
                    float(vpin),
                    float(vpin_warn_threshold),
                    float(toxic_arrival_psi),
                    float(gross_edge_or_half_spread_cents),
                    float(maker_rebate_cents),
                    float(maker_fee_cents),
                    float(toxic_jump_cents),
                    own_yes_px,
                )
            )
            return {
                "queue_ahead_contracts": float(q_a_r),
                "fill_prob": float(fill_prob_r),
                "toxic_fill_share": float(toxic_share_r),
                "expected_net_ev_cents_per_ct": float(net_ev_c_r),
                "should_quote": bool(should_quote),
            }

        q_a_r = self.queue_ahead_contracts(side, lim_px, own_c, own_resting_price_cents)
        res = fast_maker_queue_fill_hazard(
            queue_ahead_contracts=q_a_r,
            order_contracts=order_contracts,
            horizon_sec=horizon_sec,
            uninformed_rate_per_sec=uninformed_rate_per_sec,
            cancel_rate_per_sec=cancel_rate_per_sec,
            ck_depletion_eta=ck_depletion_eta,
            vpin=vpin,
            vpin_warn_threshold=vpin_warn_threshold,
            toxic_arrival_psi=toxic_arrival_psi,
            half_spread_cents=gross_edge_or_half_spread_cents,
            maker_rebate_cents=maker_rebate_cents,
            maker_fee_cents=maker_fee_cents,
            toxic_jump_cents=toxic_jump_cents,
        )
        return {
            "queue_ahead_contracts": float(q_a_r),
            "fill_prob": float(res["fill_prob"]),
            "toxic_fill_share": float(res["toxic_fill_share"]),
            "expected_net_ev_cents_per_ct": float(res["expected_net_ev_cents_per_ct"]),
            "should_quote": bool(res["should_quote"]),
        }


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
        self.latest_telemetry: Dict[str, TelemetryEvent] = {}
        self.resolution: Optional[ResolutionEvent] = None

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

    def evaluate_arb(
        self,
        clip_contracts: int,
        recv_ns: int,
        min_net_cents: float = 0.0,
    ) -> Optional[ArbitrageQuote]:
        """
        `O(1)` BBO-screened cross-venue arbitrage evaluator for live/replay hot paths.
        Short-circuits with `0` VWAP walks and `0` fee evaluations whenever top-of-book
        gross edge cannot reach `min_net_cents`, and prunes Route B when `gross_max_b <= net_a`.
        """
        if clip_contracts <= 0 or not (self.kalshi_book.synced and self.poly_book.synced):
            return None

        k_ask = self.kalshi_book.best_yes_ask
        k_bid = self.kalshi_book.best_yes_bid
        p_ask = self.poly_book.best_yes_ask
        p_bid = self.poly_book.best_yes_bid

        gross_max_a: Optional[float] = (
            100.0 - (k_ask[0] + round(100.0 - p_bid[0], 2))
            if (k_ask is not None and p_bid is not None)
            else None
        )
        gross_max_b: Optional[float] = (
            100.0 - (p_ask[0] + round(100.0 - k_bid[0], 2))
            if (p_ask is not None and k_bid is not None)
            else None
        )

        can_a = gross_max_a is not None and gross_max_a >= (min_net_cents - 1e-9)
        can_b = gross_max_b is not None and gross_max_b >= (min_net_cents - 1e-9)
        if not can_a and not can_b:
            return None

        route_a: Optional[ArbitrageQuote] = None
        if can_a:
            k_yes = self.kalshi_book.walk_vwap(OrderSide.YES, clip_contracts)
            if k_yes is not None and not k_yes.exhausted_depth:
                p_no = self.poly_book.walk_vwap(OrderSide.NO, clip_contracts)
                if p_no is not None and not p_no.exhausted_depth:
                    f1 = (
                        FeeEngine.taker_fee_usd(
                            Venue.KALSHI, k_yes.vwap_cents, clip_contracts, self.pair
                        )
                        * 100.0
                    ) / clip_contracts
                    f2 = (
                        FeeEngine.taker_fee_usd(
                            self.poly_venue, p_no.vwap_cents, clip_contracts, self.pair
                        )
                        * 100.0
                    ) / clip_contracts
                    gross_a = 100.0 - (k_yes.vwap_cents + p_no.vwap_cents)
                    net_a = gross_a - (f1 + f2)
                    route_a = ArbitrageQuote(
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

        route_b: Optional[ArbitrageQuote] = None
        if can_b and (
            route_a is None
            or (gross_max_b is not None and gross_max_b >= route_a.net_edge_cents - 1e-9)
        ):
            p_yes = self.poly_book.walk_vwap(OrderSide.YES, clip_contracts)
            if p_yes is not None and not p_yes.exhausted_depth:
                k_no = self.kalshi_book.walk_vwap(OrderSide.NO, clip_contracts)
                if k_no is not None and not k_no.exhausted_depth:
                    f1 = (
                        FeeEngine.taker_fee_usd(
                            self.poly_venue, p_yes.vwap_cents, clip_contracts, self.pair
                        )
                        * 100.0
                    ) / clip_contracts
                    f2 = (
                        FeeEngine.taker_fee_usd(
                            Venue.KALSHI, k_no.vwap_cents, clip_contracts, self.pair
                        )
                        * 100.0
                    ) / clip_contracts
                    gross_b = 100.0 - (p_yes.vwap_cents + k_no.vwap_cents)
                    net_b = gross_b - (f1 + f2)
                    route_b = ArbitrageQuote(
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

        best: Optional[ArbitrageQuote]
        if route_a is not None and route_b is not None:
            best = route_a if route_a.net_edge_cents >= route_b.net_edge_cents else route_b
        else:
            best = route_a if route_a is not None else route_b

        if best is None or best.net_edge_cents < min_net_cents:
            return None
        return best


class SingleMarketState:
    """
    Single-venue L2 order book + zero-lookahead telemetry state for standalone Kalshi
    contracts (e.g., `EarlySeasonNcaabPortalEngine` maker, `EarningsMentionHazardEngine`,
    or `TwapPartialSumLockInEngine` 15-minute `KXBTC` strike).
    """

    def __init__(self, instrument: MarketInstrument) -> None:
        self.instrument = instrument
        self.book = L2OrderBook(instrument.market_id, instrument.venue)
        self.latest_telemetry: Dict[str, TelemetryEvent] = {}
        self.resolution: Optional[ResolutionEvent] = None

    def book_for(self, venue: Venue) -> L2OrderBook:
        if venue != self.instrument.venue:
            raise KeyError(f"SingleMarketState {self.instrument.market_id} only tracks {self.instrument.venue}")
        return self.book


class EventSlateState:
    """
    Multi-strike slate container grouping all sibling brackets/thresholds of one underlying
    event (e.g., 6 mutually-exclusive `KXTSA` / `KXHIGH` buckets or nested `Above K` strikes).

    Enables O(1) structural checks across all strikes on every tick:
      * Mutually-exclusive Dutch-book / probability-sum dilution (`sum(ask_YES) < 100c` or `sum(mid) >> 100c`).
      * Nested `Above K_1 >= Above K_2` monotonicity violation scanning (`LadderLagMonotonicityScanner`).
    """

    def __init__(
        self,
        slate_id: str,
        title: str,
        category: str = "COUNTER",
        mutually_exclusive: bool = True,
    ) -> None:
        self.slate_id = slate_id
        self.title = title
        self.category = category
        self.mutually_exclusive = mutually_exclusive
        self.legs: Dict[str, SingleMarketState] = {}
        self.latest_telemetry: Dict[str, TelemetryEvent] = {}

    def add_leg(self, instrument: Any) -> SingleMarketState:
        if isinstance(instrument, SingleMarketState):
            state = instrument
        else:
            state = SingleMarketState(instrument)
        self.legs[state.instrument.market_id] = state
        return state

    def all_synced(self) -> bool:
        return bool(self.legs) and all(leg.book.synced for leg in self.legs.values())

    def sum_yes_asks_cents(self) -> Optional[float]:
        """Sum of best YES asks across all legs (for mutually exclusive slate arb checks)."""
        if not self.all_synced():
            return None
        total = 0.0
        for leg in self.legs.values():
            asks = leg.book.top_yes_asks(1)
            if not asks:
                return None
            total += asks[0][0]
        return round(total, 4)

    def sum_yes_mids_cents(self) -> Optional[float]:
        """Sum of YES midpoints across all legs (measures retail longshot overround)."""
        if not self.all_synced():
            return None
        total = 0.0
        for leg in self.legs.values():
            mid = leg.book.mid_yes_cents
            if mid is None:
                return None
            total += mid
        return round(total, 4)
