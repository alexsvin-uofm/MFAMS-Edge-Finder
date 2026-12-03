# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // PLUGGABLE QUANTITATIVE STRATEGIES         ·░▒▓ ║
# ║ ──── Phase 1 Static Null Audit · Phase 2 Cross-Venue Lead-Lag Arb   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Event-Driven Quantitative Strategy Layer (`UnifiedEventBus` Subscribers).

MATHEMATICAL & EMPIRICAL THESIS (TWO-PHASE RESEARCH DESIGN)
-----------------------------------------------------------
Both strategies subscribe to `UnifiedEventBus` via `on_event(event, book_pair)` and are
100% agnostic to whether events originate from live WebSockets or historical Zstd-Parquet
replay (`Live == Replay` invariant).

1. PHASE 1 — `StaticGapNullStrategy` (Null-Hypothesis Microstructure Audit):
   Evaluates every cross-venue book update for a riskless two-leg binary lock of clip size `Q`:
     - Direction A: Buy `Q` YES on Kalshi at `VWAP_K_YES(Q)` + Buy `Q` NO on Polymarket at `VWAP_P_NO(Q)`
     - Direction B: Buy `Q` YES on Polymarket at `VWAP_P_YES(Q)` + Buy `Q` NO on Kalshi at `VWAP_K_NO(Q)`

   Since `{YES, NO}` partitions the binary state space (assuming `rule_verified == True`), one
   leg is guaranteed to settle at `100c` ($1.00). Thus per-contract gross and net edge are:
       GrossGap_c = 100 - (VWAP_1(Q) + VWAP_2(Q))
       NetEdge_c  = GrossGap_c - (Fee_1(VWAP_1, Q) + Fee_2(VWAP_2, Q))

   Why naive static scanners fail at equilibrium:
     Near P = 0.50 (`P*(1-P) = 0.25`), Kalshi's quadratic taker fee is `0.07 * 0.25 = 1.75c`
     and Polymarket Global Sports V2 taker fee is `0.03 * 0.25 = 0.75c` (`2.50c` total hurdle,
     or `2.27c` on Polymarket US with the 70% API taker rebate). Resting 1-2c screen gaps are
     strictly unprofitable (`NetEdge_c < 0`) before even counting multi-level VWAP slippage.
     `StaticAuditDiagnostics` logs exact survival counts to prove this null hypothesis empirically.

2. PHASE 2 — `LeadLagImpulseStrategy` (Asynchronous Information Diffusion Arbitrage):
   Targets **non-equilibrium** moments when breaking news (in-game scoring runs, key player
   fouls/injuries, macro releases) hits one venue (`Leader`) before resting market makers on
   the other venue (`Laggard`) cancel their quotes.

   Over a rolling monotonic nanosecond window `W = window_ns` (default 5.0s), a signal fires iff:
     (a) **Settlement Parity Gate**: `book_pair.pair.rule_verified is True` (blocks basis traps
         such as Kalshi TWC station weather vs. Polymarket airport-specific METAR rules).
     (b) **Leader Price Impulse**: `|M_lead(t) - M_lead(t - W)| >= min_impulse_cents` (e.g. >= 5c).
     (c) **Laggard Staleness**:    `|M_lag(t)  - M_lag(t - W)|  <= max_lag_drift_cents` (e.g. <= 1.5c).
     (d) **Volume Confirmation**:  `sum_{tau in [t-W, t]} Vol_lead(tau) >= min_leader_volume`
         (ensures the mid-price jump was driven by genuine aggressive order flow rather than a
         maker pulling a bid on an illiquid book).
     (e) **L2 Depth + Fee Survival**: `quote.net_edge_cents >= min_net_cents` across `Q` contracts.

   Execution Modes (`ExecMode`):
     - `TWO_LEG_LOCK`: Buys stale Laggard leg + hedging Leader leg simultaneously to lock in a
       deterministic USD profit regardless of game outcome.
     - `SINGLE_LEG_CONVERGENCE`: Buys ONLY the stale Laggard leg, saving the Leader's quadratic
       taker fee when expecting the Laggard's mid to mean-revert to the Leader's new fair value.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple
import uuid

from .bus import MarketEvent
from .models import (
    ExecMode,
    FeeEngine,
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    OrderSide,
    PaperTradeRecord,
    TradePrintEvent,
    Venue,
)
from .orderbook import CrossVenueBookPair
from .storage import LedgerStore


@dataclass
class StaticAuditDiagnostics:
    """ Empirical funnel counters proving why static 1-2c screen gaps vanish after fees. """

    ticks_evaluated: int = 0
    gross_gaps_found: int = 0        # Raw `100 - (VWAP_1 + VWAP_2) > 0` before taker fees
    gaps_survived_fees: int = 0      # `net_edge_cents >= min_net_cents` after quadratic fees
    rejected_unverified_rules: int = 0  # Blocked by `rule_verified == False` basis-risk guard


class StaticGapNullStrategy:
    """
    Phase 1 Null-Hypothesis Strategy:
    Evaluates every synchronized L2 book state without directional/impulse filtering and records
    how many apparent raw cross-venue gaps actually clear quadratic taker fees + L2 depth walk.
    """

    STRATEGY_ID = "PHASE1_STATIC_GAP"

    def __init__(
        self,
        ledger: LedgerStore,
        clip_contracts: int = 50,
        min_net_cents: float = 0.25,
        cooldown_ns: int = 5_000_000_000,
    ) -> None:
        self.ledger = ledger
        self.clip_contracts = clip_contracts
        self.min_net_cents = min_net_cents
        self.cooldown_ns = cooldown_ns
        self.stats = StaticAuditDiagnostics()

    def on_event(self, event: MarketEvent, book_pair: CrossVenueBookPair) -> None:
        """Invoked synchronously by `UnifiedEventBus` immediately after `book_pair` mutates."""
        # Trade prints do not mutate resting limit depth; evaluate only on snapshot/delta updates
        if isinstance(event, TradePrintEvent):
            return

        quote = book_pair.best_arbitrage_quote(self.clip_contracts, event.recv_ns)
        if quote is None:
            # Either one venue book is not yet synced (`synced=False`) or L2 depth < clip_contracts
            return

        self.stats.ticks_evaluated += 1
        if quote.gross_gap_cents > 0.0:
            self.stats.gross_gaps_found += 1

        # Fee + VWAP slippage survival hurdle
        if quote.net_edge_cents < self.min_net_cents:
            return

        # Basis-risk circuit breaker: never lock two legs whose resolution rules can diverge!
        if not book_pair.pair.rule_verified:
            self.stats.rejected_unverified_rules += 1
            return

        self.stats.gaps_survived_fees += 1

        # Bucket monotonic time by `cooldown_ns` so 50 rapid micro-deltas inside the same
        # dislocation window hash to the exact same `idempotency_key` (zero duplicate fills).
        bucket = event.recv_ns // self.cooldown_ns
        idem = FeeEngine.build_idempotency_key(
            self.STRATEGY_ID,
            book_pair.pair.pair_id,
            ExecMode.TWO_LEG_LOCK,
            quote.leg1_venue,
            quote.leg1_side,
            bucket,
        )

        fee1_usd = (quote.leg1_fee_cents * self.clip_contracts) / 100.0
        fee2_usd = (quote.leg2_fee_cents * self.clip_contracts) / 100.0
        outlay_usd = (
            ((quote.leg1_vwap_cents + quote.leg2_vwap_cents) * self.clip_contracts) / 100.0
            + fee1_usd
            + fee2_usd
        )
        locked_usd = (quote.net_edge_cents * self.clip_contracts) / 100.0

        rec = PaperTradeRecord(
            trade_id=f"ST-{uuid.uuid4().hex[:8].upper()}",
            idempotency_key=idem,
            strategy_id=self.STRATEGY_ID,
            pair_id=book_pair.pair.pair_id,
            exec_mode=ExecMode.TWO_LEG_LOCK,
            contracts=self.clip_contracts,
            leg1_venue=quote.leg1_venue,
            leg1_side=quote.leg1_side,
            leg1_vwap_cents=quote.leg1_vwap_cents,
            leg1_fee_usd=fee1_usd,
            leg2_venue=quote.leg2_venue,
            leg2_side=quote.leg2_side,
            leg2_vwap_cents=quote.leg2_vwap_cents,
            leg2_fee_usd=fee2_usd,
            gross_gap_cents=quote.gross_gap_cents,
            net_edge_cents=quote.net_edge_cents,
            total_outlay_usd=outlay_usd,
            locked_profit_usd=locked_usd,
            signal_recv_ns=event.recv_ns,
            rationale=f"Static VWAP arb cleared fees (+{quote.net_edge_cents:.2f}c/c)",
        )
        self.ledger.record_trade_idempotent(rec)


class LeadLagImpulseStrategy:
    """
    Phase 2 Asynchronous Information Diffusion Strategy:
    Maintains O(1)-amortized rolling monotonic deques of per-venue mid prices and executed
    trade volume to isolate genuine informed repricings on one venue against stale resting
    liquidity on the lagging venue.
    """

    STRATEGY_ID = "PHASE2_LEAD_LAG_IMPULSE"

    def __init__(
        self,
        ledger: LedgerStore,
        clip_contracts: int = 50,
        window_ns: int = 5_000_000_000,
        min_impulse_cents: float = 5.0,
        max_lag_drift_cents: float = 1.5,
        min_leader_volume: float = 20.0,
        min_net_cents: float = 1.0,
        exec_mode: ExecMode = ExecMode.TWO_LEG_LOCK,
        allow_synth_bars: bool = False,
        reject_coarse_1s_timestamps: bool = False,
    ) -> None:
        self.ledger = ledger
        self.clip_contracts = clip_contracts
        self.window_ns = window_ns
        self.min_impulse_cents = min_impulse_cents
        self.max_lag_drift_cents = max_lag_drift_cents
        self.min_leader_volume = min_leader_volume
        self.min_net_cents = min_net_cents
        self.exec_mode = exec_mode
        self.allow_synth_bars = allow_synth_bars
        self.reject_coarse_1s_timestamps = reject_coarse_1s_timestamps

        # Rolling `(recv_ns, value)` deques keyed by `(pair_id, venue)`
        self._mid_hist: Dict[Tuple[str, Venue], Deque[Tuple[int, float]]] = {}
        self._vol_hist: Dict[Tuple[str, Venue], Deque[Tuple[int, float]]] = {}
        self.impulses_triggered: int = 0
        self.synth_bars_blocked: int = 0
        self.coarse_timestamps_blocked: int = 0

    @staticmethod
    def _prune(dq: Deque[Tuple[int, float]], cutoff_ns: int) -> None:
        """Evicts observations older than `cutoff_ns` from the left of a monotonic deque in O(1) amortized time."""
        while dq and dq[0][0] < cutoff_ns:
            dq.popleft()

    def on_event(self, event: MarketEvent, book_pair: CrossVenueBookPair) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TradePrintEvent)):
            if not self.allow_synth_bars and event.fidelity == FidelityTier.BAR_1M_SYNTH:
                self.synth_bars_blocked += 1
                return
            if self.reject_coarse_1s_timestamps and (event.exchange_ts_ms % 1000 == 0):
                self.coarse_timestamps_blocked += 1
                return

        pid = book_pair.pair.pair_id
        cutoff = event.recv_ns - self.window_ns

        # Step 1: Accumulate aggressive trade print volume into the venue's rolling window.
        #         Why? A sudden mid-price move WITHOUT executed volume often reflects a market
        #         maker widening quotes during uncertainty (adverse selection trap), NOT real news.
        if isinstance(event, TradePrintEvent):
            vq = self._vol_hist.setdefault((pid, event.venue), deque())
            vq.append((event.recv_ns, event.size))
            self._prune(vq, cutoff)
            return

        # Step 2: Enforce contract resolution equivalence before evaluating cross-venue spreads
        if not book_pair.pair.rule_verified:
            return

        # Step 3: Sample current YES mid-prices on both venues and prune stale window entries
        for v in (Venue.KALSHI, book_pair.poly_venue):
            mid = book_pair.book_for(v).mid_yes_cents
            if mid is not None:
                mq = self._mid_hist.setdefault((pid, v), deque())
                mq.append((event.recv_ns, mid))
                self._prune(mq, cutoff)

        k_mq = self._mid_hist.get((pid, Venue.KALSHI))
        p_mq = self._mid_hist.get((pid, book_pair.poly_venue))
        if not (k_mq and p_mq and len(k_mq) >= 2 and len(p_mq) >= 2):
            return

        # Net mid-price displacement over the active lookback window `[t - window_ns, t]`
        dk = k_mq[-1][1] - k_mq[0][1]
        dp = p_mq[-1][1] - p_mq[0][1]

        # Step 4: Asymmetric Impulse vs. Staleness test:
        #         Exactly one venue must have repriced by >= `min_impulse_cents` while the
        #         counterpart venue drifted by <= `max_lag_drift_cents`.
        leader: Optional[Venue] = None
        leader_dp: float = 0.0
        if abs(dp) >= self.min_impulse_cents and abs(dk) <= self.max_lag_drift_cents:
            leader = book_pair.poly_venue
            leader_dp = dp
        elif abs(dk) >= self.min_impulse_cents and abs(dp) <= self.max_lag_drift_cents:
            leader = Venue.KALSHI
            leader_dp = dk

        if leader is None:
            return

        # Step 5: Verify informed trade print volume on the leading venue within `window_ns`
        vq = self._vol_hist.get((pid, leader), deque())
        self._prune(vq, cutoff)
        recent_vol = sum(sz for _, sz in vq)
        if recent_vol < self.min_leader_volume:
            return

        # Step 6: O(1) BBO fast-exit + L2 VWAP walk enforcing net-of-fee profitability
        quote = book_pair.evaluate_arb(
            self.clip_contracts,
            event.recv_ns,
            min_net_cents=self.min_net_cents,
        )
        if quote is None or quote.net_edge_cents < self.min_net_cents:
            return

        # Step 7: Deterministic time-bucketed idempotency hash prevents firing multiple paper
        #         orders on back-to-back deltas belonging to the exact same impulse wave.
        bucket = event.recv_ns // self.window_ns
        idem = FeeEngine.build_idempotency_key(
            self.STRATEGY_ID,
            pid,
            self.exec_mode,
            quote.leg1_venue,
            quote.leg1_side,
            bucket,
        )

        fee1_usd = (quote.leg1_fee_cents * self.clip_contracts) / 100.0
        fee2_usd = (
            (quote.leg2_fee_cents * self.clip_contracts) / 100.0
            if self.exec_mode == ExecMode.TWO_LEG_LOCK
            else 0.0
        )

        if self.exec_mode == ExecMode.TWO_LEG_LOCK:
            outlay = (
                ((quote.leg1_vwap_cents + quote.leg2_vwap_cents) * self.clip_contracts) / 100.0
                + fee1_usd
                + fee2_usd
            )
            locked: Optional[float] = (quote.net_edge_cents * self.clip_contracts) / 100.0
            leg2_v: Optional[Venue] = quote.leg2_venue
            leg2_s: Optional[OrderSide] = quote.leg2_side
            leg2_p: Optional[float] = quote.leg2_vwap_cents
        else:
            # Single-leg directional snipe on the stale venue (unhedged, saves Leg-2 taker fee)
            outlay = (quote.leg1_vwap_cents * self.clip_contracts) / 100.0 + fee1_usd
            locked = None
            leg2_v, leg2_s, leg2_p = None, None, None

        rec = PaperTradeRecord(
            trade_id=f"LL-{uuid.uuid4().hex[:8].upper()}",
            idempotency_key=idem,
            strategy_id=self.STRATEGY_ID,
            pair_id=pid,
            exec_mode=self.exec_mode,
            contracts=self.clip_contracts,
            leg1_venue=quote.leg1_venue,
            leg1_side=quote.leg1_side,
            leg1_vwap_cents=quote.leg1_vwap_cents,
            leg1_fee_usd=fee1_usd,
            leg2_venue=leg2_v,
            leg2_side=leg2_s,
            leg2_vwap_cents=leg2_p,
            leg2_fee_usd=fee2_usd,
            gross_gap_cents=quote.gross_gap_cents,
            net_edge_cents=quote.net_edge_cents,
            total_outlay_usd=outlay,
            locked_profit_usd=locked,
            signal_recv_ns=event.recv_ns,
            rationale=(
                f"{leader.value} impulse {leader_dp:+.1f}c ({recent_vol:.0f}c vol) "
                f"while laggard stale -> +{quote.net_edge_cents:.2f}c/c net"
            ),
        )
        if self.ledger.record_trade_idempotent(rec):
            self.impulses_triggered += 1
