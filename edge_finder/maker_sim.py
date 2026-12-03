# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // QUEUE-AWARE PASSIVE MAKER & LATENCY SIM   ·░▒▓ ║
# ║ ──── Decoupled BrokerPort · FIFO Queue Depletion · Post-Fill Markout ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Decoupled `BrokerPort` execution interface and realistic Level-2 `SimulatedBroker`.

Why Naive Limit-Order Backtests Hallucinate Sharpe > 5.0:
---------------------------------------------------------
A naive backtester fills a passive `BUY YES @ 54c` order the instant the market's
best bid touches `54c` or a single 1-contract trade prints at `54c`. In reality,
three microstructure frictions govern passive market making on Kalshi:
  1. **FIFO Time Priority (`queue_ahead_contracts`)**:
     When you join a price level that already has `250` contracts resting, aggressive
     sellers must chew through all `250` contracts ahead of you before your first
     contract fills — UNLESS the market crashes straight through `54c` to `50c`, in
     which case you get 100% filled exclusively on toxic informed flow!
  2. **Submit & Cancel Wire-Flight Latency (`submit_latency_ns`, `cancel_latency_ns`)**:
     When breaking news hits (e.g., an ASOS temperature jump or NCAA 8-0 run) and
     your strategy calls `cancel_order()`, your resting quote remains exposed on
     Kalshi's matching engine for `cancel_latency_ns` (`50-150ms`) and CAN STILL BE
     LIFTED before the cancel arrives!
  3. **Cont-Kukanov Queue Cancellation Position (`eta = 0.50`)**:
     Following Cont, Kukanov & Stoikov (2014), when visible L2 size at our resting
     price shrinks without an accompanying trade print, `eta` fraction (`50%`) of the
     canceled liquidity is modeled ahead of our order in the FIFO queue and `1 - eta`
     behind it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from .bus import BookTopology, MarketEvent, UnifiedEventBus
from .models import (
    BookSide,
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    OrderAction,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
)
from .orderbook import L2OrderBook
from .storage import PortfolioLedger


@runtime_checkable
class BrokerPort(Protocol):
    """
    Execution port shared identically across `SimulatedBroker` (backtest / shadow),
    `KalshiOrderManager` (Demo / Live Canary), and `RiskGuardian` (firewall decorator).
    """

    def submit_order(self, intent: OrderIntent, now_ns: int) -> OrderRecord:
        ...

    def cancel_order(
        self, order_id: str, now_ns: int, reason: str = "USER_CANCEL"
    ) -> Optional[OrderRecord]:
        ...

    def amend_order(
        self,
        order_id: str,
        new_limit_price_cents: float,
        new_total_contracts: int,
        now_ns: int,
    ) -> Optional[OrderRecord]:
        ...

    def cancel_all(
        self,
        pair_id: Optional[str] = None,
        now_ns: int = 0,
        reason: str = "CANCEL_ALL",
    ) -> int:
        ...

    def active_orders(
        self,
        pair_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> List[OrderRecord]:
        ...


@dataclass
class _PendingMarkout:
    fill_id: str
    pair_id: str
    venue: Venue
    direction_sign: float       # +1.0 for long YES delta, -1.0 for long NO / short YES delta
    yes_fill_cents: float
    fill_recv_ns: int
    recorded_10s: bool = False
    recorded_5m: bool = False


@dataclass
class _PendingAmend:
    order_id: str
    new_limit_price_cents: float
    new_total_contracts: int
    effective_ns: int


class SimulatedBroker:
    """
    Queue-aware, wire-latency-faithful matching simulator plugged directly into
    `UnifiedEventBus` and `PortfolioLedger`.
    """

    MARKOUT_10S_NS = 10_000_000_000
    MARKOUT_5M_NS = 300_000_000_000

    def __init__(
        self,
        bus: UnifiedEventBus,
        portfolio: PortfolioLedger,
        submit_latency_ns: int = 50_000_000,
        cancel_latency_ns: int = 50_000_000,
        cont_kukanov_cancel_eta: float = 0.50,
        reject_synth_bars_for_maker: bool = True,
    ) -> None:
        if submit_latency_ns < 0 or cancel_latency_ns < 0:
            raise ValueError("Wire latencies must be non-negative")
        if not (0.0 <= cont_kukanov_cancel_eta <= 1.0):
            raise ValueError("cont_kukanov_cancel_eta must lie in [0.0, 1.0]")

        self.bus = bus
        self.portfolio = portfolio
        self.submit_latency_ns = int(submit_latency_ns)
        self.cancel_latency_ns = int(cancel_latency_ns)
        self.cont_kukanov_cancel_eta = float(cont_kukanov_cancel_eta)
        self.reject_synth_bars_for_maker = bool(reject_synth_bars_for_maker)

        # order_id -> effective cancel arrival timestamp on matching engine
        self._pending_cancels: Dict[str, Tuple[int, str]] = {}
        self._pending_amends: Dict[str, _PendingAmend] = {}
        self._pending_activations: Dict[str, OrderRecord] = {}
        # order_id -> last observed L2 visible depth at order's resting level
        self._last_visible_depth: Dict[str, float] = {}
        # (pair_id, venue, book_side, yes_price_cents) -> 100ms-TTL signed (ts_ns, balance, applied_eta)
        self._level_flow_ledger: Dict[Tuple[str, Venue, BookSide, float], Tuple[int, float, float]] = {}
        # order_id -> (ts_ns, pre_depleted_drop_sz, actual_eta_credited)
        self._order_cancel_credit: Dict[str, Tuple[int, float, float]] = {}
        self._recent_trade_depletion: Dict[Tuple[str, Venue, BookSide, float], float] = {}
        self._pending_markouts: Deque[_PendingMarkout] = deque()

        # Diagnostic telemetry counters for UI & Promotion Validator
        self.post_only_rejects: int = 0
        self.stp_rejects: int = 0
        self.adverse_cancel_race_fills: int = 0
        self.synth_bar_maker_skips: int = 0

    def attach_to_bus(self) -> None:
        """Registers `SimulatedBroker.on_event` as a universal subscriber on `UnifiedEventBus`."""
        self.bus.subscribe_universal(self.on_event)

    # ── BROKERPORT INTERFACE ──

    def active_orders(
        self,
        pair_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> List[OrderRecord]:
        out: List[OrderRecord] = []
        active_idx = getattr(self.portfolio, "_active_orders_by_pair", None)
        if active_idx is not None and (active_idx or len(self.portfolio.orders) > 64):
            buckets = (
                (active_idx.get(pair_id, {}),)
                if pair_id is not None
                else tuple(active_idx.values())
            )
            for bucket in buckets:
                for o in bucket.values():
                    if o.status not in (
                        OrderStatus.PENDING_NEW,
                        OrderStatus.RESTING,
                        OrderStatus.PARTIAL,
                    ):
                        continue
                    if strategy_id is not None and o.strategy_id != strategy_id:
                        continue
                    out.append(o)
            return out
        for o in self.portfolio.orders.values():
            if o.status not in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
                continue
            if pair_id is not None and o.pair_id != pair_id:
                continue
            if strategy_id is not None and o.strategy_id != strategy_id:
                continue
            out.append(o)
        return out

    def _would_self_trade(self, intent: OrderIntent, activation_ns: int) -> bool:
        """
        Checks whether `intent` crosses any active order from our own account that will
        still be live when `intent` reaches the matching engine at `activation_ns`.
        """
        b_side, yes_px = self._intent_yes_level(
            intent.action, intent.side, intent.limit_price_cents
        )
        for existing in self.active_orders(pair_id=intent.pair_id):
            if existing.venue != intent.venue:
                continue
            pend_cancel = self._pending_cancels.get(existing.order_id)
            if pend_cancel is not None and pend_cancel[0] <= activation_ns:
                # In-flight cancel arrives at or before `intent` activates -> cannot self-trade!
                continue
            ex_b_side, ex_yes_px = self._intent_yes_level(
                existing.action, existing.side, existing.limit_price_cents
            )
            if b_side == BookSide.BID and ex_b_side == BookSide.ASK and yes_px >= ex_yes_px - 1e-9:
                return True
            if b_side == BookSide.ASK and ex_b_side == BookSide.BID and yes_px <= ex_yes_px + 1e-9:
                return True
        return False

    @staticmethod
    def _intent_yes_level(
        action: OrderAction, side: OrderSide, limit_price_cents: float
    ) -> Tuple[BookSide, float]:
        p = round(limit_price_cents, 2)
        if action == OrderAction.BUY and side == OrderSide.YES:
            return BookSide.BID, p
        if action == OrderAction.SELL and side == OrderSide.YES:
            return BookSide.ASK, p
        if action == OrderAction.BUY and side == OrderSide.NO:
            return BookSide.ASK, round(100.0 - p, 2)
        return BookSide.BID, round(100.0 - p, 2)

    def submit_order(self, intent: OrderIntent, now_ns: int) -> OrderRecord:
        sub_ns = intent.submitted_recv_ns if intent.submitted_recv_ns > 0 else now_ns
        act_ns = sub_ns + self.submit_latency_ns
        if self._would_self_trade(intent, act_ns):
            self.stp_rejects += 1
            rec = self.portfolio.create_and_reserve_order(
                intent,
                status=OrderStatus.PENDING_NEW,
                active_recv_ns=sub_ns,
            )
            if rec.status != OrderStatus.REJECTED:
                self.portfolio.release_order(
                    rec.order_id, OrderStatus.REJECTED, sub_ns, reason="SELF_TRADE_PREVENTION"
                )
            return rec

        rec = self.portfolio.create_and_reserve_order(
            intent,
            status=OrderStatus.PENDING_NEW,
            active_recv_ns=act_ns,
        )
        if rec.status == OrderStatus.REJECTED:
            return rec

        if self.submit_latency_ns == 0:
            self._activate_order_on_engine(rec, sub_ns)
        else:
            self._pending_activations[rec.order_id] = rec
        return rec

    def cancel_order(
        self, order_id: str, now_ns: int, reason: str = "USER_CANCEL"
    ) -> Optional[OrderRecord]:
        order = self.portfolio.orders.get(order_id)
        if order is None:
            return None
        if order.status not in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
            return order

        eff_ns = now_ns + self.cancel_latency_ns
        if self.cancel_latency_ns == 0 or (
            order.status == OrderStatus.PENDING_NEW and eff_ns <= order.active_recv_ns
        ):
            self._pending_activations.pop(order_id, None)
            self._pending_cancels.pop(order_id, None)
            self._pending_amends.pop(order_id, None)
            self._last_visible_depth.pop(order_id, None)
            self._order_cancel_credit.pop(order_id, None)
            return self.portfolio.release_order(order_id, OrderStatus.CANCELED, now_ns, reason=reason)

        # Keep existing earlier cancel if already in flight
        if order_id not in self._pending_cancels:
            self._pending_cancels[order_id] = (eff_ns, reason)
        return order

    def cancel_all(
        self,
        pair_id: Optional[str] = None,
        now_ns: int = 0,
        reason: str = "CANCEL_ALL",
    ) -> int:
        targets = self.active_orders(pair_id=pair_id)
        for o in targets:
            self.cancel_order(o.order_id, now_ns, reason=reason)
        return len(targets)

    def amend_order(
        self,
        order_id: str,
        new_limit_price_cents: float,
        new_total_contracts: int,
        now_ns: int,
    ) -> Optional[OrderRecord]:
        """
        Matches Kalshi Trade API v2 `/amend` semantics:
          * `new_total_contracts` = `filled_contracts + new_remaining_contracts`.
          * Size reduction at the identical price preserves FIFO `queue_ahead_contracts`.
          * Price change or size increase resets FIFO queue position behind visible depth.
        """
        order = self.portfolio.orders.get(order_id)
        if order is None or order.status not in (OrderStatus.RESTING, OrderStatus.PARTIAL):
            return order

        if new_total_contracts <= order.filled_contracts:
            return self.cancel_order(order_id, now_ns, reason="AMEND_TO_ZERO")

        if self.submit_latency_ns == 0:
            self._apply_amend_now(order, new_limit_price_cents, new_total_contracts, now_ns)
        else:
            self._pending_amends[order_id] = _PendingAmend(
                order_id=order_id,
                new_limit_price_cents=new_limit_price_cents,
                new_total_contracts=new_total_contracts,
                effective_ns=now_ns + self.submit_latency_ns,
            )
        return order

    # ── INTERNAL MATCHING ENGINE MECHANICS ──

    def _apply_amend_now(
        self,
        order: OrderRecord,
        new_limit_price_cents: float,
        new_total_contracts: int,
        eff_ns: int,
    ) -> None:
        if order.status not in (OrderStatus.RESTING, OrderStatus.PARTIAL):
            return
        new_rem = new_total_contracts - order.filled_contracts
        if new_rem <= 0:
            self.portfolio.release_order(order.order_id, OrderStatus.CANCELED, eff_ns, reason="AMEND_TO_ZERO")
            return

        same_price = abs(round(new_limit_price_cents, 2) - round(order.limit_price_cents, 2)) < 1e-6
        size_decreased = new_rem <= order.remaining_contracts

        # Recompute required collateral delta
        temp_intent = OrderIntent(
            client_order_id=order.client_order_id,
            strategy_id=order.strategy_id,
            pair_id=order.pair_id,
            kalshi_ticker=order.kalshi_ticker,
            venue=order.venue,
            action=order.action,
            side=order.side,
            limit_price_cents=new_limit_price_cents,
            contracts=new_rem,
            tif=order.tif,
            post_only=order.post_only,
            order_group_id=order.order_group_id,
            slate_id=order.slate_id,
            submitted_recv_ns=eff_ns,
            rationale=order.rationale,
        )
        # Release old reservation temporarily to evaluate updated collateral cleanly
        old_res = order.reserved_cash_usd
        self.portfolio.reserved_cash_usd = max(0.0, self.portfolio.reserved_cash_usd - old_res)
        order.reserved_cash_usd = 0.0
        new_res = self.portfolio.estimate_order_cash_reservation(temp_intent)
        if new_res > self.portfolio.available_cash_usd + 1e-9:
            # Restore prior state if amend exceeds available collateral
            self.portfolio.reserved_cash_usd += old_res
            order.reserved_cash_usd = old_res
            return

        self.portfolio.reserved_cash_usd += new_res
        order.reserved_cash_usd = new_res
        order.limit_price_cents = round(new_limit_price_cents, 2)
        order.requested_contracts = new_total_contracts
        order.remaining_contracts = new_rem
        order.updated_recv_ns = eff_ns

        book = self.bus.resolve_book(order.pair_id, order.venue)
        if book is not None and book.synced:
            b_side, yes_px = self._intent_yes_level(
                order.action, order.side, order.limit_price_cents
            )
            if order.post_only and self._is_crossed(book, b_side, yes_px):
                self.post_only_rejects += 1
                self.portfolio.release_order(
                    order.order_id, OrderStatus.CANCELED, eff_ns, reason="AMEND_POST_ONLY_CROSS"
                )
                return
            if not (same_price and size_decreased):
                vis = book.resting_size_at(b_side, yes_px)
                order.queue_ahead_contracts = vis
                self._last_visible_depth[order.order_id] = vis
                self._order_cancel_credit.pop(order.order_id, None)

        if hasattr(self.portfolio, "_sync_order_index"):
            self.portfolio._sync_order_index(order)
        self.portfolio.store.upsert_order(order)

    @staticmethod
    def _is_crossed(book: L2OrderBook, b_side: BookSide, yes_px: float) -> bool:
        if b_side == BookSide.BID:
            asks = book.top_yes_asks(1)
            return bool(asks and asks[0][0] <= yes_px + 1e-9)
        bids = book.top_yes_bids(1)
        return bool(bids and bids[0][0] >= yes_px - 1e-9)

    def _activate_order_on_engine(self, order: OrderRecord, eff_ns: int) -> None:
        self._pending_activations.pop(order.order_id, None)
        if order.status != OrderStatus.PENDING_NEW:
            return
        book = self.bus.resolve_book(order.pair_id, order.venue)
        b_side, yes_px = self._intent_yes_level(
            order.action, order.side, order.limit_price_cents
        )

        # If book isn't synced yet, rest GTC order with 0 initial queue or cancel IOC/FOK
        if book is None or not book.synced:
            if order.tif in (TimeInForce.IOC, TimeInForce.FOK):
                self.portfolio.release_order(
                    order.order_id, OrderStatus.CANCELED, eff_ns, reason="BOOK_NOT_SYNCED"
                )
            else:
                order.status = OrderStatus.RESTING
                order.updated_recv_ns = eff_ns
                order.queue_ahead_contracts = 0.0
                self._last_visible_depth[order.order_id] = 0.0
                if hasattr(self.portfolio, "_sync_order_index"):
                    self.portfolio._sync_order_index(order)
                self.portfolio.store.upsert_order(order)
            return

        crossed = self._is_crossed(book, b_side, yes_px)

        if order.post_only:
            if crossed:
                self.post_only_rejects += 1
                self.portfolio.release_order(
                    order.order_id,
                    OrderStatus.REJECTED,
                    eff_ns,
                    reason="POST_ONLY_CROSS_REJECT",
                )
                return
            vis = book.resting_size_at(b_side, yes_px)
            order.status = OrderStatus.RESTING
            order.queue_ahead_contracts = vis
            order.updated_recv_ns = eff_ns
            self._last_visible_depth[order.order_id] = vis
            if hasattr(self.portfolio, "_sync_order_index"):
                self.portfolio._sync_order_index(order)
            self.portfolio.store.upsert_order(order)
            return

        # Marketable / Taker execution (`IOC`, `FOK`, or crossing `GTC`)
        self._sweep_book_as_taker(order, book, b_side, yes_px, eff_ns)

    def _sweep_book_as_taker(
        self,
        order: OrderRecord,
        book: L2OrderBook,
        b_side: BookSide,
        yes_limit_px: float,
        eff_ns: int,
    ) -> None:
        if b_side == BookSide.BID:
            # Our order wants to BUY YES (or SELL NO) up to `yes_limit_px` -> sweep `yes_asks` ascending
            opp_side = BookSide.ASK
            eligible = [(p, sz) for p, sz in book.top_yes_asks(depth=50) if p <= yes_limit_px + 1e-9]
        else:
            # Our order wants to SELL YES (or BUY NO) down to `yes_limit_px` -> sweep `yes_bids` descending
            opp_side = BookSide.BID
            eligible = [(p, sz) for p, sz in book.top_yes_bids(depth=50) if p >= yes_limit_px - 1e-9]

        if order.tif == TimeInForce.FOK:
            total_avail = sum(int(math.floor(sz + 1e-9)) for _, sz in eligible)
            if total_avail < order.remaining_contracts:
                self.portfolio.release_order(
                    order.order_id, OrderStatus.CANCELED, eff_ns, reason="FOK_INSUFFICIENT_LIQUIDITY"
                )
                return

        for lvl_yes_px, avail_sz in eligible:
            if order.remaining_contracts <= 0:
                break
            max_int = int(math.floor(avail_sz + 1e-9))
            take_qty = min(order.remaining_contracts, max_int)
            if take_qty <= 0:
                continue
            book.consume_liquidity_for_sim(opp_side, lvl_yes_px, float(take_qty))
            side_fill_px = OrderIntent.yes_price_to_side_price(order.side, lvl_yes_px)
            fill_rec = self.portfolio.record_fill(
                order_id=order.order_id,
                contracts=take_qty,
                fill_price_cents=side_fill_px,
                liquidity_role=LiquidityRole.TAKER,
                fill_recv_ns=eff_ns,
            )
            self._enqueue_markout(order, fill_rec.fill_id, lvl_yes_px, eff_ns)

        if order.remaining_contracts > 0:
            if order.tif in (TimeInForce.IOC, TimeInForce.FOK):
                self.portfolio.release_order(
                    order.order_id, OrderStatus.CANCELED, eff_ns, reason="IOC_UNFILLED_REMAINDER"
                )
            else:
                vis = book.resting_size_at(b_side, yes_limit_px)
                order.status = (
                    OrderStatus.PARTIAL if order.filled_contracts > 0 else OrderStatus.RESTING
                )
                order.queue_ahead_contracts = vis
                order.updated_recv_ns = eff_ns
                self._last_visible_depth[order.order_id] = vis
                if hasattr(self.portfolio, "_sync_order_index"):
                    self.portfolio._sync_order_index(order)
                self.portfolio.store.upsert_order(order)

    def _enqueue_markout(
        self, order: OrderRecord, fill_id: str, yes_fill_cents: float, fill_recv_ns: int
    ) -> None:
        long_yes = (order.action == OrderAction.BUY and order.side == OrderSide.YES) or (
            order.action == OrderAction.SELL and order.side == OrderSide.NO
        )
        self._pending_markouts.append(
            _PendingMarkout(
                fill_id=fill_id,
                pair_id=order.pair_id,
                venue=order.venue,
                direction_sign=1.0 if long_yes else -1.0,
                yes_fill_cents=yes_fill_cents,
                fill_recv_ns=fill_recv_ns,
            )
        )

    def _process_due_cancels_and_amends(self, cutoff_ns: int) -> None:
        for oid, (eff_ns, reason) in list(self._pending_cancels.items()):
            if eff_ns <= cutoff_ns:
                self._pending_activations.pop(oid, None)
                self._pending_cancels.pop(oid, None)
                self._pending_amends.pop(oid, None)
                self._last_visible_depth.pop(oid, None)
                self._order_cancel_credit.pop(oid, None)
                o = self.portfolio.orders.get(oid)
                if o and o.status in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
                    self.portfolio.release_order(oid, OrderStatus.CANCELED, eff_ns, reason=reason)

        for oid, pam in list(self._pending_amends.items()):
            if pam.effective_ns <= cutoff_ns:
                self._pending_amends.pop(oid, None)
                o = self.portfolio.orders.get(oid)
                if o is not None:
                    self._apply_amend_now(
                        o, pam.new_limit_price_cents, pam.new_total_contracts, pam.effective_ns
                    )

    def _process_due_activations(self, cutoff_ns: int) -> None:
        if self._pending_activations:
            due = [
                o
                for o in self._pending_activations.values()
                if o.status == OrderStatus.PENDING_NEW and o.active_recv_ns <= cutoff_ns
            ]
            for oid, o in list(self._pending_activations.items()):
                if o.status != OrderStatus.PENDING_NEW:
                    self._pending_activations.pop(oid, None)
        elif len(self.portfolio.orders) <= 64:
            due = [
                o
                for o in self.portfolio.orders.values()
                if o.status == OrderStatus.PENDING_NEW and o.active_recv_ns <= cutoff_ns
            ]
        else:
            return
        if not due:
            return
        due.sort(key=lambda x: x.active_recv_ns)
        for o in due:
            self._pending_activations.pop(o.order_id, None)
            self._activate_order_on_engine(o, o.active_recv_ns)

    def _evaluate_markouts(self, now_ns: int, *, force: bool = False) -> None:
        keep: Deque[_PendingMarkout] = deque()
        while self._pending_markouts:
            pm = self._pending_markouts.popleft()
            age = now_ns - pm.fill_recv_ns
            if not force and age < self.MARKOUT_10S_NS:
                keep.append(pm)
                continue

            book = self.bus.resolve_book(pm.pair_id, pm.venue)
            mid = book.mid_yes_cents if (book is not None and book.synced) else None
            book_recv_ns = getattr(book, "last_recv_ns", 0) if book is not None else 0
            if mid is not None:
                m_val = round(pm.direction_sign * (mid - pm.yes_fill_cents), 4)
                if not pm.recorded_10s and (
                    force
                    or (
                        age >= self.MARKOUT_10S_NS
                        and book_recv_ns >= pm.fill_recv_ns + self.MARKOUT_10S_NS
                    )
                ):
                    self.portfolio.store.update_fill_markouts(pm.fill_id, markout_10s_cents=m_val)
                    pm.recorded_10s = True
                if not pm.recorded_5m and (
                    force
                    or (
                        age >= self.MARKOUT_5M_NS
                        and book_recv_ns >= pm.fill_recv_ns + self.MARKOUT_5M_NS
                    )
                ):
                    self.portfolio.store.update_fill_markouts(pm.fill_id, markout_5m_cents=m_val)
                    pm.recorded_5m = True

            if not pm.recorded_5m:
                keep.append(pm)
        self._pending_markouts = keep

    # ── EVENT BUS CALLBACK ──

    def on_event(self, event: MarketEvent, _state: BookTopology) -> None:
        """
        Processes wire-flight activations/cancels, FIFO passive maker fills, Cont-Kukanov
        queue depletion, post-fill markouts, and terminal market resolutions.
        """
        now_ns = event.recv_ns
        self._process_due_cancels_and_amends(now_ns)

        if isinstance(event, ResolutionEvent):
            # Activate any orders that arrived strictly before close/resolution (`< now_ns`)
            if now_ns > 0:
                self._process_due_activations(now_ns - 1)
            for oid in list(self._pending_cancels.keys()):
                o = self.portfolio.orders.get(oid)
                if o and o.pair_id == event.pair_id and o.venue == event.venue:
                    self._pending_cancels.pop(oid, None)
            self.portfolio.apply_resolution(event)
            return

        if isinstance(event, TradePrintEvent):
            # Activate orders that landed strictly prior to or at this trade print
            self._process_due_activations(now_ns)
            if self.reject_synth_bars_for_maker and event.fidelity == FidelityTier.BAR_1M_SYNTH:
                self.synth_bar_maker_skips += 1
                return

            resting = [
                o
                for o in self.active_orders(pair_id=event.pair_id)
                if o.venue == event.venue and o.status in (OrderStatus.RESTING, OrderStatus.PARTIAL)
            ]
            resting.sort(key=lambda o: o.active_recv_ns)
            book_now = self.bus.resolve_book(event.pair_id, event.venue)

            rem_trade_sz = float(event.size)
            recorded_depletion_keys = set()
            for o in resting:
                if rem_trade_sz <= 1e-9 or o.remaining_contracts <= 0:
                    continue
                b_side, order_yes_px = self._intent_yes_level(
                    o.action, o.side, o.limit_price_cents
                )
                traded_through = (
                    b_side == BookSide.BID and event.price_cents < order_yes_px - 1e-9
                ) or (b_side == BookSide.ASK and event.price_cents > order_yes_px + 1e-9)
                side_matches_touch = (
                    b_side == BookSide.BID and event.side == OrderSide.NO
                ) or (b_side == BookSide.ASK and event.side == OrderSide.YES)
                at_touch = abs(event.price_cents - order_yes_px) <= 1e-9 and side_matches_touch

                if traded_through:
                    # Price moved strictly past our resting order -> fill whole clip if book top
                    # also crossed, otherwise cap conservatively by available print volume.
                    book_crossed = False
                    if book_now is not None and book_now.synced:
                        if b_side == BookSide.BID:
                            asks_now = book_now.top_yes_asks(1)
                            book_crossed = bool(asks_now and asks_now[0][0] <= order_yes_px + 1e-9)
                        else:
                            bids_now = book_now.top_yes_bids(1)
                            book_crossed = bool(bids_now and bids_now[0][0] >= order_yes_px - 1e-9)
                    o.queue_ahead_contracts = 0.0
                    if book_crossed or rem_trade_sz >= float(o.remaining_contracts):
                        fill_qty = o.remaining_contracts
                    else:
                        fill_qty = min(
                            o.remaining_contracts,
                            max(1, int(math.floor(rem_trade_sz + 1e-9))),
                        )
                    if o.order_id in self._pending_cancels:
                        self.adverse_cancel_race_fills += 1
                    fill_rec = self.portfolio.record_fill(
                        order_id=o.order_id,
                        contracts=fill_qty,
                        fill_price_cents=o.limit_price_cents,
                        liquidity_role=LiquidityRole.MAKER,
                        fill_recv_ns=now_ns,
                    )
                    self._enqueue_markout(o, fill_rec.fill_id, order_yes_px, now_ns)
                    if not book_crossed:
                        rem_trade_sz = max(0.0, rem_trade_sz - float(fill_qty))
                    if o.remaining_contracts == 0:
                        self._pending_cancels.pop(o.order_id, None)
                        self._last_visible_depth.pop(o.order_id, None)
                elif at_touch:
                    lvl_key = (event.pair_id, event.venue, b_side, order_yes_px)
                    if lvl_key not in recorded_depletion_keys:
                        recorded_depletion_keys.add(lvl_key)
                        prev_entry = self._level_flow_ledger.get(lvl_key)
                        prev_bal = (
                            prev_entry[1]
                            if (prev_entry is not None and 0 <= now_ns - prev_entry[0] <= 8_000_000)
                            else 0.0
                        )
                        prev_eta = (
                            prev_entry[2]
                            if (prev_entry is not None and 0 <= now_ns - prev_entry[0] <= 8_000_000)
                            else 0.0
                        )
                        new_bal = prev_bal + float(event.size)
                        self._level_flow_ledger[lvl_key] = (
                            now_ns,
                            new_bal,
                            prev_eta if new_bal < 0.0 else 0.0,
                        )
                        self._recent_trade_depletion[lvl_key] = max(0.0, new_bal)

                    cred = self._order_cancel_credit.get(o.order_id)
                    pre_credited = 0.0
                    if cred is not None and 0 <= now_ns - cred[0] <= 8_000_000 and cred[1] > 1e-9:
                        matched_drop = min(rem_trade_sz, cred[1])
                        pre_credited = matched_drop * cred[2]
                        rem_drop = max(0.0, cred[1] - matched_drop)
                        if rem_drop <= 1e-9:
                            self._order_cancel_credit.pop(o.order_id, None)
                        else:
                            self._order_cancel_credit[o.order_id] = (cred[0], rem_drop, cred[2])
                    else:
                        self._order_cancel_credit.pop(o.order_id, None)

                    eff_trade_for_order = max(0.0, rem_trade_sz - pre_credited)
                    absorbed = min(o.queue_ahead_contracts, eff_trade_for_order)
                    o.queue_ahead_contracts = max(0.0, o.queue_ahead_contracts - absorbed)
                    spill = eff_trade_for_order - absorbed
                    fill_qty = min(o.remaining_contracts, int(math.floor(spill + 1e-9)))
                    if fill_qty > 0:
                        if o.order_id in self._pending_cancels:
                            self.adverse_cancel_race_fills += 1
                        fill_rec = self.portfolio.record_fill(
                            order_id=o.order_id,
                            contracts=fill_qty,
                            fill_price_cents=o.limit_price_cents,
                            liquidity_role=LiquidityRole.MAKER,
                            fill_recv_ns=now_ns,
                        )
                        self._enqueue_markout(o, fill_rec.fill_id, order_yes_px, now_ns)
                        rem_trade_sz = max(0.0, rem_trade_sz - float(fill_qty))
                        if o.remaining_contracts == 0:
                            self._pending_cancels.pop(o.order_id, None)
                            self._last_visible_depth.pop(o.order_id, None)
                            self._order_cancel_credit.pop(o.order_id, None)

            self._evaluate_markouts(now_ns)
            return

        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent)):
            book = self.bus.resolve_book(event.pair_id, event.venue)
            if book is not None and book.synced:
                # 1. Update already-resting orders against the newly mutated L2 book
                existing_resting = [
                    o
                    for o in self.active_orders(pair_id=event.pair_id)
                    if o.venue == event.venue and o.status in (OrderStatus.RESTING, OrderStatus.PARTIAL)
                ]
                existing_resting.sort(key=lambda o: o.active_recv_ns)
                level_non_trade_drop: Dict[Tuple[str, Venue, BookSide, float], float] = {}

                for o in existing_resting:
                    if self.reject_synth_bars_for_maker and event.fidelity == FidelityTier.BAR_1M_SYNTH:
                        self.synth_bar_maker_skips += 1
                        continue

                    b_side, order_yes_px = self._intent_yes_level(
                        o.action, o.side, o.limit_price_cents
                    )
                    # Check if opposite side strictly crossed through our resting order
                    strictly_crossed = False
                    if b_side == BookSide.BID:
                        asks = book.top_yes_asks(1)
                        strictly_crossed = bool(asks and asks[0][0] < order_yes_px - 1e-9)
                    else:
                        bids = book.top_yes_bids(1)
                        strictly_crossed = bool(bids and bids[0][0] > order_yes_px + 1e-9)

                    if strictly_crossed and o.remaining_contracts > 0:
                        o.queue_ahead_contracts = 0.0
                        if o.order_id in self._pending_cancels:
                            self.adverse_cancel_race_fills += 1
                        fill_rec = self.portfolio.record_fill(
                            order_id=o.order_id,
                            contracts=o.remaining_contracts,
                            fill_price_cents=o.limit_price_cents,
                            liquidity_role=LiquidityRole.MAKER,
                            fill_recv_ns=now_ns,
                        )
                        self._enqueue_markout(o, fill_rec.fill_id, order_yes_px, now_ns)
                        self._pending_cancels.pop(o.order_id, None)
                        self._last_visible_depth.pop(o.order_id, None)
                        self._order_cancel_credit.pop(o.order_id, None)
                        continue

                    # Position-aware Cont-Kukanov queue update with 100ms-TTL Trade/Delta commutativity
                    new_vis = book.resting_size_at(b_side, order_yes_px)
                    prev_vis = self._last_visible_depth.get(o.order_id, new_vis)
                    if new_vis < prev_vis - 1e-9:
                        lvl_key = (event.pair_id, event.venue, b_side, order_yes_px)
                        drop_sz = prev_vis - new_vis
                        if lvl_key not in level_non_trade_drop:
                            prev_entry = self._level_flow_ledger.get(lvl_key)
                            prev_bal = (
                                prev_entry[1]
                                if (prev_entry is not None and 0 <= now_ns - prev_entry[0] <= 8_000_000)
                                else 0.0
                            )
                            matched_trade = min(drop_sz, max(0.0, prev_bal))
                            nt_drop = max(0.0, drop_sz - matched_trade)
                            level_non_trade_drop[lvl_key] = nt_drop
                            new_bal = prev_bal - drop_sz
                            self._level_flow_ledger[lvl_key] = (
                                now_ns,
                                new_bal,
                                self.cont_kukanov_cancel_eta if new_bal < 0.0 else 0.0,
                            )
                            self._recent_trade_depletion[lvl_key] = max(0.0, new_bal)

                        non_trade_drop = level_non_trade_drop[lvl_key]
                        if non_trade_drop > 1e-9:
                            old_q = o.queue_ahead_contracts
                            pos_frac = min(1.0, max(0.0, old_q / max(1e-9, prev_vis)))
                            eff_eta = self.cont_kukanov_cancel_eta * pos_frac
                            new_q = min(new_vis, max(0.0, old_q - eff_eta * non_trade_drop))
                            actual_reduced = max(0.0, old_q - new_q)
                            o.queue_ahead_contracts = new_q
                            actual_eta = actual_reduced / non_trade_drop
                            self._order_cancel_credit[o.order_id] = (now_ns, non_trade_drop, actual_eta)
                        else:
                            o.queue_ahead_contracts = min(new_vis, o.queue_ahead_contracts)
                            self._order_cancel_credit.pop(o.order_id, None)
                    elif new_vis > prev_vis + 1e-9:
                        self._order_cancel_credit.pop(o.order_id, None)
                    self._last_visible_depth[o.order_id] = new_vis

            # 2. Activate any `PENDING_NEW` orders whose submit flight time completed by `now_ns`
            self._process_due_activations(now_ns)
            self._evaluate_markouts(now_ns)
            return

        # TelemetryEvent or other clock-advancing events also complete due in-flight order activations
        self._process_due_activations(now_ns)
        self._evaluate_markouts(now_ns)
