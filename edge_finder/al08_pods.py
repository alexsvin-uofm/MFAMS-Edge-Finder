# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // AL-08 LIVE/REPLAY UNIFIED BUS PODS         ·░▒▓ ║
# ║ ──── S-NEW-1 Basket · S-NEW-2 0.1c Tail · S-NEW-3 3s RFQ · S-NEW-6  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Live & Replay `UnifiedEventBus` Strategy Pods for `AL-08` (`S-NEW-1`, `S-NEW-2`,
`S-NEW-3`, `S-NEW-6`).

Design Invariants:
  1. **Strict `BrokerPort` / `RiskGuardian` Routing**: Every `OrderIntent` flows
     through `self.broker.submit_order(...)` (never bypassing `RiskGuardian`).
  2. **Zero-Lookahead & Fidelity Tier Compliance**: Skips `FidelityTier.BAR_1M_SYNTH`
     on L2/Trade frames and logs ex-ante forecasts via `portfolio.store.log_pod_forecast`.
  3. **Michigan Geofence (`KalshiEX LLC v. Schuler`)**: `S-NEW-3` hard-blocks all
     sports MVE contracts when `michigan_resident=True` (`0` orders submitted).
  4. **`3s` RFQ Confirm Gate & Post-Confirm Latch**: `S-NEW-3` stages valid
     non-sports MVE opportunities in `PENDING_CONFIRM`, waits `>= 3_000_000_000 ns`,
     aborts if edge vanishes or book unsyncs/crosses, submits once upon confirmation,
     and latches `CONFIRMED` until resolution or flat + `rearm_cooldown_ns`.
  5. **Cross-Event `S-NEW-6` Indexing**: Pairs Range (`between`) and Above-K
     (`greater`) contracts across distinct Kalshi `event_ticker`s via canonical
     underlying and settlement horizon matching.

NOTE: Do NOT re-export symbols in `edge_finder/__init__.py` (`len(__all__) == 227`
is a CI-pinned invariant). Import directly from `edge_finder.al08_pods`.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import uuid

from .bus import BookTopology, MarketEvent, UnifiedEventBus
from .kalshi_new_alpha_parlays import (
    KalshiExactFeeCalculator,
    KalshiNetNewStrategiesEngine,
    exact_equicorrelated_student_t5_copula_prob,
)
from .maker_sim import BrokerPort, SimulatedBroker
from .market_scanner import (
    MarketAutoDiscoveryScanner,
    _to_json_safe,
    canonical_underlying_key,
    extract_settlement_horizon_token,
    horizons_match,
    is_sports_mve_market,
)
from .models import (
    BookSide,
    FeeEngine,
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    OrderAction,
    OrderIntent,
    OrderSide,
    ResolutionEvent,
    TelemetryEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
)
from .orderbook import EventSlateState, SingleMarketState
from .risk_guardian import RiskGuardian, RiskLimits
from .storage import LedgerStore, PortfolioLedger


def _new_client_oid(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _finite(raw: Any, fallback: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return float(fallback)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(fallback)
    return val if math.isfinite(val) else float(fallback)


def _resolve_risk_limits(broker: BrokerPort) -> Optional[RiskLimits]:
    lim = getattr(broker, "limits", None)
    if isinstance(lim, RiskLimits):
        return lim
    guardian = getattr(broker, "guardian", None)
    lim2 = getattr(guardian, "limits", None) if guardian is not None else None
    return lim2 if isinstance(lim2, RiskLimits) else None


def _clip_qty_to_broker_limits(
    qty: int,
    leg_prices_cents: Sequence[float],
    broker: BrokerPort,
    portfolio: PortfolioLedger,
    *,
    shared_slate: bool,
) -> int:
    if qty <= 0 or not leg_prices_cents:
        return 0
    lim = _resolve_risk_limits(broker)
    if lim is None:
        return qty
    ref_eq = max(float(portfolio.initial_cash_usd), float(portfolio.cash_usd))
    max_per_mkt = max(0.0, float(lim.max_single_market_frac) * ref_eq)
    max_ord = max(0.0, float(lim.max_single_order_usd))
    cap_per_leg = min(max_per_mkt, max_ord) if max_per_mkt > 0 else max_ord
    max_leg_usd = max(px / 100.0 for px in leg_prices_cents)
    if max_leg_usd > 0.0 and cap_per_leg > 0.0:
        qty = min(qty, int((cap_per_leg * 0.98) // max_leg_usd))
    if shared_slate:
        total_set_usd = sum(px / 100.0 for px in leg_prices_cents)
        max_slate_usd = max(0.0, float(lim.max_correlated_slate_frac) * ref_eq)
        if total_set_usd > 0.0 and max_slate_usd > 0.0:
            qty = min(qty, int((max_slate_usd * 0.98) // total_set_usd))
    return max(0, qty)


# ══════════════════════════════════════════════════════════════════════════════
# POD S-NEW-1: MUTUALLY-EXCLUSIVE NO-BASKET COLLATERAL RETURN
# ══════════════════════════════════════════════════════════════════════════════


class SNew1CollateralReturnPod:
    """
    Monitors synced mutually-exclusive Kalshi `EventSlateState` books (`>= 2` legs)
    where `sum(YES_i) < 1.0`, submits equal-size `NO` basket legs clipped to
    `max_gross_outlay_usd` and minimum L1 depth across all legs, and deduplicates
    repeated ticks via `_latched_slates`, `cooldown_ns`, active orders, and positions.
    """

    STRATEGY_ID = "AL08_S_NEW_1_COLLATERAL_BASKET"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        *,
        min_redeploy_wedge_pct: float = 0.25,
        min_velocity_multiplier_x: float = 1.25,
        cooldown_ns: int = 5_000_000_000,
        max_gross_outlay_usd: float = 600.0,
        opp_yield_annual: float = 0.25,
        hold_days: float = 30.0,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.min_redeploy_wedge_pct = float(min_redeploy_wedge_pct)
        self.min_velocity_multiplier_x = float(min_velocity_multiplier_x)
        self.cooldown_ns = int(cooldown_ns)
        self.max_gross_outlay_usd = float(max_gross_outlay_usd)
        self.opp_yield_annual = float(opp_yield_annual)
        self.hold_days = float(hold_days)

        self._latched_slates: Set[str] = set()
        self._last_fire_ns: Dict[str, int] = {}
        self.baskets_submitted: int = 0
        self.orders_submitted: int = 0
        self.dedup_skips: int = 0
        self.cooldown_skips: int = 0

    def _has_open_exposure_on_slate(self, slate: EventSlateState) -> bool:
        for leg_id in slate.legs:
            if self.broker.active_orders(pair_id=leg_id, strategy_id=self.STRATEGY_ID):
                return True
            pos_no = self.portfolio.positions.get((Venue.KALSHI, leg_id, OrderSide.NO))
            if pos_no is not None and pos_no.open_contracts > 0:
                return True
            pos_yes = self.portfolio.positions.get((Venue.KALSHI, leg_id, OrderSide.YES))
            if pos_yes is not None and pos_yes.open_contracts > 0:
                return True
        return False

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TradePrintEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return
        if not isinstance(state, EventSlateState):
            return

        if isinstance(event, ResolutionEvent):
            if event.pair_id in state.legs:
                self._latched_slates.discard(state.slate_id)
                for o in list(self.broker.active_orders(pair_id=event.pair_id, strategy_id=self.STRATEGY_ID)):
                    self.broker.cancel_order(o.order_id, event.recv_ns, reason="SLATE_LEG_RESOLVED")
            return

        if not isinstance(event, (L2SnapshotEvent, L2DeltaEvent)):
            return
        if not state.mutually_exclusive or len(state.legs) < 2:
            return
        if not state.all_synced():
            return

        ordered_legs = sorted(state.legs.values(), key=lambda lg: lg.instrument.market_id)
        if any(
            (not lg.instrument.mutually_exclusive_slate)
            or lg.instrument.venue != Venue.KALSHI
            or lg.resolution is not None
            for lg in ordered_legs
        ):
            return

        if state.slate_id in self._latched_slates:
            self.dedup_skips += 1
            return

        now_ns = int(event.recv_ns)
        prev_ns = self._last_fire_ns.get(state.slate_id, -10**18)
        if now_ns - prev_ns < self.cooldown_ns:
            self.cooldown_skips += 1
            return

        if self._has_open_exposure_on_slate(state):
            self.dedup_skips += 1
            return

        leg_quotes: List[Tuple[SingleMarketState, float, float, float]] = []
        yes_probs: List[float] = []
        gross_outlay_per_set = 0.0
        min_top_depth = 10**9

        for lg in ordered_legs:
            no_asks = lg.book.top_no_asks(1)
            yes_bids = lg.book.top_yes_bids(1)
            if not no_asks or not yes_bids:
                return
            no_ask_c, top_sz = float(no_asks[0][0]), float(no_asks[0][1])
            if not (0.1 <= no_ask_c <= 99.0) or top_sz < 1.0:
                return
            yes_bid_c = float(yes_bids[0][0])
            yp = max(0.001, min(0.999, yes_bid_c / 100.0))
            yes_probs.append(yp)
            gross_outlay_per_set += no_ask_c / 100.0
            min_top_depth = min(min_top_depth, int(math.floor(top_sz + 1e-9)))
            leg_quotes.append((lg, no_ask_c, yp, top_sz))

        if sum(yes_probs) >= 1.0 - 1e-9 or gross_outlay_per_set <= 0.0:
            return

        avail_cash = float(self.portfolio.available_cash_usd)
        if avail_cash < 50.0:
            return

        eval_s1 = KalshiNetNewStrategiesEngine.evaluate_s_new_1_collateral_return(
            yes_probs=yes_probs,
            opp_yield_annual=self.opp_yield_annual,
            hold_days=self.hold_days,
            bankroll_usd=avail_cash,
        )
        wedge_pct = float(eval_s1["redeploy_wedge_pct_of_locked"])
        vel_mult = float(eval_s1["velocity_multiplier_x"])
        if wedge_pct < self.min_redeploy_wedge_pct or vel_mult < self.min_velocity_multiplier_x:
            return

        max_sets_outlay = int(self.max_gross_outlay_usd // gross_outlay_per_set)
        max_sets_cash = int(avail_cash // (gross_outlay_per_set + 0.05))
        qty = min(min_top_depth, max_sets_outlay, max_sets_cash)
        qty = _clip_qty_to_broker_limits(
            qty,
            [px for _, px, _, _ in leg_quotes],
            self.broker,
            self.portfolio,
            shared_slate=True,
        )
        if qty < 1:
            return

        submitted_any = 0
        for lg, no_ask_c, yp, _sz in leg_quotes:
            mid_prob = max(0.001, min(0.999, (lg.book.mid_yes_cents or (yp * 100.0)) / 100.0))
            self.portfolio.store.log_pod_forecast(
                lg.instrument.market_id,
                self.STRATEGY_ID,
                yp,
                mid_prob,
                int(event.exchange_ts_ms),
            )
            rec = self.broker.submit_order(
                OrderIntent(
                    client_order_id=_new_client_oid("AL08S1"),
                    strategy_id=self.STRATEGY_ID,
                    pair_id=lg.instrument.market_id,
                    kalshi_ticker=lg.instrument.kalshi_ticker,
                    venue=lg.instrument.venue,
                    action=OrderAction.BUY,
                    side=OrderSide.NO,
                    limit_price_cents=round(no_ask_c, 2),
                    contracts=qty,
                    tif=TimeInForce.IOC,
                    post_only=False,
                    slate_id=state.slate_id,
                    submitted_recv_ns=now_ns,
                    rationale=f"S-NEW-1 NO-basket (Vm={vel_mult:.2f}x, wedge={wedge_pct:.2f}%)",
                ),
                now_ns=now_ns,
            )
            submitted_any += 1
            _ = rec

        if submitted_any > 0:
            self._latched_slates.add(state.slate_id)
            self._last_fire_ns[state.slate_id] = now_ns
            self.baskets_submitted += 1
            self.orders_submitted += submitted_any


# ══════════════════════════════════════════════════════════════════════════════
# POD S-NEW-2: SUBPENNY TAPERED DECI-CENT TAIL MAKER
# ══════════════════════════════════════════════════════════════════════════════


class SNew2SubpennyTailPod:
    """
    Passive `post_only` maker pod for Kalshi `tapered_deci_cent` (`tick_size_cents <= 0.1`)
    and extreme tail contracts (`<= 10c` or `>= 90c`), strictly gating subpenny `0.1c`
    quotes by `instrument.tick_size_cents` and never submitting fractional ticks on
    standard `1.0c` books.
    """

    STRATEGY_ID = "AL08_S_NEW_2_SUBPENNY_TAIL"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        *,
        min_edge_cents: float = 0.15,
        base_contracts: int = 25,
        designated_maker_series: bool = True,
        max_upper_tail_cents: float = 99.8,
        cooldown_ns: int = 1_000_000_000,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.min_edge_cents = float(min_edge_cents)
        self.base_contracts = int(base_contracts)
        self.designated_maker_series = bool(designated_maker_series)
        self.max_upper_tail_cents = float(max_upper_tail_cents)
        self.cooldown_ns = int(cooldown_ns)

        self.quotes_submitted: int = 0
        self.quotes_canceled: int = 0
        self.subpenny_tick_ineligible_skips: int = 0
        self._last_quote_ns: Dict[str, int] = {}

    def _cancel_active(self, pair_id: str, now_ns: int, reason: str) -> None:
        for o in list(self.broker.active_orders(pair_id=pair_id, strategy_id=self.STRATEGY_ID)):
            res = self.broker.cancel_order(o.order_id, now_ns, reason=reason)
            if res is not None:
                self.quotes_canceled += 1

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TradePrintEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return
        if not isinstance(state, SingleMarketState):
            return
        if state.instrument.venue != Venue.KALSHI:
            return

        pair_id = state.instrument.market_id
        now_ns = int(event.recv_ns)

        if isinstance(event, ResolutionEvent):
            self._cancel_active(pair_id, now_ns, "MARKET_RESOLVED")
            return

        if not isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TradePrintEvent, TelemetryEvent)):
            return
        if state.resolution is not None or not state.book.synced:
            self._cancel_active(pair_id, now_ns, "BOOK_UNSYNCED_OR_RESOLVED")
            return

        best_bid = state.book.best_yes_bid
        best_ask = state.book.best_yes_ask
        if best_bid is None or best_ask is None:
            self._cancel_active(pair_id, now_ns, "ONE_SIDED_BOOK")
            return

        bid_c, _bid_sz = float(best_bid[0]), float(best_bid[1])
        ask_c, _ask_sz = float(best_ask[0]), float(best_ask[1])
        if ask_c <= bid_c:
            self._cancel_active(pair_id, now_ns, "CROSSED_BOOK")
            return

        tick_size = float(getattr(state.instrument, "tick_size_cents", 1.0) or 1.0)
        is_subpenny_eligible = tick_size <= 0.1 + 1e-9
        is_tail_zone = (ask_c <= 10.0 + 1e-9) or (bid_c >= 90.0 - 1e-9)
        if not (is_subpenny_eligible or is_tail_zone):
            return
        if is_sports_mve_market(
            category=state.instrument.category,
            series_ticker=state.instrument.series_ticker,
            event_ticker=state.instrument.event_ticker,
            title=state.instrument.title,
        ):
            return
        spread = ask_c - bid_c

        if is_subpenny_eligible:
            # 0.1c tapered_deci_cent grid, strictly non-crossing: quote_bid <= best_ask - 0.1
            step = 0.1
            improve_bid = bid_c + step if spread > 0.2 + 1e-9 else bid_c
            quote_bid = round(max(0.1, min(99.8, min(ask_c - 0.1, improve_bid))), 1)
            improve_ask = ask_c - step if spread > 0.2 + 1e-9 else ask_c
            quote_ask = round(max(quote_bid + 0.1, min(99.9, max(bid_c + 0.1, improve_ask))), 1)
            if quote_bid > ask_c - 0.1 + 1e-9 or quote_bid >= quote_ask:
                self._cancel_active(pair_id, now_ns, "EDGE_INVERTED")
                return
        else:
            # Standard 1.0c book: NEVER submit fractional subpenny ticks
            if spread < 1.0 - 1e-9 or ask_c < 2.0 - 1e-9:
                self.subpenny_tick_ineligible_skips += 1
                self._cancel_active(pair_id, now_ns, "SUBPENNY_TICK_INELIGIBLE")
                return
            max_noncross_bid = float(math.floor(ask_c - 1.0 + 1e-9))
            desired_int_bid = float(math.floor(bid_c + (1.0 if spread >= 3.0 - 1e-9 else 0.0) + 1e-9))
            quote_bid = float(max(1.0, min(98.0, min(max_noncross_bid, desired_int_bid))))
            quote_ask = float(min(99.0, max(quote_bid + 1.0, math.ceil(ask_c - (1.0 if spread >= 3.0 - 1e-9 else 0.0) - 1e-9))))
            if quote_bid > ask_c - 1.0 + 1e-9 or quote_bid >= quote_ask:
                self.subpenny_tick_ineligible_skips += 1
                self._cancel_active(pair_id, now_ns, "SUBPENNY_TICK_INELIGIBLE")
                return

        if quote_bid > self.max_upper_tail_cents:
            self._cancel_active(pair_id, now_ns, "UPPER_TAIL_WIPEOUT_CAP")
            return

        qty = max(1, self.base_contracts)
        eval_s2 = KalshiNetNewStrategiesEngine.evaluate_s_new_2_subpenny_tails(
            bid_cents=quote_bid,
            ask_cents=quote_ask,
            contracts=qty,
            designated_maker_series=self.designated_maker_series,
        )
        net_edge_cents = float(eval_s2["net_spread_per_contract_usd"]) * 100.0
        if net_edge_cents < self.min_edge_cents:
            if not is_subpenny_eligible:
                self.subpenny_tick_ineligible_skips += 1
            self._cancel_active(pair_id, now_ns, "EDGE_BELOW_MIN")
            return

        existing = self.broker.active_orders(pair_id=pair_id, strategy_id=self.STRATEGY_ID)
        if any(abs(o.limit_price_cents - quote_bid) < 1e-6 for o in existing):
            return
        if existing:
            self._cancel_active(pair_id, now_ns, "REPRICE_SUBPENNY")

        prev_ns = self._last_quote_ns.get(pair_id, -10**18)
        if now_ns - prev_ns < self.cooldown_ns:
            return

        ts_ms = int(getattr(event, "exchange_ts_ms", getattr(event, "published_ts_ms", now_ns // 1_000_000)))
        fair_p = max(0.001, min(0.999, 0.5 * (quote_bid + quote_ask) / 100.0))
        mid_p = max(0.001, min(0.999, (state.book.mid_yes_cents or (fair_p * 100.0)) / 100.0))
        self.portfolio.store.log_pod_forecast(pair_id, self.STRATEGY_ID, fair_p, mid_p, ts_ms)

        self.broker.submit_order(
            OrderIntent(
                client_order_id=_new_client_oid("AL08S2"),
                strategy_id=self.STRATEGY_ID,
                pair_id=pair_id,
                kalshi_ticker=state.instrument.kalshi_ticker,
                venue=state.instrument.venue,
                action=OrderAction.BUY,
                side=OrderSide.YES,
                limit_price_cents=quote_bid,
                contracts=qty,
                tif=TimeInForce.GTC,
                post_only=True,
                submitted_recv_ns=now_ns,
                rationale=(
                    f"S-NEW-2 {'0.1c' if is_subpenny_eligible else '1.0c'} tail quote "
                    f"({quote_bid:.1f}c/{quote_ask:.1f}c, net={net_edge_cents:.3f}c)"
                ),
            ),
            now_ns=now_ns,
        )
        self._last_quote_ns[pair_id] = now_ns
        self.quotes_submitted += 1


# ══════════════════════════════════════════════════════════════════════════════
# POD S-NEW-3: NON-SPORTS MVE FRÉCHET + 3S RFQ CONFIRM GATE
# ══════════════════════════════════════════════════════════════════════════════


class SNew3NonSportsMveRfqPod:
    """
    Non-sports Multivariate Event (`MVE`) RFQ pod enforcing:
      1. Hard Michigan geofence blocking sports MVE contracts (`mi_sports_blocked`).
      2. Fréchet / Student-t5 edge validation net of `0.035` combo-maker or `0.07` taker fees.
      3. `3_000_000_000 ns` (`3.0s`) confirm gate (`IDLE -> PENDING_CONFIRM -> CONFIRMED`)
         with stale-edge abort and post-confirm latch preventing duplicate RFQ spam.
    """

    STRATEGY_ID = "AL08_S_NEW_3_NONSPORTS_MVE_RFQ"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        *,
        confirm_delay_ns: int = 3_000_000_000,
        max_active_rfqs: int = 100,
        michigan_resident: bool = True,
        min_edge_cents: float = 1.5,
        rearm_cooldown_ns: int = 10_000_000_000,
        is_combo_maker: bool = True,
        base_contracts: int = 20,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.confirm_delay_ns = int(confirm_delay_ns)
        self.max_active_rfqs = int(max_active_rfqs)
        self.michigan_resident = bool(michigan_resident)
        self.min_edge_cents = float(min_edge_cents)
        self.rearm_cooldown_ns = int(rearm_cooldown_ns)
        self.is_combo_maker = bool(is_combo_maker)
        self.base_contracts = int(base_contracts)

        self._gate_states: Dict[str, Dict[str, Any]] = {}
        self.rfqs_staged: int = 0
        self.rfqs_waiting_confirm: int = 0
        self.rfqs_aborted_stale: int = 0
        self.rfqs_confirmed_submitted: int = 0
        self.mi_sports_blocked: int = 0

    @property
    def pending_rfq_gates(self) -> int:
        return sum(1 for g in self._gate_states.values() if g.get("state") == "PENDING_CONFIRM")

    def gate_state_for(self, pair_id: str) -> str:
        return str(self._gate_states.get(pair_id, {}).get("state", "IDLE"))

    def _is_position_flat(self, pair_id: str) -> bool:
        if self.broker.active_orders(pair_id=pair_id, strategy_id=self.STRATEGY_ID):
            return False
        for side in (OrderSide.YES, OrderSide.NO):
            pos = self.portfolio.positions.get((Venue.KALSHI, pair_id, side))
            if pos is not None and pos.open_contracts > 0:
                return False
        return True

    def _extract_leg_probs(self, payload: Dict[str, Any]) -> List[float]:
        raw_probs = payload.get("leg_probs")
        out: List[float] = []
        if isinstance(raw_probs, (list, tuple)):
            for p in raw_probs:
                if p is None or isinstance(p, bool):
                    continue
                try:
                    pf = float(p)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(pf):
                    if pf > 1.0:
                        pf /= 100.0
                    out.append(max(0.01, min(0.99, pf)))
            return out
        legs = payload.get("legs")
        if isinstance(legs, (list, tuple)):
            for leg in legs:
                if not isinstance(leg, dict):
                    continue
                raw_p = leg.get("yes_prob", leg.get("prob"))
                if raw_p is None or isinstance(raw_p, bool):
                    continue
                try:
                    pf = float(raw_p)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(pf):
                    if pf > 1.0:
                        pf /= 100.0
                    if str(leg.get("side") or "yes").strip().lower() == "no":
                        pf = 1.0 - pf
                    out.append(max(0.01, min(0.99, pf)))
        return out

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TradePrintEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return

        sm: Optional[SingleMarketState] = None
        if isinstance(state, SingleMarketState):
            sm = state
        elif isinstance(state, EventSlateState):
            pid = str(getattr(event, "pair_id", "") or "")
            sm = state.legs.get(pid)
        if sm is None or sm.instrument.venue != Venue.KALSHI:
            return

        pair_id = sm.instrument.market_id
        now_ns = int(event.recv_ns)
        entry = self._gate_states.setdefault(pair_id, {"state": "IDLE"})

        if isinstance(event, ResolutionEvent):
            entry["state"] = "IDLE"
            for o in list(self.broker.active_orders(pair_id=pair_id, strategy_id=self.STRATEGY_ID)):
                self.broker.cancel_order(o.order_id, now_ns, reason="MARKET_RESOLVED")
            return

        if sm.resolution is not None:
            entry["state"] = "IDLE"
            return

        tel: Optional[TelemetryEvent] = (
            event
            if isinstance(event, TelemetryEvent) and event.source == "MVE_RFQ_QUOTE"
            else sm.latest_telemetry.get("MVE_RFQ_QUOTE")
        )
        payload = tel.payload if tel is not None else {}

        is_sports = bool(payload.get("is_sports")) or is_sports_mve_market(
            category=sm.instrument.category,
            series_ticker=sm.instrument.series_ticker,
            collection_ticker=str(payload.get("collection_ticker") or ""),
            event_ticker=sm.instrument.event_ticker,
            title=sm.instrument.title,
            legs=payload.get("legs") or (),
        )
        if is_sports and self.michigan_resident:
            if entry.get("state") == "PENDING_CONFIRM":
                entry["state"] = "IDLE"
                self.rfqs_aborted_stale += 1
            self.mi_sports_blocked += 1
            return

        # Post-confirm latch: NO-OP until flat + rearm_cooldown_ns
        if entry.get("state") == "CONFIRMED":
            confirmed_since = int(entry.get("confirmed_since_ns", 0))
            if self._is_position_flat(pair_id) and (now_ns - confirmed_since >= self.rearm_cooldown_ns):
                entry["state"] = "IDLE"
            else:
                return

        leg_probs = self._extract_leg_probs(payload)
        if not (2 <= len(leg_probs) <= 6):
            if entry.get("state") == "PENDING_CONFIRM":
                entry["state"] = "IDLE"
                self.rfqs_aborted_stale += 1
            return

        if not sm.book.synced:
            if entry.get("state") == "PENDING_CONFIRM":
                entry["state"] = "IDLE"
                self.rfqs_aborted_stale += 1
            return

        best_bid = sm.book.best_yes_bid
        best_ask = sm.book.best_yes_ask
        if best_bid is not None and best_ask is not None and float(best_bid[0]) >= float(best_ask[0]):
            if entry.get("state") == "PENDING_CONFIRM":
                entry["state"] = "IDLE"
                self.rfqs_aborted_stale += 1
            return

        rho = max(0.0, min(0.95, _finite(payload.get("rho"), 0.60)))
        combo_maker = bool(payload.get("is_combo_maker", self.is_combo_maker))
        qty = max(1, int(_finite(payload.get("contracts"), float(self.base_contracts))))
        fee_coeff = 0.035 if combo_maker else 0.07

        if len(leg_probs) == 2:
            ref_ask = float(best_ask[0]) if best_ask is not None else 50.0
            mve_eval = KalshiNetNewStrategiesEngine.evaluate_s_new_3_nonsports_mve_rfq(
                p1=leg_probs[0],
                p2=leg_probs[1],
                rho=rho,
                mve_yes_ask_cents=max(0.1, min(99.0, ref_ask)),
                contracts=qty,
            )
            t5_prob = float(mve_eval["student_t5_copula_prob"])
        else:
            t5_prob = exact_equicorrelated_student_t5_copula_prob(leg_probs, rho)

        best_choice: Optional[Tuple[OrderSide, float, float]] = None

        # Candidate 1: BUY YES
        if best_ask is not None or best_bid is not None:
            if combo_maker:
                if best_bid is not None:
                    yes_px = float(best_bid[0])
                else:
                    yes_px = max(1.0, float(best_ask[0]) - 1.0)
                if best_ask is not None and yes_px >= float(best_ask[0]):
                    yes_px = max(1.0, float(best_ask[0]) - 1.0)
            else:
                yes_px = float(best_ask[0]) if best_ask is not None else 99.0
            if 0.1 <= yes_px <= 99.9 and (best_ask is None or not combo_maker or yes_px < float(best_ask[0])):
                fee_c = (
                    KalshiExactFeeCalculator.fee_usd(
                        max(0.0001, min(0.9999, yes_px / 100.0)), qty, coeff=fee_coeff
                    )
                    * 100.0
                ) / float(qty)
                yes_edge = (t5_prob * 100.0) - yes_px - fee_c
                best_choice = (OrderSide.YES, round(yes_px, 2), yes_edge)

        # Candidate 2: BUY NO
        if best_bid is not None or best_ask is not None:
            no_ask_c = (100.0 - float(best_bid[0])) if best_bid is not None else 99.0
            no_bid_c = (100.0 - float(best_ask[0])) if best_ask is not None else max(1.0, no_ask_c - 1.0)
            if combo_maker:
                no_px = no_bid_c
                if best_bid is not None and no_px >= no_ask_c:
                    no_px = max(1.0, no_ask_c - 1.0)
            else:
                no_px = no_ask_c
            if 0.1 <= no_px <= 99.9 and (best_bid is None or not combo_maker or no_px < no_ask_c):
                fee_c = (
                    KalshiExactFeeCalculator.fee_usd(
                        max(0.0001, min(0.9999, no_px / 100.0)), qty, coeff=fee_coeff
                    )
                    * 100.0
                ) / float(qty)
                no_edge = ((1.0 - t5_prob) * 100.0) - no_px - fee_c
                if best_choice is None or no_edge > best_choice[2]:
                    best_choice = (OrderSide.NO, round(no_px, 2), no_edge)

        cur_state = entry.get("state", "IDLE")
        if best_choice is None or best_choice[2] < self.min_edge_cents:
            if cur_state == "PENDING_CONFIRM":
                entry["state"] = "IDLE"
                self.rfqs_aborted_stale += 1
            return

        chosen_side, target_px, net_edge_c = best_choice

        if cur_state == "IDLE":
            active_rfqs = sum(
                1 for g in self._gate_states.values() if g.get("state") in ("PENDING_CONFIRM", "CONFIRMED")
            )
            if active_rfqs >= self.max_active_rfqs:
                return
            entry.update(
                {
                    "state": "PENDING_CONFIRM",
                    "pending_since_ns": now_ns,
                    "side": chosen_side,
                    "target_price_cents": target_px,
                    "contracts": qty,
                    "expected_edge_cents": net_edge_c,
                    "is_combo_maker": combo_maker,
                    "model_prob": t5_prob,
                }
            )
            self.rfqs_staged += 1
            return

        if cur_state == "PENDING_CONFIRM":
            pending_since = int(entry.get("pending_since_ns", now_ns))
            if now_ns - pending_since < self.confirm_delay_ns:
                entry["side"] = chosen_side
                entry["target_price_cents"] = target_px
                entry["expected_edge_cents"] = net_edge_c
                entry["model_prob"] = t5_prob
                self.rfqs_waiting_confirm += 1
                return

            # >= confirm_delay_ns with valid edge and clean MI gate -> CONFIRM & SUBMIT ONCE
            ts_ms = int(
                getattr(
                    event,
                    "published_ts_ms",
                    getattr(event, "exchange_ts_ms", now_ns // 1_000_000),
                )
            )
            mid_p = max(0.001, min(0.999, (sm.book.mid_yes_cents or 50.0) / 100.0))
            self.portfolio.store.log_pod_forecast(pair_id, self.STRATEGY_ID, t5_prob, mid_p, ts_ms)

            self.broker.submit_order(
                OrderIntent(
                    client_order_id=_new_client_oid("AL08S3"),
                    strategy_id=self.STRATEGY_ID,
                    pair_id=pair_id,
                    kalshi_ticker=sm.instrument.kalshi_ticker,
                    venue=sm.instrument.venue,
                    action=OrderAction.BUY,
                    side=chosen_side,
                    limit_price_cents=target_px,
                    contracts=qty,
                    tif=TimeInForce.GTC if combo_maker else TimeInForce.IOC,
                    post_only=bool(combo_maker),
                    submitted_recv_ns=now_ns,
                    rationale=f"S-NEW-3 3s-confirmed MVE RFQ ({chosen_side.value} @ {target_px:.1f}c, edge={net_edge_c:.2f}c)",
                ),
                now_ns=now_ns,
            )
            entry["state"] = "CONFIRMED"
            entry["confirmed_since_ns"] = now_ns
            self.rfqs_confirmed_submitted += 1


# ══════════════════════════════════════════════════════════════════════════════
# POD S-NEW-6: CROSS-EVENT RANGE VS ABOVE-K 3-LEG PARITY ARB
# ══════════════════════════════════════════════════════════════════════════════


class SNew6RangeParityPod:
    """
    Cross-event 3-leg parity pod matching Range (`strike_type == "between"`, `[K1, K2]`)
    against Above-K (`strike_type == "greater"`, `K1`, `K2`) contracts across distinct
    `event_ticker`s via `(canonical_underlying_key, settlement_horizon)`, walking VWAP
    depth with exact centicent Kalshi taker fees and submitting 3 atomic `IOC` legs.
    """

    STRATEGY_ID = "AL08_S_NEW_6_RANGE_PARITY"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        *,
        min_arb_edge_cents: float = 0.5,
        max_clip_contracts: int = 25,
        cooldown_ns: int = 5_000_000_000,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.min_arb_edge_cents = float(min_arb_edge_cents)
        self.max_clip_contracts = int(max_clip_contracts)
        self.cooldown_ns = int(cooldown_ns)

        self._markets_by_id: Dict[str, SingleMarketState] = {}
        self._markets_by_underlying: Dict[str, Dict[str, SingleMarketState]] = {}
        self._last_fire_ns: Dict[str, int] = {}
        self.parity_arbs_submitted: int = 0
        self.orders_submitted: int = 0

    def _register_market_state(self, sm: SingleMarketState) -> None:
        if sm.instrument.venue != Venue.KALSHI:
            return
        mid = sm.instrument.market_id
        self._markets_by_id[mid] = sm
        u_key = canonical_underlying_key(
            sm.instrument.series_ticker,
            sm.instrument.event_ticker,
            sm.instrument.title,
        )
        if u_key:
            self._markets_by_underlying.setdefault(u_key, {})[mid] = sm

    @staticmethod
    def _horizons_compatible(a: MarketInstrument, b: MarketInstrument) -> bool:
        tok_a = extract_settlement_horizon_token(a.event_ticker)
        tok_b = extract_settlement_horizon_token(b.event_ticker)
        return horizons_match(a.close_ts_ms, tok_a, b.close_ts_ms, tok_b)

    def _evaluate_triple(
        self,
        range_m: SingleMarketState,
        gt_k1_m: SingleMarketState,
        gt_k2_m: SingleMarketState,
        now_ns: int,
        exchange_ts_ms: int,
    ) -> bool:
        if any(m.resolution is not None or not m.book.synced for m in (range_m, gt_k1_m, gt_k2_m)):
            return False

        u_key = canonical_underlying_key(
            range_m.instrument.series_ticker,
            range_m.instrument.event_ticker,
            range_m.instrument.title,
        )
        cluster_key = f"{u_key}:{range_m.instrument.market_id}:{gt_k1_m.instrument.market_id}:{gt_k2_m.instrument.market_id}"
        prev_ns = self._last_fire_ns.get(cluster_key, -10**18)
        if now_ns - prev_ns < self.cooldown_ns:
            return False

        if any(
            self.broker.active_orders(pair_id=m.instrument.market_id, strategy_id=self.STRATEGY_ID)
            for m in (range_m, gt_k1_m, gt_k2_m)
        ):
            return False

        best_plan: Optional[Tuple[str, float, int, List[Tuple[SingleMarketState, OrderSide, float]]]] = None

        # Arb A: Buy YES Range + Buy YES (>K2) + Buy NO (>K1) => pays $1.00
        r_ya = range_m.book.top_yes_asks(1)
        k2_ya = gt_k2_m.book.top_yes_asks(1)
        k1_na = gt_k1_m.book.top_no_asks(1)
        if r_ya and k2_ya and k1_na:
            qty_a = min(
                self.max_clip_contracts,
                int(math.floor(r_ya[0][1] + 1e-9)),
                int(math.floor(k2_ya[0][1] + 1e-9)),
                int(math.floor(k1_na[0][1] + 1e-9)),
            )
            if qty_a >= 1:
                vw_r = range_m.book.walk_vwap(OrderSide.YES, qty_a)
                vw_2 = gt_k2_m.book.walk_vwap(OrderSide.YES, qty_a)
                vw_1 = gt_k1_m.book.walk_vwap(OrderSide.NO, qty_a)
                if (
                    vw_r is not None and not vw_r.exhausted_depth
                    and vw_2 is not None and not vw_2.exhausted_depth
                    and vw_1 is not None and not vw_1.exhausted_depth
                ):
                    fee_usd = (
                        FeeEngine.taker_fee_usd(Venue.KALSHI, vw_r.vwap_cents, qty_a, range_m.instrument.as_matched_pair())
                        + FeeEngine.taker_fee_usd(Venue.KALSHI, vw_2.vwap_cents, qty_a, gt_k2_m.instrument.as_matched_pair())
                        + FeeEngine.taker_fee_usd(Venue.KALSHI, vw_1.vwap_cents, qty_a, gt_k1_m.instrument.as_matched_pair())
                    )
                    fee_c_per_ct = (fee_usd * 100.0) / float(qty_a)
                    edge_a = 100.0 - (vw_r.vwap_cents + vw_2.vwap_cents + vw_1.vwap_cents) - fee_c_per_ct
                    if edge_a >= self.min_arb_edge_cents:
                        best_plan = (
                            "ARB_A_LOWER_BOUND",
                            edge_a,
                            qty_a,
                            [
                                (range_m, OrderSide.YES, float(r_ya[0][0])),
                                (gt_k2_m, OrderSide.YES, float(k2_ya[0][0])),
                                (gt_k1_m, OrderSide.NO, float(k1_na[0][0])),
                            ],
                        )

        # Arb B: Buy NO Range + Buy NO (>K2) + Buy YES (>K1) => pays $2.00
        r_na = range_m.book.top_no_asks(1)
        k2_na = gt_k2_m.book.top_no_asks(1)
        k1_ya = gt_k1_m.book.top_yes_asks(1)
        if r_na and k2_na and k1_ya:
            qty_b = min(
                self.max_clip_contracts,
                int(math.floor(r_na[0][1] + 1e-9)),
                int(math.floor(k2_na[0][1] + 1e-9)),
                int(math.floor(k1_ya[0][1] + 1e-9)),
            )
            if qty_b >= 1:
                vw_r_n = range_m.book.walk_vwap(OrderSide.NO, qty_b)
                vw_2_n = gt_k2_m.book.walk_vwap(OrderSide.NO, qty_b)
                vw_1_y = gt_k1_m.book.walk_vwap(OrderSide.YES, qty_b)
                if (
                    vw_r_n is not None and not vw_r_n.exhausted_depth
                    and vw_2_n is not None and not vw_2_n.exhausted_depth
                    and vw_1_y is not None and not vw_1_y.exhausted_depth
                ):
                    fee_usd = (
                        FeeEngine.taker_fee_usd(Venue.KALSHI, vw_r_n.vwap_cents, qty_b, range_m.instrument.as_matched_pair())
                        + FeeEngine.taker_fee_usd(Venue.KALSHI, vw_2_n.vwap_cents, qty_b, gt_k2_m.instrument.as_matched_pair())
                        + FeeEngine.taker_fee_usd(Venue.KALSHI, vw_1_y.vwap_cents, qty_b, gt_k1_m.instrument.as_matched_pair())
                    )
                    fee_c_per_ct = (fee_usd * 100.0) / float(qty_b)
                    edge_b = 200.0 - (vw_r_n.vwap_cents + vw_2_n.vwap_cents + vw_1_y.vwap_cents) - fee_c_per_ct
                    if edge_b >= self.min_arb_edge_cents and (best_plan is None or edge_b > best_plan[1]):
                        best_plan = (
                            "ARB_B_REVERSE_PARITY",
                            edge_b,
                            qty_b,
                            [
                                (range_m, OrderSide.NO, float(r_na[0][0])),
                                (gt_k2_m, OrderSide.NO, float(k2_na[0][0])),
                                (gt_k1_m, OrderSide.YES, float(k1_ya[0][0])),
                            ],
                        )

        if best_plan is None:
            return False

        arb_type, edge_c, qty, legs = best_plan
        est_cash_needed = sum(px / 100.0 for _, _, px in legs) * float(qty)
        if est_cash_needed > self.portfolio.available_cash_usd:
            max_affordable = int(self.portfolio.available_cash_usd // max(0.01, sum(px / 100.0 for _, _, px in legs)))
            if max_affordable < 1:
                return False
            qty = min(qty, max_affordable)
        qty = _clip_qty_to_broker_limits(
            qty,
            [px for _, _, px in legs],
            self.broker,
            self.portfolio,
            shared_slate=False,
        )
        if qty < 1:
            return False

        mid_p = max(0.001, min(0.999, (range_m.book.mid_yes_cents or 50.0) / 100.0))
        self.portfolio.store.log_pod_forecast(
            range_m.instrument.market_id,
            self.STRATEGY_ID,
            mid_p,
            mid_p,
            int(exchange_ts_ms),
        )

        for m, side, limit_c in legs:
            self.broker.submit_order(
                OrderIntent(
                    client_order_id=_new_client_oid("AL08S6"),
                    strategy_id=self.STRATEGY_ID,
                    pair_id=m.instrument.market_id,
                    kalshi_ticker=m.instrument.kalshi_ticker,
                    venue=m.instrument.venue,
                    action=OrderAction.BUY,
                    side=side,
                    limit_price_cents=round(max(0.1, min(99.9, limit_c)), 2),
                    contracts=qty,
                    tif=TimeInForce.IOC,
                    post_only=False,
                    slate_id=m.instrument.slate_id,
                    submitted_recv_ns=now_ns,
                    rationale=f"S-NEW-6 {arb_type} ({u_key}, edge={edge_c:.2f}c)",
                ),
                now_ns=now_ns,
            )

        self._last_fire_ns[cluster_key] = now_ns
        self.parity_arbs_submitted += 1
        self.orders_submitted += 3
        return True

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TradePrintEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return

        updated_markets: List[SingleMarketState] = []
        if isinstance(state, SingleMarketState):
            self._register_market_state(state)
            updated_markets.append(state)
        elif isinstance(state, EventSlateState):
            for lg in state.legs.values():
                self._register_market_state(lg)
            ev_pid = str(getattr(event, "pair_id", "") or "")
            if ev_pid in state.legs:
                updated_markets.append(state.legs[ev_pid])
            else:
                updated_markets.extend(state.legs.values())
        else:
            return

        if isinstance(event, ResolutionEvent) or not isinstance(event, (L2SnapshotEvent, L2DeltaEvent)):
            return

        now_ns = int(event.recv_ns)
        exch_ms = int(event.exchange_ts_ms)

        for um in updated_markets:
            if um.instrument.venue != Venue.KALSHI or um.resolution is not None or not um.book.synced:
                continue
            st_type = str(um.instrument.strike_type or "").strip().lower()
            if st_type not in ("between", "greater") or um.instrument.strike_floor is None:
                continue

            u_key = canonical_underlying_key(
                um.instrument.series_ticker,
                um.instrument.event_ticker,
                um.instrument.title,
            )
            if not u_key:
                continue
            cluster_map = self._markets_by_underlying.get(u_key, {})
            candidates = [
                m
                for m in cluster_map.values()
                if m.resolution is None
                and m.book.synced
                and self._horizons_compatible(um.instrument, m.instrument)
            ]
            between_mkts = [
                m
                for m in candidates
                if str(m.instrument.strike_type or "").lower() == "between"
                and m.instrument.strike_floor is not None
                and m.instrument.strike_cap is not None
                and float(m.instrument.strike_floor) < float(m.instrument.strike_cap)
            ]
            greater_mkts = [
                m
                for m in candidates
                if str(m.instrument.strike_type or "").lower() == "greater"
                and m.instrument.strike_floor is not None
            ]
            for rng in between_mkts:
                k1 = float(rng.instrument.strike_floor)  # type: ignore[arg-type]
                k2 = float(rng.instrument.strike_cap)  # type: ignore[arg-type]
                k1_list = [
                    g for g in greater_mkts
                    if g.instrument.market_id != rng.instrument.market_id
                    and abs(float(g.instrument.strike_floor) - k1) <= 1e-6  # type: ignore[arg-type]
                ]
                k2_list = [
                    g for g in greater_mkts
                    if g.instrument.market_id != rng.instrument.market_id
                    and abs(float(g.instrument.strike_floor) - k2) <= 1e-6  # type: ignore[arg-type]
                ]
                for g1 in k1_list:
                    for g2 in k2_list:
                        if g1.instrument.market_id == g2.instrument.market_id:
                            continue
                        if not self._horizons_compatible(g1.instrument, g2.instrument):
                            continue
                        self._evaluate_triple(rng, g1, g2, now_ns, exch_ms)


# ══════════════════════════════════════════════════════════════════════════════
# SUITE ORCHESTRATOR, LIVE SCANNER SNAPSHOT & REPLAY SESSION
# ══════════════════════════════════════════════════════════════════════════════


class Al08PodSuite:
    """Attaches all 4 AL-08 pods (`S-NEW-1/2/3/6`) to `UnifiedEventBus` via `BrokerPort`."""

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        *,
        confirm_delay_ns: int = 3_000_000_000,
        michigan_resident: bool = True,
    ) -> None:
        self.s_new_1 = SNew1CollateralReturnPod(broker, portfolio)
        self.s_new_2 = SNew2SubpennyTailPod(broker, portfolio)
        self.s_new_3 = SNew3NonSportsMveRfqPod(
            broker,
            portfolio,
            confirm_delay_ns=confirm_delay_ns,
            michigan_resident=michigan_resident,
        )
        self.s_new_6 = SNew6RangeParityPod(broker, portfolio)

    def attach_to_bus(self, bus: UnifiedEventBus) -> None:
        bus.subscribe_universal(self.on_event)

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        self.s_new_1.on_event(event, state)
        self.s_new_2.on_event(event, state)
        self.s_new_3.on_event(event, state)
        self.s_new_6.on_event(event, state)

    def metrics_snapshot(self) -> Dict[str, Any]:
        total_orders = (
            self.s_new_1.orders_submitted
            + self.s_new_2.quotes_submitted
            + self.s_new_3.rfqs_confirmed_submitted
            + self.s_new_6.orders_submitted
        )
        return {
            "s_new_1_baskets_submitted": self.s_new_1.baskets_submitted,
            "s_new_2_tail_quotes": self.s_new_2.quotes_submitted,
            "s_new_2_subpenny_skips": self.s_new_2.subpenny_tick_ineligible_skips,
            "s_new_3_rfqs_staged": self.s_new_3.rfqs_staged,
            "s_new_3_rfqs_aborted": self.s_new_3.rfqs_aborted_stale,
            "s_new_3_rfqs_confirmed": self.s_new_3.rfqs_confirmed_submitted,
            "s_new_3_mi_blocked": self.s_new_3.mi_sports_blocked,
            "s_new_6_parity_arbs": self.s_new_6.parity_arbs_submitted,
            "total_orders_submitted": total_orders,
            "pending_rfq_gates": self.s_new_3.pending_rfq_gates,
        }


def _extract_bus_kalshi_payloads(
    bus: UnifiedEventBus,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Converts synced Kalshi markets/slates on `UnifiedEventBus` into scanner payloads."""
    raw_markets: List[Dict[str, Any]] = []
    raw_events: List[Dict[str, Any]] = []
    raw_mves: List[Dict[str, Any]] = []
    seen_tickers: Set[str] = set()
    seen_events: Set[str] = set()

    def _collect_single(sm: SingleMarketState, *, mut_ex: bool, ev_override: str = "") -> None:
        if sm.instrument.venue != Venue.KALSHI or not sm.book.synced or sm.resolution is not None:
            return
        tkr = sm.instrument.kalshi_ticker or sm.instrument.market_id
        if not tkr or tkr in seen_tickers:
            return
        seen_tickers.add(tkr)
        yb = sm.book.best_yes_bid
        ya = sm.book.best_yes_ask
        yb_c = float(yb[0]) if yb is not None else 0.0
        ya_c = float(ya[0]) if ya is not None else 100.0
        ev_tkr = sm.instrument.event_ticker or ev_override or sm.instrument.slate_id or ""
        ser_tkr = sm.instrument.series_ticker or (tkr.split("-", 1)[0] if "-" in tkr else "")
        m_dict: Dict[str, Any] = {
            "ticker": tkr,
            "event_ticker": ev_tkr,
            "series_ticker": ser_tkr,
            "category": sm.instrument.category,
            "title": sm.instrument.title,
            "yes_bid_dollars": f"{yb_c / 100.0:.4f}",
            "yes_ask_dollars": f"{ya_c / 100.0:.4f}",
            "mutually_exclusive": mut_ex and sm.instrument.mutually_exclusive_slate,
            "strike_type": sm.instrument.strike_type,
            "floor_strike": sm.instrument.strike_floor,
            "cap_strike": sm.instrument.strike_cap,
            "tick_size_cents": sm.instrument.tick_size_cents,
            "is_tapered_deci_cent": sm.instrument.tick_size_cents <= 0.1 + 1e-9,
            "close_ts_ms": sm.instrument.close_ts_ms,
        }
        tel = sm.latest_telemetry.get("MVE_RFQ_QUOTE")
        if tel is not None:
            col = str(tel.payload.get("collection_ticker") or f"COLL-{tkr}").upper()
            legs = tel.payload.get("legs") or [
                {"yes_prob": p, "side": "yes"} for p in (tel.payload.get("leg_probs") or [])
            ]
            m_dict["mve_collection_ticker"] = col
            m_dict["mve_selected_legs"] = legs
            raw_mves.append(
                {
                    "collection_ticker": col,
                    "event_ticker": ev_tkr,
                    "series_ticker": ser_tkr,
                    "category": sm.instrument.category,
                    "title": sm.instrument.title,
                    "is_sports": bool(tel.payload.get("is_sports", False)),
                    "legs": legs,
                    "markets": [m_dict],
                }
            )
        raw_markets.append(m_dict)
        if ev_tkr and ev_tkr not in seen_events:
            seen_events.add(ev_tkr)
            raw_events.append(
                {
                    "event_ticker": ev_tkr,
                    "series_ticker": ser_tkr,
                    "category": sm.instrument.category,
                    "title": sm.instrument.title,
                    "mutually_exclusive": mut_ex,
                }
            )

    blocked_slate_legs: Set[str] = set()
    for slate in bus.slates.values():
        if any(leg.resolution is not None for leg in slate.legs.values()):
            blocked_slate_legs.update(slate.legs.keys())
            continue
        for leg in slate.legs.values():
            _collect_single(leg, mut_ex=slate.mutually_exclusive, ev_override=slate.slate_id)
    for sm in bus.single_markets.values():
        if sm.instrument.market_id in blocked_slate_legs:
            continue
        mapped_slate = bus._leg_to_slate.get(sm.instrument.market_id)
        if mapped_slate is not None and any(leg.resolution is not None for leg in mapped_slate.legs.values()):
            continue
        _collect_single(sm, mut_ex=sm.instrument.mutually_exclusive_slate)

    return raw_markets, raw_events, raw_mves


def _build_default_al08_benchmark_payloads() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Deterministic benchmark Kalshi payloads showcasing S-NEW-1, S-NEW-2, S-NEW-3, and S-NEW-6."""
    events_payload = {
        "events": [
            {
                "event_ticker": "KXFEDDEC-26NOV29",
                "series_ticker": "KXFEDDEC",
                "title": "FOMC Decision Basket",
                "category": "MACRO",
                "mutually_exclusive": True,
            },
            {
                "event_ticker": "KXBTC-26NOV29",
                "series_ticker": "KXBTC",
                "title": "Bitcoin Range Nov 29",
                "category": "CRYPTO",
                "mutually_exclusive": True,
                "strike_date": "2026-11-29T22:00:00Z",
            },
            {
                "event_ticker": "KXBTCD-26NOV29",
                "series_ticker": "KXBTCD",
                "title": "Bitcoin Above-K Nov 29",
                "category": "CRYPTO",
                "mutually_exclusive": False,
                "strike_date": "2026-11-29T22:00:00Z",
            },
        ]
    }
    markets_payload = {
        "markets": [
            {
                "ticker": "KXFEDDEC-26NOV29-HOLD",
                "event_ticker": "KXFEDDEC-26NOV29",
                "series_ticker": "KXFEDDEC",
                "title": "Fed Hold",
                "yes_bid_dollars": "0.2800",
                "yes_ask_dollars": "0.3000",
            },
            {
                "ticker": "KXFEDDEC-26NOV29-CUT25",
                "event_ticker": "KXFEDDEC-26NOV29",
                "series_ticker": "KXFEDDEC",
                "title": "Fed Cut 25bps",
                "yes_bid_dollars": "0.2300",
                "yes_ask_dollars": "0.2500",
            },
            {
                "ticker": "KXFEDDEC-26NOV29-CUT50",
                "event_ticker": "KXFEDDEC-26NOV29",
                "series_ticker": "KXFEDDEC",
                "title": "Fed Cut 50bps",
                "yes_bid_dollars": "0.1800",
                "yes_ask_dollars": "0.2000",
            },
            {
                "ticker": "KXTAIL-26NOV29-EXTREME",
                "event_ticker": "KXTAIL-26NOV29",
                "series_ticker": "KXTAIL",
                "category": "MACRO",
                "title": "Tapered Deci-Cent Tail Benchmark",
                "yes_bid_dollars": "0.0210",
                "yes_ask_dollars": "0.0290",
                "price_level_structure": "tapered_deci_cent",
                "price_ranges": [
                    {"start": "0.001", "end": "0.100", "step": "0.001"},
                    {"start": "0.100", "end": "0.900", "step": "0.010"},
                    {"start": "0.900", "end": "0.999", "step": "0.001"},
                ],
            },
            {
                "ticker": "KXBTC-26NOV29-B95000T96000",
                "event_ticker": "KXBTC-26NOV29",
                "series_ticker": "KXBTC",
                "title": "BTC between 95,000 and 96,000",
                "strike_type": "between",
                "floor_strike": 95000.0,
                "cap_strike": 96000.0,
                "yes_bid_dollars": "0.2600",
                "yes_ask_dollars": "0.2700",
            },
            {
                "ticker": "KXBTCD-26NOV29-A95000",
                "event_ticker": "KXBTCD-26NOV29",
                "series_ticker": "KXBTCD",
                "title": "BTC above 95,000",
                "strike_type": "greater",
                "floor_strike": 95000.0,
                "yes_bid_dollars": "0.6400",
                "yes_ask_dollars": "0.6600",
            },
            {
                "ticker": "KXBTCD-26NOV29-A96000",
                "event_ticker": "KXBTCD-26NOV29",
                "series_ticker": "KXBTCD",
                "title": "BTC above 96,000",
                "strike_type": "greater",
                "floor_strike": 96000.0,
                "yes_bid_dollars": "0.2800",
                "yes_ask_dollars": "0.3000",
            },
        ]
    }
    mve_payload = {
        "events": [
            {
                "collection_ticker": "KXMVE-MACRO-CPIFED",
                "event_ticker": "KXMVE-MACRO-26NOV29",
                "series_ticker": "KXMVEMACRO",
                "category": "MACRO",
                "title": "CPI > 3.0% AND Fed Hold MVE",
                "legs": [
                    {"event_ticker": "KXCPI-26NOV", "side": "yes", "yes_prob": 0.55},
                    {"event_ticker": "KXFED-26NOV", "side": "yes", "yes_prob": 0.60},
                ],
                "markets": [
                    {
                        "ticker": "KXMVE-MACRO-26NOV29-C1",
                        "event_ticker": "KXMVE-MACRO-26NOV29",
                        "series_ticker": "KXMVEMACRO",
                        "yes_bid_dollars": "0.3800",
                        "yes_ask_dollars": "0.4100",
                    }
                ],
            },
            {
                "collection_ticker": "KXMVESPORTS-NFL-COLL",
                "event_ticker": "KXMVESPORTS-26NOV29",
                "series_ticker": "KXNFL",
                "category": "SPORTS",
                "title": "NFL Parlay MVE (MI Geofenced)",
                "legs": [
                    {"event_ticker": "KXNFL-DET", "side": "yes", "yes_prob": 0.60},
                    {"event_ticker": "KXNFL-TOT", "side": "yes", "yes_prob": 0.55},
                ],
                "markets": [
                    {
                        "ticker": "KXMVESPORTS-26NOV29-DET",
                        "event_ticker": "KXMVESPORTS-26NOV29",
                        "series_ticker": "KXNFL",
                        "yes_bid_dollars": "0.3200",
                        "yes_ask_dollars": "0.3500",
                    }
                ],
            },
        ]
    }
    return markets_payload, events_payload, mve_payload


def run_al08_replay_session(bankroll_usd: float = 2_500.0) -> Dict[str, Any]:
    """
    Deterministic offline `UnifiedEventBus -> Al08PodSuite -> RiskGuardian -> SimulatedBroker`
    replay exercising `S-NEW-1`, `S-NEW-2`, `S-NEW-3` (`3s` confirm + MI sports block),
    and cross-event `S-NEW-6` 3-leg parity.
    """
    safe_bankroll = max(100.0, _finite(bankroll_usd, 2_500.0))
    bus = UnifiedEventBus()
    store = LedgerStore(Path(":memory:"))
    try:
        portfolio = PortfolioLedger(store, initial_cash_usd=safe_bankroll)
        broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
        broker.attach_to_bus()
        limits = RiskLimits.for_bankroll(safe_bankroll)
        guardian = RiskGuardian(broker, bus, portfolio, limits=limits)
        guardian.attach_to_bus()
        suite = Al08PodSuite(guardian, portfolio, confirm_delay_ns=3_000_000_000, michigan_resident=True)
        suite.attach_to_bus(bus)

        # 1. S-NEW-1 3-leg mutually exclusive slate
        slate_id = "KXFEDDEC-26NOV29"
        slate = EventSlateState(slate_id=slate_id, title="Fed Decision Basket", category="MACRO", mutually_exclusive=True)
        s1_specs = [
            ("KXFEDDEC-26NOV29-HOLD", 28.0, 30.0),
            ("KXFEDDEC-26NOV29-CUT25", 23.0, 25.0),
            ("KXFEDDEC-26NOV29-CUT50", 18.0, 20.0),
        ]
        for tkr, _yb, _ya in s1_specs:
            inst = MarketInstrument(
                market_id=tkr,
                kalshi_ticker=tkr,
                title=tkr,
                category="MACRO",
                slate_id=slate_id,
                event_ticker=slate_id,
                series_ticker="KXFEDDEC",
                mutually_exclusive_slate=True,
            )
            slate.add_leg(inst)
            portfolio.register_fee_pair(inst.as_matched_pair())
        bus.register_slate(slate)

        # 2. S-NEW-2 tapered_deci_cent 0.1c market
        s2_inst = MarketInstrument(
            market_id="KXTAIL-26NOV29-EXTREME",
            kalshi_ticker="KXTAIL-26NOV29-EXTREME",
            title="Subpenny Tail",
            category="MACRO",
            tick_size_cents=0.1,
            event_ticker="KXTAIL-26NOV29",
            series_ticker="KXTAIL",
            mutually_exclusive_slate=False,
        )
        bus.register_market(SingleMarketState(s2_inst))
        portfolio.register_fee_pair(s2_inst.as_matched_pair())

        # 3. S-NEW-3 Non-Sports MVE & MI-blocked Sports MVE
        s3_ns_inst = MarketInstrument(
            market_id="KXMVE-MACRO-26NOV29-C1",
            kalshi_ticker="KXMVE-MACRO-26NOV29-C1",
            title="Macro CPI+Fed MVE",
            category="MACRO",
            event_ticker="KXMVE-MACRO-26NOV29",
            series_ticker="KXMVEMACRO",
            mutually_exclusive_slate=False,
        )
        bus.register_market(SingleMarketState(s3_ns_inst))
        portfolio.register_fee_pair(s3_ns_inst.as_matched_pair())

        s3_sp_inst = MarketInstrument(
            market_id="KXMVESPORTS-26NOV29-DET",
            kalshi_ticker="KXMVESPORTS-26NOV29-DET",
            title="NFL Detroit MVE",
            category="SPORTS",
            event_ticker="KXMVESPORTS-26NOV29",
            series_ticker="KXNFL",
            mutually_exclusive_slate=False,
        )
        bus.register_market(SingleMarketState(s3_sp_inst))
        portfolio.register_fee_pair(s3_sp_inst.as_matched_pair())

        # 4. S-NEW-6 Cross-Event Range vs Above-K (distinct event_tickers!)
        close_ms = 1_795_989_600_000
        s6_specs = [
            ("KXBTC-26NOV29-B95000T96000", "KXBTC-26NOV29", "KXBTC", "between", 95000.0, 96000.0),
            ("KXBTCD-26NOV29-A95000", "KXBTCD-26NOV29", "KXBTCD", "greater", 95000.0, None),
            ("KXBTCD-26NOV29-A96000", "KXBTCD-26NOV29", "KXBTCD", "greater", 96000.0, None),
        ]
        for tkr, ev_t, ser_t, st_type, fl, cp in s6_specs:
            inst = MarketInstrument(
                market_id=tkr,
                kalshi_ticker=tkr,
                title=tkr,
                category="CRYPTO",
                strike_floor=fl,
                strike_cap=cp,
                strike_type=st_type,
                close_ts_ms=close_ms,
                event_ticker=ev_t,
                series_ticker=ser_t,
                mutually_exclusive_slate=False,
            )
            bus.register_market(SingleMarketState(inst))
            portfolio.register_fee_pair(inst.as_matched_pair())

        t0_ms = 1_795_900_000_000
        t0_ns = t0_ms * 1_000_000

        async def _drive() -> None:
            # S-NEW-1 snapshots
            for idx, (tkr, yb, ya) in enumerate(s1_specs):
                await bus.publish(
                    L2SnapshotEvent(
                        pair_id=tkr,
                        venue=Venue.KALSHI,
                        yes_bids=((yb, 200.0),),
                        yes_asks=((ya, 200.0),),
                        exchange_ts_ms=t0_ms + idx,
                        recv_ns=t0_ns + idx * 1_000_000,
                        seq=1,
                    )
                )

            # S-NEW-2 0.1c snapshot
            await bus.publish(
                L2SnapshotEvent(
                    pair_id="KXTAIL-26NOV29-EXTREME",
                    venue=Venue.KALSHI,
                    yes_bids=((2.0, 150.0),),
                    yes_asks=((3.0, 150.0),),
                    exchange_ts_ms=t0_ms + 10,
                    recv_ns=t0_ns + 10_000_000,
                    seq=1,
                )
            )

            # S-NEW-3 Sports MVE (blocked by MI geofence)
            await bus.publish(
                L2SnapshotEvent(
                    pair_id="KXMVESPORTS-26NOV29-DET",
                    venue=Venue.KALSHI,
                    yes_bids=((20.0, 100.0),),
                    yes_asks=((24.0, 100.0),),
                    exchange_ts_ms=t0_ms + 20,
                    recv_ns=t0_ns + 20_000_000,
                    seq=1,
                )
            )
            await bus.publish(
                TelemetryEvent(
                    pair_id="KXMVESPORTS-26NOV29-DET",
                    source="MVE_RFQ_QUOTE",
                    observed_ts_ms=t0_ms + 21,
                    published_ts_ms=t0_ms + 21,
                    recv_ns=t0_ns + 21_000_000,
                    payload={"is_sports": True, "leg_probs": [0.60, 0.55], "rho": 0.60},
                )
            )

            # S-NEW-3 Non-Sports MVE: stage @ t=0, wait @ t=1.5s, confirm @ t=3.1s, latch NO-OP @ t=3.2s
            await bus.publish(
                L2SnapshotEvent(
                    pair_id="KXMVE-MACRO-26NOV29-C1",
                    venue=Venue.KALSHI,
                    yes_bids=((38.0, 100.0),),
                    yes_asks=((41.0, 100.0),),
                    exchange_ts_ms=t0_ms + 100,
                    recv_ns=t0_ns + 100_000_000,
                    seq=1,
                )
            )
            await bus.publish(
                TelemetryEvent(
                    pair_id="KXMVE-MACRO-26NOV29-C1",
                    source="MVE_RFQ_QUOTE",
                    observed_ts_ms=t0_ms + 100,
                    published_ts_ms=t0_ms + 100,
                    recv_ns=t0_ns + 100_000_000,
                    payload={"is_sports": False, "leg_probs": [0.55, 0.60], "rho": 0.75, "is_combo_maker": True},
                )
            )
            await bus.publish(
                L2DeltaEvent(
                    pair_id="KXMVE-MACRO-26NOV29-C1",
                    venue=Venue.KALSHI,
                    side=BookSide.BID,
                    price_cents=38.0,
                    new_size=5.0,
                    is_absolute_size=False,
                    exchange_ts_ms=t0_ms + 1_600,
                    recv_ns=t0_ns + 1_600_000_000,
                    seq=2,
                )
            )
            await bus.publish(
                L2DeltaEvent(
                    pair_id="KXMVE-MACRO-26NOV29-C1",
                    venue=Venue.KALSHI,
                    side=BookSide.BID,
                    price_cents=38.0,
                    new_size=5.0,
                    is_absolute_size=False,
                    exchange_ts_ms=t0_ms + 3_200,
                    recv_ns=t0_ns + 3_200_000_000,
                    seq=3,
                )
            )
            await bus.publish(
                L2DeltaEvent(
                    pair_id="KXMVE-MACRO-26NOV29-C1",
                    venue=Venue.KALSHI,
                    side=BookSide.BID,
                    price_cents=38.0,
                    new_size=5.0,
                    is_absolute_size=False,
                    exchange_ts_ms=t0_ms + 3_300,
                    recv_ns=t0_ns + 3_300_000_000,
                    seq=4,
                )
            )

            # S-NEW-6 Cross-event 3-leg snapshots (Arb A: 27 + 30 + (100 - 64) = 93c < 100c!)
            s6_books = [
                ("KXBTC-26NOV29-B95000T96000", ((26.0, 50.0),), ((27.0, 50.0),)),
                ("KXBTCD-26NOV29-A95000", ((64.0, 50.0),), ((66.0, 50.0),)),
                ("KXBTCD-26NOV29-A96000", ((28.0, 50.0),), ((30.0, 50.0),)),
            ]
            for idx, (tkr, bids, asks) in enumerate(s6_books):
                await bus.publish(
                    L2SnapshotEvent(
                        pair_id=tkr,
                        venue=Venue.KALSHI,
                        yes_bids=bids,
                        yes_asks=asks,
                        exchange_ts_ms=t0_ms + 4_000 + idx,
                        recv_ns=t0_ns + 4_000_000_000 + idx * 1_000_000,
                        seq=1,
                    )
                )

        asyncio.run(_drive())

        try:
            portfolio.assert_double_entry_invariant()
            double_entry_ok = True
        except AssertionError:
            double_entry_ok = False

        live_scan = build_al08_live_scanner_snapshot(
            bus=bus, bankroll_usd=safe_bankroll, michigan_resident=True
        )
        return _to_json_safe(
            {
                "bankroll_usd": round(safe_bankroll, 2),
                "events_processed": bus.events_processed,
                "orders_submitted": len(portfolio.orders),
                "fills_count": len(store.list_fills()),
                "double_entry_ok": double_entry_ok,
                "metrics": suite.metrics_snapshot(),
                "al08_opportunities": live_scan,
            }
        )
    finally:
        store.close()


def build_al08_live_scanner_snapshot(
    bus: Optional[UnifiedEventBus] = None,
    bankroll_usd: float = 1_500.0,
    *,
    michigan_resident: bool = True,
) -> Dict[str, Any]:
    """
    Produces a JSON-safe AL-08 live scanner snapshot (`S-NEW-1`, `S-NEW-2`, `S-NEW-3`, `S-NEW-6`).
    When `bus` carries synced Kalshi slates/books, extracts live bus opportunities alongside
    deterministic benchmark scans; otherwise evaluates deterministic AL-08 benchmarks.
    """
    safe_w = max(50.0, _finite(bankroll_usd, 1_500.0))
    scanner = MarketAutoDiscoveryScanner()

    live_source = "offline_benchmark"
    has_kalshi_bus_markets = bus is not None and (
        any(
            leg.instrument.venue == Venue.KALSHI
            for sl in bus.slates.values()
            for leg in sl.legs.values()
        )
        or any(sm.instrument.venue == Venue.KALSHI for sm in bus.single_markets.values())
    )
    if has_kalshi_bus_markets and bus is not None:
        raw_m, raw_e, raw_mve = _extract_bus_kalshi_payloads(bus)
        live_res = scanner.scan_al08_opportunities(
            kalshi_markets_payload={"markets": raw_m},
            kalshi_events_payload={"events": raw_e},
            multivariate_events_payload={"events": raw_mve} if raw_mve else None,
            bankroll_usd=safe_w,
            michigan_resident=michigan_resident,
        )
        live_res["source"] = "live_event_bus"
        return _to_json_safe(live_res)

    m_pay, e_pay, mve_pay = _build_default_al08_benchmark_payloads()
    res = scanner.scan_al08_opportunities(
        kalshi_markets_payload=m_pay,
        kalshi_events_payload=e_pay,
        multivariate_events_payload=mve_pay,
        bankroll_usd=safe_w,
        michigan_resident=michigan_resident,
    )
    res["source"] = live_source
    return _to_json_safe(res)
