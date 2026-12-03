# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // MULTI-LAYER PRE-TRADE & INTRADAY GUARDIAN ·░▒▓ ║
# ║ ──── 2%/6% Caps · 3% Daily DD Kill Switch · Pin-Risk & 99c Recycle  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Multi-Layer Risk Firewall & Capital-Velocity Recycler (`Step 3.1`–`3.3`).

Decorates any `BrokerPort` (`SimulatedBroker` or `KalshiOrderManager`) so every
strategy pod automatically runs inside four concentric defense rings:
  1. **Pre-Trade Exposure & Fat-Finger Firewall**:
     - Single-market concentration cap: `<= 2.0%` of reference equity (`$200` on `$10k`).
     - Correlated-slate concentration cap: `<= 6.0%` across all brackets of an event slate.
     - Single-order fat-finger cap: `<= $250` notional outlay.
     - Risk-reducing exemption: Closing `SELL` orders against owned inventory (`<= free_owned`)
       are NEVER blocked by concentration caps so positions can always exit!
  2. **Intraday Circuit Breakers & Exchange Server-Side `order_groups`**:
     - `3.0%` daily mark-to-market + realized drawdown stop -> latches kill switch and
       calls `cancel_all()` (which invokes Kalshi's 1-call `PUT /order_groups/{id}/trigger`).
     - Sequence-gap watchdog (`bus.sequence_gaps`) -> halts trading & pulls quotes immediately.
     - Stale external telemetry circuit breaker (`> 15,000ms` oracle silence).
  3. **Terminal Gamma / Pin-Risk Quote Pull (`<= 120s` to Close)**:
     - Automatically cancels resting passive maker quotes on near-the-money (`35c..65c`)
       contracts inside the final `120` seconds before market close.
  4. **`99c` Pre-Settlement Capital-Velocity Recycler**:
     - Uses `BondCarryWipeoutAnalyzer` to stage zero-additional-collateral `SELL @ 99c`
       resting exits on deep ITM positions when multi-hour/day settlement lockup costs
       more annualized opportunity yield than a `1c` early-exit haircut.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence
import uuid

from .alpha_models import ForecastAndKellyEngine
from .bus import BookTopology, MarketEvent, UnifiedEventBus
from .maker_sim import BrokerPort
from .microstructure_toxicity import VpinEvaluation, VpinToxicityEngine
from .models import (
    FeeEngine,
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    OrderAction,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    TelemetryEvent,
    TimeInForce,
    Venue,
)
from .orderbook import EventSlateState, SingleMarketState
from .position_dynamics import BondCarryWipeoutAnalyzer
from .storage import PortfolioLedger


@dataclass(frozen=True)
class RiskLimits:
    """Institutional risk guardrails calibrated for small-team Kalshi deployment."""
    max_single_market_frac: float = 0.020        # 2.0% max exposure on one binary market
    max_correlated_slate_frac: float = 0.060     # 6.0% max exposure across one correlated slate
    max_daily_drawdown_frac: float = 0.030       # 3.0% intraday peak-to-trough equity stop
    max_single_order_usd: float = 250.0          # Hard per-order fat-finger notional cap
    kelly_fraction_kappa: float = 0.25           # Quarter-Kelly live sizing cap
    stale_telemetry_timeout_ms: int = 15_000     # >15s stale external sensor -> pull & block
    ntm_pin_pull_window_sec: float = 120.0       # Pull NTM [35c, 65c] maker quotes inside 120s
    order_group_contracts_limit_15s: int = 150   # Kalshi server-side 15s rolling fill limit
    auto_recycle_price_cents: float = 99.0       # Stage early-exit SELL @ 99c to free locked cash
    vpin_guard_enabled: bool = False             # Opt-in VPIN toxic-flow maker quote protection
    vpin_widen_cdf: float = 0.90                 # Empirical VPIN CDF triggering spread widening
    vpin_pull_cdf: float = 0.95                  # Empirical VPIN CDF triggering maker quote pull
    vpin_pull_raw: float = 0.70                  # Raw VPIN floor triggering maker quote pull
    quarantine_on_seq_gap: bool = True           # Isolate gapped market (vs global halt) on seq gap

    @classmethod
    def for_bankroll(cls, bankroll_usd: float, **overrides: object) -> "RiskLimits":
        """
        Calibrates concentration caps cleanly across micro-seed (`$100..$2,499`) and
        institutional (`>= $2,500`) pools so `$100` `C % 4 == 0` clips (`$4-$10`) and
        piggyback LIP wing quotes (`$12/side`) are not dead-locked at `$2.00` while
        `$2,500+` accounts retain strict `2.0%` market / `6.0%` slate ceilings.
        """
        w = max(25.0, float(bankroll_usd))
        mkt_frac = min(0.120, max(0.020, 12.0 / w)) if w < 2_500.0 else 0.020
        slate_frac = min(0.240, max(0.060, 24.0 / w)) if w < 2_500.0 else 0.060
        ord_cap = min(250.0, max(12.0, w * mkt_frac)) if w < 2_500.0 else 250.0
        params: Dict[str, object] = {
            "max_single_market_frac": round(mkt_frac, 6),
            "max_correlated_slate_frac": round(slate_frac, 6),
            "max_single_order_usd": round(ord_cap, 2),
        }
        params.update(overrides)
        return cls(**params)  # type: ignore[arg-type]


class RiskGuardian:
    """
    `BrokerPort` firewall decorator enforcing pre-trade caps, intraday kill switches,
    near-expiry pin-risk pulls, and `99c` pre-settlement collateral recycling.
    """

    def __init__(
        self,
        inner_broker: BrokerPort,
        bus: UnifiedEventBus,
        portfolio: PortfolioLedger,
        limits: Optional[RiskLimits] = None,
        order_group_id: Optional[str] = None,
        enforce_stale_telemetry: bool = False,
    ) -> None:
        self.inner = inner_broker
        self.bus = bus
        self.portfolio = portfolio
        self.limits = limits or RiskLimits()
        self.order_group_id = order_group_id
        self.enforce_stale_telemetry = enforce_stale_telemetry

        self.session_high_water_equity_usd: float = portfolio.initial_cash_usd
        self.kill_switch_latched: bool = False
        self.kill_switch_reason: str = ""
        self._acknowledged_seq_gaps: int = 0

        # Audit counters for UI Risk Desk & tests
        self.reject_counts: Dict[str, int] = {}
        self.pin_risk_pulls: int = 0
        self.recycle_orders_staged: int = 0
        self._vpin_states: Dict[str, VpinEvaluation] = {}
        self.vpin_pulls: int = 0
        self._vpin_pending_cancel_order_ids: set[str] = set()
        self.quarantined_markets: set[str] = set()
        self._last_mtm_check_ns: int = -1_000_000_000
        self._last_mtm_cash_sig: Tuple[float, float] = (-1.0, -1.0)
        self._cached_total_equity_usd: float = portfolio.initial_cash_usd

    def attach_to_bus(self) -> None:
        """Subscribes `RiskGuardian` to monitor MTM drawdown, immediate seq gaps, and pin risk."""
        self.bus.subscribe_universal(self.on_event)
        self.bus._seq_gap_listeners.append(self._on_bus_seq_gap)

    def _on_bus_seq_gap(self, pair_id: str, now_ns: int, _gap_msg: str) -> None:
        """Immediately isolates a gapped market (canceling its resting quotes) the instant a seq gap occurs."""
        if self.kill_switch_latched:
            return
        if self.limits.quarantine_on_seq_gap:
            self.quarantined_markets.add(pair_id)
            self.inner.cancel_all(pair_id=pair_id, now_ns=now_ns, reason="MARKET_SEQ_GAP_QUARANTINE")
            self._acknowledged_seq_gaps = len(self.bus.sequence_gaps)
        else:
            self.trigger_kill_switch("SEQUENCE_GAP_CIRCUIT_BREAKER", now_ns)

    def _record_reject(self, intent: OrderIntent, now_ns: int, reason: str) -> OrderRecord:
        self.reject_counts[reason] = self.reject_counts.get(reason, 0) + 1
        oid = f"REJ-{uuid.uuid4().hex[:10].upper()}"
        rec = OrderRecord(
            order_id=oid,
            client_order_id=intent.client_order_id,
            strategy_id=intent.strategy_id,
            pair_id=intent.pair_id,
            kalshi_ticker=intent.kalshi_ticker,
            venue=intent.venue,
            action=intent.action,
            side=intent.side,
            limit_price_cents=intent.limit_price_cents,
            requested_contracts=intent.contracts,
            filled_contracts=0,
            remaining_contracts=0,
            tif=intent.tif,
            post_only=intent.post_only,
            status=OrderStatus.REJECTED,
            reserved_cash_usd=0.0,
            queue_ahead_contracts=0.0,
            order_group_id=intent.order_group_id or self.order_group_id,
            slate_id=intent.slate_id,
            submitted_recv_ns=now_ns,
            active_recv_ns=now_ns,
            updated_recv_ns=now_ns,
            reject_reason=reason,
            rationale=intent.rationale,
        )
        if hasattr(self.portfolio, "_sync_order_index"):
            self.portfolio._sync_order_index(rec)
        else:
            self.portfolio.orders[oid] = rec
        self.portfolio.store.upsert_order(rec)
        return rec

    def trigger_kill_switch(self, reason: str, now_ns: int) -> int:
        """Latches global trading halt and cancels all resting orders across the broker."""
        self.kill_switch_latched = True
        self.kill_switch_reason = reason
        return self.inner.cancel_all(pair_id=None, now_ns=now_ns, reason=reason)

    def reset_kill_switch(self, new_high_water_equity_usd: Optional[float] = None) -> None:
        """Manual human operator reset after inspecting cause of circuit breaker."""
        # Reset server-side Kalshi order_group circuit breaker FIRST so errors surface before unlatching!
        if self.order_group_id and hasattr(self.inner, "client"):
            client_obj = getattr(self.inner, "client", None)
            if client_obj is not None and hasattr(client_obj, "reset_order_group"):
                client_obj.reset_order_group(self.order_group_id)
        if hasattr(self.inner, "order_group_triggered"):
            setattr(self.inner, "order_group_triggered", False)
        self.kill_switch_latched = False
        self.kill_switch_reason = ""
        self._acknowledged_seq_gaps = len(self.bus.sequence_gaps)
        self.quarantined_markets.clear()
        if new_high_water_equity_usd is not None:
            self.session_high_water_equity_usd = float(new_high_water_equity_usd)

    def resync_quarantined_market(self, pair_id: str, snap: L2SnapshotEvent) -> None:
        """Applies a fresh authoritative REST/WS snapshot to `pair_id` and lifts its seq-gap quarantine."""
        book = self.bus.resolve_book(pair_id, snap.venue)
        if book is not None:
            book.apply_snapshot(snap)
        self.quarantined_markets.discard(pair_id)

    def _fast_total_equity_usd(self, now_ns: int) -> float:
        """
        `O(1)` fast-path equity check when flat (zero open positions) and throttled MTM
        re-evaluation when positions exist, eliminating `O(positions)` scans on non-fill L2 deltas.
        """
        open_basis = self.portfolio.total_open_cost_basis_usd
        if open_basis <= 1e-9:
            eq = self.portfolio.cash_usd
            self._cached_total_equity_usd = eq
            self._last_mtm_cash_sig = (self.portfolio.cash_usd, 0.0)
            self._last_mtm_check_ns = now_ns
            return eq
        cash_sig = (round(self.portfolio.cash_usd, 6), round(open_basis, 6))
        if cash_sig == self._last_mtm_cash_sig and (now_ns - self._last_mtm_check_ns) < 50_000_000:
            return self._cached_total_equity_usd
        snap = self.portfolio.snapshot_equity(now_ns, bus=self.bus, persist=False)
        self._cached_total_equity_usd = snap.total_equity_usd
        self._last_mtm_cash_sig = cash_sig
        self._last_mtm_check_ns = now_ns
        return snap.total_equity_usd

    def _check_equity_and_seq_breakers(self, now_ns: int) -> Optional[str]:
        if self.kill_switch_latched:
            return f"KILL_SWITCH_LATCHED:{self.kill_switch_reason}"

        if len(self.bus.sequence_gaps) > self._acknowledged_seq_gaps:
            if self.limits.quarantine_on_seq_gap:
                gap_events = getattr(self.bus, "sequence_gap_events", [])
                if len(gap_events) >= len(self.bus.sequence_gaps):
                    for pid, _g_ns, _g_msg in gap_events[self._acknowledged_seq_gaps :]:
                        self.quarantined_markets.add(pid)
                        self.inner.cancel_all(
                            pair_id=pid, now_ns=now_ns, reason="MARKET_SEQ_GAP_QUARANTINE"
                        )
                else:
                    for gap_msg in self.bus.sequence_gaps[self._acknowledged_seq_gaps :]:
                        for pid in list(self.bus.single_markets.keys()) + list(self.bus.books.keys()):
                            if f" on {pid}:" in gap_msg or gap_msg.endswith(f" on {pid}"):
                                self.quarantined_markets.add(pid)
                                self.inner.cancel_all(
                                    pair_id=pid, now_ns=now_ns, reason="MARKET_SEQ_GAP_QUARANTINE"
                                )
                self._acknowledged_seq_gaps = len(self.bus.sequence_gaps)
            else:
                self.trigger_kill_switch("SEQUENCE_GAP_CIRCUIT_BREAKER", now_ns)
                return "SEQUENCE_GAP_CIRCUIT_BREAKER"

        total_eq = self._fast_total_equity_usd(now_ns)
        if total_eq > self.session_high_water_equity_usd:
            self.session_high_water_equity_usd = total_eq

        dd_frac = (
            (self.session_high_water_equity_usd - total_eq)
            / max(1.0, self.session_high_water_equity_usd)
        )
        if dd_frac >= self.limits.max_daily_drawdown_frac - 1e-9:
            self.trigger_kill_switch(
                f"DAILY_DRAWDOWN_STOP ({dd_frac:.2%} >= {self.limits.max_daily_drawdown_frac:.2%})",
                now_ns,
            )
            return "DAILY_DRAWDOWN_STOP"
        return None

    def _is_risk_reducing_close(self, intent: OrderIntent) -> bool:
        if intent.action == OrderAction.SELL:
            free_owned = self.portfolio.free_owned_contracts(
                intent.venue, intent.pair_id, intent.side
            )
            return intent.contracts <= free_owned
        if intent.venue == Venue.KALSHI and intent.action == OrderAction.BUY:
            opp_side = OrderSide.NO if intent.side == OrderSide.YES else OrderSide.YES
            free_opp = self.portfolio.free_owned_contracts(
                Venue.KALSHI, intent.pair_id, opp_side
            )
            return intent.contracts <= free_opp
        return False

    def _in_ntm_pin_window(
        self, pair_id: str, venue: Venue = Venue.KALSHI, now_ns: int = 0
    ) -> bool:
        sm = self.bus.single_markets.get(pair_id)
        bp = self.bus.books.get(pair_id)
        close_ts_ms = (
            sm.instrument.close_ts_ms
            if sm is not None
            else (getattr(bp.pair, "close_ts_ms", None) if bp is not None else None)
        )
        if close_ts_ms is None:
            return False
        book = self.bus.resolve_book(pair_id, venue) or self.bus.resolve_book(
            pair_id, Venue.KALSHI
        )
        if book is None or not book.synced or book.mid_yes_cents is None:
            return False
        eff_ts_ms = max(
            book.last_exchange_ts_ms,
            now_ns // 1_000_000
            if now_ns > 1_000_000_000_000_000_000
            else book.last_exchange_ts_ms,
        )
        if eff_ts_ms <= 0:
            return False
        sec_to_close = (close_ts_ms - eff_ts_ms) / 1000.0
        return (
            0.0 <= sec_to_close <= self.limits.ntm_pin_pull_window_sec
            and 35.0 <= book.mid_yes_cents <= 65.0
        )

    def _has_stale_telemetry(
        self, pair_id: str, venue: Venue = Venue.KALSHI, now_ns: int = 0
    ) -> bool:
        if not self.enforce_stale_telemetry:
            return False
        sm = self.bus.single_markets.get(pair_id)
        bp = self.bus.books.get(pair_id)
        tel_map = (
            sm.latest_telemetry
            if sm is not None
            else (bp.latest_telemetry if bp is not None else {})
        )
        if not tel_map:
            return False
        book = self.bus.resolve_book(pair_id, venue) or self.bus.resolve_book(
            pair_id, Venue.KALSHI
        )
        if book is None:
            return False
        eff_ts_ms = max(
            book.last_exchange_ts_ms,
            now_ns // 1_000_000
            if now_ns > 1_000_000_000_000_000_000
            else book.last_exchange_ts_ms,
        )
        if eff_ts_ms <= 0:
            return False
        external_tel = [
            t for src, t in tel_map.items() if src != "VPIN_TOXICITY"
        ]
        if not external_tel:
            return False
        newest_pub_ms = max(t.published_ts_ms for t in external_tel)
        return (eff_ts_ms - newest_pub_ms) > self.limits.stale_telemetry_timeout_ms

    # ── VPIN FLOW-TOXICITY QUOTE GUARD (OPT-IN VIA RiskLimits.vpin_guard_enabled) ──

    def _coerce_vpin_eval(
        self, raw: Any, limits: Optional[RiskLimits] = None
    ) -> Optional[VpinEvaluation]:
        if isinstance(raw, VpinEvaluation):
            return raw
        if not isinstance(raw, dict):
            return None
        candidate: Any = raw
        if isinstance(raw.get("evaluation"), (dict, VpinEvaluation)):
            candidate = raw["evaluation"]
        elif isinstance(raw.get("vpin_evaluation"), (dict, VpinEvaluation)):
            candidate = raw["vpin_evaluation"]
        if isinstance(candidate, VpinEvaluation):
            return candidate
        if not isinstance(candidate, dict):
            return None
        if "vpin" not in candidate and "vpin_cdf" not in candidate:
            return None
        try:
            vpin_val = float(candidate.get("vpin", 0.0))
            vpin_cdf = float(candidate.get("vpin_cdf", 0.0))
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(vpin_val) and math.isfinite(vpin_cdf)):
            return None

        try:
            spread_mult = float(
                candidate.get(
                    "spread_multiplier",
                    VpinToxicityEngine.spread_multiplier_from_cdf(vpin_cdf),
                )
            )
        except (TypeError, ValueError):
            spread_mult = VpinToxicityEngine.spread_multiplier_from_cdf(vpin_cdf)
        if not math.isfinite(spread_mult):
            spread_mult = 1.0

        lim = limits or self.limits
        if "should_pull_quotes" in candidate:
            should_pull = bool(candidate["should_pull_quotes"])
        else:
            should_pull = bool(
                vpin_cdf >= lim.vpin_pull_cdf or vpin_val >= lim.vpin_pull_raw
            )

        default_alert = (
            "PULL_QUOTES"
            if should_pull
            else (
                "WIDEN_SPREADS"
                if (vpin_cdf >= lim.vpin_widen_cdf or vpin_val >= 0.55)
                else "NORMAL"
            )
        )
        alert_level = str(candidate.get("alert_level") or default_alert)

        try:
            bucket_count = int(candidate.get("bucket_count", 0))
            window_n = int(candidate.get("window_n", 10))
            sigma_dp = float(candidate.get("sigma_dp", 1e-4))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(sigma_dp):
            sigma_dp = 1e-4
        mode = str(candidate.get("classification_mode", "bvc"))

        return VpinEvaluation(
            vpin=vpin_val,
            vpin_cdf=vpin_cdf,
            alert_level=alert_level,
            spread_multiplier=spread_mult,
            should_pull_quotes=should_pull,
            bucket_count=bucket_count,
            window_n=window_n,
            sigma_dp=sigma_dp,
            classification_mode=mode,
        )

    def _get_vpin_state(self, pair_id: str) -> Optional[VpinEvaluation]:
        if pair_id in self._vpin_states:
            return self._vpin_states[pair_id]
        slate = self.bus._leg_to_slate.get(pair_id)
        if slate is not None and slate.slate_id in self._vpin_states:
            return self._vpin_states[slate.slate_id]
        return self._vpin_states.get("*")

    def _is_vpin_pull_active(self, pair_id: str) -> bool:
        if not self.limits.vpin_guard_enabled:
            return False
        ev = self._get_vpin_state(pair_id)
        if ev is None:
            return False
        return bool(
            ev.should_pull_quotes
            or ev.vpin_cdf >= self.limits.vpin_pull_cdf
            or ev.vpin >= self.limits.vpin_pull_raw
        )

    def _cancel_resting_post_only(
        self, pair_id: Optional[str], now_ns: int, reason: str
    ) -> int:
        all_active_ids = {o.order_id for o in self.active_orders()}
        self._vpin_pending_cancel_order_ids.intersection_update(all_active_ids)

        resting = [o for o in self.active_orders(pair_id=pair_id) if o.post_only]
        newly_pulled = 0
        for o in resting:
            if o.order_id in self._vpin_pending_cancel_order_ids:
                continue
            self.inner.cancel_order(o.order_id, now_ns, reason=reason)
            self._vpin_pending_cancel_order_ids.add(o.order_id)
            newly_pulled += 1
        self.vpin_pulls += newly_pulled
        return newly_pulled

    def update_vpin_state(
        self, pair_id: str, vpin_eval: VpinEvaluation, now_ns: int = 0
    ) -> None:
        """
        Records latest `VpinEvaluation` for `pair_id` (or `"*"` global) and immediately
        cancels resting `post_only` maker orders if `vpin_guard_enabled` and pull active.
        """
        self._vpin_states[pair_id] = vpin_eval
        if self.limits.vpin_guard_enabled and self._is_vpin_pull_active(pair_id):
            if pair_id == "*":
                self._cancel_resting_post_only(
                    None, now_ns, reason="VPIN_TOXIC_FLOW_PULL"
                )
            elif pair_id in self.bus.slates:
                for leg_id in self.bus.slates[pair_id].legs.keys():
                    self._cancel_resting_post_only(
                        leg_id, now_ns, reason="VPIN_TOXIC_FLOW_PULL"
                    )
            else:
                self._cancel_resting_post_only(
                    pair_id, now_ns, reason="VPIN_TOXIC_FLOW_PULL"
                )

    def active_spread_multiplier(self, pair_id: str) -> float:
        """Returns active Logit spread multiplier (>= 1.0) for `pair_id`, or `1.0` when disabled."""
        if not self.limits.vpin_guard_enabled:
            return 1.0
        ev = self._get_vpin_state(pair_id)
        if ev is None:
            return 1.0
        mult = float(ev.spread_multiplier)
        if ev.vpin_cdf >= self.limits.vpin_widen_cdf and mult <= 1.0:
            mult = VpinToxicityEngine.spread_multiplier_from_cdf(ev.vpin_cdf)
        return round(min(3.5, max(1.0, mult)), 6)

    # ── QUARTER-KELLY + CAP SIZING HELPER ──

    def quarter_kelly_clip_contracts(
        self,
        calibrated_prob: float,
        ask_price_cents: float,
        fee_coeff: float = 0.0175,
        prob_std_error: float = 0.025,
        pair_id: Optional[str] = None,
    ) -> int:
        """
        Computes integer contract size obeying:
          1. Fee-adjusted Quarter-Kelly (`kappa = 0.25`) + Baker-McHale error shrinkage.
          2. Remaining `2.0%` single-market concentration headroom.
          3. Hard `max_single_order_usd` fat-finger cap.
        """
        f_kelly = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
            calibrated_prob=calibrated_prob,
            ask_yes_cents=ask_price_cents,
            taker_fee_coeff=fee_coeff,
            prob_std_error=prob_std_error,
            fractional_cap_kappa=self.limits.kelly_fraction_kappa,
        )
        if f_kelly <= 0.0:
            return 0

        ref_eq = max(1.0, self.session_high_water_equity_usd)
        kelly_usd = f_kelly * ref_eq
        mkt_cap_usd = self.limits.max_single_market_frac * ref_eq
        if pair_id is not None:
            mkt_cap_usd = max(0.0, mkt_cap_usd - self.portfolio.market_exposure_usd(pair_id))

        budget_usd = min(
            kelly_usd,
            mkt_cap_usd,
            self.limits.max_single_order_usd,
            self.portfolio.available_cash_usd,
        )
        unit_cost_usd = max(0.01, ask_price_cents / 100.0)
        return max(0, int(math.floor(budget_usd / unit_cost_usd)))

    def discrete_slate_kelly_contracts(
        self,
        slate: EventSlateState,
        leg_id: str,
        side: OrderSide,
        ask_price_cents: float,
        calibrated_prob: Optional[float] = None,
        *,
        state_probs: Optional[Sequence[float]] = None,
        prob_std_error: float = 0.0,
        post_only: bool = False,
    ) -> int:
        """
        Solves exact discrete integer Fractional-Kelly sizing `c^* in {0, 1, ..., c_max}`
        for a slate leg subject to:
          1. Exact Kalshi `ceil_to_cent` fee sawtooth (`FeeEngine`),
          2. Atomic state-space `PortfolioLedger.true_slate_risk_usd <= max_correlated_slate_frac * ref_eq`,
          3. Single-market concentration & fat-finger caps.
        """
        sm = slate.legs.get(leg_id)
        if sm is None or not (0.1 <= float(ask_price_cents) <= 99.9):
            return 0

        leg_keys = list(slate.legs.keys())
        if calibrated_prob is not None:
            p_win = float(calibrated_prob)
        elif state_probs is not None and len(state_probs) == len(leg_keys):
            leg_idx = leg_keys.index(leg_id)
            p_yes = float(state_probs[leg_idx])
            p_win = p_yes if side == OrderSide.YES else (1.0 - p_yes)
        else:
            return 0

        if not math.isfinite(p_win) or p_win <= 1e-9 or p_win > 1.0:
            return 0
        p_win = max(1e-6, min(1.0 - 1e-6, p_win))

        ref_eq = max(1.0, self.session_high_water_equity_usd)
        mkt_cap_usd = self.limits.max_single_market_frac * ref_eq
        slate_cap_usd = self.limits.max_correlated_slate_frac * ref_eq
        ord_cap_usd = self.limits.max_single_order_usd
        avail_usd = self.portfolio.available_cash_usd
        cur_mkt_exp = self.portfolio.market_exposure_usd(leg_id)
        rem_mkt_usd = max(0.0, mkt_cap_usd - cur_mkt_exp)

        max_budget = min(ord_cap_usd, avail_usd, rem_mkt_usd)
        unit_px_usd = float(ask_price_cents) / 100.0
        if max_budget < unit_px_usd - 1e-9:
            return 0

        c_max = min(5_000, int(math.floor(max_budget / max(0.001, unit_px_usd))))
        if c_max <= 0:
            return 0

        inst = sm.instrument
        fp = inst.as_matched_pair()
        se_var = max(0.0, float(prob_std_error)) ** 2
        shrink = 1.0 / (1.0 + se_var / max(1e-6, p_win * (1.0 - p_win)))
        w_eff = max(0.01, shrink * self.limits.kelly_fraction_kappa * ref_eq)

        best_c = 0
        best_obj = 0.0
        for c in range(1, c_max + 1):
            fee_usd = (
                FeeEngine.maker_fee_usd(inst.venue, ask_price_cents, c, fp)
                if post_only
                else FeeEngine.taker_fee_usd(inst.venue, ask_price_cents, c, fp)
            )
            cost_usd = c * unit_px_usd + fee_usd
            if cost_usd > max_budget + 1e-9 or cost_usd >= w_eff * 0.99:
                break
            gain_usd = float(c) - cost_usd
            if gain_usd <= 0.0:
                continue
            obj = p_win * math.log(1.0 + gain_usd / w_eff) + (1.0 - p_win) * math.log(
                1.0 - cost_usd / w_eff
            )
            if obj <= best_obj + 1e-12:
                continue
            probe_intent = OrderIntent(
                client_order_id=f"PROBE-KELLY-{c}",
                strategy_id="SLATE_KELLY_PROBE",
                pair_id=leg_id,
                kalshi_ticker=inst.kalshi_ticker,
                venue=inst.venue,
                action=OrderAction.BUY,
                side=side,
                limit_price_cents=round(float(ask_price_cents), 2),
                contracts=c,
                tif=TimeInForce.GTC if post_only else TimeInForce.IOC,
                post_only=post_only,
                slate_id=slate.slate_id,
            )
            if self.portfolio.true_slate_risk_usd(slate, extra_intent=probe_intent) <= slate_cap_usd + 1e-9:
                best_obj = obj
                best_c = c
        return best_c

    def allocate_slate_kelly_waterfill(
        self,
        slate: EventSlateState,
        calibrated_probs: Sequence[float],
        ask_prices_cents: Optional[Sequence[float]] = None,
        *,
        prob_std_errors: Optional[Sequence[float]] = None,
        post_only: bool = False,
        cent_ceiling: bool = False,
    ) -> Dict[str, Any]:
        """
        Simultaneously allocates integer `BUY YES` contracts across a mutually-exclusive
        `EventSlateState` via `fast_kelly_slate_waterfill`, enforcing:
          1. Baker-McHale shrinkage toward exact fee-adjusted break-even `pi_i`,
          2. Per-leg `max_single_market_frac` (`2.0%`), `max_single_order_usd`, & `available_cash_usd`,
          3. Correlated-slate `max_correlated_slate_frac` (`6.0%`) budget headroom,
          4. Exact discrete Kalshi `ceil` fee sawtooth ascent over `{1, 2, 3, 4}` contracts.
        """
        from .fastcore_bridge import fast_kelly_slate_waterfill

        if not slate.mutually_exclusive:
            raise ValueError("allocate_slate_kelly_waterfill requires slate.mutually_exclusive=True")

        legs_items = list(slate.legs.items())
        n = len(legs_items)
        if n == 0 or len(calibrated_probs) != n:
            raise ValueError("calibrated_probs length must match non-empty slate.legs")

        asks_list: List[float] = []
        if ask_prices_cents is not None:
            if len(ask_prices_cents) != n:
                raise ValueError("ask_prices_cents length must match slate.legs")
            asks_list = [float(a) for a in ask_prices_cents]
        else:
            for _leg_id, sm in legs_items:
                best_ask = sm.book.best_yes_ask
                asks_list.append(float(best_ask[0]) if best_ask is not None else 99.0)

        ref_eq = max(1.0, self.session_high_water_equity_usd)
        mkt_cap_usd = self.limits.max_single_market_frac * ref_eq
        slate_cap_usd = self.limits.max_correlated_slate_frac * ref_eq
        ord_cap_usd = self.limits.max_single_order_usd
        avail_usd = self.portfolio.available_cash_usd
        cur_slate_risk = self.portfolio.true_slate_risk_usd(slate)
        rem_slate_usd = min(avail_usd, max(0.0, slate_cap_usd - cur_slate_risk))

        leg_budgets: List[float] = []
        mults: List[float] = []
        leg_ids: List[str] = []
        for leg_id, sm in legs_items:
            leg_ids.append(leg_id)
            cur_mkt_exp = self.portfolio.market_exposure_usd(leg_id)
            rem_mkt_usd = max(0.0, mkt_cap_usd - cur_mkt_exp)
            leg_budgets.append(min(ord_cap_usd, avail_usd, rem_mkt_usd))
            mults.append(max(0.0, float(sm.instrument.kalshi_multiplier)))

        wf = fast_kelly_slate_waterfill(
            probs=calibrated_probs,
            asks_cents=asks_list,
            bankroll_usd=ref_eq,
            kalshi_multipliers=mults,
            prob_std_errors=prob_std_errors,
            kappa=self.limits.kelly_fraction_kappa,
            is_maker=post_only,
            cent_ceiling=cent_ceiling,
            max_leg_budgets_usd=leg_budgets,
            max_slate_budget_usd=rem_slate_usd,
        )
        wf["leg_ids"] = leg_ids
        wf["contracts_by_leg"] = {leg_ids[i]: int(wf["contracts"][i]) for i in range(n)}
        return wf

    # ── BROKERPORT IMPLEMENTATION ──

    def submit_order(self, intent: OrderIntent, now_ns: int) -> OrderRecord:
        breaker = self._check_equity_and_seq_breakers(now_ns)
        if breaker is not None:
            return self._record_reject(intent, now_ns, breaker)
        if intent.pair_id in self.quarantined_markets and not self._is_risk_reducing_close(intent):
            return self._record_reject(intent, now_ns, "MARKET_SEQ_GAP_QUARANTINE")

        # Bind default Kalshi server-side order_group_id if configured
        if intent.order_group_id is None and self.order_group_id is not None:
            intent = OrderIntent(
                client_order_id=intent.client_order_id,
                strategy_id=intent.strategy_id,
                pair_id=intent.pair_id,
                kalshi_ticker=intent.kalshi_ticker,
                venue=intent.venue,
                action=intent.action,
                side=intent.side,
                limit_price_cents=intent.limit_price_cents,
                contracts=intent.contracts,
                tif=intent.tif,
                post_only=intent.post_only,
                order_group_id=self.order_group_id,
                slate_id=intent.slate_id,
                submitted_recv_ns=intent.submitted_recv_ns or now_ns,
                rationale=intent.rationale,
            )

        # Risk-reducing closing sells ALWAYS pass concentration & oracle checks
        if self._is_risk_reducing_close(intent):
            return self.inner.submit_order(intent, now_ns)

        est_cash = self.portfolio.estimate_order_cash_reservation(intent)
        if est_cash > self.limits.max_single_order_usd + 1e-9:
            return self._record_reject(intent, now_ns, "FAT_FINGER_SINGLE_ORDER_CAP")

        ref_eq = max(1.0, self.session_high_water_equity_usd)
        mkt_after = self.portfolio.market_exposure_usd(intent.pair_id) + est_cash
        if mkt_after > self.limits.max_single_market_frac * ref_eq + 1e-9:
            return self._record_reject(intent, now_ns, "SINGLE_MARKET_CONCENTRATION_CAP")

        slate_obj: Optional[EventSlateState] = None
        if intent.slate_id and intent.slate_id in self.bus.slates:
            slate_obj = self.bus.slates[intent.slate_id]
        elif intent.pair_id in self.bus._leg_to_slate:
            slate_obj = self.bus._leg_to_slate[intent.pair_id]

        if slate_obj is not None:
            slate_after = self.portfolio.true_slate_risk_usd(slate_obj, extra_intent=intent)
            if slate_after > self.limits.max_correlated_slate_frac * ref_eq + 1e-9:
                return self._record_reject(intent, now_ns, "CORRELATED_SLATE_CONCENTRATION_CAP")
        elif intent.slate_id:
            slate_after = self.portfolio.slate_exposure_usd(intent.slate_id) + est_cash
            if slate_after > self.limits.max_correlated_slate_frac * ref_eq + 1e-9:
                return self._record_reject(intent, now_ns, "CORRELATED_SLATE_CONCENTRATION_CAP")

        if self._has_stale_telemetry(intent.pair_id, intent.venue, now_ns=now_ns):
            self.inner.cancel_all(pair_id=intent.pair_id, now_ns=now_ns, reason="STALE_TELEMETRY_PULL")
            return self._record_reject(intent, now_ns, "STALE_TELEMETRY_CIRCUIT_BREAKER")

        if intent.post_only and self._in_ntm_pin_window(
            intent.pair_id, intent.venue, now_ns=now_ns
        ):
            self.inner.cancel_all(pair_id=intent.pair_id, now_ns=now_ns, reason="NTM_PIN_RISK_PULL")
            self.pin_risk_pulls += 1
            return self._record_reject(intent, now_ns, "NTM_PIN_RISK_WINDOW")

        if intent.post_only and self._is_vpin_pull_active(intent.pair_id):
            self._cancel_resting_post_only(intent.pair_id, now_ns, reason="VPIN_TOXIC_FLOW_PULL")
            return self._record_reject(intent, now_ns, "VPIN_TOXIC_FLOW_PULL")

        return self.inner.submit_order(intent, now_ns)

    def cancel_order(
        self, order_id: str, now_ns: int, reason: str = "USER_CANCEL"
    ) -> Optional[OrderRecord]:
        return self.inner.cancel_order(order_id, now_ns, reason=reason)

    def amend_order(
        self,
        order_id: str,
        new_limit_price_cents: float,
        new_total_contracts: int,
        now_ns: int,
    ) -> Optional[OrderRecord]:
        breaker = self._check_equity_and_seq_breakers(now_ns)
        ord_existing = self.portfolio.orders.get(order_id)
        if breaker is not None or ord_existing is None:
            return ord_existing
        if ord_existing.pair_id in self.quarantined_markets:
            return ord_existing

        new_rem = int(new_total_contracts) - ord_existing.filled_contracts
        if new_rem > 0:
            clean_px = round(max(0.1, min(99.9, float(new_limit_price_cents))), 2)
            probe_intent = OrderIntent(
                client_order_id=ord_existing.client_order_id,
                strategy_id=ord_existing.strategy_id,
                pair_id=ord_existing.pair_id,
                kalshi_ticker=ord_existing.kalshi_ticker,
                venue=ord_existing.venue,
                action=ord_existing.action,
                side=ord_existing.side,
                limit_price_cents=clean_px,
                contracts=new_rem,
                tif=ord_existing.tif,
                post_only=ord_existing.post_only,
                order_group_id=ord_existing.order_group_id,
                slate_id=ord_existing.slate_id,
                submitted_recv_ns=now_ns,
                rationale=ord_existing.rationale,
            )
            if not self._is_risk_reducing_close(probe_intent):
                new_res = self.portfolio.estimate_order_cash_reservation(probe_intent)
                delta_cash = new_res - ord_existing.reserved_cash_usd
                if new_res > self.limits.max_single_order_usd + 1e-9:
                    self.reject_counts["FAT_FINGER_SINGLE_ORDER_CAP"] = (
                        self.reject_counts.get("FAT_FINGER_SINGLE_ORDER_CAP", 0) + 1
                    )
                    return ord_existing
                if delta_cash > 1e-9:
                    ref_eq = max(1.0, self.session_high_water_equity_usd)
                    mkt_after = self.portfolio.market_exposure_usd(ord_existing.pair_id) + delta_cash
                    if mkt_after > self.limits.max_single_market_frac * ref_eq + 1e-9:
                        self.reject_counts["SINGLE_MARKET_CONCENTRATION_CAP"] = (
                            self.reject_counts.get("SINGLE_MARKET_CONCENTRATION_CAP", 0) + 1
                        )
                        return ord_existing
                    slate_obj: Optional[EventSlateState] = None
                    if ord_existing.slate_id and ord_existing.slate_id in self.bus.slates:
                        slate_obj = self.bus.slates[ord_existing.slate_id]
                    elif ord_existing.pair_id in self.bus._leg_to_slate:
                        slate_obj = self.bus._leg_to_slate[ord_existing.pair_id]
                    if slate_obj is not None:
                        slate_after = self.portfolio.true_slate_risk_usd(
                            slate_obj,
                            extra_intent=probe_intent,
                            exclude_order_id=order_id,
                        )
                        if slate_after > self.limits.max_correlated_slate_frac * ref_eq + 1e-9:
                            self.reject_counts["CORRELATED_SLATE_CONCENTRATION_CAP"] = (
                                self.reject_counts.get("CORRELATED_SLATE_CONCENTRATION_CAP", 0) + 1
                            )
                            return ord_existing
                    elif ord_existing.slate_id:
                        slate_after = self.portfolio.slate_exposure_usd(ord_existing.slate_id) + delta_cash
                        if slate_after > self.limits.max_correlated_slate_frac * ref_eq + 1e-9:
                            self.reject_counts["CORRELATED_SLATE_CONCENTRATION_CAP"] = (
                                self.reject_counts.get("CORRELATED_SLATE_CONCENTRATION_CAP", 0) + 1
                            )
                            return ord_existing
                if ord_existing.post_only and self._in_ntm_pin_window(
                    ord_existing.pair_id, ord_existing.venue, now_ns=now_ns
                ):
                    self.inner.cancel_all(pair_id=ord_existing.pair_id, now_ns=now_ns, reason="NTM_PIN_RISK_PULL")
                    self.pin_risk_pulls += 1
                    return ord_existing
                if ord_existing.post_only and self._is_vpin_pull_active(ord_existing.pair_id):
                    self._cancel_resting_post_only(ord_existing.pair_id, now_ns, reason="VPIN_TOXIC_FLOW_PULL")
                    return ord_existing

        return self.inner.amend_order(order_id, new_limit_price_cents, new_total_contracts, now_ns)

    def cancel_all(
        self,
        pair_id: Optional[str] = None,
        now_ns: int = 0,
        reason: str = "CANCEL_ALL",
    ) -> int:
        return self.inner.cancel_all(pair_id=pair_id, now_ns=now_ns, reason=reason)

    def active_orders(
        self,
        pair_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> List[OrderRecord]:
        return self.inner.active_orders(pair_id=pair_id, strategy_id=strategy_id)

    # ── INTRADAY WATCHDOG & `99c` PRE-SETTLEMENT AUTO-RECYCLER ──

    def scan_99c_exit_opportunities(
        self, now_ns: int, default_days_to_settlement: float = 1.5
    ) -> List[OrderRecord]:
        """
        Scans open `KALSHI` inventory and stages risk-reducing `post_only` `SELL @ 99c`
        orders whenever `BondCarryWipeoutAnalyzer` proves recycling capital pre-close
        dominates waiting through settlement lockup.
        """
        staged: List[OrderRecord] = []
        if self.kill_switch_latched:
            return staged

        for (venue, pair_id, side), pos in list(self.portfolio.positions.items()):
            if venue != Venue.KALSHI or pos.open_contracts <= 0:
                continue
            free_qty = self.portfolio.free_owned_contracts(venue, pair_id, side)
            if free_qty <= 0:
                continue

            sm: Optional[SingleMarketState] = self.bus.single_markets.get(pair_id)
            bp = self.bus.books.get(pair_id)
            ticker = (
                sm.instrument.kalshi_ticker
                if sm is not None
                else (bp.pair.kalshi_ticker if bp is not None else pair_id)
            )
            days_left = default_days_to_settlement
            if sm is not None and sm.instrument.settlement_ts_ms and sm.book.last_exchange_ts_ms > 0:
                days_left = max(
                    0.05,
                    (sm.instrument.settlement_ts_ms - sm.book.last_exchange_ts_ms) / 86_400_000.0,
                )

            # Evaluate holding at 98.5c-99c vs recycling immediately at 99c
            eval_bond = BondCarryWipeoutAnalyzer.evaluate_bond(
                entry_price_prob=0.985,
                side=side.value,
                days_to_event_close=days_left,
                is_maker_entry=True,
            )
            if not eval_bond.prefer_pre_settlement_recycle and days_left < 0.25:
                continue

            # Ensure position is genuinely in the >= 90c deep-ITM bond zone when book is synced
            book = self.bus.resolve_book(pair_id, venue)
            post_only = True
            if book is not None and book.synced:
                if side == OrderSide.YES:
                    bids = book.top_yes_bids(1)
                    side_bid = bids[0][0] if bids else pos.avg_entry_cents
                    if side_bid < 90.0 and pos.avg_entry_cents < 90.0:
                        continue
                    if bids and bids[0][0] >= self.limits.auto_recycle_price_cents:
                        post_only = False
                else:
                    asks = book.top_yes_asks(1)
                    side_bid = (100.0 - asks[0][0]) if asks else pos.avg_entry_cents
                    if side_bid < 90.0 and pos.avg_entry_cents < 90.0:
                        continue
                    if asks and (100.0 - asks[0][0]) >= self.limits.auto_recycle_price_cents:
                        post_only = False
            elif pos.avg_entry_cents < 90.0:
                continue

            rec = self.submit_order(
                OrderIntent(
                    client_order_id=f"RECYCLE99-{uuid.uuid4().hex[:10]}",
                    strategy_id="RISK_RECYCLER_99C",
                    pair_id=pair_id,
                    kalshi_ticker=ticker,
                    venue=Venue.KALSHI,
                    action=OrderAction.SELL,
                    side=side,
                    limit_price_cents=self.limits.auto_recycle_price_cents,
                    contracts=free_qty,
                    tif=TimeInForce.GTC if post_only else TimeInForce.IOC,
                    post_only=post_only,
                    submitted_recv_ns=now_ns,
                    rationale=f"99c capital-velocity recycle ({days_left:.2f}d lockup saved)",
                ),
                now_ns=now_ns,
            )
            if rec.status != OrderStatus.REJECTED:
                staged.append(rec)
                self.recycle_orders_staged += 1
        return staged

    def on_event(self, event: MarketEvent, _state: BookTopology) -> None:
        now_ns = event.recv_ns
        if isinstance(event, L2SnapshotEvent):
            self._last_mtm_check_ns = -1_000_000_000
        self._check_equity_and_seq_breakers(now_ns)
        if self.kill_switch_latched:
            return

        if isinstance(event, L2SnapshotEvent) and event.fidelity == FidelityTier.L2_TICK:
            book_snap = self.bus.resolve_book(event.pair_id, event.venue)
            if book_snap is not None and book_snap.synced:
                self.quarantined_markets.discard(event.pair_id)

        if isinstance(event, TelemetryEvent) and event.source == "VPIN_TOXICITY":
            vpin_eval = self._coerce_vpin_eval(event.payload)
            if vpin_eval is not None:
                self.update_vpin_state(event.pair_id, vpin_eval, now_ns=now_ns)
                if (
                    self.limits.vpin_guard_enabled
                    and isinstance(_state, EventSlateState)
                    and event.pair_id == _state.slate_id
                    and self._is_vpin_pull_active(event.pair_id)
                ):
                    for leg_id in _state.legs.keys():
                        self._cancel_resting_post_only(
                            leg_id, now_ns, reason="VPIN_TOXIC_FLOW_PULL"
                        )
            return

        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent)):
            if self._in_ntm_pin_window(event.pair_id, event.venue, now_ns=now_ns):
                resting = [
                    o
                    for o in self.active_orders(pair_id=event.pair_id)
                    if o.post_only and o.venue == event.venue
                ]
                if resting:
                    for o in resting:
                        self.inner.cancel_order(o.order_id, now_ns, reason="NTM_PIN_RISK_AUTO_PULL")
                    self.pin_risk_pulls += len(resting)
