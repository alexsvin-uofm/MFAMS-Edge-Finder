# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // WAVE 6 v4.5 PARITY, SHIELD & SHADOW SUITE ·░▒▓ ║
# ║ ──── FastCore v0.9.0 Bitset Queue Hazard · Maker Shield · Shadow Cal ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Wave 6 (`v4.5` + `mfams_fastcore v0.9.0`) Comprehensive Verification Suite (21st Suite):
  1. Workstream A: `0.000000` Rust/Python parity on `FastDeciCentBook.queue_ahead_contracts`
     (`YES` bid `s > s0`, `YES` ask `s < s0`, ex-self `own_resting_at_price`, unsynced `0.0`,
     FFI `NaN`/`Inf`/negative bounds) and fused zero-dict `evaluate_queue_hazard_ev` vs.
     `fast_maker_queue_fill_hazard` + `L2OrderBook.evaluate_maker_queue_hazard` (including
     `0.0c` / `100.0c` boundary map handling & `benchmark_fastcore`).
  2. Workstream B: Closed-loop maker queue-hazard shield in `Pod6AltDataAndCliffMaker`
     (`enable_queue_hazard_shield=True`) and `LipQueueShieldedMakerStrategy`
     (`enable_queue_hazard_ev_shield=True`) — full clip on calm `VPIN`, `1c`/`1`-tick passive
     retreat + `50%` `mod 4` clip step-down under moderate queue toxicity, and immediate
     quote cancel (`POD6_QUEUE_HAZARD_SHIELD` / `LIP_QUEUE_HAZARD_SHIELD`) under toxic sweeps.
  3. Workstream C: `AutonomousShadowDesk` online Platt–PAVA pod recalibration (`>= 8` resolved
     forecasts -> `online_calibrations_applied > 0`, Hessian `H^{-1}` + `REL` epistemic SE
     inflation, `murphy_calibration` & `pod_murphy_by_strategy`), `enforce_murphy_promotion_gate`
     passing calibrated forecasts while blocking inverted forecasts, and all Wave 4–6
     documentation & repository invariants (`len(edge_finder.__all__) == 227`, `ui/index.html:874`).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import math
import re
import tempfile
import unittest

import edge_finder
from edge_finder.bus import UnifiedEventBus
from edge_finder.fastcore_bridge import (
    FASTCORE_NATIVE_ACTIVE,
    FASTCORE_VERSION,
    FastDeciCentBook,
    FastDeciCentBookPy,
    _native_fastcore,
    benchmark_fastcore,
    fast_maker_queue_fill_hazard,
)
from edge_finder.lip_rebate_maker import (
    LipProgramParams,
    LipQueueShieldedMakerStrategy,
    MakerRebateRegime,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TelemetryEvent,
    Venue,
)
from edge_finder.orderbook import L2OrderBook, SingleMarketState
from edge_finder.pod_runners import Pod6AltDataAndCliffMaker
from edge_finder.risk_guardian import RiskGuardian
from edge_finder.shadow_desk import (
    AutonomousShadowDesk,
    ShadowSessionConfig,
    build_default_shadow_snapshot,
)
from edge_finder.storage import LedgerStore, PortfolioLedger

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWorkstreamAFusedBitsetQueueHazardParity(unittest.TestCase):
    """Verifies `mfams_fastcore v0.9.0` bitset `queue_ahead_contracts` & `evaluate_queue_hazard_ev`."""

    def test_bitset_queue_ahead_yes_bid_ask_ex_self_and_ffi_bounds(self) -> None:
        self.assertTrue(FASTCORE_VERSION.startswith(("0.8.0", "0.9.0")))
        bench = benchmark_fastcore(iterations=200)
        self.assertIn("queue_hazard_book_ns_per_eval", bench)
        self.assertEqual(bench["parity_max_abs_diff"], 0.0)

        # 1. Unsynced book returns 0.0 while still rejecting malformed inputs
        fb_unsynced = FastDeciCentBook("KXTEST-UNSYNC", "KALSHI")
        self.assertEqual(fb_unsynced.queue_ahead_contracts(True, 50.0, 0.0), 0.0)
        self.assertEqual(fb_unsynced.queue_ahead_contracts(False, 50.0, 0.0), 0.0)

        for bad_px, bad_own in (
            (float("nan"), 0.0),
            (float("inf"), 0.0),
            (float("-inf"), 0.0),
            (1e308, 0.0),
            (50.0, -0.01),
            (50.0, float("nan")),
            (50.0, float("inf")),
            (50.0, 1e15),
        ):
            with self.assertRaises(ValueError):
                fb_unsynced.queue_ahead_contracts(True, bad_px, bad_own)

        for bad_hz in (
            (True, 50.0, 0.0, 0.0, 10.0, 3.0),
            (True, 50.0, 0.0, -4.0, 10.0, 3.0),
            (True, 50.0, 0.0, 10.0, 0.0, 3.0),
            (True, 50.0, 0.0, 10.0, 10.0, -1.0),
            (True, float("nan"), 0.0, 10.0, 10.0, 3.0),
            (True, 50.0, -2.0, 10.0, 10.0, 3.0),
        ):
            with self.assertRaises(ValueError):
                fb_unsynced.evaluate_queue_hazard_ev(*bad_hz)

        # 2. Multi-word `[u64; 157]` bitset across sub-penny, deci-cent, and integer levels
        bids = [
            (54.3, 35.0),
            (53.0, 50.0),
            (52.0, 40.0),
            (47.0, 28.0),
            (9.7, 120.0),
            (0.25, 90.0),
        ]
        asks = [
            (55.2, 30.0),
            (56.0, 45.0),
            (58.0, 60.0),
            (63.5, 80.0),
            (90.4, 110.0),
            (99.75, 150.0),
        ]
        fb_active = FastDeciCentBook("KXTEST-SYNC", "KALSHI")
        fb_py = FastDeciCentBookPy("KXTEST-SYNC", "KALSHI")
        fb_active.apply_snapshot(bids, asks, 1, 1_700_000_000_000, 1_000)
        fb_py.apply_snapshot(bids, asks, 1, 1_700_000_000_000, 1_000)

        native_902 = (
            FASTCORE_NATIVE_ACTIVE
            and int(getattr(_native_fastcore, "FASTCORE_ABI_REV", 0) or 0) >= 902
            and hasattr(_native_fastcore.FastDeciCentBook, "evaluate_queue_hazard_ev")
        )
        fb_nat = None
        if native_902:
            fb_nat = _native_fastcore.FastDeciCentBook("KXTEST-SYNC", "KALSHI")
            fb_nat.apply_snapshot(bids, asks, 1, 1_700_000_000_000, 1_000)

        expected_cases = [
            (True, 52.0, 0.0, 125.0),
            (True, 52.0, 16.0, 109.0),
            (True, 52.0, 999.0, 85.0),
            (True, 0.25, 10.0, 353.0),
            (True, 55.0, 0.0, 0.0),
            (True, 0.0, 0.0, 363.0),
            (True, 100.0, 0.0, 0.0),
            (False, 58.0, 0.0, 135.0),
            (False, 58.0, 24.0, 111.0),
            (False, 99.75, 50.0, 425.0),
            (False, 54.0, 0.0, 0.0),
            (False, 0.0, 0.0, 0.0),
            (False, 100.0, 0.0, 475.0),
        ]
        for is_bid, px, own, exp_qa in expected_cases:
            qa_act = fb_active.queue_ahead_contracts(is_bid, px, own)
            qa_py = fb_py.queue_ahead_contracts(is_bid, px, own)
            self.assertEqual(qa_act, exp_qa)
            self.assertEqual(qa_act, qa_py)
            if fb_nat is not None:
                self.assertEqual(fb_nat.queue_ahead_contracts(is_bid, px, own), exp_qa)

        # (a) Round-2: Phantom self-shield elimination when retreating 50.0c -> 49.0c (own_resting_price_cents=50.0)
        fb_ret = FastDeciCentBook("KXTEST-RETREAT", "KALSHI")
        fb_ret_py = FastDeciCentBookPy("KXTEST-RETREAT", "KALSHI")
        fb_ret.apply_snapshot([(50.0, 20.0), (49.0, 10.0)], [(52.0, 25.0), (53.0, 15.0)], 1, 1_000, 1_000)
        fb_ret_py.apply_snapshot([(50.0, 20.0), (49.0, 10.0)], [(52.0, 25.0), (53.0, 15.0)], 1, 1_000, 1_000)
        ob_ret = L2OrderBook("KXTEST-RETREAT", Venue.KALSHI)
        ob_ret.apply_snapshot(
            L2SnapshotEvent(
                pair_id="KXTEST-RETREAT",
                venue=Venue.KALSHI,
                yes_bids=((50.0, 20.0), (49.0, 10.0)),
                yes_asks=((52.0, 25.0), (53.0, 15.0)),
                exchange_ts_ms=1_000,
                recv_ns=1_000,
                seq=1,
            )
        )
        self.assertEqual(fb_ret.queue_ahead_contracts(True, 49.0, 20.0, 50.0), 10.0)
        self.assertEqual(fb_ret_py.queue_ahead_contracts(True, 49.0, 20.0, 50.0), 10.0)
        self.assertEqual(
            ob_ret.queue_ahead_contracts(OrderSide.YES, 49.0, 20.0, own_resting_price_cents=50.0),
            10.0,
        )
        self.assertEqual(fb_ret.queue_ahead_contracts(False, 53.0, 25.0, 52.0), 15.0)
        self.assertEqual(fb_ret_py.queue_ahead_contracts(False, 53.0, 25.0, 52.0), 15.0)
        self.assertEqual(
            ob_ret.queue_ahead_contracts(OrderSide.NO, 47.0, 25.0, own_resting_price_cents=48.0),
            15.0,
        )

    def test_fused_evaluate_queue_hazard_ev_and_l2_orderbook_zero_diff_parity(self) -> None:
        book = L2OrderBook("KXHURCAT-PARITY", Venue.KALSHI)
        book.apply_snapshot(
            L2SnapshotEvent(
                pair_id="KXHURCAT-PARITY",
                venue=Venue.KALSHI,
                yes_bids=((54.0, 60.0), (52.5, 85.0), (49.0, 25_000.0)),
                yes_asks=((56.0, 40.0), (58.0, 75.0), (62.0, 30_000.0)),
                exchange_ts_ms=1_700_000_000_000,
                recv_ns=1_000_000,
                seq=1,
            )
        )
        fb_py = FastDeciCentBookPy("KXHURCAT-PARITY", "KALSHI")
        fb_py.apply_snapshot(
            [(54.0, 60.0), (52.5, 85.0), (49.0, 25_000.0)],
            [(56.0, 40.0), (58.0, 75.0), (62.0, 30_000.0)],
            1,
            1_700_000_000_000,
            1_000_000,
        )

        # NO side at 42.0c maps to YES Ask at 58.0c -> 40.0 ahead at 56.0c + (75.0 - 15.0) = 100.0
        self.assertEqual(book.queue_ahead_contracts(OrderSide.NO, 42.0, 15.0), 100.0)
        self.assertEqual(book.queue_ahead_contracts(OrderSide.YES, 52.5, 25.0), 120.0)

        param_vectors = [
            (OrderSide.YES, 52.5, 25.0, 16.0, 25.0, 4.5, 0.8, 0.5, 0.22, 0.55, 2.0, 2.4, 0.0, 0.0, 3.8),
            (OrderSide.YES, 49.0, 0.0, 32.0, 15.0, 12.0, 2.0, 0.5, 0.82, 0.55, 2.5, 1.8, 0.25, 0.1, 4.5),
            (OrderSide.NO, 42.0, 15.0, 20.0, 30.0, 5.0, 0.6, 0.5, 0.40, 0.55, 2.0, 2.1, 0.30, 0.0, 3.5),
            (OrderSide.NO, 38.0, 0.0, 12.0, 60.0, 0.0, 3.0, 0.5, 0.30, 0.55, 2.0, 2.0, 0.0, 0.0, 3.5),
        ]
        for (
            side,
            lim_px,
            own_c,
            ord_c,
            tau,
            lam_u,
            lam_c,
            eta,
            vp,
            vw,
            psi,
            edge_c,
            reb_c,
            fee_c,
            jmp_c,
        ) in param_vectors:
            is_yes = side == OrderSide.YES
            yes_px = lim_px if is_yes else round(100.0 - lim_px, 2)
            ev_book = book.evaluate_maker_queue_hazard(
                side,
                lim_px,
                ord_c,
                horizon_sec=tau,
                uninformed_rate_per_sec=lam_u,
                own_resting_contracts=own_c,
                cancel_rate_per_sec=lam_c,
                ck_depletion_eta=eta,
                vpin=vp,
                vpin_warn_threshold=vw,
                toxic_arrival_psi=psi,
                gross_edge_or_half_spread_cents=edge_c,
                maker_rebate_cents=reb_c,
                maker_fee_cents=fee_c,
                toxic_jump_cents=jmp_c,
            )
            tup_py = fb_py.evaluate_queue_hazard_ev(
                is_yes,
                yes_px,
                own_c,
                ord_c,
                tau,
                lam_u,
                lam_c,
                eta,
                vp,
                vw,
                psi,
                edge_c,
                reb_c,
                fee_c,
                jmp_c,
            )
            standalone = fast_maker_queue_fill_hazard(
                queue_ahead_contracts=tup_py[0],
                order_contracts=ord_c,
                horizon_sec=tau,
                uninformed_rate_per_sec=lam_u,
                cancel_rate_per_sec=lam_c,
                ck_depletion_eta=eta,
                vpin=vp,
                vpin_warn_threshold=vw,
                toxic_arrival_psi=psi,
                half_spread_cents=edge_c,
                maker_rebate_cents=reb_c,
                maker_fee_cents=fee_c,
                toxic_jump_cents=jmp_c,
            )
            self.assertEqual(ev_book["queue_ahead_contracts"], tup_py[0])
            self.assertEqual(ev_book["fill_prob"], tup_py[1])
            self.assertEqual(ev_book["toxic_fill_share"], tup_py[2])
            self.assertEqual(ev_book["expected_net_ev_cents_per_ct"], tup_py[3])
            self.assertEqual(ev_book["should_quote"], tup_py[4])
            self.assertEqual(ev_book["fill_prob"], standalone["fill_prob"])
            self.assertEqual(ev_book["toxic_fill_share"], standalone["toxic_fill_share"])
            self.assertEqual(
                ev_book["expected_net_ev_cents_per_ct"],
                standalone["expected_net_ev_cents_per_ct"],
            )
            self.assertEqual(ev_book["should_quote"], standalone["should_quote"])

        # Zero uninformed flow with positive cancels must keep fill_prob == 0.0
        zero_flow = book.evaluate_maker_queue_hazard(
            OrderSide.NO, 38.0, 12.0, horizon_sec=60.0, uninformed_rate_per_sec=0.0, cancel_rate_per_sec=3.0
        )
        self.assertEqual(zero_flow["fill_prob"], 0.0)
        self.assertFalse(zero_flow["should_quote"])

        # Boundary dict accounting (`100.0c` bid / `0.0c` ask)
        book.apply_delta(
            L2DeltaEvent(
                pair_id="KXHURCAT-PARITY",
                venue=Venue.KALSHI,
                side=BookSide.BID,
                price_cents=100.0,
                new_size=12.0,
                is_absolute_size=True,
                exchange_ts_ms=1_700_000_000_100,
                recv_ns=2_000_000,
                seq=2,
            )
        )
        self.assertEqual(book.queue_ahead_contracts(OrderSide.YES, 54.0, 0.0), 72.0)


class TestWorkstreamBClosedLoopMakerQueueHazardShield(unittest.TestCase):
    """Tests `Pod6AltDataAndCliffMaker` & `LipQueueShieldedMakerStrategy` step-down and cancel shields."""

    def test_pod6_queue_hazard_shield_1c_mod4_stepdown_and_high_vpin_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pod6_qh.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=2_500.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio)
                sim.attach_to_bus()
                guardian = RiskGuardian(inner_broker=sim, bus=bus, portfolio=portfolio)
                guardian.attach_to_bus()

                sm = SingleMarketState(
                    MarketInstrument(
                        market_id="KXMORTGAGE-26DEC-T650",
                        kalshi_ticker="KXMORTGAGE-26DEC-T650",
                        title="Freddie Mac 30Y >= 6.50%",
                        category="MACRO",
                        kalshi_multiplier=0.0,
                        venue=Venue.KALSHI,
                    )
                )
                bus.register_market(sm)

                pod6 = Pod6AltDataAndCliffMaker(
                    guardian,
                    portfolio,
                    max_clip_contracts=16,
                    min_maker_edge_cents=2.0,
                    enable_queue_hazard_shield=True,
                    queue_hazard_horizon_sec=30.0,
                    uninformed_rate_per_sec=3.5,
                    cancel_rate_per_sec=0.8,
                    toxic_jump_cents=4.5,
                )
                bus.subscribe_universal(pod6.on_event)

                async def _run_pod6_flow() -> None:
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            venue=Venue.KALSHI,
                            yes_bids=((47.0, 120.0), (46.0, 40.0)),
                            yes_asks=((48.0, 90.0),),
                            exchange_ts_ms=1_700_000_001_000,
                            recv_ns=10_000_000,
                            seq=1,
                        )
                    )
                    # 1. Calm VPIN (0.20) -> full 16-contract quote @ 47.0c
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            source="PMMS_LOCK_ORACLE",
                            observed_ts_ms=1_700_000_001_100,
                            published_ts_ms=1_700_000_001_150,
                            recv_ns=15_000_000,
                            payload={"fair_prob_yes": 0.492, "vpin": 0.20},
                        )
                    )
                    # Advance L2 clock past 50ms wire delay so order transitions PENDING_NEW -> RESTING
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            venue=Venue.KALSHI,
                            yes_bids=((47.0, 120.0), (46.0, 40.0)),
                            yes_asks=((48.0, 90.0),),
                            exchange_ts_ms=1_700_000_001_200,
                            recv_ns=80_000_000,
                            seq=2,
                        )
                    )
                    active_1 = sim.active_orders(pair_id="KXMORTGAGE-26DEC-T650")
                    self.assertEqual(len(active_1), 1)
                    self.assertEqual(active_1[0].limit_price_cents, 47.0)
                    self.assertEqual(active_1[0].remaining_contracts, 16)
                    self.assertEqual(pod6.queue_hazard_stepdowns, 0)
                    self.assertEqual(pod6.queue_hazard_blocks, 0)

                    # 2. Elevated VPIN (0.72): 47.0c net EV < 0, retreated 46.0c @ 8 cts (mod 4) net EV > 0!
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            source="PMMS_LOCK_ORACLE",
                            observed_ts_ms=1_700_000_001_300,
                            published_ts_ms=1_700_000_001_350,
                            recv_ns=120_000_000,
                            payload={"fair_prob_yes": 0.492, "vpin": 0.72},
                        )
                    )
                    # Advance L2 clock past 50ms amend wire flight so _pending_amends takes effect
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            venue=Venue.KALSHI,
                            yes_bids=((47.0, 120.0), (46.0, 40.0)),
                            yes_asks=((48.0, 90.0),),
                            exchange_ts_ms=1_700_000_001_400,
                            recv_ns=180_000_000,
                            seq=3,
                        )
                    )
                    active_2 = sim.active_orders(pair_id="KXMORTGAGE-26DEC-T650")
                    self.assertEqual(len(active_2), 1)
                    self.assertEqual(active_2[0].limit_price_cents, 46.0)
                    self.assertEqual(active_2[0].remaining_contracts, 8)
                    self.assertEqual(active_2[0].remaining_contracts % 4, 0)
                    self.assertEqual(pod6.queue_hazard_stepdowns, 1)
                    self.assertEqual(pod6.queue_hazard_blocks, 0)

                    # (b) Round-2: Partial fill (8 -> 6 remaining) MUST NOT trigger a FIFO-losing 6 -> 8 amend!
                    portfolio.record_fill(
                        order_id=active_2[0].order_id,
                        contracts=2,
                        fill_price_cents=46.0,
                        liquidity_role=LiquidityRole.MAKER,
                        fill_recv_ns=195_000_000,
                    )
                    self.assertEqual(active_2[0].remaining_contracts, 6)
                    amends_before_pf = pod6.orders_amended
                    stepdowns_before_pf = pod6.queue_hazard_stepdowns
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            source="PMMS_LOCK_ORACLE",
                            observed_ts_ms=1_700_000_001_420,
                            published_ts_ms=1_700_000_001_450,
                            recv_ns=210_000_000,
                            payload={"fair_prob_yes": 0.492, "vpin": 0.72},
                        )
                    )
                    self.assertEqual(active_2[0].remaining_contracts, 6)
                    self.assertEqual(pod6.orders_amended, amends_before_pf)
                    self.assertEqual(pod6.queue_hazard_stepdowns, stepdowns_before_pf)

                    # 3. Toxic VPIN sweep (0.95): even retreated 46.0c has net EV <= 0 -> cancels quote!
                    ord_before_cancel = active_2[0]
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            source="PMMS_LOCK_ORACLE",
                            observed_ts_ms=1_700_000_001_500,
                            published_ts_ms=1_700_000_001_550,
                            recv_ns=240_000_000,
                            payload={"fair_prob_yes": 0.492, "vpin": 0.95},
                        )
                    )
                    # Advance clock past cancel wire flight so cancel completes in SimulatedBroker
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXMORTGAGE-26DEC-T650",
                            venue=Venue.KALSHI,
                            yes_bids=((47.0, 120.0), (46.0, 40.0)),
                            yes_asks=((48.0, 90.0),),
                            exchange_ts_ms=1_700_000_001_700,
                            recv_ns=320_000_000,
                            seq=4,
                        )
                    )
                    self.assertEqual(sim.active_orders(pair_id="KXMORTGAGE-26DEC-T650"), [])
                    self.assertEqual(ord_before_cancel.status, OrderStatus.CANCELED)
                    self.assertEqual(ord_before_cancel.reject_reason, "POD6_QUEUE_HAZARD_SHIELD")
                    self.assertGreaterEqual(pod6.queue_hazard_blocks, 1)

                asyncio.run(_run_pod6_flow())
                portfolio.assert_double_entry_invariant()
            finally:
                store.close()

    def test_lip_queue_shielded_maker_ev_shield_stepdown_and_toxic_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "lip_qh.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=5_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio)
                sim.attach_to_bus()

                sm = SingleMarketState(
                    MarketInstrument(
                        market_id="KXAAAGAS-26DEC-T310",
                        kalshi_ticker="KXAAAGAS-26DEC-T310",
                        title="US Regular Gas >= $3.10",
                        category="MACRO",
                        kalshi_multiplier=0.0,
                        venue=Venue.KALSHI,
                    )
                )
                bus.register_market(sm)

                lip_strat = LipQueueShieldedMakerStrategy(
                    broker=sim,
                    portfolio=portfolio,
                    lip_params=LipProgramParams(target_size_contracts=500.0, daily_pool_usd=0.0),
                    regime=MakerRebateRegime.KALSHI_STANDARD_ZERO_FEE,
                    clip_contracts=16,
                    enforce_mod4_congruence=True,
                    enable_queue_hazard_ev_shield=True,
                    queue_hazard_horizon_sec=20.0,
                    uninformed_rate_per_sec=9.0,
                    toxic_jump_cents=4.2,
                )
                bus.subscribe_universal(lip_strat.on_event)

                async def _run_lip_flow() -> None:
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXAAAGAS-26DEC-T310",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 120.0), (48.0, 60.0)),
                            yes_asks=((51.0, 120.0), (52.0, 60.0)),
                            exchange_ts_ms=1_700_000_010_000,
                            recv_ns=10_000_000,
                            seq=1,
                        )
                    )
                    # Activate initial resting orders past wire flight
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXAAAGAS-26DEC-T310",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 120.0), (48.0, 60.0)),
                            yes_asks=((51.0, 120.0), (52.0, 60.0)),
                            exchange_ts_ms=1_700_000_010_100,
                            recv_ns=80_000_000,
                            seq=2,
                        )
                    )
                    init_orders = {
                        o.side: o for o in sim.active_orders(pair_id="KXAAAGAS-26DEC-T310")
                    }
                    self.assertEqual(len(init_orders), 2)
                    self.assertEqual(init_orders[OrderSide.YES].limit_price_cents, 48.0)
                    self.assertEqual(init_orders[OrderSide.YES].remaining_contracts, 16)
                    self.assertEqual(init_orders[OrderSide.NO].limit_price_cents, 48.0)
                    self.assertEqual(init_orders[OrderSide.NO].remaining_contracts, 16)

                    # Moderate VPIN (0.70) -> retreats 1 tick (48c -> 47c) & steps down 16 -> 8 cts
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXAAAGAS-26DEC-T310",
                            source="VPIN_TOXICITY",
                            observed_ts_ms=1_700_000_010_200,
                            published_ts_ms=1_700_000_010_250,
                            recv_ns=120_000_000,
                            payload={"vpin": 0.70},
                        )
                    )
                    # Advance L2 clock past 50ms amend wire flight so _pending_amends takes effect
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXAAAGAS-26DEC-T310",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 120.0), (48.0, 60.0)),
                            yes_asks=((51.0, 120.0), (52.0, 60.0)),
                            exchange_ts_ms=1_700_000_010_300,
                            recv_ns=180_000_000,
                            seq=3,
                        )
                    )
                    step_orders = {
                        o.side: o for o in sim.active_orders(pair_id="KXAAAGAS-26DEC-T310")
                    }
                    self.assertEqual(len(step_orders), 2)
                    self.assertEqual(step_orders[OrderSide.YES].limit_price_cents, 47.0)
                    self.assertEqual(step_orders[OrderSide.YES].remaining_contracts, 8)
                    self.assertEqual(step_orders[OrderSide.NO].limit_price_cents, 47.0)
                    self.assertEqual(step_orders[OrderSide.NO].remaining_contracts, 8)
                    self.assertEqual(lip_strat.queue_hazard_ev_stepdowns, 2)

                    # Partial fill (8 -> 6 remaining on both legs, net_inv == 0) must preserve FIFO and NOT amend 6 -> 8
                    portfolio.record_fill(
                        order_id=step_orders[OrderSide.YES].order_id,
                        contracts=2,
                        fill_price_cents=47.0,
                        liquidity_role=LiquidityRole.MAKER,
                        fill_recv_ns=195_000_000,
                    )
                    portfolio.record_fill(
                        order_id=step_orders[OrderSide.NO].order_id,
                        contracts=2,
                        fill_price_cents=47.0,
                        liquidity_role=LiquidityRole.MAKER,
                        fill_recv_ns=196_000_000,
                    )
                    amends_lip_before = lip_strat.orders_amended
                    stepdowns_lip_before = lip_strat.queue_hazard_ev_stepdowns
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXAAAGAS-26DEC-T310",
                            source="VPIN_TOXICITY",
                            observed_ts_ms=1_700_000_010_320,
                            published_ts_ms=1_700_000_010_350,
                            recv_ns=210_000_000,
                            payload={"vpin": 0.70},
                        )
                    )
                    self.assertEqual(step_orders[OrderSide.YES].remaining_contracts, 6)
                    self.assertEqual(step_orders[OrderSide.NO].remaining_contracts, 6)
                    self.assertEqual(lip_strat.orders_amended, amends_lip_before)
                    self.assertEqual(lip_strat.queue_hazard_ev_stepdowns, stepdowns_lip_before)

                    # Extreme VPIN (0.96) -> cancels both sides with LIP_QUEUE_HAZARD_SHIELD
                    yes_ord = step_orders[OrderSide.YES]
                    no_ord = step_orders[OrderSide.NO]
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXAAAGAS-26DEC-T310",
                            source="VPIN_TOXICITY",
                            observed_ts_ms=1_700_000_010_400,
                            published_ts_ms=1_700_000_010_450,
                            recv_ns=240_000_000,
                            payload={"vpin": 0.96},
                        )
                    )
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXAAAGAS-26DEC-T310",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 120.0), (48.0, 60.0)),
                            yes_asks=((51.0, 120.0), (52.0, 60.0)),
                            exchange_ts_ms=1_700_000_010_600,
                            recv_ns=320_000_000,
                            seq=4,
                        )
                    )
                    self.assertEqual(sim.active_orders(pair_id="KXAAAGAS-26DEC-T310"), [])
                    self.assertEqual(yes_ord.reject_reason, "LIP_QUEUE_HAZARD_SHIELD")
                    self.assertEqual(no_ord.reject_reason, "LIP_QUEUE_HAZARD_SHIELD")
                    self.assertGreaterEqual(lip_strat.queue_hazard_ev_blocks, 2)

                asyncio.run(_run_lip_flow())
                portfolio.assert_double_entry_invariant()
            finally:
                store.close()


class TestWorkstreamCShadowOnlineCalibrationMurphyGateAndInvariants(unittest.TestCase):
    """Tests `AutonomousShadowDesk` online pod calibration, Murphy gate, & Wave 4–6 invariants."""

    def test_shadow_desk_online_pod6_recalibration_and_murphy_promotion_gate(self) -> None:
        # Default shadow snapshot stays 100% compatible with Suites #1–#20 (7 gates, ready_for_canary=True)
        default_snap = build_default_shadow_snapshot(10_000.0)
        self.assertTrue(default_snap["report"]["readiness"]["ready_for_canary"])
        self.assertEqual(len(default_snap["report"]["readiness"]["checks"]), 7)

        # 1. Online Pod6 calibration after >= 8 resolved forecasts + passing Murphy promotion gate
        cfg_cal = ShadowSessionConfig(
            initial_cash_usd=5_000.0,
            enable_online_pod_calibration=True,
            calibration_min_resolved_samples=8,
            enforce_murphy_promotion_gate=True,
            max_murphy_reliability=0.040,
            min_murphy_brier_skill_score=0.0,
            murphy_gate_min_samples=6,
            pod6_queue_hazard_shield=True,
        )
        with AutonomousShadowDesk(config=cfg_cal) as desk:
            events = []
            for idx in range(10):
                pid = f"KXMORT-SHADOW-{idx:02d}"
                sm = SingleMarketState(
                    MarketInstrument(
                        market_id=pid,
                        kalshi_ticker=pid,
                        title=f"PMMS Lock Window #{idx}",
                        category="MACRO",
                        kalshi_multiplier=0.0,
                        venue=Venue.KALSHI,
                    )
                )
                desk.bus.register_market(sm)
                is_pos = idx % 2 == 1
                raw_p = 0.88 if is_pos else 0.12
                base_ms = 1_700_010_000_000 + idx * 10_000
                base_ns = (idx + 1) * 1_000_000_000
                events.extend(
                    [
                        L2SnapshotEvent(
                            pair_id=pid,
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 50.0),),
                            yes_asks=((51.0, 50.0),),
                            exchange_ts_ms=base_ms,
                            recv_ns=base_ns,
                            seq=1,
                        ),
                        TelemetryEvent(
                            pair_id=pid,
                            source="PMMS_LOCK_ORACLE",
                            observed_ts_ms=base_ms + 100,
                            published_ts_ms=base_ms + 150,
                            recv_ns=base_ns + 10_000_000,
                            payload={"fair_prob_yes": raw_p, "vpin": 0.20},
                        ),
                        ResolutionEvent(
                            pair_id=pid,
                            venue=Venue.KALSHI,
                            outcome_yes=1 if is_pos else 0,
                            close_ts_ms=base_ms + 2_000,
                            settlement_ts_ms=base_ms + 3_000,
                            recv_ns=base_ns + 200_000_000,
                        ),
                    ]
                )

            rep = asyncio.run(desk.run_recorded_session(events))
            self.assertIn("POD6_ALTDATA_CLIFF_MAKER", desk._pod_cal_models)
            self.assertGreaterEqual(rep.online_calibrations_applied, 2)
            self.assertIsNotNone(rep.murphy_calibration)
            self.assertGreaterEqual(int(rep.murphy_calibration["sample_count"]), 8)
            self.assertGreaterEqual(int(rep.murphy_calibration["distinct_pair_count"]), 8)
            self.assertIn("raw_reliability", rep.murphy_calibration)
            self.assertIn("raw_brier_skill_score", rep.murphy_calibration)
            self.assertIn("POD6_ALTDATA_CLIFF_MAKER", rep.pod_murphy_by_strategy or {})

            p_cal, sig_eff = desk.calibrate_pod_forecast("POD6_ALTDATA_CLIFF_MAKER", 0.90, 0.020)
            self.assertTrue(0.50 < p_cal < 0.99)
            self.assertGreater(sig_eff, 0.020)

            murphy_checks = [
                c for c in rep.readiness.checks if c.name == "murphy_forecast_reliability"
            ]
            self.assertEqual(len(murphy_checks), 1)
            self.assertTrue(murphy_checks[0].passed, msg=murphy_checks[0].observed)

        # 2. Inverted uncalibrated forecasts fail `murphy_forecast_reliability` gate
        cfg_inv = ShadowSessionConfig(
            initial_cash_usd=5_000.0,
            enable_online_pod_calibration=False,
            enforce_murphy_promotion_gate=True,
            max_murphy_reliability=0.040,
            min_murphy_brier_skill_score=0.0,
            murphy_gate_min_samples=6,
        )
        with AutonomousShadowDesk(config=cfg_inv) as desk_bad:
            for idx in range(8):
                pid = f"KXINV-{idx:02d}"
                outcome = 1 if idx >= 4 else 0
                bad_prob = 0.15 if outcome == 1 else 0.85
                desk_bad.store.log_pod_forecast(
                    pid, "POD_INVERTED_TEST", bad_prob, 0.50, 1_700_020_000_000 + idx * 1_000
                )
                desk_bad.store.score_pod_forecasts(pid, outcome)

            rep_bad = asyncio.run(desk_bad.run_recorded_session([]))
            bad_checks = [
                c for c in rep_bad.readiness.checks if c.name == "murphy_forecast_reliability"
            ]
            self.assertEqual(len(bad_checks), 1)
            self.assertFalse(bad_checks[0].passed)
            self.assertFalse(rep_bad.readiness.ready_for_canary)
            self.assertTrue(
                any("murphy_forecast_reliability" in r for r in rep_bad.readiness.blocking_reasons)
            )

        # 3. (c) Round-2: Single-class 8/8 (outcomes=[1]*8) MUST NOT activate model or side-flip raw_prob=0.30 > 0.50
        cfg_1cls = ShadowSessionConfig(
            initial_cash_usd=5_000.0,
            enable_online_pod_calibration=True,
            calibration_min_resolved_samples=8,
        )
        with AutonomousShadowDesk(config=cfg_1cls) as desk_1cls:
            one_cls_events = []
            for idx in range(8):
                pid = f"KXSINGLE-{idx:02d}"
                base_ms = 1_700_030_000_000 + idx * 5_000
                base_ns = (idx + 1) * 500_000_000
                desk_1cls.store.log_pod_forecast(
                    pid,
                    "POD6_ALTDATA_CLIFF_MAKER",
                    0.55 + 0.03 * idx,
                    0.50,
                    base_ms + 100,
                )
                one_cls_events.append(
                    ResolutionEvent(
                        pair_id=pid,
                        venue=Venue.KALSHI,
                        outcome_yes=1,
                        close_ts_ms=base_ms + 1_000,
                        settlement_ts_ms=base_ms + 2_000,
                        recv_ns=base_ns + 100_000_000,
                    )
                )
            asyncio.run(desk_1cls.run_recorded_session(one_cls_events))
            self.assertNotIn("POD6_ALTDATA_CLIFF_MAKER", desk_1cls._pod_cal_models)
            p_bear, se_bear = desk_1cls.calibrate_pod_forecast(
                "POD6_ALTDATA_CLIFF_MAKER", 0.30, 0.025
            )
            self.assertEqual(p_bear, 0.30)
            self.assertLess(p_bear, 0.50)
            self.assertEqual(se_bear, 0.025)

        # 4. (d) Round-2: Duplicate forecasts on the same (strategy_id, pair_id) deduplicate to 1 trial per market
        with tempfile.TemporaryDirectory() as tmp_dup:
            dup_store = LedgerStore(Path(tmp_dup) / "dup_murphy.db")
            try:
                for step_i, pr_val in enumerate((0.52, 0.58, 0.63, 0.70, 0.78)):
                    dup_store.log_pod_forecast(
                        "KXDUP-01", "POD6_ALTDATA_CLIFF_MAKER", pr_val, 0.50, 1_700_040_000_000 + step_i * 100
                    )
                for step_i, pr_val in enumerate((0.45, 0.35, 0.28, 0.20)):
                    dup_store.log_pod_forecast(
                        "KXDUP-02", "POD6_ALTDATA_CLIFF_MAKER", pr_val, 0.50, 1_700_040_010_000 + step_i * 100
                    )
                dup_store.score_pod_forecasts("KXDUP-01", 1)
                dup_store.score_pod_forecasts("KXDUP-02", 0)

                with self.assertRaises(ValueError):
                    dup_store.log_pod_forecast("KXDUP-BAD", "POD6_ALTDATA_CLIFF_MAKER", float("nan"), 0.50, 100)
                with self.assertRaises(ValueError):
                    dup_store.log_pod_forecast("KXDUP-BAD", "POD6_ALTDATA_CLIFF_MAKER", True, 0.50, 100)  # type: ignore[arg-type]

                dedup_rows = dup_store.list_resolved_pod_forecasts(
                    strategy_id="POD6_ALTDATA_CLIFF_MAKER",
                    deduplicate_by_pair=True,
                )
                self.assertEqual(len(dedup_rows), 2)
                self.assertEqual([r["prob_yes"] for r in dedup_rows], [0.78, 0.20])

                m_dup = dup_store.compute_murphy_brier_decomposition(
                    strategy_id="POD6_ALTDATA_CLIFF_MAKER"
                )
                self.assertEqual(m_dup["sample_count"], 2)
                self.assertEqual(m_dup["distinct_pair_count"], 2)
                self.assertGreater(m_dup["raw_brier_skill_score"], 0.50)
            finally:
                dup_store.close()

    def test_wave4_to_wave6_documentation_and_package_invariants(self) -> None:
        # 1. Exact 227 package exports untouched
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)

        # 2. ui/index.html line 874 byte-identical, zero duplicate IDs, zero external CDNs
        ui_html = (REPO_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        ui_lines = ui_html.splitlines()
        self.assertEqual(
            ui_lines[873].strip(),
            '<span class="brand-title">Edge Finder <span style="font-size: 12px; font-weight: 600; color: var(--ink-3);">v4.0 · FastCore</span></span>',
        )
        all_ids = re.findall(r'\bid="([^"]+)"', ui_html)
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertIsNone(re.search(r'<(?:script|link)\b[^>]+https?://', ui_html, flags=re.IGNORECASE))

        # 3. README.md preserves Line 1 + v4.4/0.8.0 pins while documenting v4.5/0.9.0 & 21 suites
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        readme_lines = readme_txt.splitlines()
        self.assertEqual(
            readme_lines[0],
            "> **Where to Start (IC Voters · $100 Canary Operators · Student Analysts)**",
        )
        for token in (
            "v4.5",
            "0.9.0",
            "v4.4",
            "0.8.0",
            "test_v44_platt_pava_murphy_hazard.py",
            "test_v45_queue_shield_shadow_calibration.py",
            "21 Suites",
        ):
            self.assertIn(token, readme_txt)

        # 4. Cloud deployment runbook preserves v4.1/mfams-shared-net/8001 + documents Port 8000/8001 badges
        cloud_txt = (REPO_ROOT / "docs" / "CLOUD_DEPLOYMENT_US_EAST_1.md").read_text(encoding="utf-8")
        for token in (
            "v4.5",
            "0.9.0",
            "v4.1",
            "mfams-shared-net",
            "8001",
            "#topbar-reserve-chip",
            "#topbar-bss-chip",
            "#btn-topbar-kill-arm",
            "#floor-cushion-badge",
            "#recon-provenance-badge",
        ):
            self.assertIn(token, cloud_txt)

        # 5. Student guide, Playbooks, and Literature database Wave 4–6 sync
        student_txt = (REPO_ROOT / "docs" / "STUDENT_QUANT_FIELD_GUIDE.md").read_text(encoding="utf-8")
        for token in ("$100", "3.1b", "Example 14", "Example 15", "All 23", "#viz-niches"):
            self.assertIn(token, student_txt)

        playbooks_txt = (
            REPO_ROOT / "docs" / "QUANT_FIRM_PLAYBOOKS_AND_EXECUTION_RUNBOOK.md"
        ).read_text(encoding="utf-8")
        for token in ("Section 9", "Platt–PAVA & Murphy Calibration", "evaluate_queue_hazard_ev"):
            self.assertIn(token, playbooks_txt)

        lit_txt = (
            REPO_ROOT / "docs" / "QUANT_LITERATURE_AND_STRATEGY_DATABASE.md"
        ).read_text(encoding="utf-8")
        for token in (
            "74 Papers",
            "### 1H.",
            "Murphy",
            "Lin, Lin & Weng",
            "Ayer, Brunk",
            "Cody",
            "Engle & Granger",
            "Wald",
            "Mertens",
            "23 subcommands",
        ):
            self.assertIn(token, lit_txt)


if __name__ == "__main__":
    unittest.main()
