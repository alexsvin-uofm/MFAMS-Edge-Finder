# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // WAVE 3 SHADOW, COMPOUNDING & 0DTE TESTS   ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit tests verifying Wave 3 core engines:
  1. `edge_finder/shadow_desk.py`: `AutonomousShadowDesk` hazard filtering, multi-topology
     provisioning, `POLY_GLOBAL` Kalshi-pod isolation, `VPIN` spread widening & quote pulls,
     no-op amend suppression, zero-lookahead / sequence-gap gate failures, `KALSHI_DEMO`
     offline WS fill + REST reconciliation + `ResolutionEvent`, `run_live_session` `max_events`,
     Windows SQLite `db_path` cleanup, and `build_default_shadow_snapshot`.
  2. `edge_finder/compounding_sim.py`: `grossman_zhou_effective_fraction`,
     `maclean_first_passage_prob` (including L'Hopital & overflow bounds), two-pass Kyle-cap
     `waterfall_allocate` (`$2.5k`/`$25k`/`$100k` + FINRA Reg Notice `26-10` PDT toggle),
     `0.00 bps` `BankrollTierComparisonEngine` parity, closed-form medians, `P5..P95`
     monotonicity, failure-mode dominance, and `build_default_compounding_snapshot`.
  3. `edge_finder/equities_spillover.py`: `KXINX` vs. `SPXW` Breeden-Litzenberger digital
     wedge + `CrossAssetBasisEngine` skew parity + `GEX` regimes + non-monotone rejection,
     Lou-Polk-Skouras overnight/intraday decomposition, `MES`/`MNQ`/`MBT` micro-futures
     ORB sizing & friction gates, Kalshi macro-to-ETF betas, and `build_default_equities_snapshot`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from edge_finder.alpha_models import CrossAssetBasisEngine
from edge_finder.compounding_sim import (
    CompoundingConfig,
    ShortHorizonCompoundingOptimizer,
    _compute_tier_engine_parity,
    build_default_compounding_snapshot,
)
from edge_finder.equities_spillover import (
    EquitiesAnd0dteSpilloverEngine,
    MICRO_FUTURES_SPECS,
    build_default_equities_snapshot,
)
from edge_finder.live_ingestor import LiveIngestorSupervisor
from edge_finder.market_scanner import (
    RuleHazardBreakdown,
    ScannedMarketOpportunity,
    StrategyFamily,
)
from edge_finder.microstructure_toxicity import VpinEvaluation
from edge_finder.models import (
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    PositionRecord,
    PromotionStage,
    ResolutionEvent,
    TelemetryEvent,
    TimeInForce,
    Venue,
    BookSide,
)
from edge_finder.orderbook import SingleMarketState
from edge_finder.shadow_desk import (
    AutonomousShadowDesk,
    ShadowSessionConfig,
    build_default_shadow_snapshot,
)


def _make_opportunity(
    market_id: str,
    venue: str = "kalshi",
    hazard_score: float = 0.0,
    event_ticker: str = "",
    mutually_exclusive: bool = False,
    category: str = "OTHER",
    title: str = "Test Market",
) -> ScannedMarketOpportunity:
    action = (
        "REJECT_TRAP"
        if hazard_score >= 0.55
        else ("CAUTION_WIDEN" if hazard_score >= 0.25 else "ALLOW")
    )
    hz = RuleHazardBreakdown(
        hazard_score=hazard_score,
        timezone_mismatch_flag=False,
        strict_vs_inclusive_flag=False,
        oracle_twap_mismatch_flag=False,
        uma_dispute_exposure_flag=False,
        non_stemming_mention_flag=False,
        penalties={},
        warnings=(),
        recommended_action=action,
    )
    return ScannedMarketOpportunity(
        market_id=market_id,
        venue=venue,
        title=title,
        strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
        category=category,
        yes_bid_cents=46.0,
        yes_ask_cents=50.0,
        spread_cents=4.0,
        volume_contracts=1000.0,
        open_interest=500.0,
        is_combo_or_negrisk=False,
        mutually_exclusive_slate=mutually_exclusive,
        event_ticker=event_ticker,
        hazard=hz,
        gross_edge_bps=250.0,
        fee_bps=40.0,
        queue_decay_factor=0.90,
        adjusted_velocity_annual_pct=150.0,
        rank_score=80.0,
        notes="",
    )


class ShadowDeskUnitTests(unittest.TestCase):
    def test_config_validation_modes_and_numeric_bounds(self) -> None:
        cfg_default = ShadowSessionConfig()
        self.assertEqual(cfg_default.mode, PromotionStage.LIVE_SHADOW)
        self.assertEqual(cfg_default.initial_cash_usd, 10_000.0)
        self.assertEqual(cfg_default.max_hazard_score, 0.25)
        self.assertTrue(cfg_default.vpin_guard_enabled)
        self.assertEqual(cfg_default.max_events, 200)

        cfg_demo = ShadowSessionConfig(mode="kalshi_demo")  # type: ignore[arg-type]
        self.assertEqual(cfg_demo.mode, PromotionStage.KALSHI_DEMO)

        for bad_mode in (PromotionStage.BACKTEST, PromotionStage.MICRO_LIVE_CANARY, "INVALID_MODE"):
            with self.assertRaises(ValueError):
                ShadowSessionConfig(mode=bad_mode)  # type: ignore[arg-type]

        for bad_kwargs in (
            {"initial_cash_usd": 0.0},
            {"initial_cash_usd": -100.0},
            {"initial_cash_usd": float("nan")},
            {"max_hazard_score": -0.01},
            {"max_hazard_score": 1.01},
            {"max_hazard_score": float("inf")},
            {"max_events": 0},
        ):
            with self.assertRaises(ValueError):
                ShadowSessionConfig(**bad_kwargs)  # type: ignore[arg-type]

    def test_hazard_filtering_topology_provisioning_and_poly_isolation(self) -> None:
        mp = MatchedPair(
            pair_id="PAIR-CBB-1",
            title="Test CBB Pair",
            category="NCAAB",
            kalshi_ticker="KXCBB-1",
            poly_condition_id="0xpoly1",
            poly_yes_token_id="111",
            poly_no_token_id="112",
        )
        opps = [
            _make_opportunity("KXCBB-1", venue="kalshi", hazard_score=0.10, category="NCAAB"),
            _make_opportunity(
                "KXSLATE-LEG-1",
                venue="kalshi",
                hazard_score=0.25,
                event_ticker="EV-SHARED",
                mutually_exclusive=True,
                category="COUNTERS",
            ),
            _make_opportunity(
                "KXSLATE-LEG-2",
                venue="kalshi",
                hazard_score=0.15,
                event_ticker="EV-SHARED",
                mutually_exclusive=True,
                category="COUNTERS",
            ),
            _make_opportunity(
                "POLY-LEG-1",
                venue="poly_global",
                hazard_score=0.10,
                event_ticker="EV-SHARED",
                mutually_exclusive=True,
                category="OTHER",
            ),
            _make_opportunity(
                "POLY-LEG-2",
                venue="poly_global",
                hazard_score=0.10,
                event_ticker="EV-SHARED",
                mutually_exclusive=True,
                category="OTHER",
            ),
            _make_opportunity("POLY-SINGLE-1", venue="poly_global", hazard_score=0.05, category="NCAAB"),
            _make_opportunity("TRAP-HIGH-HAZARD", venue="kalshi", hazard_score=0.26, category="MACRO"),
        ]

        with AutonomousShadowDesk(matched_pairs=[mp]) as desk:
            prov = desk.provision_from_opportunities(opps)
            self.assertEqual(desk.discovered_count, 7)
            self.assertEqual(desk.admitted_count, 6)
            self.assertEqual(desk.rejected_hazard_count, 1)

            self.assertEqual(prov["cross_venue_pairs"], ["PAIR-CBB-1"])
            self.assertIn("EV-SHARED", prov["slates"])
            self.assertIn("POLY_GLOBAL:EV-SHARED", prov["slates"])
            self.assertIn("POLY-SINGLE-1", prov["single_markets"])
            self.assertNotIn("TRAP-HIGH-HAZARD", desk.bus.single_markets)

            # Non-Kalshi SingleMarketState must be isolated from Kalshi-only pods (Pod2/Pod3/Pod5)
            poly_sm = desk.bus.single_markets["POLY-SINGLE-1"]
            snap_poly = L2SnapshotEvent(
                pair_id="POLY-SINGLE-1",
                venue=Venue.POLY_GLOBAL,
                yes_bids=((49.0, 100.0),),
                yes_asks=((53.0, 100.0),),
                exchange_ts_ms=1_764_000_000_000,
                recv_ns=1_764_000_000_000_000_000,
            )
            asyncio.run(desk.bus.publish(snap_poly))
            self.assertEqual(poly_sm.instrument.venue, Venue.POLY_GLOBAL)
            self.assertEqual(desk.pod2.maker_quotes_posted, 0)
            self.assertEqual(len(desk.portfolio.orders), 0)

    def test_vpin_widening_noop_amend_suppression_and_pull_quotes(self) -> None:
        with AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0)) as desk:
            inst = MarketInstrument(
                market_id="KXMKT-VPIN",
                kalshi_ticker="KXMKT-VPIN",
                title="Test VPIN Market",
                category="OTHER",
                venue=Venue.KALSHI,
            )
            sm = SingleMarketState(inst)
            desk.bus.register_market(sm)
            desk.portfolio.register_fee_pair(inst.as_matched_pair())

            t0_ms = 1_764_000_000_000
            t0_ns = t0_ms * 1_000_000
            asyncio.run(
                desk.bus.publish(
                    L2SnapshotEvent(
                        pair_id="KXMKT-VPIN",
                        venue=Venue.KALSHI,
                        yes_bids=((48.0, 100.0),),
                        yes_asks=((52.0, 100.0),),
                        exchange_ts_ms=t0_ms,
                        recv_ns=t0_ns,
                        seq=1,
                    )
                )
            )

            widen_eval = VpinEvaluation(
                vpin=0.62,
                vpin_cdf=0.92,
                alert_level="WIDEN_SPREADS",
                spread_multiplier=2.1,
                should_pull_quotes=False,
                bucket_count=10,
                window_n=10,
                sigma_dp=0.5,
                classification_mode="bvc",
            )
            mult = desk.route_vpin_update("KXMKT-VPIN", widen_eval, now_ns=t0_ns + 1_000_000)
            self.assertAlmostEqual(mult, 2.1, places=6)
            self.assertIn("VPIN_TOXICITY", sm.latest_telemetry)

            intent = OrderIntent(
                client_order_id="vpin-widen-1",
                strategy_id="TEST_MAKER",
                pair_id="KXMKT-VPIN",
                kalshi_ticker="KXMKT-VPIN",
                venue=Venue.KALSHI,
                action=OrderAction.BUY,
                side=OrderSide.YES,
                limit_price_cents=49.0,
                contracts=10,
                tif=TimeInForce.GTC,
                post_only=True,
                submitted_recv_ns=t0_ns + 2_000_000,
            )
            order = desk.widen_proxy.submit_order(intent, now_ns=t0_ns + 2_000_000)
            self.assertEqual(order.status, OrderStatus.RESTING)
            self.assertGreaterEqual(desk.widen_proxy.widen_adjustments, 1)
            self.assertLess(order.limit_price_cents, 49.0)

            # No-op amend with identical target price and contract count should be suppressed cleanly
            adj_before = desk.widen_proxy.widen_adjustments
            same_order = desk.widen_proxy.amend_order(
                order.order_id,
                new_limit_price_cents=49.0,
                new_total_contracts=order.requested_contracts,
                now_ns=t0_ns + 3_000_000,
            )
            self.assertIs(same_order, order)
            self.assertEqual(desk.widen_proxy.widen_adjustments, adj_before)

            # Critical VPIN triggers PULL_QUOTES cancellation
            pull_eval = VpinEvaluation(
                vpin=0.82,
                vpin_cdf=0.97,
                alert_level="PULL_QUOTES",
                spread_multiplier=3.5,
                should_pull_quotes=True,
                bucket_count=11,
                window_n=10,
                sigma_dp=0.5,
                classification_mode="bvc",
            )
            desk.route_vpin_update("KXMKT-VPIN", pull_eval, now_ns=t0_ns + 4_000_000)
            self.assertEqual(order.status, OrderStatus.CANCELED)
            self.assertGreaterEqual(desk.guardian.vpin_pulls, 1)

    def test_zero_lookahead_and_sequence_gap_readiness_failures(self) -> None:
        # 1. Lookahead violation blocks canary readiness
        with AutonomousShadowDesk() as desk_la:
            tel = TelemetryEvent(
                pair_id="*",
                source="TEST_ORACLE",
                observed_ts_ms=10_000,
                published_ts_ms=10_000,
                recv_ns=10_000_000_000,
                payload={"x": 1},
            )
            object.__setattr__(tel, "published_ts_ms", 9_500)
            rep_la = asyncio.run(desk_la.run_recorded_session([tel]))
            self.assertEqual(rep_la.lookahead_violations, 1)
            self.assertFalse(rep_la.readiness.ready_for_canary)
            checks_la = {c.name: c for c in rep_la.readiness.checks}
            self.assertFalse(checks_la["zero_lookahead_invariance"].passed)

        # 2. Sequence gap blocks canary readiness
        with AutonomousShadowDesk() as desk_seq:
            inst = MarketInstrument("KXGAP-1", "KXGAP-1", "Seq Gap Test", venue=Venue.KALSHI)
            desk_seq.bus.register_market(SingleMarketState(inst))
            desk_seq.portfolio.register_fee_pair(inst.as_matched_pair())
            t0_ms = 1_764_000_000_000
            t0_ns = t0_ms * 1_000_000
            rep_seq = asyncio.run(
                desk_seq.run_recorded_session(
                    [
                        L2SnapshotEvent(
                            pair_id="KXGAP-1",
                            venue=Venue.KALSHI,
                            yes_bids=((45.0, 50.0),),
                            yes_asks=((55.0, 50.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=t0_ns,
                            seq=1,
                        ),
                        L2DeltaEvent(
                            pair_id="KXGAP-1",
                            venue=Venue.KALSHI,
                            side=BookSide.BID,
                            price_cents=46.0,
                            new_size=10.0,
                            is_absolute_size=False,
                            exchange_ts_ms=t0_ms + 100,
                            recv_ns=t0_ns + 100_000_000,
                            seq=3,
                        ),
                    ]
                )
            )
            self.assertGreaterEqual(rep_seq.sequence_gaps, 1)
            self.assertFalse(rep_seq.readiness.ready_for_canary)
            checks_seq = {c.name: c for c in rep_seq.readiness.checks}
            self.assertFalse(checks_seq["sequence_integrity"].passed)

    def test_kalshi_demo_offline_ws_fill_reconciliation_and_resolution(self) -> None:
        with patch.dict(os.environ, {"KALSHI_DEMO_KEY_ID": "", "KALSHI_DEMO_PRIVATE_KEY_PATH": ""}):
            cfg = ShadowSessionConfig(
                mode=PromotionStage.KALSHI_DEMO,
                initial_cash_usd=5_000.0,
                order_group_id="DEMO-GRP-1",
            )
            with AutonomousShadowDesk(cfg) as desk:
                self.assertIsNotNone(desk.kalshi_manager)
                inst = MarketInstrument(
                    market_id="KXDEMO-1",
                    kalshi_ticker="KXDEMO-1",
                    title="Demo Offline Test",
                    venue=Venue.KALSHI,
                )
                desk.bus.register_market(SingleMarketState(inst))
                desk.portfolio.register_fee_pair(inst.as_matched_pair())
                desk.kalshi_manager.register_ticker_mapping("KXDEMO-1", "KXDEMO-1")  # type: ignore[union-attr]

                t0_ms = 1_764_000_000_000
                t0_ns = t0_ms * 1_000_000
                asyncio.run(
                    desk.bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXDEMO-1",
                            venue=Venue.KALSHI,
                            yes_bids=((44.0, 100.0),),
                            yes_asks=((48.0, 100.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=t0_ns,
                            seq=1,
                        )
                    )
                )

                intent = OrderIntent(
                    client_order_id="demo-coid-1",
                    strategy_id="DEMO_TEST",
                    pair_id="KXDEMO-1",
                    kalshi_ticker="KXDEMO-1",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=45.0,
                    contracts=10,
                    tif=TimeInForce.GTC,
                    post_only=True,
                    submitted_recv_ns=t0_ns + 1_000_000,
                )
                order = desk.guardian.submit_order(intent, now_ns=t0_ns + 1_000_000)
                self.assertEqual(order.status, OrderStatus.RESTING)

                fill_frame = json.dumps(
                    {
                        "type": "fill",
                        "msg": {
                            "trade_id": "DEMO-FILL-1",
                            "order_id": order.order_id,
                            "client_order_id": order.client_order_id,
                            "count": 10,
                            "yes_price": 45,
                            "is_taker": False,
                        },
                    }
                )
                desk.kalshi_manager.ingest_private_ws_frame(fill_frame, now_ns=t0_ns + 2_000_000)  # type: ignore[union-attr]
                self.assertEqual(order.status, OrderStatus.FILLED)
                self.assertEqual(order.filled_contracts, 10)

                rec_report = desk.kalshi_manager.reconcile_from_rest()  # type: ignore[union-attr]
                self.assertTrue(rec_report.is_clean)

                res_ev = ResolutionEvent(
                    pair_id="KXDEMO-1",
                    venue=Venue.KALSHI,
                    outcome_yes=1,
                    close_ts_ms=t0_ms + 10_000,
                    settlement_ts_ms=t0_ms + 11_000,
                    recv_ns=t0_ns + 11_000_000_000,
                )
                rep = asyncio.run(desk.run_recorded_session([res_ev]))
                self.assertTrue(rep.double_entry_ok)
                self.assertGreater(rep.net_pnl_usd, 5.0)
                self.assertEqual(desk.store.list_positions(open_only=True), [])

    def test_run_live_session_max_events_and_windows_db_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "shadow_cleanup.db"
            cfg = ShadowSessionConfig(
                mode=PromotionStage.LIVE_SHADOW,
                initial_cash_usd=10_000.0,
                max_events=5,
                db_path=db_path,
            )
            with AutonomousShadowDesk(cfg) as desk:
                inst = MarketInstrument("KXLIVE-1", "KXLIVE-1", "Live Max Events", venue=Venue.KALSHI)
                desk.bus.register_market(SingleMarketState(inst))
                desk.portfolio.register_fee_pair(inst.as_matched_pair())
                sup = LiveIngestorSupervisor(pairs=[], bus=desk.bus, include_bus_markets=True)

                async def _kalshi_stream():
                    base_ms = 1_764_000_000_000
                    yield json.dumps(
                        {
                            "type": "orderbook_snapshot",
                            "seq": 1,
                            "msg": {
                                "market_ticker": "KXLIVE-1",
                                "yes_dollars_fp": [["0.4800", "100.00"]],
                                "no_dollars_fp": [["0.4800", "100.00"]],
                                "ts_ms": base_ms,
                            },
                        }
                    )
                    for idx in range(2, 25):
                        yield json.dumps(
                            {
                                "type": "orderbook_delta",
                                "seq": idx,
                                "msg": {
                                    "market_ticker": "KXLIVE-1",
                                    "side": "yes",
                                    "price_dollars": "0.4800",
                                    "delta_fp": "1.00",
                                    "ts_ms": base_ms + idx * 50,
                                },
                            }
                        )

                rep = asyncio.run(
                    desk.run_live_session(
                        sup,
                        kalshi_frames=_kalshi_stream(),
                        max_events=5,
                        timeout_sec=2.0,
                    )
                )
                self.assertEqual(rep.events_processed, 5)
                self.assertEqual(rep.sequence_gaps, 0)
            # Idempotent close check + file existence inside TemporaryDirectory cleanup
            desk.close()
            self.assertTrue(db_path.exists())

    def test_build_default_shadow_snapshot_bankrolls_and_strict_json(self) -> None:
        s100 = build_default_shadow_snapshot(100.0)
        s10k = build_default_shadow_snapshot(10_000.0)
        s25k = build_default_shadow_snapshot(25_000.0)
        snan = build_default_shadow_snapshot(float("nan"))

        json.dumps([s100, s10k, s25k, snan], allow_nan=False)
        self.assertEqual(s100["bankroll_usd"], 100.0)
        self.assertEqual(s10k["bankroll_usd"], 10_000.0)
        self.assertEqual(s25k["bankroll_usd"], 25_000.0)
        self.assertEqual(snan["bankroll_usd"], 10_000.0)

        for snap in (s100, s10k, s25k, snan):
            rep = snap["report"]
            self.assertTrue(rep["readiness"]["ready_for_canary"])
            self.assertTrue(rep["double_entry_ok"])
            self.assertEqual(rep["discovered_count"], 14)
            self.assertEqual(rep["admitted_count"], 11)
            self.assertEqual(rep["rejected_hazard_count"], 3)
            self.assertEqual(rep["events_processed"], 66)
            self.assertEqual(rep["sequence_gaps"], 0)
            self.assertEqual(rep["lookahead_violations"], 0)
            self.assertEqual(rep["orders_submitted"], 11)
            self.assertEqual(rep["fills_count"], 6)
            self.assertEqual(rep["vpin_pulls"], 1)
            self.assertGreater(rep["net_pnl_usd"], 0.0)
            self.assertEqual(rep["markout_10s_avg_bps"], 100.0)
            self.assertEqual(rep["markout_5m_avg_bps"], 1300.0)
            self.assertEqual(rep["completeness_signals_count"], 2)

            checks = {c["name"]: c for c in rep["readiness"]["checks"]}
            self.assertEqual(checks["execution_activity"]["observed"], "orders=11, fills=6")
            self.assertEqual(checks["vpin_toxic_flow_guard"]["observed"], "enabled=True, pulls=1, saves=2")

            pod = snap["pod_activity"]
            self.assertEqual(pod["pod1_dead_no_sweeps"], 1)
            self.assertEqual(pod["pod1_cluster_quotes_sent"], 1)
            self.assertEqual(pod["pod2_maker_quotes_posted"], 3)
            self.assertEqual(pod["pod2_maker_amends_sent"], 7)
            self.assertEqual(pod["pod3_false_morphology_blocks"], 1)
            self.assertEqual(pod["pod3_verified_yes_snipes"], 1)
            self.assertEqual(pod["pod3_silence_decay_quotes"], 2)
            self.assertEqual(pod["pod4_dead_temp_no_sweeps"], 1)
            self.assertEqual(pod["pod4_truncated_yes_entries"], 1)
            self.assertEqual(pod["pod5_twap_lockin_snipes"], 1)
            self.assertEqual(pod["pod5_monotonicity_arbs"], 0)
            self.assertEqual(pod["vpin_widen_adjustments"], 1)
            self.assertEqual(snap["equity"]["reserved_order_cash_usd"], 0.0)

        self.assertAlmostEqual(s100["report"]["fees_usd"], 0.0732, places=4)
        self.assertAlmostEqual(s100["report"]["net_pnl_usd"], 2.1568, places=4)
        self.assertAlmostEqual(s100["equity"]["total_equity_usd"], 102.1568, places=4)
        self.assertAlmostEqual(s10k["report"]["fees_usd"], 1.4599, places=4)
        self.assertAlmostEqual(s10k["report"]["net_pnl_usd"], 43.1401, places=4)
        self.assertAlmostEqual(s10k["equity"]["total_equity_usd"], 10043.1401, places=4)
        self.assertAlmostEqual(s25k["equity"]["total_equity_usd"], 25043.1401, places=4)

    def test_t5_04_offline_kalshi_demo_reconcile_dual_side_yes_no(self) -> None:
        """
        T5-04: Verifies both (a) authentic Kalshi clearinghouse netting via WS fills
        and (b) dual-side un-netted PositionRecord preservation (including YES == NO)
        in _OfflineKalshiDemoTransport & _OfflineDemoKalshiOrderManager.reconcile_from_rest.
        """
        with patch.dict(os.environ, {"KALSHI_DEMO_KEY_ID": "", "KALSHI_DEMO_PRIVATE_KEY_PATH": ""}):
            # (a) Authentic Kalshi clearinghouse netting via ingest_private_ws_frame
            cfg_net = ShadowSessionConfig(
                mode=PromotionStage.KALSHI_DEMO,
                initial_cash_usd=5_000.0,
                order_group_id="DEMO-GRP-NET",
            )
            desk_net = AutonomousShadowDesk(cfg_net)
            try:
                self.assertIsNotNone(desk_net.kalshi_manager)
                self.assertIsNotNone(desk_net.kalshi_client)
                inst_net = MarketInstrument(
                    market_id="KXDEMO-NET",
                    kalshi_ticker="KXDEMO-NET",
                    title="Kalshi Clearinghouse Netting Test",
                    venue=Venue.KALSHI,
                )
                desk_net.bus.register_market(SingleMarketState(inst_net))
                desk_net.portfolio.register_fee_pair(inst_net.as_matched_pair())
                desk_net.kalshi_manager.register_ticker_mapping("KXDEMO-NET", "KXDEMO-NET")  # type: ignore[union-attr]

                t0_ms = 1_764_000_000_000
                t0_ns = t0_ms * 1_000_000
                asyncio.run(
                    desk_net.bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXDEMO-NET",
                            venue=Venue.KALSHI,
                            yes_bids=((44.0, 100.0),),
                            yes_asks=((48.0, 100.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=t0_ns,
                            seq=1,
                        )
                    )
                )

                # BUY 10 YES @ 45c -> YES=10, NO=0
                yes_order = desk_net.guardian.submit_order(
                    OrderIntent(
                        client_order_id="demo-net-yes-1",
                        strategy_id="DEMO_NET",
                        pair_id="KXDEMO-NET",
                        kalshi_ticker="KXDEMO-NET",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=45.0,
                        contracts=10,
                        tif=TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=t0_ns + 1_000_000,
                    ),
                    now_ns=t0_ns + 1_000_000,
                )
                self.assertEqual(yes_order.status, OrderStatus.RESTING)
                desk_net.kalshi_manager.ingest_private_ws_frame(  # type: ignore[union-attr]
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "DEMO-NET-FILL-YES",
                                "order_id": yes_order.order_id,
                                "client_order_id": yes_order.client_order_id,
                                "count": 10,
                                "yes_price": 45,
                                "is_taker": False,
                            },
                        }
                    ),
                    now_ns=t0_ns + 2_000_000,
                )
                self.assertEqual(yes_order.status, OrderStatus.FILLED)

                # BUY 5 NO @ 45c -> nets 5 YES + 5 NO into cash, leaving YES=5, NO=0
                no_order_1 = desk_net.guardian.submit_order(
                    OrderIntent(
                        client_order_id="demo-net-no-1",
                        strategy_id="DEMO_NET",
                        pair_id="KXDEMO-NET",
                        kalshi_ticker="KXDEMO-NET",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.NO,
                        limit_price_cents=45.0,
                        contracts=5,
                        tif=TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=t0_ns + 3_000_000,
                    ),
                    now_ns=t0_ns + 3_000_000,
                )
                self.assertEqual(no_order_1.status, OrderStatus.RESTING)
                desk_net.kalshi_manager.ingest_private_ws_frame(  # type: ignore[union-attr]
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "DEMO-NET-FILL-NO-1",
                                "order_id": no_order_1.order_id,
                                "client_order_id": no_order_1.client_order_id,
                                "count": 5,
                                "no_price": 45,
                                "is_taker": False,
                            },
                        }
                    ),
                    now_ns=t0_ns + 4_000_000,
                )
                self.assertEqual(no_order_1.status, OrderStatus.FILLED)

                net_pos_1 = desk_net.kalshi_client.get_positions()["market_positions"][0]  # type: ignore[union-attr]
                self.assertEqual(net_pos_1["ticker"], "KXDEMO-NET")
                self.assertEqual(net_pos_1["yes_contracts"], 5)
                self.assertEqual(net_pos_1["no_contracts"], 0)
                self.assertEqual(net_pos_1["position"], 5)
                recon_net_1 = desk_net.kalshi_manager.reconcile_from_rest()  # type: ignore[union-attr]
                self.assertTrue(recon_net_1.is_clean)
                self.assertEqual(recon_net_1.position_mismatches, ())

                # BUY 5 more NO @ 45c -> nets remaining 5 YES to YES=0, NO=0 (market_positions == [])
                no_order_2 = desk_net.guardian.submit_order(
                    OrderIntent(
                        client_order_id="demo-net-no-2",
                        strategy_id="DEMO_NET",
                        pair_id="KXDEMO-NET",
                        kalshi_ticker="KXDEMO-NET",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.NO,
                        limit_price_cents=45.0,
                        contracts=5,
                        tif=TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=t0_ns + 5_000_000,
                    ),
                    now_ns=t0_ns + 5_000_000,
                )
                self.assertEqual(no_order_2.status, OrderStatus.RESTING)
                desk_net.kalshi_manager.ingest_private_ws_frame(  # type: ignore[union-attr]
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "DEMO-NET-FILL-NO-2",
                                "order_id": no_order_2.order_id,
                                "client_order_id": no_order_2.client_order_id,
                                "count": 5,
                                "no_price": 45,
                                "is_taker": False,
                            },
                        }
                    ),
                    now_ns=t0_ns + 6_000_000,
                )
                self.assertEqual(no_order_2.status, OrderStatus.FILLED)

                self.assertEqual(
                    desk_net.kalshi_client.get_positions()["market_positions"],  # type: ignore[union-attr]
                    [],
                )
                recon_net_2 = desk_net.kalshi_manager.reconcile_from_rest()  # type: ignore[union-attr]
                self.assertTrue(recon_net_2.is_clean)
                self.assertEqual(recon_net_2.position_mismatches, ())
                desk_net.portfolio.assert_double_entry_invariant()
            finally:
                desk_net.close()

            # (b) Dual-side un-netted PositionRecord preservation in _OfflineKalshiDemoTransport
            #     & _OfflineDemoKalshiOrderManager.reconcile_from_rest
            cfg_dual = ShadowSessionConfig(
                mode=PromotionStage.KALSHI_DEMO,
                initial_cash_usd=5_000.0,
                order_group_id="DEMO-GRP-DUAL",
            )
            desk_dual = AutonomousShadowDesk(cfg_dual)
            try:
                self.assertIsNotNone(desk_dual.kalshi_manager)
                self.assertIsNotNone(desk_dual.kalshi_client)
                inst_dual = MarketInstrument(
                    market_id="KXDEMO-DUAL",
                    kalshi_ticker="KXDEMO-DUAL",
                    title="Dual-Side Demo Reconciliation Test",
                    venue=Venue.KALSHI,
                )
                desk_dual.bus.register_market(SingleMarketState(inst_dual))
                desk_dual.portfolio.register_fee_pair(inst_dual.as_matched_pair())
                desk_dual.kalshi_manager.register_ticker_mapping("KXDEMO-DUAL", "KXDEMO-DUAL")  # type: ignore[union-attr]

                t1_ns = 1_764_000_100_000 * 1_000_000
                # Seed un-netted YES=10 (@ 45c -> $4.50) and NO=5 (@ 45c -> $2.25)
                desk_dual.portfolio.positions[(Venue.KALSHI, "KXDEMO-DUAL", OrderSide.YES)] = PositionRecord(
                    venue=Venue.KALSHI,
                    pair_id="KXDEMO-DUAL",
                    side=OrderSide.YES,
                    open_contracts=10,
                    avg_entry_cents=45.0,
                    cost_basis_usd=4.50,
                    updated_recv_ns=t1_ns,
                )
                desk_dual.portfolio.positions[(Venue.KALSHI, "KXDEMO-DUAL", OrderSide.NO)] = PositionRecord(
                    venue=Venue.KALSHI,
                    pair_id="KXDEMO-DUAL",
                    side=OrderSide.NO,
                    open_contracts=5,
                    avg_entry_cents=45.0,
                    cost_basis_usd=2.25,
                    updated_recv_ns=t1_ns,
                )
                desk_dual.portfolio.cash_usd = desk_dual.portfolio.initial_cash_usd - (4.50 + 2.25)
                self.assertAlmostEqual(desk_dual.portfolio.available_cash_usd, 4993.25, places=6)
                desk_dual.portfolio.assert_double_entry_invariant()

                mkt_pos_1 = desk_dual.kalshi_client.get_positions()["market_positions"]  # type: ignore[union-attr]
                self.assertEqual(len(mkt_pos_1), 1)
                pos_1 = mkt_pos_1[0]
                self.assertEqual(pos_1["ticker"], "KXDEMO-DUAL")
                self.assertEqual(pos_1["yes_contracts"], 10)
                self.assertEqual(pos_1["no_contracts"], 5)
                self.assertEqual(pos_1["position"], 5)
                recon_1 = desk_dual.kalshi_manager.reconcile_from_rest()  # type: ignore[union-attr]
                self.assertTrue(recon_1.is_clean)
                self.assertEqual(recon_1.position_mismatches, ())
                self.assertEqual(recon_1.orphan_exchange_order_ids, ())

                # Update to balanced dual-side YES=10, NO=10 (net position == 0, non-empty entry)
                desk_dual.portfolio.positions[(Venue.KALSHI, "KXDEMO-DUAL", OrderSide.NO)] = PositionRecord(
                    venue=Venue.KALSHI,
                    pair_id="KXDEMO-DUAL",
                    side=OrderSide.NO,
                    open_contracts=10,
                    avg_entry_cents=45.0,
                    cost_basis_usd=4.50,
                    updated_recv_ns=t1_ns + 1_000_000,
                )
                desk_dual.portfolio.cash_usd = desk_dual.portfolio.initial_cash_usd - (4.50 + 4.50)
                self.assertAlmostEqual(desk_dual.portfolio.available_cash_usd, 4991.00, places=6)
                desk_dual.portfolio.assert_double_entry_invariant()

                mkt_pos_2 = desk_dual.kalshi_client.get_positions()["market_positions"]  # type: ignore[union-attr]
                self.assertEqual(len(mkt_pos_2), 1)
                pos_2 = mkt_pos_2[0]
                self.assertEqual(pos_2["ticker"], "KXDEMO-DUAL")
                self.assertEqual(pos_2["yes_contracts"], 10)
                self.assertEqual(pos_2["no_contracts"], 10)
                self.assertEqual(pos_2["position"], 0)
                recon_2 = desk_dual.kalshi_manager.reconcile_from_rest()  # type: ignore[union-attr]
                self.assertTrue(recon_2.is_clean)
                self.assertEqual(recon_2.position_mismatches, ())
                self.assertEqual(recon_2.orphan_exchange_order_ids, ())
            finally:
                desk_dual.close()

    def test_t5_05_shadow_config_eager_vpin_validation(self) -> None:
        """T5-05: ShadowSessionConfig eagerly rejects invalid VPIN parameters in __post_init__."""
        for bad_kwargs in (
            {"vpin_bucket_volume": 0.0},
            {"vpin_bucket_volume": -10.0},
            {"vpin_bucket_volume": float("nan")},
            {"vpin_bucket_volume": True},
            {"vpin_window_n": 0},
            {"vpin_window_n": -2},
            {"vpin_window_n": True},
            {"vpin_classification_mode": "invalid_vpin_mode"},
        ):
            with self.assertRaises(ValueError):
                ShadowSessionConfig(**bad_kwargs)  # type: ignore[arg-type]


class CompoundingSimUnitTests(unittest.TestCase):
    def test_grossman_zhou_effective_fraction_exact_and_guards(self) -> None:
        gz = ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction
        self.assertAlmostEqual(gz(0.40, 0.0, kappa=0.25, max_allowed_dd=0.20), 0.10, places=10)
        self.assertAlmostEqual(gz(0.40, 0.10, kappa=0.25, max_allowed_dd=0.20), 0.05, places=10)
        self.assertEqual(gz(0.40, 0.20, kappa=0.25, max_allowed_dd=0.20), 0.0)
        self.assertEqual(gz(0.40, 0.25, kappa=0.25, max_allowed_dd=0.20), 0.0)
        self.assertAlmostEqual(gz(0.40, -0.05, kappa=0.25, max_allowed_dd=0.20), 0.10, places=10)

        for bad in (
            (float("nan"), 0.05, 0.25, 0.20),
            (0.40, float("inf"), 0.25, 0.20),
            (0.40, 0.05, float("-inf"), 0.20),
            (None, 0.05, 0.25, 0.20),
            (True, 0.05, 0.25, 0.20),
            (0.40, False, 0.25, 0.20),
            (0.40, 0.05, True, 0.20),
            (0.40, 0.05, 0.25, True),
            (-0.10, 0.05, 0.25, 0.20),
            (0.40, 0.05, 0.0, 0.20),
            (0.40, 0.05, 0.25, 0.0),
        ):
            self.assertEqual(gz(*bad), 0.0)  # type: ignore[arg-type]

    def test_maclean_first_passage_prob_analytical_lhopital_and_overflow_safe(self) -> None:
        mfp = ShortHorizonCompoundingOptimizer.maclean_first_passage_prob
        # g=0.05, var=0.10 -> theta=1.0, H=2, lam=0.5 -> (2 - 1)/(2 - 0.5) = 2/3
        self.assertAlmostEqual(mfp(0.05, math.sqrt(0.10), 2.0, 0.5), 2.0 / 3.0, places=6)
        # g=0 -> L'Hopital limit = -ln(0.5)/(ln(2)-ln(0.5)) = 0.5
        self.assertAlmostEqual(mfp(0.0, 0.20, 2.0, 0.5), 0.5, places=6)
        # Extreme theta overflow-proof checks
        p_hi = mfp(5.0, 0.05, 10.0, 0.5)
        p_lo = mfp(-5.0, 0.05, 10.0, 0.5)
        self.assertTrue(math.isfinite(p_hi) and 0.99 <= p_hi <= 1.0)
        self.assertTrue(math.isfinite(p_lo) and 0.0 <= p_lo <= 1e-6)
        self.assertEqual(mfp(0.10, 0.20, 1.0, 0.5), 1.0)
        self.assertEqual(mfp(0.10, 0.20, 2.0, 1.0), 0.0)
        self.assertEqual(mfp(True, 0.20, 2.0, 0.5), 0.0)  # type: ignore[arg-type]
        self.assertEqual(mfp(float("nan"), 0.20, 2.0, 0.5), 0.0)

    def test_waterfall_allocation_tiers_and_reg_notice_26_10_pdt_toggle(self) -> None:
        rows_2500 = {
            r["strategy_id"]: r
            for r in ShortHorizonCompoundingOptimizer.waterfall_allocate(2_500.0, 0.0)
        }
        self.assertAlmostEqual(rows_2500["KALSHI_NICHE_MAKER"]["allocated_usd"], 893.75, places=2)
        self.assertAlmostEqual(rows_2500["KALSHI_NICHE_MAKER"]["slippage_bps"], 18.86, places=2)
        self.assertAlmostEqual(rows_2500["KALSHI_NICHE_MAKER"]["net_edge_bps"], 479.14, places=2)
        self.assertAlmostEqual(rows_2500["CRYPTO_15M_MAKER_TWAP"]["allocated_usd"], 731.25, places=2)
        self.assertAlmostEqual(rows_2500["CRYPTO_15M_MAKER_TWAP"]["slippage_bps"], 20.49, places=2)
        self.assertAlmostEqual(rows_2500["CRYPTO_15M_MAKER_TWAP"]["net_edge_bps"], 309.51, places=2)
        self.assertFalse(rows_2500["EQUITY_EARNINGS_VRP_PEAD"]["eligible"])

        rows_25k = {
            r["strategy_id"]: r
            for r in ShortHorizonCompoundingOptimizer.waterfall_allocate(25_000.0, 0.0)
        }
        self.assertAlmostEqual(rows_25k["KALSHI_NICHE_MAKER"]["allocated_usd"], 8_937.50, places=2)
        self.assertAlmostEqual(rows_25k["CRYPTO_15M_MAKER_TWAP"]["allocated_usd"], 7_312.50, places=2)
        self.assertTrue(rows_25k["EQUITY_EARNINGS_VRP_PEAD"]["eligible"])

        rows_100k = {
            r["strategy_id"]: r
            for r in ShortHorizonCompoundingOptimizer.waterfall_allocate(100_000.0, 0.0)
        }
        self.assertAlmostEqual(rows_100k["EQUITY_EARNINGS_VRP_PEAD"]["allocated_usd"], 35_750.00, places=2)
        self.assertAlmostEqual(rows_100k["KALSHI_NICHE_MAKER"]["allocated_usd"], 28_000.00, places=2)
        self.assertTrue(rows_100k["KALSHI_NICHE_MAKER"]["saturated"])
        self.assertAlmostEqual(rows_100k["KALSHI_NICHE_MAKER"]["slippage_bps"], 45.00, places=2)
        self.assertAlmostEqual(rows_100k["KALSHI_NICHE_MAKER"]["net_edge_bps"], 453.00, places=2)
        self.assertAlmostEqual(rows_100k["CRYPTO_15M_MAKER_TWAP"]["allocated_usd"], 1_250.00, places=2)

        # FINRA Reg Notice 26-10 / SR-FINRA-2025-017 toggle unlocks EQUITY_EARNINGS_VRP_PEAD at $10k
        cfg_no_pdt = CompoundingConfig(starting_bankroll_usd=10_000.0, enforce_pdt_gate=False)
        rows_10k_relaxed = {
            r["strategy_id"]: r
            for r in ShortHorizonCompoundingOptimizer.waterfall_allocate(10_000.0, 0.0, cfg_no_pdt)
        }
        self.assertTrue(rows_10k_relaxed["EQUITY_EARNINGS_VRP_PEAD"]["eligible"])
        self.assertEqual(rows_10k_relaxed["EQUITY_EARNINGS_VRP_PEAD"]["required_pool_usd"], 5_000.0)

    def test_zero_bps_tier_engine_parity_across_bankrolls(self) -> None:
        for w in (50.0, 100.0, 749.99, 1_000.0, 2_500.0, 10_000.0, 25_000.0, 100_000.0):
            parity = _compute_tier_engine_parity(w)
            self.assertTrue(parity["exact_zero_bps_parity"], f"Parity mismatch at W=${w}: {parity}")
            self.assertEqual(parity["net_edge_bps_drift"], 0.0)
            self.assertEqual(parity["cagr_pct_drift"], 0.0)

    def test_closed_form_medians_quantiles_and_failure_mode_dominance(self) -> None:
        res_2500 = ShortHorizonCompoundingOptimizer.simulate(
            CompoundingConfig(starting_bankroll_usd=2_500.0)
        )
        h_2500 = {h.horizon_days: h for h in res_2500.horizons}
        self.assertAlmostEqual(h_2500[30].closed_form_median_usd, 2_615.57, places=2)
        self.assertAlmostEqual(h_2500[90].closed_form_median_usd, 2_862.97, places=2)
        self.assertAlmostEqual(h_2500[180].closed_form_median_usd, 3_278.65, places=2)
        self.assertAlmostEqual(h_2500[365].closed_form_median_usd, 4_332.32, places=2)

        for h in res_2500.horizons:
            self.assertLessEqual(h.p5_usd, h.p25_usd)
            self.assertLessEqual(h.p25_usd, h.p50_usd)
            self.assertLessEqual(h.p50_usd, h.p75_usd)
            self.assertLessEqual(h.p75_usd, h.p95_usd)

        res_25k = ShortHorizonCompoundingOptimizer.simulate(
            CompoundingConfig(starting_bankroll_usd=25_000.0)
        )
        self.assertAlmostEqual(
            {h.horizon_days: h for h in res_25k.horizons}[365].closed_form_median_usd,
            42_596.10,
            places=2,
        )
        res_100k = ShortHorizonCompoundingOptimizer.simulate(
            CompoundingConfig(starting_bankroll_usd=100_000.0)
        )
        self.assertAlmostEqual(
            {h.horizon_days: h for h in res_100k.horizons}[365].closed_form_median_usd,
            152_427.68,
            places=2,
        )

        fm = {row.strategy_id: row for row in res_2500.failure_modes}
        gz_row = fm["GZ_QUARTER_KELLY_MULTIPOD"]
        fk_row = fm["FULL_KELLY_1X"]
        taker_row = fm["NAIVE_15M_CRYPTO_TAKER"]
        dte_row = fm["UNCAPPED_0DTE_BUYER"]

        self.assertTrue(gz_row.is_recommended)
        self.assertLess(gz_row.dd_breach_prob, fk_row.dd_breach_prob)
        self.assertLess(gz_row.avg_max_dd_pct, fk_row.avg_max_dd_pct)
        self.assertGreater(gz_row.annual_log_growth_pct, 0.0)
        self.assertLess(taker_row.annual_log_growth_pct, 0.0)
        self.assertLess(dte_row.annual_log_growth_pct, 0.0)
        self.assertGreater(gz_row.p50_365d_usd, taker_row.p50_365d_usd)
        self.assertGreater(gz_row.p50_365d_usd, dte_row.p50_365d_usd)

    def test_build_default_compounding_snapshot_strict_json(self) -> None:
        s_def = build_default_compounding_snapshot()
        s_nan = build_default_compounding_snapshot(
            starting_bankroll_usd=float("nan"),
            max_allowed_dd=float("inf"),
            kappa=-1.0,
            enforce_pdt_gate=False,
        )
        json.dumps([s_def, s_nan], allow_nan=False)
        self.assertTrue(s_def["tier_engine_parity"]["exact_zero_bps_parity"])
        self.assertEqual(len(s_def["bankroll_grid"]), 5)
        self.assertEqual(s_nan["params"]["starting_bankroll_usd"], 2_500.0)
        self.assertEqual(s_nan["params"]["max_allowed_dd"], 0.20)
        self.assertEqual(s_nan["params"]["kappa"], 0.0)
        self.assertFalse(s_nan["params"]["enforce_pdt_gate"])


class EquitiesSpilloverUnitTests(unittest.TestCase):
    def test_kxinx_vs_spxw_breeden_litzenberger_gex_and_monotone_guard(self) -> None:
        pos = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=5.0,
            call_lower=12.10,
            call_upper=6.90,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.00025,
            kalshi_yes_bid_cents=46.0,
            kalshi_yes_ask_cents=48.0,
            dealer_net_gex_usd_per_1pct=850_000_000.0,
            dealer_charm_usd_per_hr=120_000_000.0,
        )
        self.assertTrue(pos.call_spread_monotone_ok)
        self.assertAlmostEqual(pos.p_spread, 0.520014, places=5)
        self.assertEqual(pos.gex_regime, "POSITIVE_GEX_PIN")
        self.assertEqual(pos.recommended_action, "BUY_KXINX_YES_TAKER")
        self.assertAlmostEqual(pos.best_net_edge_cents, 2.2542, places=4)

        f_spx = 6000.0 * math.exp(pos.risk_free_rate * pos.time_years)
        direct_b76 = CrossAssetBasisEngine.breeden_litzenberger_digital_call(
            forward_price=f_spx,
            strike=6000.0,
            time_years=pos.time_years,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.00025,
            risk_free_rate=0.0,
        )
        self.assertAlmostEqual(pos.p_black76_skew, direct_b76, places=6)

        neg = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6010.0,
            dk=5.0,
            call_lower=7.60,
            call_upper=4.00,
            iv_at_strike=0.18,
            d_iv_d_strike=-0.00025,
            kalshi_yes_bid_cents=37.0,
            kalshi_yes_ask_cents=39.0,
            dealer_net_gex_usd_per_1pct=-650_000_000.0,
            dealer_charm_usd_per_hr=-90_000_000.0,
        )
        self.assertEqual(neg.gex_regime, "NEGATIVE_GEX_CASCADE")
        self.assertEqual(neg.recommended_action, "HOLD_OFF_NEGATIVE_GEX_VOL_REGIME")
        self.assertEqual(neg.action_net_edge_cents, 0.0)

        non_mono = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=5.0,
            call_lower=5.0,
            call_upper=8.0,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.00025,
            kalshi_yes_bid_cents=46.0,
            kalshi_yes_ask_cents=48.0,
            dealer_net_gex_usd_per_1pct=500_000_000.0,
        )
        self.assertFalse(non_mono.call_spread_monotone_ok)
        self.assertEqual(non_mono.recommended_action, "REJECT_NON_MONOTONE_SPXW_SPREAD")
        self.assertEqual(non_mono.best_net_edge_cents, 0.0)
        self.assertEqual(non_mono.action_net_edge_cents, 0.0)

        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
                spot_spx=-6000.0,
                strike=6000.0,
                dk=5.0,
                call_lower=12.10,
                call_upper=6.90,
                iv_at_strike=0.16,
                d_iv_d_strike=-0.00025,
                kalshi_yes_bid_cents=46.0,
                kalshi_yes_ask_cents=48.0,
                dealer_net_gex_usd_per_1pct=100.0,
            )
        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
                spot_spx=6000.0,
                strike=6000.0,
                dk=5.0,
                call_lower=12.10,
                call_upper=6.90,
                iv_at_strike=0.16,
                d_iv_d_strike=-0.00025,
                kalshi_yes_bid_cents=52.0,
                kalshi_yes_ask_cents=48.0,
                dealer_net_gex_usd_per_1pct=100.0,
            )

    def test_overnight_vs_intraday_multiplicative_parity_regimes_and_clamping(self) -> None:
        sig = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
            prev_close=500.0,
            open_price=504.0,
            current_or_close=501.48,
            auction_imbalance_shares=450_000.0,
            avg_daily_volume_shares=50_000_000.0,
            trailing_20d_overnight_bps=12.0,
        )
        self.assertAlmostEqual((1.0 + sig.r_on) * (1.0 + sig.r_id) - 1.0, sig.r_total, places=6)
        self.assertEqual(sig.overnight_bps, 80.0)
        self.assertEqual(sig.intraday_bps, -50.0)
        self.assertEqual(sig.total_bps, 29.6)
        self.assertTrue(sig.is_tug_of_war_reversal)
        self.assertEqual(sig.expected_intraday_reversal_bps, -52.9)
        self.assertEqual(sig.regime, "TUG_OF_WAR_FADE_BEARISH")
        self.assertEqual(sig.direction, "SHORT_INTRADAY_FADE")

        bounce = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(100.0, 99.5, 99.7)
        self.assertEqual(bounce.regime, "TUG_OF_WAR_BOUNCE_BULLISH")
        self.assertEqual(bounce.direction, "LONG_INTRADAY_BOUNCE")

        aligned = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(100.0, 100.3, 100.6)
        self.assertEqual(aligned.regime, "ALIGNED_CONTINUATION")
        self.assertFalse(aligned.is_tug_of_war_reversal)

        adv_zero = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
            100.0, 100.0, 100.0, auction_imbalance_shares=1000.0, avg_daily_volume_shares=0.0
        )
        self.assertEqual(adv_zero.auction_imbalance_ratio, 0.0)

        adv_clamped = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
            100.0, 100.0, 100.0, auction_imbalance_shares=-500.0, avg_daily_volume_shares=100.0
        )
        self.assertEqual(adv_clamped.auction_imbalance_ratio, -1.0)

    def test_micro_futures_orb_mes_mnq_mbt_and_friction_gates(self) -> None:
        self.assertEqual(set(MICRO_FUTURES_SPECS.keys()), {"MES", "MNQ", "MBT"})

        mes = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            "MES", 6010.0, 6002.0, 6012.0, 60.0, 140.0, account_equity_usd=15_000.0
        )
        self.assertEqual(mes.verdict, "ENTER_LONG_ORB")
        self.assertEqual(mes.stop_distance_points, 6.0)
        self.assertEqual(mes.stop_usd_per_contract, 30.0)
        self.assertEqual(mes.round_turn_cost_per_contract_usd, 3.54)
        self.assertEqual(mes.contracts, 4)

        mnq = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            "MNQ", 21120.0, 21060.0, 21128.0, 280.0, 135.0, account_equity_usd=15_000.0
        )
        self.assertEqual(mnq.verdict, "ENTER_LONG_ORB")
        self.assertEqual(mnq.contracts, 2)

        mbt = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            "MBT", 95400.0, 94950.0, 94910.0, 3200.0, 120.0, account_equity_usd=15_000.0
        )
        self.assertEqual(mbt.verdict, "ENTER_SHORT_ORB")
        self.assertEqual(mbt.contracts, 4)

        low_rvol = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            "MES", 6010.0, 6002.0, 6012.0, 60.0, 85.0
        )
        self.assertEqual(low_rvol.verdict, "FILTERED_LOW_RVOL")
        self.assertEqual(low_rvol.contracts, 0)

        hi_fric = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            "MES", 6010.0, 6002.0, 6012.0, 10.0, 130.0, slippage_ticks=4.0
        )
        self.assertEqual(hi_fric.verdict, "PASS_FRICTION_EXCEEDS_STOP")
        self.assertEqual(hi_fric.contracts, 0)

    def test_kalshi_macro_to_etf_betas_regimes_clamping_and_antisymmetry(self) -> None:
        fed_pos = {
            x.etf_ticker: x
            for x in EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
                "KXFED-26DEC-T425", delta_prob=0.20, baseline_prob=0.50
            )
        }
        fed_neg = {
            x.etf_ticker: x
            for x in EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
                "KXFED-26DEC-T425", delta_prob=-0.20, baseline_prob=0.50
            )
        }
        self.assertEqual(fed_pos["TLT"].regime, "FED_POLICY")
        self.assertEqual(fed_pos["TLT"].expected_etf_move_bps, -28.0)
        for etf in ("TLT", "KRE", "IWM", "SMH"):
            self.assertAlmostEqual(
                fed_pos[etf].expected_etf_move_bps, -fed_neg[etf].expected_etf_move_bps, places=6
            )

        tariff = {
            x.etf_ticker: x
            for x in EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
                "TARIFF-CN-2026", delta_prob=0.30, baseline_prob=0.90
            )
        }
        self.assertEqual(tariff["SMH"].regime, "TARIFF_TRADE")
        self.assertEqual(tariff["SMH"].post_shock_prob, 1.0)
        self.assertAlmostEqual(tariff["SMH"].effective_delta_prob, 0.10, places=6)
        self.assertAlmostEqual(tariff["SMH"].expected_etf_move_bps, -18.0, places=4)

    def test_build_default_equities_snapshot_and_strict_json(self) -> None:
        s15 = build_default_equities_snapshot(15_000.0)
        s25 = build_default_equities_snapshot(25_000.0)
        snan = build_default_equities_snapshot(float("nan"))

        json.dumps([s15, s25, snan], allow_nan=False)
        self.assertFalse(s15["pdt_eligible"])
        self.assertTrue(s15["futures_margin_eligible"])
        self.assertTrue(s25["pdt_eligible"])
        self.assertEqual(snan["starting_equity_usd"], 15_000.0)
        self.assertEqual(s15["kxinx_spxw_wedge"]["recommended_action"], "BUY_KXINX_YES_TAKER")
        self.assertEqual(s15["micro_futures_orb"]["contracts"], 4)
        self.assertEqual(len(s15["etf_macro_spillover"]), 4)


if __name__ == "__main__":
    unittest.main()
