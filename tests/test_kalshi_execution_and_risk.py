# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // KALSHI V2 OMS, RISK GUARDIAN & POOL TESTS ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit & integration tests verifying Steps 2, 3, and 4:
  - Step 2: `Ed25519` REST signing with query stripping, `WriteTokenBucketScheduler`
    (`P0` emergency reserve + `>= 0.75c` hysteresis), `KalshiOrderManager` (`/portfolio/events/orders`,
    `/amend`, STP guard, private WS `"fill"` deduplication, `"order_group_updates"`, and REST
    reconciliation), and `PromotionStageController` 4-stage safety gate.
  - Step 3: `RiskGuardian` (`2.0%` market cap, `6.0%` slate cap, risk-reducing `SELL` exemption,
    `3.0%` daily MTM drawdown kill switch, NTM pin-risk pull, and `99c` auto-recycle).
  - Step 4: `LiquidityPoolArchitect` 3-tranche sizing, `2.16x` single-venue efficiency, and
    Cockpit UI v2.0 FastAPI `/api/pool` & `/api/kill-switch` routes.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from fastapi.testclient import TestClient

from edge_finder.bus import UnifiedEventBus
from edge_finder.kalshi_executor import (
    KalshiEnvironment,
    KalshiExecutionClient,
    KalshiOrderManager,
    PromotionStageController,
    WritePriority,
    WriteTokenBucketScheduler,
)
from edge_finder.liquidity_pool import LiquidityPoolArchitect
from edge_finder.live_ingestor import sign_kalshi_request_headers
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import (
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    PromotionStage,
    TimeInForce,
    Venue,
)
from edge_finder.orderbook import EventSlateState, SingleMarketState
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore, PortfolioLedger
from edge_finder.validator import BacktestValidator, EventClusterPnl


def _make_ed25519_pem() -> Tuple[ed25519.Ed25519PrivateKey, bytes]:
    priv = ed25519.Ed25519PrivateKey.generate()
    pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return priv, pem


class KalshiExecutionRiskAndPoolTests(unittest.TestCase):
    def test_write_token_bucket_priority_and_amend_hysteresis(self) -> None:
        sched = WriteTokenBucketScheduler(capacity_tokens=40.0, refill_tokens_per_sec=100.0, initial_ns=1_000)
        # P3_NEW_MAKER_QUOTE requires leaving 35 tokens floor -> only 0 P3 allowed at 40 tokens?
        # 40 - 10 = 30 < 35 -> throttled! While P1_IOC_SNIPE (floor 20) & P0_EMERGENCY_KILL (floor 0) succeed!
        self.assertFalse(sched.try_acquire(WritePriority.P3_NEW_MAKER_QUOTE, 1_000, 10.0))
        self.assertTrue(sched.try_acquire(WritePriority.P1_IOC_SNIPE, 1_000, 10.0))  # 30 left
        self.assertTrue(sched.try_acquire(WritePriority.P1_IOC_SNIPE, 1_000, 10.0))  # 20 left
        self.assertFalse(sched.try_acquire(WritePriority.P1_IOC_SNIPE, 1_000, 10.0))  # 20 reserved for P0!
        # Emergency kill switch STILL succeeds using the 20-token P0 reserve!
        self.assertTrue(sched.try_acquire(WritePriority.P0_EMERGENCY_KILL, 1_000, 10.0))

        # No-op and sub-0.75c quote micro-jitter suppressed
        self.assertFalse(sched.should_amend_quote(54.0, 54.0, 20, 20))
        self.assertFalse(sched.should_amend_quote(54.0, 54.5, 20, 20))
        self.assertTrue(sched.should_amend_quote(54.0, 55.0, 20, 20))

    def test_kalshi_v2_client_oms_ws_fill_dedup_and_promotion_gates(self) -> None:
        priv, pem = _make_ed25519_pem()
        # Verify query string stripped before signing
        hdr = sign_kalshi_request_headers(
            "k1", pem, "GET", "/trade-api/v2/portfolio/events/orders?status=resting", timestamp_ms=5000
        )
        import base64

        priv.public_key().verify(
            base64.b64decode(hdr["KALSHI-ACCESS-SIGNATURE"]),
            b"5000GET/trade-api/v2/portfolio/events/orders",
        )

        recorded_calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

        def mock_transport(
            method: str, url: str, _headers: Dict[str, str], body: Optional[bytes]
        ) -> Tuple[int, Dict[str, Any]]:
            parsed_body = json.loads(body.decode("utf-8")) if body else None
            recorded_calls.append((method, url, parsed_body))
            if url.endswith("/order_groups/create"):
                return 201, {"order_group_id": "og-123"}
            if url.endswith("/portfolio/events/orders") and method == "POST":
                return 201, {
                    "order": {
                        "order_id": "exch-ord-1",
                        "client_order_id": parsed_body["client_order_id"],  # type: ignore[index]
                        "status": "resting",
                        "remaining_count": parsed_body["count"],  # type: ignore[index]
                        "fill_count": 0,
                    }
                }
            if "/amend" in url:
                return 200, {
                    "order": {
                        "order_id": "exch-ord-1",
                        "status": "resting",
                        "remaining_count": max(0, int(parsed_body["count"]) - 10),  # type: ignore[index]
                        "fill_count": 10,
                    }
                }
            if url.endswith("/portfolio/balance"):
                # After 10 YES @ 50c ($5.00 + $0.0044 maker fee) + 10 remaining @ 52c ($5.2044 reserved)
                return 200, {"balance_dollars": "989.7912"}
            if url.endswith("/portfolio/positions"):
                return 200, {"market_positions": [{"ticker": "KXTEST-1", "position": 10}]}
            if "status=resting" in url:
                return 200, {"orders": [{"order_id": "exch-ord-1"}]}
            if "/trigger" in url:
                return 200, {"ok": True}
            return 200, {}

        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "oms.db")
            pf = PortfolioLedger(store, initial_cash_usd=1_000.0)
            promo = PromotionStageController()

            # PROD client blocked while in BACKTEST stage!
            prod_client = KalshiExecutionClient("k1", pem, env=KalshiEnvironment.PROD, transport=mock_transport)
            oms_prod = KalshiOrderManager(prod_client, pf, promotion=promo)
            with self.assertRaises(RuntimeError):
                oms_prod.submit_order(
                    OrderIntent("c1", "S1", "M1", "KXTEST-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 50.0, 10),
                    now_ns=1000,
                )

            # Walk cleanly through BACKTEST -> LIVE_SHADOW -> KALSHI_DEMO
            clusters = [EventClusterPnl(f"C{i}", 1000 * i, 12.0 if i % 4 else -4.0) for i in range(35)]
            val_rep = BacktestValidator.evaluate_promotion_readiness(
                "S1", clusters, num_trials=2, brier_skill_score=0.12
            )
            promo.promote_to_shadow(val_rep)
            promo.promote_to_demo(shadow_events_observed=250, sequence_gaps_count=0)
            self.assertEqual(promo.stage, PromotionStage.KALSHI_DEMO)

            demo_client = KalshiExecutionClient("k1", pem, env=KalshiEnvironment.DEMO, transport=mock_transport)
            grp_id = demo_client.create_order_group(150)
            self.assertEqual(grp_id, "og-123")

            oms = KalshiOrderManager(
                demo_client, pf, promotion=promo, default_order_group_id=grp_id
            )
            rec = oms.submit_order(
                OrderIntent(
                    "coid-1", "S1", "M1", "KXTEST-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 50.0, 20
                ),
                now_ns=1_000_000,
            )
            self.assertEqual(rec.order_id, "exch-ord-1")
            self.assertEqual(rec.status, OrderStatus.RESTING)

            # Self-trade prevention blocks opposing crossing SELL YES @ 49c
            stp_rec = oms.submit_order(
                OrderIntent(
                    "coid-stp", "S1", "M1", "KXTEST-1", Venue.KALSHI, OrderAction.SELL, OrderSide.YES, 49.0, 5
                ),
                now_ns=2_000_000,
            )
            self.assertEqual(stp_rec.status, OrderStatus.REJECTED)
            self.assertEqual(oms.stp_rejects, 1)

            # Private WS fill frame delivered TWICE -> deduplicated by trade_id!
            ws_fill = json.dumps(
                {
                    "type": "fill",
                    "msg": {
                        "trade_id": "fill-uuid-1",
                        "order_id": "exch-ord-1",
                        "yes_price_dollars": "0.5000",
                        "count_fp": "10.00",
                        "is_taker": False,
                    },
                }
            )
            oms.ingest_private_ws_frame(ws_fill, now_ns=3_000_000)
            oms.ingest_private_ws_frame(ws_fill, now_ns=3_000_500)
            self.assertEqual(rec.filled_contracts, 10)
            self.assertEqual(rec.remaining_contracts, 10)

            # Amend price 50c -> 52c (total count = 10 filled + 10 remaining = 20)
            oms.amend_order("exch-ord-1", new_limit_price_cents=52.0, new_total_contracts=20, now_ns=4_000_000)
            self.assertEqual(rec.limit_price_cents, 52.0)

            recon = oms.reconcile_from_rest(cash_tolerance_usd=0.50)
            self.assertTrue(recon.is_clean)

            # Promote to MICRO_LIVE_CANARY with clean reconciliation + human signoff
            promo.promote_to_canary(recon, demo_fills_count=5, human_signoff_token="MFAMS-APPROVED")
            self.assertEqual(promo.stage, PromotionStage.MICRO_LIVE_CANARY)

            # Global cancel_all invokes 1-call PUT /order_groups/og-123/trigger!
            canceled = oms.cancel_all(now_ns=5_000_000, reason="TEST_KILL")
            self.assertEqual(canceled, 1)
            self.assertTrue(oms.order_group_triggered)
            store.close()

    def test_risk_guardian_caps_drawdown_pin_pull_99c_recycle_and_pool_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "risk.db")
            pf = PortfolioLedger(store, initial_cash_usd=10_000.0)
            bus = UnifiedEventBus()

            slate = EventSlateState("SLATE-1", "Correlated Slate")
            for idx in range(4):
                slate.add_leg(
                    MarketInstrument(
                        f"LEG-{idx}",
                        f"KXLEG-{idx}",
                        f"Leg {idx}",
                        slate_id="SLATE-1",
                        close_ts_ms=160_000,
                        settlement_ts_ms=86_400_000 * 3,
                    )
                )
            bus.register_slate(slate)

            sim = SimulatedBroker(bus, pf, submit_latency_ns=0, cancel_latency_ns=0)
            sim.attach_to_bus()
            guardian = RiskGuardian(
                sim,
                bus,
                pf,
                limits=RiskLimits(
                    max_single_market_frac=0.02,
                    max_correlated_slate_frac=0.06,
                    max_daily_drawdown_frac=0.03,
                    max_single_order_usd=250.0,
                ),
            )
            guardian.attach_to_bus()

            for idx in range(4):
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(f"LEG-{idx}", Venue.KALSHI, ((49.0, 500.0),), ((50.0, 500.0),), 10_000, 10_000_000, seq=1)
                    )
                )

            # 1. Single-market > 2.0% ($200) rejected!
            r_mkt = guardian.submit_order(
                OrderIntent("o-big", "S1", "LEG-0", "KXLEG-0", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 50.0, 420),
                now_ns=11_000_000,
            )
            self.assertEqual(r_mkt.status, OrderStatus.REJECTED)
            self.assertEqual(r_mkt.reject_reason, "SINGLE_MARKET_CONCENTRATION_CAP")

            # 2. Three $190 legs ($570 <= $600 6% slate cap) pass; 4th leg ($760 > $600) rejected!
            for idx in range(3):
                ok = guardian.submit_order(
                    OrderIntent(
                        f"o-s{idx}",
                        "S1",
                        f"LEG-{idx}",
                        f"KXLEG-{idx}",
                        Venue.KALSHI,
                        OrderAction.BUY,
                        OrderSide.YES,
                        50.0,
                        380,
                        tif=TimeInForce.IOC,
                        post_only=False,
                    ),
                    now_ns=12_000_000 + idx,
                )
                self.assertEqual(ok.status, OrderStatus.FILLED)

            r_slate = guardian.submit_order(
                OrderIntent("o-s3", "S1", "LEG-3", "KXLEG-3", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 50.0, 380),
                now_ns=15_000_000,
            )
            self.assertEqual(r_slate.status, OrderStatus.REJECTED)
            self.assertEqual(r_slate.reject_reason, "CORRELATED_SLATE_CONCENTRATION_CAP")

            # 3. 99c Pre-Settlement Auto-Recycler stages risk-reducing closing SELL @ 99c EVEN AT 6% SLATE CAP!
            for idx in range(3):
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            f"LEG-{idx}",
                            Venue.KALSHI,
                            ((95.0, 500.0),),
                            ((97.0, 500.0),),
                            15_000,
                            15_500_000 + idx,
                            seq=2,
                        )
                    )
                )
            staged = guardian.scan_99c_exit_opportunities(now_ns=16_000_000, default_days_to_settlement=2.5)
            self.assertEqual(len(staged), 3)
            self.assertTrue(all(o.action == OrderAction.SELL and o.limit_price_cents == 99.0 for o in staged))

            # 4. NTM Pin-Risk Auto-Pull inside 120s of close (close_ts_ms = 100_000; tick at 50_000 = 50s left!)
            pas = guardian.submit_order(
                OrderIntent("o-pin", "S1", "LEG-3", "KXLEG-3", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, post_only=True),
                now_ns=17_000_000,
            )
            self.assertEqual(pas.status, OrderStatus.RESTING)
            asyncio.run(
                bus.publish(
                    L2SnapshotEvent("LEG-3", Venue.KALSHI, ((49.0, 200.0),), ((51.0, 200.0),), 50_000, 50_000_000, seq=2)
                )
            )
            self.assertEqual(pas.status, OrderStatus.CANCELED)
            self.assertGreaterEqual(guardian.pin_risk_pulls, 1)

            # 5. Severe adverse mark-to-market crash (> 3% of $10,000 = > $300 loss across 1,140 contracts) trips Kill Switch!
            for idx in range(3):
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(f"LEG-{idx}", Venue.KALSHI, ((5.0, 200.0),), ((7.0, 200.0),), 60_000, 60_000_000 + idx, seq=3)
                    )
                )
            self.assertTrue(guardian.kill_switch_latched)

            # 6. Verify LiquidityPoolArchitect & FastAPI v2.0 endpoints (`/api/pool`, `/api/kill-switch`)
            bp = LiquidityPoolArchitect.build_blueprint(total_pool_usd=10_000.0)
            self.assertAlmostEqual(
                bp.tranches.tranche_a_active_margin_usd
                + bp.tranches.tranche_b_intraday_burst_usd
                + bp.tranches.tranche_c_drawdown_reserve_usd,
                10_000.0,
                places=1,
            )
            self.assertGreater(bp.float_comparison.capital_efficiency_multiplier, 2.0)

            repo_ui = Path(__file__).resolve().parent.parent / "ui" / "index.html"
            app = create_cockpit_app(bus, store, repo_ui, portfolio=pf, risk_guardian=guardian)
            client = TestClient(app)
            pool_resp = client.get("/api/pool?pool_usd=15000")
            self.assertEqual(pool_resp.status_code, 200)
            self.assertEqual(pool_resp.json()["tranches"]["total_pool_usd"], 15_000.0)

            ks_resp = client.post("/api/kill-switch")
            self.assertEqual(ks_resp.status_code, 200)
            self.assertTrue(ks_resp.json()["kill_switch_latched"])
            store.close()


if __name__ == "__main__":
    unittest.main()
