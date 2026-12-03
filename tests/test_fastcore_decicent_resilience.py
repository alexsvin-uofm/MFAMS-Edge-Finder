# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // V3.2 FASTCORE, DECI-CENT & RESILIENCE TESTS·░▒▓ ║
# ║ ──── Bitset L2 · Fee Accumulator · Seq Quarantine · Live Oracles     ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Adversarial & parity tests for `MFAMS Edge Finder v3.2`:
  1. `edge_finder/fastcore_bridge.py` & `edge_finder/orderbook.py`:
     - `0.1c..99.9c` (`tapered_deci_cent`) snapshots, incremental deltas, `0.0c`/`100.0c` terminal
       seq continuity, `walk_vwap` `99.9c` cap, Rule 3.13(f) `1/5th Target Size` reference scan,
       and `SequenceGapError` rejection.
     - Deterministic `Xoshiro256++` cluster bootstrap + Deflated Sharpe Ratio & `fast_vpin_bvc_eval`.
  2. `edge_finder/models.py`, `edge_finder/storage.py` & `edge_finder/kalshi_executor.py`:
     - Deci-cent `OrderIntent` (`0.5c`, `99.5c`), SQLite `0.01..99.99` `CHECK`, `yes_price_dollars`
       serialization, `amend_order` at `99.5c`, and private WS `< 1.0c` fill ingestion.
     - Stateful per-order `FeeEngine.incremental_order_fill_fee_usd` partial-fill accumulator &
       SQLite persistence across restarts.
  3. `edge_finder/risk_guardian.py` & `edge_finder/cloud_daemon.py`:
     - Immediate per-market sequence-gap quarantine (`MARKET_SEQ_GAP_QUARANTINE`), `amend_order`
       quarantine block, `resync_quarantined_market`, and `>= 90c` `scan_99c_exit_opportunities` gate.
     - Crash-before-snapshot SQLite WAL recovery preserving `assert_double_entry_invariant()`
       and `O(1)` in-memory fill listener (`0` SQL table scans).
  4. `edge_finder/live_oracles.py`, `edge_finder/server.py`, `run_cockpit.py` & `ui/index.html`:
     - `poll_treasury_dts_tariffs_once` & `poll_nhc_active_storms_once` via `httpx.MockTransport`.
     - `/api/fastcore-bench`, `/api/kalshi-niches`, `/api/altdata-niches`, `fastcore-bench` CLI,
       and unique DOM IDs across `ui/index.html`.
"""

from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from fastapi.testclient import TestClient
import httpx

from edge_finder.bus import UnifiedEventBus
from edge_finder.cloud_daemon import CloudDaemonConfig, CloudDaemonMode, CloudTraderDaemon
from edge_finder.discord_notifier import DiscordAlertNotifier
from edge_finder.fastcore_bridge import (
    FASTCORE_BACKEND,
    FastDeciCentBookPy,
    _Xoshiro256PlusPlusPy,
    benchmark_fastcore,
    clamp_kalshi_tick_grid,
    fast_cluster_bootstrap_py,
    fast_cluster_bootstrap_sharpe,
    fast_vpin_bvc_eval,
    is_valid_kalshi_tick,
)
from edge_finder.kalshi_executor import (
    KalshiEnvironment,
    KalshiExecutionClient,
    KalshiOrderManager,
    PromotionStageController,
)
from edge_finder.live_oracles import LiveOraclePoller
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import (
    BookSide,
    FeeEngine,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    PromotionStage,
    TimeInForce,
    Venue,
)
from edge_finder.orderbook import L2OrderBook, SequenceGapError, SingleMarketState
from edge_finder.risk_guardian import RiskGuardian
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore, PortfolioLedger
import run_cockpit


def _make_ed25519_pem() -> bytes:
    priv = ed25519.Ed25519PrivateKey.generate()
    return priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


class TestFastCoreDeciCentBookAndKernels(unittest.TestCase):
    """Tests `FastDeciCentBook`, `L2OrderBook` deci-cent precision, `Xoshiro256++`, and `VPIN`."""

    def test_tick_grid_helpers_and_deci_cent_orderbook(self) -> None:
        self.assertTrue(is_valid_kalshi_tick(0.5, tick_deci_cent=True))
        self.assertTrue(is_valid_kalshi_tick(99.5, tick_deci_cent=True))
        self.assertFalse(is_valid_kalshi_tick(0.5, tick_deci_cent=False))
        self.assertFalse(is_valid_kalshi_tick(54.5, tick_deci_cent=True))  # Only [0.1..10] & [90..99.9]
        self.assertAlmostEqual(clamp_kalshi_tick_grid(99.54, tick_deci_cent=True), 99.5, places=4)
        self.assertAlmostEqual(clamp_kalshi_tick_grid(0.04, tick_deci_cent=True), 0.1, places=4)
        self.assertAlmostEqual(clamp_kalshi_tick_grid(54.5, tick_deci_cent=True), 55.0, places=4)

        book = L2OrderBook("KXDECI-99P5", Venue.KALSHI)
        book.apply_snapshot(
            L2SnapshotEvent(
                pair_id="KXDECI-99P5",
                venue=Venue.KALSHI,
                yes_bids=((99.3, 120.0), (99.1, 250.0), (0.5, 400.0)),
                yes_asks=((99.5, 80.0), (99.7, 150.0)),
                exchange_ts_ms=1_764_500_000_000,
                recv_ns=1_000_000,
                seq=10,
            )
        )
        self.assertEqual(book.best_yes_bid, (99.3, 120.0))
        self.assertEqual(book.best_yes_ask, (99.5, 80.0))
        self.assertAlmostEqual(book.spread_cents or 0.0, 0.2, places=4)
        self.assertAlmostEqual(book.mid_yes_cents or 0.0, 99.4, places=4)

        # Apply incremental +30 delta at 99.4c
        book.apply_delta(
            L2DeltaEvent(
                pair_id="KXDECI-99P5",
                venue=Venue.KALSHI,
                side=BookSide.BID,
                price_cents=99.4,
                new_size=30.0,
                is_absolute_size=False,
                exchange_ts_ms=1_764_500_000_050,
                recv_ns=2_000_000,
                seq=11,
            )
        )
        self.assertEqual(book.best_yes_bid, (99.4, 30.0))
        self.assertAlmostEqual(book.yes_bids[99.4], 30.0, places=4)

        # Boundary 100.0c delta (seq=12) followed by normal 99.4c delta (seq=13) stays seq-synced!
        book.apply_delta(
            L2DeltaEvent(
                pair_id="KXDECI-99P5",
                venue=Venue.KALSHI,
                side=BookSide.ASK,
                price_cents=100.0,
                new_size=10.0,
                is_absolute_size=True,
                exchange_ts_ms=1_764_500_000_060,
                recv_ns=2_100_000,
                seq=12,
            )
        )
        book.apply_delta(
            L2DeltaEvent(
                pair_id="KXDECI-99P5",
                venue=Venue.KALSHI,
                side=BookSide.BID,
                price_cents=99.4,
                new_size=10.0,
                is_absolute_size=False,
                exchange_ts_ms=1_764_500_000_070,
                recv_ns=2_200_000,
                seq=13,
            )
        )
        self.assertEqual(book.best_yes_bid, (99.4, 40.0))

        # Exhaustive walk_vwap beyond 230 ask contracts must cap tail penalty at 99.9c (never >100c)
        vwap_res = book.walk_vwap(OrderSide.YES, clip_contracts=300)
        self.assertIsNotNone(vwap_res)
        assert vwap_res is not None
        self.assertTrue(vwap_res.exhausted_depth)
        self.assertAlmostEqual(vwap_res.filled_contracts, 230.0, places=4)
        expected_vwap = (80.0 * 99.5 + 150.0 * 99.7 + 70.0 * 99.9) / 300.0
        self.assertAlmostEqual(vwap_res.vwap_cents, expected_vwap, places=5)

        # Sequence gap must unsync and raise SequenceGapError
        with self.assertRaises(SequenceGapError):
            book.apply_delta(
                L2DeltaEvent(
                    pair_id="KXDECI-99P5",
                    venue=Venue.KALSHI,
                    side=BookSide.BID,
                    price_cents=99.4,
                    new_size=10.0,
                    is_absolute_size=True,
                    exchange_ts_ms=1_764_500_000_100,
                    recv_ns=3_000_000,
                    seq=19,
                )
            )
        self.assertFalse(book.synced)

    def test_lip_1_5th_reference_and_xoshiro_bootstrap_parity(self) -> None:
        fb = FastDeciCentBookPy("KXLIP-DECI", "KALSHI")
        fb.apply_snapshot(
            [(99.4, 50.0), (99.2, 180.0), (99.0, 300.0)],
            [(99.6, 40.0), (99.8, 200.0)],
            1,
            1_764_500_000_000,
            1_000,
        )
        lip_tup = fb.compute_lip_reference(1_000.0, tick_deci_cent=True)
        self.assertAlmostEqual(lip_tup[2], 99.2, places=4)
        self.assertAlmostEqual(lip_tup[3], 99.8, places=4)
        self.assertAlmostEqual(lip_tup[5], 50.0, places=4)

        r1 = _Xoshiro256PlusPlusPy(20261130)
        r2 = _Xoshiro256PlusPlusPy(20261130)
        self.assertEqual([r1.next_u64() for _ in range(16)], [r2.next_u64() for _ in range(16)])

        pnls = [1.4, 2.1, -0.5, 1.8, 0.9, 2.5, -0.3, 1.7, 2.0, 1.2, 1.6, 0.8]
        b_active = fast_cluster_bootstrap_sharpe(pnls, n_resamples=500, seed=42, num_trials=4)
        b_py = fast_cluster_bootstrap_py(pnls, n_resamples=500, seed=42, num_trials=4)
        for k in b_py:
            self.assertAlmostEqual(b_active[k], b_py[k], places=5)
        self.assertGreater(b_active["pnl_ci_lower_95_usd"], 0.0)
        self.assertGreater(b_active["deflated_sharpe_prob"], 0.80)

        vp = fast_vpin_bvc_eval(
            delta_prices=[0.5, 1.2, -0.2, 0.9, 1.5],
            volumes=[100.0, 100.0, 100.0, 100.0, 100.0],
            direct_buy_vols=[80.0, 90.0, 30.0, 85.0, 95.0],
            direct_sell_vols=[20.0, 10.0, 70.0, 15.0, 5.0],
            direct_known_vols=[100.0] * 5,
            window_n=5,
            mode="blended",
        )
        self.assertGreater(vp["vpin"], 0.40)

        bench = benchmark_fastcore(iterations=250)
        self.assertIn(bench["backend"], ("rust_pyo3_native", "python_parity_fallback"))
        self.assertEqual(bench["backend"], FASTCORE_BACKEND)
        self.assertGreater(bench["fastbook_ns_per_tick_cycle"], 0.0)
        self.assertGreater(bench["speedup_vs_sorted_dict_x"], 0.0)


class TestKalshiDeciCentWireAndFeeAccumulator(unittest.TestCase):
    """Tests deci-cent `OrderIntent`, V2 REST payloads, `amend_order`, WS fills & Fee Accumulator."""

    def test_deci_cent_order_payload_amend_and_ws_fill(self) -> None:
        with self.assertRaises(ValueError):
            OrderIntent(
                client_order_id="BAD-LOW",
                strategy_id="TEST",
                pair_id="KX-1",
                kalshi_ticker="KX-1",
                venue=Venue.KALSHI,
                action=OrderAction.BUY,
                side=OrderSide.YES,
                limit_price_cents=0.05,
                contracts=10,
            )

        deci_intent = OrderIntent(
            client_order_id="DECI-0P5",
            strategy_id="TEST_DECI",
            pair_id="KX-TAIL",
            kalshi_ticker="KX-TAIL",
            venue=Venue.KALSHI,
            action=OrderAction.BUY,
            side=OrderSide.YES,
            limit_price_cents=0.5,
            contracts=20,
            post_only=True,
        )
        wire_deci = KalshiExecutionClient.build_v2_order_payload(deci_intent)
        self.assertEqual(wire_deci["yes_price_dollars"], "0.0050")
        self.assertNotIn("yes_price", wire_deci)

        whole_intent = OrderIntent(
            client_order_id="WHOLE-54",
            strategy_id="TEST_WHOLE",
            pair_id="KX-TAIL",
            kalshi_ticker="KX-TAIL",
            venue=Venue.KALSHI,
            action=OrderAction.BUY,
            side=OrderSide.YES,
            limit_price_cents=54.0,
            contracts=8,
            post_only=True,
        )
        wire_whole = KalshiExecutionClient.build_v2_order_payload(whole_intent)
        self.assertEqual(wire_whole["yes_price_dollars"], "0.5400")
        self.assertEqual(wire_whole["yes_price"], 54)

        captured_calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

        def fake_transport(
            method: str, url: str, _headers: Dict[str, str], body: Optional[bytes]
        ) -> Tuple[int, Dict[str, Any]]:
            parsed = json.loads(body.decode("utf-8")) if body else None
            captured_calls.append((method, url, parsed))
            if url.endswith("/amend"):
                return 200, {"order": {"order_id": "exch_ord_2", "status": "resting"}}
            return 201, {"order": {"order_id": "exch_ord_1", "status": "resting"}}

        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "oms_deci.db")
            portfolio = PortfolioLedger(store, initial_cash_usd=500.0)
            client = KalshiExecutionClient(
                api_key_id="demo-key",
                private_key_pem=_make_ed25519_pem(),
                env=KalshiEnvironment.DEMO,
                transport=fake_transport,
            )
            promo = PromotionStageController(initial_stage=PromotionStage.KALSHI_DEMO)
            mgr = KalshiOrderManager(client=client, portfolio=portfolio, promotion=promo)

            rec = mgr.submit_order(deci_intent, now_ns=1_000_000)
            self.assertEqual(rec.status, OrderStatus.RESTING)

            # Amend resting order from 0.5c -> 99.5c (persists cleanly in SQLite without rounding to 100!)
            amended = mgr.amend_order(
                rec.order_id, new_limit_price_cents=99.5, new_total_contracts=20, now_ns=2_000_000
            )
            self.assertIsNotNone(amended)
            assert amended is not None
            self.assertAlmostEqual(amended.limit_price_cents, 99.5, places=4)
            amend_body = captured_calls[-1][2] or {}
            self.assertEqual(amend_body.get("yes_price_dollars"), "0.9950")
            self.assertNotIn("yes_price", amend_body)

            # Ingest private WS fill at 0.5c ("0.0050" dollars): must book at 0.5c, NOT 50.0c!
            ws_fill = json.dumps(
                {
                    "type": "fill",
                    "msg": {
                        "trade_id": "trd_deci_001",
                        "order_id": "exch_ord_2",
                        "count_fp": "10.00",
                        "yes_price_dollars": "0.0050",
                        "is_taker": False,
                    },
                }
            )
            mgr.ingest_private_ws_frame(ws_fill, now_ns=3_000_000)
            pos = portfolio.positions[(Venue.KALSHI, "KX-TAIL", OrderSide.YES)]
            self.assertEqual(pos.open_contracts, 10)
            self.assertAlmostEqual(pos.avg_entry_cents, 0.5, places=4)
            portfolio.assert_double_entry_invariant()
            store.close()

    def test_stateful_fee_accumulator_eliminates_partial_fill_overbilling(self) -> None:
        pair = MatchedPair(
            pair_id="KXNCAAMB-FEE",
            title="Maker Fee Accumulator Test",
            category="NCAAB",
            kalshi_ticker="KXNCAAMB-FEE",
            poly_condition_id="0x0",
            poly_yes_token_id="0",
            poly_no_token_id="1",
            kalshi_multiplier=1.0,
        )
        exact_acc = 0.0
        billed_acc = 0.0
        slices: List[float] = []
        for _ in range(4):
            inc, exact_acc, billed_acc = FeeEngine.incremental_order_fill_fee_usd(
                Venue.KALSHI,
                50.0,
                1,
                LiquidityRole.MAKER,
                pair,
                exact_fee_accrued_usd=exact_acc,
                billed_fee_accrued_usd=billed_acc,
            )
            slices.append(inc)
        self.assertEqual(slices, [0.0044, 0.0044, 0.0044, 0.0043])
        self.assertAlmostEqual(sum(slices), 0.0175, places=6)


class TestRiskQuarantineDaemonCrashAndLiveOracles(unittest.TestCase):
    """Tests per-market seq quarantine, 99c bond gate, crash recovery, and live alt-data pollers."""

    def test_per_market_seq_quarantine_resync_and_99c_bond_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "rg_quarantine.db")
            portfolio = PortfolioLedger(store, initial_cash_usd=2_000.0)
            bus = UnifiedEventBus()
            for mkt_id in ("KX-GAP-A", "KX-CLEAN-B", "KX-UNSYNCED-C"):
                inst = MarketInstrument(
                    market_id=mkt_id,
                    kalshi_ticker=mkt_id,
                    title=mkt_id,
                    category="WEATHER",
                    venue=Venue.KALSHI,
                    kalshi_multiplier=0.0,
                )
                portfolio.register_fee_pair(inst.as_matched_pair())
                bus.register_market(SingleMarketState(inst))

            # Sync KX-GAP-A and KX-CLEAN-B while leaving KX-UNSYNCED-C unsynced
            for mkt_id in ("KX-GAP-A", "KX-CLEAN-B"):
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id=mkt_id,
                            venue=Venue.KALSHI,
                            yes_bids=((52.0, 100.0),),
                            yes_asks=((54.0, 100.0),),
                            exchange_ts_ms=1_764_500_000_000,
                            recv_ns=1_000_000,
                            seq=1,
                        )
                    )
                )

            sim = SimulatedBroker(bus=bus, portfolio=portfolio)
            sim.attach_to_bus()
            rg = RiskGuardian(inner_broker=sim, bus=bus, portfolio=portfolio)
            rg.attach_to_bus()

            # Trigger seq gap ONLY on KX-GAP-A (seq jumps 1 -> 9)
            asyncio.run(
                bus.publish(
                    L2DeltaEvent(
                        pair_id="KX-GAP-A",
                        venue=Venue.KALSHI,
                        side=BookSide.BID,
                        price_cents=51.0,
                        new_size=25.0,
                        is_absolute_size=True,
                        exchange_ts_ms=1_764_500_000_100,
                        recv_ns=2_000_000,
                        seq=9,
                    )
                )
            )
            self.assertFalse(rg.kill_switch_latched)
            self.assertEqual(rg.quarantined_markets, {"KX-GAP-A"})

            # New order on quarantined KX-GAP-A is blocked, while KX-CLEAN-B still trades!
            rej_a = rg.submit_order(
                OrderIntent(
                    client_order_id="BUY-A",
                    strategy_id="TEST",
                    pair_id="KX-GAP-A",
                    kalshi_ticker="KX-GAP-A",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=50.0,
                    contracts=5,
                    post_only=True,
                ),
                now_ns=3_000_000,
            )
            self.assertEqual(rej_a.status, OrderStatus.REJECTED)
            self.assertEqual(rej_a.reject_reason, "MARKET_SEQ_GAP_QUARANTINE")

            ok_b = rg.submit_order(
                OrderIntent(
                    client_order_id="BUY-B",
                    strategy_id="TEST",
                    pair_id="KX-CLEAN-B",
                    kalshi_ticker="KX-CLEAN-B",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=50.0,
                    contracts=5,
                    post_only=True,
                ),
                now_ns=3_500_000,
            )
            self.assertNotEqual(ok_b.status, OrderStatus.REJECTED)

            # Resync KX-GAP-A via fresh snapshot -> quarantine lifted!
            rg.resync_quarantined_market(
                "KX-GAP-A",
                L2SnapshotEvent(
                    pair_id="KX-GAP-A",
                    venue=Venue.KALSHI,
                    yes_bids=((98.0, 150.0),),
                    yes_asks=((99.0, 150.0),),
                    exchange_ts_ms=1_764_500_000_500,
                    recv_ns=4_000_000,
                    seq=10,
                ),
            )
            self.assertNotIn("KX-GAP-A", rg.quarantined_markets)

            # Verify 99c recycler ignores 52c positions (KX-CLEAN-B) and stages SELL @ 99c on 98c bond (KX-GAP-A)
            ord_mid = portfolio.create_and_reserve_order(
                OrderIntent(
                    client_order_id="FILL-MID",
                    strategy_id="TEST",
                    pair_id="KX-CLEAN-B",
                    kalshi_ticker="KX-CLEAN-B",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=52.0,
                    contracts=4,
                    post_only=True,
                    submitted_recv_ns=5_000_000,
                ),
                order_id="ord_mid",
                status=OrderStatus.RESTING,
                active_recv_ns=5_000_000,
            )
            portfolio.record_fill(ord_mid.order_id, 4, 52.0, LiquidityRole.MAKER, 5_100_000, fill_id="f_mid")

            ord_bond = portfolio.create_and_reserve_order(
                OrderIntent(
                    client_order_id="FILL-BOND",
                    strategy_id="TEST",
                    pair_id="KX-GAP-A",
                    kalshi_ticker="KX-GAP-A",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=98.0,
                    contracts=4,
                    post_only=True,
                    submitted_recv_ns=5_200_000,
                ),
                order_id="ord_bond",
                status=OrderStatus.RESTING,
                active_recv_ns=5_200_000,
            )
            portfolio.record_fill(ord_bond.order_id, 4, 98.0, LiquidityRole.MAKER, 5_300_000, fill_id="f_bond")

            recycled = rg.scan_99c_exit_opportunities(now_ns=6_000_000, default_days_to_settlement=2.0)
            self.assertEqual([r.pair_id for r in recycled], ["KX-GAP-A"])
            store.close()

    def test_cloud_daemon_crash_before_snapshot_recovery_and_o1_fill_listener(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "crash_test.db"
            ticks_dir = Path(tmp) / "ticks"

            # Session 1: execute buy + profitable partial sell + leave a partial order with accrued fee
            # WITHOUT calling snapshot_equity()
            s1 = LedgerStore(db_path)
            p1 = PortfolioLedger(s1, initial_cash_usd=1_000.0)
            o_buy = p1.create_and_reserve_order(
                OrderIntent(
                    client_order_id="CRASH-BUY",
                    strategy_id="TEST",
                    pair_id="KXBTC15M-DAEMON-95000",
                    kalshi_ticker="KXBTC15M-DAEMON-95000",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=50.0,
                    contracts=4,
                    post_only=True,
                    submitted_recv_ns=1_000,
                ),
                order_id="o_crash_1",
                status=OrderStatus.RESTING,
                active_recv_ns=1_000,
            )
            # Partial 2-contract fill accrues exact_fee_accrued_usd = 0.00875, billed = 0.0088
            p1.record_fill(o_buy.order_id, 2, 50.0, LiquidityRole.MAKER, 2_000, fill_id="fill_c1")
            expected_cash = p1.cash_usd
            expected_exact_fee = p1.orders["o_crash_1"].exact_fee_accrued_usd
            s1.close()

            # Session 2: boot CloudTraderDaemon on the crashed DB (zero equity_snapshots rows!)
            notifier = DiscordAlertNotifier(webhook_url="")
            daemon = CloudTraderDaemon(
                CloudDaemonConfig(
                    mode=CloudDaemonMode.SHADOW_PAPER,
                    bankroll_usd=1_000.0,
                    db_path=db_path,
                    ticks_dir=ticks_dir,
                ),
                notifier=notifier,
            )
            try:
                daemon.portfolio.assert_double_entry_invariant()
                self.assertAlmostEqual(daemon.portfolio.cash_usd, expected_cash, places=5)
                self.assertEqual(daemon.recovered_positions_count, 1)
                self.assertEqual(daemon.recovered_orders_count, 1)
                self.assertAlmostEqual(
                    daemon.portfolio.orders["o_crash_1"].exact_fee_accrued_usd,
                    expected_exact_fee,
                    places=6,
                )

                # Remaining 2-contract fill on recovered order charges $0.0087 (so total = $0.0175 exact!)
                before_alerts = notifier.delivered_count
                f_rem = daemon.portfolio.record_fill(
                    "o_crash_1", 2, 50.0, LiquidityRole.MAKER, 6_000, fill_id="fill_c2"
                )
                self.assertAlmostEqual(f_rem.fee_usd, 0.0087, places=6)
                self.assertEqual(notifier.delivered_count, before_alerts + 1)
                daemon.portfolio.assert_double_entry_invariant()
            finally:
                daemon.graceful_shutdown()

    def test_live_oracles_treasury_dts_and_nhc_recon_pollers(self) -> None:
        def handler(req: httpx.Request) -> httpx.Response:
            if "fiscaldata.treasury.gov" in str(req.url):
                self.assertIn("DHS - Customs Duties", str(req.url.params.get("filter", "")))
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "record_date": "2026-11-27",
                                "transaction_today_amt": "412.50",
                                "transaction_mtd_amt": "8450.00",
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "activeStorms": [
                        {"id": "AL092026", "name": "MILTON", "intensity": 125, "pressure": 942}
                    ]
                },
            )

        async def _run() -> Tuple[List[Any], List[Any]]:
            bus = UnifiedEventBus()
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                poller = LiveOraclePoller(bus, http_client=client)
                ev_dts = await poller.poll_treasury_dts_tariffs_once(
                    "KXTARIFFREVENUE-26NOV", now_ms=1_764_500_000_000
                )
                ev_nhc = await poller.poll_nhc_active_storms_once(
                    {"MILTON": "KXHURCAT-MILTON"}, now_ms=1_764_500_000_000
                )
                return ev_dts, ev_nhc

        ev_dts, ev_nhc = asyncio.run(_run())
        self.assertEqual(len(ev_dts), 1)
        self.assertEqual(ev_dts[0].source, "TREASURY_DTS_CUSTOMS")
        self.assertAlmostEqual(ev_dts[0].payload["today_customs_musd"], 412.5, places=3)
        self.assertEqual(len(ev_nhc), 1)
        self.assertEqual(ev_nhc[0].source, "NHC_RECON_ADVISORY")
        self.assertAlmostEqual(ev_nhc[0].payload["intensity_kt"], 125.0, places=2)


class TestFastCoreApiCliAndUiNichesStage(unittest.TestCase):
    """Verifies `/api/fastcore-bench`, `/api/kalshi-niches`, `/api/altdata-niches`, CLI, and unique IDs."""

    def test_fastcore_api_cli_and_ui_unique_ids(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        ui_dir = repo_root / "ui"
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "cockpit_api.db")
            try:
                bus = UnifiedEventBus()
                app = create_cockpit_app(bus, store, ui_dir / "index.html")
                client = TestClient(app)

                r_bench = client.get("/api/fastcore-bench?iterations=250")
                self.assertEqual(r_bench.status_code, 200)
                jb = r_bench.json()
                self.assertIn(jb["backend"], ("rust_pyo3_native", "python_parity_fallback"))
                self.assertGreater(jb["speedup_vs_sorted_dict_x"], 0.0)

                r_niches = client.get("/api/kalshi-niches?bankroll_usd=100")
                self.assertEqual(r_niches.status_code, 200)
                self.assertIn("p1_14_cpi_rounding_cliff", r_niches.json())

                r_alt = client.get("/api/altdata-niches?bankroll_usd=100")
                self.assertEqual(r_alt.status_code, 200)
                self.assertIn("p1_18_mortgage_pmms", r_alt.json())
            finally:
                store.close()

        buf = io.StringIO()
        with patch("sys.argv", ["run_cockpit.py", "fastcore-bench", "--iterations", "250", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        cli_json = json.loads(buf.getvalue())
        self.assertIn("fastbook_ns_per_tick_cycle", cli_json)

        html_text = (ui_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="viz-niches"', html_text)
        self.assertIn('id="niches-stage"', html_text)
        self.assertIn("renderNichesStage", html_text)
        all_ids = re.findall(r'\bid="([^"]+)"', html_text)
        self.assertEqual(len(all_ids), len(set(all_ids)), "Duplicate HTML IDs detected in ui/index.html")


if __name__ == "__main__":
    unittest.main()
