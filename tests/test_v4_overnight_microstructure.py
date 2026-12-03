# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // OVERNIGHT WAVE 1 (v4.0) ADVERSARIAL TESTS ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Dedicated v4.0 Microstructure, Resilience, FastCore v0.5.0 & Cross-Desk Test Suite.

Covers all five Overnight Wave 1 (`v3.3 -> v4.0`) engineering pillars:
  1. `monotonic_epoch_ns()` live oracle + WebSocket clock-domain unity (`WriteTokenBucketScheduler`,
     `SimulatedBroker` `+10s`/`+5m` markouts, and `LipQueueShieldedMakerStrategy` LIP accrual).
  2. `RiskGuardian` auto-lifting `quarantined_markets` on authoritative `L2SnapshotEvent(L2_TICK)`
     and quiet-book `_in_ntm_pin_window` / `_has_stale_telemetry` detection via `now_ns`.
  3. `ParquetTickRecorder` atomic `.tmp` staging, per-day cached part counter, `max_disk_bytes`
     pruning, and `OSError` fault isolation + `ParquetReplayReader` k-way `heapq.merge` +
     `LedgerStore.transaction()` atomicity/rollback & SQL `LIMIT` + `4,096` OMS pruning.
  4. `LipOptimalPlacementEngine` inventory-unwind unclamping, ex-self LIP share, `281`-bin
     `O(1)` spread histogram, Polymarket `rule_verified` log-odds fusion & `>= 3.5c` toxic lead
     pull, Queue-Shield Depletion Hazard pull, `< 0.5 * clip` partial-fill reload, and
     `PortfolioLedger.true_slate_risk_usd` + `RiskGuardian.discrete_slate_kelly_contracts`.
  5. `CrossDeskTailHedgeSolver` (`N_MV`, `N_Kelly`, `N_CVaR_99`, `quantization_slack_usd`),
     `TeamConstraints(opportunity_cost_floor_annual=0.045)`, `fast_project_coherent_slate_probs`
     & `fast_student_t_copula_parlay` `0.000000` parity, zero-dict lazy `L2OrderBook`,
     `len(edge_finder.__all__) == 227`, and `ui/index.html` zero-duplicate-ID & `$100` slider invariants.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import re
import tempfile
from unittest.mock import patch
import unittest

from fastapi.testclient import TestClient
import httpx
import pyarrow.parquet as pq

import edge_finder
from edge_finder.bus import UnifiedEventBus
from edge_finder.equities_spillover import (
    CrossDeskTailHedgeSolver,
    build_default_equities_snapshot,
)
from edge_finder.fastcore_bridge import (
    FASTCORE_VERSION,
    FastDeciCentBook,
    fast_project_coherent_slate_probs,
    fast_project_coherent_slate_probs_py,
    fast_student_t_copula_parlay,
    fast_student_t_copula_parlay_py,
)
from edge_finder.kalshi_executor import WritePriority, WriteTokenBucketScheduler
from edge_finder.lip_rebate_maker import (
    LipOptimalPlacementEngine,
    LipProgramParams,
    LipQueueShieldedMakerStrategy,
    MakerRebateRegime,
    ceil_valid_tick,
    floor_valid_tick,
    next_valid_tick,
    prev_valid_tick,
    run_lip_rebate_backtest_demo,
)
from edge_finder.live_ingestor import parse_kalshi_ws_frame, parse_polymarket_ws_frame
from edge_finder.live_oracles import LiveOraclePoller, build_telemetry_event
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.meta_allocator import (
    CALIBRATED_2026_STRATEGIES,
    EpistemicMicrostructureAllocator,
    TeamConstraints,
)
from edge_finder.models import (
    BookSide,
    ExecMode,
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    PaperTradeRecord,
    PositionRecord,
    TelemetryEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
    monotonic_epoch_ns,
)
from edge_finder.orderbook import (
    CrossVenueBookPair,
    EventSlateState,
    L2OrderBook,
    SingleMarketState,
)
from edge_finder.parlay_pricer import ParlayCorrelationPricer
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.server import create_cockpit_app
from edge_finder.storage import (
    LedgerStore,
    ParquetReplayReader,
    ParquetTickRecorder,
    PortfolioLedger,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestClockDomainUnity(unittest.TestCase):
    """Verifies unified `monotonic_epoch_ns()` across WS frames, live oracles, scheduler, markouts, and LIP."""

    def test_monotonic_epoch_ns_unified_with_ws_and_oracles(self) -> None:
        t1 = monotonic_epoch_ns()
        t2 = monotonic_epoch_ns()
        self.assertGreater(t1, 1_700_000_000_000_000_000)
        self.assertGreaterEqual(t2, t1)

        pair = MatchedPair(
            pair_id="PAIR-CLK-1",
            title="Clock Unity Test",
            category="CRYPTO_15M",
            kalshi_ticker="KXBTC15M-TEST",
            poly_condition_id="0xcond",
            poly_yes_token_id="tok_yes",
            poly_no_token_id="tok_no",
            poly_fee_rate=0.05,
        )
        k_events = parse_kalshi_ws_frame(
            json.dumps(
                {
                    "type": "orderbook_snapshot",
                    "seq": 1,
                    "msg": {
                        "market_ticker": "KXBTC15M-TEST",
                        "yes": [[48, 100]],
                        "no": [[50, 100]],
                        "ts": 1_764_500_000,
                    },
                }
            ),
            {"KXBTC15M-TEST": "PAIR-CLK-1"},
        )
        p_events = parse_polymarket_ws_frame(
            json.dumps(
                {
                    "event_type": "book",
                    "asset_id": "tok_yes",
                    "timestamp": "1764500000000",
                    "bids": [{"price": "0.48", "size": "100"}],
                    "asks": [{"price": "0.50", "size": "100"}],
                }
            ),
            {"tok_yes": "PAIR-CLK-1"},
            Venue.POLY_GLOBAL,
        )
        tel_ev = build_telemetry_event(
            pair_id="PAIR-CLK-1",
            source="SYNTHETIC_BRTI",
            observed_ts_ms=1_764_500_000_000,
            published_ts_ms=1_764_500_000_050,
            payload={"spot": 95_000.0},
            recv_ns=monotonic_epoch_ns(),
        )
        self.assertEqual(len(k_events), 1)
        self.assertEqual(len(p_events), 1)
        self.assertLess(abs(k_events[0].recv_ns - tel_ev.recv_ns), 5_000_000_000)
        self.assertLess(abs(p_events[0].recv_ns - tel_ev.recv_ns), 5_000_000_000)

        # LiveOraclePoller live call (now_ms=None) uses monotonic_epoch_ns() (~1.76e18)
        bus = UnifiedEventBus()
        bus.register_pair(CrossVenueBookPair(pair))
        mock_transport = httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json=[
                    {
                        "icaoId": "KMDW",
                        "obsTime": 1_700_000_000,
                        "rawOb": "METAR KMDW 291853Z 18010KT 10SM CLR 22/10 A3000 RMK AO2 T02220100",
                    }
                ],
            )
        )

        async def _poll_live_metar() -> list[TelemetryEvent]:
            async with httpx.AsyncClient(transport=mock_transport) as http_client:
                poller = LiveOraclePoller(bus=bus, http_client=http_client)
                return await poller.poll_metar_once({"KMDW": "PAIR-CLK-1"}, now_ms=None)

        emitted = asyncio.run(_poll_live_metar())
        self.assertEqual(len(emitted), 1)
        self.assertGreater(emitted[0].recv_ns, 1_700_000_000_000_000_000)

    def test_token_bucket_markouts_and_lip_accrual_never_freeze(self) -> None:
        # 1. WriteTokenBucketScheduler refills smoothly across WS -> oracle/daemon ticks
        t0 = monotonic_epoch_ns()
        sched = WriteTokenBucketScheduler(
            capacity_tokens=40.0,
            refill_tokens_per_sec=20.0,
            amend_hysteresis_cents=0.75,
            initial_ns=t0,
        )
        for _ in range(15):
            self.assertTrue(
                sched.try_acquire(WritePriority.P2_QUOTE_AMEND, now_ns=t0, cost_tokens=1.0)
            )
        self.assertFalse(
            sched.try_acquire(WritePriority.P2_QUOTE_AMEND, now_ns=t0, cost_tokens=1.0)
        )
        # +250ms later in the same monotonic_epoch_ns domain -> +5 tokens refilled above 25.0 floor!
        self.assertTrue(
            sched.try_acquire(
                WritePriority.P2_QUOTE_AMEND,
                now_ns=t0 + 250_000_000,
                cost_tokens=1.0,
            )
        )

        # 2. SimulatedBroker +10s/+5m markouts do NOT fire prematurely on +50ms oracle TelemetryEvent,
        #    and LipQueueShieldedMakerStrategy accrues positive LIP credits across interleaved events.
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "clk.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=5_000.0)
                bus = UnifiedEventBus()
                inst = MarketInstrument(
                    market_id="KXCLK-MKT",
                    kalshi_ticker="KXCLK-MKT",
                    title="Clock Markout Test",
                    category="NCAAB",
                    venue=Venue.KALSHI,
                )
                bus.register_market(SingleMarketState(inst))
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                bus.subscribe_universal(sim.on_event)

                strat = LipQueueShieldedMakerStrategy(
                    broker=sim,
                    portfolio=portfolio,
                    lip_params=LipProgramParams(target_size_contracts=500.0, daily_pool_usd=360.0),
                    clip_contracts=20,
                )
                bus.subscribe_universal(strat.on_event)

                base_ns = monotonic_epoch_ns()
                base_ms = base_ns // 1_000_000

                async def _run() -> None:
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXCLK-MKT",
                            venue=Venue.KALSHI,
                            yes_bids=((48.0, 120.0),),
                            yes_asks=((52.0, 120.0),),
                            exchange_ts_ms=base_ms,
                            recv_ns=base_ns,
                            seq=1,
                        )
                    )
                    # Trade print sweeps resting YES bid at +1s
                    await bus.publish(
                        TradePrintEvent(
                            pair_id="KXCLK-MKT",
                            venue=Venue.KALSHI,
                            side=OrderSide.NO,
                            price_cents=48.0,
                            size=200.0,
                            exchange_ts_ms=base_ms + 1_000,
                            recv_ns=base_ns + 1_000_000_000,
                            trade_id="tr_clk_1",
                        )
                    )
                    # Oracle TelemetryEvent arrives +50ms after fill -> MUST NOT trigger +10s/+5m markout!
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXCLK-MKT",
                            source="LIVE_ORACLE",
                            observed_ts_ms=base_ms + 1_050,
                            published_ts_ms=base_ms + 1_050,
                            recv_ns=base_ns + 1_050_000_000,
                            payload={"ping": 1},
                        )
                    )

                asyncio.run(_run())
                fills_after_50ms = store.list_fills()
                self.assertEqual(len(fills_after_50ms), 1)
                self.assertIsNone(fills_after_50ms[0]["markout_10s_cents"])
                self.assertIsNone(fills_after_50ms[0]["markout_5m_cents"])

                # Now advance +12s and +305s -> +10s and +5m markouts record cleanly & LIP accrues!
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXCLK-MKT",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 120.0),),
                            yes_asks=((53.0, 120.0),),
                            exchange_ts_ms=base_ms + 13_000,
                            recv_ns=base_ns + 13_000_000_000,
                            seq=2,
                        )
                    )
                )
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXCLK-MKT",
                            venue=Venue.KALSHI,
                            yes_bids=((50.0, 120.0),),
                            yes_asks=((54.0, 120.0),),
                            exchange_ts_ms=base_ms + 306_000,
                            recv_ns=base_ns + 306_000_000_000,
                            seq=3,
                        )
                    )
                )
                fills_final = store.list_fills()
                self.assertIsNotNone(fills_final[0]["markout_10s_cents"])
                self.assertIsNotNone(fills_final[0]["markout_5m_cents"])
                self.assertGreater(strat._accrued_lip_usd, 0.0)
            finally:
                store.close()


class TestQuarantineAutoRecoveryAndQuietBookGuards(unittest.TestCase):
    """Verifies RiskGuardian auto-lifts seq-gap quarantine on authoritative L2_TICK snapshot & quiet-book guards."""

    def test_quarantined_market_auto_recovers_on_l2_tick_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "quar.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                inst = MarketInstrument(
                    market_id="KXQUAR-1",
                    kalshi_ticker="KXQUAR-1",
                    title="Quarantine Auto-Recovery",
                    category="MACRO",
                    venue=Venue.KALSHI,
                )
                bus.register_market(SingleMarketState(inst))
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                bus.subscribe_universal(sim.on_event)
                guardian = RiskGuardian(inner_broker=sim, bus=bus, portfolio=portfolio)
                bus.subscribe_universal(guardian.on_event)

                t0 = monotonic_epoch_ns()
                t0_ms = t0 // 1_000_000
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXQUAR-1",
                            venue=Venue.KALSHI,
                            yes_bids=((45.0, 100.0),),
                            yes_asks=((55.0, 100.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=t0,
                            seq=10,
                        )
                    )
                )
                # Trigger sequence gap (seq 10 -> seq 15)
                asyncio.run(
                    bus.publish(
                        L2DeltaEvent(
                            pair_id="KXQUAR-1",
                            venue=Venue.KALSHI,
                            side=BookSide.BID,
                            price_cents=46.0,
                            new_size=50.0,
                            is_absolute_size=True,
                            exchange_ts_ms=t0_ms + 50,
                            recv_ns=t0 + 50_000_000,
                            seq=15,
                        )
                    )
                )
                rej = guardian.submit_order(
                    OrderIntent(
                        client_order_id="q_test_1",
                        strategy_id="TEST",
                        pair_id="KXQUAR-1",
                        kalshi_ticker="KXQUAR-1",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=45.0,
                        contracts=10,
                        post_only=True,
                        submitted_recv_ns=t0 + 60_000_000,
                    ),
                    now_ns=t0 + 60_000_000,
                )
                self.assertEqual(rej.status, OrderStatus.REJECTED)
                self.assertIn("KXQUAR-1", guardian.quarantined_markets)

                # Synthetic BAR_1M_SYNTH snapshot must NOT lift live L2 quarantine
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXQUAR-1",
                            venue=Venue.KALSHI,
                            yes_bids=((45.0, 100.0),),
                            yes_asks=((55.0, 100.0),),
                            exchange_ts_ms=t0_ms + 100,
                            recv_ns=t0 + 100_000_000,
                            seq=16,
                            fidelity=FidelityTier.BAR_1M_SYNTH,
                        )
                    )
                )
                self.assertIn("KXQUAR-1", guardian.quarantined_markets)

                # Authoritative L2_TICK snapshot automatically lifts quarantine!
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXQUAR-1",
                            venue=Venue.KALSHI,
                            yes_bids=((46.0, 100.0),),
                            yes_asks=((54.0, 100.0),),
                            exchange_ts_ms=t0_ms + 200,
                            recv_ns=t0 + 200_000_000,
                            seq=20,
                            fidelity=FidelityTier.L2_TICK,
                        )
                    )
                )
                self.assertNotIn("KXQUAR-1", guardian.quarantined_markets)

                ok_ord = guardian.submit_order(
                    OrderIntent(
                        client_order_id="q_test_2",
                        strategy_id="TEST",
                        pair_id="KXQUAR-1",
                        kalshi_ticker="KXQUAR-1",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=46.0,
                        contracts=10,
                        post_only=True,
                        submitted_recv_ns=t0 + 250_000_000,
                    ),
                    now_ns=t0 + 250_000_000,
                )
                self.assertNotEqual(ok_ord.status, OrderStatus.REJECTED)
            finally:
                store.close()

    def test_quiet_orderbook_detects_ntm_pin_and_stale_oracle_on_paired_book(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "quiet.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                t_book_ms = 1_764_500_000_000
                close_ms = t_book_ms + 180_000  # 180s after initial snapshot (> 120s pin window)
                pair = MatchedPair(
                    pair_id="PAIR-QUIET-PIN",
                    title="Paired NTM Pin & Stale Oracle Test",
                    category="CRYPTO_15M",
                    kalshi_ticker="KXBTC15M-QUIET",
                    poly_condition_id="0xq",
                    poly_yes_token_id="ty",
                    poly_no_token_id="tn",
                    poly_fee_rate=0.05,
                    close_ts_ms=close_ms,
                )
                bus.register_pair(CrossVenueBookPair(pair))
                sim = SimulatedBroker(bus=bus, portfolio=portfolio)
                guardian = RiskGuardian(
                    inner_broker=sim,
                    bus=bus,
                    portfolio=portfolio,
                    limits=RiskLimits(ntm_pin_pull_window_sec=120.0, stale_telemetry_timeout_ms=60_000),
                    enforce_stale_telemetry=True,
                )
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="PAIR-QUIET-PIN",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 100.0),),
                            yes_asks=((51.0, 100.0),),
                            exchange_ts_ms=t_book_ms,
                            recv_ns=t_book_ms * 1_000_000,
                            seq=1,
                        )
                    )
                )
                asyncio.run(
                    bus.publish(
                        TelemetryEvent(
                            pair_id="PAIR-QUIET-PIN",
                            source="SYNTHETIC_BRTI",
                            observed_ts_ms=t_book_ms,
                            published_ts_ms=t_book_ms,
                            recv_ns=t_book_ms * 1_000_000,
                            payload={"spot": 95_000.0},
                        )
                    )
                )
                # At t_book_ms: 180s to close -> NOT in 120s NTM pin window, NOT stale
                self.assertFalse(
                    guardian._in_ntm_pin_window("PAIR-QUIET-PIN", Venue.KALSHI, now_ns=t_book_ms * 1_000_000)
                )
                self.assertFalse(
                    guardian._has_stale_telemetry("PAIR-QUIET-PIN", Venue.KALSHI, now_ns=t_book_ms * 1_000_000)
                )
                # 90 seconds pass with ZERO L2 deltas! Wall-anchored now_ns advances by +90s ->
                # 90s to close (<= 120s NTM pin window) AND 90s > 60s stale telemetry timeout!
                quiet_now_ns = (t_book_ms + 90_000) * 1_000_000
                self.assertTrue(
                    guardian._in_ntm_pin_window("PAIR-QUIET-PIN", Venue.KALSHI, now_ns=quiet_now_ns)
                )
                self.assertTrue(
                    guardian._has_stale_telemetry("PAIR-QUIET-PIN", Venue.KALSHI, now_ns=quiet_now_ns)
                )
            finally:
                store.close()


class TestParquetResilienceSqliteTransactionsAndBounds(unittest.TestCase):
    """Verifies Parquet atomic writes/quota/fault-isolation, k-way merge, SQLite transactions, LIMIT, and RAM bounds."""

    def test_parquet_recorder_atomic_quota_fault_isolation_and_kway_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ticks"
            rec = ParquetTickRecorder(root, flush_every=2, max_disk_bytes=1)
            base_ms = 1_764_500_000_000
            # Write 3 part files with interleaved recv_ns; max_disk_bytes=1 prunes older parts while keeping latest!
            for idx, r_ns in enumerate((300, 100, 200, 50, 400, 150), start=1):
                rec.record(
                    L2DeltaEvent(
                        pair_id="PAIR-PQ",
                        venue=Venue.KALSHI,
                        side=BookSide.BID,
                        price_cents=50.0,
                        new_size=float(idx),
                        is_absolute_size=True,
                        exchange_ts_ms=base_ms + idx,
                        recv_ns=r_ns,
                        seq=idx,
                    )
                )
            self.assertGreaterEqual(rec.pruned_files_count, 1)
            self.assertEqual(list(root.glob("**/*.tmp")), [])
            self.assertTrue(any(p.name == "part-00000003.parquet" for p in root.glob("**/part-*.parquet")))

            # Verify k-way heapq.merge global recv_ns ordering across multiple part files without pruning
            root2 = Path(tmp) / "ticks_merge"
            rec2 = ParquetTickRecorder(root2, flush_every=2, max_disk_bytes=50 * 1024 * 1024)
            for idx, r_ns in enumerate((500, 100, 400, 200, 600, 300), start=1):
                rec2.record(
                    TradePrintEvent(
                        pair_id="PAIR-PQ",
                        venue=Venue.KALSHI,
                        side=OrderSide.YES,
                        price_cents=51.0,
                        size=10.0,
                        exchange_ts_ms=base_ms + idx,
                        recv_ns=r_ns,
                        trade_id=f"tr_{r_ns}",
                    )
                )
            replayed_ns = [ev.recv_ns for ev in ParquetReplayReader(root2).iter_events()]
            self.assertEqual(replayed_ns, [100, 200, 300, 400, 500, 600])

            # Simulate disk-full OSError during pq.write_table -> NEVER raises out of UnifiedEventBus.publish!
            bus = UnifiedEventBus()
            bus.register_market(
                SingleMarketState(
                    MarketInstrument(
                        market_id="PAIR-PQ",
                        kalshi_ticker="PAIR-PQ",
                        title="PQ Fault Isolation",
                        category="MACRO",
                        venue=Venue.KALSHI,
                    )
                )
            )
            rec_err = ParquetTickRecorder(Path(tmp) / "ticks_err", flush_every=2)
            bus.subscribe_universal(rec_err.on_event)
            with patch.object(pq, "write_table", side_effect=OSError("Simulated ENOSPC disk full")):
                for seq_i in range(1, 5):
                    asyncio.run(
                        bus.publish(
                            TradePrintEvent(
                                pair_id="PAIR-PQ",
                                venue=Venue.KALSHI,
                                side=OrderSide.YES,
                                price_cents=50.0,
                                size=5.0,
                                exchange_ts_ms=base_ms + seq_i,
                                recv_ns=1_000 + seq_i,
                                trade_id=f"err_{seq_i}",
                            )
                        )
                    )
            self.assertGreaterEqual(rec_err.flush_errors, 1)
            self.assertLessEqual(len(rec_err._buf), 2)

    def test_sqlite_transaction_rollback_pragmas_sql_limit_and_4096_order_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "tx.db")
            try:
                busy_ms = store._conn.execute("PRAGMA busy_timeout").fetchone()[0]
                j_limit = store._conn.execute("PRAGMA journal_size_limit").fetchone()[0]
                self.assertGreaterEqual(int(busy_ms), 5000)
                self.assertEqual(int(j_limit), 67108864)

                # Rollback on exception inside outer transaction() leaves zero partial rows
                with self.assertRaises(RuntimeError):
                    with store.transaction():
                        store.upsert_position(
                            PositionRecord(
                                venue=Venue.KALSHI,
                                pair_id="ROLLBACK-MKT",
                                side=OrderSide.YES,
                                open_contracts=25,
                                avg_entry_cents=40.0,
                                cost_basis_usd=10.0,
                            )
                        )
                        raise RuntimeError("Simulated mid-transaction crash")
                self.assertEqual(store.list_positions(), [])

                # Nested savepoint rollback preserves outer transaction work
                with store.transaction():
                    store.upsert_position(
                        PositionRecord(
                            venue=Venue.KALSHI,
                            pair_id="OUTER-OK",
                            side=OrderSide.YES,
                            open_contracts=10,
                            avg_entry_cents=50.0,
                            cost_basis_usd=5.0,
                        )
                    )
                    with self.assertRaises(ValueError):
                        with store.transaction():
                            store.upsert_position(
                                PositionRecord(
                                    venue=Venue.KALSHI,
                                    pair_id="INNER-FAIL",
                                    side=OrderSide.NO,
                                    open_contracts=10,
                                    avg_entry_cents=50.0,
                                    cost_basis_usd=5.0,
                                )
                            )
                            raise ValueError("Abort inner savepoint only")
                pos_rows = store.list_positions()
                self.assertEqual([r["pair_id"] for r in pos_rows], ["OUTER-OK"])

                # Verify PortfolioLedger 1x atomic record_fill (+ RAM rollback), SQL LIMIT, and 4,096 order pruning
                store.upsert_pair(
                    MatchedPair(
                        pair_id="PAIR-LIM",
                        title="Limit Test Pair",
                        category="NCAAB",
                        kalshi_ticker="KXLIM",
                        poly_condition_id="0xlim",
                        poly_yes_token_id="ty_lim",
                        poly_no_token_id="tn_lim",
                        poly_fee_rate=0.03,
                    )
                )
                portfolio = PortfolioLedger(store, initial_cash_usd=50_000.0)
                for idx in range(5):
                    store.record_trade_idempotent(
                        PaperTradeRecord(
                            trade_id=f"TR-LIM-{idx}",
                            idempotency_key=f"idem_lim_{idx}",
                            strategy_id="TEST",
                            pair_id="PAIR-LIM",
                            exec_mode=ExecMode.TWO_LEG_LOCK,
                            contracts=10,
                            leg1_venue=Venue.KALSHI,
                            leg1_side=OrderSide.YES,
                            leg1_vwap_cents=45.0,
                            leg1_fee_usd=0.10,
                            leg2_venue=Venue.POLY_US,
                            leg2_side=OrderSide.NO,
                            leg2_vwap_cents=50.0,
                            leg2_fee_usd=0.05,
                            gross_gap_cents=5.0,
                            net_edge_cents=3.5,
                            total_outlay_usd=9.65,
                            locked_profit_usd=0.35,
                            signal_recv_ns=1_000 + idx,
                            rationale="limit test",
                        )
                    )
                self.assertEqual(len(store.list_trades(limit=2)), 2)

                for idx in range(6):
                    o = portfolio.create_and_reserve_order(
                        OrderIntent(
                            client_order_id=f"coid_{idx}",
                            strategy_id="TEST",
                            pair_id="PAIR-LIM",
                            kalshi_ticker="KXLIM",
                            venue=Venue.KALSHI,
                            action=OrderAction.BUY,
                            side=OrderSide.YES,
                            limit_price_cents=40.0,
                            contracts=4,
                            post_only=True,
                            submitted_recv_ns=2_000 + idx,
                        ),
                        status=OrderStatus.RESTING,
                    )
                    portfolio.record_fill(
                        order_id=o.order_id,
                        contracts=4,
                        fill_price_cents=40.0,
                        liquidity_role=LiquidityRole.MAKER,
                        fill_recv_ns=3_000 + idx,
                    )
                portfolio.assert_double_entry_invariant()
                self.assertEqual(len(store.list_orders(limit=3)), 3)
                self.assertEqual(len(store.list_fills(limit=2)), 2)

                # Verify RAM rollback in record_fill if SQLite persistence raises mid-transaction
                o_fail = portfolio.create_and_reserve_order(
                    OrderIntent(
                        client_order_id="coid_fail_rollback",
                        strategy_id="TEST",
                        pair_id="PAIR-LIM",
                        kalshi_ticker="KXLIM",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=40.0,
                        contracts=4,
                        post_only=True,
                        submitted_recv_ns=3_999,
                    ),
                    status=OrderStatus.RESTING,
                )
                cash_before_fail = portfolio.cash_usd
                res_before_fail = portfolio.reserved_cash_usd
                with patch.object(store, "insert_fill", side_effect=RuntimeError("Simulated DB write failure")):
                    with self.assertRaises(RuntimeError):
                        portfolio.record_fill(
                            order_id=o_fail.order_id,
                            contracts=4,
                            fill_price_cents=40.0,
                            liquidity_role=LiquidityRole.MAKER,
                            fill_recv_ns=4_000,
                        )
                self.assertAlmostEqual(portfolio.cash_usd, cash_before_fail, places=6)
                self.assertAlmostEqual(portfolio.reserved_cash_usd, res_before_fail, places=6)
                self.assertEqual(o_fail.status, OrderStatus.RESTING)
                self.assertEqual(o_fail.remaining_contracts, 4)
                portfolio.assert_double_entry_invariant()

                # Insert 4,200 canceled terminal orders in memory -> pruned to <= 4,096 while active stay indexed!
                active_keep = portfolio.create_and_reserve_order(
                    OrderIntent(
                        client_order_id="coid_active_keep",
                        strategy_id="TEST",
                        pair_id="PAIR-ACTIVE",
                        kalshi_ticker="KXACT",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=25.0,
                        contracts=4,
                        post_only=True,
                        submitted_recv_ns=9_999,
                    ),
                    status=OrderStatus.RESTING,
                )
                for idx in range(4_200):
                    oid = f"TERM-{idx:05d}"
                    term_rec = active_keep.__class__(
                        order_id=oid,
                        client_order_id=f"term_{idx}",
                        strategy_id="TEST",
                        pair_id="PAIR-TERM",
                        kalshi_ticker="KXTERM",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=25.0,
                        requested_contracts=4,
                        filled_contracts=0,
                        remaining_contracts=0,
                        tif=TimeInForce.GTC,
                        post_only=True,
                        status=OrderStatus.CANCELED,
                        reserved_cash_usd=0.0,
                        queue_ahead_contracts=0.0,
                        order_group_id=None,
                        slate_id=None,
                        submitted_recv_ns=10_000 + idx,
                        active_recv_ns=10_000 + idx,
                        updated_recv_ns=10_000 + idx,
                        reject_reason="CANCELED",
                        rationale="",
                    )
                    portfolio._sync_order_index(term_rec)
                self.assertLessEqual(len(portfolio.orders), 4_096)
                self.assertIn(active_keep.order_id, portfolio.orders)
                self.assertIn(active_keep.order_id, portfolio._active_orders_by_pair["PAIR-ACTIVE"])
            finally:
                store.close()


class TestLipEngineSlateRiskAndMakerSim(unittest.TestCase):
    """Verifies LIP inventory-unwind unclamping, 281-bin histogram, Poly fusion/pull, and atomic slate risk."""

    def test_lip_inventory_unwind_unclamping_and_ex_self_share(self) -> None:
        book = L2OrderBook("KXLIP-UNWIND", Venue.KALSHI)
        book.apply_snapshot(
            L2SnapshotEvent(
                pair_id="KXLIP-UNWIND",
                venue=Venue.KALSHI,
                yes_bids=((50.0, 50.0), (48.0, 250.0)),
                yes_asks=((54.0, 50.0), (56.0, 250.0)),
                exchange_ts_ms=1_764_500_000_000,
                recv_ns=1_764_500_000_000_000_000,
                seq=1,
            )
        )
        params = LipProgramParams(target_size_contracts=1_000.0, discount_factor=0.80, daily_pool_usd=200.0)

        # Ex-self LIP share increases when subtracting our own resting size from existing_score
        ev_raw = LipOptimalPlacementEngine.compute_lip_reference_prices(book, params, our_clip_contracts=40)
        ev_ex_self = LipOptimalPlacementEngine.compute_lip_reference_prices(
            book, params, our_clip_contracts=40, own_resting_yes_bid_sz=150.0
        )
        self.assertGreater(ev_ex_self.est_lip_share_pct, ev_raw.est_lip_share_pct)

        # Flat inventory: bid is anchored at queue-shielded ref_yes_bid_cents (48c)
        plan_flat = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book,
            params,
            fair_yes_prob=0.62,
            net_yes_inventory=0,
            clip_contracts=40,
            max_inventory_contracts=200,
        )
        self.assertEqual(plan_flat.bid_yes_cents, 48.0)

        # Short YES inventory (-180 contracts): bid steps ABOVE ref_yes_bid_cents (48c) toward best_yes_ask - 1c!
        plan_short_yes = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book,
            params,
            fair_yes_prob=0.62,
            net_yes_inventory=-180,
            clip_contracts=40,
            max_inventory_contracts=200,
        )
        self.assertGreater(plan_short_yes.bid_yes_cents, 48.0)
        self.assertLessEqual(plan_short_yes.bid_yes_cents, 53.0)
        self.assertTrue(plan_short_yes.should_quote_yes)

        # Long YES inventory (+180 contracts) with bearish fair_yes_prob=0.38: NO bid steps ABOVE ref_no_bid (44c)!
        plan_long_yes = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book,
            params,
            fair_yes_prob=0.38,
            net_yes_inventory=180,
            clip_contracts=40,
            max_inventory_contracts=200,
        )
        self.assertGreater(plan_long_yes.bid_no_cents, 44.0)
        self.assertLess(plan_long_yes.implied_yes_ask_cents, 56.0)
        self.assertTrue(plan_long_yes.should_quote_no)

        # Verify directional tapered_deci_cent boundary rounding (never crossing 10.0c bid or 90.0c ask!)
        self.assertEqual(next_valid_tick(10.0, tick_deci_cent=True), 11.0)
        self.assertEqual(ceil_valid_tick(10.1, tick_deci_cent=True), 11.0)
        self.assertEqual(prev_valid_tick(90.0, tick_deci_cent=True), 89.0)
        self.assertEqual(floor_valid_tick(89.9, tick_deci_cent=True), 89.0)

    def test_lip_histogram_poly_toxic_pull_shield_hazard_and_backtest_parity(self) -> None:
        # 1. Verify canonical backtest demo preserves total_maker_fills == 2 & dmm_application_ready
        demo = run_lip_rebate_backtest_demo(bankroll_usd=10_000.0)
        self.assertEqual(demo["dmm_scorecard"]["total_maker_fills"], 2)
        self.assertTrue(demo["dmm_scorecard"]["dmm_application_ready"])

        # 2. Verify 281-bin O(1) spread histogram (odd & even N), Polymarket >=3.5c toxic pull, & 500ms/2s shield hazard
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "lip_poly.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                pair = MatchedPair(
                    pair_id="PAIR-LIP-POLY",
                    title="Kalshi vs Polymarket Lead Pull",
                    category="NCAAB",
                    kalshi_ticker="KXNCAAMB-POLY",
                    poly_condition_id="0xpoly",
                    poly_yes_token_id="tok_y",
                    poly_no_token_id="tok_n",
                    poly_fee_rate=0.0,
                    rule_verified=True,
                )
                bus.register_pair(CrossVenueBookPair(pair))
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                bus.subscribe_universal(sim.on_event)
                strat = LipQueueShieldedMakerStrategy(
                    broker=sim,
                    portfolio=portfolio,
                    lip_params=LipProgramParams(target_size_contracts=500.0),
                    clip_contracts=20,
                    enforce_mod4_congruence=True,
                )
                bus.subscribe_universal(strat.on_event)
                self.assertEqual(len(strat._spread_hist_bins), 282)
                for sp in (2.0, 4.0, 6.0, 12.0):
                    strat._record_quoted_spread(sp)
                self.assertAlmostEqual(strat.median_quoted_spread_cents(), 5.0, places=2)
                strat._record_quoted_spread(4.0)
                self.assertAlmostEqual(strat.median_quoted_spread_cents(), 4.0, places=2)
                self.assertGreaterEqual(strat.p90_quoted_spread_cents(), 6.0)

                t0 = monotonic_epoch_ns()
                t0_ms = t0 // 1_000_000
                # Sync both Kalshi (48/52, mid=50c) and Polymarket (55/57, micro ~56c -> +6c toxic bullish lead!)
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="PAIR-LIP-POLY",
                            venue=Venue.POLY_GLOBAL,
                            yes_bids=((55.0, 200.0),),
                            yes_asks=((57.0, 200.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=t0,
                            seq=1,
                        )
                    )
                )
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="PAIR-LIP-POLY",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 40.0), (48.0, 150.0)),
                            yes_asks=((51.0, 40.0), (52.0, 150.0)),
                            exchange_ts_ms=t0_ms + 10,
                            recv_ns=t0 + 10_000_000,
                            seq=1,
                        )
                    )
                )
                # Polymarket bullish lead >= +3.5c pulls exposed NO bid (short YES ask)!
                self.assertGreaterEqual(strat.poly_lead_pulls_triggered, 1)
                active_sides = {o.side for o in sim.active_orders(pair_id="PAIR-LIP-POLY")}
                self.assertNotIn(OrderSide.NO, active_sides)

                # Now calm Poly back to 50c so both sides quote behind 40c cannon-fodder shield,
                # then collapse top-of-book shield within 100ms (<= 500ms hazard window) -> shield_hazard_pulls!
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="PAIR-LIP-POLY",
                            venue=Venue.POLY_GLOBAL,
                            yes_bids=((49.5, 200.0),),
                            yes_asks=((50.5, 200.0),),
                            exchange_ts_ms=t0_ms + 50,
                            recv_ns=t0 + 50_000_000,
                            seq=2,
                        )
                    )
                )
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="PAIR-LIP-POLY",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 80.0), (48.0, 150.0)),
                            yes_asks=((51.0, 80.0), (52.0, 150.0)),
                            exchange_ts_ms=t0_ms + 60,
                            recv_ns=t0 + 60_000_000,
                            seq=2,
                        )
                    )
                )
                asyncio.run(
                    bus.publish(
                        L2DeltaEvent(
                            pair_id="PAIR-LIP-POLY",
                            venue=Venue.KALSHI,
                            side=BookSide.BID,
                            price_cents=49.0,
                            new_size=5.0,  # 80 -> 5 (< 25% of 80 within 100ms!)
                            is_absolute_size=True,
                            exchange_ts_ms=t0_ms + 160,
                            recv_ns=t0 + 160_000_000,
                            seq=3,
                        )
                    )
                )
                self.assertGreaterEqual(strat.shield_hazard_pulls, 1)
            finally:
                store.close()

    def test_partial_fill_reload_and_position_aware_cancel_depletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "sim_pos.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=5_000.0)
                bus = UnifiedEventBus()
                inst = MarketInstrument(
                    market_id="KXSIM-POS",
                    kalshi_ticker="KXSIM-POS",
                    title="Position-Aware Queue & Reload Test",
                    category="NCAAB",
                    venue=Venue.KALSHI,
                )
                bus.register_market(SingleMarketState(inst))
                sim = SimulatedBroker(
                    bus=bus,
                    portfolio=portfolio,
                    submit_latency_ns=0,
                    cancel_latency_ns=0,
                    cont_kukanov_cancel_eta=0.50,
                )
                bus.subscribe_universal(sim.on_event)

                t0 = monotonic_epoch_ns()
                t0_ms = t0 // 1_000_000
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXSIM-POS",
                            venue=Venue.KALSHI,
                            yes_bids=((48.0, 100.0),),
                            yes_asks=((52.0, 100.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=t0,
                            seq=1,
                        )
                    )
                )
                ord_mid = sim.submit_order(
                    OrderIntent(
                        client_order_id="pos_mid_1",
                        strategy_id="MANUAL_Q",
                        pair_id="KXSIM-POS",
                        kalshi_ticker="KXSIM-POS",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=48.0,
                        contracts=10,
                        post_only=True,
                        submitted_recv_ns=t0 + 1_000,
                    ),
                    now_ns=t0 + 1_000,
                )
                self.assertAlmostEqual(ord_mid.queue_ahead_contracts, 100.0, places=4)

                # Depth behind our order grows to 200 (our order is at 100 / 200 = 0.50 mid-queue),
                # then 80 contracts cancel -> eff_eta = 0.50 * 0.50 = 0.25 -> q_ahead = 100 - 20 = 80.0!
                asyncio.run(
                    bus.publish(
                        L2DeltaEvent(
                            pair_id="KXSIM-POS",
                            venue=Venue.KALSHI,
                            side=BookSide.BID,
                            price_cents=48.0,
                            new_size=200.0,
                            is_absolute_size=True,
                            exchange_ts_ms=t0_ms + 10,
                            recv_ns=t0 + 10_000_000,
                            seq=2,
                        )
                    )
                )
                asyncio.run(
                    bus.publish(
                        L2DeltaEvent(
                            pair_id="KXSIM-POS",
                            venue=Venue.KALSHI,
                            side=BookSide.BID,
                            price_cents=48.0,
                            new_size=120.0,
                            is_absolute_size=True,
                            exchange_ts_ms=t0_ms + 20,
                            recv_ns=t0 + 20_000_000,
                            seq=3,
                        )
                    )
                )
                self.assertAlmostEqual(ord_mid.queue_ahead_contracts, 80.0, places=4)

                # Verify 100ms-TTL Trade/Delta commutativity (Delta -> Trade == 1.0x total depletion, never 1.5x!):
                # Current visible at 48.0 is 120.0, ord_mid.queue_ahead is 80.0 (pos_frac = 80 / 120 = 2/3, eff_eta = 1/3).
                # Step A: L2Delta drops 120 -> 90 (drop=30) at +200ms (>100ms after prior cancel) -> credits 10, q_ahead=70.
                # Step B: Matching TradePrint(size=30) arrives 5ms later -> deducts remaining 20 -> exact q_ahead == 50.0!
                asyncio.run(
                    bus.publish(
                        L2DeltaEvent(
                            pair_id="KXSIM-POS",
                            venue=Venue.KALSHI,
                            side=BookSide.BID,
                            price_cents=48.0,
                            new_size=90.0,
                            is_absolute_size=True,
                            exchange_ts_ms=t0_ms + 250,
                            recv_ns=t0 + 250_000_000,
                            seq=4,
                        )
                    )
                )
                asyncio.run(
                    bus.publish(
                        TradePrintEvent(
                            pair_id="KXSIM-POS",
                            venue=Venue.KALSHI,
                            side=OrderSide.NO,
                            price_cents=48.0,
                            size=30.0,
                            exchange_ts_ms=t0_ms + 255,
                            recv_ns=t0 + 255_000_000,
                            trade_id="tr_commute_30",
                        )
                    )
                )
                self.assertAlmostEqual(ord_mid.queue_ahead_contracts, 50.0, places=4)
                sim.cancel_order(ord_mid.order_id, now_ns=t0 + 260_000_000)

                # Partial-fill reload (< 0.5 * clip_contracts) in LipQueueShieldedMakerStrategy
                strat = LipQueueShieldedMakerStrategy(
                    broker=sim,
                    portfolio=portfolio,
                    lip_params=LipProgramParams(target_size_contracts=500.0),
                    clip_contracts=20,
                )
                bus.subscribe_universal(strat.on_event)
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXSIM-POS",
                            venue=Venue.KALSHI,
                            yes_bids=((48.0, 100.0),),
                            yes_asks=((52.0, 100.0),),
                            exchange_ts_ms=t0_ms + 300,
                            recv_ns=t0 + 300_000_000,
                            seq=5,
                        )
                    )
                )
                # Sweep 100 ahead + 12 of our 20 contracts -> remaining_contracts = 8 (< 10 = 0.5 * 20)!
                asyncio.run(
                    bus.publish(
                        TradePrintEvent(
                            pair_id="KXSIM-POS",
                            venue=Venue.KALSHI,
                            side=OrderSide.NO,
                            price_cents=48.0,
                            size=112.0,
                            exchange_ts_ms=t0_ms + 310,
                            recv_ns=t0 + 310_000_000,
                            trade_id="tr_partial_112",
                        )
                    )
                )
                # Note strat.on_event already ran on TradePrintEvent and reloaded remaining_contracts back to 20!
                self.assertGreaterEqual(strat.orders_amended, 1)
                yes_orders = [
                    o
                    for o in sim.active_orders(pair_id="KXSIM-POS", strategy_id=strat.STRATEGY_ID)
                    if o.side == OrderSide.YES
                ]
                self.assertEqual(len(yes_orders), 1)
                self.assertEqual(yes_orders[0].remaining_contracts, 20)
            finally:
                store.close()

    def test_atomic_state_space_true_slate_risk_and_discrete_slate_kelly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "slate.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=1_000.0)
                bus = UnifiedEventBus()
                slate = EventSlateState(slate_id="KXHIGH-SLATE", title="Temp Brackets", mutually_exclusive=True)
                brackets = [
                    ("KXHIGH-B1", None, 70.0),
                    ("KXHIGH-B2", 70.0, 75.0),
                    ("KXHIGH-B3", 75.0, 80.0),
                    ("KXHIGH-B4", 80.0, None),
                ]
                for leg_id, lo, hi in brackets:
                    inst = MarketInstrument(
                        market_id=leg_id,
                        kalshi_ticker=leg_id,
                        title=leg_id,
                        category="WEATHER",
                        venue=Venue.KALSHI,
                        slate_id="KXHIGH-SLATE",
                        strike_floor=lo,
                        strike_cap=hi,
                        kalshi_multiplier=0.0,  # $0-fee test for exact crisp arithmetic
                    )
                    portfolio.register_fee_pair(inst.as_matched_pair())
                    slate.add_leg(SingleMarketState(inst))
                bus.register_slate(slate)

                # Hold 100 NO @ 75c across all 4 mutually exclusive brackets:
                # Naive additive slate_exposure_usd = 4 * $75 = $300.00 (30% of $1k -> would breach 6% = $60 cap!),
                # BUT at most ONE bracket can resolve YES, so 3 NO legs ALWAYS pay $300 -> true loss == $0.00!
                for leg_id, _, _ in brackets:
                    o = portfolio.create_and_reserve_order(
                        OrderIntent(
                            client_order_id=f"no_{leg_id}",
                            strategy_id="SLATE_ARB",
                            pair_id=leg_id,
                            kalshi_ticker=leg_id,
                            venue=Venue.KALSHI,
                            action=OrderAction.BUY,
                            side=OrderSide.NO,
                            limit_price_cents=75.0,
                            contracts=100,
                            post_only=True,
                            slate_id="KXHIGH-SLATE",
                            submitted_recv_ns=1_000,
                        ),
                        status=OrderStatus.RESTING,
                    )
                    portfolio.record_fill(
                        order_id=o.order_id,
                        contracts=100,
                        fill_price_cents=75.0,
                        liquidity_role=LiquidityRole.MAKER,
                        fill_recv_ns=2_000,
                    )
                naive_exp = portfolio.slate_exposure_usd("KXHIGH-SLATE", [b[0] for b in brackets])
                true_risk = portfolio.true_slate_risk_usd(slate)
                self.assertAlmostEqual(naive_exp, 300.0, places=4)
                self.assertAlmostEqual(true_risk, 0.0, places=4)

                # Verify discrete_slate_kelly_contracts respects fee sawtooth & slate risk cap
                sim = SimulatedBroker(bus=bus, portfolio=portfolio)
                guardian = RiskGuardian(
                    inner_broker=sim,
                    bus=bus,
                    portfolio=portfolio,
                    limits=RiskLimits(max_single_market_frac=0.20, max_correlated_slate_frac=0.10),
                )
                kelly_cts = guardian.discrete_slate_kelly_contracts(
                    slate=slate,
                    leg_id="KXHIGH-B2",
                    side=OrderSide.YES,
                    ask_price_cents=25.0,
                    calibrated_prob=0.40,
                    prob_std_error=0.0,
                    post_only=True,
                )
                kelly_shrunk = guardian.discrete_slate_kelly_contracts(
                    slate=slate,
                    leg_id="KXHIGH-B2",
                    side=OrderSide.YES,
                    ask_price_cents=25.0,
                    calibrated_prob=0.40,
                    prob_std_error=0.25,
                    post_only=True,
                )
                kelly_lock = guardian.discrete_slate_kelly_contracts(
                    slate=slate,
                    leg_id="KXHIGH-B2",
                    side=OrderSide.YES,
                    ask_price_cents=25.0,
                    calibrated_prob=1.0,
                    post_only=True,
                )
                self.assertGreater(kelly_cts, 0)
                self.assertLess(kelly_shrunk, kelly_cts)
                self.assertGreater(kelly_lock, 0)
            finally:
                store.close()


class TestCrossDeskTailHedgeFastCoreV05AndUiInvariants(unittest.TestCase):
    """Verifies CrossDeskTailHedgeSolver, SGOV KKT floor, FastCore v0.5.0 parity, zero-dict L2OrderBook, & UI."""

    def test_cross_desk_tail_hedge_solver_and_sgov_opportunity_floor(self) -> None:
        quote = CrossDeskTailHedgeSolver.compute_optimal_kalshi_hedge(
            equity_symbol="SPY",
            equity_notional_usd=5_000.0,
            kalshi_ticker="KXINX-26DEC-CRASH",
            kalshi_yes_ask_cents=22.0,
            physical_event_prob=0.26,
            calm_return_mean=0.0020,
            calm_return_sd=0.0085,
            crash_return_mean=-0.0300,
            crash_return_sd=0.0180,
            total_desk_bankroll_usd=15_000.0,
            is_maker=True,
        )
        self.assertEqual(quote.hedge_side, "YES")
        self.assertAlmostEqual(quote.min_variance_contracts_exact, 5_000.0 * 0.032, places=2)
        self.assertGreater(quote.alpha_kelly_contracts_exact, quote.min_variance_contracts_exact)
        self.assertGreater(quote.cvar_99_contracts_exact, 0.0)
        self.assertGreater(quote.recommended_contracts, 0)
        self.assertLess(quote.cvar_99_hedged_usd, quote.cvar_99_unhedged_usd)
        self.assertGreaterEqual(quote.quantization_slack_usd, 0.0)
        self.assertLessEqual(
            quote.quantization_slack_usd,
            0.50 * quote.effective_cost_per_contract_usd + 1e-6,
        )

        snap_eq = build_default_equities_snapshot(15_000.0)
        self.assertEqual(len(snap_eq["cross_desk_hedge_quotes"]), 5)
        self.assertEqual(
            [q["equity_symbol"] for q in snap_eq["cross_desk_hedge_quotes"]],
            ["SPY", "QQQ", "TLT", "SMH", "IWM"],
        )
        self.assertIn("quantization_slack_usd", snap_eq)

        # Meta-Allocator SGOV 4.5% opportunity floor vs 0.0 default slack floor
        res_default = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=500_000.0),
            CALIBRATED_2026_STRATEGIES,
        )
        res_sgov = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=500_000.0, opportunity_cost_floor_annual=0.045),
            CALIBRATED_2026_STRATEGIES,
        )
        self.assertEqual(res_default.shadow_collateral_rate_annual, 0.0)
        self.assertGreaterEqual(res_sgov.shadow_collateral_rate_annual, 0.045)
        self.assertLessEqual(res_sgov.total_locked_capital_usd, res_default.total_locked_capital_usd)

    def test_fastcore_v05_slate_bregman_pava_copula_parity_and_zero_dict_orderbook(self) -> None:
        self.assertTrue(FASTCORE_VERSION.startswith(("0.5.0", "0.6.0", "0.7.0", "0.8.0", "0.9.0")))

        # 1. Weighted Logit-Simplex Bregman Projection (mutually_exclusive=True)
        raw_me = [0.28, 0.46, 0.34]
        weights = [100.0, 250.0, 80.0]
        proj_me = fast_project_coherent_slate_probs(raw_me, weights, mutually_exclusive=True)
        proj_me_py = fast_project_coherent_slate_probs_py(raw_me, weights, mutually_exclusive=True)
        self.assertAlmostEqual(sum(proj_me), 1.0, places=12)
        for a, b in zip(proj_me, proj_me_py):
            self.assertAlmostEqual(a, b, places=9)

        # 2. O(M) Weighted Antitonic PAVA (mutually_exclusive=False: Survival P(X > K_1) >= P(X > K_2) >= ...)
        raw_surv = [0.78, 0.68, 0.74, 0.42]  # Non-monotone inversion between K_2 (0.68) and K_3 (0.74)
        proj_surv = fast_project_coherent_slate_probs(raw_surv, [100.0, 100.0, 100.0, 100.0], mutually_exclusive=False)
        proj_surv_py = fast_project_coherent_slate_probs_py(
            raw_surv, [100.0, 100.0, 100.0, 100.0], mutually_exclusive=False
        )
        for i in range(len(proj_surv) - 1):
            self.assertGreaterEqual(proj_surv[i], proj_surv[i + 1] - 1e-12)
        for a, b in zip(proj_surv, proj_surv_py):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(proj_surv[1], 0.71, places=6)
        self.assertAlmostEqual(proj_surv[2], 0.71, places=6)

        # 3. Student-t Copula Parlay parity & tail-dependence dominance over Gaussian copula
        probs_3 = [0.25, 0.25, 0.25]
        corr_3 = [[1.0, 0.55, 0.55], [0.55, 1.0, 0.55], [0.55, 0.55, 1.0]]
        cop = fast_student_t_copula_parlay(probs_3, corr_3, df=4.0, n_sims=20_000, seed=42)
        cop_py = fast_student_t_copula_parlay_py(probs_3, corr_3, df=4.0, n_sims=20_000, seed=42)
        for k in cop_py:
            self.assertAlmostEqual(cop[k], cop_py[k], places=6)
        self.assertGreater(cop["student_t_copula_prob"], cop["gaussian_copula_prob"])

        g_pricer, t_pricer = ParlayCorrelationPricer.multi_leg_copula_prob(
            probs_3, corr_3, df_t=4.0, samples=20_000, seed=42
        )
        self.assertAlmostEqual(g_pricer, cop["gaussian_copula_prob"], places=6)
        self.assertAlmostEqual(t_pricer, cop["student_t_copula_prob"], places=6)

        # 4. Zero-dict L2OrderBook hot-path verification
        fb = FastDeciCentBook("FAST-1", "KALSHI")
        self.assertFalse(fb.has_liquidity())
        ob = L2OrderBook("PAIR-LAZY", Venue.KALSHI)
        self.assertFalse(ob.has_liquidity())
        ob.apply_snapshot(
            L2SnapshotEvent(
                pair_id="PAIR-LAZY",
                venue=Venue.KALSHI,
                yes_bids=((48.5, 100.0), (47.0, 50.0)),
                yes_asks=((51.5, 100.0), (53.0, 50.0)),
                exchange_ts_ms=1_764_500_000_000,
                recv_ns=1_000,
                seq=1,
            )
        )
        for step in range(1, 25):
            ob.apply_delta(
                L2DeltaEvent(
                    pair_id="PAIR-LAZY",
                    venue=Venue.KALSHI,
                    side=BookSide.BID,
                    price_cents=48.5,
                    new_size=100.0 + step,
                    is_absolute_size=True,
                    exchange_ts_ms=1_764_500_000_000 + step,
                    recv_ns=1_000 + step,
                    seq=1 + step,
                )
            )
        # Hot-path BBO/mid/spread/has_liquidity NEVER materialized Python dict caches!
        self.assertTrue(ob.has_liquidity())
        self.assertEqual(ob.best_yes_bid, (48.5, 124.0))
        self.assertEqual(ob.best_yes_ask, (51.5, 100.0))
        self.assertTrue(ob._bids_dirty)
        self.assertTrue(ob._asks_dirty)
        # Lazy dict materializes on demand and setter remains backward-compatible
        self.assertEqual(ob.yes_bids[48.5], 124.0)
        self.assertFalse(ob._bids_dirty)
        ob.yes_bids = {49.0: 80.0}
        self.assertEqual(ob.best_yes_bid, (49.0, 80.0))

    def test_package_227_exports_api_state_hedges_ui_sliders_and_readme_router(self) -> None:
        # 1. Mandatory Invariant: len(edge_finder.__all__) == 227
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)

        # 2. UI HTML zero duplicate IDs, v4.0 header, Port 8001 link, security shield, Space shortcut, min="100"
        ui_path = REPO_ROOT / "ui" / "index.html"
        html = ui_path.read_text(encoding="utf-8")
        all_ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertIn("v4.0 · FastCore", html)
        self.assertIn('href="http://127.0.0.1:8001"', html)
        self.assertIn('id="security-shield-badge"', html)
        self.assertIn("fetchSecurityStatusSnapshot()", html)
        self.assertIn("e.code === 'Space'", html)
        for slider_id in (
            "tier-bankroll-slider",
            "scanner-bankroll-slider",
            "comp-bankroll-slider",
            "eq-equity-slider",
            "pool-slider",
        ):
            m = re.search(rf'<input[^>]*\bid="{slider_id}"[^>]*>', html)
            self.assertIsNotNone(m, f"Missing slider {slider_id}")
            self.assertIn('min="100"', m.group(0), f"Slider {slider_id} min is not 100")

        # 3. README 4-line Where to Start router callout at top
        readme_lines = (REPO_ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        self.assertTrue(
            readme_lines[0].startswith(
                "> **Where to Start (IC Voters · $100 Canary Operators · Student Analysts)**"
            )
        )

        # 4. /api/state exposes cross_desk_hedge_quotes + quantization_slack_usd cleanly
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "srv.db")
            try:
                bus = UnifiedEventBus()
                app = create_cockpit_app(bus=bus, ledger=store, ui_html_path=ui_path)
                client = TestClient(app)
                resp = client.get("/api/state")
                self.assertEqual(resp.status_code, 200)
                snap = resp.json()
                json.dumps(snap, allow_nan=False)
                self.assertEqual(len(snap["cross_desk_hedge_quotes"]), 5)
                self.assertIn("quantization_slack_usd", snap)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
