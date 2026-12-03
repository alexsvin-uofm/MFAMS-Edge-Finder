# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // V3.1 LIP SHIELD, CLOUD & DISCORD TESTS    ·░▒▓ ║
# ║ ──── Rule 3.13(f) 1/5th Shield · Priority Bucket · Crash Recovery   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit & end-to-end integration tests for `MFAMS Edge Finder v3.1`:
  1. `edge_finder/lip_rebate_maker.py`:
     - Kalshi Rule 3.13(f) `1/5th Target Size` Reference-Price ladder walker & queue shield,
     - Complete-set dual-bid pricing across all 4 `MakerRebateRegime` modes,
     - Logit Avellaneda-Stoikov inventory skew & `VPIN` spread widening,
     - `LipQueueShieldedMakerStrategy` + `SimulatedBroker` + `PortfolioLedger` end-to-end
       simulation (cannon-fodder absorption, `$1.00` complete-set netting, `+10s`/`+5m`
       markouts, `VPIN` emergency pull, and `MarketMakerApplicationScorecard`).
  2. `edge_finder/discord_notifier.py`:
     - `25 msg / 60s` priority-partitioned rolling token bucket (`P2_INFO` reserves `8`,
       `P1_WARNING` reserves `5`, `P0_CRITICAL` punches through emergency reserve),
     - Typed desk embeds (`send_kill_switch_alert`, `send_vpin_toxicity_alert`,
       `send_fill_alert`, `send_dmm_scorecard_digest`) & async dry-run outbox capture.
  3. `edge_finder/cloud_daemon.py`:
     - `KALSHI_LIVE_CANARY` safety lock (`PermissionError` without `allow_live_money=True`),
     - `CloudDaemonConfig.from_env` parsing,
     - `CloudTraderDaemon` telemetry bridge, `99c` maintenance tick, `graceful_shutdown`
       quote drain, and crash-safe SQLite WAL recovery preserving `assert_double_entry_invariant()`.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from edge_finder.cloud_daemon import (
    CloudDaemonConfig,
    CloudDaemonMode,
    CloudTraderDaemon,
    build_default_cloud_status_snapshot,
)
from edge_finder.discord_notifier import (
    AlertSeverity,
    DiscordAlertNotifier,
)
from edge_finder.lip_rebate_maker import (
    LipOptimalPlacementEngine,
    LipProgramParams,
    MakerRebateRegime,
    build_default_lip_maker_snapshot,
    run_lip_rebate_backtest_demo,
)
from edge_finder.models import (
    FillRecord,
    L2SnapshotEvent,
    LiquidityRole,
    OrderAction,
    OrderSide,
    TelemetryEvent,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import L2OrderBook


class TestLipRebateMakerEngine(unittest.TestCase):
    """Tests Kalshi `LIP` `1/5th Target Size` queue shielding and complete-set rebate math."""

    def _build_canonical_book(self) -> L2OrderBook:
        book = L2OrderBook("KXNCAAMB-TEST-ML", Venue.KALSHI)
        snap = L2SnapshotEvent(
            pair_id="KXNCAAMB-TEST-ML",
            venue=Venue.KALSHI,
            yes_bids=((50.0, 60.0), (49.0, 70.0), (48.0, 90.0), (46.0, 150.0)),
            yes_asks=((51.0, 60.0), (52.0, 70.0), (53.0, 90.0), (55.0, 150.0)),
            exchange_ts_ms=1_764_432_000_000,
            recv_ns=1_764_432_000_000_000_000,
            seq=1,
        )
        book.apply_snapshot(snap)
        return book

    def test_lip_program_params_validation(self) -> None:
        params = LipProgramParams(target_size_contracts=1_000.0, discount_factor=0.80, daily_pool_usd=180.0)
        self.assertAlmostEqual(params.ref_depth_threshold_contracts, 200.0, places=4)

        with self.assertRaises(ValueError):
            LipProgramParams(target_size_contracts=0.0)
        with self.assertRaises(ValueError):
            LipProgramParams(discount_factor=0.0)
        with self.assertRaises(ValueError):
            LipProgramParams(discount_factor=1.05)
        with self.assertRaises(ValueError):
            LipProgramParams(daily_pool_usd=-10.0)

    def test_compute_lip_reference_prices_and_queue_shield(self) -> None:
        book = self._build_canonical_book()
        params = LipProgramParams(target_size_contracts=1_000.0, discount_factor=0.80, daily_pool_usd=180.0)
        ev = LipOptimalPlacementEngine.compute_lip_reference_prices(book, params, our_clip_contracts=50)

        # Cumulative YES Bids: 60 (50c) + 70 (49c) = 130 < 200; + 90 (48c) = 220 >= 200 => Ref = 48c!
        self.assertEqual(ev.best_yes_bid_cents, 50.0)
        self.assertEqual(ev.best_yes_ask_cents, 51.0)
        self.assertEqual(ev.ref_yes_bid_cents, 48.0)
        self.assertEqual(ev.ref_yes_ask_cents, 53.0)
        self.assertEqual(ev.ref_no_bid_cents, 47.0)
        self.assertEqual(ev.queue_shield_contracts_yes_bid, 130.0)
        self.assertEqual(ev.queue_shield_contracts_no_bid, 130.0)
        self.assertFalse(ev.bid_depth_shortfall)
        self.assertFalse(ev.ask_depth_shortfall)
        self.assertGreater(ev.est_lip_credit_per_hour_usd, 0.0)
        self.assertGreater(ev.est_lip_share_pct, 0.0)

    def test_thin_and_empty_book_shortfall_guards(self) -> None:
        thin_book = L2OrderBook("KXTHIN-TEST", Venue.KALSHI)
        thin_book.apply_snapshot(
            L2SnapshotEvent(
                pair_id="KXTHIN-TEST",
                venue=Venue.KALSHI,
                yes_bids=((49.0, 25.0), (47.0, 30.0)),
                yes_asks=((52.0, 20.0), (54.0, 35.0)),
                exchange_ts_ms=1_764_432_000_000,
                recv_ns=1_764_432_000_000_000_000,
                seq=1,
            )
        )
        params = LipProgramParams(target_size_contracts=1_000.0, discount_factor=0.80, daily_pool_usd=120.0)
        ev_thin = LipOptimalPlacementEngine.compute_lip_reference_prices(thin_book, params, our_clip_contracts=25)
        self.assertTrue(ev_thin.bid_depth_shortfall)
        self.assertTrue(ev_thin.ask_depth_shortfall)
        self.assertEqual(ev_thin.ref_yes_bid_cents, 47.0)
        self.assertEqual(ev_thin.ref_yes_ask_cents, 54.0)
        self.assertEqual(ev_thin.queue_shield_contracts_yes_bid, 25.0)
        self.assertEqual(ev_thin.queue_shield_contracts_no_bid, 20.0)

        empty_book = L2OrderBook("KXEMPTY-TEST", Venue.KALSHI)
        ev_empty = LipOptimalPlacementEngine.compute_lip_reference_prices(empty_book, params, our_clip_contracts=25)
        self.assertTrue(ev_empty.bid_depth_shortfall)
        self.assertTrue(ev_empty.ask_depth_shortfall)
        self.assertLess(ev_empty.ref_yes_bid_cents, ev_empty.ref_yes_ask_cents)

    def test_complete_set_rebate_regimes_inventory_skew_and_vpin_widening(self) -> None:
        book = self._build_canonical_book()
        params = LipProgramParams(target_size_contracts=1_000.0, discount_factor=0.80, daily_pool_usd=180.0)

        p_zero = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book, params, regime=MakerRebateRegime.KALSHI_STANDARD_ZERO_FEE, clip_contracts=50
        )
        p_dmm = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book, params, regime=MakerRebateRegime.KALSHI_DMM_WAIVED, clip_contracts=50
        )
        p_cliff = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book, params, regime=MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG, clip_contracts=50
        )
        p_poly = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book, params, regime=MakerRebateRegime.POLYMARKET_TAKER_REBATE_POOL, clip_contracts=50
        )

        # Standard M=0 and DMM Waived pay exact $0 maker fees
        self.assertEqual(p_zero.maker_fee_roundtrip_cents, 0.0)
        self.assertEqual(p_zero.taker_fee_rebate_roundtrip_cents, 0.0)
        self.assertEqual(p_dmm.maker_fee_roundtrip_cents, 0.0)

        # CLIFF pays standard maker fee AND receives positive combo taker rebate share
        self.assertGreater(p_cliff.maker_fee_roundtrip_cents, 0.0)
        self.assertGreater(p_cliff.taker_fee_rebate_roundtrip_cents, 0.0)

        # Polymarket pays $0 maker fee AND receives positive taker-fee pool rebate
        self.assertEqual(p_poly.maker_fee_roundtrip_cents, 0.0)
        self.assertGreater(p_poly.taker_fee_rebate_roundtrip_cents, 0.0)
        self.assertGreater(p_poly.net_roundtrip_edge_cents, p_zero.net_roundtrip_edge_cents)

        # Inventory skew: holding +220 YES contracts lowers bid_yes_cents below flat-inventory 48c
        p_long_yes = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book,
            params,
            regime=MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG,
            net_yes_inventory=220,
            max_inventory_contracts=200,
            clip_contracts=50,
        )
        self.assertLess(p_long_yes.bid_yes_cents, p_cliff.bid_yes_cents)
        self.assertFalse(p_long_yes.should_quote_yes)
        self.assertTrue(p_long_yes.should_quote_no)

        # VPIN spread multiplier widens complete-set spread
        p_vpin = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book,
            params,
            regime=MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG,
            vpin_spread_multiplier=3.5,
            clip_contracts=50,
        )
        self.assertGreater(p_vpin.gross_locked_spread_cents, p_cliff.gross_locked_spread_cents)
        self.assertLess(p_vpin.complete_set_cost_cents, p_cliff.complete_set_cost_cents)

    def test_end_to_end_lip_backtest_demo_and_dmm_scorecard(self) -> None:
        res = run_lip_rebate_backtest_demo(
            bankroll_usd=10_000.0,
            target_size_contracts=1_000.0,
            daily_pool_usd=180.0,
            regime=MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG,
        )
        json.dumps(res, allow_nan=False)

        bs = res["backtest_summary"]
        sc = res["dmm_scorecard"]
        self.assertTrue(bs["double_entry_balanced"])
        self.assertGreater(bs["trading_realized_pnl_usd"], 0.0)
        self.assertGreater(bs["ending_cash_usd"], bs["initial_cash_usd"])
        self.assertGreater(bs["accrued_lip_usd"], 0.0)
        self.assertGreater(bs["accrued_taker_rebates_usd"], 0.0)
        self.assertGreater(bs["total_net_profit_with_incentives_usd"], bs["trading_realized_pnl_usd"])

        self.assertEqual(sc["total_maker_fills"], 2)
        self.assertEqual(sc["vpin_toxic_pulls"], 1)
        self.assertEqual(sc["queue_shielded_quote_pct"], 100.0)
        self.assertGreater(sc["mean_markout_10s_cents"], 0.0)
        self.assertGreater(sc["mean_markout_5m_cents"], 0.0)
        self.assertTrue(sc["dmm_application_ready"])

        # Fallback invalid regime string cleanly defaults to KALSHI_CLIFF_COMBO_LEG
        snap_fallback = build_default_lip_maker_snapshot(regime="UNKNOWN_REGIME_NAME")
        self.assertEqual(snap_fallback["regime"], "KALSHI_CLIFF_COMBO_LEG")


class TestDiscordAlertNotifier(unittest.TestCase):
    """Tests priority-partitioned `25/60s` token bucket reserving `P0_CRITICAL` slots."""

    def test_priority_token_bucket_reserves_emergency_slots_for_kill_switch(self) -> None:
        notifier = DiscordAlertNotifier(webhook_url="", dry_run=True)
        t0 = 1_000.0

        # 1. P2_INFO reserves 8 tokens out of 25 => exactly 17 P2 alerts allowed in 60s
        for i in range(17):
            p = notifier.build_embed_payload(
                severity=AlertSeverity.P2_INFO,
                title=f"Fill #{i}",
                description="Maker fill",
            )
            r = notifier.send_payload_sync(p, severity=AlertSeverity.P2_INFO, now_sec=t0 + i * 0.1)
            self.assertTrue(r.delivered)
            self.assertFalse(r.throttled)

        # 18th P2_INFO must throttle so P1/P0 aren't starved
        p18 = notifier.build_embed_payload(
            severity=AlertSeverity.P2_INFO,
            title="Fill #18",
            description="Burst overflow",
        )
        r18 = notifier.send_payload_sync(p18, severity=AlertSeverity.P2_INFO, now_sec=t0 + 2.0)
        self.assertFalse(r18.delivered)
        self.assertTrue(r18.throttled)
        self.assertEqual(r18.status_code, 429)

        # 2. P1_WARNING reserves 5 tokens => 3 P1 warnings still go through (used 17 -> 20)
        for j in range(3):
            rw = notifier.send_vpin_toxicity_alert(
                pair_id="KXNCAAMB-TEST",
                vpin=0.74,
                vpin_cdf=0.96,
                action="PULL_QUOTES",
                now_sec=t0 + 3.0 + j * 0.1,
            )
            self.assertTrue(rw.delivered)
        rw_blocked = notifier.send_vpin_toxicity_alert(
            pair_id="KXNCAAMB-TEST",
            vpin=0.79,
            vpin_cdf=0.98,
            action="PULL_QUOTES",
            now_sec=t0 + 4.0,
        )
        self.assertFalse(rw_blocked.delivered)
        self.assertTrue(rw_blocked.throttled)

        # 3. P0_CRITICAL has 0 reserve => all 5 emergency kill-switch slots punch right through!
        for k in range(5):
            rk = notifier.send_kill_switch_alert(
                reason=f"DAILY_DRAWDOWN_BREACH_{k}",
                equity_usd=9_700.0,
                cancelled_orders=4,
                region="us-east-1",
                now_sec=t0 + 5.0 + k * 0.1,
            )
            self.assertTrue(rk.delivered)
            self.assertIn("@here", rk.payload["content"])

        # 26th message in 60s window hits hard 25/60s cap even for P0
        rk_cap = notifier.send_kill_switch_alert(
            reason="HARD_CAP",
            equity_usd=9_700.0,
            cancelled_orders=0,
            now_sec=t0 + 6.0,
        )
        self.assertFalse(rk_cap.delivered)
        self.assertTrue(rk_cap.throttled)

        # 4. Advancing 61s expires rolling window and restores full capacity
        r_recovered = notifier.send_payload_sync(p18, severity=AlertSeverity.P2_INFO, now_sec=t0 + 67.0)
        self.assertTrue(r_recovered.delivered)

    def test_typed_fill_and_async_dry_run_dispatch(self) -> None:
        notifier = DiscordAlertNotifier(webhook_url="", dry_run=True)
        fill = FillRecord(
            fill_id="fill_001",
            order_id="ord_001",
            client_order_id="cli_001",
            strategy_id="POD_LIP_SHIELD_REBATE_MAKER",
            pair_id="KXHIGHCHI-DAEMON-70T74",
            venue=Venue.KALSHI,
            action=OrderAction.BUY,
            side=OrderSide.YES,
            fill_price_cents=48.0,
            yes_price_cents=48.0,
            contracts=25,
            liquidity_role=LiquidityRole.MAKER,
            fee_usd=0.0,
            realized_pnl_delta_usd=0.0,
            fill_recv_ns=1_764_432_000_000_000_000,
        )
        res_fill = notifier.send_fill_alert(fill, lip_hourly_usd=1.45)
        self.assertTrue(res_fill.delivered)
        self.assertIn("MAKER FILL", res_fill.title)

        async_payload = notifier.build_embed_payload(
            severity=AlertSeverity.P2_INFO,
            title="Async Ping",
            description="Test async outbox",
        )
        res_async = asyncio.run(notifier.send_payload_async(async_payload))
        self.assertTrue(res_async.delivered)
        self.assertEqual(len(notifier.outbox), 2)


class TestCloudTraderDaemon(unittest.TestCase):
    """Tests `us-east-1` `CloudTraderDaemon` safety locks, telemetry bridge & crash recovery."""

    def test_live_canary_blocks_without_explicit_safety_env_unlock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = CloudDaemonConfig(
                mode=CloudDaemonMode.KALSHI_LIVE_CANARY,
                allow_live_money=False,
                db_path=Path(tmp) / "blocked.db",
                ticks_dir=Path(tmp) / "ticks",
            )
            with self.assertRaises(PermissionError):
                CloudTraderDaemon(cfg)

    def test_config_from_env_parses_cleanly(self) -> None:
        env_patch = {
            "MFAMS_DAEMON_MODE": "SHADOW_PAPER",
            "CLOUD_REGION": "us-east-1",
            "MFAMS_BANKROLL_USD": "5000",
            "MFAMS_REBATE_REGIME": "KALSHI_DMM_WAIVED",
            "MFAMS_CLIP_CONTRACTS": "40",
            "KALSHI_ALLOW_LIVE_MONEY": "false",
        }
        with patch.dict(os.environ, env_patch, clear=False):
            cfg = CloudDaemonConfig.from_env()
        self.assertEqual(cfg.mode, CloudDaemonMode.SHADOW_PAPER)
        self.assertEqual(cfg.cloud_region, "us-east-1")
        self.assertEqual(cfg.bankroll_usd, 5_000.0)
        self.assertEqual(cfg.rebate_regime, MakerRebateRegime.KALSHI_DMM_WAIVED)
        self.assertEqual(cfg.clip_contracts, 40)
        self.assertFalse(cfg.allow_live_money)

    def test_daemon_lifecycle_discord_bridge_and_sqlite_crash_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "daemon_wal.db"
            ticks_dir = Path(tmp) / "ticks"
            cfg = CloudDaemonConfig(
                mode=CloudDaemonMode.SHADOW_PAPER,
                cloud_region="us-east-1",
                bankroll_usd=5_000.0,
                db_path=db_path,
                ticks_dir=ticks_dir,
                clip_contracts=25,
            )

            # 1. Boot primary daemon, post resting quotes, execute 1 maker fill, persist snapshot
            daemon1 = CloudTraderDaemon(cfg)
            pair_id = daemon1.instruments[0].market_id
            t0_ms = 1_764_432_000_000
            t0_ns = t0_ms * 1_000_000

            async def _run_session_1() -> None:
                await daemon1.bus.publish(
                    L2SnapshotEvent(
                        pair_id=pair_id,
                        venue=Venue.KALSHI,
                        yes_bids=((50.0, 60.0), (49.0, 70.0), (48.0, 90.0), (46.0, 150.0)),
                        yes_asks=((51.0, 60.0), (52.0, 70.0), (53.0, 90.0), (55.0, 150.0)),
                        exchange_ts_ms=t0_ms,
                        recv_ns=t0_ns,
                        seq=1,
                    )
                )
                await daemon1.bus.publish(
                    TradePrintEvent(
                        pair_id=pair_id,
                        venue=Venue.KALSHI,
                        side=OrderSide.NO,
                        price_cents=48.0,
                        size=130.0,
                        exchange_ts_ms=t0_ms + 11_000,
                        recv_ns=t0_ns + 11_000_000_000,
                        trade_id="tr_daemon_fill_1",
                    )
                )
                # Trigger VPIN pull alert
                await daemon1.bus.publish(
                    TelemetryEvent(
                        pair_id=pair_id,
                        source="VPIN_MONITOR",
                        observed_ts_ms=t0_ms + 20_000,
                        published_ts_ms=t0_ms + 20_000,
                        recv_ns=t0_ns + 20_000_000_000,
                        payload={"should_pull_quotes": True, "vpin_spread_multiplier": 3.0},
                    )
                )

            asyncio.run(_run_session_1())
            maint = daemon1.run_maintenance_tick(now_ns=t0_ns + 25_000_000_000, send_digest=True)
            self.assertEqual(maint["maintenance_cycles"], 1)
            daemon1.portfolio.assert_double_entry_invariant()

            # Verify fill + VPIN + digest alerts were captured in Discord outbox
            titles = [e["embeds"][0]["title"] for e in daemon1.notifier.outbox]
            self.assertTrue(any("MAKER FILL" in t for t in titles))
            self.assertTrue(any("VPIN Toxic Flow Shield" in t for t in titles))
            self.assertTrue(any("Scorecard Digest" in t for t in titles))

            # Simulate abrupt container crash by closing SQLite store WITHOUT settling open position
            daemon1.store.close()

            # 2. Reboot secondary daemon on the exact same SQLite WAL ledger and verify recovery
            daemon2 = CloudTraderDaemon(cfg)
            try:
                self.assertGreaterEqual(daemon2.recovered_positions_count, 1)
                daemon2.portfolio.assert_double_entry_invariant()
                snap2 = daemon2.status_snapshot()
                json.dumps(snap2, allow_nan=False)
                self.assertTrue(snap2["healthy"])
                self.assertGreaterEqual(snap2["recovered_positions_on_boot"], 1)
            finally:
                drain = daemon2.graceful_shutdown(reason="TEST_COMPLETE")
                self.assertFalse(drain["already_shutdown"])
                # Idempotent second call
                self.assertTrue(daemon2.graceful_shutdown()["already_shutdown"])

    def test_default_cloud_status_snapshot_sanitized(self) -> None:
        snap = build_default_cloud_status_snapshot(
            bankroll_usd=2_500.0,
            cloud_region="us-east-1",
            mode="KALSHI_LIVE_CANARY",  # Forced down to safe SHADOW_PAPER in preview
        )
        json.dumps(snap, allow_nan=False)
        self.assertEqual(snap["mode"], "SHADOW_PAPER")
        self.assertTrue(snap["healthy"])
        self.assertGreaterEqual(len(snap["recent_discord_embeds"]), 1)


if __name__ == "__main__":
    unittest.main()
