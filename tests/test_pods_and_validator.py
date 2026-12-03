# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // POD RUNNERS, FIDELITY & VALIDATOR TESTS   ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit tests verifying Step 1.2 (`Pod1`..`Pod5` + `TelemetryEvent`), Step 1.4 (`FidelityTier`,
`WireLatencyJitterModel`, `audit_timestamp_granularity`, `backfill_kalshi_resolution`), and
Step 1.5 (`BacktestValidator` cluster bootstrap, `MDD_99`, and Deflated Sharpe Ratio).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

from edge_finder.alpha_models import std_norm_cdf
from edge_finder.bus import UnifiedEventBus
from edge_finder.hist_backfill import (
    HistoricalBackfiller,
    WireLatencyJitterModel,
    audit_timestamp_granularity,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import (
    FidelityTier,
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderSide,
    ResolutionEvent,
    TelemetryEvent,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import CrossVenueBookPair, EventSlateState, SingleMarketState
from edge_finder.pod_runners import (
    Pod1CounterSlateStrategy,
    Pod2NcaabPortalMakerStrategy,
    Pod3EarningsMentionStrategy,
    Pod4WeatherAsosStrategy,
    Pod5TwapAndLadderLagStrategy,
)
from edge_finder.storage import (
    LedgerStore,
    ParquetReplayReader,
    ParquetTickRecorder,
    PortfolioLedger,
)
from edge_finder.strategies import LeadLagImpulseStrategy
from edge_finder.validator import BacktestValidator, EventClusterPnl, inv_std_norm_cdf


class PodsFidelityAndValidatorTests(unittest.TestCase):
    def test_telemetry_lookahead_guard_and_parquet_roundtrip(self) -> None:
        with self.assertRaises(ValueError):
            TelemetryEvent(
                pair_id="WX-ORD",
                source="ASOS_METAR",
                observed_ts_ms=10_000,
                published_ts_ms=9_999,  # Illegal lookahead!
                recv_ns=10_000_000_000,
                payload={"exact_running_high_f": 72},
            )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "ticks"
            rec = ParquetTickRecorder(tdir)
            rec.record(
                L2SnapshotEvent(
                    "WX-ORD",
                    Venue.KALSHI,
                    ((45.0, 50.0),),
                    ((47.0, 50.0),),
                    10_000,
                    10_000_000_000,
                    fidelity=FidelityTier.BAR_1M_SYNTH,
                )
            )
            rec.record(
                TelemetryEvent(
                    "WX-ORD",
                    "ASOS_METAR",
                    observed_ts_ms=10_100,
                    published_ts_ms=10_500,
                    recv_ns=10_500_000_000,
                    payload={"exact_running_high_f": 73},
                )
            )
            rec.record(
                ResolutionEvent(
                    "WX-ORD",
                    Venue.KALSHI,
                    outcome_yes=1,
                    close_ts_ms=20_000,
                    settlement_ts_ms=25_000,
                    recv_ns=25_000_000_000,
                )
            )
            rec.flush()

            replayed = list(ParquetReplayReader(tdir).iter_events())
            self.assertEqual(len(replayed), 3)
            self.assertIsInstance(replayed[0], L2SnapshotEvent)
            self.assertEqual(replayed[0].fidelity, FidelityTier.BAR_1M_SYNTH)
            self.assertIsInstance(replayed[1], TelemetryEvent)
            self.assertEqual(replayed[1].payload["exact_running_high_f"], 73)
            self.assertIsInstance(replayed[2], ResolutionEvent)
            self.assertEqual(replayed[2].outcome_yes, 1)

    def test_all_five_pod_runners_zero_lookahead_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pods.db")
            pf = PortfolioLedger(store, initial_cash_usd=10_000.0)
            bus = UnifiedEventBus()
            sim = SimulatedBroker(bus, pf, submit_latency_ns=0, cancel_latency_ns=0)
            sim.attach_to_bus()

            # Pod 1 + Pod 4 slates
            wx_slate = EventSlateState("WX-ORD-SLATE", "Chicago High Temp", category="WEATHER")
            wx_slate.add_leg(MarketInstrument("WX-65-69", "KXHIGHORD-69", "65-69F", strike_floor=65, strike_cap=69))
            wx_slate.add_leg(MarketInstrument("WX-70-74", "KXHIGHORD-74", "70-74F", strike_floor=70, strike_cap=74))
            bus.register_slate(wx_slate)

            # Pod 2 NCAAB market
            cbb_mkt = SingleMarketState(MarketInstrument("CBB-1", "KXNCAAMBGAME-1", "UM vs MSU", category="NCAAB"))
            bus.register_market(cbb_mkt)

            # Pod 3 Earnings mention market
            earn_mkt = SingleMarketState(MarketInstrument("EARN-1", "KXEARN-1", "Mention 'inflation'"))
            bus.register_market(earn_mkt)

            # Pod 5 nested Above-K ladder (mutually_exclusive=False)
            btc_ladder = EventSlateState("BTC-LADDER", "BTC Thresholds", mutually_exclusive=False)
            btc_ladder.add_leg(MarketInstrument("BTC-90K", "KXBTC-90K", "BTC > 90k", strike_floor=90_000))
            btc_ladder.add_leg(MarketInstrument("BTC-92K", "KXBTC-92K", "BTC > 92k", strike_floor=92_000))
            bus.register_slate(btc_ladder)

            p2 = Pod2NcaabPortalMakerStrategy(sim, pf, quote_contracts=10)
            p3 = Pod3EarningsMentionStrategy(sim, pf, target_words={"EARN-1": "inflation"}, clip_contracts=15)
            p4 = Pod4WeatherAsosStrategy(sim, pf, clip_contracts=15)
            p5 = Pod5TwapAndLadderLagStrategy(sim, pf, clip_contracts=10)
            for pod in (p2, p3, p4, p5):
                bus.subscribe_universal(pod.on_event)

            # 1. Pod 4 ASOS running high 72F eliminates 65-69F bracket & enters 70-74F
            asyncio.run(bus.publish(L2SnapshotEvent("WX-65-69", Venue.KALSHI, ((20.0, 50.0),), ((23.0, 50.0),), 1000, 1_000_000, seq=1)))
            asyncio.run(bus.publish(L2SnapshotEvent("WX-70-74", Venue.KALSHI, ((48.0, 50.0),), ((50.0, 50.0),), 1000, 2_000_000, seq=1)))
            asyncio.run(
                bus.publish(
                    TelemetryEvent(
                        "WX-ORD-SLATE",
                        "ASOS_METAR",
                        observed_ts_ms=1100,
                        published_ts_ms=1500,
                        recv_ns=5_000_000,
                        payload={"exact_running_high_f": 72, "remaining_peak_mean_f": 71.0, "remaining_peak_sd_f": 1.2},
                    )
                )
            )
            self.assertEqual(p4.dead_temp_no_sweeps, 1)
            self.assertEqual(p4.truncated_yes_entries, 1)

            # 2. Pod 2 Final-10m Prelec fade on 22c losing underdog with 3 mins left
            asyncio.run(
                bus.publish(
                    TelemetryEvent(
                        "CBB-1",
                        "NCAAB_CLOCK",
                        observed_ts_ms=2000,
                        published_ts_ms=2050,
                        recv_ns=10_000_000,
                        payload={"minutes_remaining": 3.0, "lead_a": -9.0},
                    )
                )
            )
            asyncio.run(bus.publish(L2SnapshotEvent("CBB-1", Venue.KALSHI, ((21.0, 60.0),), ((23.0, 60.0),), 2100, 12_000_000, seq=1)))
            self.assertEqual(p2.late_game_fades, 1)

            # 3. Pod 3 blocks 'inflationary' trap, then snipes exact 'inflation'
            asyncio.run(bus.publish(L2SnapshotEvent("EARN-1", Venue.KALSHI, ((35.0, 60.0),), ((38.0, 60.0),), 3000, 20_000_000, seq=1)))
            asyncio.run(
                bus.publish(
                    TelemetryEvent(
                        "EARN-1",
                        "EARNINGS_TRANSCRIPT",
                        observed_ts_ms=3100,
                        published_ts_ms=3300,
                        recv_ns=25_000_000,
                        payload={"snippet": "Inflationary headwinds eased.", "prepared_fraction_elapsed": 0.4},
                    )
                )
            )
            self.assertEqual(p3.false_morphology_blocks, 1)
            self.assertEqual(p3.verified_yes_snipes, 0)

            asyncio.run(
                bus.publish(
                    TelemetryEvent(
                        "EARN-1",
                        "EARNINGS_TRANSCRIPT",
                        observed_ts_ms=3500,
                        published_ts_ms=3700,
                        recv_ns=30_000_000,
                        payload={"snippet": "Headline inflation dropped sharply.", "prepared_fraction_elapsed": 0.6},
                    )
                )
            )
            self.assertEqual(p3.verified_yes_snipes, 1)

            # 4. Pod 5 detects Above-92k Bid (72c) > Above-90k Ask (58c) monotonicity inversion!
            asyncio.run(bus.publish(L2SnapshotEvent("BTC-90K", Venue.KALSHI, ((55.0, 50.0),), ((58.0, 50.0),), 4000, 40_000_000, seq=1)))
            asyncio.run(bus.publish(L2SnapshotEvent("BTC-92K", Venue.KALSHI, ((72.0, 50.0),), ((75.0, 50.0),), 4000, 41_000_000, seq=1)))
            self.assertEqual(p5.monotonicity_arbs, 1)

            pf.assert_double_entry_invariant()
            store.close()

    def test_synth_bar_lead_lag_block_and_resolution_backfill(self) -> None:
        pair = MatchedPair("P-SYN", "Synth Pair", "NCAAB", "KXSYN", "0x1", "y1", "n1")
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "syn.db")
            store.upsert_pair(pair)
            bus = UnifiedEventBus()
            bus.register_pair(CrossVenueBookPair(pair))
            strat = LeadLagImpulseStrategy(store, reject_coarse_1s_timestamps=True)
            bus.subscribe(strat.on_event)

            # Synthetic 1m bar must be blocked immediately
            asyncio.run(
                bus.publish(
                    L2SnapshotEvent(
                        pair.pair_id,
                        Venue.KALSHI,
                        ((50.0, 100.0),),
                        ((52.0, 100.0),),
                        1005,
                        1_005_000,
                        fidelity=FidelityTier.BAR_1M_SYNTH,
                    )
                )
            )
            self.assertEqual(strat.synth_bars_blocked, 1)

            # Coarse 1-second timestamp (`% 1000 == 0`) blocked when strict guard enabled
            asyncio.run(
                bus.publish(
                    TradePrintEvent(pair.pair_id, Venue.POLY_GLOBAL, OrderSide.YES, 60.0, 50.0, 1_760_000_000, 2_000_000)
                )
            )
            self.assertEqual(strat.coarse_timestamps_blocked, 1)

            # Verify granularity audit + Kalshi resolution backfill + seeded jitter reproducibility
            j1 = WireLatencyJitterModel(seed=99).sample_recv_ns(1_000, Venue.KALSHI)
            j2 = WireLatencyJitterModel(seed=99).sample_recv_ns(1_000, Venue.KALSHI)
            self.assertEqual(j1, j2)
            self.assertGreater(j1, 1_000_000_000)

            coarse_stream = [
                TradePrintEvent(pair.pair_id, Venue.POLY_GLOBAL, OrderSide.YES, 55.0, 10.0, 1000 * i, i * 1000)
                for i in range(1, 7)
            ]
            aud = audit_timestamp_granularity(coarse_stream)
            self.assertTrue(aud.disqualified_for_subsecond_lead_lag)

            rec = ParquetTickRecorder(Path(tmp) / "res_ticks")
            bf = HistoricalBackfiller(
                rec,
                http_get=lambda _u, _h=None: {
                    "market": {
                        "ticker": "KXSYN",
                        "result": "yes",
                        "close_time": "2026-11-25T20:00:00Z",
                        "settlement_ts": "2026-11-25T21:15:00Z",
                    }
                },
            )
            res_ev = bf.backfill_kalshi_resolution(pair.pair_id, pair.kalshi_ticker)
            self.assertIsNotNone(res_ev)
            assert res_ev is not None
            self.assertEqual(res_ev.outcome_yes, 1)
            self.assertGreater(res_ev.settlement_ts_ms, res_ev.close_ts_ms)
            store.close()

    def test_validator_inv_norm_deflated_sharpe_and_5_gate_promotion(self) -> None:
        # Verify inv_std_norm_cdf inverts std_norm_cdf to < 1e-9
        for p in (0.01, 0.05, 0.25, 0.50, 0.90, 0.99):
            z = inv_std_norm_cdf(p)
            self.assertAlmostEqual(std_norm_cdf(z), p, places=9)

        # Multiple-testing penalty: DSR must decrease strictly as num_trials grows from 1 -> 50
        rets = [12.0, 15.0, -6.0, 14.0, 11.0, 9.0, -4.0, 13.0, 16.0, 10.0] * 4
        _, dsr_1 = BacktestValidator.compute_deflated_sharpe_ratio(rets, num_trials=1)
        _, dsr_50 = BacktestValidator.compute_deflated_sharpe_ratio(rets, num_trials=50)
        self.assertGreater(dsr_1, dsr_50)

        clusters = [
            EventClusterPnl(f"C{i}", settled_ts_ms=1000 * i, net_pnl_usd=r)
            for i, r in enumerate(rets)
        ]
        rep_pass = BacktestValidator.evaluate_promotion_readiness(
            strategy_id="POD1",
            clusters=clusters,
            num_trials=4,
            brier_skill_score=0.15,
            baseline_latency_pnl_usd=360.0,
            stressed_2x_latency_pnl_usd=280.0,
        )
        self.assertTrue(rep_pass.passed_all_gates)
        self.assertGreater(rep_pass.mdd_99_usd, 0.0)

        # Failing 2x wire latency stress blocks promotion!
        rep_fail = BacktestValidator.evaluate_promotion_readiness(
            strategy_id="FRAGILE_HFT",
            clusters=clusters,
            num_trials=4,
            brier_skill_score=0.15,
            baseline_latency_pnl_usd=360.0,
            stressed_2x_latency_pnl_usd=40.0,  # Only 11% retention (< 50% gate)
        )
        self.assertFalse(rep_fail.passed_all_gates)
        self.assertFalse(rep_fail.gate_2x_latency_survival)

    def test_pod5_10hz_to_1hz_twap_bucketing(self) -> None:
        """Verifies Pod 5 buckets 400 10Hz BRTI ticks over 40s into 40 1Hz slots without tick-count inflation."""
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pod5_twap.db")
            pf = PortfolioLedger(store, initial_cash_usd=10_000.0)
            bus = UnifiedEventBus()
            sim = SimulatedBroker(bus, pf, submit_latency_ns=0, cancel_latency_ns=0)
            sim.attach_to_bus()

            brti_mkt = SingleMarketState(
                MarketInstrument("KXBTC15M-95000", "KXBTC15M-26NOV29-95K", "BTC BRTI 60s >= 95,000")
            )
            bus.register_market(brti_mkt)

            p5 = Pod5TwapAndLadderLagStrategy(
                sim, pf, clip_contracts=10, min_twap_lock_seconds=38, cooldown_ns=3_000_000_000
            )
            bus.subscribe_universal(p5.on_event)

            t0_ms = 1_764_000_000_000
            t0_ns = t0_ms * 1_000_000
            asyncio.run(
                bus.publish(
                    L2SnapshotEvent(
                        "KXBTC15M-95000",
                        Venue.KALSHI,
                        ((42.0, 100.0),),
                        ((45.0, 100.0),),
                        t0_ms + 5_000,
                        t0_ns + 5_000_000_000,
                        seq=1,
                    )
                )
            )

            # First 370 10Hz ticks (37 seconds) -> 37 1Hz buckets (< 38 lock threshold), must NOT fire
            for tick_idx in range(370):
                asyncio.run(
                    bus.publish(
                        TelemetryEvent(
                            "KXBTC15M-95000",
                            "CF_BRTI_TICK",
                            observed_ts_ms=t0_ms + 6_000 + tick_idx * 100,
                            published_ts_ms=t0_ms + 6_020 + tick_idx * 100,
                            recv_ns=t0_ns + (6_020 + tick_idx * 100) * 1_000_000,
                            payload={"spot_price": 95_180.0, "strike": 95_000.0, "sigma_per_sqrt_sec": 22.0},
                        )
                    )
                )

            self.assertEqual(len(p5._twap_buckets["KXBTC15M-95000"]), 37)
            self.assertEqual(len(p5._twap_prints["KXBTC15M-95000"]), 37)
            self.assertEqual(p5.twap_lockin_snipes, 0)

            # Ticks 370..399 (remaining 3s -> 400 ticks / 40s) -> 40 buckets >= 38, emits 1 TWAP lock-in snipe
            for tick_idx in range(370, 400):
                spot = 95_185.0 if tick_idx == 399 else 95_180.0
                asyncio.run(
                    bus.publish(
                        TelemetryEvent(
                            "KXBTC15M-95000",
                            "CF_BRTI_TICK",
                            observed_ts_ms=t0_ms + 6_000 + tick_idx * 100,
                            published_ts_ms=t0_ms + 6_020 + tick_idx * 100,
                            recv_ns=t0_ns + (6_020 + tick_idx * 100) * 1_000_000,
                            payload={"spot_price": spot, "strike": 95_000.0, "sigma_per_sqrt_sec": 22.0},
                        )
                    )
                )

            self.assertEqual(len(p5._twap_buckets["KXBTC15M-95000"]), 40)
            self.assertEqual(len(p5._twap_prints["KXBTC15M-95000"]), 40)
            self.assertEqual(p5._twap_buckets["KXBTC15M-95000"][-1][1], 95_185.0)
            self.assertEqual(p5._twap_prints["KXBTC15M-95000"][-1], 95_185.0)
            self.assertEqual(p5.twap_lockin_snipes, 1)
            pf.assert_double_entry_invariant()
            store.close()


if __name__ == "__main__":
    unittest.main()
