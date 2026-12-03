# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // WAVE 4 (v4.3) EXACTNESS & WIRE BRIDGE     ·░▒▓ ║
# ║ ──── Uniform BRTI Jumps · NaN Firewall · Pod 6 · /api/sister-bridge ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Wave 4 (`v4.3` + `mfams_fastcore v0.7.0`) adversarial & `0.000000`-parity test suite:
  1. `FastBrtiBipowerKernel` uniform in-TWAP jump arrival moments `(j_w1, j_w2)` +
     `use_internal_twap=True` elapsed-window filter (`0.000000` Rust/Python parity) +
     `RiskGuardian.allocate_slate_kelly_waterfill` `mutually_exclusive=False` `ValueError`.
  2. `clamp_prob(NaN)` / `inv_std_norm_cdf(NaN)` / `ParlayCorrelationPricer` `NaN` firewall,
     Treasury `DTS` `transaction_catg` URL & post-PMS non-double-counting, NHC `62.5/82.5/112.5 kt`
     half-up rounding (`65/85/115 kt`), non-crossing `1c`-spread `post_only` maker quotes across
     `kalshi_macro_sports_niches` & `kalshi_zero_fee_altdata`, Senate `30h` Cabinet override, and
     `Pod6AltDataAndCliffMaker` end-to-end execution through `UnifiedEventBus -> RiskGuardian -> SimulatedBroker`.
  3. `GET /api/state` & `GET /api/sister-bridge` live `kalshi_ticker`, `yes_ask_usd`, `prob_change_24h`,
     `KXNFP` `cross_desk_hedge_quotes`, immediate `POST /api/kill-switch` `P0_CRITICAL` Discord notification,
     `MFAMS_SISTER_KALSHI_TOKEN` auth, live-money mutation lock, and cross-port `Origin` CSRF rejection.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import edge_finder
from edge_finder.alpha_models import clamp_prob
from edge_finder.bus import UnifiedEventBus
from edge_finder.fastcore_bridge import (
    FastBrtiBipowerKernelPy,
    create_fast_brti_bipower_kernel,
)
from edge_finder.kalshi_macro_sports_niches import (
    GolfCutLineWavePricer,
    InflationRoundingCliffEngine,
    InflationSubcomponentInput,
    LegislativeProceduralClockEngine,
    MicroBankrollFeeGuard,
)
from edge_finder.kalshi_zero_fee_altdata import (
    AaaGasAsymmetricPassThroughEngine,
    BillboardLuminateReconstructor,
    CdcStateLowerBoundEngine,
    EiaCrudeApiCascadeEngine,
    FreddieMacPmmsLockEngine,
    NhcHurricaneReconLatticeEngine,
    SpaceXRegulatoryGateAndTariffEngine,
    TREASURY_DTS_CUSTOMS_API_URL,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.meta_allocator import (
    CALIBRATED_2026_STRATEGIES,
    EXTENDED_ALTDATA_2026_STRATEGIES,
    EpistemicMicrostructureAllocator,
    StrategySpec,
    TeamConstraints,
)
from edge_finder.models import (
    FeeEngine,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TelemetryEvent,
    TradePrintEvent,
    Venue,
)
from edge_finder.niche_exploits import (
    DiurnalHawkesCounterPricer,
    EarningsMentionHazardEngine,
)
from edge_finder.orderbook import CrossVenueBookPair, EventSlateState, SingleMarketState
from edge_finder.parlay_pricer import ParlayCorrelationPricer
from edge_finder.pod_runners import Pod6AltDataAndCliffMaker
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.security_guard import validate_kalshi_subpath
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore, PortfolioLedger
from edge_finder.validator import BacktestValidator, EventClusterPnl, inv_std_norm_cdf


class TestWorkstreamABrtiUniformJumpMomentsAndTwapWindow(unittest.TestCase):
    """Verifies `FastBrtiBipowerKernel` uniform jump moments, `use_internal_twap` filter, & slate guard."""

    def test_uniform_in_twap_jump_moments_and_60s_boundary_continuity(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)

        kern = create_fast_brti_bipower_kernel()
        py_kern = FastBrtiBipowerKernelPy()

        # 1. Exact `0.000000` Rust/Python parity across pre-TWAP, boundary, in-TWAP, & high-lam regimes
        for sec_rem, j_int, j_mu in (
            (180.0, 2.4, -35.0),
            (60.0, 2.4, -35.0),
            (59.9999, 2.4, -35.0),
            (45.0, 2.4, -35.0),
            (30.0, 2.4, 40.0),
            (15.0, 2.4, -50.0),
            (0.5, 2.4, -50.0),
            (60.0, 20.0, -30.0),  # lam = 20.0 > 12.0 Merton moment-match branch
        ):
            r_res = kern.price_15m_binary(
                95_020.0,
                95_024.0,
                4.0,
                4.0,
                95_000.0,
                sec_rem,
                0.00012,
                55.0,
                47.0,
                None,
                0.0,
                j_int,
                j_mu,
                22.0,
            )
            p_res = py_kern.price_15m_binary(
                95_020.0,
                95_024.0,
                4.0,
                4.0,
                95_000.0,
                sec_rem,
                0.00012,
                55.0,
                47.0,
                None,
                0.0,
                j_int,
                j_mu,
                22.0,
            )
            self.assertEqual(r_res, p_res)

        # 2. Boundary continuity at sec_rem = 60.0 (`j_w1 = 0.5, j_w2 = 1/3` from both sides!)
        at_60 = kern.price_15m_binary(
            95_020.0, 95_024.0, 4.0, 4.0, 95_000.0, 60.0, 0.00012, 55.0, 47.0, None, 0.0, 3.0, -40.0, 25.0
        )
        just_below_60 = kern.price_15m_binary(
            95_020.0, 95_024.0, 4.0, 4.0, 95_000.0, 59.9999, 0.00012, 55.0, 47.0, None, 0.0, 3.0, -40.0, 25.0
        )
        self.assertAlmostEqual(at_60[5], just_below_60[5], places=4)

        # 3. Positive vs negative jump mean shifts fair win probability monotonically via j_w1 > 0
        pos_j = kern.price_15m_binary(
            95_000.0, 95_004.0, 4.0, 4.0, 95_000.0, 120.0, 0.00012, 52.0, 50.0, None, 0.0, 4.0, 60.0, 15.0
        )
        neg_j = kern.price_15m_binary(
            95_000.0, 95_004.0, 4.0, 4.0, 95_000.0, 120.0, 0.00012, 52.0, 50.0, None, 0.0, 4.0, -60.0, 15.0
        )
        self.assertGreater(pos_j[5], neg_j[5])

    def test_use_internal_twap_elapsed_window_filter_and_non_exclusive_slate_guard(self) -> None:
        kern = create_fast_brti_bipower_kernel()
        py_kern = FastBrtiBipowerKernelPy()

        # Populate full 60-second rolling ring at $96,000 while current spot sits at $94,952 (< $95k strike)
        base_sec = 1_764_600_000
        for s in range(60):
            ts_ns = (base_sec + s) * 1_000_000_000 + 250_000_000
            kern.ingest_constituent_tick(ts_ns, 96_000.0)
            py_kern.ingest_constituent_tick(ts_ns, 96_000.0)
        self.assertEqual(kern.twap_print_count, 60)

        # 1. Pre-window (`sec_rem = 75.0 >= 60.0`): 0 settlement prints have occurred -> ignores rolling ring!
        pre_int = kern.price_15m_binary(
            94_950.0, 94_954.0, 4.0, 4.0, 95_000.0, 75.0, 0.00012, 52.0, 50.0,
            None, 0.0, 0.18, 0.0, 8.5, None, 13.75, True, "kalshi", 0.05, 8.0, 0.0, 0.30, True,
        )
        pre_none = kern.price_15m_binary(
            94_950.0, 94_954.0, 4.0, 4.0, 95_000.0, 75.0, 0.00012, 52.0, 50.0,
            None, 0.0, 0.18, 0.0, 8.5, None, 13.75, True, "kalshi", 0.05, 8.0, 0.0, 0.30, False,
        )
        pre_py = py_kern.price_15m_binary(
            94_950.0, 94_954.0, 4.0, 4.0, 95_000.0, 75.0, 0.00012, 52.0, 50.0,
            None, 0.0, 0.18, 0.0, 8.5, None, 13.75, True, "kalshi", 0.05, 8.0, 0.0, 0.30, True,
        )
        self.assertEqual(pre_int, pre_none)
        self.assertEqual(pre_int, pre_py)
        self.assertLess(pre_int[5], 0.50)

        # 2. In-window (`sec_rem = 45.0` -> `15s` elapsed): retains ONLY `max_locked = 15` prints, NOT all 60!
        in_45_int = kern.price_15m_binary(
            94_600.0, 94_604.0, 4.0, 4.0, 95_000.0, 45.0, 0.00015, 52.0, 50.0,
            None, 0.0, 0.18, 0.0, 8.5, None, 14.25, True, "kalshi", 0.05, 8.0, 0.0, 0.30, True,
        )
        in_45_explicit_15 = kern.price_15m_binary(
            94_600.0, 94_604.0, 4.0, 4.0, 95_000.0, 45.0, 0.00015, 52.0, 50.0,
            None, 0.0, 0.18, 0.0, 8.5, [96_000.0] * 15, 14.25, True, "kalshi", 0.05, 8.0, 0.0, 0.30, False,
        )
        in_45_py = py_kern.price_15m_binary(
            94_600.0, 94_604.0, 4.0, 4.0, 95_000.0, 45.0, 0.00015, 52.0, 50.0,
            None, 0.0, 0.18, 0.0, 8.5, None, 14.25, True, "kalshi", 0.05, 8.0, 0.0, 0.30, True,
        )
        self.assertEqual(in_45_int, in_45_explicit_15)
        self.assertEqual(in_45_int, in_45_py)
        # Weighted average `(15 * 96000 + 45 * 94602) / 60 = 94,951.5 < 95,000`, NOT 0.9999 locked!
        self.assertLess(in_45_int[5], 0.50)

        for sr_edge in (60.0, 59.6, 15.0, 0.4, 0.0):
            self.assertEqual(
                kern.price_15m_binary(
                    95_010.0, 95_014.0, 4.0, 4.0, 95_000.0, sr_edge, 0.00012, 55.0, 47.0,
                    None, 0.0, 0.18, 0.0, 8.5, None, 14.8, True, "kalshi", 0.05, 8.0, 0.0, 0.30, True,
                ),
                py_kern.price_15m_binary(
                    95_010.0, 95_014.0, 4.0, 4.0, 95_000.0, sr_edge, 0.00012, 55.0, 47.0,
                    None, 0.0, 0.18, 0.0, 8.5, None, 14.8, True, "kalshi", 0.05, 8.0, 0.0, 0.30, True,
                ),
            )

        # 3. RiskGuardian.allocate_slate_kelly_waterfill rejects non-mutually-exclusive slates
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "non_excl_slate.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=1_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus, portfolio)
                guardian = RiskGuardian(sim, bus, portfolio)
                nested_slate = EventSlateState(
                    slate_id="KXBTC-ABOVE-LADDER",
                    title="Nested Above Strikes",
                    category="CRYPTO",
                    mutually_exclusive=False,
                )
                nested_slate.add_leg(MarketInstrument("L1", "KXBTC-T94K", "BTC > 94k", mutually_exclusive_slate=False))
                nested_slate.add_leg(MarketInstrument("L2", "KXBTC-T95K", "BTC > 95k", mutually_exclusive_slate=False))
                bus.register_slate(nested_slate)

                with self.assertRaisesRegex(ValueError, "mutually_exclusive=True"):
                    guardian.allocate_slate_kelly_waterfill(nested_slate, [0.72, 0.48])
            finally:
                store.close()


class TestWorkstreamBNanFirewallNicheCalibrationAndPod6Runner(unittest.TestCase):
    """Verifies `NaN` firewall, `2026/2027` niche calibration, non-crossing quotes, & `Pod6AltDataAndCliffMaker`."""

    def test_nan_firewall_validator_guards_and_2026_2027_fee_schedules(self) -> None:
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                clamp_prob(bad_val)
            with self.assertRaises(ValueError):
                clamp_prob(0.5, eps=bad_val)
            with self.assertRaises(ValueError):
                inv_std_norm_cdf(bad_val)
            with self.assertRaises(ValueError):
                ParlayCorrelationPricer.frechet_hoeffding_bounds([0.5, bad_val])
            with self.assertRaises(ValueError):
                ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.5, 0.5, bad_val)
            with self.assertRaises(ValueError):
                ParlayCorrelationPricer._cholesky_corr([[1.0, bad_val], [bad_val, 1.0]])
            with self.assertRaises(ValueError):
                BacktestValidator.compute_deflated_sharpe_ratio([1.0, bad_val, 2.0])

        # Zero-variance returns must return `(0.0, 0.0)`, NEVER `DSR == 1.0`!
        self.assertEqual(
            BacktestValidator.compute_deflated_sharpe_ratio([2.5, 2.5, 2.5, 2.5], num_trials=5),
            (0.0, 0.0),
        )

        # `require_explicit_2x_stress=True` fails closed when `stressed_2x_latency_pnl_usd is None`
        clusters = [
            EventClusterPnl(f"C-{i}", 1_700_000_000_000 + i * 60_000, 3.5 + (i % 4) * 0.8, 25.0)
            for i in range(35)
        ]
        rep_strict = BacktestValidator.evaluate_promotion_readiness(
            strategy_id="POD6_TEST",
            clusters=clusters,
            brier_skill_score=0.12,
            stressed_2x_latency_pnl_usd=None,
            require_explicit_2x_stress=True,
            n_resamples=300,
        )
        self.assertFalse(rep_strict.passed_latency_stress)
        self.assertFalse(rep_strict.promoted_eligible)
        self.assertIn("MISSING_EXPLICIT_2X_LATENCY_STRESS", rep_strict.rejection_reasons)

        # Walk-forward split deduplicates small-event bounds cleanly
        small_evs = [
            ResolutionEvent("P", Venue.KALSHI, 1, 1000 + i, 2000 + i, (i + 1) * 1_000_000_000)
            for i in range(5)
        ]
        folds = BacktestValidator.walk_forward_split_events(small_evs, n_folds=4, embargo_ns=0)
        fold_Lens = [(len(tr), len(te)) for tr, te in folds]
        self.assertEqual(len(fold_Lens), len(set(fold_Lens)))

        # Polymarket 2026 V2 category schedule & 2027 US promotional rebate expiry
        self.assertEqual(FeeEngine.resolve_poly_fee_rate("NCAAB"), 0.03)
        self.assertEqual(FeeEngine.resolve_poly_fee_rate("NCAAB", use_v2_2026_schedule=True), 0.05)
        self.assertEqual(FeeEngine.resolve_poly_fee_rate("WEATHER", use_v2_2026_schedule=True), 0.01)
        self.assertEqual(FeeEngine.resolve_poly_fee_rate("MACRO", use_v2_2026_schedule=True), 0.01)
        self.assertEqual(FeeEngine.resolve_poly_fee_rate("POLITICS", use_v2_2026_schedule=True), 0.05)
        self.assertAlmostEqual(
            FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 100, category="WEATHER", use_v2_2026_schedule=True),
            0.25,
            places=6,
        )
        for bad_fee in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, bad_fee, 10)
            with self.assertRaises(ValueError):
                FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 10, poly_fee_rate=bad_fee)
            with self.assertRaises(ValueError):
                FeeEngine.maker_fee_usd(Venue.KALSHI, bad_fee, 10)
        for bad_std in (0.0, -0.02, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                InflationRoundingCliffEngine.evaluate_cpi_strike(
                    InflationSubcomponentInput(0.24, 0.0, 0.0, 0.0, bad_std)
                )
        self.assertEqual(FeeEngine.effective_poly_us_api_rebate(2026), 0.70)
        self.assertEqual(FeeEngine.effective_poly_us_api_rebate(2027), 0.0)
        self.assertGreater(
            FeeEngine.taker_fee_usd(Venue.POLY_US, 50.0, 100, as_of_year=2027),
            FeeEngine.taker_fee_usd(Venue.POLY_US, 50.0, 100, as_of_year=2026) * 3.0,
        )

    def test_niche_exploits_dts_nhc_non_crossing_quotes_and_senate_cabinet_clock(self) -> None:
        # 1. Hawkes beta == 0 limit & empty bracket ladder guard
        m0, v0 = DiurnalHawkesCounterPricer.hawkes_residual_moments(10.0, 4.0, 0.0, 0.0, 5.0)
        self.assertAlmostEqual(m0, 30.0, places=6)
        self.assertAlmostEqual(v0, 32.4, places=6)
        empty_opp = DiurnalHawkesCounterPricer.evaluate_bracket_ladder(
            current_count=10,
            brackets=[],
            yes_asks_prob=[],
            no_asks_prob=[],
            mean_remaining=5.0,
            var_remaining=5.0,
        )
        self.assertEqual(empty_opp.cluster_indices, ())

        # 2. Strict mention morphology: curly apostrophe `’`, vowel+y (`key` != `kies`), `-is -> -es` (`crisis -> crises`)
        self.assertTrue(
            EarningsMentionHazardEngine.matches_strict_mention_rule(
                "tariff", "Management noted the tariff\u2019s Q4 margin impact."
            )
        )
        self.assertTrue(
            EarningsMentionHazardEngine.matches_strict_mention_rule("key", "Two strategic keys drove growth.")
        )
        self.assertFalse(
            EarningsMentionHazardEngine.matches_strict_mention_rule("key", "A typo kies appeared.")
        )
        self.assertTrue(
            EarningsMentionHazardEngine.matches_strict_mention_rule("crisis", "Prior banking crises taught discipline.")
        )

        # 3. Treasury DTS `transaction_catg` URL & post-PMS non-double-counting
        self.assertIn(
            "transaction_catg:eq:DHS%20-%20Customs%20Duties%2C%20Taxes%2C%20and%20Fees",
            TREASURY_DTS_CUSTOMS_API_URL,
        )
        self.assertNotIn("transaction_type:eq:", TREASURY_DTS_CUSTOMS_API_URL)

        # Day 16 of 21: 15 normal days @ $300M + Day-15 PMS spike day @ $5,100M = $9,600M ($9.6B)
        # Deducting $4,800M PMS lump sum leaves $4,800M / 15 = $320M/day -> $9.6B + 5 * $0.32B = $11.20B!
        dts_post_pms = SpaceXRegulatoryGateAndTariffEngine.evaluate_dts_tariff_accrual(
            observed_mtd_deposits_musd=[300.0] * 15 + [5_100.0],
            business_days_elapsed=16,
            total_business_days_in_month=21,
            pms_15th_working_day_yet_to_hit=False,
            historical_pms_spike_musd=4_800.0,
            monthly_strike_busd=12.0,
        )
        self.assertAlmostEqual(dts_post_pms["projected_month_total_busd"], 11.200, places=3)

        # 4. NHC exact half-up `5-kt` lattice rounding (`62.5 -> 65`, `82.5 -> 85`, `112.5 -> 115`)
        for exact_sfc_kt, expected_lattice_kt in ((62.5, 65), (82.5, 85), (112.5, 115)):
            nhc = NhcHurricaneReconLatticeEngine.evaluate_recon_pass(
                flight_level_mb=700,
                peak_fl_wind_kt=exact_sfc_kt / 0.90,
                sfmr_surface_wind_kt=exact_sfc_kt,
                target_category=3,
            )
            self.assertEqual(nhc["nhc_5kt_lattice_advisory_kt"], expected_lattice_kt)

        # 5. EIA `prior_sigma_mbbl=0.0` guard, CDC negative revision + 0 floor, & Billboard 2027 ISO switch
        eia_zero_sd = EiaCrudeApiCascadeEngine.evaluate_eia_strike(
            prior_eia_stocks_mbbl=428.0,
            consensus_change_mbbl=-1.0,
            api_tuesday_change_mbbl=2.5,
            strike_stocks_mbbl=429.0,
            prior_sigma_mbbl=0.0,
        )
        self.assertGreater(eia_zero_sd["posterior_sigma_mbbl"], 0.0)

        cdc_neg = CdcStateLowerBoundEngine.evaluate_cdc_threshold(
            prior_cdc_national_cases=450,
            state_incremental_deltas={"TX": -4, "NM": 1},
            cutoff_lag_buffer_cases=2,
            strike_cases=450,
        )
        self.assertEqual(cdc_neg["hard_lower_bound_cases"], 445)
        cdc_floor = CdcStateLowerBoundEngine.evaluate_cdc_threshold(
            prior_cdc_national_cases=10,
            state_incremental_deltas={"TX": -50},
            strike_cases=20,
        )
        self.assertEqual(cdc_floor["hard_lower_bound_cases"], 0)

        bb_2027 = BillboardLuminateReconstructor.compare_chart_contenders(
            song_a_paid_streams=20_000_000,
            song_a_free_streams=30_000_000,
            song_a_radio_impressions_m=10.0,
            song_a_digital_sales=2_000,
            song_b_paid_streams=24_000_000,
            song_b_free_streams=5_000_000,
            song_b_radio_impressions_m=10.0,
            song_b_digital_sales=2_000,
            as_of_date_iso="2027-02-01",
        )
        self.assertEqual(bb_2027["luminate_regime"], "2027_1_TO_1.5_WITH_YT")

        # 6. Non-crossing `1c`-spread (`bid=48, ask=49`) passive maker quotes across alt-data & macro/sports
        pmms_1c = FreddieMacPmmsLockEngine.evaluate_pmms_strike(
            obmmi_thu_to_tue_rates_pct=[6.55, 6.55, 6.55, 6.55],
            mnd_wednesday_rate_pct=6.55,
            obmmi_tuesday_rate_pct=6.55,
            strike_pct=6.45,
            market_yes_bid_cents=48.0,
            market_yes_ask_cents=49.0,
        )
        self.assertEqual(pmms_1c["maker_yes_bid_cents"], 48.0)
        self.assertEqual(pmms_1c["maker_no_bid_cents"], 51.0)

        aaa_1c = AaaGasAsymmetricPassThroughEngine.evaluate_aaa_strike(
            today_aaa_usd=3.14,
            gasbuddy_2200_et_usd=3.18,
            rbob_5d_delta_usd_per_gal=0.05,
            strike_usd=3.15,
            market_yes_bid_cents=48.0,
            market_yes_ask_cents=49.0,
        )
        self.assertEqual(aaa_1c["maker_yes_bid_cents"], 48.0)
        self.assertEqual(aaa_1c["maker_no_bid_cents"], 51.0)

        spx_1c = SpaceXRegulatoryGateAndTariffEngine.evaluate_launch_window(
            hours_to_deadline=24.0,
            faa_license_active=True,
            faa_91_143_tfr_posted=False,
            cameron_county_closure_posted=False,
            market_yes_bid_cents=48.0,
            market_yes_ask_cents=49.0,
        )
        self.assertEqual(spx_1c["maker_no_bid_cents"], 51.0)

        cpi_1c = InflationRoundingCliffEngine.evaluate_cpi_strike(
            InflationSubcomponentInput(0.255, 0.30, 0.20, 0.005, 0.035),
            strike_tenths_pct=0.2,
            consensus_rounded_pct=0.2,
            market_yes_bid_cents=38.0,
            market_yes_ask_cents=39.0,
        )
        self.assertEqual(cpi_1c.micro_clip_plan.price_cents, 38.0)

        golf_65 = GolfCutLineWavePricer.evaluate_player_cut_survival(
            player_name="Test Golfer",
            current_score_to_par=2.0,
            holes_remaining_to_36=0,
            market_yes_bid_cents=27.0,
            market_yes_ask_cents=28.0,
            cut_line_rank=65,
        )
        golf_50 = GolfCutLineWavePricer.evaluate_player_cut_survival(
            player_name="Test Golfer",
            current_score_to_par=2.0,
            holes_remaining_to_36=0,
            market_yes_bid_cents=27.0,
            market_yes_ask_cents=28.0,
            cut_line_rank=50,
        )
        golf_nocut = GolfCutLineWavePricer.evaluate_player_cut_survival(
            player_name="No-Cut Signature",
            current_score_to_par=4.0,
            holes_remaining_to_36=18,
            cut_line_rank=0,
        )
        self.assertEqual(golf_65.micro_clip_plan.price_cents, 27.0)
        self.assertLess(golf_50.make_cut_prob_yes, golf_65.make_cut_prob_yes)
        self.assertAlmostEqual(golf_nocut.make_cut_prob_yes, 0.999, places=3)

        # Fee-deducted Kelly guard rejects razor-thin gross edge eaten by maker fee
        thin = MicroBankrollFeeGuard.evaluate_micro_clip(
            bankroll_usd=100.0,
            price_cents=50.0,
            fair_prob_yes=0.502,
            kalshi_multiplier=1.0,
            prefer_maker=True,
        )
        self.assertFalse(thin.viable_at_bankroll)

        # 7. Senate Rule XXII `30h` Cabinet/Circuit/SCOTUS post-cloture clock override
        subcab = LegislativeProceduralClockEngine.evaluate_senate_deadline(
            market_id="KXNOM-SUBCAB",
            hours_until_deadline=12.0,
            cloture_filed=True,
            cloture_invoked=True,
            is_executive_nomination=True,
            is_cabinet_or_circuit_or_scotus=False,
        )
        cabinet = LegislativeProceduralClockEngine.evaluate_senate_deadline(
            market_id="KXNOM-CABINET",
            hours_until_deadline=12.0,
            cloture_filed=True,
            cloture_invoked=True,
            is_executive_nomination=True,
            is_cabinet_or_circuit_or_scotus=True,
        )
        self.assertFalse(subcab.procedural_clock_locked_out)
        self.assertEqual(subcab.minimum_procedural_hours_needed, 2.0)
        self.assertTrue(cabinet.procedural_clock_locked_out)
        self.assertEqual(cabinet.minimum_procedural_hours_needed, 30.0)

    def test_pod6_altdata_and_cliff_maker_e2e_through_bus_guardian_and_sim_broker(self) -> None:
        # Preserve 12-strategy baseline while verifying extended alt-data portfolio optimization
        self.assertEqual(len(CALIBRATED_2026_STRATEGIES), 12)
        self.assertEqual(len(EXTENDED_ALTDATA_2026_STRATEGIES), 3)
        self.assertGreater(
            EpistemicMicrostructureAllocator.surviving_net_edge_prob(EXTENDED_ALTDATA_2026_STRATEGIES[0]),
            0.0,
        )
        ext_plan = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=2_500.0, eng_hours_budget=300.0, default_latency_sec=0.35),
            include_extended_altdata=True,
        )
        eval_ids = {ev.spec.strategy_id for ev in ext_plan.evaluations}
        self.assertTrue(
            {
                "S13_KALSHI_ZERO_FEE_ALTDATA_ORACLES",
                "S14_CPI_ROUNDING_CLIFF_MAKER",
                "S15_SENATE_SCOTUS_CLOCK_MAKER",
            }.issubset(eval_ids)
        )

        # Verify greedy (>14 viable strategies) fallback runs cleanly too
        many_specs = list(EXTENDED_ALTDATA_2026_STRATEGIES) + [
            StrategySpec(
                strategy_id=f"SYNTH_VIABLE_{i}",
                name=f"Synthetic Viable {i}",
                category="ALTDATA_ZERO_FEE",
                raw_edge_prob=0.045,
                model_std_error=0.02,
                half_life_sec=600.0,
                rep_price_prob=0.40,
                eff_fee_coeff=0.0,
                kyle_lambda_per_usd=4.0e-5,
                annual_breadth=100.0,
                intra_corr=0.05,
                lockup_days=1.0,
                eng_hours_cost=15.0,
            )
            for i in range(13)
        ]
        greedy_plan = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=5_000.0, eng_hours_budget=250.0, default_latency_sec=0.35),
            candidates=many_specs,
        )
        self.assertGreater(greedy_plan.expected_annual_profit_usd, 0.0)

        for bad_spec_kwargs in (
            {"half_life_sec": 0.0},
            {"rep_price_prob": 0.0},
            {"custom_latency_sec": float("nan")},
            {"custom_latency_sec": -0.25},
        ):
            base_kw = dict(
                strategy_id="BAD_SPEC",
                name="Invalid Spec",
                category="MACRO",
                raw_edge_prob=0.05,
                model_std_error=0.02,
                half_life_sec=60.0,
                rep_price_prob=0.40,
                eff_fee_coeff=0.0,
                kyle_lambda_per_usd=3.0e-5,
                annual_breadth=100.0,
                intra_corr=0.10,
                lockup_days=1.0,
                eng_hours_cost=20.0,
            )
            base_kw.update(bad_spec_kwargs)
            with self.assertRaises(ValueError):
                EpistemicMicrostructureAllocator.surviving_net_edge_prob(
                    StrategySpec(**base_kw)  # type: ignore[arg-type]
                )

        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pod6_e2e.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=1_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus, portfolio, submit_latency_ns=10_000_000, cancel_latency_ns=10_000_000)
                sim.attach_to_bus()
                guardian = RiskGuardian(
                    sim,
                    bus,
                    portfolio,
                    limits=RiskLimits.for_bankroll(1_000.0, max_single_market_frac=0.05),
                )
                guardian.attach_to_bus()

                pod6 = Pod6AltDataAndCliffMaker(broker=guardian, portfolio=portfolio, max_clip_contracts=24)
                bus.subscribe_universal(pod6.on_event)

                mkt = SingleMarketState(
                    MarketInstrument(
                        market_id="KXCPI-26DEC-T0.2",
                        kalshi_ticker="KXCPI-26DEC-T0.2",
                        title="US Headline CPI MoM > 0.2%",
                        category="MACRO",
                        kalshi_multiplier=1.0,
                    )
                )
                bus.register_market(mkt)
                portfolio.register_fee_pair(mkt.instrument.as_matched_pair())

                async def _run_flow() -> None:
                    # 1. Tight 1c-spread L2 book (`38c / 39c`) — naive `bid + 1c` would cross `39c` ask!
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXCPI-26DEC-T0.2",
                            venue=Venue.KALSHI,
                            yes_bids=((38.0, 15.0),),
                            yes_asks=((39.0, 25.0),),
                            exchange_ts_ms=1_700_000_000_000,
                            recv_ns=1_000_000_000,
                            seq=1,
                        )
                    )
                    # 2. Zero-lookahead CPI rounding-cliff telemetry triggers non-crossing maker quote @ 38.0c
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXCPI-26DEC-T0.2",
                            source="CPI_ROUNDING_CLIFF",
                            observed_ts_ms=1_700_000_000_050,
                            published_ts_ms=1_700_000_000_100,
                            recv_ns=1_005_000_000,
                            payload={
                                "cleveland_fed_mom_pct": 0.258,
                                "gas_retail_mom_pct": 0.35,
                                "used_cars_mom_pct": 0.20,
                                "shelter_zillow_adj_pct": 0.006,
                                "nowcast_std_pct": 0.032,
                                "strike_tenths_pct": 0.2,
                                "consensus_rounded_pct": 0.2,
                            },
                        )
                    )

                asyncio.run(_run_flow())
                self.assertEqual(pod6.quotes_submitted, 1)
                self.assertEqual(sim.post_only_rejects, 0)
                active = sim.active_orders(pair_id="KXCPI-26DEC-T0.2")
                self.assertEqual(len(active), 1)
                ord_rec = active[0]
                self.assertTrue(ord_rec.post_only)
                self.assertEqual(ord_rec.limit_price_cents, 38.0)
                self.assertEqual(ord_rec.contracts % 4, 0)

                async def _fill_and_settle() -> None:
                    # 3. Seller sweeps through 38c after submit latency -> passive MAKER fill!
                    await bus.publish(
                        TradePrintEvent(
                            pair_id="KXCPI-26DEC-T0.2",
                            venue=Venue.KALSHI,
                            side=OrderSide.NO,
                            price_cents=37.0,
                            size=float(ord_rec.contracts + 20),
                            exchange_ts_ms=1_700_000_001_000,
                            recv_ns=1_050_000_000,
                            trade_id="TRD-CPI-1",
                        )
                    )
                    # 4. BLS prints 0.3% -> settles YES ($1.00/contract)
                    await bus.publish(
                        ResolutionEvent(
                            pair_id="KXCPI-26DEC-T0.2",
                            venue=Venue.KALSHI,
                            outcome_yes=1,
                            close_ts_ms=1_700_000_010_000,
                            settlement_ts_ms=1_700_000_011_000,
                            recv_ns=2_000_000_000,
                        )
                    )

                asyncio.run(_fill_and_settle())
                self.assertEqual(ord_rec.status, OrderStatus.FILLED)
                fills = store.list_fills(limit=10)
                self.assertEqual(len(fills), 1)
                self.assertEqual(fills[0]["liquidity_role"], LiquidityRole.MAKER.value)
                self.assertGreater(portfolio.available_cash_usd, 1_000.0)
                portfolio.assert_double_entry_invariant()
                self.assertIsNotNone(store.compute_brier_skill_score())
            finally:
                store.close()

    def test_pod6_no_self_pennying_stale_edge_cancel_and_cap_amend_side_flip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pod6_guards.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=1_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                guardian = RiskGuardian(
                    sim,
                    bus,
                    portfolio,
                    limits=RiskLimits(max_single_market_frac=0.010, max_single_order_usd=10.0),
                )
                guardian.attach_to_bus()
                pod6 = Pod6AltDataAndCliffMaker(
                    broker=guardian,
                    portfolio=portfolio,
                    max_clip_contracts=64,
                    min_maker_edge_cents=2.0,
                    amend_hysteresis_cents=1.0,
                )
                bus.subscribe_universal(pod6.on_event)

                m_penny = SingleMarketState(
                    MarketInstrument(
                        market_id="KXALT-SELF-PENNY",
                        kalshi_ticker="KXALT-SELF-PENNY",
                        title="AltData Self-Penny & Stale Cancel Test",
                        category="MACRO",
                        kalshi_multiplier=0.0,
                    )
                )
                m_cap = SingleMarketState(
                    MarketInstrument(
                        market_id="KXALT-CAP-FLIP",
                        kalshi_ticker="KXALT-CAP-FLIP",
                        title="AltData Cap Amend & Side Flip Test",
                        category="MACRO",
                        kalshi_multiplier=0.0,
                    )
                )
                bus.register_market(m_penny)
                bus.register_market(m_cap)
                portfolio.register_fee_pair(m_penny.instrument.as_matched_pair())
                portfolio.register_fee_pair(m_cap.instrument.as_matched_pair())

                async def _exercise_self_penny_and_stale_cancel() -> None:
                    # Initial book 36c / 43c + bullish oracle (0.62) -> quotes BUY YES @ 37.0c
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXALT-SELF-PENNY",
                            venue=Venue.KALSHI,
                            yes_bids=((36.0, 15.0),),
                            yes_asks=((43.0, 25.0),),
                            exchange_ts_ms=1_700_000_000_000,
                            recv_ns=1_000_000,
                            seq=1,
                        )
                    )
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXALT-SELF-PENNY",
                            source="ALTDATA_CLIFF_ORACLE",
                            observed_ts_ms=1_700_000_000_010,
                            published_ts_ms=1_700_000_000_020,
                            recv_ns=2_000_000,
                            payload={"fair_prob_yes": 0.62},
                        )
                    )
                    active_init = sim.active_orders(pair_id="KXALT-SELF-PENNY")
                    self.assertEqual(len(active_init), 1)
                    own_qty = float(active_init[0].remaining_contracts)
                    self.assertEqual(active_init[0].limit_price_cents, 37.0)

                    # 3 consecutive L2 ticks where our own 37.0c quote IS top-of-book -> ZERO self-pennying!
                    for step_idx, (bids_tup, asks_tup) in enumerate(
                        (
                            (((37.0, own_qty), (36.0, 15.0)), ((43.0, 25.0),)),
                            (((37.0, own_qty),), ((43.0, 25.0),)),
                            (((37.0, own_qty),), ((44.0, 30.0),)),
                        ),
                        start=2,
                    ):
                        await bus.publish(
                            L2SnapshotEvent(
                                pair_id="KXALT-SELF-PENNY",
                                venue=Venue.KALSHI,
                                yes_bids=bids_tup,
                                yes_asks=asks_tup,
                                exchange_ts_ms=1_700_000_000_100 + step_idx * 50,
                                recv_ns=2_000_000 + step_idx * 1_000_000,
                                seq=step_idx,
                            )
                        )
                        cur_active = sim.active_orders(pair_id="KXALT-SELF-PENNY")
                        self.assertEqual(len(cur_active), 1)
                        self.assertEqual(cur_active[0].limit_price_cents, 37.0)
                    self.assertEqual(pod6.quotes_amended, 0)

                    # Book shifts to 49c / 52c and oracle drops back to 0.50 -> stale-edge cancel!
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXALT-SELF-PENNY",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 30.0),),
                            yes_asks=((52.0, 30.0),),
                            exchange_ts_ms=1_700_000_001_000,
                            recv_ns=10_000_000,
                            seq=5,
                        )
                    )
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXALT-SELF-PENNY",
                            source="ALTDATA_CLIFF_ORACLE",
                            observed_ts_ms=1_700_000_001_050,
                            published_ts_ms=1_700_000_001_100,
                            recv_ns=11_000_000,
                            payload={"fair_prob_yes": 0.50},
                        )
                    )
                    self.assertEqual(sim.active_orders(pair_id="KXALT-SELF-PENNY"), [])
                    self.assertEqual(active_init[0].status, OrderStatus.CANCELED)
                    self.assertEqual(active_init[0].reject_reason, "POD6_STALE_EDGE")

                asyncio.run(_exercise_self_penny_and_stale_cancel())

                async def _exercise_cap_amend_and_side_flip() -> None:
                    # 1. Resting clip fills 100% of $10.00 single-market cap (`20` contracts @ `50.0c` = `$10.00`)
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXALT-CAP-FLIP",
                            venue=Venue.KALSHI,
                            yes_bids=((49.0, 20.0),),
                            yes_asks=((53.0, 20.0),),
                            exchange_ts_ms=1_700_000_002_000,
                            recv_ns=20_000_000,
                            seq=1,
                        )
                    )
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXALT-CAP-FLIP",
                            source="ALTDATA_CLIFF_ORACLE",
                            observed_ts_ms=1_700_000_002_010,
                            published_ts_ms=1_700_000_002_020,
                            recv_ns=21_000_000,
                            payload={"fair_prob_yes": 0.75},
                        )
                    )
                    cap_ord = sim.active_orders(pair_id="KXALT-CAP-FLIP")[0]
                    self.assertEqual(cap_ord.side, OrderSide.YES)
                    self.assertEqual(cap_ord.limit_price_cents, 50.0)
                    self.assertEqual(cap_ord.remaining_contracts, 20)
                    self.assertAlmostEqual(cap_ord.reserved_cash_usd, 10.0, places=6)

                    # 2. Rival steps to 50c -> credits `existing.reserved_cash_usd` and amends to 51.0c (`16` cts)
                    amends_before = pod6.quotes_amended
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXALT-CAP-FLIP",
                            venue=Venue.KALSHI,
                            yes_bids=((50.0, 25.0),),
                            yes_asks=((54.0, 25.0),),
                            exchange_ts_ms=1_700_000_002_500,
                            recv_ns=25_000_000,
                            seq=2,
                        )
                    )
                    self.assertEqual(pod6.quotes_amended, amends_before + 1)
                    self.assertEqual(cap_ord.limit_price_cents, 51.0)
                    self.assertEqual(cap_ord.remaining_contracts, 16)
                    self.assertEqual(guardian.reject_counts, {})

                    # 3. Oracle flips bearish (`p_yes = 0.20`) -> cancels YES (`POD6_SIDE_FLIP`) & submits BUY NO @ 47.0c
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXALT-CAP-FLIP",
                            source="ALTDATA_CLIFF_ORACLE",
                            observed_ts_ms=1_700_000_003_000,
                            published_ts_ms=1_700_000_003_050,
                            recv_ns=30_000_000,
                            payload={"fair_prob_yes": 0.20},
                        )
                    )
                    self.assertEqual(cap_ord.status, OrderStatus.CANCELED)
                    self.assertEqual(cap_ord.reject_reason, "POD6_SIDE_FLIP")
                    flipped = sim.active_orders(pair_id="KXALT-CAP-FLIP")
                    self.assertEqual(len(flipped), 1)
                    self.assertEqual(flipped[0].side, OrderSide.NO)
                    self.assertEqual(flipped[0].limit_price_cents, 47.0)
                    self.assertEqual(guardian.reject_counts, {})

                    # 4. ResolutionEvent locks `_resolved_pairs` so post-settlement telemetry never re-quotes
                    sub_before = pod6.quotes_submitted
                    await bus.publish(
                        ResolutionEvent(
                            pair_id="KXALT-CAP-FLIP",
                            venue=Venue.KALSHI,
                            outcome_yes=0,
                            close_ts_ms=1_700_000_010_000,
                            settlement_ts_ms=1_700_000_011_000,
                            recv_ns=40_000_000,
                        )
                    )
                    await bus.publish(
                        TelemetryEvent(
                            pair_id="KXALT-CAP-FLIP",
                            source="ALTDATA_CLIFF_ORACLE",
                            observed_ts_ms=1_700_000_012_000,
                            published_ts_ms=1_700_000_012_050,
                            recv_ns=45_000_000,
                            payload={"fair_prob_yes": 0.90},
                        )
                    )
                    self.assertIn("KXALT-CAP-FLIP", pod6._resolved_pairs)
                    self.assertEqual(pod6.quotes_submitted, sub_before)

                asyncio.run(_exercise_cap_amend_and_side_flip())
                portfolio.assert_double_entry_invariant()
            finally:
                store.close()


class TestWorkstreamDCrossRepoWireSchemaSisterBridgeAndCsrf(unittest.TestCase):
    """Verifies `/api/state` + `/api/sister-bridge` wire fields, kill-switch Discord alert, & CSRF parity."""

    def test_live_wire_fields_sister_bridge_kill_switch_alert_and_cross_port_csrf(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "wire_v43.db")
            try:
                portfolio = PortfolioLedger(ledger, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus, portfolio)
                guardian = RiskGuardian(sim, bus, portfolio)

                pair = MatchedPair(
                    pair_id="MACRO-FED-DEC",
                    title="Fed Funds Target Dec",
                    category="MACRO",
                    kalshi_ticker="KXFED-26DEC-T425",
                    poly_condition_id="0xfed",
                    poly_yes_token_id="9001",
                    poly_no_token_id="9002",
                    poly_fee_rate=0.01,
                    kalshi_multiplier=1.0,
                )
                ledger.upsert_pair(pair)
                bp = CrossVenueBookPair(pair, poly_venue=Venue.POLY_GLOBAL)
                bp.kalshi_book.apply_snapshot(
                    L2SnapshotEvent(
                        pair_id=pair.pair_id,
                        venue=Venue.KALSHI,
                        yes_bids=((39.0, 100.0),),
                        yes_asks=((41.0, 100.0),),
                        exchange_ts_ms=1_000,
                        recv_ns=1_000_000,
                        seq=1,
                    )
                )
                bus.register_pair(bp)

                nfp_sm = SingleMarketState(
                    MarketInstrument(
                        market_id="KXNFP-26DEC-WEAK",
                        kalshi_ticker="KXNFP-26DEC-WEAK",
                        title="US Payrolls < +100k",
                        category="MACRO",
                    )
                )
                nfp_sm.book.apply_snapshot(
                    L2SnapshotEvent(
                        pair_id="KXNFP-26DEC-WEAK",
                        venue=Venue.KALSHI,
                        yes_bids=((39.0, 80.0),),
                        yes_asks=((41.0, 80.0),),
                        exchange_ts_ms=1_000,
                        recv_ns=1_000_000,
                        seq=1,
                    )
                )
                bus.register_market(nfp_sm)

                app = create_cockpit_app(
                    bus,
                    ledger,
                    ui_path,
                    portfolio=portfolio,
                    risk_guardian=guardian,
                )
                client = TestClient(app)

                # 0. Empty-bus `/api/state` preserves Suite #16 5-quote baseline while `/api/sister-bridge` emits 6
                empty_bus = UnifiedEventBus()
                empty_app = create_cockpit_app(empty_bus, ledger, ui_path)
                empty_client = TestClient(empty_app)
                self.assertEqual(
                    len(empty_client.get("/api/state").json()["cross_desk_hedge_quotes"]),
                    5,
                )
                self.assertEqual(
                    len(empty_client.get("/api/sister-bridge").json()["cross_desk_hedge_quotes"]),
                    6,
                )

                # Cancelled background daemon task without `stop_requested=True` returns HTTP 503 on `/api/healthz`
                class _CancelledTaskStub:
                    def done(self) -> bool:
                        return True

                    def cancelled(self) -> bool:
                        return True

                    def exception(self) -> None:
                        return None

                empty_app.state.cloud_daemon = SimpleNamespace(
                    risk_guardian=guardian, stop_requested=False
                )
                empty_app.state.cloud_daemon_task = _CancelledTaskStub()
                hz_cancelled = empty_client.get("/api/healthz")
                self.assertEqual(hz_cancelled.status_code, 503)
                self.assertEqual(hz_cancelled.json()["status"], "degraded_daemon_crashed")

                for bad_subpath in (
                    "/markets/KXBTC/orderbook?cursor=bad%00null",
                    "/markets/KXBTC/orderbook?cursor=bad space",
                    "/markets/KXBTC/orderbook\x1f",
                ):
                    with self.assertRaises(PermissionError):
                        validate_kalshi_subpath("GET", bad_subpath)

                # 1. Initial baseline snapshot (`mid = 40.0c`, `yes_ask = 41.0c`, `prob_change_24h = 0.0`)
                st0 = client.get("/api/state").json()
                json.dumps(st0, allow_nan=False)
                m0 = st0["markets"][0]
                self.assertEqual(m0["kalshi_ticker"], "KXFED-26DEC-T425")
                self.assertEqual(m0["yes_ask"], 41.0)
                self.assertEqual(m0["yes_ask_usd"], 0.41)
                self.assertEqual(m0["prob_change_24h"], 0.0)

                s0 = st0["single_markets"][0]
                self.assertEqual(s0["kalshi_ticker"], "KXNFP-26DEC-WEAK")
                self.assertEqual(s0["yes_ask"], 41.0)
                self.assertEqual(s0["yes_ask_usd"], 0.41)
                self.assertEqual(s0["prob_change_24h"], 0.0)

                hedge_by_ticker = {q["kalshi_ticker"]: q for q in st0["cross_desk_hedge_quotes"]}
                self.assertIn("KXNFP-26DEC-WEAK", hedge_by_ticker)
                self.assertEqual(hedge_by_ticker["KXNFP-26DEC-WEAK"]["equities_proxy_symbol"], "DIA")
                self.assertEqual(hedge_by_ticker["KXNFP-26DEC-WEAK"]["kalshi_yes_ask_cents"], 41.0)

                # 2. Update L2 midpoints from `40.0c` -> `54.0c` (`53/55`) -> `prob_change_24h == +0.14`!
                async def _push_shocks() -> None:
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id=pair.pair_id,
                            venue=Venue.KALSHI,
                            yes_bids=((53.0, 120.0),),
                            yes_asks=((55.0, 120.0),),
                            exchange_ts_ms=2_000,
                            recv_ns=2_000_000,
                            seq=2,
                        )
                    )
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXNFP-26DEC-WEAK",
                            venue=Venue.KALSHI,
                            yes_bids=((53.0, 90.0),),
                            yes_asks=((55.0, 90.0),),
                            exchange_ts_ms=2_000,
                            recv_ns=2_000_000,
                            seq=2,
                        )
                    )

                asyncio.run(_push_shocks())

                resp_bridge = client.get("/api/sister-bridge")
                self.assertEqual(resp_bridge.status_code, 200)
                self.assertLess(len(resp_bridge.content), 16_384)
                br = resp_bridge.json()
                self.assertTrue(br["ok"])
                self.assertEqual(br["markets"][0]["kalshi_ticker"], "KXFED-26DEC-T425")
                self.assertEqual(br["markets"][0]["yes_ask_usd"], 0.55)
                self.assertAlmostEqual(br["markets"][0]["prob_change_24h"], 0.14, places=4)
                self.assertEqual(br["single_markets"][0]["kalshi_ticker"], "KXNFP-26DEC-WEAK")
                self.assertEqual(br["single_markets"][0]["yes_ask_usd"], 0.55)
                self.assertAlmostEqual(br["single_markets"][0]["prob_change_24h"], 0.14, places=4)
                br_hedges = {q["kalshi_ticker"]: q for q in br["cross_desk_hedge_quotes"]}
                self.assertEqual(br_hedges["KXNFP-26DEC-WEAK"]["kalshi_yes_ask_cents"], 55.0)

                # 3. Cross-port localhost CSRF rejection (`Origin: http://127.0.0.1:9999` -> 403)
                csrf_bad_9999 = client.post(
                    "/api/kill-switch",
                    headers={"Origin": "http://127.0.0.1:9999"},
                )
                self.assertEqual(csrf_bad_9999.status_code, 403)
                self.assertFalse(guardian.kill_switch_latched)

                csrf_bad_8001 = client.post(
                    "/api/kill-switch",
                    headers={"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8001"},
                )
                self.assertEqual(csrf_bad_8001.status_code, 403)

                # 4. Same-origin `POST /api/kill-switch` latches guardian & fires immediate `P0_CRITICAL` Discord alert!
                ks_ok = client.post(
                    "/api/kill-switch",
                    headers={"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8000"},
                )
                self.assertEqual(ks_ok.status_code, 200)
                ks_body = ks_ok.json()
                self.assertTrue(ks_body["ok"])
                self.assertTrue(ks_body["kill_switch_latched"])
                self.assertTrue(ks_body["discord_alert_dispatched"])
                self.assertEqual(len(app.state.ui_discord_notifier.outbox), 1)
                alert_msg = app.state.ui_discord_notifier.outbox[0]
                self.assertIn("@here", alert_msg["content"])
                self.assertIn("UI_OPERATOR_EMERGENCY_STOP", json.dumps(alert_msg))

                # 5. `MFAMS_SISTER_KALSHI_TOKEN`, live-money mutation gate, & `/api/security-status` alias keys
                sec_status = client.get("/api/security-status").json()
                self.assertIn("env_example_present", sec_status)
                self.assertTrue(sec_status["csrf_host_shield_active"])
                self.assertTrue(sec_status["csrf_cswsh_host_shield_active"])

                with patch.dict(
                    os.environ,
                    {
                        "MFAMS_COCKPIT_API_TOKEN": "",
                        "MFAMS_UI_API_TOKEN": "",
                        "MFAMS_API_TOKEN": "",
                        "MFAMS_SISTER_KALSHI_TOKEN": "sister_kalshi_shared_token_2026_ok",
                    },
                    clear=False,
                ):
                    self.assertEqual(client.get("/api/sister-bridge").status_code, 401)
                    self.assertEqual(
                        client.get(
                            "/api/sister-bridge",
                            headers={"X-MFAMS-Token": "sister_kalshi_shared_token_2026_ok"},
                        ).status_code,
                        200,
                    )

                with patch.dict(
                    os.environ,
                    {
                        "KALSHI_ALLOW_LIVE_MONEY": "true",
                        "MFAMS_COCKPIT_API_TOKEN": "",
                        "MFAMS_UI_API_TOKEN": "",
                        "MFAMS_API_TOKEN": "",
                        "MFAMS_SISTER_KALSHI_TOKEN": "",
                    },
                    clear=False,
                ):
                    self.assertEqual(client.post("/api/discord-test").status_code, 401)
                    self.assertEqual(client.get("/api/healthz").status_code, 200)
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
