# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // P1-14..24 KALSHI NICHES & ALTDATA TESTS   ·░▒▓ ║
# ║ ──── CPI Cliff · Calendar Hazard · PGA · Senate · $0-Maker Oracles  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit tests for `edge_finder/kalshi_macro_sports_niches.py` (`P1-14..17` + `MicroBankrollFeeGuard`)
and `edge_finder/kalshi_zero_fee_altdata.py` (`P1-18..24` + `LipTruncationAndCongruenceOptimizer`).
"""

from __future__ import annotations

import unittest

from edge_finder.kalshi_macro_sports_niches import (
    CalendarHazardTermStructureScanner,
    CalendarTenorQuote,
    GolfCutLineWavePricer,
    InflationRoundingCliffEngine,
    InflationSubcomponentInput,
    LegislativeProceduralClockEngine,
    MicroBankrollFeeGuard,
    build_default_kalshi_niches_snapshot,
)
from edge_finder.kalshi_zero_fee_altdata import (
    AaaGasAsymmetricPassThroughEngine,
    BillboardLuminateReconstructor,
    CdcStateLowerBoundEngine,
    EiaCrudeApiCascadeEngine,
    FreddieMacPmmsLockEngine,
    LipTruncationAndCongruenceOptimizer,
    NhcHurricaneReconLatticeEngine,
    SpaceXRegulatoryGateAndTariffEngine,
    build_default_altdata_niches_snapshot,
)


class TestKalshiMacroSportsNiches(unittest.TestCase):
    """Tests `MicroBankrollFeeGuard` and `P1-14..P1-17` structural Kalshi niche engines."""

    def test_micro_bankroll_fee_guard_and_cpi_rounding_cliff(self) -> None:
        rep = MicroBankrollFeeGuard.evaluate_micro_clip(
            bankroll_usd=100.0,
            price_cents=35.0,
            fair_prob_yes=0.52,
            kalshi_multiplier=1.0,
            prefer_maker=True,
        )
        self.assertTrue(rep.viable_at_bankroll)
        self.assertGreaterEqual(rep.recommended_contracts, 1)
        self.assertGreater(rep.whole_cent_taker_drag_cents, 0.0)

        no_edge = MicroBankrollFeeGuard.evaluate_micro_clip(
            bankroll_usd=100.0,
            price_cents=60.0,
            fair_prob_yes=0.55,
        )
        self.assertFalse(no_edge.viable_at_bankroll)
        self.assertEqual(no_edge.recommended_role, "SKIP_NO_EDGE")

        cpi = InflationRoundingCliffEngine.evaluate_cpi_strike(
            InflationSubcomponentInput(
                cleveland_fed_mom_pct=0.238,
                gas_retail_mom_pct=0.35,
                used_cars_mom_pct=0.25,
                shelter_zillow_adj_pct=0.002,
                nowcast_std_pct=0.040,
            ),
            strike_tenths_pct=0.2,
            consensus_rounded_pct=0.2,
            market_yes_bid_cents=31.0,
            market_yes_ask_cents=34.0,
            bankroll_usd=100.0,
        )
        self.assertGreater(cpi.exact_cliff_prob_yes, 0.40)

    def test_calendar_hazard_golf_wave_and_legislative_clocks(self) -> None:
        sigs = CalendarHazardTermStructureScanner.scan_deadline_curve(
            [
                CalendarTenorQuote("KXIPO-JUN", days_to_deadline=30.0, yes_bid_cents=46.0, yes_ask_cents=48.0),
                CalendarTenorQuote("KXIPO-SEP", days_to_deadline=120.0, yes_bid_cents=39.0, yes_ask_cents=41.0),
            ]
        )
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0].signal_type, "RISK_FREE_CALENDAR_ARB")
        self.assertGreater(sigs[0].net_arb_edge_cents, 0.0)

        golf = GolfCutLineWavePricer.evaluate_player_cut_survival(
            player_name="AM Clubhouse Finisher",
            current_score_to_par=2.0,
            holes_remaining_to_36=0,
            player_sg_per_round=0.5,
            player_in_gusty_wave=False,
            gusty_wave_field_fraction=0.50,
            gusty_wave_holes_left_avg=14.0,
            wind_penalty_strokes_per_18=2.5,
            current_projected_cut_to_par=1.0,
            market_yes_bid_cents=25.0,
            market_yes_ask_cents=28.0,
            bankroll_usd=100.0,
        )
        self.assertGreater(golf.make_cut_prob_yes, 0.35)

        senate = LegislativeProceduralClockEngine.evaluate_senate_deadline(
            market_id="KXSEN-TEST",
            hours_until_deadline=24.0,
            cloture_filed=False,
            cloture_invoked=False,
            is_executive_nomination=False,
            scheduled_recess_hours_in_window=8.0,
            contested_opposition=True,
            market_yes_bid_cents=25.0,
        )
        self.assertTrue(senate.procedural_clock_locked_out)

        scotus = LegislativeProceduralClockEngine.evaluate_scotus_opinion_window(
            market_id="KXSCOTUS-TEST",
            scheduled_opinion_days_before_deadline=0,
            total_remaining_opinion_days_in_term=8,
            market_yes_bid_cents=18.0,
        )
        self.assertTrue(scotus.procedural_clock_locked_out)
        self.assertEqual(scotus.recommended_action, "SWEEP_NO_ZERO_OPINION_DAYS")
        self.assertLessEqual(scotus.fair_prob_yes, 0.01)

        snap = build_default_kalshi_niches_snapshot(100.0)
        self.assertIn("p1_14_cpi_rounding_cliff", snap)
        self.assertIn("p1_17_senate_clock", snap)


class TestKalshiZeroFeeAltDataSuite(unittest.TestCase):
    """Tests `LipTruncationAndCongruenceOptimizer` and all 7 `$0`-maker-fee engines (`P1-18..24`)."""

    def test_lip_truncation_optimizer_and_seven_zero_fee_oracles(self) -> None:
        self.assertEqual(LipTruncationAndCongruenceOptimizer.snap_mod4_contracts(5), 4)
        self.assertEqual(LipTruncationAndCongruenceOptimizer.snap_mod4_contracts(7), 8)

        lip_100 = LipTruncationAndCongruenceOptimizer.optimize_lip_deployment(bankroll_usd=100.0)
        self.assertEqual(lip_100.topology_mode, "PIGGYBACK_CONCENTRATED_100")
        self.assertEqual(lip_100.congruent_clip_contracts % 4, 0)

        lip_25k = LipTruncationAndCongruenceOptimizer.optimize_lip_deployment(
            bankroll_usd=25_000.0,
            target_size_contracts=750,
            existing_book_depth_per_side=250,
        )
        self.assertEqual(lip_25k.topology_mode, "DORMANT_BOOK_ACTIVATOR_25K")

        pmms = FreddieMacPmmsLockEngine.evaluate_pmms_strike(
            obmmi_thu_to_tue_rates_pct=[6.50, 6.52, 6.51, 6.51],
            mnd_wednesday_rate_pct=6.50,
            obmmi_tuesday_rate_pct=6.51,
            strike_pct=6.40,
        )
        self.assertEqual(pmms["maker_fee_usd"], 0.0)
        self.assertGreater(pmms["fair_prob_yes"], 0.85)

        gas = AaaGasAsymmetricPassThroughEngine.evaluate_aaa_strike(
            today_aaa_usd=3.14,
            gasbuddy_2200_et_usd=3.17,
            rbob_5d_delta_usd_per_gal=0.06,
            strike_usd=3.15,
        )
        self.assertGreater(gas["fair_prob_yes"], 0.70)

        bb = BillboardLuminateReconstructor.compare_chart_contenders(
            song_a_paid_streams=30_000_000,
            song_a_free_streams=10_000_000,
            song_a_radio_impressions_m=50.0,
            song_a_digital_sales=10_000,
            song_b_paid_streams=20_000_000,
            song_b_free_streams=8_000_000,
            song_b_radio_impressions_m=15.0,
            song_b_digital_sales=2_000,
        )
        self.assertGreater(bb["prob_song_a_number_one"], 0.80)

        nhc = NhcHurricaneReconLatticeEngine.evaluate_recon_pass(
            flight_level_mb=700,
            peak_fl_wind_kt=118.0,
            sfmr_surface_wind_kt=105.0,
            target_category=3,
        )
        self.assertEqual(nhc["nhc_5kt_lattice_advisory_kt"] % 5, 0)

        eia = EiaCrudeApiCascadeEngine.evaluate_eia_strike(
            prior_eia_stocks_mbbl=428.0,
            consensus_change_mbbl=-1.0,
            api_tuesday_change_mbbl=4.2,
            strike_stocks_mbbl=429.0,
        )
        self.assertGreater(eia["posterior_prob_above_strike"], 0.65)

        cdc = CdcStateLowerBoundEngine.evaluate_cdc_threshold(
            prior_cdc_national_cases=440,
            state_incremental_deltas={"TX": 12, "NM": 5},
            strike_cases=450,
        )
        self.assertEqual(cdc["status"], "DETERMINISTIC_LOWER_BOUND_CROSSED")
        self.assertGreater(cdc["hard_lower_bound_cases"], 450)
        self.assertGreaterEqual(cdc["fair_prob_above_strike"], 0.99)

        spx = SpaceXRegulatoryGateAndTariffEngine.evaluate_launch_window(
            hours_to_deadline=36.0,
            faa_license_active=True,
            faa_91_143_tfr_posted=False,
            cameron_county_closure_posted=False,
            market_yes_bid_cents=25.0,
        )
        self.assertLessEqual(spx["fair_prob_launch_by_deadline"], 0.02)

        dts = SpaceXRegulatoryGateAndTariffEngine.evaluate_dts_tariff_accrual(
            observed_mtd_deposits_musd=[400.0] * 12,
            business_days_elapsed=12,
            total_business_days_in_month=21,
            pms_15th_working_day_yet_to_hit=True,
            monthly_strike_busd=9.0,
        )
        self.assertGreater(dts["fair_prob_above_strike"], 0.70)

        snap = build_default_altdata_niches_snapshot(100.0)
        self.assertIn("p1_18_mortgage_pmms", snap)
        self.assertIn("p1_24_dts_tariff_accrual", snap)


if __name__ == "__main__":
    unittest.main()
