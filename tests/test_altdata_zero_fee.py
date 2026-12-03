# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // P1-18..24 ZERO-FEE ALTDATA & LIP CLIFF    ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit, CLI & FastAPI tests for `edge_finder/kalshi_zero_fee_altdata.py` (`P1-18..24`
`$0`-maker-fee alt-data engines + `LipTruncationAndCongruenceOptimizer`).
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from edge_finder.bus import UnifiedEventBus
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
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore
import run_cockpit


class TestKalshiZeroFeeAltdataNiches(unittest.TestCase):
    """Tests LIP $1.00 truncation cliff, mod-4 congruence, and all 7 P1-18..24 engines."""

    def test_lip_truncation_cliff_and_mod4_congruence(self) -> None:
        self.assertEqual(LipTruncationAndCongruenceOptimizer.snap_mod4_contracts(1), 4)
        self.assertEqual(LipTruncationAndCongruenceOptimizer.snap_mod4_contracts(9), 8)
        self.assertEqual(LipTruncationAndCongruenceOptimizer.snap_mod4_contracts(15), 16)

        # $100 personal seed concentrates into <= 2 markets and clears $1.00 cliff
        p100 = LipTruncationAndCongruenceOptimizer.optimize_lip_deployment(
            bankroll_usd=100.0,
            daily_pool_per_market_usd=120.0,
            period_days=7,
            target_size_contracts=750,
            existing_book_depth_per_side=900,
        )
        self.assertEqual(p100.topology_mode, "PIGGYBACK_CONCENTRATED_100")
        self.assertEqual(p100.congruent_clip_contracts % 4, 0)
        self.assertTrue(p100.clears_one_dollar_truncation_cliff)

        # $25,000 MFAMS Club self-activates dormant S_target=750 book (`existing=300 < 750`)
        p25k = LipTruncationAndCongruenceOptimizer.optimize_lip_deployment(
            bankroll_usd=25_000.0,
            daily_pool_per_market_usd=120.0,
            period_days=7,
            target_size_contracts=750,
            existing_book_depth_per_side=300,
        )
        self.assertEqual(p25k.topology_mode, "DORMANT_BOOK_ACTIVATOR_25K")
        self.assertEqual(p25k.congruent_clip_contracts % 4, 0)
        self.assertGreater(p25k.expected_period_payout_per_market_usd, 500.0)

    def test_p1_18_to_p1_24_engines(self) -> None:
        # P1-18: Freddie Mac PMMS closed Thu-Wed LPA window fades false Thu noise
        pmms = FreddieMacPmmsLockEngine.evaluate_pmms_strike(
            obmmi_thu_to_tue_rates_pct=[6.44, 6.45, 6.43, 6.44],
            mnd_wednesday_rate_pct=6.43,
            obmmi_tuesday_rate_pct=6.44,
            strike_pct=6.45,
            market_yes_bid_cents=58.0,
            market_yes_ask_cents=62.0,
        )
        self.assertEqual(pmms["maker_fee_usd"], 0.0)
        self.assertEqual(pmms["recommended_action"], "FADE_THU_NOISE_BUY_NO_MAKER")

        # P1-19: AAA daily gas GasBuddy lead + asymmetric RBOB pass-through
        gas = AaaGasAsymmetricPassThroughEngine.evaluate_aaa_strike(
            today_aaa_usd=3.144,
            gasbuddy_2200_et_usd=3.154,
            rbob_5d_delta_usd_per_gal=0.050,
            strike_usd=3.150,
        )
        self.assertGreater(gas["projected_aaa_tomorrow_usd"], 3.155)
        self.assertEqual(gas["recommended_action"], "BUY_YES_MAKER")

        # P1-20: Billboard 2026 (`1:2.5`) vs Jan 2027 (`1:1.5`) Luminate formula
        bb26 = BillboardLuminateReconstructor.compare_chart_contenders(
            song_a_paid_streams=20_000_000,
            song_a_free_streams=10_000_000,
            song_a_radio_impressions_m=50.0,
            song_a_digital_sales=5_000,
            song_b_paid_streams=21_000_000,
            song_b_free_streams=10_000_000,
            song_b_radio_impressions_m=5.0,
            song_b_digital_sales=2_000,
            regime_2027_youtube_active=False,
        )
        bb27 = BillboardLuminateReconstructor.compare_chart_contenders(
            song_a_paid_streams=20_000_000,
            song_a_free_streams=10_000_000,
            song_a_radio_impressions_m=50.0,
            song_a_digital_sales=5_000,
            song_b_paid_streams=21_000_000,
            song_b_free_streams=10_000_000,
            song_b_radio_impressions_m=5.0,
            song_b_digital_sales=2_000,
            regime_2027_youtube_active=True,
        )
        self.assertGreater(bb26["prob_song_a_number_one"], 0.90)
        self.assertGreater(bb27["song_a_points"], bb26["song_a_points"])

        # P1-21: NHC Hurricane Hunter 700mb (`0.90 * 115 = 103.5 kt`) -> snaps to 100 kt Cat 3!
        nhc = NhcHurricaneReconLatticeEngine.evaluate_recon_pass(
            flight_level_mb=700,
            peak_fl_wind_kt=115.0,
            sfmr_surface_wind_kt=100.0,
            target_category=3,
        )
        self.assertGreaterEqual(nhc["nhc_5kt_lattice_advisory_kt"], 100)
        self.assertGreater(nhc["prob_category_reached"], 0.85)

        # P1-22: EIA crude API cascade cuts variance by >60%
        eia = EiaCrudeApiCascadeEngine.evaluate_eia_strike(
            prior_eia_stocks_mbbl=428.0,
            consensus_change_mbbl=-1.0,
            api_tuesday_change_mbbl=4.0,
            strike_stocks_mbbl=429.0,
        )
        self.assertGreater(eia["variance_reduction_pct"], 60.0)
        self.assertGreater(eia["api_cascade_wedge_cents"], 35.0)

        # P1-23: CDC measles deterministic state lower-bound crossing
        cdc = CdcStateLowerBoundEngine.evaluate_cdc_threshold(
            prior_cdc_national_cases=440,
            state_incremental_deltas={"TX": 12, "NM": 4},
            cutoff_lag_buffer_cases=2,
            strike_cases=450,
        )
        self.assertEqual(cdc["hard_lower_bound_cases"], 454)
        self.assertEqual(cdc["status"], "DETERMINISTIC_LOWER_BOUND_CROSSED")
        self.assertEqual(cdc["fair_prob_above_strike"], 0.995)

        # P1-24: SpaceX missing FAA 91.143 TFR & Cameron Co. closure inside 48h -> <1% launch prob!
        spx = SpaceXRegulatoryGateAndTariffEngine.evaluate_launch_window(
            hours_to_deadline=48.0,
            faa_license_active=True,
            faa_91_143_tfr_posted=False,
            cameron_county_closure_posted=False,
            market_yes_bid_cents=25.0,
        )
        self.assertFalse(spx["hard_regulatory_gates_open"])
        self.assertEqual(spx["recommended_action"], "FADE_HYPE_BUY_NO_MAKER")
        self.assertGreater(spx["net_buy_no_edge_cents"], 20.0)

        dts = SpaceXRegulatoryGateAndTariffEngine.evaluate_dts_tariff_accrual(
            observed_mtd_deposits_musd=[400.0] * 10,
            business_days_elapsed=10,
            total_business_days_in_month=20,
            pms_15th_working_day_yet_to_hit=True,
            historical_pms_spike_musd=4_500.0,
            monthly_strike_busd=11.5,
        )
        self.assertAlmostEqual(dts["projected_month_total_busd"], 12.5, places=2)
        self.assertGreater(dts["fair_prob_above_strike"], 0.90)

    def test_cli_and_fastapi_altdata_endpoint(self) -> None:
        snap = build_default_altdata_niches_snapshot(100.0)
        json.dumps(snap, allow_nan=False)

        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "altdata-niches", "--bankroll-usd", "100", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        cli_j = json.loads(buf.getvalue())
        self.assertEqual(cli_j["bankroll_usd"], 100.0)

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "alt_api.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, repo_root / "ui" / "index.html")
            client = TestClient(app)

            r = client.get("/api/altdata-niches")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["bankroll_usd"], 100.0)
            ledger.close()


if __name__ == "__main__":
    unittest.main()
