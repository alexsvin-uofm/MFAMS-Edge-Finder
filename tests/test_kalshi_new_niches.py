# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // P1-14..17 NICHES & $100 MICRO-SEED TESTS ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit & CLI/API tests for `edge_finder/kalshi_macro_sports_niches.py` (`P1-14..P1-17`)
and `$100` personal micro-seed sizing vs. `$25,000` MFAMS club scaling.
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
from edge_finder.lip_rebate_maker import build_default_lip_maker_snapshot
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore
import run_cockpit


class TestKalshiNewNichesAndMicroSeed(unittest.TestCase):
    """Tests $100 fee guard, KXCPI cliff, calendar arb, PGA wind-wave cut & Senate/SCOTUS clocks."""

    def test_micro_bankroll_fee_guard_100_vs_25000(self) -> None:
        # At $100 personal seed, routes to POST_ONLY_MAKER with small affordable integer clip (<= $10)
        plan_100 = MicroBankrollFeeGuard.evaluate_micro_clip(
            bankroll_usd=100.0,
            price_cents=35.0,
            fair_prob_yes=0.52,
            kalshi_multiplier=1.0,
            prefer_maker=True,
        )
        self.assertEqual(plan_100.recommended_role, "POST_ONLY_MAKER")
        self.assertGreaterEqual(plan_100.recommended_contracts, 1)
        self.assertLessEqual(plan_100.notional_at_risk_usd, 10.0)
        self.assertTrue(plan_100.viable_at_bankroll)
        self.assertGreater(plan_100.whole_cent_taker_drag_cents, 0.0)

        # At $25,000 MFAMS club fund, scales up contracts cleanly within 4% single-market cap
        plan_25k = MicroBankrollFeeGuard.evaluate_micro_clip(
            bankroll_usd=25_000.0,
            price_cents=35.0,
            fair_prob_yes=0.52,
            kalshi_multiplier=1.0,
            prefer_maker=True,
        )
        self.assertGreater(plan_25k.recommended_contracts, plan_100.recommended_contracts * 50)
        self.assertLessEqual(plan_25k.notional_at_risk_usd, 1_000.01)

    def test_p1_14_inflation_rounding_cliff_engine(self) -> None:
        self.assertEqual(InflationRoundingCliffEngine.bls_round_tenths(0.2499), 0.2)
        self.assertEqual(InflationRoundingCliffEngine.bls_round_tenths(0.2500), 0.3)
        self.assertEqual(InflationRoundingCliffEngine.bls_round_tenths(-0.2500), -0.3)

        ev = InflationRoundingCliffEngine.evaluate_cpi_strike(
            InflationSubcomponentInput(
                cleveland_fed_mom_pct=0.238,
                gas_retail_mom_pct=0.35,
                used_cars_mom_pct=0.25,
                shelter_zillow_adj_pct=0.002,
                nowcast_std_pct=0.040,
            ),
            strike_tenths_pct=0.2,
            consensus_rounded_pct=0.2,
            market_yes_bid_cents=30.0,
            market_yes_ask_cents=33.0,
            bankroll_usd=100.0,
        )
        self.assertEqual(ev.cutoff_unrounded_pct, 0.25)
        self.assertGreater(ev.rounding_wedge_cents, 30.0)
        self.assertEqual(ev.recommended_side, "BUY_YES")
        self.assertTrue(ev.micro_clip_plan.viable_at_bankroll)

    def test_p1_15_calendar_hazard_term_structure_scanner(self) -> None:
        signals = CalendarHazardTermStructureScanner.scan_deadline_curve(
            [
                CalendarTenorQuote("KXEVENT-JUN", days_to_deadline=30.0, yes_bid_cents=46.0, yes_ask_cents=48.0),
                CalendarTenorQuote("KXEVENT-SEP", days_to_deadline=120.0, yes_bid_cents=38.0, yes_ask_cents=40.0),
            ],
            kalshi_multiplier=0.0,
        )
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0].signal_type, "RISK_FREE_CALENDAR_ARB")
        # ask(far YES)=40c + ask(near NO)=(100-46)=54c => 94c < 100c => +6c locked risk-free arb!
        self.assertEqual(signals[0].locked_arb_cost_cents, 94.0)
        self.assertAlmostEqual(signals[0].net_arb_edge_cents, 6.0, places=4)

    def test_p1_16_golf_cut_line_wave_pricer(self) -> None:
        golf = GolfCutLineWavePricer.evaluate_player_cut_survival(
            player_name="Clubhouse AM Finisher",
            current_score_to_par=2.0,
            holes_remaining_to_36=0,
            player_in_gusty_wave=False,
            gusty_wave_field_fraction=0.50,
            gusty_wave_holes_left_avg=15.0,
            wind_penalty_strokes_per_18=2.4,
            current_projected_cut_to_par=1.0,
            market_yes_bid_cents=25.0,
            market_yes_ask_cents=28.0,
            bankroll_usd=100.0,
        )
        self.assertGreater(golf.wind_adjusted_cut_to_par, 1.8)
        self.assertGreater(golf.make_cut_prob_yes, golf.naive_market_prob_yes + 0.20)
        self.assertEqual(golf.recommended_action, "BUY_YES_MAKER")

    def test_p1_17_senate_and_scotus_procedural_clocks(self) -> None:
        sen = LegislativeProceduralClockEngine.evaluate_senate_deadline(
            market_id="KXSEN-BILL-FRI",
            hours_until_deadline=30.0,
            cloture_filed=False,
            cloture_invoked=False,
            is_executive_nomination=False,
            scheduled_recess_hours_in_window=10.0,
            contested_opposition=True,
            market_yes_bid_cents=25.0,
        )
        self.assertTrue(sen.procedural_clock_locked_out)
        self.assertEqual(sen.recommended_action, "SWEEP_NO_CLOCK_LOCK")
        self.assertGreater(sen.net_buy_no_edge_cents, 15.0)

        scotus = LegislativeProceduralClockEngine.evaluate_scotus_opinion_window(
            market_id="KXSCOTUS-WEEK",
            scheduled_opinion_days_before_deadline=0,
            total_remaining_opinion_days_in_term=8,
            market_yes_bid_cents=20.0,
        )
        self.assertTrue(scotus.procedural_clock_locked_out)
        self.assertEqual(scotus.recommended_action, "SWEEP_NO_ZERO_OPINION_DAYS")

    def test_lip_maker_and_niches_api_cli_at_100_dollars(self) -> None:
        # Verify $100 personal bankroll works natively on LIP maker backtest without clamping to $500
        lip_100 = build_default_lip_maker_snapshot(bankroll_usd=100.0)
        self.assertEqual(lip_100["bankroll_usd"], 100.0)
        self.assertEqual(lip_100["clip_contracts"], 2)
        self.assertTrue(lip_100["backtest_summary"]["double_entry_balanced"])
        self.assertTrue(lip_100["dmm_scorecard"]["dmm_application_ready"])

        # CLI `kalshi-niches --bankroll-usd 100 --json`
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "kalshi-niches", "--bankroll-usd", "100", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        kn_json = json.loads(buf.getvalue())
        json.dumps(kn_json, allow_nan=False)
        self.assertEqual(kn_json["bankroll_usd"], 100.0)

        # FastAPI `/api/kalshi-niches` at $100 default and $25,000 MFAMS tier
        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "kn_api.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            r_100 = client.get("/api/kalshi-niches")
            self.assertEqual(r_100.status_code, 200)
            self.assertEqual(r_100.json()["bankroll_usd"], 100.0)

            r_25k = client.get("/api/kalshi-niches?bankroll_usd=25000")
            self.assertEqual(r_25k.status_code, 200)
            self.assertEqual(r_25k.json()["bankroll_usd"], 25_000.0)
            ledger.close()


if __name__ == "__main__":
    unittest.main()
