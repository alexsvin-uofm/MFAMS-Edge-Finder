from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

from fastapi.testclient import TestClient

import edge_finder
from edge_finder.bus import UnifiedEventBus
from edge_finder.kalshi_new_alpha_parlays import (
    DirectionalPredictionEvaluator,
    KalshiExactFeeCalculator,
    KalshiNetNewStrategiesEngine,
    TailParlayAndClubFloorEngine,
    build_default_kalshi_alpha_parlay_snapshot,
    exact_equicorrelated_gaussian_copula_prob,
    exact_equicorrelated_student_t5_copula_prob,
)
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore


REPO_ROOT = Path(__file__).resolve().parent.parent


class KalshiNewAlphaAndParlaysTests(unittest.TestCase):
    def test_exact_centicent_and_fcm_fees(self) -> None:
        self.assertAlmostEqual(KalshiExactFeeCalculator.fee_usd(0.02, 1, coeff=0.07), 0.0014, places=6)
        self.assertAlmostEqual(
            KalshiExactFeeCalculator.fee_usd(0.02, 1, coeff=0.07, fcm_penny_ceil=True),
            0.01,
            places=6,
        )
        self.assertAlmostEqual(KalshiExactFeeCalculator.fee_usd(0.50, 100, coeff=0.07), 1.7500, places=6)
        self.assertAlmostEqual(KalshiExactFeeCalculator.fee_usd(0.50, 100, coeff=0.0175), 0.4375, places=6)
        self.assertAlmostEqual(KalshiExactFeeCalculator.fee_usd(0.50, 100, coeff=0.035), 0.8750, places=6)

    def test_seven_net_new_strategies_numerical_parity(self) -> None:
        s1_2 = KalshiNetNewStrategiesEngine.evaluate_s_new_1_collateral_return((0.40, 0.35))
        self.assertAlmostEqual(s1_2["net_locked_usd"], 0.25, places=4)
        self.assertAlmostEqual(s1_2["velocity_multiplier_x"], 5.00, places=2)
        self.assertAlmostEqual(s1_2["partial_fill_diagnostic_vm_x"], 1.18, places=2)

        s1_4 = KalshiNetNewStrategiesEngine.evaluate_s_new_1_collateral_return((0.30, 0.25, 0.20, 0.15))
        self.assertAlmostEqual(s1_4["gross_no_outlay_usd"], 3.10, places=4)
        self.assertAlmostEqual(s1_4["collateral_returned_usd"], 3.00, places=4)
        self.assertAlmostEqual(s1_4["net_locked_usd"], 0.10, places=4)
        self.assertAlmostEqual(s1_4["velocity_multiplier_x"], 31.00, places=2)

        s2 = KalshiNetNewStrategiesEngine.evaluate_s_new_2_subpenny_tails(2.1, 2.9, 100, designated_maker_series=True)
        self.assertAlmostEqual(s2["round_trip_maker_fee_usd"], 0.0853, places=4)
        self.assertAlmostEqual(s2["max_tolerable_jump_prob_pct"], 4.01, places=2)
        self.assertAlmostEqual(s2["upper_tail_99_1c_crash_q_star_pct"], 0.682, places=3)

        s3 = KalshiNetNewStrategiesEngine.evaluate_s_new_3_nonsports_mve_rfq(0.55, 0.60, 0.75, 12.0, 100)
        self.assertAlmostEqual(s3["gaussian_copula_prob"], 0.460429, places=4)
        self.assertAlmostEqual(s3["student_t5_copula_prob"], 0.460473, places=4)
        self.assertAlmostEqual(s3["min_locked_arb_per_ct_usd"], 0.0226, places=4)
        self.assertLess(s3["rfq_unchecked_ev_per_ct_usd"], 0.0)
        self.assertAlmostEqual(s3["rfq_3s_filtered_ev_per_ct_usd"], 0.0233, places=3)

        s4 = KalshiNetNewStrategiesEngine.evaluate_s_new_4_settlement_floor_float(1_000, 0.25, 0.25)
        self.assertAlmostEqual(s4["incremental_redeploy_alpha"]["30d_usd"], 4.42, places=2)
        self.assertAlmostEqual(s4["incremental_redeploy_alpha"]["90d_usd"], 13.25, places=2)

        s5 = KalshiNetNewStrategiesEngine.evaluate_s_new_5_collateral_apy_wedge(0.94, 0.96, 120.0)
        self.assertAlmostEqual(s5["kalshi_annualized_pct"], 9.97, places=2)
        self.assertAlmostEqual(s5["polymarket_annualized_pct"], 4.83, places=2)

        s6 = KalshiNetNewStrategiesEngine.evaluate_s_new_6_range_threshold_parity(28.0, 38.0, 31.0, 100)
        self.assertLess(s6["net_all_taker_m1_usd"], 0.0)
        self.assertAlmostEqual(s6["net_hybrid_m0_weather_usd"], 1.5888, places=4)
        self.assertAlmostEqual(s6["net_hybrid_desig_0175_usd"], 0.8021, places=4)

        s7_mi = KalshiNetNewStrategiesEngine.evaluate_s_new_7_skellam_sports_hook(1.6, 1.2, 0.54, michigan_resident=True)
        self.assertFalse(s7_mi["michigan_executable"])
        self.assertAlmostEqual(s7_mi["skellam_reg_tie_prob_pct"], 24.71, places=2)
        self.assertAlmostEqual(s7_mi["skellam_reg_win_prob_pct"], 46.66, places=2)
        self.assertAlmostEqual(s7_mi["skellam_ot_incl_prob_pct"], 60.00, places=2)
        self.assertAlmostEqual(s7_mi["naive_gaussian_mispricing_pp"], 12.79, places=1)

    def test_r2_directional_winners_curse_and_murphy_trap(self) -> None:
        d = DirectionalPredictionEvaluator.evaluate_directional_diagnostics(0.50, 1.0, 100)
        self.assertAlmostEqual(d["breakeven_taker_edge_m1_cents"], 2.749, places=3)
        wc = d["winners_curse_benchmark"]
        self.assertAlmostEqual(wc["directional_ioc_taker_ev_cents"], 1.251, places=3)
        self.assertAlmostEqual(wc["directional_post_only_m0_ev_cents"], -0.900, places=3)
        self.assertAlmostEqual(wc["directional_post_only_desig_ev_cents"], -1.031, places=3)
        mp = d["murphy_bss_counterexample"]
        self.assertAlmostEqual(mp["brier_skill_score_pct"], 0.1600, places=4)
        self.assertAlmostEqual(mp["net_taker_ev_cents"], -0.7493, places=4)

    def test_r3_r4_quadrature_lundberg_and_club_floor_surplus_kelly(self) -> None:
        g2 = exact_equicorrelated_gaussian_copula_prob((0.15, 0.15), 0.60)
        t2 = exact_equicorrelated_student_t5_copula_prob((0.15, 0.15), 0.60)
        self.assertAlmostEqual(g2, 0.067240, places=4)
        self.assertAlmostEqual(t2, 0.071551, places=4)

        t3 = exact_equicorrelated_student_t5_copula_prob((0.20, 0.20, 0.20), 0.65)
        self.assertAlmostEqual(t3, 0.07561, places=3)

        club_tkt = TailParlayAndClubFloorEngine.evaluate_tail_parlay_ticket(
            leg_prob=0.15,
            n_legs=2,
            rho=0.60,
            market_ask_cents=2.30,
            contracts=100,
            bankroll_usd=25_000.0,
            k_cluster=5,
            michigan_resident=True,
        )
        self.assertAlmostEqual(club_tkt["roi_pct"], 191.18, places=1)
        self.assertAlmostEqual(club_tkt["lundberg_r_quarter_kelly"], 5.4127, places=2)
        self.assertGreater(club_tkt["club_23125_floor_naive_qk_breach_pct"], 60.0)
        self.assertLess(club_tkt["club_23125_floor_surplus_qk_breach_pct"], 0.30)
        self.assertAlmostEqual(club_tkt["recommended_total_slate_stake_usd"], 22.58, places=2)
        self.assertAlmostEqual(club_tkt["recommended_per_ticket_stake_usd"], 4.52, places=2)

        cases = TailParlayAndClubFloorEngine.build_three_canonical_parlay_cases()
        self.assertAlmostEqual(cases[0]["roi_pct"], -22.00, places=1)
        self.assertAlmostEqual(cases[1]["roi_pct"], 191.18, places=1)
        self.assertAlmostEqual(cases[2]["roi_pct"], 1.70, places=2)

    def test_validation_guards_and_package_ui_api_cli_parity(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)
        with self.assertRaises(ValueError):
            build_default_kalshi_alpha_parlay_snapshot(float("nan"))
        with self.assertRaises(ValueError):
            build_default_kalshi_alpha_parlay_snapshot(1500.0, rho=1.5)

        ui_path = REPO_ROOT / "ui" / "index.html"
        ui_txt = ui_path.read_text(encoding="utf-8")
        self.assertIn("v4.0 · FastCore", ui_txt.splitlines()[873])
        self.assertIn('id="viz-parlaylab"', ui_txt)
        self.assertIn('id="parlaylab-stage"', ui_txt)
        self.assertIn("/api/kalshi-alpha-parlays", ui_txt)

        html_only = re.sub(r"<script\b[^>]*>.*?</script>", "", ui_txt, flags=re.S | re.I)
        html_only = re.sub(r"<style\b[^>]*>.*?</style>", "", html_only, flags=re.S | re.I)
        ids = re.findall(r'\bid="([^"]+)"', html_only)
        self.assertEqual(len(ids), len(set(ids)), "Duplicate static HTML IDs detected in ui/index.html")

        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            app = create_cockpit_app(bus, store, ui_path)
            client = TestClient(app)
            resp = client.get("/api/kalshi-alpha-parlays?bankroll_usd=25000&leg_prob=0.15&n_legs=2&rho=0.60&combo_ask_cents=2.30")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["track_mode"], "TRACK_2_MFAMS_CLUB_25K_FLOOR_23125")
            self.assertEqual(len(data["net_new_strategies"]), 7)
        finally:
            store.close()

        cli = subprocess.run(
            [sys.executable, str(REPO_ROOT / "run_cockpit.py"), "kalshi-parlays", "--bankroll-usd", "1500", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(cli.stdout)
        self.assertEqual(parsed["track_mode"], "TRACK_1_PERSONAL_HIGH_GROWTH")

    def test_critic_hardening_edge_cases_and_invariants(self) -> None:
        # 1. Tiny +EV Lundberg (0 < f_surplus_qk < 1e-7) must never raise ValueError or return 0% breach on r=0
        tiny = TailParlayAndClubFloorEngine.evaluate_tail_parlay_ticket(
            leg_prob=0.15, n_legs=2, rho=0.60, market_ask_cents=6.716, contracts=100, bankroll_usd=25_000.0
        )
        self.assertGreater(tiny["ev_per_contract_cents"], 0.0)
        self.assertGreaterEqual(tiny["club_23125_floor_surplus_qk_breach_pct"], 0.0)
        self.assertLessEqual(tiny["club_23125_floor_surplus_qk_breach_pct"], 100.0)

        # 2. Skellam high-lambda (lambda=25.0) preserves full probability mass (2 * reg_win + tie == 100%)
        s7_hi = KalshiNetNewStrategiesEngine.evaluate_s_new_7_skellam_sports_hook(lambda_a=25.0, lambda_b=25.0)
        total_mass = 2.0 * s7_hi["skellam_reg_win_prob_pct"] + s7_hi["skellam_reg_tie_prob_pct"]
        self.assertAlmostEqual(total_mass, 100.0, delta=0.02)

        # 3. High rho=0.95 & n_legs=6 adaptive quadrature preserves monotone copula bounds
        g6 = exact_equicorrelated_gaussian_copula_prob((0.15,) * 6, 0.95)
        t6 = exact_equicorrelated_student_t5_copula_prob((0.15,) * 6, 0.95)
        self.assertGreater(g6, 0.15 ** 6)
        self.assertGreater(t6, g6)
        self.assertLessEqual(t6, 0.15)

        # 4. MI sports parlay MUST zero out recommended stakes ($0.00)
        mi_sports = TailParlayAndClubFloorEngine.evaluate_tail_parlay_ticket(
            leg_prob=0.15, n_legs=2, rho=0.60, market_ask_cents=2.30, bankroll_usd=1_500.0,
            michigan_resident=True, is_sports_parlay=True
        )
        self.assertEqual(mi_sports["recommended_total_slate_stake_usd"], 0.0)
        self.assertEqual(mi_sports["recommended_per_ticket_stake_usd"], 0.0)
        self.assertEqual(mi_sports["verdict"], "MI_KALSHI_SPORTS_BLOCKED_OUT_OF_STATE_ONLY")

        # 5. Club dynamic cushion halts at $0.00 when W <= $23,125
        club_floor = TailParlayAndClubFloorEngine.evaluate_tail_parlay_ticket(
            leg_prob=0.15, n_legs=2, rho=0.60, market_ask_cents=2.30, bankroll_usd=23_125.0
        )
        self.assertEqual(club_floor["recommended_total_slate_stake_usd"], 0.0)
        self.assertEqual(club_floor["verdict"], "CLUB_BELOW_23125_FLOOR_HALTED")
        self.assertEqual(club_floor["club_23125_floor_surplus_qk_breach_pct"], 100.0)

        # 6. Combo maker (0.035) fee drag is ~50% of standard taker (0.070) + 0.5x haircut strictly lower
        t_taker = TailParlayAndClubFloorEngine.evaluate_tail_parlay_ticket(
            leg_prob=0.15, n_legs=2, rho=0.60, market_ask_cents=2.30, is_combo_maker=False
        )
        t_maker = TailParlayAndClubFloorEngine.evaluate_tail_parlay_ticket(
            leg_prob=0.15, n_legs=2, rho=0.60, market_ask_cents=2.30, is_combo_maker=True
        )
        self.assertLess(t_maker["fee_drag_pct_of_stake"], t_taker["fee_drag_pct_of_stake"] * 0.6)
        self.assertLess(t_taker["haircut_50pct_roi_pct"], t_taker["roi_pct"])

        # 7. lru_cache mutation isolation via copy.deepcopy
        snap1 = build_default_kalshi_alpha_parlay_snapshot(1_500.0)
        snap1["net_new_strategies"].clear()
        snap1["interactive_parlay_ticket"]["roi_pct"] = -999.0
        snap2 = build_default_kalshi_alpha_parlay_snapshot(1_500.0)
        self.assertEqual(len(snap2["net_new_strategies"]), 7)
        self.assertGreater(snap2["interactive_parlay_ticket"]["roi_pct"], 100.0)

        # 8. S-NEW-2 non-negative jump bound & large-contract ceil_centicent
        s2_tight = KalshiNetNewStrategiesEngine.evaluate_s_new_2_subpenny_tails(
            bid_cents=50.0, ask_cents=50.5, contracts=100, designated_maker_series=True
        )
        self.assertGreaterEqual(s2_tight["max_tolerable_jump_prob_pct"], 0.0)
        self.assertAlmostEqual(KalshiExactFeeCalculator.fee_usd(0.50, 100_000, coeff=0.07), 1750.0, places=4)

        # 9. API parity for new query params (is_combo_maker + is_sports_parlay MI block)
        ui_path = REPO_ROOT / "ui" / "index.html"
        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            app = create_cockpit_app(bus, store, ui_path)
            client = TestClient(app)
            resp = client.get(
                "/api/kalshi-alpha-parlays?bankroll_usd=1500&leg_prob=0.15&n_legs=5&rho=0.60"
                "&combo_ask_cents=2.30&k_cluster=10&is_combo_maker=true&is_sports_parlay=true&michigan_resident=true"
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            tkt = payload["interactive_parlay_ticket"]
            self.assertEqual(tkt["n_legs"], 5)
            self.assertEqual(tkt["k_cluster"], 10)
            self.assertTrue(tkt["is_combo_maker"])
            self.assertTrue(tkt["is_sports_parlay"])
            self.assertEqual(tkt["recommended_total_slate_stake_usd"], 0.0)
            self.assertEqual(tkt["verdict"], "MI_KALSHI_SPORTS_BLOCKED_OUT_OF_STATE_ONLY")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
