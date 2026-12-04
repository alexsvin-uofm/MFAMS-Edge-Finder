"""
Adversarial Unit, Microstructure, Tax, CLI & API Tests for `edge_finder/fast_track_wealth.py`.

Verifies all 16 hostile risk, tax, and Michigan regulatory guardrails plus package/UI invariants:
  1. 2026 `OBBBA §70114` (`IRC §165(d)` 90% loss cap) + Michigan `PA 168` (`4.25%`) + `IRC §1(g)`
     Kiddie Tax + `$80,000` `FAFSA/AOTC` MAGI cliff detection.
  2. Two-sided `2%` sportsbook arbitrage (`136.1%` effective tax rate = `-$3,610` net loss) vs.
     single-sided `+EV` steam vs. Stage 3 CME/XSP `§1256` (`60/40` LTCG/STCG, `100%` loss netting).
  3. Capital-conditioned SNR bonus conversion (`<$2,500` hedged/split vs `>=$2,500` unhedged `+EV`),
     `0.32x` 12-wallet fragmentation, and quarterly tax escrow deduction.
  4. CFTC non-sports primary catalyst sniping (`$1,500` residual depth ceiling, `Aug–Oct` seasonal
     gate on `NHC URNT12`, offshore Polymarket US-person block) & `4c->22c` pre-expiry tail convexity
     vs. `-EV` `98c` subjective UMA disputed bonds (`f* = -25%`).
  5. Unregulated Sim-Funded Prop Evals (`EOD` `40.0%` vs `INTRADAY_UNREALIZED` `22.31%` trap,
     true cost per XFA, `$22,500` personal CME `§1256` retirement crossover, and `FINRA Rule 3210`
     internship PAD freeze).
  6. Stage 3 `0.22 * ATR` Stocks-In-Play `5m ORB` (`Sharpe ~1.35` live vs `0.10 * ATR` penalty,
     `CASH_T1` vs `SR_FINRA_2025_017` routing, `XSP/SPX` pin/wash shield).
  7. CLI `run_cockpit.py fast-track --json`, FastAPI `GET /api/fast-track`, and strict repo
     invariants (`len(edge_finder.__all__) == 227`, `ui/index.html` line 874, unique IDs, 0 CDNs).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient

import edge_finder
from edge_finder.bus import UnifiedEventBus
from edge_finder.fast_track_wealth import (
    IntradayOrbAndPropBarrierEngine,
    MultiStageFastWealthPlanner,
    Obbba2026MichiganSportsBootstrapEngine,
    PrimaryCatalystAndTailConvexityEngine,
    build_default_fast_track_snapshot,
)
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestFastTrackWealthEnginesAndGuardrails(unittest.TestCase):
    """Tests all 4 engines, 16 hostile guardrails, input validation, CLI, API, and UI invariants."""

    def test_obbba_2026_after_tax_edge_and_kiddie_tax_escalation(self) -> None:
        # At 24% Fed + 4.25% MI = 28.25% marginal rate and p = 0.50, breakeven edge is +1.969%
        low_edge = Obbba2026MichiganSportsBootstrapEngine.evaluate_obbba_after_tax_edge(
            pre_tax_edge_frac=0.015,
            win_prob=0.50,
            fed_marginal_rate=0.24,
        )
        self.assertAlmostEqual(low_edge.breakeven_pre_tax_edge_pct, 1.969, places=2)
        self.assertLess(low_edge.after_tax_ev_per_dollar_pct, 0.0)
        self.assertEqual(low_edge.verdict, "TAX_DESTROYED_NEGATIVE_EV")

        # +5.5% single-sided steam survives 2026 OBBBA 90% loss cap cleanly
        sharp_edge = Obbba2026MichiganSportsBootstrapEngine.evaluate_obbba_after_tax_edge(
            pre_tax_edge_frac=0.055,
            win_prob=0.56,
            fed_marginal_rate=0.24,
        )
        self.assertGreater(sharp_edge.after_tax_ev_per_dollar_pct, 2.5)
        self.assertEqual(sharp_edge.verdict, "SURVIVES_2026_OBBBA_90PCT_CAP")

        # IRC §1(g) Kiddie Tax escalates dependent <24 student rate to parent marginal rate (35% + 4.25%)
        kiddie_edge = Obbba2026MichiganSportsBootstrapEngine.evaluate_obbba_after_tax_edge(
            pre_tax_edge_frac=0.055,
            win_prob=0.56,
            fed_marginal_rate=0.12,
            is_under_24_dependent_student=True,
            parent_marginal_fed_rate=0.35,
        )
        self.assertTrue(kiddie_edge.kiddie_tax_triggered)
        self.assertAlmostEqual(kiddie_edge.combined_marginal_tax_rate_pct, 39.25, places=2)
        self.assertLess(kiddie_edge.after_tax_ev_per_dollar_pct, sharp_edge.after_tax_ev_per_dollar_pct)

    def test_two_sided_arb_136pct_tax_ruin_vs_cme_sec1256(self) -> None:
        rows = {
            r["regime_id"]: r
            for r in Obbba2026MichiganSportsBootstrapEngine.compare_arb_vs_sharp_ev_2026_tax()
        }
        arb_item = rows["NAIVE_2SIDED_ARB_ITEMIZED_90PCT"]
        self.assertAlmostEqual(float(arb_item["effective_tax_rate_pct"]), 136.1, places=1)
        self.assertAlmostEqual(float(arb_item["net_after_tax_profit_usd"]), -3_610.0, places=0)
        self.assertTrue(bool(arb_item["aotc_fafsa_cliff_triggered"]))

        sess_ev = rows["SHARP_SINGLE_SIDED_EV_PER_OPERATOR_SESSION"]
        cme_1256 = rows["STAGE3_CME_AND_XSP_SEC1256_60_40"]
        self.assertGreater(float(sess_ev["net_after_tax_profit_usd"]), 5_000.0)
        self.assertGreater(
            float(cme_1256["net_after_tax_profit_usd"]),
            float(sess_ev["net_after_tax_profit_usd"]),
        )
        self.assertFalse(bool(cme_1256["aotc_fafsa_cliff_triggered"]))

    def test_capital_conditioned_snr_and_michigan_90d_bootstrap(self) -> None:
        # Micro $500 bankroll cannot cover $847 hedge float on a $200 +500 token -> splits into $25 mainline tokens
        snr_500 = Obbba2026MichiganSportsBootstrapEngine.evaluate_snr_bonus_conversion(200.0, 500.0)
        self.assertEqual(snr_500.recommended_mode, "SPLIT_25USD_TOKENS_MAINLINE_250")

        # $1,500 bankroll covers hedge float on $200 token -> hedges across MGCB mainlines (<$2,500 shield)
        snr_1500 = Obbba2026MichiganSportsBootstrapEngine.evaluate_snr_bonus_conversion(200.0, 1_500.0)
        self.assertEqual(snr_1500.recommended_mode, "MGCB_MAINLINE_CROSS_BOOK_HEDGE")
        self.assertGreater(snr_1500.hedged_conversion_pct, 70.0)

        # $5,000 bankroll with $100 token (<= 2.5% of W) -> deploys unhedged +EV SNR (~87.5% EV, $0 losing leg)
        snr_5000 = Obbba2026MichiganSportsBootstrapEngine.evaluate_snr_bonus_conversion(100.0, 5_000.0)
        self.assertEqual(snr_5000.recommended_mode, "UNHEDGED_PLUS_EV_SNR")
        self.assertAlmostEqual(snr_5000.unhedged_conversion_pct, 87.5, places=1)

        boot_500 = Obbba2026MichiganSportsBootstrapEngine.simulate_michigan_bootstrap_90d(500.0, mc_paths=200)
        boot_5000 = Obbba2026MichiganSportsBootstrapEngine.simulate_michigan_bootstrap_90d(5_000.0, mc_paths=200)
        self.assertEqual(boot_500["mi_kalshi_sports_compliance"], "ENJOINED_SEPT_2026_READ_ONLY_ORACLE_ONLY")
        self.assertTrue(boot_500["two_bank_aml_airgap_required"])
        # Capital-conditioned Stage 0: $500 seed yields realistic ~$1.1k-$2.1k promo lift (NOT $4,830!)
        self.assertGreater(float(boot_500["stage0_promo_cash_extracted_usd"]), 900.0)
        self.assertLess(float(boot_500["stage0_promo_cash_extracted_usd"]), 2_500.0)
        self.assertGreater(
            float(boot_5000["day90_after_tax_escrow_p50_usd"]),
            float(boot_500["day90_after_tax_escrow_p50_usd"]),
        )

    def test_catalyst_seasonality_depth_cap_and_bond_vs_tail_convexity(self) -> None:
        # December (month=12) disables NHC URNT12 hurricane recon; September (month=9) activates it
        dec_snipe = PrimaryCatalystAndTailConvexityEngine.evaluate_primary_catalyst_snipe(
            25_000.0, calendar_month=12, residual_book_depth_usd=10_000.0
        )
        sep_snipe = PrimaryCatalystAndTailConvexityEngine.evaluate_primary_catalyst_snipe(
            25_000.0, calendar_month=9, residual_book_depth_usd=10_000.0
        )
        self.assertFalse(bool(dec_snipe["nhc_urnt12_hurricane_season_active"]))
        self.assertTrue(bool(sep_snipe["nhc_urnt12_hurricane_season_active"]))
        # Hard-capped at $1,500 single-catalyst residual depth even when $10k passed
        self.assertLessEqual(float(dec_snipe["residual_book_depth_cap_usd"]), 1_500.0)
        self.assertGreater(float(dec_snipe["expected_net_profit_per_catalyst_usd"]), 200.0)

        # Offshore Polymarket Global blocked for US/MI execution
        offshore = PrimaryCatalystAndTailConvexityEngine.evaluate_primary_catalyst_snipe(
            5_000.0, venue="POLYMARKET_GLOBAL"
        )
        self.assertFalse(bool(offshore["us_michigan_compliant_execution"]))
        self.assertEqual(float(offshore["expected_net_profit_per_catalyst_usd"]), 0.0)

        # 98c subjective bond at 2.5% UMA dispute rate has negative Kelly (-25%), whereas 4c->22c tail convexity is +EV
        cmp_res = PrimaryCatalystAndTailConvexityEngine.compare_bond_carry_vs_tail_convexity(5_000.0)
        bond = cmp_res["subjective_bond_carry"]
        tail = cmp_res["pre_expiry_tail_convexity"]
        self.assertAlmostEqual(float(bond["exact_kelly_fraction_pct"]), -25.0, places=1)
        self.assertEqual(bond["verdict"], "AVOID_SUBJECTIVE_BONDS")
        self.assertGreater(float(tail["expected_return_per_slot_pct"]), 35.0)
        self.assertEqual(tail["verdict"], "HIGH_CONVEXITY_POSITIVE_KELLY")

    def test_sim_prop_hjb_crossover_and_orb_microstructure_guards(self) -> None:
        eod = IntradayOrbAndPropBarrierEngine.evaluate_sim_prop_barrier_option(
            trailing_mode="EOD", current_liquid_bankroll_usd=5_000.0
        )
        intra = IntradayOrbAndPropBarrierEngine.evaluate_sim_prop_barrier_option(
            trailing_mode="INTRADAY_UNREALIZED", current_liquid_bankroll_usd=5_000.0
        )
        self.assertAlmostEqual(float(eod["zero_drift_pass_eod_pct"]), 40.0, places=2)
        self.assertAlmostEqual(float(intra["zero_drift_pass_intraday_trail_pct"]), 22.31, places=2)
        self.assertGreater(float(eod["unconditional_payout_prob_pct"]), float(intra["unconditional_payout_prob_pct"]))
        self.assertEqual(eod["verdict"], "UNREGULATED_SIM_BARRIER_CALL_POSITIVE_EV")
        self.assertEqual(intra["verdict"], "AVOID_INTRADAY_TRAILING_TRAP")
        # True expected cost per funded XFA exceeds nominal $95 upfront fee (~$200-$350)
        self.assertGreater(float(eod["true_expected_cost_per_funded_xfa_usd"]), 180.0)

        # Crossover >= $22,500 recommends retiring 1099-NEC sim-prop for personal live CME §1256
        retired = IntradayOrbAndPropBarrierEngine.evaluate_sim_prop_barrier_option(
            trailing_mode="EOD", current_liquid_bankroll_usd=25_000.0
        )
        self.assertTrue(bool(retired["retire_to_personal_cme_1256"]))
        self.assertEqual(retired["verdict"], "RETIRE_SIM_PROP_CROSSOVER_TO_PERSONAL_LIVE_CME_1256")

        # FINRA Rule 3210 PAD freeze halts both Sim-Prop and Stage 3 ORB bots during Tier-1 internship
        pad_prop = IntradayOrbAndPropBarrierEngine.evaluate_sim_prop_barrier_option(
            internship_pad_freeze=True
        )
        pad_orb = IntradayOrbAndPropBarrierEngine.evaluate_stocks_in_play_orb_sleeve(
            25_000.0, internship_pad_freeze=True
        )
        self.assertEqual(pad_prop["verdict"], "HALTED_BY_INTERNSHIP_FINRA_3210_PAD_FREEZE")
        self.assertEqual(float(pad_prop["after_tax_fleet_ev_usd"]), 0.0)
        self.assertEqual(pad_orb["account_regime"], "HALTED_FINRA_3210_INTERNSHIP_PAD_FREEZE")

        # Tight 0.10*ATR stop suffers live Sharpe penalty vs widened 0.22*ATR stop
        orb_tight = IntradayOrbAndPropBarrierEngine.evaluate_stocks_in_play_orb_sleeve(
            15_000.0, atr_stop_mult=0.10
        )
        orb_wide = IntradayOrbAndPropBarrierEngine.evaluate_stocks_in_play_orb_sleeve(
            15_000.0, atr_stop_mult=0.22
        )
        self.assertGreater(
            float(orb_wide["slippage_adjusted_live_sharpe"]),
            float(orb_tight["slippage_adjusted_live_sharpe"]),
        )
        self.assertIn("XSP/SPX", str(orb_wide["options_pin_and_wash_guard"]))

    def test_strict_validation_rejects_bool_nan_inf_and_invalid_bounds(self) -> None:
        for bad in (True, False, None, float("nan"), float("inf"), -100.0):
            with self.assertRaises(ValueError):
                MultiStageFastWealthPlanner.build_plan(starting_bankroll_usd=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            IntradayOrbAndPropBarrierEngine.evaluate_sim_prop_barrier_option(trailing_mode="UNKNOWN")

    def test_fastapi_endpoint_and_cli_fast_track_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "ft_test.db")
            try:
                bus = UnifiedEventBus()
                app = create_cockpit_app(bus, store, REPO_ROOT / "ui" / "index.html")
                client = TestClient(app)

                r_def = client.get("/api/fast-track")
                self.assertEqual(r_def.status_code, 200)
                body = r_def.json()
                self.assertEqual(body["starting_bankroll_usd"], 1_500.0)
                self.assertEqual(body["hostile_audit_guardrails_enforced"], 16)
                self.assertEqual(len(body["trajectory_milestones"]), 5)
                self.assertEqual(len(body["graveyard_of_fast_money"]), 6)

                r_custom = client.get(
                    "/api/fast-track?bankroll_usd=5000&kiddie_tax=true&include_prop_evals=false"
                )
                self.assertEqual(r_custom.status_code, 200)
                c_body = r_custom.json()
                self.assertEqual(c_body["starting_bankroll_usd"], 5_000.0)
                self.assertTrue(c_body["is_under_24_dependent_student"])
                self.assertFalse(c_body["include_prop_evals"])
            finally:
                store.close()

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "run_cockpit.py"), "fast-track", "--bankroll-usd", "2500", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_json = json.loads(proc.stdout)
        self.assertEqual(cli_json["starting_bankroll_usd"], 2_500.0)
        self.assertTrue(math.isfinite(float(cli_json["trajectory_milestones"][4]["after_tax_p50_usd"])))

    def test_package_and_ui_invariants_preserved(self) -> None:
        # 1. Exact 227 package exports untouched
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)

        # 2. ui/index.html line 874 byte-identical, zero duplicate IDs, zero external CDNs
        ui_html = (REPO_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        ui_lines = ui_html.splitlines()
        self.assertEqual(
            ui_lines[873].strip(),
            '<span class="brand-title">Edge Finder <span style="font-size: 12px; font-weight: 600; color: var(--ink-3);">v4.0 · FastCore</span></span>',
        )
        all_ids = re.findall(r'\bid="([^"]+)"', ui_html)
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertIn("viz-fasttrack", all_ids)
        self.assertIn("fasttrack-stage", all_ids)
        self.assertIsNone(re.search(r'<(?:script|link)\b[^>]+https?://', ui_html, flags=re.IGNORECASE))


if __name__ == "__main__":
    unittest.main()
