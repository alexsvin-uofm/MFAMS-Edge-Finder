# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // v4.4 PLATT-PAVA, MURPHY & QUEUE HAZARD    ·░▒▓ ║
# ║ ──── mfams_fastcore v0.8.0 Parity · Mills Ratio · Cluster Replay V1 ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
20th Test Suite (`v4.4` + `mfams_fastcore v0.8.0`) verifying:
  1. Workstream A (`mfams_fastcore v0.8.0`):
     - `fast_platt_pava_calibrate_and_murphy` vs `fast_platt_pava_calibrate_and_murphy_py`
       `0.000000` parity across weighted/unweighted inputs, `0/1` perfect separation,
       tied-probability PAVA pooling, flat out-of-range extrapolation, Murphy (1973)
       exact 3-term Brier identity (`REL - RES + UNC + within_bin_term == BS`),
       epistemic `prob_std_errors` shrinking small-sample vs large-sample
       `fast_kelly_slate_waterfill`, and `NaN`/`Inf`/`bool`/bounds `ValueError` guards.
     - `fast_maker_queue_fill_hazard` vs `fast_maker_queue_fill_hazard_py` `0.000000` parity,
       `a_exp > 100` & `a_exp > 1,000` log-space Mills-ratio numerical stability without
       `inf * 0 = NaN`, Cont-Kukanov queue depletion monotonicity, VPIN toxic sweep
       quote-gating, and `NaN`/`Inf`/`bool`/negative-bound `ValueError` guards.
  2. Workstream B (Calibration, Murphy Ledger Decomposition & Cross-Desk Cluster Replay):
     - `ForecastAndKellyEngine.fit_platt_pava_calibrator` & `extremize_platt(..., calibrator=...)`
       (preserving default `slope_a=1.45, intercept_b=0.0` 100%).
     - `LedgerStore.compute_murphy_brier_decomposition` (`< 2` zeroed dict & resolved pods).
     - `BacktestValidator.export_event_cluster_envelope` (`EVENT_CLUSTER_REPLAY_V1`).
     - `GET /api/state` (`oms.murphy_decomposition`) & `GET /api/sister-bridge`
       (`< 16 KiB` wire cap + `<= 16` `event_cluster_replay` items).
  3. Workstream C (Port 8000 Cockpit Observability Polish & Package Invariants):
     - `len(edge_finder.__all__) == 227`, `README.md` line 1 router callout, `ui/index.html`
       line 874 `"v4.0 · FastCore"` badge, zero duplicate `id="..."` attributes, zero external
       CDNs, and `#topbar-reserve-chip`, `#topbar-bss-chip`, `#btn-topbar-kill-arm` 2-step halt.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tempfile
import unittest

from fastapi.testclient import TestClient

import edge_finder
from edge_finder.alpha_models import ForecastAndKellyEngine, logit, sigmoid
from edge_finder.bus import UnifiedEventBus
from edge_finder.fastcore_bridge import (
    FASTCORE_VERSION,
    _round_ties_even_scaled,
    benchmark_fastcore,
    fast_kelly_slate_waterfill,
    fast_maker_queue_fill_hazard,
    fast_maker_queue_fill_hazard_py,
    fast_platt_pava_calibrate_and_murphy,
    fast_platt_pava_calibrate_and_murphy_py,
)
from edge_finder.models import (
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderSide,
    ResolutionEvent,
    TimeInForce,
    Venue,
)
from edge_finder.orderbook import CrossVenueBookPair, SingleMarketState
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.risk_guardian import RiskGuardian
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore, PortfolioLedger
from edge_finder.validator import BacktestValidator, EventClusterPnl

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWorkstreamAPlattPavaMurphyAndQueueHazard(unittest.TestCase):
    """Tests `mfams_fastcore v0.8.0` Platt-PAVA-Murphy & Inverse-Gaussian queue hazard kernels."""

    def _assert_calibrator_zero_diff(self, res_a: dict, res_b: dict) -> None:
        scalar_keys = (
            "platt_slope_a",
            "platt_intercept_b",
            "isotonic_blend",
            "brier_score",
            "raw_brier_score",
            "reliability",
            "resolution",
            "uncertainty",
            "within_bin_term",
            "ece",
            "brier_skill_score",
        )
        for k in scalar_keys:
            self.assertTrue(math.isfinite(float(res_a[k])), f"Non-finite {k} in res_a")
            self.assertEqual(res_a[k], res_b[k], f"Parity mismatch on {k}: {res_a[k]} vs {res_b[k]}")
        self.assertEqual(res_a["pava_knot_xs"], res_b["pava_knot_xs"])
        self.assertEqual(res_a["pava_knot_ys"], res_b["pava_knot_ys"])
        self.assertEqual(res_a["calibrated_probs"], res_b["calibrated_probs"])
        self.assertEqual(res_a["prob_std_errors"], res_b["prob_std_errors"])

    def _assert_hazard_zero_diff(self, res_a: dict, res_b: dict) -> None:
        for k in (
            "fill_prob",
            "effective_queue_contracts",
            "depletion_drift_per_sec",
            "depletion_sigma_per_sqrt_sec",
            "toxic_arrival_rate_per_sec",
            "toxic_fill_share",
            "expected_net_ev_cents_per_ct",
            "expected_total_ev_usd",
            "should_quote",
        ):
            if isinstance(res_a[k], float):
                self.assertTrue(math.isfinite(res_a[k]), f"Non-finite {k}")
            self.assertEqual(res_a[k], res_b[k], f"Parity mismatch on {k}: {res_a[k]} vs {res_b[k]}")

    def test_platt_pava_murphy_parity_perfect_separation_and_kelly_se_shrinkage(self) -> None:
        self.assertTrue(FASTCORE_VERSION.startswith(("0.7.0", "0.8.0", "0.9.0")))
        bench = benchmark_fastcore(iterations=200)
        self.assertIn("platt_pava_us_per_eval", bench)
        self.assertIn("queue_hazard_ns_per_eval", bench)
        self.assertEqual(bench["parity_max_abs_diff"], 0.0)

        # 1. Overconfident raw NWP/LLM probabilities vs empirical outcomes + market mids
        train_probs = [
            0.03, 0.06, 0.10, 0.14, 0.18, 0.25, 0.32, 0.40, 0.48, 0.55,
            0.62, 0.68, 0.75, 0.82, 0.88, 0.91, 0.94, 0.96, 0.98, 0.99,
        ]
        train_outcomes = [0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1]
        market_mids = [0.50] * len(train_probs)
        weights = [1.0 + 0.15 * (i % 5) for i in range(len(train_probs))]

        res_bridge = fast_platt_pava_calibrate_and_murphy(
            train_probs=train_probs,
            train_outcomes=train_outcomes,
            eval_market_mids=market_mids,
            weights=weights,
            l2_reg=0.05,
            isotonic_blend=0.35,
            n_bins=10,
        )
        res_py = fast_platt_pava_calibrate_and_murphy_py(
            train_probs=train_probs,
            train_outcomes=train_outcomes,
            eval_market_mids=market_mids,
            weights=weights,
            l2_reg=0.05,
            isotonic_blend=0.35,
            n_bins=10,
        )
        self._assert_calibrator_zero_diff(res_bridge, res_py)

        # Exact Murphy (1973) 3-term + within-bin additive identity
        murphy_sum = round(
            res_bridge["reliability"]
            - res_bridge["resolution"]
            + res_bridge["uncertainty"]
            + res_bridge["within_bin_term"],
            6,
        )
        self.assertEqual(murphy_sum, res_bridge["brier_score"])
        self.assertLessEqual(res_bridge["brier_score"], res_bridge["raw_brier_score"])
        self.assertGreater(res_bridge["brier_skill_score"], 0.0)
        self.assertGreaterEqual(res_bridge["ece"], 0.0)

        # 2. Perfect separation `0/1` boundary case -> zero NaN/Inf, bounded slope/intercept
        sep_probs = [0.0, 0.01, 0.04, 0.96, 0.99, 1.0]
        sep_outcomes = [0, 0, 0, 1, 1, 1]
        sep_eval = [0.0, 0.10, 0.50, 0.90, 1.0]
        sep_res = fast_platt_pava_calibrate_and_murphy(
            sep_probs, sep_outcomes, eval_probs=sep_eval, l2_reg=0.02, isotonic_blend=0.35
        )
        sep_py = fast_platt_pava_calibrate_and_murphy_py(
            sep_probs, sep_outcomes, eval_probs=sep_eval, l2_reg=0.02, isotonic_blend=0.35
        )
        self._assert_calibrator_zero_diff(sep_res, sep_py)
        self.assertGreaterEqual(sep_res["platt_slope_a"], 0.10)
        self.assertLessEqual(sep_res["platt_slope_a"], 5.0)
        self.assertGreaterEqual(sep_res["platt_intercept_b"], -4.0)
        self.assertLessEqual(sep_res["platt_intercept_b"], 4.0)
        for p_c, se_c in zip(sep_res["calibrated_probs"], sep_res["prob_std_errors"]):
            self.assertGreaterEqual(p_c, 1e-4)
            self.assertLessEqual(p_c, 1.0 - 1e-4)
            self.assertGreaterEqual(se_c, 0.0)
        self.assertEqual(
            sep_res["calibrated_probs"],
            sorted(sep_res["calibrated_probs"]),
        )

        # 3. Tied raw probabilities + non-monotone outcomes under pure PAVA (`isotonic_blend=1.0`)
        tied_p = [0.20, 0.20, 0.45, 0.45, 0.70, 0.70]
        tied_y = [0, 1, 1, 1, 0, 1]  # knot means: 0.50, 1.00, 0.50 -> PAVA pools [0.45, 0.70] to 0.75
        grid_eval = [0.05, 0.20, 0.325, 0.45, 0.60, 0.70, 0.95]
        iso_res = fast_platt_pava_calibrate_and_murphy(
            tied_p, tied_y, eval_probs=grid_eval, isotonic_blend=1.0
        )
        iso_py = fast_platt_pava_calibrate_and_murphy_py(
            tied_p, tied_y, eval_probs=grid_eval, isotonic_blend=1.0
        )
        self._assert_calibrator_zero_diff(iso_res, iso_py)
        self.assertEqual(iso_res["calibrated_probs"], sorted(iso_res["calibrated_probs"]))
        # Flat extrapolation below 0.20 and above 0.70
        self.assertAlmostEqual(iso_res["calibrated_probs"][0], 0.5, places=6)
        self.assertAlmostEqual(iso_res["calibrated_probs"][-1], 0.75, places=6)

        # 4. Epistemic `prob_std_errors` shrink with sample size N and throttle `fast_kelly_slate_waterfill`
        base_p = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
        base_y = [0, 0, 0, 1, 0, 1, 1, 1]
        slate_eval = [0.44, 0.34, 0.22]
        cal_small = fast_platt_pava_calibrate_and_murphy(base_p, base_y, eval_probs=slate_eval)
        cal_large = fast_platt_pava_calibrate_and_murphy(
            base_p * 25, base_y * 25, eval_probs=slate_eval
        )
        for se_s, se_l in zip(cal_small["prob_std_errors"], cal_large["prob_std_errors"]):
            self.assertGreater(se_s, se_l)

        kelly_small = fast_kelly_slate_waterfill(
            probs=slate_eval,
            asks_cents=[30.0, 26.0, 32.0],
            bankroll_usd=2_500.0,
            prob_std_errors=cal_small["prob_std_errors"],
            kappa=0.25,
            is_maker=True,
        )
        kelly_large = fast_kelly_slate_waterfill(
            probs=slate_eval,
            asks_cents=[30.0, 26.0, 32.0],
            bankroll_usd=2_500.0,
            prob_std_errors=cal_large["prob_std_errors"],
            kappa=0.25,
            is_maker=True,
        )
        self.assertLess(kelly_small["total_outlay_usd"], kelly_large["total_outlay_usd"])
        self.assertLess(kelly_small["shrunk_probs"][0], kelly_large["shrunk_probs"][0])

    def test_platt_pava_validation_nan_inf_bool_and_bounds(self) -> None:
        bad_cases = (
            {"train_probs": [], "train_outcomes": []},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0]},
            {"train_probs": [float("nan"), 0.6], "train_outcomes": [0, 1]},
            {"train_probs": [float("inf"), 0.6], "train_outcomes": [0, 1]},
            {"train_probs": [True, 0.6], "train_outcomes": [0, 1]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [False, True]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 2]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0.5, 1.0]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "weights": [1.0, 0.0]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "weights": [1e-320, 1.0]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "weights": [1e-7, 1.0]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "weights": [1.0, -2.0]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "weights": [1.0, float("nan")]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "l2_reg": -0.01},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "l2_reg": float("nan")},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "isotonic_blend": float("inf")},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "n_bins": 1},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "n_bins": 51},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "n_bins": -4},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "eval_probs": []},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "eval_outcomes": [1]},
            {"train_probs": [0.4, 0.6], "train_outcomes": [0, 1], "eval_market_mids": [0.5]},
        )
        for bad_kw in bad_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_kw!r}"):
                fast_platt_pava_calibrate_and_murphy(**bad_kw)

    def test_maker_queue_fill_hazard_mills_ratio_stability_and_vpin_gate(self) -> None:
        # 1. Extreme `a_exp > 100` AND `a_exp > 1,100` (where `math.exp(a_exp)` overflows IEEE-754 f64!)
        for qa, qc, tau, lam_u, vp in (
            (0.0, 1e-12, 5.0, 4.0, 0.20),
            (25.0, 10.0, 10.0, 0.0, 0.25),
            (150.0, 20.0, 2.0, 10.0, 0.15),   # a_exp > 250
            (650.0, 40.0, 5.0, 12.0, 0.05),   # a_exp > 1,200 (`exp(1200)` -> Overflow without Mills ratio!)
            (12_000.0, 100.0, 3.0, 8.0, 0.10),
        ):
            hz_b = fast_maker_queue_fill_hazard(
                queue_ahead_contracts=qa,
                order_contracts=qc,
                horizon_sec=tau,
                uninformed_rate_per_sec=lam_u,
                cancel_rate_per_sec=0.0 if lam_u == 0.0 else 0.6,
                vpin=vp,
            )
            hz_p = fast_maker_queue_fill_hazard_py(
                queue_ahead_contracts=qa,
                order_contracts=qc,
                horizon_sec=tau,
                uninformed_rate_per_sec=lam_u,
                cancel_rate_per_sec=0.0 if lam_u == 0.0 else 0.6,
                vpin=vp,
            )
            self._assert_hazard_zero_diff(hz_b, hz_p)
            self.assertGreaterEqual(hz_b["fill_prob"], 0.0)
            self.assertLessEqual(hz_b["fill_prob"], 1.0)

        # Zero trade flow (`uninformed_rate_per_sec=0.0`) -> `fill_prob == 0.0` even with high cancellations!
        hz_zero = fast_maker_queue_fill_hazard(25.0, 10.0, 10.0, 0.0, cancel_rate_per_sec=0.0)
        self.assertEqual(hz_zero["fill_prob"], 0.0)
        self.assertFalse(hz_zero["should_quote"])
        hz_cancel_only = fast_maker_queue_fill_hazard(
            queue_ahead_contracts=0.0,
            order_contracts=1e-9,
            horizon_sec=30.0,
            uninformed_rate_per_sec=0.0,
            cancel_rate_per_sec=50.0,
            ck_depletion_eta=1.0,
        )
        self.assertEqual(hz_cancel_only["fill_prob"], 0.0)
        self.assertFalse(hz_cancel_only["should_quote"])

        # Self-trade-flow cap: extreme rival cancellations cannot fill `0.5 * qc` faster than trade flow
        hz_extreme_cancel = fast_maker_queue_fill_hazard(
            queue_ahead_contracts=200.0,
            order_contracts=20.0,
            horizon_sec=2.0,
            uninformed_rate_per_sec=2.0,
            cancel_rate_per_sec=100_000.0,
            ck_depletion_eta=1.0,
            vpin=0.0,
        )
        hz_front_of_queue = fast_maker_queue_fill_hazard(
            queue_ahead_contracts=0.0,
            order_contracts=20.0,
            horizon_sec=2.0,
            uninformed_rate_per_sec=2.0,
            cancel_rate_per_sec=0.0,
            ck_depletion_eta=0.0,
            vpin=0.0,
        )
        self.assertLessEqual(hz_extreme_cancel["fill_prob"], hz_front_of_queue["fill_prob"])

        # Smooth `erfcx_cody` monotonicity across `z2 == 6.0` (`qa = 3.99, 4.00, 4.01`)
        hz_z2_lo = fast_maker_queue_fill_hazard(3.99, 10.0, 1.0, 9.0, cancel_rate_per_sec=0.0, vpin=0.0)
        hz_z2_eq = fast_maker_queue_fill_hazard(4.00, 10.0, 1.0, 9.0, cancel_rate_per_sec=0.0, vpin=0.0)
        hz_z2_hi = fast_maker_queue_fill_hazard(4.01, 10.0, 1.0, 9.0, cancel_rate_per_sec=0.0, vpin=0.0)
        self._assert_hazard_zero_diff(
            hz_z2_eq,
            fast_maker_queue_fill_hazard_py(4.00, 10.0, 1.0, 9.0, cancel_rate_per_sec=0.0, vpin=0.0),
        )
        self.assertGreater(hz_z2_lo["fill_prob"], hz_z2_eq["fill_prob"])
        self.assertGreater(hz_z2_eq["fill_prob"], hz_z2_hi["fill_prob"])
        self.assertLess(hz_z2_lo["fill_prob"] - hz_z2_eq["fill_prob"], 0.005)
        self.assertLess(hz_z2_eq["fill_prob"] - hz_z2_hi["fill_prob"], 0.005)
        self.assertEqual(_round_ties_even_scaled(1e308, 1_000_000.0), 0.0)

        # 2. Monotonicity across queue depth, horizon, and Cont-Kukanov cancellation eta
        hz_near = fast_maker_queue_fill_hazard(15.0, 10.0, 12.0, 5.0)
        hz_mid = fast_maker_queue_fill_hazard(75.0, 10.0, 12.0, 5.0)
        hz_deep = fast_maker_queue_fill_hazard(250.0, 10.0, 12.0, 5.0)
        self.assertGreater(hz_near["fill_prob"], hz_mid["fill_prob"])
        self.assertGreater(hz_mid["fill_prob"], hz_deep["fill_prob"])

        hz_eta_lo = fast_maker_queue_fill_hazard(80.0, 12.0, 10.0, 4.0, cancel_rate_per_sec=4.0, ck_depletion_eta=0.0)
        hz_eta_hi = fast_maker_queue_fill_hazard(80.0, 12.0, 10.0, 4.0, cancel_rate_per_sec=4.0, ck_depletion_eta=0.8)
        self.assertGreater(hz_eta_hi["fill_prob"], hz_eta_lo["fill_prob"])

        # 3. VPIN surge flips `expected_net_ev_cents_per_ct` negative and `should_quote` False
        hz_calm = fast_maker_queue_fill_hazard(
            queue_ahead_contracts=40.0,
            order_contracts=20.0,
            horizon_sec=15.0,
            uninformed_rate_per_sec=5.0,
            vpin=0.18,
            vpin_warn_threshold=0.55,
            toxic_arrival_psi=2.5,
            half_spread_cents=1.0,
            maker_rebate_cents=0.25,
            maker_fee_cents=0.0,
            toxic_jump_cents=3.5,
        )
        hz_toxic = fast_maker_queue_fill_hazard(
            queue_ahead_contracts=40.0,
            order_contracts=20.0,
            horizon_sec=15.0,
            uninformed_rate_per_sec=5.0,
            vpin=0.88,
            vpin_warn_threshold=0.55,
            toxic_arrival_psi=2.5,
            half_spread_cents=1.0,
            maker_rebate_cents=0.25,
            maker_fee_cents=0.0,
            toxic_jump_cents=3.5,
        )
        self._assert_hazard_zero_diff(
            hz_toxic,
            fast_maker_queue_fill_hazard_py(
                queue_ahead_contracts=40.0,
                order_contracts=20.0,
                horizon_sec=15.0,
                uninformed_rate_per_sec=5.0,
                vpin=0.88,
                vpin_warn_threshold=0.55,
                toxic_arrival_psi=2.5,
                half_spread_cents=1.0,
                maker_rebate_cents=0.25,
                maker_fee_cents=0.0,
                toxic_jump_cents=3.5,
            ),
        )
        self.assertTrue(hz_calm["should_quote"])
        self.assertGreater(hz_calm["expected_net_ev_cents_per_ct"], 0.0)
        self.assertFalse(hz_toxic["should_quote"])
        self.assertLess(hz_toxic["expected_net_ev_cents_per_ct"], 0.0)
        self.assertGreater(hz_toxic["toxic_fill_share"], hz_calm["toxic_fill_share"])

        # 4. AppSec / FFI invalid input rejection
        for bad_hz in (
            {"queue_ahead_contracts": -1.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0},
            {"queue_ahead_contracts": 10.0, "order_contracts": 0.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0},
            {"queue_ahead_contracts": 10.0, "order_contracts": -4.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 0.0, "uninformed_rate_per_sec": 2.0},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": -0.1},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0, "cancel_rate_per_sec": -1.0},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0, "ck_depletion_eta": -0.2},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0, "toxic_arrival_psi": -0.5},
            {"queue_ahead_contracts": float("nan"), "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": float("inf"), "uninformed_rate_per_sec": 2.0},
            {"queue_ahead_contracts": True, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0, "half_spread_cents": 1e12},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0, "maker_rebate_cents": -0.1},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0, "maker_fee_cents": -0.1},
            {"queue_ahead_contracts": 10.0, "order_contracts": 10.0, "horizon_sec": 5.0, "uninformed_rate_per_sec": 2.0, "toxic_jump_cents": 1e12},
        ):
            with self.assertRaises(ValueError):
                fast_maker_queue_fill_hazard(**bad_hz)


class TestWorkstreamBCalibrationLedgerMurphyAndClusterReplay(unittest.TestCase):
    """Tests `ForecastAndKellyEngine`, `LedgerStore` Murphy decomposition, & Cross-Desk Replay V1."""

    def test_forecast_engine_calibrator_and_extremize_platt_backward_compat(self) -> None:
        # Default `calibrator=None` preserves `(slope_a=1.45, intercept_b=0.0)` bit-for-bit
        self.assertAlmostEqual(
            ForecastAndKellyEngine.extremize_platt(0.64),
            sigmoid(1.45 * logit(0.64)),
            places=15,
        )
        train_p = [0.08, 0.16, 0.28, 0.42, 0.58, 0.72, 0.84, 0.92]
        train_y = [0, 0, 1, 0, 1, 0, 1, 1]
        cal_pure_platt = ForecastAndKellyEngine.fit_platt_pava_calibrator(
            train_probs=train_p,
            train_outcomes=train_y,
            isotonic_blend=0.0,
        )
        p_platt_only = ForecastAndKellyEngine.extremize_platt(0.64, calibrator=cal_pure_platt)
        expected_platt = round(
            sigmoid(cal_pure_platt["platt_slope_a"] * logit(0.64) + cal_pure_platt["platt_intercept_b"]),
            6,
        )
        self.assertEqual(p_platt_only, expected_platt)

        # Full Platt + PAVA isotonic blend (`isotonic_blend=0.50`) matches `calibrated_probs` to `0.000000`
        cal = ForecastAndKellyEngine.fit_platt_pava_calibrator(
            train_probs=train_p,
            train_outcomes=train_y,
            isotonic_blend=0.50,
        )
        self.assertEqual(cal["isotonic_blend"], 0.50)
        self.assertTrue(len(cal["pava_knot_xs"]) >= 2)
        for test_p in (0.02, 0.28, 0.50, 0.64, 0.97):
            cal_eval = ForecastAndKellyEngine.fit_platt_pava_calibrator(
                train_probs=train_p,
                train_outcomes=train_y,
                eval_probs=[test_p],
                isotonic_blend=0.50,
            )
            self.assertEqual(
                round(ForecastAndKellyEngine.extremize_platt(test_p, calibrator=cal), 6),
                cal_eval["calibrated_probs"][0],
            )

        with self.assertRaises(ValueError):
            ForecastAndKellyEngine.extremize_platt(
                0.64, calibrator={"platt_slope_a": float("nan"), "platt_intercept_b": 0.0}
            )

    def test_validator_export_event_cluster_envelope_schema_and_guards(self) -> None:
        clusters = [
            EventClusterPnl("KXCPI-26DEC", 1_765_468_800_000, 42.50, 180.0),
            EventClusterPnl("KXFED-26NOV", 1_762_963_200_000, -12.25, 120.0),
        ]
        env = BacktestValidator.export_event_cluster_envelope(
            clusters,
            reference_bankroll_usd=2_500.0,
            strategy_id="POD6_ALTDATA",
            regime_tags={"KXCPI-26DEC": "MACRO_CPI"},
        )
        self.assertEqual(env["schema_version"], "EVENT_CLUSTER_REPLAY_V1")
        self.assertEqual(env["reference_bankroll_usd"], 2_500.0)
        self.assertEqual(env["strategy_id"], "POD6_ALTDATA")
        self.assertEqual(env["cluster_count"], 2)
        items = env["event_clusters"]
        self.assertEqual(items[0]["cluster_id"], "KXFED-26NOV")
        self.assertEqual(items[1]["cluster_id"], "KXCPI-26DEC")
        self.assertEqual(items[1]["event_regime"], "MACRO_CPI")
        self.assertEqual(items[0]["event_regime"], "STANDARD")
        self.assertRegex(items[0]["date_iso"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertAlmostEqual(items[1]["return_frac"], 42.50 / 2_500.0, places=6)

        with self.assertRaises(ValueError):
            BacktestValidator.export_event_cluster_envelope(clusters, reference_bankroll_usd=0.0)
        with self.assertRaises(ValueError):
            BacktestValidator.export_event_cluster_envelope(
                [EventClusterPnl("BAD", 1_000, float("nan"), 10.0)]
            )

    def test_ledger_murphy_decomposition_and_sister_bridge_16kib_replay(self) -> None:
        ui_path = REPO_ROOT / "ui" / "index.html"
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "v44.db")
            try:
                # 1. `< 2` resolved forecasts -> clean zeroed dict with `sample_count == 0`
                empty_m = store.compute_murphy_brier_decomposition()
                self.assertEqual(empty_m["sample_count"], 0)
                self.assertEqual(empty_m["brier_score"], 0.0)

                store.log_pod_forecast("PAIR-SOLO", "POD4", 0.70, 0.55, 1_700_000_000_000)
                store.score_pod_forecasts("PAIR-SOLO", 1)
                one_m = store.compute_murphy_brier_decomposition()
                self.assertEqual(one_m["sample_count"], 0)

                bus = UnifiedEventBus()
                portfolio = PortfolioLedger(store, initial_cash_usd=5_000.0)
                sim_broker = SimulatedBroker(bus, portfolio)
                guardian = RiskGuardian(sim_broker, bus, portfolio)
                app = create_cockpit_app(
                    bus=bus,
                    ledger=store,
                    ui_html_path=ui_path,
                    portfolio=portfolio,
                    risk_guardian=guardian,
                )
                client = TestClient(app)

                br_empty = client.get("/api/sister-bridge")
                self.assertEqual(br_empty.status_code, 200)
                self.assertLess(len(br_empty.content), 16_384)
                self.assertEqual(br_empty.json()["event_cluster_replay"], [])
                self.assertEqual(br_empty.json()["event_cluster_schema"], "EVENT_CLUSTER_REPLAY_V1")

                # 2. Populate 12 resolved forecasts + 20 settled market resolutions (caps at <= 16!)
                raw_ps = [0.15, 0.22, 0.30, 0.38, 0.45, 0.55, 0.64, 0.72, 0.80, 0.86, 0.90, 0.94]
                outs = [0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1]
                for i, (pr, oy) in enumerate(zip(raw_ps, outs)):
                    pid = f"KXTEST-{i:02d}"
                    store.log_pod_forecast(pid, "POD6", pr, 0.50, 1_700_000_000_000 + i * 1_000)
                    store.score_pod_forecasts(pid, oy)

                m_all = store.compute_murphy_brier_decomposition()
                m_pod6 = store.compute_murphy_brier_decomposition(strategy_id="POD6")
                self.assertEqual(m_all["sample_count"], 13)
                self.assertEqual(m_all["evaluation_mode"], "REGULARIZED_BAYES_FIT")
                self.assertEqual(m_pod6["sample_count"], 12)
                hits_before = store._murphy_cache_hits
                m_all_cached = store.compute_murphy_brier_decomposition()
                self.assertEqual(store._murphy_cache_hits, hits_before + 1)
                self.assertEqual(m_all_cached, m_all)
                self.assertEqual(
                    round(
                        m_pod6["reliability"]
                        - m_pod6["resolution"]
                        + m_pod6["uncertainty"]
                        + m_pod6["within_bin_term"],
                        6,
                    ),
                    m_pod6["brier_score"],
                )

                # Open unsettled single BUY fill (`open_contracts > 0`) MUST be excluded from settled clusters!
                open_ord = portfolio.create_and_reserve_order(
                    OrderIntent(
                        client_order_id="COID-V44-OPEN-UNSETTLED",
                        strategy_id="POD6",
                        pair_id="KXOPEN-UNSETTLED",
                        kalshi_ticker="KXOPEN-26DEC",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=40.0,
                        contracts=10,
                        tif=TimeInForce.IOC,
                        post_only=False,
                        submitted_recv_ns=1_500_000,
                    ),
                )
                portfolio.record_fill(
                    order_id=open_ord.order_id,
                    contracts=10,
                    fill_price_cents=40.0,
                    liquidity_role=LiquidityRole.TAKER,
                    fill_recv_ns=1_600_000,
                )
                self.assertEqual(store.list_settled_event_cluster_rows(limit=16), [])

                # Closed round-trip `BUY` + `SELL` (`open_contracts == 0`) on a single market IS included
                bus.register_market(
                    SingleMarketState(
                        MarketInstrument(
                            market_id="KXCLOSED-RT",
                            kalshi_ticker="KXCLOSED-RT",
                            title="Closed Roundtrip",
                            category="WEATHER",
                        )
                    )
                )
                rt_buy = portfolio.create_and_reserve_order(
                    OrderIntent(
                        client_order_id="COID-V44-RT-BUY",
                        strategy_id="POD4",
                        pair_id="KXCLOSED-RT",
                        kalshi_ticker="KXCLOSED-RT",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=35.0,
                        contracts=8,
                        tif=TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=1_700_000,
                    ),
                )
                portfolio.record_fill(
                    order_id=rt_buy.order_id,
                    contracts=8,
                    fill_price_cents=35.0,
                    liquidity_role=LiquidityRole.MAKER,
                    fill_recv_ns=1_750_000_000_000_000_000,
                )
                rt_sell = portfolio.create_and_reserve_order(
                    OrderIntent(
                        client_order_id="COID-V44-RT-SELL",
                        strategy_id="POD4",
                        pair_id="KXCLOSED-RT",
                        kalshi_ticker="KXCLOSED-RT",
                        venue=Venue.KALSHI,
                        action=OrderAction.SELL,
                        side=OrderSide.YES,
                        limit_price_cents=60.0,
                        contracts=8,
                        tif=TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=1_800_000,
                    ),
                )
                portfolio.record_fill(
                    order_id=rt_sell.order_id,
                    contracts=8,
                    fill_price_cents=60.0,
                    liquidity_role=LiquidityRole.MAKER,
                    fill_recv_ns=1_750_000_010_000_000_000,
                )
                closed_only = store.list_settled_event_cluster_rows(limit=16)
                self.assertEqual([r["cluster_id"] for r in closed_only], ["KXCLOSED-RT"])
                self.assertEqual(closed_only[0]["settled_ts_ms"], 1_750_000_010_000)
                br_rt = client.get("/api/sister-bridge").json()
                self.assertEqual(br_rt["event_cluster_replay"][0]["event_regime"], "WEATHER")

                # Record 1 filled order + 20 resolutions to verify capital lookup & `<= 16` wire bound
                pair0 = MatchedPair(
                    pair_id="KXRES-19",
                    title="Macro CPI Cluster",
                    category="MACRO",
                    kalshi_ticker="KXCPI-26DEC-T03",
                    poly_condition_id="0x1",
                    poly_yes_token_id="1",
                    poly_no_token_id="2",
                    rule_verified=True,
                )
                store.upsert_pair(pair0)
                bp0 = CrossVenueBookPair(pair0)
                bp0.kalshi_book.apply_snapshot(
                    L2SnapshotEvent(
                        pair_id=pair0.pair_id,
                        venue=Venue.KALSHI,
                        yes_bids=((44.0, 100.0),),
                        yes_asks=((46.0, 100.0),),
                        exchange_ts_ms=1_000,
                        recv_ns=1_000_000,
                        seq=1,
                    )
                )
                bus.register_pair(bp0)

                ord_rec = portfolio.create_and_reserve_order(
                    OrderIntent(
                        client_order_id="COID-V44-001",
                        strategy_id="POD6",
                        pair_id="KXRES-19",
                        kalshi_ticker="KXCPI-26DEC-T03",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=44.0,
                        contracts=12,
                        tif=TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=2_000_000,
                    ),
                )
                portfolio.record_fill(
                    order_id=ord_rec.order_id,
                    contracts=12,
                    fill_price_cents=44.0,
                    liquidity_role=LiquidityRole.MAKER,
                    fill_recv_ns=3_000_000,
                )
                for idx in range(20):
                    store.record_resolution(
                        ResolutionEvent(
                            pair_id=f"KXRES-{idx:02d}",
                            venue=Venue.KALSHI,
                            outcome_yes=1 if (idx % 2 == 1) else 0,
                            close_ts_ms=1_760_000_000_000 + idx * 86_400_000,
                            settlement_ts_ms=1_760_000_060_000 + idx * 86_400_000,
                            recv_ns=10_000_000 + idx * 1_000,
                        ),
                        settled_pnl_delta_usd=6.72 if (idx % 2 == 1) else -5.28,
                    )

                st_resp = client.get("/api/state")
                self.assertEqual(st_resp.status_code, 200)
                st_json = st_resp.json()
                json.dumps(st_json, allow_nan=False)
                self.assertEqual(st_json["oms"]["murphy_decomposition"]["sample_count"], 13)

                br_resp = client.get("/api/sister-bridge")
                self.assertEqual(br_resp.status_code, 200)
                self.assertLess(len(br_resp.content), 16_384)
                br_json = br_resp.json()
                json.dumps(br_json, allow_nan=False)
                self.assertIn("reference_bankroll_usd", br_json)
                self.assertGreater(br_json["reference_bankroll_usd"], 0.0)
                replay = br_json["event_cluster_replay"]
                self.assertEqual(len(replay), 16)
                self.assertNotIn("KXOPEN-UNSETTLED", {r["cluster_id"] for r in replay})
                self.assertEqual(
                    [r["settled_ts_ms"] for r in replay],
                    sorted(r["settled_ts_ms"] for r in replay),
                )
                last_cluster = replay[-1]
                self.assertEqual(last_cluster["cluster_id"], "KXRES-19")
                self.assertEqual(last_cluster["event_regime"], "MACRO")
                self.assertGreater(last_cluster["capital_deployed_usd"], 5.0)

                # Adding 8 more resolved forecasts (`>= 20` total) switches to `CHRONOLOGICAL_OOS_SPLIT` & invalidates cache
                for extra_i in range(8):
                    epid = f"KXOOS-{extra_i:02d}"
                    store.log_pod_forecast(
                        epid, "POD6", 0.25 + 0.08 * extra_i, 0.50, 1_700_000_050_000 + extra_i * 1_000
                    )
                    store.score_pod_forecasts(epid, 1 if extra_i >= 4 else 0)
                m_oos = store.compute_murphy_brier_decomposition()
                self.assertEqual(m_oos["sample_count"], 21)
                self.assertEqual(m_oos["evaluation_mode"], "CHRONOLOGICAL_OOS_SPLIT")
            finally:
                store.close()


class TestWorkstreamCCockpitTopbarObservabilityAndInvariants(unittest.TestCase):
    """Verifies `ui/index.html` line 874, unique IDs, zero CDNs, topbar safety chips, & 227 exports."""

    def test_cockpit_ui_topbar_safety_controls_unique_ids_and_package_invariants(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)

        readme_lines = (REPO_ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        self.assertTrue(
            readme_lines[0].startswith(
                "> **Where to Start (IC Voters · $100 Canary Operators · Student Analysts)**"
            )
        )
        readme_full = "\n".join(readme_lines)
        self.assertIn("v4.4", readme_full)
        self.assertIn("0.8.0", readme_full)
        self.assertIn("test_v44_platt_pava_murphy_hazard.py", readme_full)

        ui_path = REPO_ROOT / "ui" / "index.html"
        html = ui_path.read_text(encoding="utf-8")
        lines = html.splitlines()
        self.assertEqual(
            lines[873].strip(),
            '<span class="brand-title">Edge Finder <span style="font-size: 12px; font-weight: 600; color: var(--ink-3);">v4.0 · FastCore</span></span>',
        )

        # Zero duplicate IDs across entire HTML document
        all_ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(all_ids), len(set(all_ids)))

        # Zero external CDN script/stylesheet references
        self.assertIsNone(re.search(r'<(?:script|link)\b[^>]+https?://', html, flags=re.IGNORECASE))

        # Topbar safety controls & 2-step halt JS wiring
        self.assertIn("topbar-right", html)
        self.assertIn('id="topbar-reserve-chip"', html)
        self.assertIn("RESERVE: 0%", html)
        self.assertIn('id="topbar-bss-chip"', html)
        self.assertIn("BSS: N/A", html)
        self.assertIn('id="btn-topbar-kill-arm"', html)
        self.assertIn("ARM HALT", html)
        self.assertIn("CONFIRM HALT", html)
        self.assertIn("murphy_decomposition", html)
        self.assertIn("reserved_order_cash_usd", html)
        self.assertIn("cockpitFetch('/api/kill-switch'", html)


if __name__ == "__main__":
    unittest.main()
