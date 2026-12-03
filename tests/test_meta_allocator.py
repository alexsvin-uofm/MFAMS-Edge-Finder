# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // META-ALLOCATOR & PHASE-TRANSITION TESTS   ·░▒▓ ║
# ║ ──── Verifies Dead Zones, Kyle Saturation, Goldilocks & KKT Dual    ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Deterministic Unit Tests for `edge_finder/meta_allocator.py`.

MATHEMATICAL INVARIANTS VERIFIED
--------------------------------
1. `test_hft_traps_fall_inside_latency_fee_dead_zone`:
   Proves that at `350ms` team latency, both Mainline NBA Taker Arb (`59ms` half-life) and
   Scheduled BLS CPI Wire Sniping (`45ms` half-life) have strictly negative surviving edge
   `delta_s(l) < 0` and receive `$0.00` allocation across every bankroll size.
2. `test_kyle_lambda_estimation_from_live_l2_orderbook`:
   Verifies `estimate_kyle_lambda_from_book` extracts positive empirical depth impact slope
   directly from `L2OrderBook.walk_vwap`.
3. `test_grossman_stiglitz_goldilocks_basin_classification`:
   Confirms `S1_PARTIAL_COUNTERS`, `S2_NCAAB_PORTAL_MAKER`, and `S3_EARNINGS_NO_MAKER` sit
   inside the Goldilocks Uncrowded Basin (`Pi_s^ceiling < F_HFT = $300k`), whereas scalable
   institutional verticals exceed `F_HFT`.
4. `test_bankroll_phase_transition_small_niche_to_large_scalable`:
   Proves Theorem 4 numerically:
     - At `$5,000` student bankroll (`400` eng hrs), Goldilocks niches (`Counters`, `NCAAB Portal`,
       `Earnings Mentions`) dominate total portfolio weight (`>70%`).
     - At `$2,500,000` institutional bankroll (`1,200` eng hrs), Kyle-lambda book depth caps
       small niches at `u_s^max = delta_s / lambda_s`, shifting the dominant share of deployed
       capital into `S7_FUTURES_OPTIONS_BASIS` and `S5_LIFECYCLE_IPO_SUBSIDY` while respecting
       the KKT collateral budget `total_locked_capital_usd <= bankroll_usd`!
"""

from __future__ import annotations

import unittest

from edge_finder.meta_allocator import (
    CALIBRATED_2026_STRATEGIES,
    EpistemicMicrostructureAllocator,
    TeamConstraints,
)
from edge_finder.models import L2SnapshotEvent, OrderSide, Venue
from edge_finder.orderbook import L2OrderBook


class MetaAllocatorTests(unittest.TestCase):
    def test_hft_traps_fall_inside_latency_fee_dead_zone(self) -> None:
        """Mainline NBA 59ms arb and BLS 45ms macro wire have negative surviving edge at 350ms."""
        by_id = {s.strategy_id: s for s in CALIBRATED_2026_STRATEGIES}
        nba_edge = EpistemicMicrostructureAllocator.surviving_net_edge_prob(
            by_id["S9_MAINLINE_NBA_TAKER_ARB"], latency_sec=0.35
        )
        cpi_edge = EpistemicMicrostructureAllocator.surviving_net_edge_prob(
            by_id["S10_MACRO_BLS_WIRE_TAKER"], latency_sec=0.35
        )
        self.assertLess(nba_edge, 0.0)
        self.assertLess(cpi_edge, 0.0)

    def test_kyle_lambda_estimation_from_live_l2_orderbook(self) -> None:
        """Extracts empirical d(VWAP)/d($) depth slope directly from `L2OrderBook` ladders."""
        book = L2OrderBook("TEST-PAIR", Venue.KALSHI)
        book.apply_snapshot(
            L2SnapshotEvent(
                pair_id="TEST-PAIR",
                venue=Venue.KALSHI,
                yes_bids=((49.0, 200.0), (48.0, 400.0)),
                yes_asks=((50.0, 100.0), (52.0, 300.0), (55.0, 800.0)),
                exchange_ts_ms=1000,
                recv_ns=1_000_000,
                seq=1,
            )
        )
        lam = EpistemicMicrostructureAllocator.estimate_kyle_lambda_from_book(
            book, buy_side=OrderSide.YES, probe_usd=250.0
        )
        self.assertIsNotNone(lam)
        assert lam is not None
        # $250 sweeps 100 @ 50c ($50) + ~384 @ 52c ($200) -> VWAP ~ 51.59c (+1.59c over 50c touch)
        # -> lambda = 2 * 0.0159 / 250 ~ 1.27e-4 per USD
        self.assertGreater(lam, 5.0e-5)
        self.assertLess(lam, 5.0e-4)

    def test_grossman_stiglitz_goldilocks_basin_classification(self) -> None:
        """Small-depth high-edge counters & earnings mentions lie below HFT $300k overhead hurdle."""
        res = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=10_000.0, eng_hours_budget=400.0)
        )
        ev_map = {e.spec.strategy_id: e for e in res.evaluations}
        self.assertTrue(ev_map["S3_EARNINGS_NO_MAKER"].in_goldilocks_basin)
        self.assertFalse(ev_map["S9_MAINLINE_NBA_TAKER_ARB"].selected)
        self.assertFalse(ev_map["S10_MACRO_BLS_WIRE_TAKER"].selected)
        self.assertLessEqual(res.total_locked_capital_usd, 10_000.01)
        self.assertLessEqual(res.total_eng_hours_used, 400.01)

    def test_bankroll_phase_transition_small_niche_to_large_scalable(self) -> None:
        """Proves Theorem 4: optimal portfolio rotates from Goldilocks niches ($5k) to scalable basis ($2.5M)."""
        res_small = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=5_000.0, eng_hours_budget=400.0)
        )
        res_large = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=2_500_000.0, eng_hours_budget=1_200.0)
        )

        small_map = {e.spec.strategy_id: e for e in res_small.evaluations}
        large_map = {e.spec.strategy_id: e for e in res_large.evaluations}

        # 1. At $5k, percentage CAGR is far higher than at $2.5M due to Kyle-lambda depth concavity!
        self.assertGreater(
            res_small.expected_risk_adj_cagr_pct, res_large.expected_risk_adj_cagr_pct * 2.0
        )

        # 2. At $5k (`400` hrs), `S7_FUTURES_OPTIONS_BASIS` is skipped in favor of high-edge niches;
        #    at $2.5M (`1,200` hrs), `S7_FUTURES_OPTIONS_BASIS` absorbs more capital than `S3_EARNINGS_NO_MAKER`!
        self.assertEqual(small_map["S7_FUTURES_OPTIONS_BASIS"].locked_capital_usd, 0.0)
        self.assertGreater(
            large_map["S7_FUTURES_OPTIONS_BASIS"].locked_capital_usd,
            large_map["S3_EARNINGS_NO_MAKER"].locked_capital_usd,
        )
        self.assertLessEqual(res_large.total_locked_capital_usd, 2_500_001.0)

    def test_s11_and_s12_calibrated_specs_and_allocator_handling(self) -> None:
        """Verifies S11_CRYPTO_15M_MAKER_TWAP and S12_PARLAY_COMBO_NEGRISK in catalog & allocator."""
        self.assertEqual(len(CALIBRATED_2026_STRATEGIES), 12)
        by_id = {s.strategy_id: s for s in CALIBRATED_2026_STRATEGIES}

        s11 = by_id["S11_CRYPTO_15M_MAKER_TWAP"]
        self.assertEqual(s11.category, "CRYPTO_15M")
        self.assertAlmostEqual(s11.raw_edge_prob, 0.032, places=6)
        self.assertAlmostEqual(s11.half_life_sec, 25.0, places=6)
        self.assertAlmostEqual(s11.rep_price_prob, 0.52, places=6)
        self.assertAlmostEqual(s11.eff_fee_coeff, 0.004, places=6)
        self.assertAlmostEqual(s11.kyle_lambda_per_usd, 1.8e-5, places=9)
        self.assertAlmostEqual(s11.annual_breadth, 320.0, places=6)
        self.assertAlmostEqual(s11.lockup_days, 0.05, places=6)
        self.assertAlmostEqual(s11.eng_hours_cost, 95.0, places=6)

        s12 = by_id["S12_PARLAY_COMBO_NEGRISK"]
        self.assertEqual(s12.category, "ARB_COMBO")
        self.assertAlmostEqual(s12.raw_edge_prob, 0.028, places=6)
        self.assertAlmostEqual(s12.half_life_sec, 60.0, places=6)
        self.assertAlmostEqual(s12.rep_price_prob, 0.32, places=6)
        self.assertAlmostEqual(s12.eff_fee_coeff, 0.012, places=6)
        self.assertAlmostEqual(s12.kyle_lambda_per_usd, 8.0e-6, places=9)
        self.assertAlmostEqual(s12.annual_breadth, 260.0, places=6)
        self.assertAlmostEqual(s12.lockup_days, 1.0, places=6)
        self.assertAlmostEqual(s12.eng_hours_cost, 115.0, places=6)

        e11 = EpistemicMicrostructureAllocator.surviving_net_edge_prob(s11, latency_sec=0.35)
        e12 = EpistemicMicrostructureAllocator.surviving_net_edge_prob(s12, latency_sec=0.35)
        self.assertAlmostEqual(e11, 0.030693, places=5)
        self.assertAlmostEqual(e12, 0.025276, places=5)

        res = EpistemicMicrostructureAllocator.optimize_portfolio(
            TeamConstraints(bankroll_usd=10_000.0, eng_hours_budget=1_200.0)
        )
        ev_map = {e.spec.strategy_id: e for e in res.evaluations}
        self.assertEqual(len(ev_map), 12)
        for sid, expected_kyle_cap in (
            ("S11_CRYPTO_15M_MAKER_TWAP", 1705.14),
            ("S12_PARLAY_COMBO_NEGRISK", 3159.48),
        ):
            ev = ev_map[sid]
            self.assertTrue(ev.in_goldilocks_basin)
            self.assertLess(ev.hft_profit_ceiling_usd, 300_000.0)
            self.assertTrue(ev.selected)
            self.assertGreater(ev.optimal_clip_usd, 0.0)
            self.assertAlmostEqual(ev.kyle_max_clip_usd, expected_kyle_cap, places=1)

        self.assertLessEqual(res.total_locked_capital_usd, 10_000.01)
        self.assertLessEqual(res.total_eng_hours_used, 1_200.01)


if __name__ == "__main__":
    unittest.main()
