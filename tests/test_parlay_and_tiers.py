# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // PARLAY COPULA, 15M FEES & BANKROLL TIERS  ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit tests verifying:
  1. `FeeEngine` Polymarket 15m/5m dynamic fees (`0.05` taker, `0.0` maker), maker
     rebate helpers (`poly_maker_rebate_bps` / `poly_maker_rebate_usd`), and Kalshi
     Combo maker fees (`0.035 * M * C * P * (1 - P)` minus CLIFF rebate).
  2. `ParlayLeg`, `ParlayPricingResult`, and `ParlayCorrelationPricer`:
     Fréchet-Hoeffding bounds, bivariate Gaussian copula quadrature, Student-t tail
     dependence vs Gaussian at extremes, 3-leg PSD/Cholesky validation, Moshrefi
     cross-game overpricing haircut, and additive Maker vs Taker edge decomposition.
  3. `BankrollTierComparisonEngine` and `recommend_starting_strategy`:
     All 3 default tiers (`$2.5k`, `$15k`, `$100k`), `$25k` FINRA PDT gate, sub-`$750`
     floor behavior without equity VRP fallback, `KALSHI_NICHE_MAKER` #1 at `$2.5k`/`$15k`,
     additive edge decomposition identity, and `mdd_99_pct >= mdd_95_pct` monotonicity.
"""

from __future__ import annotations

import math
import unittest

from edge_finder import (
    BankrollTierComparisonEngine,
    BankrollTierSpec,
    ParlayCorrelationPricer,
    ParlayLeg,
    ParlayPricingResult,
    StrategyEdgeDecomposition,
)
from edge_finder.crypto_futures_equities import DEFAULT_BANKROLL_TIERS
from edge_finder.models import (
    FeeEngine,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    Venue,
)


class ParlayAndTiersTests(unittest.TestCase):
    def test_fee_engine_polymarket_15m_rebates_and_kalshi_combo_maker(self) -> None:
        # 1. Polymarket 15m/5m category fee rate resolution
        self.assertAlmostEqual(FeeEngine.resolve_poly_fee_rate("CRYPTO_15M"), 0.05, places=6)
        self.assertAlmostEqual(FeeEngine.resolve_poly_fee_rate("CRYPTO_5M"), 0.05, places=6)
        self.assertAlmostEqual(FeeEngine.resolve_poly_fee_rate("CRYPTO"), 0.01, places=6)
        self.assertAlmostEqual(FeeEngine.resolve_poly_fee_rate("NCAAB"), 0.03, places=6)
        self.assertAlmostEqual(
            FeeEngine.resolve_poly_fee_rate("CRYPTO_15M", explicit_rate=0.02), 0.02, places=6
        )

        # 2. Polymarket 15m taker (0.05 * C * P * (1 - P)) vs maker ($0.00)
        self.assertAlmostEqual(
            FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 100, category="CRYPTO_15M"),
            1.25,
            places=6,
        )
        self.assertAlmostEqual(
            FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 100, category="CRYPTO_5M"),
            1.25,
            places=6,
        )
        self.assertAlmostEqual(
            FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 100, category="CRYPTO"),
            0.25,
            places=6,
        )

        # Legacy 0.03 default on a CRYPTO_15M pair still resolves to 0.05
        pair_15m = MatchedPair(
            pair_id="BTC-15M-FEE",
            title="BTC > 95k 15m",
            category="CRYPTO_15M",
            kalshi_ticker="KXBTC15M-95K",
            poly_condition_id="0x15m",
            poly_yes_token_id="1",
            poly_no_token_id="2",
            poly_fee_rate=0.03,
            kalshi_multiplier=1.0,
        )
        self.assertAlmostEqual(
            FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 100, pair=pair_15m),
            1.25,
            places=6,
        )

        inst_15m = MarketInstrument(
            market_id="BTC-15M-INST",
            kalshi_ticker="KXBTC15M-INST",
            title="BTC 15m",
            category="CRYPTO_15M",
        )
        adapted_pair = inst_15m.as_matched_pair()
        self.assertAlmostEqual(adapted_pair.poly_fee_rate, 0.05, places=6)
        self.assertAlmostEqual(
            FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 100, pair=adapted_pair),
            1.25,
            places=6,
        )

        self.assertEqual(FeeEngine.maker_fee_usd(Venue.POLY_GLOBAL, 50.0, 100), 0.0)
        self.assertEqual(FeeEngine.maker_fee_usd(Venue.POLY_US, 50.0, 100), 0.0)

        # 3. Polymarket maker rebate helpers
        self.assertAlmostEqual(
            FeeEngine.poly_maker_rebate_bps(category="CRYPTO_15M", price_cents=50.0, rebate_share=0.20),
            25.0,
            places=4,
        )
        self.assertAlmostEqual(
            FeeEngine.poly_maker_rebate_bps(category="CRYPTO_15M", price_cents=80.0, rebate_share=0.20),
            16.0,
            places=4,
        )
        self.assertAlmostEqual(
            FeeEngine.poly_maker_rebate_bps(configured_rebate_bps=8.0),
            8.0,
            places=4,
        )
        self.assertAlmostEqual(FeeEngine.poly_maker_rebate_usd(50.0, 100, rebate_bps=25.0), 0.25, places=6)
        self.assertAlmostEqual(FeeEngine.poly_maker_rebate_usd(50.0, 100, rebate_bps=8.0), 0.08, places=6)

        # 4. Kalshi Combo Maker fee: 0.035 * M * C * P * (1 - P) minus CLIFF rebate, centicent ceil
        taker_100 = FeeEngine.taker_fee_usd(Venue.KALSHI, 50.0, 100)
        combo_no_rebate = FeeEngine.kalshi_combo_maker_fee_usd(100, 0.50, cliff_rebate_share=0.0)
        self.assertAlmostEqual(taker_100, 1.75, places=4)
        self.assertAlmostEqual(combo_no_rebate, 0.875, places=4)
        self.assertAlmostEqual(combo_no_rebate, 0.5 * taker_100, places=4)

        # Default 25% CLIFF rebate with centicent ceiling
        self.assertAlmostEqual(
            FeeEngine.kalshi_combo_maker_fee_usd(100, 0.50, cliff_rebate_share=0.25),
            0.6563,
            places=4,
        )
        self.assertAlmostEqual(
            FeeEngine.kalshi_combo_maker_fee_usd(100, 50.0, cliff_rebate_share=0.25),
            0.6563,
            places=4,
        )
        self.assertAlmostEqual(
            FeeEngine.kalshi_combo_maker_fee_usd(1, 0.50, cliff_rebate_share=0.25),
            0.0066,
            places=4,
        )
        self.assertAlmostEqual(
            FeeEngine.kalshi_combo_maker_fee_usd(100, 0.25, cliff_rebate_share=0.25),
            0.4922,
            places=4,
        )
        self.assertEqual(FeeEngine.kalshi_combo_maker_fee_usd(100, 0.50, cliff_rebate_share=1.0), 0.0)

    def test_frechet_bounds_and_bivariate_gaussian_copula(self) -> None:
        # Fréchet-Hoeffding bounds
        self.assertEqual(ParlayCorrelationPricer.frechet_hoeffding_bounds([0.6, 0.7]), (0.3, 0.6))
        self.assertEqual(ParlayCorrelationPricer.frechet_hoeffding_bounds([0.3, 0.4]), (0.0, 0.3))
        self.assertEqual(ParlayCorrelationPricer.frechet_hoeffding_bounds([0.7, 0.8, 0.9]), (0.4, 0.7))
        with self.assertRaises(ValueError):
            ParlayCorrelationPricer.frechet_hoeffding_bounds([])

        # Exact orthant identities at (0.5, 0.5): 0.25 + asin(rho) / (2 * pi)
        self.assertAlmostEqual(
            ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.5, 0.5, 0.0), 0.25, places=6
        )
        self.assertAlmostEqual(
            ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.5, 0.5, 0.5),
            0.25 + math.asin(0.5) / (2.0 * math.pi),
            places=6,
        )
        self.assertAlmostEqual(
            ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.5, 0.5, -0.5),
            1.0 / 6.0,
            places=6,
        )
        self.assertAlmostEqual(
            ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.5, 0.5, 1.0), 0.5, places=6
        )
        self.assertAlmostEqual(
            ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.5, 0.5, -1.0), 0.0, places=6
        )

        # Directional monotonicity at (0.6, 0.5)
        p_pos = ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.6, 0.5, 0.6)
        p_zero = ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.6, 0.5, 0.0)
        p_neg = ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.6, 0.5, -0.6)
        self.assertAlmostEqual(p_zero, 0.30, places=6)
        self.assertGreater(p_pos, p_zero)
        self.assertLessEqual(p_pos, 0.50)
        self.assertGreaterEqual(p_neg, 0.10)
        self.assertLess(p_neg, p_zero)

        # High-|rho| tail-interval quadrature branch (|rho| > 0.925)
        p_hi_pos = ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.4, 0.6, 0.96)
        p_mod_pos = ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.4, 0.6, 0.80)
        self.assertGreater(p_hi_pos, p_mod_pos)
        self.assertLessEqual(p_hi_pos, 0.4)

        p_hi_neg = ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.4, 0.6, -0.96)
        p_mod_neg = ParlayCorrelationPricer.bivariate_gaussian_copula_prob(0.4, 0.6, -0.80)
        self.assertGreaterEqual(p_hi_neg, 0.0)
        self.assertLess(p_hi_neg, p_mod_neg)

    def test_student_t_tail_dependence_and_3leg_psd_cholesky(self) -> None:
        # 1. Student-t copula exhibits positive tail dependence vs Gaussian at extremes
        g_lo, t_lo = ParlayCorrelationPricer.multi_leg_copula_prob(
            [0.05, 0.05], [[1.0, 0.5], [0.5, 1.0]], df_t=3.0, samples=20000, seed=42
        )
        self.assertGreater(t_lo, g_lo + 0.002)
        self.assertLessEqual(t_lo, 0.05)

        g_hi, t_hi = ParlayCorrelationPricer.multi_leg_copula_prob(
            [0.95, 0.95], [[1.0, 0.5], [0.5, 1.0]], df_t=3.0, samples=20000, seed=42
        )
        self.assertGreaterEqual(g_hi, 0.90)
        self.assertGreater(t_hi, g_hi + 0.002)
        self.assertLessEqual(t_hi, 0.95)

        # Even at rho=0, Student-t tail dependence via shared chi-square scale > Gaussian independence
        g_indep, t_indep = ParlayCorrelationPricer.multi_leg_copula_prob(
            [0.05, 0.05], [[1.0, 0.0], [0.0, 1.0]], df_t=3.0, samples=20000, seed=42
        )
        self.assertAlmostEqual(g_indep, 0.0025, places=6)
        self.assertGreater(t_indep, g_indep + 0.002)

        # df_t=None disables Student-t and returns identical (gauss, gauss)
        g2_none, t2_none = ParlayCorrelationPricer.multi_leg_copula_prob(
            [0.55, 0.55], [[1.0, 0.5], [0.5, 1.0]], df_t=None
        )
        self.assertEqual(g2_none, t2_none)

        # 2. 3-leg PSD & Cholesky validation
        g3, t3 = ParlayCorrelationPricer.multi_leg_copula_prob(
            [0.5, 0.5, 0.5],
            [[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]],
            df_t=5.0,
            samples=10000,
            seed=42,
        )
        self.assertGreater(g3, 0.125)
        self.assertLessEqual(g3, 0.5)
        self.assertGreaterEqual(t3, 0.0)
        self.assertLessEqual(t3, 0.5)

        # Borderline valid 3-leg equicorrelated matrix at r=-0.45 (1 + 2*(-0.45) = 0.10 > 0)
        g3_floor, t3_floor = ParlayCorrelationPricer.multi_leg_copula_prob(
            [0.5, 0.5, 0.5],
            [[1.0, -0.45, -0.45], [-0.45, 1.0, -0.45], [-0.45, -0.45, 1.0]],
            df_t=5.0,
            samples=8000,
            seed=42,
        )
        self.assertGreaterEqual(g3_floor, 0.0)
        self.assertLess(g3_floor, 0.125)
        self.assertLessEqual(t3_floor, 0.5)

        # Non-PSD matrices beyond 5e-2 diagonal jitter MUST raise ValueError
        with self.assertRaises(ValueError):
            ParlayCorrelationPricer.multi_leg_copula_prob(
                [0.5, 0.5, 0.5],
                [[1.0, -0.6, -0.6], [-0.6, 1.0, -0.6], [-0.6, -0.6, 1.0]],
            )
        with self.assertRaises(ValueError):
            ParlayCorrelationPricer.multi_leg_copula_prob(
                [0.5, 0.5, 0.5],
                [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]],
            )

        # Dimension mismatch & < 2 legs validation
        with self.assertRaises(ValueError):
            ParlayCorrelationPricer.multi_leg_copula_prob([0.5, 0.5, 0.5], [[1.0, 0.2], [0.2, 1.0]])
        with self.assertRaises(ValueError):
            ParlayCorrelationPricer.multi_leg_copula_prob([0.5], [[1.0]])

    def test_parlay_moshrefi_haircut_and_maker_vs_taker_decomposition(self) -> None:
        # 1. Moshrefi cross-game overpricing haircut
        indep_2_legs = [
            ParlayLeg("Game1", fair_prob=0.55, market_yes_price=0.55, venue=Venue.KALSHI),
            ParlayLeg("Game2", fair_prob=0.55, market_yes_price=0.55, venue=Venue.KALSHI),
        ]
        res_2_indep = ParlayCorrelationPricer.evaluate_parlay(
            indep_2_legs, [[1.0, 0.0], [0.0, 1.0]], exec_mode=LiquidityRole.TAKER, contracts=100
        )
        self.assertIsInstance(res_2_indep, ParlayPricingResult)
        self.assertAlmostEqual(res_2_indep.moshrefi_overpricing_haircut, 0.015, places=6)

        indep_3_legs = indep_2_legs + [
            ParlayLeg("Game3", fair_prob=0.55, market_yes_price=0.55, venue=Venue.KALSHI)
        ]
        res_3_indep = ParlayCorrelationPricer.evaluate_parlay(
            indep_3_legs,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            exec_mode=LiquidityRole.TAKER,
            contracts=100,
        )
        self.assertAlmostEqual(
            res_3_indep.moshrefi_overpricing_haircut, 1.0 - 0.985 ** 2, places=6
        )

        # 2. Correlated Kalshi SGP: Maker (CLIFF rebate) vs Taker edge decomposition
        sgp_legs = [
            ParlayLeg("LegA", fair_prob=0.55, market_yes_price=0.52, venue=Venue.KALSHI, spread_cents=2.0),
            ParlayLeg("LegB", fair_prob=0.55, market_yes_price=0.52, venue=Venue.KALSHI, spread_cents=2.0),
        ]
        corr_sgp = [[1.0, 0.65], [0.65, 1.0]]
        res_maker = ParlayCorrelationPricer.evaluate_parlay(
            sgp_legs,
            corr_sgp,
            exec_mode=LiquidityRole.MAKER,
            contracts=100,
            df_t=5.0,
            cliff_rebate_share=0.25,
        )
        res_taker = ParlayCorrelationPricer.evaluate_parlay(
            sgp_legs,
            corr_sgp,
            exec_mode=LiquidityRole.TAKER,
            contracts=100,
            df_t=5.0,
            cliff_rebate_share=0.25,
        )

        self.assertAlmostEqual(res_maker.moshrefi_overpricing_haircut, 0.0, places=6)
        self.assertAlmostEqual(res_maker.combined_market_price, 0.2704, places=6)
        self.assertAlmostEqual(res_maker.independent_prob, 0.3025, places=6)
        self.assertEqual(res_maker.gross_edge_bps, res_taker.gross_edge_bps)

        # Exact additive edge decomposition identity
        for res in (res_maker, res_taker):
            self.assertAlmostEqual(
                res.net_edge_bps,
                res.gross_edge_bps
                - res.fee_bps
                - res.spread_bps
                - res.slippage_bps
                - res.adverse_selection_bps,
                places=2,
            )

        self.assertAlmostEqual(res_maker.fee_bps, 51.79, places=2)
        self.assertAlmostEqual(res_taker.fee_bps, 138.10, places=2)
        self.assertAlmostEqual(res_maker.spread_bps, 26.25, places=2)
        self.assertAlmostEqual(res_taker.spread_bps, 105.0, places=2)
        self.assertAlmostEqual(res_maker.slippage_bps, 2.4, places=2)
        self.assertAlmostEqual(res_taker.slippage_bps, 16.0, places=2)
        self.assertAlmostEqual(res_maker.adverse_selection_bps, 15.0, places=2)
        self.assertAlmostEqual(res_taker.adverse_selection_bps, 5.0, places=2)
        self.assertGreater(res_maker.net_edge_bps, res_taker.net_edge_bps)
        self.assertGreater(res_maker.net_edge_bps, 0.0)

        # Polymarket Maker parlay pays $0.00 protocol fee
        poly_legs = [
            ParlayLeg("PolyA", fair_prob=0.55, market_yes_price=0.52, venue=Venue.POLY_GLOBAL, spread_cents=2.0),
            ParlayLeg("PolyB", fair_prob=0.55, market_yes_price=0.52, venue=Venue.POLY_GLOBAL, spread_cents=2.0),
        ]
        res_poly_maker = ParlayCorrelationPricer.evaluate_parlay(
            poly_legs, corr_sgp, exec_mode=LiquidityRole.MAKER, contracts=100
        )
        self.assertEqual(res_poly_maker.fee_bps, 0.0)

    def test_bankroll_tier_comparison_pdt_gates_and_mdd_monotonicity(self) -> None:
        self.assertEqual(len(DEFAULT_BANKROLL_TIERS), 3)
        self.assertIsInstance(DEFAULT_BANKROLL_TIERS[0], BankrollTierSpec)

        rows = BankrollTierComparisonEngine.compare_all_tiers()
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(isinstance(r, StrategyEdgeDecomposition) for r in rows))

        by_tier: dict[str, dict[str, StrategyEdgeDecomposition]] = {}
        for r in rows:
            by_tier.setdefault(r.tier_name, {})[r.strategy_id] = r

            # Exact additive edge decomposition identity across all 24 rows
            self.assertAlmostEqual(
                r.net_edge_bps,
                r.gross_edge_bps
                - r.fee_bps
                - r.half_spread_bps
                - r.slippage_bps
                - r.adverse_selection_bps,
                places=2,
            )
            # Drawdown monotonicity: MDD_99 >= MDD_95
            self.assertGreaterEqual(r.mdd_99_pct, r.mdd_95_pct)
            if r.eligible:
                self.assertGreater(r.mdd_99_pct, r.mdd_95_pct)
                self.assertGreater(r.mdd_95_pct, 0.0)
                self.assertGreaterEqual(r.starting_rank, 1)
            else:
                self.assertEqual(r.starting_rank, 0)
                self.assertEqual(r.mdd_95_pct, 0.0)
                self.assertEqual(r.mdd_99_pct, 0.0)

        # Tier 1: Small Retail ($2,500) — PDT & $5k futures blocked; KALSHI_NICHE_MAKER #1
        t_2500 = by_tier["Small Retail ($2,500)"]
        self.assertFalse(t_2500["EQUITY_EARNINGS_VRP_PEAD"].eligible)
        self.assertFalse(t_2500["CME_MICRO_FUTURES_OFI"].eligible)
        self.assertFalse(t_2500["MACRO_MAINLINE_TAKER_VS_SIG"].eligible)
        self.assertLess(t_2500["MACRO_MAINLINE_TAKER_VS_SIG"].net_edge_bps, 0.0)
        self.assertTrue(t_2500["KALSHI_NICHE_MAKER"].eligible)
        self.assertEqual(t_2500["KALSHI_NICHE_MAKER"].starting_rank, 1)
        self.assertAlmostEqual(t_2500["KALSHI_NICHE_MAKER"].net_edge_bps, 478.43, places=2)

        # Tier 2: Mid Pod ($15,000) — Futures unlocked, PDT still blocks equity VRP; KALSHI_NICHE_MAKER #1
        t_15k = by_tier["Mid Pod ($15,000)"]
        self.assertFalse(t_15k["EQUITY_EARNINGS_VRP_PEAD"].eligible)
        self.assertTrue(t_15k["CME_MICRO_FUTURES_OFI"].eligible)
        self.assertTrue(t_15k["CASH_AND_CARRY_BASIS"].eligible)
        self.assertTrue(t_15k["KALSHI_NICHE_MAKER"].eligible)
        self.assertEqual(t_15k["KALSHI_NICHE_MAKER"].starting_rank, 1)
        self.assertAlmostEqual(t_15k["KALSHI_NICHE_MAKER"].net_edge_bps, 470.60, places=2)

        # Tier 3: Larger Liquidity Pool ($100,000) — PDT cleared; Equity VRP overtakes saturated niche
        t_100k = by_tier["Larger Liquidity Pool ($100,000)"]
        self.assertTrue(t_100k["EQUITY_EARNINGS_VRP_PEAD"].eligible)
        self.assertEqual(t_100k["EQUITY_EARNINGS_VRP_PEAD"].starting_rank, 1)
        self.assertTrue(t_100k["KALSHI_NICHE_MAKER"].eligible)
        self.assertGreater(
            t_100k["EQUITY_EARNINGS_VRP_PEAD"].expected_cagr_pct,
            t_100k["KALSHI_NICHE_MAKER"].expected_cagr_pct,
        )

    def test_recommend_starting_strategy_tiers_and_sub_750_floor(self) -> None:
        expected_keys = {
            "bankroll_usd",
            "eligible",
            "pdt_eligible",
            "futures_margin_eligible",
            "recommended_strategy_id",
            "recommended_strategy_name",
            "venue_asset_class",
            "net_edge_bps",
            "expected_monthly_return_pct",
            "expected_cagr_pct",
            "mdd_95_pct",
            "mdd_99_pct",
            "required_pool_usd",
            "sig_exposure",
            "core_saturated",
            "overflow_strategy_id",
            "overflow_strategy_name",
            "rationale",
            "ranked_strategies",
        }

        rec_2500 = BankrollTierComparisonEngine.recommend_starting_strategy(2_500.0)
        self.assertEqual(set(rec_2500.keys()), expected_keys)
        self.assertTrue(rec_2500["eligible"])
        self.assertFalse(rec_2500["pdt_eligible"])
        self.assertFalse(rec_2500["futures_margin_eligible"])
        self.assertEqual(rec_2500["recommended_strategy_id"], "KALSHI_NICHE_MAKER")
        self.assertFalse(rec_2500["core_saturated"])
        self.assertIsNone(rec_2500["overflow_strategy_id"])
        self.assertEqual(len(rec_2500["ranked_strategies"]), 8)

        rec_15k = BankrollTierComparisonEngine.recommend_starting_strategy(15_000.0)
        self.assertTrue(rec_15k["eligible"])
        self.assertFalse(rec_15k["pdt_eligible"])
        self.assertTrue(rec_15k["futures_margin_eligible"])
        self.assertEqual(rec_15k["recommended_strategy_id"], "KALSHI_NICHE_MAKER")
        self.assertEqual(rec_15k["overflow_strategy_id"], "CME_MICRO_FUTURES_OFI")

        # At $50k, 0.65 * 50k = $32.5k > $28k niche ceiling -> core_saturated=True with equity overflow
        rec_50k = BankrollTierComparisonEngine.recommend_starting_strategy(50_000.0)
        self.assertEqual(rec_50k["recommended_strategy_id"], "KALSHI_NICHE_MAKER")
        self.assertTrue(rec_50k["core_saturated"])
        self.assertEqual(rec_50k["overflow_strategy_id"], "EQUITY_EARNINGS_VRP_PEAD")

        rec_100k = BankrollTierComparisonEngine.recommend_starting_strategy(100_000.0)
        self.assertTrue(rec_100k["eligible"])
        self.assertTrue(rec_100k["pdt_eligible"])
        self.assertEqual(rec_100k["recommended_strategy_id"], "EQUITY_EARNINGS_VRP_PEAD")

        # Sub-$750 bankroll ($500) -> eligible=False, recommends building to KALSHI_NICHE_MAKER (not PDT equity VRP!)
        rec_500 = BankrollTierComparisonEngine.recommend_starting_strategy(500.0)
        self.assertFalse(rec_500["eligible"])
        self.assertFalse(rec_500["pdt_eligible"])
        self.assertFalse(rec_500["futures_margin_eligible"])
        self.assertEqual(rec_500["recommended_strategy_id"], "KALSHI_NICHE_MAKER")
        self.assertEqual(rec_500["required_pool_usd"], 750.0)
        self.assertEqual(rec_500["expected_cagr_pct"], 0.0)
        self.assertIn("Below minimum $750 pool", rec_500["rationale"])


if __name__ == "__main__":
    unittest.main()
