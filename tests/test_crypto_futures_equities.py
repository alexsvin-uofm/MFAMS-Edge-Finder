# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // LAYER 11 CROSS-ASSET QUANT ENGINE TESTS   ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit tests verifying `edge_finder/crypto_futures_equities.py`:
  1. Barndorff-Nielsen & Shephard Bipower Variation separating jumps from continuous vol.
  2. `Btc15mExactKernelPricer`: Minute 0-6 coin-flip guard, Minute 10-14 lead-persistence
     signal, final-60s TWAP variance collapse, and Kim & Hansen (2026) quarter-hour burst.
  3. `FuturesOfiAndBasisEngine`: Multi-level exponentially weighted OFI & cash-and-carry basis.
  4. `EquityEarningsVrpAndPeadEngine`: Wing-capped Iron Butterfly VRP & PEAD scoring.
  5. `CrossAssetVelocityRanker`: Capital phase transitions from `$2,500` -> `$10,000` -> `$250,000`.
"""

from __future__ import annotations

import math
import unittest

from edge_finder.crypto_futures_equities import (
    AssetPlaybookSpec,
    Btc15mExactKernelPricer,
    Btc15mPricingResult,
    CrossAssetVelocityRanker,
    EquityEarningsVrpAndPeadEngine,
    FuturesOfiAndBasisEngine,
)


class CryptoFuturesEquitiesTests(unittest.TestCase):
    def test_bipower_jump_separation_and_quarter_hour_effect(self) -> None:
        # Smooth path with ONE violent jump in the middle: RBV must isolate much lower continuous vol than RV!
        prices = [95_000.0, 95_010.0, 95_005.0, 95_012.0, 95_650.0, 95_655.0, 95_648.0, 95_654.0]
        decomp = Btc15mExactKernelPricer.decompose_bipower_and_jump_vol(prices, sample_interval_sec=10.0)
        self.assertLess(decomp.bipower_cont_var_per_sec, 0.25 * decomp.realized_var_per_sec)
        self.assertGreater(decomp.jump_share_ratio, 0.75)

        # Quarter-hour boundary (:00, :15, :30, :45) has strictly higher vol multiplier than mid-window (:07.5)
        m_boundary = Btc15mExactKernelPricer.quarter_hour_clock_vol_multiplier(15.0)
        m_mid = Btc15mExactKernelPricer.quarter_hour_clock_vol_multiplier(7.5)
        self.assertGreater(m_boundary, 1.30)
        self.assertAlmostEqual(m_mid, 1.0, places=3)

    def test_btc_15m_coinflip_trap_vs_minute_12_lead_and_final_60s_twap(self) -> None:
        # 1. Minute 1 (840s left), near strike -> blocked as coin-flip fee trap!
        early = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=95_002.0,
            spot_ask=95_006.0,
            spot_bid_size=4.0,
            spot_ask_size=4.0,
            strike_usd=95_000.0,
            seconds_remaining=840.0,
            cont_sigma_per_sqrt_sec=0.00012,
            kalshi_yes_ask_cents=51.0,
            kalshi_no_ask_cents=51.0,
        )
        self.assertEqual(early.regime_verdict, "SKIP_EARLY_COINFLIP_FEE_TRAP")

        # 2. Minute 12.5 (150s left), +18 bps lead with bullish perp OBI & stale 72c Kalshi ask -> IOC!
        late_lead = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=95_170.0,
            spot_ask=95_174.0,
            spot_bid_size=8.0,
            spot_ask_size=1.5,
            strike_usd=95_000.0,
            seconds_remaining=150.0,
            cont_sigma_per_sqrt_sec=0.00010,
            kalshi_yes_ask_cents=72.0,
            kalshi_no_ask_cents=30.0,
            perp_mid=95_185.0,
            perp_obi_signed=0.70,
        )
        self.assertGreater(late_lead.win_prob_yes, 0.85)
        self.assertGreater(late_lead.net_taker_edge_yes_cents, 10.0)
        self.assertEqual(late_lead.regime_verdict, "EXECUTE_LEAD_PERSISTENCE_IOC")

        # 3. Final 15 seconds (45 BRTI prints already locked at 95,120 vs 95,000 strike) -> near-100% lock-in!
        locked = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=94_960.0,  # Sudden perp liquidation wick below 95k!
            spot_ask=94_965.0,
            spot_bid_size=2.0,
            spot_ask_size=2.0,
            strike_usd=95_000.0,
            seconds_remaining=15.0,
            cont_sigma_per_sqrt_sec=0.00015,
            kalshi_yes_ask_cents=55.0,  # Panicked retail selling YES down to 55c!
            kalshi_no_ask_cents=47.0,
            locked_twap_prints=[95_120.0] * 45,
        )
        self.assertGreater(locked.win_prob_yes, 0.99)
        self.assertEqual(locked.regime_verdict, "SNIPE_FINAL_60S_TWAP_LOCKIN")

    def test_futures_multi_level_ofi_and_basis_carry(self) -> None:
        prev_b = [(5900.0, 40.0), (5899.75, 60.0)]
        prev_a = [(5900.25, 45.0), (5900.50, 65.0)]
        # Aggressive bid step-up + ask depletion -> strongly positive OFI
        curr_b = [(5900.25, 85.0), (5900.0, 70.0)]
        curr_a = [(5900.50, 25.0), (5900.75, 50.0)]
        ofi = FuturesOfiAndBasisEngine.multi_level_ofi(prev_b, prev_a, curr_b, curr_a)
        self.assertGreater(ofi, 0.50)

        carry = FuturesOfiAndBasisEngine.evaluate_cash_and_carry_basis(
            spot_price=95_000.0,
            futures_price=96_900.0,  # +2.0% over 30 days (~24.3% gross APY)
            days_to_expiry=30.0,
            risk_free_rate_annual=0.045,
        )
        self.assertTrue(carry.actionable_carry)
        self.assertGreater(carry.net_annualized_yield_Over_rf_pct, 10.0)

    def test_equity_earnings_iron_fly_and_cross_asset_ranker_transitions(self) -> None:
        fly = EquityEarningsVrpAndPeadEngine.evaluate_earnings_iron_fly(
            spot_price=100.0,
            atm_straddle_credit_usd=8.80,       # 8.8% implied move
            wing_width_pct=12.0,                # Capped at $12 move
            wing_strangle_debit_usd=1.90,       # Net credit ~$6.82, max loss ~$5.18
            historical_abs_moves_pct=[3.8, 4.5, 5.1, 3.2, 6.0, 4.1, 4.9, 5.4],
        )
        self.assertEqual(fly.verdict, "TRADE_DEFINED_RISK_IRON_FLY")
        self.assertGreater(fly.expected_return_on_risk_pct, 15.0)

        pead_bps = EquityEarningsVrpAndPeadEngine.score_pead_continuation_bps(
            sue_z_score=2.8,
            opening_gap_pct=3.0,
            transcript_guidance_score=1.5,
            analyst_coverage_count=3,
        )
        self.assertGreater(pead_bps, 150.0)

        # At $2,500 bankroll: Kalshi Niche Pods & 15m BTC lead; HFT co-lo trap is ALWAYS last/rejected!
        r_small = CrossAssetVelocityRanker.rank_for_bankroll(2_500.0)
        self.assertEqual(r_small[0].spec.code, "KALSHI_NICHE_PODS_S1_S4")
        self.assertEqual(r_small[1].spec.code, "BTC_15M_LEAD_AND_TWAP_BRIDGE")
        self.assertFalse(r_small[-1].eligible_at_bankroll)

        # At $250,000 bankroll: Niche pods saturate at $28k ceiling so Equity VRP & Futures scale up!
        r_large = CrossAssetVelocityRanker.rank_for_bankroll(250_000.0)
        eligible_codes = [x.spec.code for x in r_large if x.eligible_at_bankroll]
        self.assertIn("EQUITY_EARNINGS_IRON_FLY_PEAD", eligible_codes)
        self.assertIn("CME_MICRO_FUTURES_QH_OFI_BASIS", eligible_codes)
        self.assertNotIn("COLO_0MS_MACRO_AND_NBA_TAKER", eligible_codes)

    def test_bucket_ticks_1hz_dedup_unsorted_and_max_seconds(self) -> None:
        self.assertEqual(Btc15mExactKernelPricer.bucket_ticks_1hz([]), [])
        self.assertEqual(
            Btc15mExactKernelPricer.bucket_ticks_1hz([(1_000_000_000, 95_000.0)], max_seconds=0),
            [],
        )

        # 30 10Hz ticks across 3 seconds -> 3 chronological 1Hz buckets retaining each second's final print
        ticks_10hz = [
            ((1_000 + i // 10) * 1_000_000_000 + (i % 10) * 100_000_000, 95_000.0 + float(i))
            for i in range(30)
        ]
        self.assertEqual(
            Btc15mExactKernelPricer.bucket_ticks_1hz(ticks_10hz),
            [95_009.0, 95_019.0, 95_029.0],
        )

        # Unsorted ticks retain the print with the largest ts_ns inside each integer-second bucket
        unsorted = [
            (2_200_000_000, 95_200.0),
            (1_900_000_000, 95_190.0),
            (1_100_000_000, 95_110.0),
            (2_800_000_000, 95_280.0),
            (2_100_000_000, 95_210.0),
        ]
        self.assertEqual(
            Btc15mExactKernelPricer.bucket_ticks_1hz(unsorted),
            [95_190.0, 95_280.0],
        )

        # 80s of 10Hz ticks (800 prints) truncated to trailing max_seconds=60 and max_seconds=5
        long_ticks = [
            ((2_000 + sec) * 1_000_000_000 + sub * 100_000_000, 95_000.0 + sec * 10.0 + sub)
            for sec in range(80)
            for sub in range(10)
        ]
        b60 = Btc15mExactKernelPricer.bucket_ticks_1hz(long_ticks, max_seconds=60)
        self.assertEqual(len(b60), 60)
        self.assertEqual(b60[0], 95_209.0)
        self.assertEqual(b60[-1], 95_799.0)
        b5 = Btc15mExactKernelPricer.bucket_ticks_1hz(long_ticks, max_seconds=5)
        self.assertEqual(len(b5), 5)
        self.assertEqual(b5[0], 95_759.0)

    def test_price_15m_binary_polymarket_venue_and_compare_kalshi_vs_polymarket_15m(self) -> None:
        common_kwargs = dict(
            spot_bid=95_015.0,
            spot_ask=95_019.0,
            spot_bid_size=4.5,
            spot_ask_size=3.5,
            strike_usd=95_000.0,
            seconds_remaining=420.0,
            cont_sigma_per_sqrt_sec=0.00012,
            kalshi_yes_ask_cents=51.0,
            kalshi_no_ask_cents=51.0,
        )
        k_res = Btc15mExactKernelPricer.price_15m_binary(
            **common_kwargs, venue="kalshi", adverse_selection_bps=0.0
        )
        p_res = Btc15mExactKernelPricer.price_15m_binary(
            **common_kwargs,
            venue="polymarket",
            poly_fee_rate=0.05,
            poly_maker_rebate_bps=8.0,
            adverse_selection_bps=0.0,
        )
        p_as = Btc15mExactKernelPricer.price_15m_binary(
            **common_kwargs,
            venue="polymarket",
            poly_fee_rate=0.05,
            poly_maker_rebate_bps=8.0,
            adverse_selection_bps=85.0,
        )

        self.assertEqual(p_res.win_prob_yes, k_res.win_prob_yes)
        # Taker fee gap at 51c: (0.07 - 0.05) * 0.51 * 0.49 * 100 = 0.4998c
        self.assertAlmostEqual(
            p_res.net_taker_edge_yes_cents - k_res.net_taker_edge_yes_cents, 0.50, places=2
        )
        # Maker fee + rebate gap at 51c: 0.0175 * 0.51 * 0.49 * 100 + 0.08 = 0.5173c
        self.assertAlmostEqual(
            p_res.net_maker_edge_yes_cents - k_res.net_maker_edge_yes_cents, 0.5173, places=2
        )
        # Adverse selection drag of 85 bps = 0.85c
        self.assertAlmostEqual(
            p_res.net_taker_edge_yes_cents - p_as.net_taker_edge_yes_cents, 0.85, places=3
        )

        comp = Btc15mExactKernelPricer.compare_kalshi_vs_polymarket_15m()
        self.assertEqual(
            set(comp.keys()),
            {
                "kalshi_naive_taker",
                "polymarket_naive_taker",
                "kalshi_maker_twap",
                "polymarket_maker_rebate",
                "verdict",
            },
        )
        self.assertAlmostEqual(comp["kalshi_naive_taker"]["fee_at_50c_cents"], 1.75, places=4)
        self.assertAlmostEqual(comp["polymarket_naive_taker"]["fee_at_50c_cents"], 1.25, places=4)
        self.assertAlmostEqual(comp["kalshi_maker_twap"]["fee_at_50c_cents"], 0.4375, places=4)
        self.assertAlmostEqual(comp["polymarket_maker_rebate"]["fee_at_50c_cents"], 0.0, places=4)
        self.assertLess(comp["kalshi_naive_taker"]["net_edge_cents"], 0.0)
        self.assertLess(comp["polymarket_naive_taker"]["net_edge_cents"], 0.0)
        self.assertGreater(
            comp["polymarket_naive_taker"]["net_edge_cents"],
            comp["kalshi_naive_taker"]["net_edge_cents"],
        )
        self.assertGreater(comp["polymarket_maker_rebate"]["net_edge_cents"], 0.0)
        self.assertGreater(comp["kalshi_maker_twap"]["net_edge_cents"], 10.0)
        self.assertIsInstance(comp["kalshi_maker_twap"]["result"], Btc15mPricingResult)

    def test_cross_asset_ranker_quadratic_variance_scaling_expm1_and_rf_field(self) -> None:
        carry = FuturesOfiAndBasisEngine.evaluate_cash_and_carry_basis(
            spot_price=95_000.0,
            futures_price=96_900.0,
            days_to_expiry=30.0,
            risk_free_rate_annual=0.045,
        )
        self.assertEqual(carry.net_annualized_yield_over_rf_pct, carry.net_annualized_yield_Over_rf_pct)
        self.assertGreater(carry.net_annualized_yield_over_rf_pct, 10.0)

        pb = AssetPlaybookSpec(
            code="TEST_CAP_SCALE",
            asset_class="PREDICTION_MARKETS",
            title="Test Quadratic Scaling",
            min_capital_usd=500.0,
            capacity_ceiling_usd=20_000.0,
            net_edge_per_turn_pct=5.0,
            win_std_per_turn_pct=40.0,
            turns_per_year=100.0,
            hft_competition_intensity="LOW_UNCROWDED",
        )

        # Bankroll $100,000 -> deployable=$20,000, alpha=0.20, quadratic alpha^2 variance + expm1 CAGR = 7.91%
        v_100k = CrossAssetVelocityRanker.rank_for_bankroll(100_000.0, playbooks=[pb])[0]
        self.assertEqual(v_100k.deployable_capital_usd, 20_000.0)
        self.assertAlmostEqual(v_100k.expected_annual_dollar_pnl, 7_812.5, places=2)
        expected_cagr_100k = round(math.expm1(0.076171875) * 100.0, 2)
        self.assertAlmostEqual(v_100k.risk_adj_annual_cagr_pct, expected_cagr_100k, places=2)
        self.assertAlmostEqual(v_100k.risk_adj_annual_cagr_pct, 7.91, places=2)

        # Bankroll $10,000 -> deployable=$6,500, alpha=0.65, expm1 CAGR = 26.27% (> continuous 23.33%)
        v_10k = CrossAssetVelocityRanker.rank_for_bankroll(10_000.0, playbooks=[pb])[0]
        self.assertEqual(v_10k.deployable_capital_usd, 6_500.0)
        self.assertAlmostEqual(v_10k.risk_adj_annual_cagr_pct, 26.27, places=2)


if __name__ == "__main__":
    unittest.main()
