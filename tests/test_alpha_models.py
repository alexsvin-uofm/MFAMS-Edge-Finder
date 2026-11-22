# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // QUANTITATIVE ALPHA MODELS TEST SUITE      ·░▒▓ ║
# ║ ──── Verifies Logit MM, Wash Filter, FedWatch, B-L Skew & Kelly     ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Deterministic Unit Tests for `edge_finder/alpha_models.py`.

VERIFIES ALL FOUR QUANTITATIVE ALPHA PILLARS
--------------------------------------------
1. **Logit Avellaneda-Stoikov & Polymarket Liquidity Rewards**:
   Confirms long inventory skews quotes downward, spreads compress automatically near `95c`
   vs. `50c`, dual-bid complete-set merges preserve `bid_yes + bid_no < 100c`, and Polymarket's
   quadratic `S(v, s)` + `3:1` balance rule rewards 1c tightness `4x` per share over 2c.
2. **Polygon V2 `OrderFilled` Deduplication, Columbia Wash Filter & Whale Copy Gate**:
   Confirms exchange-targeted summary logs are stripped (`matchOrders()` 2x bug), Friedkin-Johnsen
   matrix iteration isolates a `A <-> B` Sybil wash ring (`> 0.90`) from an organic whale (`< 0.50`),
   and `should_copy_whale_fill` rejects thin/slipped books while approving deep continuation flow.
3. **CME FedWatch `ZQ`, Breeden-Litzenberger Skew, Power/Shin Devig & NegRisk Bundles**:
   Verifies exact day-weighted `ZQ` FOMC probabilities, positive digital call boost under
   negative equity skew (`d_sigma / dK < 0`), Power & Shin devigging summing to `1.000000`,
   and `NegRiskAdapter` `NO`-bundle conversion arbitrage (plus all-false tail trap blocking).
4. **BartTorvik + Stern Live WP, `EMOS+` Weather, Platt Extremizing & Kelly (1956)**:
   Verifies in-game score lead updating, `EMOS+` `+-0.5°F` continuity integration, quadratic
   taker-fee Kelly dead-zone suppression, Baker-McHale variance shrinkage, and Kelly (1956)
   exact multi-bracket water-filling.
"""

from __future__ import annotations

import unittest

from edge_finder.alpha_models import (
    CrossAssetBasisEngine,
    ForecastAndKellyEngine,
    LogitAvellanedaStoikovMaker,
    OnChainSmartMoneyScorer,
    OrderFilledLogV2,
)


class AlphaModelsTests(unittest.TestCase):
    def test_logit_avellaneda_stoikov_and_polymarket_rewards(self) -> None:
        """Logit-space quotes compress near 95c, skew with inventory, and score 4x tighter rewards."""
        q_even_flat = LogitAvellanedaStoikovMaker.compute_quotes(
            mid_yes_cents=50.0, inventory_yes_contracts=0.0, hours_to_resolution=6.0
        )
        q_even_long = LogitAvellanedaStoikovMaker.compute_quotes(
            mid_yes_cents=50.0, inventory_yes_contracts=120.0, hours_to_resolution=6.0
        )
        q_tail_flat = LogitAvellanedaStoikovMaker.compute_quotes(
            mid_yes_cents=94.0, inventory_yes_contracts=0.0, hours_to_resolution=6.0
        )

        # Long YES inventory must skew reservation price downward to shed risk
        self.assertLess(q_even_long.reservation_yes_cents, q_even_flat.reservation_yes_cents)
        # Boundary compression: spread at 94c must be narrower than spread at 50c!
        self.assertLess(q_tail_flat.spread_cents, q_even_flat.spread_cents)
        # Dual-bid complete-set collateral merge locks positive `100 - (bid_yes + bid_no)`
        self.assertAlmostEqual(
            q_even_flat.complete_set_merge_edge_cents, q_even_flat.spread_cents, places=2
        )

        # Polymarket quadratic reward: 100 shares @ 1c on v=3c scores (2/3)^2*100 = 44.44,
        # whereas 100 shares @ 2c scores (1/3)^2*100 = 11.11 (exact 4:1 ratio!)
        s_tight = LogitAvellanedaStoikovMaker.polymarket_liquidity_reward_score(
            1.0, 100.0, 1.0, 100.0, max_qualifying_spread_cents=3.0
        )
        s_wide = LogitAvellanedaStoikovMaker.polymarket_liquidity_reward_score(
            2.0, 100.0, 2.0, 100.0, max_qualifying_spread_cents=3.0
        )
        self.assertAlmostEqual(s_tight / s_wide, 4.0, places=4)

        # Outside [10c, 90c], one-sided quoting scores strictly 0.0
        s_tail_onesided = LogitAvellanedaStoikovMaker.polymarket_liquidity_reward_score(
            0.5, 500.0, 4.0, 0.0, max_qualifying_spread_cents=3.0, mid_yes_cents=95.0
        )
        self.assertEqual(s_tail_onesided, 0.0)

    def test_v2_order_filled_dedup_wash_matrix_and_copy_gate(self) -> None:
        """Strips 2x Exchange summary event, flags Sybil wash loop, and gates copy slippage."""
        logs = [
            # Real maker fill: maker sold 100 shares (`100_000_000`) for 54 pUSD (`54_000_000`)
            OrderFilledLogV2(
                order_hash="0xh1",
                maker="0xMakerAlpha",
                taker="0xInformedWhale",
                maker_side=1,
                token_id="71001",
                maker_amount_filled=100_000_000,
                taker_amount_filled=54_000_000,
                fee=0,
            ),
            # Summary event where `taker` is CTF Exchange V2 (`0xE111...96B`) -> MUST BE DROPPED!
            OrderFilledLogV2(
                order_hash="0xh2",
                maker="0xInformedWhale",
                taker="0xE111180000d2663C0091e4f400237545B87B996B",
                maker_side=0,
                token_id="71001",
                maker_amount_filled=54_000_000,
                taker_amount_filled=100_000_000,
                fee=810_000,
            ),
        ]
        clean = OnChainSmartMoneyScorer.deduplicate_v2_order_filled(logs)
        self.assertEqual(len(clean), 1)
        self.assertEqual(clean[0].taker, "0xinformedwhale")
        self.assertTrue(clean[0].taker_bought_token)
        self.assertAlmostEqual(clean[0].price_cents, 54.0, places=2)
        self.assertAlmostEqual(clean[0].shares, 100.0, places=2)

        # Columbia Friedkin-Johnsen wash filter: `w_wash1 <-> w_wash2` ping-pong 10,000 shares
        init_prop = {"w_wash1": 0.98, "w_wash2": 0.96, "w_sharp": 0.05, "w_mm": 0.10}
        vols = {("w_wash1", "w_wash2"): 10_000.0, ("w_sharp", "w_mm"): 2_500.0}
        wash_scores = OnChainSmartMoneyScorer.friedkin_johnsen_wash_scores(init_prop, vols)
        self.assertGreater(wash_scores["w_wash1"], 0.94)
        self.assertLess(wash_scores["w_sharp"], 0.15)

        # Empirical-Bayes markout + copy gate
        eb_m = OnChainSmartMoneyScorer.empirical_bayes_post_latency_markout([3.5] * 20, prior_pseudocount_k=5.0)
        self.assertAlmostEqual(eb_m, 2.8, places=3)
        # Approved when drift is 0.5c and depth is 800 shares (>= 10x of 50c clip)
        self.assertTrue(
            OnChainSmartMoneyScorer.should_copy_whale_fill(
                leader_price_cents=54.0,
                current_best_ask_cents=54.5,
                available_depth_within_cap=800.0,
                desired_copy_contracts=50.0,
                expected_1h_24h_markout_cents=eb_m,
            )
        )
        # Blocked when book already slipped +2.5c!
        self.assertFalse(
            OnChainSmartMoneyScorer.should_copy_whale_fill(
                leader_price_cents=54.0,
                current_best_ask_cents=56.5,
                available_depth_within_cap=800.0,
                desired_copy_contracts=50.0,
                expected_1h_24h_markout_cents=eb_m,
            )
        )

    def test_fedwatch_breeden_litzenberger_devig_and_negrisk(self) -> None:
        """CME ZQ FedWatch, skew-corrected digital calls, Power/Shin devig, and NegRisk NO arb."""
        # 1. CME FedWatch: Pre-meeting 4.50%, post-meeting 4.35% (-15 bps expected -> 60% -25bp cut, 40% hold)
        #    If 15 days pre @ 4.50% and 15 days post @ 4.35%, monthly avg = 4.425% -> ZQ_t = 95.575, ZQ_{t+1} = 95.65
        probs = CrossAssetBasisEngine.cme_fedwatch_25bp_probs(
            zq_meeting_month_price=95.575,
            zq_next_non_meeting_month_price=95.65,
            days_before_meeting=15,
            days_on_or_after_meeting=15,
        )
        self.assertAlmostEqual(probs[-25], 0.60, places=4)
        self.assertAlmostEqual(probs[0], 0.40, places=4)

        # 2. Breeden-Litzenberger: Negative equity skew (`d_iv_d_strike < 0`) raises digital call above flat BS!
        d_flat = CrossAssetBasisEngine.breeden_litzenberger_digital_call(6000.0, 6000.0, 0.05, 0.18, 0.0)
        d_skew = CrossAssetBasisEngine.breeden_litzenberger_digital_call(6000.0, 6000.0, 0.05, 0.18, -0.0004)
        self.assertGreater(d_skew, d_flat + 0.05)

        # 3. Power & Shin devigging on a 3-way soccer/futures book `[1.55, 4.20, 6.50]` sum strictly to 1.0
        p_pow = CrossAssetBasisEngine.devig_power([1.55, 4.20, 6.50])
        p_shin = CrossAssetBasisEngine.devig_shin([1.55, 4.20, 6.50])
        self.assertAlmostEqual(sum(p_pow), 1.0, places=6)
        self.assertAlmostEqual(sum(p_shin), 1.0, places=6)

        # 4. NegRisk 4-candidate NO-bundle conversion: 4 NO tokens redeem for `(4 - 1) * 100 = 300c`!
        nr = CrossAssetBasisEngine.negrisk_bundle_arbitrage_cents(
            yes_asks_cents=[32.0, 29.0, 24.0, 19.0],
            no_asks_cents=[70.0, 72.0, 76.0, 78.0],  # Sum = 296c < 300c -> +4.0c riskless conversion!
            has_exhaustive_other_bucket=True,
        )
        self.assertAlmostEqual(nr["short_no_convert_net_cents"], 4.0, places=2)

        # Blocked when no exhaustive `"Other"` catch-all condition exists (`NegRiskAdapter.md` trap)
        nr_unsafe = CrossAssetBasisEngine.negrisk_bundle_arbitrage_cents(
            yes_asks_cents=[30.0, 30.0, 30.0],
            no_asks_cents=[65.0, 65.0, 65.0],
            has_exhaustive_other_bucket=False,
        )
        self.assertLess(nr_unsafe["short_no_convert_net_cents"], 0.0)

    def test_forecasting_and_kelly_water_filling(self) -> None:
        """BartTorvik+Stern live WP, EMOS+ brackets, fee dead-zone Kelly, and Kelly (1956) slate."""
        # Pre-game vs. +10 point halftime lead (`t = 0.5`)
        wp_pre = ForecastAndKellyEngine.barttorvik_log5_and_live_stern_wp(121.0, 93.0, 115.0, 96.0)
        wp_live = ForecastAndKellyEngine.barttorvik_log5_and_live_stern_wp(
            121.0, 93.0, 115.0, 96.0, current_lead_a=10.0, fraction_elapsed=0.5
        )
        self.assertGreater(wp_pre, 0.55)
        self.assertGreater(wp_live, wp_pre + 0.15)

        # EMOS+ mutually exclusive partition `<44`, `45-47`, `>48` (i.e. `<=44`, `[45,47]`, `>=48`) sums to 1.0
        ens = [45.2, 46.0, 46.4, 47.1, 45.8, 46.9]
        p_lo = ForecastAndKellyEngine.emos_temperature_bracket_prob(ens, None, 44.0)
        p_mid = ForecastAndKellyEngine.emos_temperature_bracket_prob(ens, 45.0, 47.0)
        p_hi = ForecastAndKellyEngine.emos_temperature_bracket_prob(ens, 48.0, None)
        self.assertAlmostEqual(p_lo + p_mid + p_hi, 1.0, places=6)

        # Quadratic taker-fee dead-zone: at P=50c on Kalshi (1.75c fee), p=51.2% MUST bet 0.0!
        self.assertEqual(
            ForecastAndKellyEngine.fee_adjusted_kelly_fraction(0.512, 50.0, taker_fee_coeff=0.07),
            0.0,
        )
        # Strong calibrated edge (`p = 64%` vs `50c` ask) sizes positively and shrinks with `prob_std_error`
        f_clean = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
            0.64, 50.0, taker_fee_coeff=0.07, prob_std_error=0.0
        )
        f_noisy = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
            0.64, 50.0, taker_fee_coeff=0.07, prob_std_error=0.08
        )
        self.assertGreater(f_clean, f_noisy)
        self.assertGreater(f_noisy, 0.0)

        # Kelly (1956) multi-bracket water-filling allocates strictly to underpriced bracket(s) and sums < 1.0
        alloc = ForecastAndKellyEngine.kelly_1956_mutually_exclusive_slate(
            calibrated_probs=[0.50, 0.30, 0.20],
            effective_asks_prob=[0.36, 0.35, 0.34],  # Overround sum = 1.05; bracket 0 has strong edge
        )
        self.assertGreater(alloc[0], 0.15)
        self.assertEqual(alloc[2], 0.0)
        self.assertLess(sum(alloc), 1.0)


if __name__ == "__main__":
    unittest.main()
