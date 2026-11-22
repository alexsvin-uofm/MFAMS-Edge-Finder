"""
Unit tests for Layer 10 (`edge_finder/position_dynamics.py`):
  - Dual-space binary Greeks (logit martingale drift + spot digital Gamma/Vanna)
  - Big-mover jump classification (Informed Continuation vs. Vacuum Overreaction vs. Push)
  - Layer-3 `Above K` monotonicity scanner with legging-delay adjustment
  - 60-second CF Benchmarks BRTI / Chainlink TWAP partial-sum lock-in
  - `95c-99c` Bond Carry YES/NO Optimism Tax & pre-dispute recycle superiority
  - `1c-10c` Longshot hold-to-expiry ruin vs. maker gamma resale & weather bust tails
"""

import unittest

from edge_finder.position_dynamics import (
    BigMoverJumpClassifier,
    BondCarryWipeoutAnalyzer,
    DualSpaceBinaryGreeks,
    JumpWindowObservation,
    LadderLagMonotonicityScanner,
    TailConvexityResaleOptimizer,
    ThresholdStrikeQuote,
    TwapPartialSumLockInEngine,
)


class PositionDynamicsTests(unittest.TestCase):
    def test_dual_space_binary_greeks_logit_bleed_and_pin_gamma(self) -> None:
        """Longshots pay negative quiet-period drift; NTM spot binaries suffer huge pin risk."""
        longshot = DualSpaceBinaryGreeks.compute_belief_greeks(
            prob=0.05, sigma_b=0.80, jump_intensity=1.2, mean_jump_logit=1.1, std_jump_logit=0.4
        )
        favorite = DualSpaceBinaryGreeks.compute_belief_greeks(
            prob=0.95, sigma_b=0.80, jump_intensity=1.2, mean_jump_logit=-1.1, std_jump_logit=0.4
        )
        self.assertGreater(longshot.gamma_x, 0.0)
        self.assertLess(longshot.martingale_logit_drift, 0.0)
        self.assertLess(longshot.quiet_period_dp_dt, 0.0)
        self.assertLess(favorite.gamma_x, 0.0)

        # Spot digital: OTM 4c tail has positive Vanna; NTM 1-minute to expiry has massive pin hazard
        otm_spot = DualSpaceBinaryGreeks.compute_spot_digital_greeks(
            spot=90_000.0, strike=92_500.0, tau_years=4.0 / (365.0 * 24.0), sigma_annual=0.55
        )
        ntm_1m = DualSpaceBinaryGreeks.compute_spot_digital_greeks(
            spot=89_995.0, strike=90_000.0, tau_years=1.0 / (365.0 * 24.0 * 60.0), sigma_annual=0.55
        )
        self.assertGreater(otm_spot.vanna_spot, 0.0)
        self.assertGreater(ntm_1m.ntm_pin_hazard_score, 2.5)

    def test_big_mover_classifier_separates_continuation_vacuum_and_push(self) -> None:
        """Separates Sybil-cleaned whale cascades from noisy 2-sided overshoots and 5m pushes."""
        informed = JumpWindowObservation(
            prob_path=[0.42, 0.46, 0.51, 0.56, 0.60, 0.63],
            signed_flows=[8_000.0, 9_500.0, 11_000.0, 12_500.0, 14_000.0],
            buy_volume_usd=55_000.0,
            sell_volume_usd=3_200.0,
            sybil_cleaned_wallet_shares=[0.52, 0.28, 0.12, 0.08],
            resting_depth_ratio_vs_baseline=0.62,
            has_verified_primary_catalyst=True,
        )
        res_inf = BigMoverJumpClassifier.classify(informed)
        self.assertEqual(res_inf.regime, "INFORMED_CONTINUATION")
        self.assertGreater(res_inf.expected_15m_continuation_cents, 4.0)

        fakeout = JumpWindowObservation(
            prob_path=[0.35, 0.52, 0.44, 0.56, 0.47, 0.53],
            signed_flows=[15_000.0, -9_000.0, 12_000.0, -10_000.0, 6_000.0],
            buy_volume_usd=28_000.0,
            sell_volume_usd=23_000.0,
            sybil_cleaned_wallet_shares=[0.02] * 50,
            resting_depth_ratio_vs_baseline=1.10,
            has_verified_primary_catalyst=False,
        )
        res_fake = BigMoverJumpClassifier.classify(fakeout)
        self.assertEqual(res_fake.regime, "VACUUM_OVERREACTION")
        self.assertLess(res_fake.expected_15m_continuation_cents, -8.0)

        push = JumpWindowObservation(
            prob_path=[0.93, 0.55, 0.32],
            signed_flows=[-25_000.0, -40_000.0],
            buy_volume_usd=2_000.0,
            sell_volume_usd=65_000.0,
            sybil_cleaned_wallet_shares=[0.70, 0.30],
            resting_depth_ratio_vs_baseline=0.25,
            underlying_spot_depth_ratio=1.18,
            seconds_to_settlement=9.0,
            final_bin_flow_multiple=42.0,
        )
        res_push = BigMoverJumpClassifier.classify(push)
        self.assertEqual(res_push.regime, "MANIPULATION_PUSH")

    def test_ladder_lag_monotonicity_scanner(self) -> None:
        """Detects crossed `Above K_high` bid > `Above K_low` ask net of fees and legging hazard."""
        quotes = [
            ThresholdStrikeQuote("BTC_ABOVE_90K", 90_000.0, best_bid_prob=0.58, best_ask_prob=0.61, top_size_contracts=400),
            ThresholdStrikeQuote("BTC_ABOVE_92K", 92_000.0, best_bid_prob=0.71, best_ask_prob=0.74, top_size_contracts=250),
            ThresholdStrikeQuote("BTC_ABOVE_95K", 95_000.0, best_bid_prob=0.31, best_ask_prob=0.33, top_size_contracts=300),
        ]
        signals = LadderLagMonotonicityScanner.scan_threshold_ladder(quotes, execution_delay_sec=0.35)
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0].low_strike_market_id, "BTC_ABOVE_90K")
        self.assertEqual(signals[0].high_strike_market_id, "BTC_ABOVE_92K")
        self.assertGreater(signals[0].guaranteed_floor_edge_cents, 8.0)

    def test_twap_partial_sum_lockin_fades_late_wick(self) -> None:
        """48 seconds +$120 above strike locks in 60s TWAP despite a sudden -$180 perp wick."""
        # First 47 seconds at 90,120 against K = 90,000, then sudden 48th-second wick to 89,820!
        prints = [90_120.0] * 47 + [89_820.0]
        sig = TwapPartialSumLockInEngine.evaluate_window(
            observed_prints=prints,
            strike=90_000.0,
            sigma_per_sqrt_sec=28.0,
            market_yes_ask_prob=0.45,  # Panicked candle-watchers dump YES to 45c!
            total_window_seconds=60,
        )
        self.assertTrue(sig.is_near_deterministic_lockin)
        self.assertGreater(sig.analytical_win_prob, 0.999)
        self.assertGreater(sig.net_edge_over_market_cents, 50.0)

    def test_bond_carry_no_beats_yes_and_pre_dispute_recycle_wins(self) -> None:
        """Geopolitics 96c bond strongly prefers pre-close recycle over 14d UMA dispute lockup."""
        geo_hold_vs_recycle = BondCarryWipeoutAnalyzer.evaluate_bond(
            entry_price_prob=0.96,
            side="NO",
            days_to_event_close=1.5,
            dispute_prob=0.048,
            dispute_delay_days=14.0,
            non_fundamental_wipeout_prob=0.012,
            is_maker_entry=True,
        )
        yes_bond = BondCarryWipeoutAnalyzer.evaluate_bond(
            entry_price_prob=0.96,
            side="YES",
            days_to_event_close=1.5,
            dispute_prob=0.048,
            dispute_delay_days=14.0,
            non_fundamental_wipeout_prob=0.012,
            is_maker_entry=True,
        )
        self.assertTrue(geo_hold_vs_recycle.prefer_pre_settlement_recycle)
        self.assertGreater(
            geo_hold_vs_recycle.hold_to_par_net_ev_cents,
            yes_bond.hold_to_par_net_ev_cents,
        )

    def test_longshot_resale_beats_hold_and_weather_bust_tail_positive(self) -> None:
        """Politics 4c hold bleeds heavily, penny-floor maker resale wins, weather bust NO wins."""
        pol_tail = TailConvexityResaleOptimizer.evaluate_longshot(
            entry_price_prob=0.04, domain="POLITICS_LONG", num_child_brackets=30, is_maker_entry=False, taker_fee_coeff=0.04
        )
        self.assertLess(pol_tail.hold_to_expiry_roi_pct, -50.0)
        self.assertEqual(pol_tail.recommended_playbook, "AVOID_LONGSHOT_LOTTO_BLEED")

        penny_maker = TailConvexityResaleOptimizer.evaluate_longshot(
            entry_price_prob=0.01, domain="CRYPTO_15M_MAKER_PENNY", num_child_brackets=2, is_maker_entry=True, logit_vol_over_window=1.25
        )
        self.assertGreater(penny_maker.active_resale_roi_pct, 20.0)

        weather_bust = TailConvexityResaleOptimizer.evaluate_longshot(
            entry_price_prob=0.10, domain="WEATHER_BUST_DAY_NO_T6H", num_child_brackets=6, is_maker_entry=True
        )
        self.assertGreater(weather_bust.hold_to_expiry_roi_pct, 35.0)


if __name__ == "__main__":
    unittest.main()
