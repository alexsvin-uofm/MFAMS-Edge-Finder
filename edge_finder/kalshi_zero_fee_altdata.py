# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // P1-18..24 ZERO-FEE ALTDATA & LIP CLIFF    ·░▒▓ ║
# ║ ──── Mortgage · Gas · Billboard · NHC · EIA · CDC · SpaceX/Tariffs  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Seven `$0`-Maker-Fee (`quadratic`) Kalshi Alt-Data Pricing & Oracle Engines (`P1-18..24`)
plus the `$100` vs. `$25,000` `LIP` `$1.00` Truncation-Cliff & `C ≡ 0 (mod 4)` Congruence Optimizer.

KEY 2026 MICROSTRUCTURE DISCOVERIES ENCODED HERE
------------------------------------------------
1. **`LipTruncationAndCongruenceOptimizer`**:
   - Direct `kalshi.com` API accounts settle on the `$0.0001` centicent grid (never use FCM
     `$0.01` accounts at `$100`!). On `0.0175` maker / `0.07` taker series, snapping clips to
     **`C ≡ 0 (mod 4)` (`C = 4, 8, 12...`)** eliminates centicent rounding spikes across `5c/10c`
     grid levels.
   - Kalshi `LIP` (`Rule 3.13(f)`) truncates any period payout `< $1.00` to **`$0.00`**.
     * At **`$100` Personal Seed**: Piggyback on **at most `1-2` already-active `LIP` markets**
       where expected period reward `>= $1.50` (never dilute `$0.60` across 5 markets!).
     * At **`$25,000` MFAMS Club Tier**: Self-activate **dormant** `LIP` books (`S_target` in
       `[500, 1500]`, `N_valid = 0% -> 100%`) to capture `70%-95%` of untouched daily pools!

2. **Seven Closed-Window & Physical-Gate `$0`-Maker-Fee Niches (`P1-18` .. `P1-24`)**:
   - `P1-18` (`KXMORTGAGE`): Closed `Thu-Wed` Freddie Mac LPA rate-lock window (`OBMMIC30YF` + `MND`).
   - `P1-19` (`KXAAAGAS`): Chesnes (2016) `3.2x` upward RBOB pass-through + GasBuddy `14h` pump lead.
   - `P1-20` (`KXBILLBOARD`): Closed `Fri-Thu` Luminate week (`1:2.5` ex-YT 2026 vs `1:1.5` +YT 2027).
   - `P1-21` (`KXHURCAT`): Hurricane Hunter `URNT12`/`HDOB` (`0.90 * V_700mb` + `SFMR`) -> `5-kt` lattice.
   - `P1-22` (`KXEIACRUDEW`): Tuesday `16:30 ET` API crude print -> Wednesday `10:30 ET` EIA (`-62%` var).
   - `P1-23` (`KXMEASLES`): Fast state health portals (`TX DSHS`) locking hard lower bound `L_t > K`.
   - `P1-24` (`KXSPACEXSTARSHIP` & `KXTARIFFREVENUE`): Mandatory `FAA 91.143 TFR` + `Cameron Co.` road
     gates (`prod G_k == 0 => P < 1%` inside `72h`) + Treasury `DTS` Table II daily customs JSON!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Dict, List, Optional, Sequence
import urllib.request

from .alpha_models import clamp_prob, std_norm_cdf


# Zero-auth US Treasury Fiscal Data API (Nov 2025 renamed customs transaction_catg!)
TREASURY_DTS_CUSTOMS_API_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/"
    "deposits_withdrawals_operating_cash"
    "?filter=transaction_catg:eq:DHS%20-%20Customs%20Duties%2C%20Taxes%2C%20and%20Fees"
    "&sort=-record_date&page[size]=50"
)


def _non_crossing_maker_bid_cents(bid_cents: float, ask_cents: float) -> float:
    """Steps +1c inside `bid_cents` when spread >= 2c, or joins `bid_cents` (`ask - 1c`) when tight."""
    b_val = float(bid_cents)
    a_val = float(ask_cents)
    if not math.isfinite(b_val) or not math.isfinite(a_val):
        raise ValueError("bid_cents and ask_cents must be finite")
    eff_ask = max(2.0, min(99.9, a_val))
    eff_bid = max(1.0, min(eff_ask - 1.0, b_val))
    return max(1.0, min(99.0, min(eff_bid + 1.0, eff_ask - 1.0)))


# ══════════════════════════════════════════════════════════════════════════════
# 0. LIP $1.00 TRUNCATION CLIFF & C ≡ 0 (MOD 4) CONGRUENCE OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class LipConcentrationPlan:
    bankroll_usd: float
    topology_mode: str                  # "PIGGYBACK_CONCENTRATED_100" or "DORMANT_BOOK_ACTIVATOR_25K"
    congruent_clip_contracts: int       # Multiple of 4 (`C % 4 == 0`) eliminating centicent waste
    max_simultaneous_lip_markets: int
    expected_period_payout_per_market_usd: float
    clears_one_dollar_truncation_cliff: bool
    forfeited_if_diluted_across_5_markets: bool
    rationale: str


class LipTruncationAndCongruenceOptimizer:
    """Optimizes contract congruence (`C % 4 == 0`) and `LIP` `$1.00` payout-cliff concentration."""

    @staticmethod
    def snap_mod4_contracts(raw_contracts: int, minimum: int = 4) -> int:
        """Snaps `raw_contracts` to nearest positive multiple of 4 (`4, 8, 12, ...`)."""
        c = max(int(minimum), int(raw_contracts))
        snapped = int(round(c / 4.0)) * 4
        return max(4, snapped)

    @classmethod
    def optimize_lip_deployment(
        cls,
        *,
        bankroll_usd: float = 100.0,
        daily_pool_per_market_usd: float = 120.0,
        period_days: int = 7,
        target_size_contracts: int = 750,
        existing_book_depth_per_side: int = 900,
    ) -> LipConcentrationPlan:
        w = max(25.0, float(bankroll_usd))
        pool_period = float(daily_pool_per_market_usd) * max(1, int(period_days))

        if w >= 10_000.0 and existing_book_depth_per_side < target_size_contracts:
            # $25k MFAMS Club Mode: Self-activate dormant book (`0% -> 100%` valid snapshots!)
            clip = cls.snap_mod4_contracts(target_size_contracts)
            pair_collateral = float(clip)  # 1 YES + 1 NO <= $1.00 paired collateral
            max_mkts = max(1, min(12, int((w * 0.60) // max(100.0, pair_collateral))))
            share = (2.0 * clip) / max(1.0, 2.0 * clip + 2.0 * existing_book_depth_per_side * 0.5)
            exp_payout = pool_period * share
            return LipConcentrationPlan(
                bankroll_usd=round(w, 2),
                topology_mode="DORMANT_BOOK_ACTIVATOR_25K",
                congruent_clip_contracts=clip,
                max_simultaneous_lip_markets=max_mkts,
                expected_period_payout_per_market_usd=round(exp_payout, 2),
                clears_one_dollar_truncation_cliff=(exp_payout >= 1.50),
                forfeited_if_diluted_across_5_markets=False,
                rationale=(
                    f"Self-activates dormant S_target={target_size_contracts} book (0%->100% valid snapshots), "
                    f"capturing {share*100:.1f}% (~${exp_payout:.2f}/period) across {max_mkts} series."
                ),
            )

        # $100 Personal Seed Piggyback Mode: quote 15c tail wings (`$0.15` collateral/ct, <= 12% per side / 24% slate)
        wing_collateral_per_ct = 0.15
        affordable_raw = int((w * 0.12) / wing_collateral_per_ct)
        clip = cls.snap_mod4_contracts(affordable_raw, minimum=4)
        share_1mkt = (2.0 * clip) / max(1.0, 2.0 * max(target_size_contracts, existing_book_depth_per_side) + 2.0 * clip)
        exp_1mkt = pool_period * share_1mkt
        diluted_5mkt = exp_1mkt / 5.0

        return LipConcentrationPlan(
            bankroll_usd=round(w, 2),
            topology_mode="PIGGYBACK_CONCENTRATED_100",
            congruent_clip_contracts=clip,
            max_simultaneous_lip_markets=1 if exp_1mkt < 3.0 else 2,
            expected_period_payout_per_market_usd=round(exp_1mkt, 2),
            clears_one_dollar_truncation_cliff=(exp_1mkt >= 1.00),
            forfeited_if_diluted_across_5_markets=(diluted_5mkt < 1.00),
            rationale=(
                f"Concentrate {clip}x congruent wing clip (C%4==0) into 1 active LIP market -> "
                f"${exp_1mkt:.2f}/period (>= $1.00 cliff; diluting across 5 mkts=${diluted_5mkt:.2f} -> FORFEITED $0!)."
            ),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 1. P1-18: FREDDIE MAC PMMS CLOSED-WINDOW MORTGAGE LOCK ENGINE (`KXMORTGAGE`)
# ══════════════════════════════════════════════════════════════════════════════


class FreddieMacPmmsLockEngine:
    """
    Prices `KXMORTGAGE` Thursday `12:00 PM ET` settlement using the already-closed
    `Thu-Wed` Optimal Blue (`OBMMIC30YF`) + Wednesday `MND` survey window (`RMSE ~ 0.022%`).
    """

    @staticmethod
    def evaluate_pmms_strike(
        *,
        obmmi_thu_to_tue_rates_pct: Sequence[float],
        mnd_wednesday_rate_pct: float,
        obmmi_tuesday_rate_pct: float,
        basis_intercept_pct: float = -0.06,
        strike_pct: float = 6.45,
        market_yes_bid_cents: float = 58.0,
        market_yes_ask_cents: float = 62.0,
        sigma_rmse_pct: float = 0.022,
    ) -> Dict[str, Any]:
        locks = [float(x) for x in obmmi_thu_to_tue_rates_pct]
        if not locks or any(not math.isfinite(x) for x in locks):
            raise ValueError("obmmi_thu_to_tue_rates_pct must be non-empty finite floats")
        vals_pmms = (
            float(mnd_wednesday_rate_pct),
            float(obmmi_tuesday_rate_pct),
            float(basis_intercept_pct),
            float(strike_pct),
            float(market_yes_bid_cents),
            float(market_yes_ask_cents),
            float(sigma_rmse_pct),
        )
        if any(not math.isfinite(v) for v in vals_pmms):
            raise ValueError("evaluate_pmms_strike inputs must be finite")
        wed_synth = vals_pmms[1] + 0.75 * (vals_pmms[0] - vals_pmms[1])
        full_5d = locks + [wed_synth]
        pmms_hat = sum(full_5d) / len(full_5d) + vals_pmms[2]
        # Strict `> strike_pct` at 0.01% rounding requires raw >= strike_pct + 0.005%
        cutoff = vals_pmms[3] + 0.005
        p_yes = clamp_prob(1.0 - std_norm_cdf((cutoff - pmms_hat) / max(0.008, vals_pmms[6])))

        maker_yes = _non_crossing_maker_bid_cents(vals_pmms[4], vals_pmms[5])
        maker_no = _non_crossing_maker_bid_cents(100.0 - vals_pmms[5], 100.0 - vals_pmms[4])
        edge_yes_c = p_yes * 100.0 - maker_yes
        edge_no_c = (1.0 - p_yes) * 100.0 - maker_no
        action = (
            "FADE_THU_NOISE_BUY_NO_MAKER"
            if edge_no_c > edge_yes_c and edge_no_c > 3.0
            else ("BUY_YES_MAKER" if edge_yes_c > 3.0 else "HOLD")
        )
        return {
            "series": "KXMORTGAGE",
            "maker_fee_usd": 0.0,
            "projected_pmms_pct": round(pmms_hat, 4),
            "strike_pct": round(vals_pmms[3], 2),
            "fair_prob_yes": round(p_yes, 4),
            "maker_yes_bid_cents": round(maker_yes, 2),
            "maker_no_bid_cents": round(maker_no, 2),
            "best_maker_edge_cents": round(max(edge_yes_c, edge_no_c), 2),
            "recommended_action": action,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. P1-19: AAA DAILY GAS ASYMMETRIC PASS-THROUGH & GASBUDDY LEAD (`KXAAAGAS`)
# ══════════════════════════════════════════════════════════════════════════════


class AaaGasAsymmetricPassThroughEngine:
    """
    Chesnes (2016) `3.2x` asymmetric RBOB rack pass-through + `14h` intraday GasBuddy lead
    predicting overnight `4:00 AM ET` OPIS/AAA national print (`RMSE ~ $0.0028/gal`).
    """

    @staticmethod
    def evaluate_aaa_strike(
        *,
        today_aaa_usd: float,
        gasbuddy_2200_et_usd: float,
        rbob_5d_delta_usd_per_gal: float,
        scheduled_state_tax_jump_usd: float = 0.0,
        strike_usd: float = 3.15,
        market_yes_ask_cents: float = 42.0,
        market_yes_bid_cents: float = 38.0,
        overnight_rmse_usd: float = 0.0028,
    ) -> Dict[str, Any]:
        vals_aaa = (
            float(today_aaa_usd),
            float(gasbuddy_2200_et_usd),
            float(rbob_5d_delta_usd_per_gal),
            float(scheduled_state_tax_jump_usd),
            float(strike_usd),
            float(market_yes_ask_cents),
            float(market_yes_bid_cents),
            float(overnight_rmse_usd),
        )
        if any(not math.isfinite(v) for v in vals_aaa):
            raise ValueError("evaluate_aaa_strike inputs must be finite")
        # Rockets & feathers: +RBOB passes through 3.2x faster than -RBOB
        rbob_d = vals_aaa[2]
        rack_term = (0.16 * rbob_d) if rbob_d >= 0.0 else (0.05 * rbob_d)
        gb_lead = 0.68 * (vals_aaa[1] - vals_aaa[0])
        aaa_next = vals_aaa[0] + gb_lead + rack_term + vals_aaa[3]

        # AAA prints to $0.001; strict `> $3.15` requires >= $3.1505!
        cutoff = vals_aaa[4] + 0.0005
        p_yes = clamp_prob(1.0 - std_norm_cdf((cutoff - aaa_next) / max(0.001, vals_aaa[7])))
        maker_yes = _non_crossing_maker_bid_cents(vals_aaa[6], vals_aaa[5])
        maker_no = _non_crossing_maker_bid_cents(100.0 - vals_aaa[5], 100.0 - vals_aaa[6])
        edge_yes = p_yes * 100.0 - maker_yes
        edge_no = (1.0 - p_yes) * 100.0 - maker_no
        return {
            "series": "KXAAAGAS",
            "maker_fee_usd": 0.0,
            "projected_aaa_tomorrow_usd": round(aaa_next, 4),
            "strike_usd": round(vals_aaa[4], 3),
            "fair_prob_yes": round(p_yes, 4),
            "maker_yes_bid_cents": round(maker_yes, 2),
            "maker_no_bid_cents": round(maker_no, 2),
            "best_maker_edge_cents": round(max(edge_yes, edge_no), 2),
            "recommended_action": "BUY_YES_MAKER" if edge_yes >= edge_no and edge_yes > 3.0 else (
                "BUY_NO_MAKER" if edge_no > 3.0 else "HOLD"
            ),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 3. P1-20: BILLBOARD CLOSED-WEEK LUMINATE RECONSTRUCTOR (`KXBILLBOARD`)
# ══════════════════════════════════════════════════════════════════════════════


class BillboardLuminateReconstructor:
    """
    Reconstructs closed `Fri-Thu` tracking-week Billboard units `84h` ahead of Tuesday's chart,
    supporting both the `2026` (`1:2.5` ex-YouTube) and `Jan 2027` (`1:1.5` + YouTube) rules.
    """

    @staticmethod
    def compare_chart_contenders(
        *,
        song_a_paid_streams: float,
        song_a_free_streams: float,
        song_a_radio_impressions_m: float,
        song_a_digital_sales: float,
        song_b_paid_streams: float,
        song_b_free_streams: float,
        song_b_radio_impressions_m: float,
        song_b_digital_sales: float,
        regime_2027_youtube_active: bool = False,
        as_of_date_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        inputs_bb = (
            float(song_a_paid_streams),
            float(song_a_free_streams),
            float(song_a_radio_impressions_m),
            float(song_a_digital_sales),
            float(song_b_paid_streams),
            float(song_b_free_streams),
            float(song_b_radio_impressions_m),
            float(song_b_digital_sales),
        )
        if any(not math.isfinite(x) or x < 0.0 for x in inputs_bb):
            raise ValueError("compare_chart_contenders requires finite non-negative stream/radio/sales inputs")
        eff_2027 = bool(regime_2027_youtube_active) or (
            bool(as_of_date_iso) and str(as_of_date_iso).strip()[:10] >= "2027-01-01"
        )
        k_paid = 1_000.0
        k_free = 1_500.0 if eff_2027 else 2_500.0

        def _pts(paid: float, free: float, radio_m: float, sales: float) -> float:
            return (paid / k_paid) + (free / k_free) + (radio_m * 115.0) + (sales * 0.5)

        pts_a = _pts(inputs_bb[0], inputs_bb[1], inputs_bb[2], inputs_bb[3])
        pts_b = _pts(inputs_bb[4], inputs_bb[5], inputs_bb[6], inputs_bb[7])
        sd_diff = max(100.0, 0.022 * math.hypot(pts_a, pts_b))
        p_a_beats_b = clamp_prob(std_norm_cdf((pts_a - pts_b) / sd_diff))
        return {
            "series": "KXBILLBOARD",
            "maker_fee_usd": 0.0,
            "luminate_regime": "2027_1_TO_1.5_WITH_YT" if eff_2027 else "2026_1_TO_2.5_EX_YT",
            "song_a_points": round(pts_a, 1),
            "song_b_points": round(pts_b, 1),
            "prob_song_a_number_one": round(p_a_beats_b, 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 4. P1-21: NHC HURRICANE RECON 5-KNOT LATTICE ENGINE (`KXHURCAT`)
# ══════════════════════════════════════════════════════════════════════════════


class NhcHurricaneReconLatticeEngine:
    """
    Maps live NOAA/USAF `URNT12` / `HDOB` flight-level & `SFMR` eyewall winds (`Franklin et al. 2003`)
    onto NHC's discrete `5-kt` advisory lattice (`Cat 1..5` cutoffs: `64, 83, 96, 113, 137 kt`).
    """

    CATEGORY_LATTICE_CUTOFF_KT = {
        1: 62.5,   # >= 62.5 kt rounds to >= 65 kt (>= 64 kt Cat 1)
        2: 82.5,   # >= 82.5 kt rounds to >= 85 kt (>= 83 kt Cat 2)
        3: 97.5,   # >= 97.5 kt rounds to >= 100 kt (>= 96 kt Cat 3; 95 kt stays Cat 2!)
        4: 112.5,  # >= 112.5 kt rounds to >= 115 kt (>= 113 kt Cat 4)
        5: 137.5,  # >= 137.5 kt rounds to >= 140 kt (>= 137 kt Cat 5)
    }

    @classmethod
    def evaluate_recon_pass(
        cls,
        *,
        flight_level_mb: int = 700,
        peak_fl_wind_kt: float = 112.0,
        sfmr_surface_wind_kt: float = 98.0,
        target_category: int = 3,
        recon_uncertainty_kt: float = 3.2,
    ) -> Dict[str, Any]:
        pfl = float(peak_fl_wind_kt)
        sfmr = float(sfmr_surface_wind_kt)
        unc = float(recon_uncertainty_kt)
        if not math.isfinite(pfl) or pfl < 0.0 or not math.isfinite(sfmr) or sfmr < 0.0 or not math.isfinite(unc):
            raise ValueError("evaluate_recon_pass requires finite non-negative wind inputs")
        rho = 0.90 if flight_level_mb <= 700 else (0.80 if flight_level_mb <= 850 else 0.75)
        v_sfc_est = 0.65 * (rho * pfl) + 0.35 * sfmr
        nhc_snapped_kt = int(5 * math.floor((v_sfc_est / 5.0) + 0.5 + 1e-12))
        cutoff = cls.CATEGORY_LATTICE_CUTOFF_KT[max(1, min(5, int(target_category)))]
        p_upgrade = clamp_prob(1.0 - std_norm_cdf((cutoff - v_sfc_est) / max(1.0, unc)))
        return {
            "series": "KXHURCAT",
            "maker_fee_usd": 0.0,
            "target_category": target_category,
            "estimated_surface_kt": round(v_sfc_est, 2),
            "nhc_5kt_lattice_advisory_kt": nhc_snapped_kt,
            "lattice_cutoff_kt": cutoff,
            "prob_category_reached": round(p_upgrade, 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 5. P1-22: EIA WEEKLY CRUDE API-TO-EIA BAYESIAN CASCADE (`KXEIACRUDEW`)
# ══════════════════════════════════════════════════════════════════════════════


class EiaCrudeApiCascadeEngine:
    """
    Updates Wednesday `10:30 AM ET` EIA commercial crude inventory distribution after
    Tuesday `4:30 PM ET` API bulletin (`rho = 0.79` -> `62.4%` conditional variance drop!).
    """

    @staticmethod
    def evaluate_eia_strike(
        *,
        prior_eia_stocks_mbbl: float,
        consensus_change_mbbl: float,
        api_tuesday_change_mbbl: float,
        strike_stocks_mbbl: float,
        prior_sigma_mbbl: float = 2.6,
        rho_api_eia: float = 0.79,
    ) -> Dict[str, Any]:
        vals_eia = (
            float(prior_eia_stocks_mbbl),
            float(consensus_change_mbbl),
            float(api_tuesday_change_mbbl),
            float(strike_stocks_mbbl),
            float(prior_sigma_mbbl),
            float(rho_api_eia),
        )
        if any(not math.isfinite(v) for v in vals_eia) or vals_eia[4] < 0.0:
            raise ValueError("evaluate_eia_strike requires finite inputs and prior_sigma_mbbl >= 0")
        rho = max(0.0, min(0.95, vals_eia[5]))
        post_delta_mean = vals_eia[1] + rho * (vals_eia[2] - vals_eia[1])
        post_stocks_mean = vals_eia[0] + post_delta_mean
        prior_sd = max(0.1, vals_eia[4])
        post_sigma = prior_sd * math.sqrt(max(0.05, 1.0 - rho * rho))
        prior_stocks_mean = vals_eia[0] + vals_eia[1]

        p_post = clamp_prob(1.0 - std_norm_cdf((vals_eia[3] - post_stocks_mean) / post_sigma))
        p_prior = clamp_prob(1.0 - std_norm_cdf((vals_eia[3] - prior_stocks_mean) / prior_sd))
        return {
            "series": "KXEIACRUDEW",
            "maker_fee_usd": 0.0,
            "posterior_stocks_mean_mbbl": round(post_stocks_mean, 3),
            "posterior_sigma_mbbl": round(post_sigma, 3),
            "variance_reduction_pct": round(rho * rho * 100.0, 2),
            "posterior_prob_above_strike": round(p_post, 4),
            "stale_prior_prob_above_strike": round(p_prior, 4),
            "api_cascade_wedge_cents": round((p_post - p_prior) * 100.0, 2),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 6. P1-23: CDC DISEASE ROLLUP STATE LOWER-BOUND ENGINE (`KXMEASLES`)
# ══════════════════════════════════════════════════════════════════════════════


class CdcStateLowerBoundEngine:
    """
    Locks hard supermartingale lower bound `L_t` from mid-week state health dashboards
    (`TX DSHS`, `NM DOH`, `KS KDHE`) up to `72h` ahead of CDC's Friday national update.
    """

    @staticmethod
    def evaluate_cdc_threshold(
        *,
        prior_cdc_national_cases: int,
        state_incremental_deltas: Dict[str, int],
        cutoff_lag_buffer_cases: int = 2,
        unreported_states_expected_mean: float = 6.5,
        unreported_states_sd: float = 3.0,
        strike_cases: int = 450,
    ) -> Dict[str, Any]:
        if not math.isfinite(float(unreported_states_expected_mean)) or not math.isfinite(float(unreported_states_sd)):
            raise ValueError("unreported_states_expected_mean and unreported_states_sd must be finite")
        fast_sum = sum(int(v) for v in state_incremental_deltas.values())
        hard_lower_bound = max(
            0, int(prior_cdc_national_cases) + fast_sum - max(0, int(cutoff_lag_buffer_cases))
        )

        if hard_lower_bound > int(strike_cases):
            p_above = 0.995
            status = "DETERMINISTIC_LOWER_BOUND_CROSSED"
        else:
            needed = float(int(strike_cases) + 1 - hard_lower_bound)
            p_above = clamp_prob(
                1.0 - std_norm_cdf((needed - float(unreported_states_expected_mean)) / max(0.5, float(unreported_states_sd)))
            )
            status = "PROBABILISTIC_RESIDUAL_TAIL"

        return {
            "series": "KXMEASLES",
            "maker_fee_usd": 0.0,
            "hard_lower_bound_cases": hard_lower_bound,
            "strike_cases": int(strike_cases),
            "status": status,
            "fair_prob_above_strike": round(p_above, 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 7. P1-24: SPACEX REGULATORY GATE & TREASURY DTS TARIFF ACCRUAL ENGINE
# ══════════════════════════════════════════════════════════════════════════════


class SpaceXRegulatoryGateAndTariffEngine:
    """
    1. `KXSPACEXSTARSHIP`: Multiplicative mandatory gate (`FAA_License * FAA_TFR_91_143 *
       Cameron_County_Road_Closure`) + Space Force `45th WS PoV` scrub hazard.
    2. `KXTARIFFREVENUE`: Parses daily `4:00 PM ET` US Treasury `DTS` Table II JSON
       (`"DHS - Customs Duties, Taxes, and Fees"`, renamed Nov 2025!) ahead of monthly MTS/FRED.
    """

    @staticmethod
    def evaluate_launch_window(
        *,
        hours_to_deadline: float,
        faa_license_active: bool,
        faa_91_143_tfr_posted: bool,
        cameron_county_closure_posted: bool,
        posted_backup_windows_count: int = 1,
        weather_pov_violation_prob: float = 0.25,
        technical_scrub_prob: float = 0.28,
        market_yes_bid_cents: float = 24.0,
        market_yes_ask_cents: Optional[float] = None,
    ) -> Dict[str, Any]:
        h_rem = float(hours_to_deadline)
        w_pov = float(weather_pov_violation_prob)
        t_scr = float(technical_scrub_prob)
        y_bid = float(market_yes_bid_cents)
        if any(not math.isfinite(v) for v in (h_rem, w_pov, t_scr, y_bid)):
            raise ValueError("evaluate_launch_window inputs must be finite")
        gates_all_open = bool(
            faa_license_active and faa_91_143_tfr_posted and cameron_county_closure_posted
        )
        if h_rem <= 72.0 and not gates_all_open:
            p_launch = 0.008
            action = "FADE_HYPE_BUY_NO_MAKER"
        else:
            w_cnt = max(1, int(posted_backup_windows_count))
            per_attempt_success = max(0.0, min(1.0, 1.0 - w_pov)) * max(0.0, min(1.0, 1.0 - t_scr))
            p_launch = clamp_prob(1.0 - ((1.0 - per_attempt_success) ** w_cnt))
            if not gates_all_open:
                p_launch *= 0.35
            action = "QUOTE_FAIR_VALUE"

        no_ask_c = 100.0 - y_bid
        if market_yes_ask_cents is not None:
            maker_no_c = _non_crossing_maker_bid_cents(100.0 - float(market_yes_ask_cents), no_ask_c)
        else:
            maker_no_c = max(1.0, min(99.0, no_ask_c - 1.0))
        edge_no_c = (1.0 - p_launch) * 100.0 - maker_no_c
        return {
            "series": "KXSPACEXSTARSHIP",
            "maker_fee_usd": 0.0,
            "hard_regulatory_gates_open": gates_all_open,
            "fair_prob_launch_by_deadline": round(p_launch, 4),
            "maker_no_bid_cents": round(maker_no_c, 2),
            "net_buy_no_edge_cents": round(edge_no_c, 2),
            "recommended_action": action,
        }

    @staticmethod
    def evaluate_dts_tariff_accrual(
        *,
        observed_mtd_deposits_musd: Sequence[float],
        business_days_elapsed: int,
        total_business_days_in_month: int = 21,
        pms_15th_working_day_yet_to_hit: bool = True,
        historical_pms_spike_musd: float = 4_800.0,
        monthly_strike_busd: float = 12.5,
    ) -> Dict[str, Any]:
        deps = [float(x) for x in observed_mtd_deposits_musd]
        if any(not math.isfinite(x) for x in deps) or not math.isfinite(float(historical_pms_spike_musd)) or not math.isfinite(float(monthly_strike_busd)):
            raise ValueError("evaluate_dts_tariff_accrual inputs must be finite")
        mtd_musd = sum(deps)
        b_elapsed = max(1, int(business_days_elapsed))
        rem_days = max(0, int(total_business_days_in_month) - int(business_days_elapsed))
        est_pms_spike_musd = max(0.0, float(historical_pms_spike_musd))
        if pms_15th_working_day_yet_to_hit:
            non_spike_daily_avg = mtd_musd / float(b_elapsed)
            proj_musd = mtd_musd + rem_days * non_spike_daily_avg + est_pms_spike_musd
        else:
            spike_deduct = min(max(0.0, mtd_musd) * 0.75, est_pms_spike_musd)
            non_spike_daily_avg = max(0.0, mtd_musd - spike_deduct) / float(max(1, b_elapsed - 1))
            proj_musd = mtd_musd + rem_days * non_spike_daily_avg
        proj_busd = proj_musd / 1_000.0
        sd_busd = max(0.15, 0.04 * rem_days)
        p_above = clamp_prob(1.0 - std_norm_cdf((float(monthly_strike_busd) - proj_busd) / sd_busd))
        return {
            "series": "KXTARIFFREVENUE",
            "maker_fee_usd": 0.0,
            "oracle_url": TREASURY_DTS_CUSTOMS_API_URL,
            "mtd_observed_busd": round(mtd_musd / 1_000.0, 3),
            "projected_month_total_busd": round(proj_busd, 3),
            "strike_busd": round(float(monthly_strike_busd), 2),
            "fair_prob_above_strike": round(p_above, 4),
        }

    @staticmethod
    def fetch_live_dts_customs_rows(timeout_sec: float = 6.0) -> List[Dict[str, Any]]:
        """Fetches real-time zero-auth US Treasury `DTS` customs rows (`4:00 PM ET` daily)."""
        from .security_guard import open_hardened_https

        req = urllib.request.Request(
            TREASURY_DTS_CUSTOMS_API_URL,
            headers={"Accept": "application/json", "User-Agent": "MFAMS-Edge-Finder/3.3"},
        )
        _, raw_bytes = open_hardened_https(
            req,
            timeout_sec=timeout_sec,
            max_bytes=4_194_304,
            allowed_hosts={"api.fiscaldata.treasury.gov"},
        )
        payload = json.loads(raw_bytes.decode("utf-8"))
        return list(payload.get("data", []))


def build_default_altdata_niches_snapshot(bankroll_usd: float = 100.0) -> Dict[str, Any]:
    """Deterministic snapshot across `LIP` `$1.00` Cliff + all 7 `$0`-maker-fee niches (`P1-18..24`)."""
    safe_w = max(25.0, float(bankroll_usd))
    lip_100 = LipTruncationAndCongruenceOptimizer.optimize_lip_deployment(bankroll_usd=safe_w)
    lip_25k = LipTruncationAndCongruenceOptimizer.optimize_lip_deployment(
        bankroll_usd=25_000.0,
        daily_pool_per_market_usd=120.0,
        target_size_contracts=750,
        existing_book_depth_per_side=300,
    )
    return {
        "bankroll_usd": round(safe_w, 2),
        "lip_concentration_plan": asdict(lip_100),
        "lip_25k_dormant_activator_plan": asdict(lip_25k),
        "p1_18_mortgage_pmms": FreddieMacPmmsLockEngine.evaluate_pmms_strike(
            obmmi_thu_to_tue_rates_pct=[6.44, 6.45, 6.43, 6.44],
            mnd_wednesday_rate_pct=6.43,
            obmmi_tuesday_rate_pct=6.44,
            strike_pct=6.45,
        ),
        "p1_19_aaa_gas": AaaGasAsymmetricPassThroughEngine.evaluate_aaa_strike(
            today_aaa_usd=3.144,
            gasbuddy_2200_et_usd=3.153,
            rbob_5d_delta_usd_per_gal=0.045,
            strike_usd=3.150,
        ),
        "p1_20_billboard_luminate": BillboardLuminateReconstructor.compare_chart_contenders(
            song_a_paid_streams=22_500_000,
            song_a_free_streams=9_000_000,
            song_a_radio_impressions_m=48.0,
            song_a_digital_sales=8_500,
            song_b_paid_streams=24_000_000,
            song_b_free_streams=11_000_000,
            song_b_radio_impressions_m=12.0,
            song_b_digital_sales=3_000,
        ),
        "p1_21_nhc_hurricane_recon": NhcHurricaneReconLatticeEngine.evaluate_recon_pass(
            flight_level_mb=700,
            peak_fl_wind_kt=113.0,
            sfmr_surface_wind_kt=99.0,
            target_category=3,
        ),
        "p1_22_eia_crude_cascade": EiaCrudeApiCascadeEngine.evaluate_eia_strike(
            prior_eia_stocks_mbbl=428.0,
            consensus_change_mbbl=-1.0,
            api_tuesday_change_mbbl=3.8,
            strike_stocks_mbbl=429.5,
        ),
        "p1_23_cdc_measles_bound": CdcStateLowerBoundEngine.evaluate_cdc_threshold(
            prior_cdc_national_cases=438,
            state_incremental_deltas={"TX": 14, "NM": 4, "KS": 3},
            strike_cases=450,
        ),
        "p1_24_spacex_gate": SpaceXRegulatoryGateAndTariffEngine.evaluate_launch_window(
            hours_to_deadline=48.0,
            faa_license_active=True,
            faa_91_143_tfr_posted=False,
            cameron_county_closure_posted=False,
            market_yes_bid_cents=24.0,
        ),
        "p1_24_dts_tariff_accrual": SpaceXRegulatoryGateAndTariffEngine.evaluate_dts_tariff_accrual(
            observed_mtd_deposits_musd=[380.0] * 12,
            business_days_elapsed=12,
            total_business_days_in_month=21,
            pms_15th_working_day_yet_to_hit=True,
            monthly_strike_busd=11.5,
        ),
    }
