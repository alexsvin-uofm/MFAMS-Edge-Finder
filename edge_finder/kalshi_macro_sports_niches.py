# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // P1-14..17 KALSHI NICHES & $100 FEE GUARD  ·░▒▓ ║
# ║ ──── KXCPI 0.05% Cliff · Calendar Hazard · PGA Cut-Line · Senate    ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Phase-2 Uncrowded Kalshi Niche Engines (`P1-14` through `P1-17`) + `$100` Micro-Seed Fee Guard.

ARCHITECTURAL OVERVIEW
----------------------
1. **`MicroBankrollFeeGuard` (`$100` Personal Seed -> `$25,000` MFAMS Club Tier)**:
   - Audits exact Kalshi centicent (`$0.0001`) vs. legacy whole-cent (`$0.01`) fee rounding
     discretization across tiny `1..20` contract clips (`$0.50-$10.00` stakes on `$100` accounts),
     automatically routing `$100` capital toward `post_only` Maker quotes and `M = 0` zero-fee
     series while computing integer Quarter-Kelly contract counts (`c* >= 1`).

2. **`InflationRoundingCliffEngine` (`P1-14` — `KXCPI` / `KXPCE` `0.05%` Half-Up Wedge)**:
   - Headline BLS CPI settles on `1`-decimal round-half-up (`0.249% -> 0.2%`, `0.250% -> 0.3%`).
   - Combines Cleveland Fed daily CPI baseline, shelter/Zillow lag, AAA retail gasoline delta,
     and Manheim used-vehicle index delta into an unrounded distribution `N(mu_unrounded, sigma^2)`
     and integrates exact mass across `[k - 0.05%, k + 0.05%)` rounding cliffs vs. naive symmetric
     retail bells.

3. **`CalendarHazardTermStructureScanner` (`P1-15` — Cross-Date `"By Date T_1..T_n"` Curve)**:
   - Audits cumulative deadline ladders (`T_1 < T_2 < ... < T_n`):
     * Detects **Risk-Free Calendar Arbitrage** whenever `yes_ask(T_{i+1}) < yes_bid(T_i)`
       (`BUY YES(T_{i+1}) + BUY NO(T_i)` costs `< 100c` and pays `$1.00` minimum in ALL states
       plus `$2.00` if the event occurs inside `(T_i, T_{i+1}]`!).
     * Extracts piecewise-constant implied forward hazard intensity
       `lambda_{i->i+1} = -ln((1 - P_{i+1}) / (1 - P_i)) / (T_{i+1} - T_i)` and flags forward kinks.

4. **`GolfCutLineWavePricer` (`P1-16` — PGA/LPGA 36-Hole Cut-Line & AM/PM Wind-Wave Markov)**:
   - Models `Top 65 + Ties` 36-hole cut survival when coastal AM vs. PM tee-time wind splits
     (`wave_wind_diff_strokes`) shift the field's 65th order statistic hours before casual
     golf bettors adjust to unplayed afternoon wind gusts.

5. **`LegislativeProceduralClockEngine` (`P1-17` — Senate Rule XXII & SCOTUS Clock Truncation)**:
   - Computes deterministic minimum floor hours to final passage (`cloture_ripen_hours` +
     `post_cloture_debate_hours` + `scheduled_recess_hours`) and discrete SCOTUS `10:00 AM ET`
     opinion-release mornings, sweeping mathematically `0c`-bound `"By Date"` `YES` contracts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence

from .alpha_models import clamp_prob, std_norm_cdf
from .models import FeeEngine, MatchedPair, Venue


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
# 0. $100 MICRO-SEED FEE DISCRETIZATION & INTEGER KELLY GUARD
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class MicroClipFeeReport:
    """Fee-discretization & sizing diagnostic for `$50-$25,000` bankrolls."""
    bankroll_usd: float
    price_cents: float
    fair_prob_yes: float
    recommended_role: str               # "POST_ONLY_MAKER", "ZERO_FEE_TAKER", or "TAKER_OK"
    recommended_contracts: int
    notional_at_risk_usd: float
    bankroll_risk_pct: float
    centicent_fee_per_contract_cents: float
    whole_cent_taker_drag_cents: float  # Legacy 1c ceiling penalty on 1-contract clips
    net_expected_edge_cents: float
    expected_profit_usd: float
    viable_at_bankroll: bool
    rationale: str


class MicroBankrollFeeGuard:
    """
    Protects `$100` micro-bankrolls from 1-contract fee rounding drag and oversized integer clips.
    """

    @staticmethod
    def evaluate_micro_clip(
        *,
        bankroll_usd: float,
        price_cents: float,
        fair_prob_yes: float,
        kalshi_multiplier: float = 1.0,
        prefer_maker: bool = True,
        kelly_kappa: float = 0.25,
        max_single_market_frac: float = 0.04,
    ) -> MicroClipFeeReport:
        raw_w = float(bankroll_usd)
        raw_px = float(price_cents)
        raw_mult = float(kalshi_multiplier)
        raw_kappa = float(kelly_kappa)
        raw_cap = float(max_single_market_frac)
        if (
            not math.isfinite(raw_w)
            or raw_w <= 0.0
            or not math.isfinite(raw_px)
            or not math.isfinite(raw_mult)
            or raw_mult < 0.0
            or not math.isfinite(raw_kappa)
            or raw_kappa <= 0.0
            or not math.isfinite(raw_cap)
            or raw_cap <= 0.0
        ):
            raise ValueError("evaluate_micro_clip inputs must be finite and within positive bounds")
        w = max(10.0, raw_w)
        px_c = max(1.0, min(99.0, raw_px))
        p_mkt = px_c / 100.0
        p_true = clamp_prob(float(fair_prob_yes))

        raw_edge_prob = p_true - p_mkt
        pair = MatchedPair("MICRO", "MICRO", "MACRO", "MICRO", "", "", "", kalshi_multiplier=raw_mult)
        eff_coeff = (
            0.0
            if raw_mult == 0.0
            else (
                FeeEngine.KALSHI_MAKER_COEFF
                if (prefer_maker or w <= 250.0)
                else FeeEngine.KALSHI_TAKER_COEFF
            )
        )
        p_eff = min(0.9999, p_mkt + eff_coeff * raw_mult * p_mkt * (1.0 - p_mkt))
        net_edge_prob_pre = p_true - p_eff

        # Quarter-Kelly dollar allocation net of fee, capped by single-market concentration limit
        if net_edge_prob_pre <= 0.0:
            return MicroClipFeeReport(
                bankroll_usd=round(w, 2),
                price_cents=px_c,
                fair_prob_yes=round(p_true, 4),
                recommended_role="SKIP_NO_EDGE",
                recommended_contracts=0,
                notional_at_risk_usd=0.0,
                bankroll_risk_pct=0.0,
                centicent_fee_per_contract_cents=round((p_eff - p_mkt) * 100.0, 4),
                whole_cent_taker_drag_cents=0.0,
                net_expected_edge_cents=round(net_edge_prob_pre * 100.0, 4),
                expected_profit_usd=0.0,
                viable_at_bankroll=False,
                rationale="Model fair probability does not exceed fee-adjusted entry price.",
            )

        kelly_full_frac = net_edge_prob_pre / max(0.01, 1.0 - p_eff)
        eff_cap = raw_cap if w >= 500.0 else min(0.05, max(raw_cap, 2.0 * p_mkt / w))
        target_usd = min(w * eff_cap, w * raw_kappa * kelly_full_frac)
        contracts = max(1, int(math.floor(target_usd / p_eff + 1e-9))) if target_usd >= 0.5 * p_eff else 0

        if contracts <= 0:
            return MicroClipFeeReport(
                bankroll_usd=round(w, 2),
                price_cents=px_c,
                fair_prob_yes=round(p_true, 4),
                recommended_role="SKIP_SUB_CONTRACT",
                recommended_contracts=0,
                notional_at_risk_usd=0.0,
                bankroll_risk_pct=0.0,
                centicent_fee_per_contract_cents=0.0,
                whole_cent_taker_drag_cents=0.0,
                net_expected_edge_cents=0.0,
                expected_profit_usd=0.0,
                viable_at_bankroll=False,
                rationale=f"Target Kelly stake (${target_usd:.2f}) is smaller than 1 contract (${p_mkt:.2f}).",
            )

        maker_fee_usd = FeeEngine.maker_fee_usd(Venue.KALSHI, px_c, contracts, pair)
        taker_fee_usd = FeeEngine.taker_fee_usd(Venue.KALSHI, px_c, contracts, pair)
        # Whole-cent legacy rounding check (`ceil(0.07 * M * C * P * (1-P) * 100) / 100`)
        raw_taker_usd = FeeEngine.KALSHI_TAKER_COEFF * kalshi_multiplier * contracts * p_mkt * (1.0 - p_mkt)
        whole_cent_taker_usd = math.ceil(raw_taker_usd * 100.0 - 1e-12) / 100.0
        whole_cent_drag_c = ((whole_cent_taker_usd - raw_taker_usd) / contracts) * 100.0

        if kalshi_multiplier == 0.0 and not prefer_maker:
            role = "ZERO_FEE_TAKER"
            chosen_fee_usd = 0.0
        elif prefer_maker or w <= 250.0:
            role = "POST_ONLY_MAKER"
            chosen_fee_usd = maker_fee_usd
        else:
            role = "TAKER_OK"
            chosen_fee_usd = taker_fee_usd

        fee_per_c = (chosen_fee_usd / contracts) * 100.0
        net_edge_c = raw_edge_prob * 100.0 - fee_per_c
        notional_usd = contracts * p_mkt
        exp_profit_usd = contracts * (net_edge_c / 100.0)
        viable = (net_edge_c > 0.25) and (notional_usd <= w * 0.10)

        return MicroClipFeeReport(
            bankroll_usd=round(w, 2),
            price_cents=px_c,
            fair_prob_yes=round(p_true, 4),
            recommended_role=role,
            recommended_contracts=contracts,
            notional_at_risk_usd=round(notional_usd, 4),
            bankroll_risk_pct=round((notional_usd / w) * 100.0, 2),
            centicent_fee_per_contract_cents=round(fee_per_c, 4),
            whole_cent_taker_drag_cents=round(whole_cent_drag_c, 4),
            net_expected_edge_cents=round(net_edge_c, 4),
            expected_profit_usd=round(exp_profit_usd, 4),
            viable_at_bankroll=viable,
            rationale=(
                f"{role}: {contracts}x @ {px_c:.0f}c (${notional_usd:.2f} = {notional_usd/w*100:.1f}% of ${w:,.0f}) | "
                f"Fee={fee_per_c:.2f}c/ct (1c-ceil drag avoided={whole_cent_drag_c:.2f}c) -> Net={net_edge_c:+.2f}c/ct"
            ),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 1. P1-14: KXCPI / KXPCE SUB-COMPONENT 0.05% HALF-UP ROUNDING CLIFF ENGINE
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class InflationSubcomponentInput:
    """High-frequency sub-component inputs predicting unrounded MoM CPI (%) prior to BLS release."""
    cleveland_fed_mom_pct: float        # e.g., 0.242 (% MoM baseline nowcast)
    gas_retail_mom_pct: float = 0.0     # AAA daily regular gas MoM % change (weight ~0.034)
    used_cars_mom_pct: float = 0.0      # Manheim wholesale lagged MoM % change (weight ~0.020)
    shelter_zillow_adj_pct: float = 0.0 # Zillow/ApartmentList OER lead adjustment (in headline pp)
    nowcast_std_pct: float = 0.042      # Historical unrounded MoM forecast RMSE (~4.2 bps = 0.042%)


@dataclass(frozen=True)
class InflationBracketEvaluation:
    """Exact BLS 1-decimal (`0.1%`) rounding-cliff evaluation for a Kalshi `KXCPI` strike."""
    strike_tenths_pct: float            # e.g., 0.2 means "CPI > 0.2%" (requires rounded >= 0.3% => unrounded >= 0.25%)
    strict_above: bool                  # True for Kalshi `> 0.2%` (settles YES iff rounded >= 0.3% => raw >= 0.25%)
    cutoff_unrounded_pct: float         # Exact continuous boundary (e.g., 0.250%)
    unrounded_mean_pct: float
    distance_to_cliff_bps: float        # (unrounded_mean - cutoff) * 100
    exact_cliff_prob_yes: float
    naive_rounded_prior_prob_yes: float # Retail mistake: centering bell on already-rounded 0.20% consensus!
    rounding_wedge_cents: float
    market_yes_ask_cents: float
    market_no_ask_cents: float
    recommended_side: str               # "BUY_YES", "BUY_NO", or "PASS"
    net_maker_edge_cents: float
    micro_clip_plan: MicroClipFeeReport


class InflationRoundingCliffEngine:
    """
    Prices Kalshi `KXCPI` / `KXPCE` brackets by integrating continuous unrounded inflation
    across BLS 1-decimal round-half-up thresholds (`...49% -> .X%` vs. `...50% -> .(X+1)%`).
    """

    GAS_HEADLINE_WEIGHT = 0.034
    USED_CARS_HEADLINE_WEIGHT = 0.020

    @classmethod
    def compute_unrounded_nowcast_pct(cls, inp: InflationSubcomponentInput) -> float:
        """Combines Cleveland Fed baseline with high-frequency gas, used-car, and shelter adjustments."""
        adj = (
            float(inp.cleveland_fed_mom_pct)
            + cls.GAS_HEADLINE_WEIGHT * float(inp.gas_retail_mom_pct)
            + cls.USED_CARS_HEADLINE_WEIGHT * float(inp.used_cars_mom_pct)
            + float(inp.shelter_zillow_adj_pct)
        )
        return round(adj, 5)

    @staticmethod
    def bls_round_tenths(raw_pct: float) -> float:
        """BLS round-half-away-from-zero to 1 decimal place (`0.250 -> 0.3`, `-0.250 -> -0.3`)."""
        sign = -1.0 if raw_pct < 0.0 else 1.0
        val = math.floor(abs(float(raw_pct)) * 10.0 + 0.5 + 1e-12) / 10.0
        return round(sign * val, 1)

    @classmethod
    def evaluate_cpi_strike(
        cls,
        inp: InflationSubcomponentInput,
        *,
        strike_tenths_pct: float = 0.2,
        consensus_rounded_pct: float = 0.2,
        market_yes_bid_cents: float = 36.0,
        market_yes_ask_cents: float = 39.0,
        strict_above: bool = True,
        kalshi_multiplier: float = 1.0,
        bankroll_usd: float = 100.0,
    ) -> InflationBracketEvaluation:
        """
        Evaluates `KXCPI` threshold `> strike_tenths_pct` (e.g., `> 0.2%` settles YES iff BLS prints
        `>= 0.3%`, which occurs iff unrounded CPI `>= 0.250%`!).
        Retail traders anchoring on a `0.2%` Bloomberg headline consensus treat `0.250%` as a full
        `5 bps` (`1.2 sigma`) surprise even when Cleveland Fed + AAA gas already sits at `0.246%`!
        """
        inp_vals = (
            float(inp.cleveland_fed_mom_pct),
            float(inp.gas_retail_mom_pct),
            float(inp.used_cars_mom_pct),
            float(inp.shelter_zillow_adj_pct),
            float(inp.nowcast_std_pct),
            float(strike_tenths_pct),
            float(consensus_rounded_pct),
            float(market_yes_bid_cents),
            float(market_yes_ask_cents),
            float(kalshi_multiplier),
            float(bankroll_usd),
        )
        if any(not math.isfinite(v) for v in inp_vals) or inp_vals[4] <= 0.0:
            raise ValueError(
                "evaluate_cpi_strike requires finite inputs and nowcast_std_pct > 0"
            )
        mu_raw = cls.compute_unrounded_nowcast_pct(inp)
        sigma = max(0.008, inp_vals[4])

        # Exact pre-image threshold consistent with `bls_round_tenths` (half-away-from-zero):
        #   * For S >= 0: `rounded > S` (i.e. >= S + 0.1) iff raw >= S + 0.05;
        #                 `rounded >= S` iff raw >= S - 0.05 (if S > 0) else raw > -0.05.
        #   * For S < 0:  `rounded > S` iff raw > S + 0.05; `rounded >= S` iff raw > S - 0.05.
        s_val = round(float(strike_tenths_pct), 1)
        step = 0.05 if strict_above else -0.05
        cutoff = round(s_val + step, 4)

        p_exact = clamp_prob(1.0 - std_norm_cdf((cutoff - mu_raw) / sigma))
        p_naive = clamp_prob(1.0 - std_norm_cdf((cutoff - float(consensus_rounded_pct)) / sigma))
        wedge_c = (p_exact - p_naive) * 100.0

        no_ask_c = 100.0 - float(market_yes_bid_cents)
        maker_yes_px = _non_crossing_maker_bid_cents(market_yes_bid_cents, market_yes_ask_cents)
        maker_no_px = _non_crossing_maker_bid_cents(100.0 - float(market_yes_ask_cents), no_ask_c)

        pair = MatchedPair("KXCPI", "KXCPI", "MACRO", "KXCPI", "", "", "", kalshi_multiplier=kalshi_multiplier)
        clip_yes = MicroBankrollFeeGuard.evaluate_micro_clip(
            bankroll_usd=bankroll_usd,
            price_cents=maker_yes_px,
            fair_prob_yes=p_exact,
            kalshi_multiplier=kalshi_multiplier,
            prefer_maker=True,
        )
        clip_no = MicroBankrollFeeGuard.evaluate_micro_clip(
            bankroll_usd=bankroll_usd,
            price_cents=maker_no_px,
            fair_prob_yes=1.0 - p_exact,
            kalshi_multiplier=kalshi_multiplier,
            prefer_maker=True,
        )
        cy = max(1, clip_yes.recommended_contracts)
        cn = max(1, clip_no.recommended_contracts)
        fee_y_c = (FeeEngine.maker_fee_usd(Venue.KALSHI, maker_yes_px, cy, pair) / cy) * 100.0
        fee_n_c = (FeeEngine.maker_fee_usd(Venue.KALSHI, maker_no_px, cn, pair) / cn) * 100.0

        edge_yes_c = p_exact * 100.0 - maker_yes_px - fee_y_c
        edge_no_c = (1.0 - p_exact) * 100.0 - maker_no_px - fee_n_c

        if edge_yes_c >= edge_no_c and edge_yes_c > 1.0:
            side = "BUY_YES"
            best_edge_c = edge_yes_c
            clip_plan = clip_yes
        elif edge_no_c > 1.0:
            side = "BUY_NO"
            best_edge_c = edge_no_c
            clip_plan = clip_no
        else:
            side = "PASS"
            best_edge_c = max(edge_yes_c, edge_no_c)
            clip_plan = clip_yes

        return InflationBracketEvaluation(
            strike_tenths_pct=round(float(strike_tenths_pct), 2),
            strict_above=strict_above,
            cutoff_unrounded_pct=cutoff,
            unrounded_mean_pct=round(mu_raw, 4),
            distance_to_cliff_bps=round((mu_raw - cutoff) * 100.0, 2),
            exact_cliff_prob_yes=round(p_exact, 4),
            naive_rounded_prior_prob_yes=round(p_naive, 4),
            rounding_wedge_cents=round(wedge_c, 2),
            market_yes_ask_cents=round(float(market_yes_ask_cents), 2),
            market_no_ask_cents=round(no_ask_c, 2),
            recommended_side=side,
            net_maker_edge_cents=round(best_edge_c, 4),
            micro_clip_plan=clip_plan,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 2. P1-15: CROSS-DATE DEADLINE HAZARD TERM-STRUCTURE SCANNER
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class CalendarTenorQuote:
    """Cumulative `"Will X happen before Date T_i?"` Kalshi contract quote."""
    market_id: str
    days_to_deadline: float
    yes_bid_cents: float
    yes_ask_cents: float


@dataclass(frozen=True)
class CalendarHazardSignal:
    """Detected calendar arbitrage or negative/kinked forward-hazard violation across `(T_i, T_{i+1})`."""
    near_market_id: str
    far_market_id: str
    near_days: float
    far_days: float
    signal_type: str                    # "RISK_FREE_CALENDAR_ARB" or "FORWARD_HAZARD_KINK"
    locked_arb_cost_cents: float        # ask(far YES) + ask(near NO) = ask(far YES) + (100 - bid(near YES))
    net_arb_edge_cents: float
    implied_forward_hazard_per_day: float
    rationale: str


class CalendarHazardTermStructureScanner:
    """
    Audits cumulative deadline series (`"Before June 1"`, `"Before Sept 1"`, `"Before Dec 31"`)
    for strict monotonicity arbitrage and forward hazard anomalies.
    """

    @staticmethod
    def scan_deadline_curve(
        tenors: Sequence[CalendarTenorQuote],
        kalshi_multiplier: float = 0.0,
    ) -> List[CalendarHazardSignal]:
        ordered = sorted(tenors, key=lambda q: float(q.days_to_deadline))
        if len(ordered) < 2:
            return []

        pair = MatchedPair("CAL", "CAL", "MACRO", "CAL", "", "", "", kalshi_multiplier=kalshi_multiplier)
        signals: List[CalendarHazardSignal] = []

        # Compute baseline daily hazard across full curve for kink comparison
        p_first = clamp_prob(0.5 * (ordered[0].yes_bid_cents + ordered[0].yes_ask_cents) / 100.0)
        p_last = clamp_prob(0.5 * (ordered[-1].yes_bid_cents + ordered[-1].yes_ask_cents) / 100.0)
        span_total = max(1.0, ordered[-1].days_to_deadline - ordered[0].days_to_deadline)
        surv_ratio_total = max(1e-6, (1.0 - p_last) / max(1e-6, 1.0 - p_first))
        baseline_hazard = max(1e-6, -math.log(min(1.0, surv_ratio_total)) / span_total)

        for idx in range(len(ordered) - 1):
            near = ordered[idx]
            far = ordered[idx + 1]
            dt = max(0.25, float(far.days_to_deadline) - float(near.days_to_deadline))

            # 1. Check strict risk-free calendar arbitrage:
            #    Event by T_near => Event by T_far!
            #    Portfolio: BUY YES(far) @ far.yes_ask + BUY NO(near) @ (100 - near.yes_bid)
            #    Payoff:
            #      - Happens <= T_near: 100c (far YES) + 0c (near NO) = 100c
            #      - Happens in (T_near, T_far]: 100c (far YES) + 100c (near NO) = 200c!
            #      - Happens > T_far: 0c (far YES) + 100c (near NO) = 100c
            near_no_ask_c = 100.0 - float(near.yes_bid_cents)
            combo_cost_c = float(far.yes_ask_cents) + near_no_ask_c
            fee_far_c = FeeEngine.taker_fee_usd(Venue.KALSHI, far.yes_ask_cents, 10, pair) * 10.0
            fee_near_c = FeeEngine.taker_fee_usd(Venue.KALSHI, near_no_ask_c, 10, pair) * 10.0
            net_locked_c = (100.0 - combo_cost_c) - (fee_far_c + fee_near_c)

            p_near_mid = clamp_prob(0.5 * (near.yes_bid_cents + near.yes_ask_cents) / 100.0)
            p_far_mid = clamp_prob(0.5 * (far.yes_bid_cents + far.yes_ask_cents) / 100.0)
            s_near = max(1e-6, 1.0 - p_near_mid)
            s_far = max(1e-6, 1.0 - p_far_mid)
            fwd_hazard = -math.log(s_far / s_near) / dt

            if net_locked_c > 0.0:
                signals.append(
                    CalendarHazardSignal(
                        near_market_id=near.market_id,
                        far_market_id=far.market_id,
                        near_days=near.days_to_deadline,
                        far_days=far.days_to_deadline,
                        signal_type="RISK_FREE_CALENDAR_ARB",
                        locked_arb_cost_cents=round(combo_cost_c, 2),
                        net_arb_edge_cents=round(net_locked_c, 4),
                        implied_forward_hazard_per_day=round(fwd_hazard, 6),
                        rationale=(
                            f"BUY YES({far.market_id}@{far.yes_ask_cents:.0f}c) + "
                            f"BUY NO({near.market_id}@{near_no_ask_c:.0f}c) = {combo_cost_c:.0f}c < 100c "
                            f"(+{net_locked_c:.2f}c guaranteed + free $1.00 bonus if resolved in window!)"
                        ),
                    )
                )
            elif fwd_hazard < 0.15 * baseline_hazard and (p_far_mid - p_near_mid) < 0.02:
                signals.append(
                    CalendarHazardSignal(
                        near_market_id=near.market_id,
                        far_market_id=far.market_id,
                        near_days=near.days_to_deadline,
                        far_days=far.days_to_deadline,
                        signal_type="FORWARD_HAZARD_KINK",
                        locked_arb_cost_cents=round(combo_cost_c, 2),
                        net_arb_edge_cents=round(net_locked_c, 4),
                        implied_forward_hazard_per_day=round(fwd_hazard, 6),
                        rationale=(
                            f"Flat/collapsed forward hazard ({fwd_hazard:.5f}/d vs {baseline_hazard:.5f}/d base) "
                            f"between {near.days_to_deadline:.0f}d and {far.days_to_deadline:.0f}d -> passive calendar RV."
                        ),
                    )
                )

        return signals


# ══════════════════════════════════════════════════════════════════════════════
# 3. P1-16: PGA / LPGA 36-HOLE CUT-LINE & AM/PM WIND-WAVE PRICER
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class GolfCutLineEvaluation:
    """Order-statistic & weather-wave evaluation for a `Make the Cut (Top 65 + Ties)` binary."""
    player_name: str
    current_score_to_par: float
    holes_remaining_to_36: int
    player_in_gusty_wave: bool
    naive_projected_cut_to_par: float
    wind_adjusted_cut_to_par: float
    cut_line_shift_strokes: float
    expected_final_36_score: float
    make_cut_prob_yes: float
    naive_market_prob_yes: float
    edge_yes_cents: float
    recommended_action: str
    micro_clip_plan: MicroClipFeeReport


class GolfCutLineWavePricer:
    """
    Prices 36-hole `Make the Cut` contracts accounting for unplayed AM/PM tee-time weather splits.
    """

    @staticmethod
    def evaluate_player_cut_survival(
        *,
        player_name: str,
        current_score_to_par: float,
        holes_remaining_to_36: int,
        player_sg_per_round: float = 0.5,       # Strokes Gained vs field (+0.5 = 0.5 strokes better/18h)
        player_in_gusty_wave: bool = False,     # False = finished in calm AM wave!
        gusty_wave_field_fraction: float = 0.50,
        gusty_wave_holes_left_avg: float = 12.0,
        wind_penalty_strokes_per_18: float = 2.2,
        current_projected_cut_to_par: float = 1.0,
        hole_sd_strokes: float = 0.62,
        cut_line_uncertainty_sd: float = 0.65,
        market_yes_bid_cents: float = 52.0,
        market_yes_ask_cents: float = 55.0,
        bankroll_usd: float = 100.0,
        cut_line_rank: int = 65,
        kalshi_multiplier: float = 1.0,
    ) -> GolfCutLineEvaluation:
        """
        Key Golf Microstructure Wedge:
          When Thursday/Friday afternoon winds jump to `22+ mph`, the 50% of the field still on
          the course loses `~1.5-2.5` strokes/18h, pushing the 65th-place cut line HIGHER (e.g.,
          from `+1` to `+2.1`). A clubhouse player already sitting in the locker room at `+2`
          (`holes_remaining_to_36 = 0`) looks dead (`~20%`) on naive `+1` leaderboards, when in
          reality the afternoon wind wave will drag the cut line up to meet them (`~54%+`!)
          Supports `cut_line_rank=65` (standard PGA), `50` (Signature Hosted), and `0` (no-cut).
        """
        vals_golf = (
            float(current_score_to_par),
            float(player_sg_per_round),
            float(gusty_wave_field_fraction),
            float(gusty_wave_holes_left_avg),
            float(wind_penalty_strokes_per_18),
            float(current_projected_cut_to_par),
            float(hole_sd_strokes),
            float(cut_line_uncertainty_sd),
            float(market_yes_bid_cents),
            float(market_yes_ask_cents),
            float(bankroll_usd),
            float(kalshi_multiplier),
        )
        if any(not math.isfinite(v) for v in vals_golf):
            raise ValueError("evaluate_player_cut_survival inputs must be finite")
        h_rem = max(0, min(36, int(holes_remaining_to_36)))
        rank_i = int(cut_line_rank)
        # How much remaining wind shifts the cut-percentile field score upward (higher to-par)
        wave_frac = max(0.0, min(1.0, vals_golf[2]))
        wave_rem_rounds = max(0.0, min(2.0, vals_golf[3] / 18.0))
        cut_shift = wave_frac * wave_rem_rounds * vals_golf[4] * 0.85
        rank_shift = 0.0 if rank_i <= 0 else (float(rank_i) - 65.0) * 0.08
        adj_cut_mean = vals_golf[5] + cut_shift + rank_shift

        # Player's expected remaining strokes relative to calm par
        rem_rounds = h_rem / 18.0
        player_wind_pen = vals_golf[4] * rem_rounds if player_in_gusty_wave else 0.0
        player_exp_delta = (0.25 - vals_golf[1]) * rem_rounds + player_wind_pen
        exp_36 = vals_golf[0] + player_exp_delta

        player_var = float(h_rem) * (max(0.05, vals_golf[6]) ** 2)
        total_sd = math.sqrt(player_var + max(0.05, vals_golf[7]) ** 2)

        if rank_i <= 0:
            p_true = 0.999
            p_naive = 0.999
        else:
            p_true = clamp_prob(std_norm_cdf((adj_cut_mean + 0.45 - exp_36) / max(0.25, total_sd)))
            naive_exp_36 = vals_golf[0] + (0.25 - vals_golf[1]) * rem_rounds
            p_naive = clamp_prob(
                std_norm_cdf((vals_golf[5] + rank_shift + 0.45 - naive_exp_36) / max(0.25, total_sd))
            )

        maker_yes_px = _non_crossing_maker_bid_cents(vals_golf[8], vals_golf[9])
        maker_no_px = _non_crossing_maker_bid_cents(100.0 - vals_golf[9], 100.0 - vals_golf[8])
        pair = MatchedPair("PGA", "PGA", "SPORTS", "PGA", "", "", "", kalshi_multiplier=max(0.0, vals_golf[11]))
        fee_yes_c = FeeEngine.maker_fee_usd(Venue.KALSHI, maker_yes_px, 4, pair) * 25.0
        fee_no_c = FeeEngine.maker_fee_usd(Venue.KALSHI, maker_no_px, 4, pair) * 25.0
        edge_yes_c = p_true * 100.0 - maker_yes_px - fee_yes_c
        edge_no_c = (1.0 - p_true) * 100.0 - maker_no_px - fee_no_c

        if edge_yes_c >= edge_no_c and edge_yes_c > 2.0:
            action = "BUY_YES_MAKER"
            clip_plan = MicroBankrollFeeGuard.evaluate_micro_clip(
                bankroll_usd=bankroll_usd,
                price_cents=maker_yes_px,
                fair_prob_yes=p_true,
                kalshi_multiplier=max(0.0, vals_golf[11]),
                prefer_maker=True,
            )
        elif edge_no_c > 2.0:
            action = "BUY_NO_MAKER"
            clip_plan = MicroBankrollFeeGuard.evaluate_micro_clip(
                bankroll_usd=bankroll_usd,
                price_cents=maker_no_px,
                fair_prob_yes=1.0 - p_true,
                kalshi_multiplier=max(0.0, vals_golf[11]),
                prefer_maker=True,
            )
        else:
            action = "HOLD_NEUTRAL"
            clip_plan = MicroBankrollFeeGuard.evaluate_micro_clip(
                bankroll_usd=bankroll_usd,
                price_cents=maker_yes_px,
                fair_prob_yes=p_true,
                kalshi_multiplier=max(0.0, vals_golf[11]),
                prefer_maker=True,
            )

        return GolfCutLineEvaluation(
            player_name=player_name,
            current_score_to_par=round(float(current_score_to_par), 2),
            holes_remaining_to_36=h_rem,
            player_in_gusty_wave=player_in_gusty_wave,
            naive_projected_cut_to_par=round(float(current_projected_cut_to_par), 2),
            wind_adjusted_cut_to_par=round(adj_cut_mean, 2),
            cut_line_shift_strokes=round(cut_shift, 2),
            expected_final_36_score=round(exp_36, 2),
            make_cut_prob_yes=round(p_true, 4),
            naive_market_prob_yes=round(p_naive, 4),
            edge_yes_cents=round(edge_yes_c, 2),
            recommended_action=action,
            micro_clip_plan=clip_plan,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 4. P1-17: SENATE RULE XXII CLOTURE & SCOTUS PROCEDURAL CLOCK ENGINE
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ProceduralDeadlineEvaluation:
    """Procedural floor-clock truncation check for legislative & judicial `"By Date"` binaries."""
    market_id: str
    chamber_or_body: str                # "US_SENATE_BILL", "US_SENATE_NOMINATION", or "SCOTUS_OPINION"
    hours_until_deadline: float
    minimum_procedural_hours_needed: float
    procedural_clock_locked_out: bool
    unanimous_consent_override_prob: float
    fair_prob_yes: float
    market_yes_bid_cents: float
    net_buy_no_edge_cents: float
    recommended_action: str
    rationale: str


class LegislativeProceduralClockEngine:
    """
    Deterministically audits Senate Rule XXII cloture ripening + post-cloture clocks and
    SCOTUS `10:00 AM ET` opinion-release schedules against Kalshi `"By Date"` deadlines.
    """

    @staticmethod
    def evaluate_senate_deadline(
        *,
        market_id: str,
        hours_until_deadline: float,
        cloture_filed: bool,
        cloture_invoked: bool,
        is_executive_nomination: bool = False,
        is_cabinet_or_circuit_or_scotus: bool = False,
        scheduled_recess_hours_in_window: float = 0.0,
        contested_opposition: bool = True,
        unanimous_consent_prob: float = 0.03,
        market_yes_bid_cents: float = 28.0,
        kalshi_multiplier: float = 0.0,
    ) -> ProceduralDeadlineEvaluation:
        """
        Under Senate Rule XXII:
          1. Filing cloture requires an intervening calendar day + 1 hour after Senate convenes
             (`~36.0h` minimum ripening window if not yet filed, `~24.0h` remaining if just filed).
          2. Once cloture is invoked (`60` votes on legislation, `51` on nominations), floor
             consideration is subject to up to **`30.0` hours** of post-cloture debate on bills
             AND Cabinet/Circuit/SCOTUS nominees (or **`2.0` hours** on district/sub-cabinet
             executive nominations per 2019 S.Res. 50) when contested!
          3. Any scheduled Senate recess (`scheduled_recess_hours_in_window`) adds dead clock time
             unless unanimous consent (`UC`) is granted by all 100 Senators (`~2-4%` when contested).
        """
        if any(
            not math.isfinite(float(x))
            for x in (hours_until_deadline, scheduled_recess_hours_in_window, unanimous_consent_prob, market_yes_bid_cents)
        ):
            raise ValueError("evaluate_senate_deadline inputs must be finite")
        h_dead = max(0.0, float(hours_until_deadline))
        post_cloture_req = (
            2.0
            if (is_executive_nomination and not is_cabinet_or_circuit_or_scotus)
            else 30.0
        )

        if cloture_invoked:
            ripen_req = 0.0
        elif cloture_filed:
            ripen_req = 24.0
        else:
            ripen_req = 38.0

        min_hours = (
            (ripen_req + post_cloture_req + max(0.0, float(scheduled_recess_hours_in_window)))
            if contested_opposition
            else 2.0
        )
        locked_out = min_hours > h_dead

        p_uc = clamp_prob(float(unanimous_consent_prob)) if contested_opposition else 0.75
        p_yes = p_uc if locked_out else clamp_prob(0.55)

        no_ask_c = 100.0 - float(market_yes_bid_cents)
        pair = MatchedPair("SEN", "SEN", "POLITICS", "SEN", "", "", "", kalshi_multiplier=kalshi_multiplier)
        fee_no_c = FeeEngine.taker_fee_usd(Venue.KALSHI, no_ask_c, 10, pair) * 10.0
        net_no_edge_c = (1.0 - p_yes) * 100.0 - no_ask_c - fee_no_c

        action = "SWEEP_NO_CLOCK_LOCK" if (locked_out and net_no_edge_c > 2.0) else "MONITOR_FLOOR"
        body = "US_SENATE_NOMINATION" if is_executive_nomination else "US_SENATE_BILL"
        rationale = (
            f"Rule XXII requires >= {min_hours:.1f}h (ripen={ripen_req:.0f}h + post-cloture={post_cloture_req:.0f}h "
            f"+ recess={scheduled_recess_hours_in_window:.0f}h) vs {h_dead:.1f}h to deadline -> "
            f"ONLY Unanimous Consent ({p_yes*100:.1f}%) can pass in time; NO edge={net_no_edge_c:+.2f}c."
        )
        return ProceduralDeadlineEvaluation(
            market_id=market_id,
            chamber_or_body=body,
            hours_until_deadline=round(h_dead, 2),
            minimum_procedural_hours_needed=round(min_hours, 2),
            procedural_clock_locked_out=locked_out,
            unanimous_consent_override_prob=round(p_uc, 4),
            fair_prob_yes=round(p_yes, 4),
            market_yes_bid_cents=round(float(market_yes_bid_cents), 2),
            net_buy_no_edge_cents=round(net_no_edge_c, 4),
            recommended_action=action,
            rationale=rationale,
        )

    @staticmethod
    def evaluate_scotus_opinion_window(
        *,
        market_id: str,
        scheduled_opinion_days_before_deadline: int,
        total_remaining_opinion_days_in_term: int,
        market_yes_bid_cents: float = 34.0,
        kalshi_multiplier: float = 0.0,
    ) -> ProceduralDeadlineEvaluation:
        """
        SCOTUS merits opinions are ONLY released on announced `10:00 AM ET` Opinion Days!
        If `scheduled_opinion_days_before_deadline == 0`, `P(Opinion before deadline) == 0.0`!
        """
        k_win = max(0, int(scheduled_opinion_days_before_deadline))
        n_tot = max(1, int(total_remaining_opinion_days_in_term))
        locked_out = k_win == 0
        # Major argued cases back-load toward late June (~1.4x weight on final opinion days)
        p_yes = 0.005 if locked_out else clamp_prob((float(k_win) / float(n_tot)) * 0.75)

        no_ask_c = 100.0 - float(market_yes_bid_cents)
        pair = MatchedPair("SCOTUS", "SCOTUS", "POLITICS", "SCOTUS", "", "", "", kalshi_multiplier=kalshi_multiplier)
        fee_no_c = FeeEngine.taker_fee_usd(Venue.KALSHI, no_ask_c, 10, pair) * 10.0
        net_no_edge_c = (1.0 - p_yes) * 100.0 - no_ask_c - fee_no_c

        return ProceduralDeadlineEvaluation(
            market_id=market_id,
            chamber_or_body="SCOTUS_OPINION",
            hours_until_deadline=float(k_win * 24),
            minimum_procedural_hours_needed=24.0,
            procedural_clock_locked_out=locked_out,
            unanimous_consent_override_prob=0.005 if locked_out else round(p_yes, 4),
            fair_prob_yes=round(p_yes, 4),
            market_yes_bid_cents=round(float(market_yes_bid_cents), 2),
            net_buy_no_edge_cents=round(net_no_edge_c, 4),
            recommended_action="SWEEP_NO_ZERO_OPINION_DAYS" if (locked_out and net_no_edge_c > 2.0) else "QUOTE_PASSIVE",
            rationale=(
                f"{k_win} scheduled 10:00 AM ET SCOTUS opinion days before deadline "
                f"(out of {n_tot} left in Term) -> Fair YES={p_yes*100:.1f}%, NO edge={net_no_edge_c:+.2f}c."
            ),
        )


def build_default_kalshi_niches_snapshot(bankroll_usd: float = 100.0) -> Dict[str, Any]:
    """
    Deterministic snapshot across P1-14..P1-17 + `$100` MicroBankrollFeeGuard
    for `/api/kalshi-niches` and `run_cockpit.py kalshi-niches`.
    """
    safe_w = max(25.0, float(bankroll_usd))

    cpi_eval = InflationRoundingCliffEngine.evaluate_cpi_strike(
        InflationSubcomponentInput(
            cleveland_fed_mom_pct=0.238,
            gas_retail_mom_pct=0.32,     # +0.32% AAA gas adds +0.0109% -> ~0.249% right on 0.250% cliff!
            used_cars_mom_pct=0.25,
            shelter_zillow_adj_pct=0.002,
            nowcast_std_pct=0.040,
        ),
        strike_tenths_pct=0.2,
        consensus_rounded_pct=0.2,
        market_yes_bid_cents=31.0,
        market_yes_ask_cents=34.0,
        bankroll_usd=safe_w,
    )

    cal_signals = CalendarHazardTermStructureScanner.scan_deadline_curve(
        [
            CalendarTenorQuote("KXIPO-BY-JUN01", days_to_deadline=30.0, yes_bid_cents=44.0, yes_ask_cents=46.0),
            CalendarTenorQuote("KXIPO-BY-SEP01", days_to_deadline=122.0, yes_bid_cents=39.0, yes_ask_cents=41.0),
            CalendarTenorQuote("KXIPO-BY-DEC31", days_to_deadline=243.0, yes_bid_cents=62.0, yes_ask_cents=65.0),
        ]
    )

    golf_eval = GolfCutLineWavePricer.evaluate_player_cut_survival(
        player_name="Clubhouse AM Finisher (+2)",
        current_score_to_par=2.0,
        holes_remaining_to_36=0,
        player_sg_per_round=0.4,
        player_in_gusty_wave=False,
        gusty_wave_field_fraction=0.50,
        gusty_wave_holes_left_avg=14.0,
        wind_penalty_strokes_per_18=2.4,
        current_projected_cut_to_par=1.0,
        market_yes_bid_cents=28.0,
        market_yes_ask_cents=31.0,
        bankroll_usd=safe_w,
    )

    senate_eval = LegislativeProceduralClockEngine.evaluate_senate_deadline(
        market_id="KXSENBILL-PASS-FRI",
        hours_until_deadline=36.0,
        cloture_filed=False,
        cloture_invoked=False,
        is_executive_nomination=False,
        scheduled_recess_hours_in_window=12.0,
        contested_opposition=True,
        market_yes_bid_cents=26.0,
    )

    scotus_eval = LegislativeProceduralClockEngine.evaluate_scotus_opinion_window(
        market_id="KXSCOTUS-TARIFF-THIS-WEEK",
        scheduled_opinion_days_before_deadline=0,
        total_remaining_opinion_days_in_term=9,
        market_yes_bid_cents=22.0,
    )

    return {
        "bankroll_usd": round(safe_w, 2),
        "p1_14_cpi_rounding_cliff": asdict(cpi_eval),
        "p1_15_calendar_hazard_signals": [asdict(s) for s in cal_signals],
        "p1_16_golf_cut_wave": asdict(golf_eval),
        "p1_17_senate_clock": asdict(senate_eval),
        "p1_17_scotus_opinion_clock": asdict(scotus_eval),
    }
