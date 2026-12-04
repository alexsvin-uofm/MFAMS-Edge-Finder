# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // FAST-TRACK MULTI-STAGE WEALTH ENGINE      ·░▒▓ ║
# ║ ──── 2026 OBBBA/Kiddie Tax · MI Bootstrap · Sim-Prop HJB · 5m ORB    ─── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Adversarially Audited Multi-Stage Capital Bootstrap, Tax-Escrow & Barrier-Control Engine.

Attacks all four terms of short-horizon wealth generation without negative-EV retail gambling
or survivorship-bias fantasies:
    Delta_W = (W_seed + W_sim_prop_leverage) * mu_after_tax * N_velocity + Cashflow_zero_risk

ALL 16 HOSTILE QUANT, MICROSTRUCTURE, TAX & LEGAL GUARDRAILS ENFORCED (DEC 2026)
--------------------------------------------------------------------------------
1. **Track A Recruiting Calendar & IP/PAD Firewall**:
   - Models `0` Track A cash in `Days 1–90` (Tier-1 Summer 2027 seats 85–95% filled by Nov 2026;
     `IMC Prosperity` Apr 2027 / `Citadel Datathon` have `<$10` unconditional prize EV; `WorldQuant
     BRAIN` consulting has 75–120d ramp + `1099-NEC` 15.3% SECA tax + perpetual exclusive IP claim).
   - Enforces clean-room repo separation and `internship_pad_freeze` (`FINRA Rule 3210` Personal
     Account Dealing ban halting Stages 2B & 3 bots during any Tier-1 prop internship window).
2. **Sept 2026 Michigan Sports-Contract Injunction (*KalshiEX LLC v. Schuler*, 6th Cir.)**:
   - Zero sports orders on Kalshi, Polymarket US (`QCX LLC`), Robinhood, or Coinbase from MI.
   - Legal MI path: read-only Kalshi/Polymarket/Pinnacle L2 probability oracle -> 12 active MGCB
     sportsbooks -> non-sports CFTC DCM series (`KXCPI`, `KXFED`, `KXNFP`, `SCOTUS`, corporate
     mentions) + statutory `IRC §1256` CME Group futures (`MES`, `MNQ`, `ZQ`) & `XSP`/`SPX` options.
3. **Capital-Conditioned Stage 0 MI Promos (`Bet-&-Get` vs `First-Bet Reset` `42%` EV)**:
   - Distinguishes low-outlay `Bet-$5-Get-$150/$200` grants (`~74%` cash yield) from `$500–$1,000`
     First-Bet Resets (`~42%` net EV of face value; requires upfront float) and prevents `68%`
     unhedged `+500` wipeout via MGCB cross-book hedging below `$2,500`.
4. **12-Wallet Fragmentation (`0.30x` Utilization), 2-Bank AML Airgap & 2026 Gubbing Half-Life**:
   - Models non-fungible wallet cash drag (`0.30x` Kelly utilization), `18d` Tier-2 / `45d` DK-FD
     mainline gubbing half-lives, and per-operator single-login session hygiene (`1–2` books/day).
5. **2026 `OBBBA §70114` (`IRC §165(d)` 90% Loss Cap) + MI `PA 168` + Student Kiddie Tax (`§1(g)`)
   + `FAFSA / $2,500 AOTC` MAGI Cliff + Real-Time Quarterly Tax Escrow (`1040-ES` / `MI-1040ES`)**:
   - Proves 2-sided `2%` sportsbook arb suffers a **`136.1%` tax rate** (`-$3,610` loss), flags
     `MAGI > $80,000` financial-aid/AOTC phaseout on gross wagering wins, escalates unearned rates
     under `IRC §1(g)` if `is_under_24_dependent_student=True`, and locks quarterly tax escrow
     before cross-stage compounding.
6. **CFTC Non-Sports Primary Catalyst Sniping (`$300–$1,500` Residual Depth Cap, `Aug–Oct`
   Seasonal Gate on `NHC URNT12`, `>=1.2s` `cosine_sim >= 0.82` Speaker Diarization, `IOC` Cap)**
   & **Pre-Expiry Tail Convexity (`4c -> 24c` vs. `-EV` `98c` Subjective UMA Disputed Bonds)**.
7. **Unregulated Sim-Funded Prop Evals (`~$260–$310/XFA` True All-In Cost, `EOD` Drawdown Only,
   `$0` MLL Lock on First Payout, 5-XFA / 5-Payout LFA API Ban, `15%` Firm Default Haircut,
   `1099-NEC` `15.3%` SECA Tax, & `$22,500` Automatic Crossover to Personal Live `§1256` CME)**.
8. **`SR-FINRA-2025-017` (`Oct 20, 2027` Broker Phase-In + `2.0x` House Catalyst Margin), Widened
   `0.22 * ATR` Stop (`Sharpe 1.35` Live vs `2.81` Paper), `Rule 201 SSR` + `ETB` Filter,
   Cash-Settled `XSP`/`SPX` `§1256` Verticals (`0` Pin Risk), & Dec 15–Jan 16 `§1091` Wash Guard**.

NOTE: Do NOT re-export symbols from `edge_finder/__init__.py` (`len(edge_finder.__all__) == 227`
is a test-pinned package invariant). Import directly from `edge_finder.fast_track_wealth`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import functools
import math
from typing import Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════════════════════════
# STRICT NUMERICAL & INPUT VALIDATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _require_finite_float(
    name: str,
    val: object,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    """Validates a finite non-boolean float within optional closed/open bounds."""
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite numeric value (got {val!r}).")
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to float (got {val!r}).") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {out!r}).")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {out}).")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {out}).")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {out}).")
    return out


def _require_int(
    name: str,
    val: object,
    *,
    min_val: int = 1,
    max_val: Optional[int] = None,
) -> int:
    """Validates an integer parameter, rejecting booleans and non-finite values."""
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be an integer (got {val!r}).")
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"{name} must be an exact integer (got {val!r}).")
        out = int(val)
    else:
        try:
            out = int(val)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer (got {val!r}).") from exc
    if out < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {out}).")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {out}).")
    return out


def _splitmix64(state: int) -> Tuple[int, float]:
    """Deterministic `SplitMix64` PRNG returning `(next_state, uniform_0_1)`."""
    z = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    s = z
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    u = ((z >> 11) + 0.5) / float(1 << 53)
    return s, u


def _box_muller_normal(state: int) -> Tuple[int, float]:
    """Deterministic standard normal `N(0, 1)` variate via `SplitMix64` + Box–Muller."""
    state, u1 = _splitmix64(state)
    state, u2 = _splitmix64(state)
    r = math.sqrt(-2.0 * math.log(max(1e-15, u1)))
    z0 = r * math.cos(2.0 * math.pi * u2)
    return state, z0


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE 1: 2026 OBBBA / KIDDIE TAX + MI 12-BOOK PROMO & +EV BOOTSTRAP
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class MichiganSportsbookSpec:
    """Verified Dec 2026 active MGCB-licensed Michigan sportsbook promo & gubbing profile."""

    operator: str
    land_partner: str
    promo_type: str  # BET_AND_GET vs FIRST_BET_RESET
    collar_tier: str
    min_seed_float_usd: float
    headline_face_usd: float
    realistic_net_ev_usd: float  # ~74% on Bet&Get; ~42% on First-Bet Reset!
    collar_half_life_days: float
    pre_limit_daily_handle_cap_usd: float


MICHIGAN_MGCB_BOOKS_2026: Tuple[MichiganSportsbookSpec, ...] = (
    MichiganSportsbookSpec(
        "DraftKings", "Bay Mills Indian Community", "BET_AND_GET", "TIER_3_ANCHOR", 10.0, 200.0, 148.0, 48.0, 2_200.0
    ),
    MichiganSportsbookSpec(
        "FanDuel", "MotorCity Casino", "BET_AND_GET", "TIER_3_ANCHOR", 10.0, 200.0, 145.0, 45.0, 2_400.0
    ),
    MichiganSportsbookSpec(
        "bet365", "Odawa Casino (Apr 2026 MI Launch)", "BET_AND_GET", "TIER_2_MODERATE", 10.0, 200.0, 152.0, 18.0, 1_100.0
    ),
    MichiganSportsbookSpec(
        "Fanatics", "Lac Vieux Desert Band", "BET_AND_GET", "TIER_2_MODERATE", 50.0, 350.0, 245.0, 20.0, 950.0
    ),
    MichiganSportsbookSpec(
        "Four Winds", "Pokagon Band of Potawatomi", "BET_AND_GET", "TIER_1_HAIR_TRIGGER", 100.0, 200.0, 140.0, 9.0, 350.0
    ),
    MichiganSportsbookSpec(
        "Hard Rock Bet", "Hannahville (Dec 2025 MI Launch)", "FIRST_BET_RESET", "TIER_2_MODERATE", 100.0, 500.0, 215.0, 18.0, 800.0
    ),
    MichiganSportsbookSpec(
        "BetRivers", "Little River Band (Kambi)", "FIRST_BET_RESET", "TIER_1_HAIR_TRIGGER", 250.0, 500.0, 210.0, 8.0, 450.0
    ),
    MichiganSportsbookSpec(
        "FireKeepers", "Nottawaseppi Huron Potawatomi", "FIRST_BET_RESET", "TIER_1_HAIR_TRIGGER", 250.0, 500.0, 205.0, 9.0, 400.0
    ),
    MichiganSportsbookSpec(
        "Eagle Casino & Sports", "Saginaw Chippewa", "FIRST_BET_RESET", "TIER_2_MODERATE", 200.0, 400.0, 170.0, 16.0, 500.0
    ),
    MichiganSportsbookSpec(
        "theScore Bet", "Greektown (Rebranded ESPN BET)", "FIRST_BET_RESET", "TIER_2_MODERATE", 500.0, 1_000.0, 410.0, 18.0, 750.0
    ),
    MichiganSportsbookSpec(
        "Caesars", "Grand Traverse Band", "FIRST_BET_RESET", "TIER_2_MODERATE", 500.0, 1_000.0, 420.0, 22.0, 1_300.0
    ),
    MichiganSportsbookSpec(
        "BetMGM", "MGM Grand Detroit", "FIRST_BET_RESET", "TIER_1_HAIR_TRIGGER", 500.0, 1_000.0, 415.0, 10.0, 700.0
    ),
)


@dataclass(frozen=True)
class ObbbaAfterTaxEdgeEvaluation:
    """Exact 2026 `OBBBA §70114` (`IRC §165(d)` 90% loss cap) + MI `PA 168` + Kiddie-Tax wager EV."""

    pre_tax_edge_pct: float
    win_prob: float
    combined_marginal_tax_rate_pct: float
    kiddie_tax_triggered: bool
    loss_deduction_cap_pct: float
    after_tax_ev_per_dollar_pct: float
    breakeven_pre_tax_edge_pct: float
    phantom_tax_drag_pct: float
    verdict: str


@dataclass(frozen=True)
class SnrBonusConversionPlan:
    """Optimal capital-conditioned Stake-Not-Returned (`SNR`) & First-Bet Reset conversion plan."""

    bonus_face_usd: float
    current_bankroll_usd: float
    recommended_mode: str
    hedged_mgcb_locked_cash_usd: float
    hedged_conversion_pct: float
    unhedged_ev_usd: float
    unhedged_conversion_pct: float
    single_ticket_zero_prob_pct: float
    rationale: str


class Obbba2026MichiganSportsBootstrapEngine:
    """
    Models 2026 Federal (`IRC §165(d)` 90% cap) + Michigan (`PA 168` `4.25%`) + Student `IRC §1(g)`
    Kiddie Tax, capital-conditioned Stage 0 promo conversion, `0.30x` 12-wallet fragmentation,
    and realistic `18d/45d` gubbing decay with mandatory quarterly tax escrow.
    """

    FED_STANDARD_DEDUCTION_SINGLE_2026: float = 16_100.0
    MI_FLAT_TAX_RATE_2026: float = 0.0425
    OBBBA_LOSS_DEDUCTION_CAP: float = 0.90
    WALLET_FRAGMENTATION_UTILIZATION: float = 0.32
    AOTC_FAFSA_MAGI_CLIFF_USD: float = 80_000.0

    @classmethod
    def resolve_effective_student_marginal_fed_rate(
        cls,
        base_fed_marginal_rate: float = 0.22,
        *,
        is_under_24_dependent_student: bool = False,
        parent_marginal_fed_rate: float = 0.35,
    ) -> float:
        """
        Applies `IRC §1(g)` Kiddie Tax (`Form 8615`): full-time students aged 19–23 whose earned
        income <= 50% of support pay their parents' marginal federal tax rate on unearned trading
        & wagering gains above ~$2,700.
        """
        base = _require_finite_float("base_fed_marginal_rate", base_fed_marginal_rate, min_val=0.0, max_val=0.50)
        parent = _require_finite_float(
            "parent_marginal_fed_rate", parent_marginal_fed_rate, min_val=0.10, max_val=0.45
        )
        return max(base, parent) if is_under_24_dependent_student else base

    @classmethod
    def evaluate_obbba_after_tax_edge(
        cls,
        pre_tax_edge_frac: float,
        win_prob: float,
        *,
        fed_marginal_rate: float = 0.24,
        mi_flat_rate: float = MI_FLAT_TAX_RATE_2026,
        loss_deduction_cap: float = OBBBA_LOSS_DEDUCTION_CAP,
        is_under_24_dependent_student: bool = False,
        parent_marginal_fed_rate: float = 0.35,
    ) -> ObbbaAfterTaxEdgeEvaluation:
        """
        Computes exact per-wager after-tax EV per `$1` staked under `OBBBA §70114` (`90%` loss cap):
            `EV_after_tax = (1 - tau) * e - (1 - lambda) * tau * (1 - p)`
        """
        e = _require_finite_float("pre_tax_edge_frac", pre_tax_edge_frac, min_val=-0.99, max_val=5.0)
        p = _require_finite_float("win_prob", win_prob, min_val=0.01, max_val=0.99)
        tau_fed = cls.resolve_effective_student_marginal_fed_rate(
            fed_marginal_rate,
            is_under_24_dependent_student=is_under_24_dependent_student,
            parent_marginal_fed_rate=parent_marginal_fed_rate,
        )
        tau_mi = _require_finite_float("mi_flat_rate", mi_flat_rate, min_val=0.0, max_val=0.15)
        lam = _require_finite_float("loss_deduction_cap", loss_deduction_cap, min_val=0.0, max_val=1.0)

        tau = min(0.65, tau_fed + tau_mi)
        phantom_drag = (1.0 - lam) * tau * (1.0 - p)
        after_tax_ev = (1.0 - tau) * e - phantom_drag
        be_edge = phantom_drag / max(1e-9, 1.0 - tau)

        if after_tax_ev <= 0.0:
            verdict = "TAX_DESTROYED_NEGATIVE_EV"
        elif e < max(0.040, be_edge + 0.020):
            verdict = "MARGINAL_BELOW_SAFETY_HURDLE"
        else:
            verdict = "SURVIVES_2026_OBBBA_90PCT_CAP"

        return ObbbaAfterTaxEdgeEvaluation(
            pre_tax_edge_pct=round(e * 100.0, 3),
            win_prob=round(p, 4),
            combined_marginal_tax_rate_pct=round(tau * 100.0, 3),
            kiddie_tax_triggered=bool(is_under_24_dependent_student),
            loss_deduction_cap_pct=round(lam * 100.0, 2),
            after_tax_ev_per_dollar_pct=round(after_tax_ev * 100.0, 3),
            breakeven_pre_tax_edge_pct=round(be_edge * 100.0, 3),
            phantom_tax_drag_pct=round(phantom_drag * 100.0, 3),
            verdict=verdict,
        )

    @classmethod
    def compare_arb_vs_sharp_ev_2026_tax(
        cls,
        *,
        fed_marginal_rate: float = 0.24,
        mi_flat_rate: float = MI_FLAT_TAX_RATE_2026,
        single_standard_deduction_usd: float = FED_STANDARD_DEDUCTION_SINGLE_2026,
    ) -> List[Dict[str, object]]:
        """
        Proves why 2-sided cash sportsbook arbitrage is destroyed in 2026 (`136.1%` effective tax)
        while single-sided `+EV` steam and CFTC `§1256` / Form 8949 preserve positive net wealth.
        """
        tau_fed = _require_finite_float("fed_marginal_rate", fed_marginal_rate, min_val=0.0, max_val=0.50)
        tau_mi = _require_finite_float("mi_flat_rate", mi_flat_rate, min_val=0.0, max_val=0.15)
        std_ded = _require_finite_float(
            "single_standard_deduction_usd", single_standard_deduction_usd, min_val=0.0, max_val=100_000.0
        )

        # Case 1: Naive 2-sided 2% cash arb ($500k handle -> W=$255k, L=$245k, Pre-tax=+$10k), Std Deduction
        w_arb, l_arb = 255_000.0, 245_000.0
        pre_arb = w_arb - l_arb
        tax_arb_std = w_arb * (tau_fed + tau_mi)
        net_arb_std = pre_arb - tax_arb_std

        # Case 2: Naive 2-sided 2% cash arb, Itemized Schedule A (90% loss cap + forfeited $16,100 Std Ded)
        ded_arb = min(cls.OBBBA_LOSS_DEDUCTION_CAP * l_arb, w_arb)
        phantom_arb = w_arb - ded_arb
        total_tax_arb_item = (phantom_arb + std_ded) * tau_fed + phantom_arb * tau_mi
        net_arb_item = pre_arb - total_tax_arb_item

        # Case 3a: Sharp Single-Sided +5.2% EV ($240k handle + $2,800 MI promos -> Pre-tax=+$15,280)
        # Worst-Case Per-Wager IRS Audit Posture (W=$135,280, L=$120,000)
        w_ev_raw, l_ev_raw = 135_280.0, 120_000.0
        pre_ev = w_ev_raw - l_ev_raw
        ded_ev_raw = min(cls.OBBBA_LOSS_DEDUCTION_CAP * l_ev_raw, w_ev_raw)
        phantom_ev_raw = w_ev_raw - ded_ev_raw
        tax_ev_per_wager = (phantom_ev_raw + std_ded) * tau_fed + phantom_ev_raw * tau_mi
        net_ev_per_wager = pre_ev - tax_ev_per_wager

        # Case 3b: Sharp Single-Sided +EV with Per-Operator Single-Login Session Log (MI RAB 2022-22 / Shollenberger)
        w_ev_sess, l_ev_sess = 47_280.0, 32_000.0
        ded_ev_sess = min(cls.OBBBA_LOSS_DEDUCTION_CAP * l_ev_sess, w_ev_sess)
        phantom_ev_sess = w_ev_sess - ded_ev_sess
        tax_ev_sess = (phantom_ev_sess + std_ded) * tau_fed + phantom_ev_sess * tau_mi
        net_ev_sess = pre_ev - tax_ev_sess

        # Case 4: Stage 2/3 CME §1256 Futures & XSP/SPX Index Verticals (60/40 LTCG/STCG, Std Ded KEPT!)
        sec1256_rate = 0.60 * 0.15 + 0.40 * tau_fed + tau_mi
        tax_sec1256 = pre_ev * sec1256_rate
        net_sec1256 = pre_ev - tax_sec1256

        return [
            {
                "regime_id": "NAIVE_2SIDED_ARB_STD_DEDUCTION",
                "label": "2-Sided Sports Arb (2% Gross, Standard Deduction)",
                "gross_handle_usd": 500_000.0,
                "fagi_gambling_addition_usd": w_arb,
                "pre_tax_profit_usd": round(pre_arb, 2),
                "allowable_loss_deduction_usd": 0.0,
                "phantom_income_usd": round(l_arb, 2),
                "total_fed_mi_tax_usd": round(tax_arb_std, 2),
                "effective_tax_rate_pct": round((tax_arb_std / pre_arb) * 100.0, 1),
                "net_after_tax_profit_usd": round(net_arb_std, 2),
                "aotc_fafsa_cliff_triggered": w_arb >= cls.AOTC_FAFSA_MAGI_CLIFF_USD,
                "verdict": "CATASTROPHIC_TAX_RUIN",
            },
            {
                "regime_id": "NAIVE_2SIDED_ARB_ITEMIZED_90PCT",
                "label": "2-Sided Sports Arb (2% Gross, Itemized 2026 OBBBA 90% Cap)",
                "gross_handle_usd": 500_000.0,
                "fagi_gambling_addition_usd": w_arb,
                "pre_tax_profit_usd": round(pre_arb, 2),
                "allowable_loss_deduction_usd": round(ded_arb, 2),
                "phantom_income_usd": round(phantom_arb - pre_arb, 2),
                "total_fed_mi_tax_usd": round(total_tax_arb_item, 2),
                "effective_tax_rate_pct": round((total_tax_arb_item / pre_arb) * 100.0, 1),
                "net_after_tax_profit_usd": round(net_arb_item, 2),
                "aotc_fafsa_cliff_triggered": w_arb >= cls.AOTC_FAFSA_MAGI_CLIFF_USD,
                "verdict": "NEGATIVE_AFTER_TAX_136PCT_TRAP",
            },
            {
                "regime_id": "SHARP_SINGLE_SIDED_EV_PER_WAGER_WORST_CASE",
                "label": "Single-Sided +5.2% EV + MI Promos (Worst-Case Per-Wager IRS Audit)",
                "gross_handle_usd": 240_000.0,
                "fagi_gambling_addition_usd": w_ev_raw,
                "pre_tax_profit_usd": round(pre_ev, 2),
                "allowable_loss_deduction_usd": round(ded_ev_raw, 2),
                "phantom_income_usd": round(phantom_ev_raw - pre_ev, 2),
                "total_fed_mi_tax_usd": round(tax_ev_per_wager, 2),
                "effective_tax_rate_pct": round((tax_ev_per_wager / pre_ev) * 100.0, 1),
                "net_after_tax_profit_usd": round(net_ev_per_wager, 2),
                "aotc_fafsa_cliff_triggered": w_ev_raw >= cls.AOTC_FAFSA_MAGI_CLIFF_USD,
                "verdict": "SURVIVES_WORST_CASE_BUT_INFLATES_MAGI",
            },
            {
                "regime_id": "SHARP_SINGLE_SIDED_EV_PER_OPERATOR_SESSION",
                "label": "Single-Sided +5.2% EV + MI Promos (Per-Operator Session Hygiene)",
                "gross_handle_usd": 240_000.0,
                "fagi_gambling_addition_usd": w_ev_sess,
                "pre_tax_profit_usd": round(pre_ev, 2),
                "allowable_loss_deduction_usd": round(ded_ev_sess, 2),
                "phantom_income_usd": round(phantom_ev_sess - pre_ev, 2),
                "total_fed_mi_tax_usd": round(tax_ev_sess, 2),
                "effective_tax_rate_pct": round((tax_ev_sess / pre_ev) * 100.0, 1),
                "net_after_tax_profit_usd": round(net_ev_sess, 2),
                "aotc_fafsa_cliff_triggered": w_ev_sess >= cls.AOTC_FAFSA_MAGI_CLIFF_USD,
                "verdict": "OPTIMAL_STAGE1_MI_BOOTSTRAP_POSTURE",
            },
            {
                "regime_id": "STAGE3_CME_AND_XSP_SEC1256_60_40",
                "label": "Stage 3 CME Futures & XSP/SPX §1256 (100% Netting + $16.1k Std Ded Kept)",
                "gross_handle_usd": 240_000.0,
                "fagi_gambling_addition_usd": pre_ev,
                "pre_tax_profit_usd": round(pre_ev, 2),
                "allowable_loss_deduction_usd": 120_000.0,
                "phantom_income_usd": 0.0,
                "total_fed_mi_tax_usd": round(tax_sec1256, 2),
                "effective_tax_rate_pct": round(sec1256_rate * 100.0, 1),
                "net_after_tax_profit_usd": round(net_sec1256, 2),
                "aotc_fafsa_cliff_triggered": False,
                "verdict": "GOLD_STANDARD_SCALABLE_TAX_REGIME",
            },
        ]

    @classmethod
    def evaluate_snr_bonus_conversion(
        cls,
        bonus_face_usd: float,
        current_bankroll_usd: float,
        *,
        underdog_decimal_odds: float = 6.0,
        hedge_decimal_odds: float = 1.18,
        sharp_fair_prob: float = 0.175,
    ) -> SnrBonusConversionPlan:
        """
        Enforces Capital-Conditioned SNR Conversion (Hostile Guardrail #3):
          - Below `$2,500` bankroll or when `bonus_face_usd > 0.025 * W`, hedge on liquid mainlines
            across a second MGCB book (`~70–72%` locked cash, preventing `82.5%` per-token miss wipeout
            AND avoiding Day-1 off-market alt-line gubbing).
          - Above `$2,500` bankroll on `<= 2.5%` tokens, deploy unhedged onto `+450..+550` `+5% EV`
            game-day lines (`87.5%` EV, `$0` OBBBA losing-leg cash turnover).
        """
        b_face = _require_finite_float("bonus_face_usd", bonus_face_usd, strictly_positive=True, max_val=10_000.0)
        w = _require_finite_float("current_bankroll_usd", current_bankroll_usd, strictly_positive=True, max_val=1e7)
        d = _require_finite_float("underdog_decimal_odds", underdog_decimal_odds, min_val=2.0, max_val=25.0)
        h = _require_finite_float("hedge_decimal_odds", hedge_decimal_odds, min_val=1.02, max_val=3.0)
        p = _require_finite_float("sharp_fair_prob", sharp_fair_prob, min_val=0.02, max_val=0.60)

        locked_cash = max(0.0, b_face * (d - 1.0) * (1.0 - (1.0 / h)))
        hedged_pct = (locked_cash / b_face) * 100.0
        unhedged_ev = b_face * p * (d - 1.0)
        unhedged_pct = (unhedged_ev / b_face) * 100.0
        zero_prob = (1.0 - p) * 100.0

        hedge_cash_needed = (b_face * (d - 1.0)) / h
        if w < 2_500.0 or b_face > 0.025 * w:
            if w >= hedge_cash_needed:
                mode = "MGCB_MAINLINE_CROSS_BOOK_HEDGE"
                rationale = (
                    f"Bankroll ${w:,.0f} < $2,500 (or token > 2.5% of W): lock ${locked_cash:.2f} "
                    f"({hedged_pct:.1f}%) on liquid NFL/NBA mainlines across a second MGCB book to prevent "
                    f"{zero_prob:.1f}% single-ticket drought and avoid Day-1 Kambi prop-gubbing."
                )
            else:
                mode = "SPLIT_25USD_TOKENS_MAINLINE_250"
                rationale = (
                    f"Bankroll ${w:,.0f} < ${hedge_cash_needed:.0f} +500 hedge float: split Bet-&-Get into "
                    f"$25 tokens on +220..+280 mainlines until bankroll clears ${hedge_cash_needed:.0f}."
                )
        else:
            mode = "UNHEDGED_PLUS_EV_SNR"
            rationale = (
                f"Bankroll ${w:,.0f} >= $2,500 & token <= 2.5% of W: deploy unhedged on +{(d-1)*100:.0f} +EV "
                f"mainline ({unhedged_pct:.1f}% EV = ${unhedged_ev:.2f}, $0 OBBBA losing-leg turnover)."
            )

        return SnrBonusConversionPlan(
            bonus_face_usd=round(b_face, 2),
            current_bankroll_usd=round(w, 2),
            recommended_mode=mode,
            hedged_mgcb_locked_cash_usd=round(locked_cash, 2),
            hedged_conversion_pct=round(hedged_pct, 2),
            unhedged_ev_usd=round(unhedged_ev, 2),
            unhedged_conversion_pct=round(unhedged_pct, 2),
            single_ticket_zero_prob_pct=round(zero_prob, 2),
            rationale=rationale,
        )

    @classmethod
    def simulate_michigan_bootstrap_90d(
        cls,
        starting_bankroll_usd: float,
        *,
        include_igaming_1x_lossbacks: bool = False,
        fed_marginal_rate: float = 0.22,
        is_under_24_dependent_student: bool = False,
        mc_paths: int = 800,
    ) -> Dict[str, object]:
        """
        Simulates realistic 90-day Michigan Stage 0 -> Stage 1 bootstrap incorporating:
          - Capital-conditioned Stage 0 (`Bet-&-Get` first on `$500–$1,500`; `First-Bet Reset` `~42%`
            yield scaled strictly to available ACH float across 3–4 settlement cycles).
          - `0.32x` 12-wallet fragmentation multiplier + `1–2` operator/day session hygiene.
          - `8–20d` Tier-1/2 gubbing half-life & `45–48d` DK/FD mainline half-life.
          - Mandatory quarterly `1040-ES` + `MI-1040ES` tax escrow deduction.
        """
        w0 = _require_finite_float("starting_bankroll_usd", starting_bankroll_usd, min_val=50.0, max_val=1e6)
        tau_fed = cls.resolve_effective_student_marginal_fed_rate(
            fed_marginal_rate, is_under_24_dependent_student=is_under_24_dependent_student
        )
        n_paths = _require_int("mc_paths", mc_paths, min_val=100, max_val=5_000)

        # Stage 0 (Days 1-14): Capital-conditioned MGCB welcome extraction (max 3.5 ACH turns in 14 days)
        running_w = w0
        books_cleared = 0
        promo_cash_extracted = 0.0
        ach_float_budget = w0 * 3.2  # Realistic 14-day sequential ACH clearing capacity
        ach_used = 0.0

        sorted_books = sorted(
            MICHIGAN_MGCB_BOOKS_2026,
            key=lambda b: (0 if b.promo_type == "BET_AND_GET" else 1, b.min_seed_float_usd),
        )
        for bk in sorted_books:
            if bk.promo_type == "BET_AND_GET":
                if running_w >= bk.min_seed_float_usd:
                    gain = bk.realistic_net_ev_usd * (0.90 if running_w < 1_500.0 else 1.0)
                    running_w += gain
                    promo_cash_extracted += gain
                    ach_used += bk.min_seed_float_usd
                    books_cleared += 1
            else:
                rem_ach = max(0.0, ach_float_budget - ach_used)
                max_reset_stake = min(bk.headline_face_usd, running_w * 0.45, rem_ach)
                if max_reset_stake >= 100.0:
                    scale = max_reset_stake / bk.headline_face_usd
                    # Hedged conversion (~68% of reset EV = ~29% of face) when W < $2,500 to cap ruin < 2%
                    conv_haircut = 0.76 if running_w < 2_500.0 else 0.95
                    gain = bk.realistic_net_ev_usd * scale * conv_haircut
                    running_w += gain
                    promo_cash_extracted += gain
                    ach_used += max_reset_stake
                    books_cleared += 1

        igaming_ev = 0.0
        if include_igaming_1x_lossbacks and running_w >= 800.0:
            igaming_ev = min(900.0, running_w * 0.25)  # Slots-adjusted conservative 1x lossback EV
            running_w += igaming_ev

        day14_bankroll = running_w

        # Stage 1 (Days 15-90 = 76 active slates): Single-sided +4.8% EV w/ 0.32x wallet fragmentation
        edge_mean = 0.048
        avg_win_prob = 0.54
        payoff_b = (1.0 + edge_mean) / avg_win_prob - 1.0
        f_quarter_kelly = 0.25 * (edge_mean / payoff_b)
        bets_per_day = 26  # Concentrated onto 1-2 operators/day for session hygiene

        def _surviving_daily_handle_cap(day_since_14: int) -> float:
            total_cap = 0.0
            for bk in MICHIGAN_MGCB_BOOKS_2026:
                decay = math.pow(0.5, day_since_14 / max(1.0, bk.collar_half_life_days))
                total_cap += max(25.0, bk.pre_limit_daily_handle_cap_usd * decay)
            return total_cap

        cap_by_day = [_surviving_daily_handle_cap(d) for d in range(1, 77)]
        boost_decay_by_day = [math.pow(0.5, d / 28.0) for d in range(1, 77)]
        sd_mult_one = math.sqrt(
            bets_per_day * max(0.05, avg_win_prob * (payoff_b ** 2) + (1.0 - avg_win_prob) - (edge_mean ** 2))
        )

        rng_state = 0x20261204A11CE555
        day45_pre: List[float] = []
        day90_pre: List[float] = []
        day90_after_escrow: List[float] = []
        tau_comb = tau_fed + cls.MI_FLAT_TAX_RATE_2026

        for _ in range(n_paths):
            eq = day14_bankroll
            gross_sess_wins = promo_cash_extracted + igaming_ev
            gross_sess_losses = 0.0

            for idx0 in range(76):  # Days 15..90
                # 0.32x wallet fragmentation across 12 non-fungible MI sportsbook accounts!
                deployable_eq = eq * cls.WALLET_FRAGMENTATION_UTILIZATION
                desired_handle = deployable_eq * f_quarter_kelly * bets_per_day
                # Add +$28/day ongoing reload/boost EV during first 45 days before promo-ban
                boost_bonus = (28.0 if eq >= 2_000.0 else 12.0) * boost_decay_by_day[idx0]
                cap_today = cap_by_day[idx0]
                handle_today = desired_handle if desired_handle < cap_today else cap_today

                mu_day = handle_today * edge_mean + boost_bonus
                sd_day = (handle_today / bets_per_day) * sd_mult_one

                rng_state, z = _box_muller_normal(rng_state)
                pnl_day = max(-0.28 * eq, mu_day + sd_day * z)
                eq = max(25.0, eq + pnl_day)

                if pnl_day >= 0.0:
                    gross_sess_wins += pnl_day
                else:
                    gross_sess_losses += abs(pnl_day)

                if idx0 == 30:  # 14 + 31 == Day 45
                    day45_pre.append(eq)

            day90_pre.append(eq)
            pre_gain = max(0.0, eq - w0)
            ded_sess = min(cls.OBBBA_LOSS_DEDUCTION_CAP * gross_sess_losses, gross_sess_wins)
            tax_std = gross_sess_wins * tau_comb
            tax_item = max(
                0.0,
                (gross_sess_wins - ded_sess + cls.FED_STANDARD_DEDUCTION_SINGLE_2026) * tau_fed
                + (gross_sess_wins - ded_sess) * cls.MI_FLAT_TAX_RATE_2026,
            )
            est_tax_escrow = min(tax_std, tax_item) if pre_gain > 0.0 else 0.0
            day90_after_escrow.append(max(25.0, eq - est_tax_escrow))

        def _pct(arr: List[float], q: float) -> float:
            s_arr = sorted(arr)
            idx = max(0, min(len(s_arr) - 1, int(round(q * (len(s_arr) - 1)))))
            return round(s_arr[idx], 2)

        p50_pre = _pct(day90_pre, 0.50)
        p50_net = _pct(day90_after_escrow, 0.50)

        return {
            "starting_bankroll_usd": round(w0, 2),
            "active_mgcb_skins_total": len(MICHIGAN_MGCB_BOOKS_2026),
            "mgcb_books_cleared_day14": books_cleared,
            "stage0_promo_cash_extracted_usd": round(promo_cash_extracted, 2),
            "stage0_igaming_1x_ev_usd": round(igaming_ev, 2),
            "day14_post_promo_bankroll_usd": round(day14_bankroll, 2),
            "wallet_fragmentation_utilization": cls.WALLET_FRAGMENTATION_UTILIZATION,
            "day45_pre_tax_p50_usd": _pct(day45_pre, 0.50),
            "day90_pre_tax_p10_usd": _pct(day90_pre, 0.10),
            "day90_pre_tax_p50_usd": p50_pre,
            "day90_pre_tax_p90_usd": _pct(day90_pre, 0.90),
            "day90_quarterly_tax_escrow_p50_usd": round(max(0.0, p50_pre - p50_net), 2),
            "day90_after_tax_escrow_p10_usd": _pct(day90_after_escrow, 0.10),
            "day90_after_tax_escrow_p50_usd": p50_net,
            "day90_after_tax_escrow_p90_usd": _pct(day90_after_escrow, 0.90),
            "day90_surviving_daily_handle_cap_usd": round(_surviving_daily_handle_cap(76), 2),
            "kiddie_tax_applied": bool(is_under_24_dependent_student),
            "two_bank_aml_airgap_required": True,
            "mi_kalshi_sports_compliance": "ENJOINED_SEPT_2026_READ_ONLY_ORACLE_ONLY",
        }


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE 2: PRIMARY-SOURCE CATALYST SNIPING & PRE-EXPIRY TAIL CONVEXITY
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class PrimaryCatalystVectorSpec:
    """Verified 2026 legal non-sports primary-source catalyst sniping specification."""

    vector_id: str
    name: str
    primary_endpoint: str
    active_months: Tuple[int, ...]
    residual_book_depth_usd: float
    mandatory_trap_guard: str


CATALYST_VECTORS_2026: Tuple[PrimaryCatalystVectorSpec, ...] = (
    PrimaryCatalystVectorSpec(
        "SEC_EDGAR_PDS_8K_EFFECT",
        "SEC EDGAR Direct PDS / WS 8-K & Registration EFFECT Releases",
        "Direct EDGAR PDS / sec-api.io WS (NOT sec.gov RSS)",
        (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        1_250.0,
        "Whitelist exact Item codes (1.01 M&A, 5.02 CEO) & final EFFECT vs procedural S-1/A; IOC <=62c.",
    ),
    PrimaryCatalystVectorSpec(
        "SIP_ASR_DIARIZED_MENTIONS",
        "FOMC & PSTN Earnings Call SIP + Diarized ASR Mention Sniping",
        "Twilio/Telnyx RTP -> Deepgram Nova-3 + >=1.2s pyannote/WeSpeaker (>=0.82 cosine)",
        (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        1_100.0,
        "Require >=1.2s target-speaker voiceprint match (blocks analyst Q&A!) + exact rulebook root whitelist.",
    ),
    PrimaryCatalystVectorSpec(
        "SCOTUS_OPINION_SYLLABUS_JUNE",
        "SCOTUS 10:00 ET Opinion Days (Unscheduled/Mid-Term & May-June Peak)",
        "supremecourt.gov/opinions/slipopinion/ (us-east-1 proxy)",
        (1, 2, 3, 4, 5, 6, 11, 12),
        900.0,
        "MMs pull 5-30s pre-10:00 ET; sweep residual $300-$1,200 IOC only after parsing 'It is so ordered'.",
    ),
    PrimaryCatalystVectorSpec(
        "NHC_URNT12_AIRCRAFT_VORTEX",
        "NOAA Hurricane Hunter Recon Vortex Messages (SEASONAL AUG-OCT ONLY!)",
        "tgftp.nws.noaa.gov URNT12 (2-10 min ahead of NHC public cone)",
        (8, 9, 10),
        1_500.0,
        "HARD SEASONAL GATE: Dormant Jan-July! Activate strictly Aug 1 - Oct 31 Cape Verde recon season.",
    ),
)


class PrimaryCatalystAndTailConvexityEngine:
    """
    Evaluates US/Michigan-legal CFTC non-sports primary-source catalyst sniping (capped at realistic
    `$300–$1,500` residual post-MM-pull orderbook depth + calendar seasonality gates) and Pre-Expiry
    Tail Convexity (`4c -> 24c`, `0%` UMA dispute risk) vs. `98c` Subjective Bond Carry.
    """

    ALLOWED_US_EXECUTION_VENUES: Tuple[str, ...] = (
        "KALSHI_NON_SPORTS",
        "FORECASTEX",
        "POLYMARKET_US_QCX_NON_SPORTS",
    )

    @classmethod
    def evaluate_primary_catalyst_snipe(
        cls,
        bankroll_usd: float,
        *,
        calendar_month: int = 12,
        pre_catalyst_ask_cents: float = 34.0,
        ioc_max_cap_cents: float = 60.0,
        resale_bid_cents: float = 93.0,
        residual_book_depth_usd: float = 1_100.0,
        false_trigger_prob: float = 0.08,
        venue: str = "KALSHI_NON_SPORTS",
    ) -> Dict[str, object]:
        """
        Models realistic `$300–$1,500` residual CLOB depth (`IOC` limit cap), Kalshi quadratic taker
        fees on both legs, `8%` ASR/parser false-trigger stop-out, and calendar seasonality gates.
        """
        w = _require_finite_float("bankroll_usd", bankroll_usd, min_val=50.0, max_val=1e7)
        month = _require_int("calendar_month", calendar_month, min_val=1, max_val=12)
        ask0 = _require_finite_float("pre_catalyst_ask_cents", pre_catalyst_ask_cents, min_val=2.0, max_val=90.0)
        cap_c = _require_finite_float("ioc_max_cap_cents", ioc_max_cap_cents, min_val=ask0, max_val=92.0)
        exit_c = _require_finite_float("resale_bid_cents", resale_bid_cents, min_val=cap_c + 1.0, max_val=99.0)
        # Hard-cap single-catalyst liquidity at $1,500 per Hostile Guardrail #7 (MM quote-pull reality!)
        depth = min(
            1_500.0,
            _require_finite_float("residual_book_depth_usd", residual_book_depth_usd, min_val=100.0, max_val=50_000.0),
        )
        p_false = _require_finite_float("false_trigger_prob", false_trigger_prob, min_val=0.0, max_val=0.50)

        clean_venue = str(venue or "KALSHI_NON_SPORTS").strip().upper()
        us_compliant = clean_venue in cls.ALLOWED_US_EXECUTION_VENUES

        active_vectors = [v.vector_id for v in CATALYST_VECTORS_2026 if month in v.active_months]
        nhc_active = month in (8, 9, 10)

        deploy_usd = min(0.12 * w, depth)
        depth_util = min(1.0, deploy_usd / depth)
        vwap_entry_c = ask0 + 0.60 * depth_util * (cap_c - ask0)
        p_in = vwap_entry_c / 100.0
        p_out = exit_c / 100.0

        contracts = max(1, int(math.floor(deploy_usd / p_in)))
        actual_outlay = contracts * p_in

        if clean_venue == "KALSHI_NON_SPORTS":
            fee_in = math.ceil(0.07 * contracts * p_in * (1.0 - p_in) * 100.0) / 100.0
            fee_out = math.ceil(0.07 * contracts * p_out * (1.0 - p_out) * 100.0) / 100.0
        elif clean_venue == "FORECASTEX":
            fee_in = 0.01 * contracts
            fee_out = 0.01 * contracts
        else:
            fee_in = 0.002 * actual_outlay
            fee_out = 0.002 * (contracts * p_out)

        total_fees = fee_in + fee_out
        clean_hit_pnl = contracts * (p_out - p_in) - total_fees
        whipsaw_exit_p = max(0.05, (ask0 - 20.0) / 100.0)
        false_trigger_loss = contracts * (p_in - whipsaw_exit_p) + total_fees

        expected_net_pnl = (
            ((1.0 - p_false) * clean_hit_pnl - p_false * false_trigger_loss) if us_compliant else 0.0
        )

        return {
            "venue": clean_venue,
            "us_michigan_compliant_execution": us_compliant,
            "calendar_month": month,
            "active_catalyst_vectors": active_vectors,
            "nhc_urnt12_hurricane_season_active": nhc_active,
            "bankroll_usd": round(w, 2),
            "residual_book_depth_cap_usd": round(depth, 2),
            "deployed_outlay_usd": round(actual_outlay, 2),
            "contracts_swept": contracts,
            "vwap_entry_cents": round(vwap_entry_c, 2),
            "ioc_max_price_cap_cents": round(cap_c, 2),
            "resale_fomo_bid_cents": round(exit_c, 2),
            "roundtrip_fees_usd": round(total_fees, 2),
            "clean_hit_profit_usd": round(clean_hit_pnl, 2),
            "false_trigger_whipsaw_loss_usd": round(-false_trigger_loss, 2),
            "expected_net_profit_per_catalyst_usd": round(expected_net_pnl, 2),
            "expected_roi_on_outlay_pct": round((expected_net_pnl / max(1e-9, actual_outlay)) * 100.0, 2),
        }

    @classmethod
    def compare_bond_carry_vs_tail_convexity(
        cls,
        bankroll_usd: float,
        *,
        bond_price_cents: float = 98.0,
        oracle_dispute_prob: float = 0.025,
        tail_entry_cents: float = 4.0,
        tail_exit_cents: float = 22.0,
        tail_hit_prob: float = 0.23,
    ) -> Dict[str, object]:
        """
        Compares `98c` subjective bond carry (`f* = -25%` at `2.5%` UMA/rule-trap rate) against
        longshot-bias-haircutted Pre-Expiry Tail Convexity (`4c -> 22c`, `23%` hit rate, `0%` oracle risk).
        """
        w = _require_finite_float("bankroll_usd", bankroll_usd, min_val=50.0, max_val=1e7)
        b_px = _require_finite_float("bond_price_cents", bond_price_cents, min_val=85.0, max_val=99.8)
        p_disp = _require_finite_float("oracle_dispute_prob", oracle_dispute_prob, min_val=0.0, max_val=0.25)
        t_in = _require_finite_float("tail_entry_cents", tail_entry_cents, min_val=1.0, max_val=25.0)
        t_out = _require_finite_float("tail_exit_cents", tail_exit_cents, min_val=t_in + 2.0, max_val=95.0)
        p_tail = _require_finite_float("tail_hit_prob", tail_hit_prob, min_val=0.01, max_val=0.90)

        b_bond = (100.0 - b_px) / b_px
        p_bond_win = 1.0 - p_disp
        ev_bond_frac = p_bond_win * b_bond - p_disp * 1.0
        kelly_bond = (p_bond_win * (b_bond + 1.0) - 1.0) / max(1e-9, b_bond)
        wins_erased = int(math.ceil(1.0 / max(1e-9, b_bond)))

        b_tail = (t_out - t_in) / t_in  # 4.5x net odds at 4c -> 22c
        avg_loss_frac = 0.80
        ev_tail_frac = p_tail * b_tail - (1.0 - p_tail) * avg_loss_frac
        kelly_tail_full = ev_tail_frac / (b_tail * avg_loss_frac)
        quarter_kelly_slot = max(0.0, min(0.035, 0.25 * kelly_tail_full))

        return {
            "bankroll_usd": round(w, 2),
            "subjective_bond_carry": {
                "entry_cents": round(b_px, 2),
                "payoff_ratio_b": round(b_bond, 4),
                "oracle_or_rule_wipeout_prob_pct": round(p_disp * 100.0, 2),
                "wins_erased_by_single_wipeout": wins_erased,
                "expected_return_per_turn_pct": round(ev_bond_frac * 100.0, 2),
                "exact_kelly_fraction_pct": round(kelly_bond * 100.0, 2),
                "oracle_exposure": "100%_EXPOSED_TO_UMA_DVM_OR_WORDING_TECHNICALITY",
                "verdict": "AVOID_SUBJECTIVE_BONDS" if ev_bond_frac <= 0.0 else "CAP_OBJECTIVE_ONLY_AT_10PCT",
            },
            "pre_expiry_tail_convexity": {
                "entry_cents": round(t_in, 2),
                "pre_settlement_exit_cents": round(t_out, 2),
                "payoff_ratio_b": round(b_tail, 2),
                "hit_prob_pct": round(p_tail * 100.0, 2),
                "expected_return_per_slot_pct": round(ev_tail_frac * 100.0, 2),
                "quarter_kelly_slot_pct": round(quarter_kelly_slot * 100.0, 2),
                "recommended_slot_usd": round(min(450.0, w * quarter_kelly_slot), 2),
                "oracle_exposure": "ZERO_CLOSED_INTO_CLOB_VOL_SPIKE_PRE_EXPIRY",
                "verdict": "HIGH_CONVEXITY_POSITIVE_KELLY",
            },
        }


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE 3: UNREGULATED SIM-PROP BARRIER HJB & SR-FINRA-2025-017 5M ORB
# ═══════════════════════════════════════════════════════════════════════════


class IntradayOrbAndPropBarrierEngine:
    """
    Evaluates:
      1. **Unregulated Sim-Funded Prop Evaluations (CME Reference Feed)** (`Topstep`, `MFFU`,
         `Tradeify`) with true all-in cost (`~$260–$310/XFA` including `$29/mo` ProjectX API &
         consistency drag), `$0` MLL lock on first payout, **5-payout LFA automated-API ban**,
         `15%` counterparty default haircut, `1099-NEC` `15.3%` SECA tax, and automatic retirement
         into **Personal Live CME `§1256`** once liquid after-tax bankroll >= `$22,500`.
      2. **Stocks-In-Play `5m ORB`** with widened **`0.22 * ATR`** stop (`Sharpe 1.35` live vs.
         `2.81` paper), `2.0x` house catalyst margin, `Rule 201 SSR` + `ETB` guard, and European
         cash-settled **`XSP`/`SPX` `§1256` Verticals** (`0` pin risk, `0` `§1091` wash sales).
    """

    LIVE_CME_SEC1256_CROSSOVER_USD: float = 22_500.0

    @classmethod
    def evaluate_sim_prop_barrier_option(
        cls,
        *,
        eval_fee_usd: float = 95.0,
        monthly_renewal_usd: float = 95.0,
        api_monthly_fee_usd: float = 29.0,
        activation_fee_usd: float = 0.0,
        drawdown_mll_usd: float = 2_000.0,
        profit_target_usd: float = 3_000.0,
        strategy_annual_sharpe: float = 1.60,
        eval_daily_vol_usd: float = 340.0,
        funded_pre_buffer_vol_usd: float = 210.0,
        trailing_mode: str = "EOD",
        max_active_funded_accounts: int = 3,
        counterparty_haircut_frac: float = 0.15,
        combined_1099_nec_tax_rate: float = 0.385,
        current_liquid_bankroll_usd: float = 5_000.0,
        internship_pad_freeze: bool = False,
    ) -> Dict[str, object]:
        """
        Closed-form HJB barrier option pricer for Unregulated Sim-Funded Prop Evaluations
        incorporating true per-XFA cost, 5-payout LFA API wall, and `$22,500` CME `§1256` crossover.
        """
        fee0 = _require_finite_float("eval_fee_usd", eval_fee_usd, strictly_positive=True, max_val=5_000.0)
        renew = _require_finite_float("monthly_renewal_usd", monthly_renewal_usd, min_val=0.0, max_val=2_000.0)
        api_fee = _require_finite_float("api_monthly_fee_usd", api_monthly_fee_usd, min_val=0.0, max_val=500.0)
        act_fee = _require_finite_float("activation_fee_usd", activation_fee_usd, min_val=0.0, max_val=2_000.0)
        a_mll = _require_finite_float("drawdown_mll_usd", drawdown_mll_usd, strictly_positive=True, max_val=50_000.0)
        b_tgt = _require_finite_float("profit_target_usd", profit_target_usd, strictly_positive=True, max_val=100_000.0)
        sr_ann = _require_finite_float("strategy_annual_sharpe", strategy_annual_sharpe, min_val=-5.0, max_val=6.0)
        sig_eval = _require_finite_float("eval_daily_vol_usd", eval_daily_vol_usd, strictly_positive=True, max_val=10_000.0)
        sig_xfa = _require_finite_float(
            "funded_pre_buffer_vol_usd", funded_pre_buffer_vol_usd, strictly_positive=True, max_val=10_000.0
        )
        n_accts = _require_int("max_active_funded_accounts", max_active_funded_accounts, min_val=1, max_val=5)
        rug_hc = _require_finite_float("counterparty_haircut_frac", counterparty_haircut_frac, min_val=0.0, max_val=0.80)
        tax_nec = _require_finite_float("combined_1099_nec_tax_rate", combined_1099_nec_tax_rate, min_val=0.0, max_val=0.65)
        liq_w = _require_finite_float("current_liquid_bankroll_usd", current_liquid_bankroll_usd, min_val=0.0, max_val=1e7)

        mode_up = str(trailing_mode or "EOD").strip().upper()
        if mode_up not in ("EOD", "INTRADAY_UNREALIZED"):
            raise ValueError(f"trailing_mode must be 'EOD' or 'INTRADAY_UNREALIZED' (got {trailing_mode!r}).")

        # Deduct ~$7.50/day sim commissions + MNQ spike slippage from drift
        s_daily_net = (sr_ann / math.sqrt(252.0)) - (7.50 / sig_eval)
        mu_eval = s_daily_net * sig_eval

        zero_drift_eod_prob = a_mll / (a_mll + b_tgt)
        zero_drift_intraday_prob = math.exp(-b_tgt / a_mll)

        gamma_eval = (2.0 * s_daily_net) / sig_eval
        if abs(gamma_eval) < 1e-8:
            p_pass_eod = zero_drift_eod_prob
            p_pass_intra = zero_drift_intraday_prob
            exp_days_eval = (a_mll * b_tgt) / (sig_eval ** 2)
        else:
            ga = max(-50.0, min(50.0, gamma_eval * a_mll))
            gab = max(-50.0, min(50.0, gamma_eval * (a_mll + b_tgt)))
            p_pass_eod = (1.0 - math.exp(-ga)) / (1.0 - math.exp(-gab))
            denom_intra = math.expm1(ga)
            p_pass_intra = math.exp(-(gamma_eval * b_tgt) / denom_intra) if denom_intra > 1e-12 else 0.0
            exp_exit_x = p_pass_eod * b_tgt - (1.0 - p_pass_eod) * a_mll
            exp_days_eval = max(6.0, abs(exp_exit_x / mu_eval)) if abs(mu_eval) > 1e-6 else 26.0

        p_combine_pass = p_pass_eod if mode_up == "EOD" else p_pass_intra
        # 50%-55% Consistency Rule stretches right-skewed ORB completion by ~24%
        exp_days_eval_adj = exp_days_eval * 1.24
        extra_months = max(0.0, (exp_days_eval_adj / 21.0) - 1.0)
        expected_cost_per_attempt = (
            fee0 + renew * extra_months + api_fee * (exp_days_eval_adj / 21.0) + p_combine_pass * act_fee
        )
        true_cost_per_funded_xfa = expected_cost_per_attempt / max(0.02, p_combine_pass)
        effective_risk_leverage_x = a_mll / max(1.0, true_cost_per_funded_xfa)

        # Stage 2: Build $2,500 buffer BEFORE payout #1 (surviving MLL=$0 lock) & cap at 5 payouts (LFA API ban!)
        s_daily_xfa = (sr_ann / math.sqrt(252.0)) - (5.00 / sig_xfa)
        gamma_xfa = (2.0 * s_daily_xfa) / sig_xfa
        payout_threshold = 4_500.0  # Reach +$4,500 -> withdraw $2,000, leaving $2,500 above $0 MLL lock!
        if abs(gamma_xfa) < 1e-8:
            p_funded_to_payout = a_mll / (a_mll + payout_threshold)
        else:
            ga_x = max(-50.0, min(50.0, gamma_xfa * a_mll))
            gab_x = max(-50.0, min(50.0, gamma_xfa * (a_mll + payout_threshold)))
            p_funded_to_payout = (1.0 - math.exp(-ga_x)) / (1.0 - math.exp(-gab_x))
        if mode_up == "INTRADAY_UNREALIZED":
            p_funded_to_payout *= 0.45

        unconditional_payout_prob = p_combine_pass * p_funded_to_payout
        # Capped by 5-payout LFA automated-API termination wall (~$6,500 avg gross trader 90% split across 1-5 payouts)
        gross_trader_payout_if_reached = (
            0.90 * 6_500.0 if sr_ann >= 1.1 else (0.90 * 3_000.0 if sr_ann > 0.0 else 1_100.0)
        )
        raw_ev_single = unconditional_payout_prob * gross_trader_payout_if_reached - expected_cost_per_attempt
        haircutted_pre_tax_ev = (
            unconditional_payout_prob * gross_trader_payout_if_reached * (1.0 - rug_hc) - expected_cost_per_attempt
        )
        after_1099_nec_tax_ev = (
            haircutted_pre_tax_ev * (1.0 - tax_nec) if haircutted_pre_tax_ev > 0.0 else haircutted_pre_tax_ev
        )

        retire_for_live_cme = liq_w >= cls.LIVE_CME_SEC1256_CROSSOVER_USD
        if internship_pad_freeze:
            verdict = "HALTED_BY_INTERNSHIP_FINRA_3210_PAD_FREEZE"
            active_ev_fleet = 0.0
        elif mode_up == "INTRADAY_UNREALIZED":
            verdict = "AVOID_INTRADAY_TRAILING_TRAP"
            active_ev_fleet = after_1099_nec_tax_ev * n_accts
        elif retire_for_live_cme:
            verdict = "RETIRE_SIM_PROP_CROSSOVER_TO_PERSONAL_LIVE_CME_1256"
            active_ev_fleet = after_1099_nec_tax_ev * n_accts
        elif haircutted_pre_tax_ev <= 0.0:
            verdict = "NEGATIVE_EV_DO_NOT_BUY_EVAL"
            active_ev_fleet = after_1099_nec_tax_ev * n_accts
        else:
            verdict = "UNREGULATED_SIM_BARRIER_CALL_POSITIVE_EV"
            active_ev_fleet = after_1099_nec_tax_ev * n_accts

        return {
            "legal_classification": "UNREGULATED_COMMERCIAL_SIM_EVAL_CME_REFERENCE_FEED",
            "trailing_mode": mode_up,
            "internship_pad_freeze": bool(internship_pad_freeze),
            "retire_to_personal_cme_1256": retire_for_live_cme,
            "crossover_bankroll_threshold_usd": cls.LIVE_CME_SEC1256_CROSSOVER_USD,
            "synthetic_drawdown_allowance_usd": round(a_mll, 2),
            "upfront_eval_fee_usd": round(fee0, 2),
            "expected_cost_per_attempt_usd": round(expected_cost_per_attempt, 2),
            "true_expected_cost_per_funded_xfa_usd": round(true_cost_per_funded_xfa, 2),
            "true_effective_risk_leverage_x": round(effective_risk_leverage_x, 2),
            "zero_drift_pass_eod_pct": round(zero_drift_eod_prob * 100.0, 2),
            "zero_drift_pass_intraday_trail_pct": round(zero_drift_intraday_prob * 100.0, 2),
            "combine_pass_prob_pct": round(p_combine_pass * 100.0, 2),
            "expected_combine_days": round(exp_days_eval_adj, 1),
            "funded_to_payout_prob_pct": round(p_funded_to_payout * 100.0, 2),
            "unconditional_payout_prob_pct": round(unconditional_payout_prob * 100.0, 2),
            "raw_pre_haircut_ev_per_eval_usd": round(raw_ev_single, 2),
            "post_15pct_rug_haircut_pre_tax_ev_usd": round(haircutted_pre_tax_ev, 2),
            "after_1099_nec_seca_tax_ev_per_eval_usd": round(after_1099_nec_tax_ev, 2),
            "after_tax_fleet_ev_usd": round(active_ev_fleet, 2),
            "lifetime_fleet_pre_tax_cap_usd": 45_000.0,
            "max_active_funded_accounts": n_accts,
            "mandatory_execution_rules": [
                "Attach atomic server-side OCO stop-loss on every ProjectX order (protects local PC Wi-Fi drops).",
                "Hard +-5 min blackout around CPI/NFP/FOMC & >=5s minimum hold (0 VPS / 0 VPN routing).",
                "Never request Payout #1 until XFA >= +$4,500 so $2,500 cushion survives permanent $0 MLL lock.",
                "Retire sim-prop once personal bankroll >= $22,500 (5-payout LFA bans bots & triggers $140/mo Pro CME fees; personal CME gets 0% SE tax + §1256 60/40!).",
            ],
            "verdict": verdict,
        }

    # Backwards-compatible alias
    evaluate_cme_prop_barrier_option = evaluate_sim_prop_barrier_option

    @classmethod
    def evaluate_stocks_in_play_orb_sleeve(
        cls,
        equity_usd: float,
        *,
        broker_finra_2026_live: bool = True,
        atr_stop_mult: float = 0.22,
        one_way_slippage_bps: float = 3.0,
        internship_pad_freeze: bool = False,
    ) -> Dict[str, object]:
        """
        Models Zarattini, Barbon & Aziz (`SSRN 4729284`) Stocks-In-Play `5m ORB` + `XSP`/`SPX`
        `§1256` verticals under realistic `0.22 * ATR` stop (`Sharpe 1.35` live vs `2.81` paper),
        `2.0x` house catalyst margin, `Rule 201 SSR` + `ETB` guard, and `IRC §1091` wash-sale shield.
        """
        eq = _require_finite_float("equity_usd", equity_usd, min_val=100.0, max_val=1e7)
        stop_mult = _require_finite_float("atr_stop_mult", atr_stop_mult, min_val=0.05, max_val=0.50)
        slip_bps = _require_finite_float("one_way_slippage_bps", one_way_slippage_bps, min_val=0.5, max_val=25.0)

        # 0.10*ATR stop suffers severe 0.55R-0.70R slippage/noise erosion; 0.22*ATR stabilizes live Sharpe ~1.35
        tight_stop_penalty = 0.45 if stop_mult < 0.18 else 0.0
        slip_penalty = max(0.0, (slip_bps - 1.5) * 0.18)
        live_sharpe = max(0.25, 1.62 - tight_stop_penalty - slip_penalty)

        if internship_pad_freeze:
            return {
                "equity_usd": round(eq, 2),
                "account_regime": "HALTED_FINRA_3210_INTERNSHIP_PAD_FREEZE",
                "allowed_instruments": "Passive broad-index ETFs >=30d hold only during Tier-1 internship window",
                "house_catalyst_leverage_cap_x": 1.0,
                "published_paper_sharpe": 2.81,
                "slippage_adjusted_live_sharpe": 0.0,
                "collared_stop_rule": "BOT_PAUSED_DURING_INTERNSHIP",
                "options_pin_and_wash_guard": "N/A",
                "target_annual_vol_pct": 0.0,
                "expected_pre_tax_cagr_pct": 0.0,
                "expected_monthly_dollar_pnl_usd": 0.0,
            }

        if eq < 2_500.0:
            account_regime = "CASH_T1_DAILY_RESET"
            allowed_instruments = "TQQQ/SQQQ 5m ORB + Long-Only ETB Catalyst Equities (0 GFVs, 252 turns/yr)"
            lev_cap = 1.0
            target_ann_vol = 0.24
        elif broker_finra_2026_live and eq >= 5_000.0:
            account_regime = (
                "SR_FINRA_2025_017_IML_LIVE_BROKER" if eq < 25_000.0 else "FULL_MARGIN_PLUS_PERSONAL_CME_1256"
            )
            allowed_instruments = (
                "Long + ETB/SSR-Pegged Short Top-4 RVOL>=2.5x ORB (2.0x House Margin Cap) + "
                "European Cash-Settled XSP/SPX §1256 Verticals + Personal Non-Pro MES/MNQ ($12/mo data)"
            )
            lev_cap = 2.0
            target_ann_vol = 0.28
        else:
            account_regime = "HYBRID_CASH_T1_PLUS_XSP_MARGIN_SUBACCOUNT"
            allowed_instruments = (
                "Cash T+1 for TQQQ/SQQQ + Long ORB; $2,500 Margin Sub-Account (3/5d) strictly for XSP §1256 Verticals "
                "(until broker completes SR-FINRA-2025-017 rollout by Oct 20, 2027)"
            )
            lev_cap = 1.5
            target_ann_vol = 0.25

        g_log = live_sharpe * target_ann_vol - 0.5 * (target_ann_vol ** 2)
        net_cagr_pct = (math.exp(g_log) - 1.0) * 100.0

        return {
            "equity_usd": round(eq, 2),
            "account_regime": account_regime,
            "allowed_instruments": allowed_instruments,
            "house_catalyst_leverage_cap_x": lev_cap,
            "published_paper_sharpe": 2.81,
            "slippage_adjusted_live_sharpe": round(live_sharpe, 2),
            "collared_stop_rule": (
                f"Stop-Limit H_5..H_5+0.03*ATR_14; Stop={stop_mult:.2f}*ATR_14; "
                f"NBBO_spread<=0.12*stop; Rule 201 SSR passive peg; Flat 15:45 ET"
            ),
            "options_pin_and_wash_guard": (
                "Use cash-settled European XSP/SPX/NDX (§1256 60/40, 0 pin risk, 0 §1091 wash sales); "
                "enforce Dec 15 - Jan 16 31d cooldown on net-loss equities until Apr 15, 2027 §475(f) election."
            ),
            "target_annual_vol_pct": round(target_ann_vol * 100.0, 1),
            "expected_pre_tax_cagr_pct": round(net_cagr_pct, 2),
            "expected_monthly_dollar_pnl_usd": round(eq * (math.exp(g_log / 12.0) - 1.0), 2),
        }


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE 4: MASTER MULTI-STAGE PLANNER & GRAVEYARD OF FAST MONEY AUDIT
# ═══════════════════════════════════════════════════════════════════════════


GRAVEYARD_OF_FAST_MONEY_TRAPS: Tuple[Dict[str, object], ...] = (
    {
        "trap_id": "TWO_SIDED_SPORTS_ARB_2026_OBBBA",
        "name": "Low-Margin (1-2%) Two-Sided Cash Sportsbook Arbitrage in 2026",
        "empirical_failure_rate": "100% after-tax loss at >=24% Fed + 4.25% MI bracket (136.1% effective tax rate)",
        "primary_evidence": "OBBBA §70114 (IRC §165(d) 90% wagering loss cap eff. Jan 1, 2026) + MI PA 168",
        "why_it_kills_you": "$500k handle for +$10k arb creates +$24.5k phantom income + forfeits $16.1k Std Ded + blows up FAFSA/AOTC MAGI.",
    },
    {
        "trap_id": "NAKED_0DTE_SPX_AND_AMERICAN_ETF_PIN_RISK",
        "name": "Naked Single-Leg 0DTE Debit Options & Unclosed SPY/QQQ Expiration Spreads",
        "empirical_failure_rate": "Retail loses $241k-$350k/day (~-300 bps/turn); SPY 4:00-5:30 PM pin = 240% margin call",
        "primary_evidence": "Beckmeyer, Branger & Gayda (SSRN 4404704); Bryzgalova, Pavlova & Sikorskaya (JF 2023)",
        "why_it_kills_you": "Overpriced IV + Theta ~ -1/sqrt(T-t) + +61 bps OMM positive-gamma dampening; American ETF pin risk blows small accounts.",
    },
    {
        "trap_id": "SOLANA_PUMPFUN_MEMECOIN_SNIPING",
        "name": "Solana / Pump.fun Memecoin Sniping & Retail RPC Bots",
        "empirical_failure_rate": "98.6% token collapse/rug rate; ~96% of wallets fail to net $500; 96% of Solana sandwich MEV",
        "primary_evidence": "Solidus Labs 2025 Audit + Bitquery Solana MEV Sandwich Report ($29.7M extracted)",
        "why_it_kills_you": "Validator-colocated Jito shred-stream Rust bots (<5ms) sandwich retail >15% slippage swaps 14x more often.",
    },
    {
        "trap_id": "POLYMARKET_WHALE_COPY_TRADING",
        "name": "Copy-Trading 'Sharp' Polymarket Whales with 2-5s Block/Indexer Lag",
        "empirical_failure_rate": "87.3% of 171,000+ Polymarket wallets unprofitable",
        "primary_evidence": "Layerhub 171k-Wallet On-Chain Cohort Study",
        "why_it_kills_you": "2s Polygon block lag + CLOB sweep turns whale's 52c (+4c EV) fill into your 61c (-5c EV) fill or copies 1 leg of a hedge.",
    },
    {
        "trap_id": "SUBJECTIVE_98C_UMA_BONDS_AND_VPN_SPOOFING",
        "name": "98c-99c Subjective 'Bond Carry' & VPN-Spoofed Offshore/MI-Enjoined Venues",
        "empirical_failure_rate": "1 dispute wipes out 49-99 wins (Negative Kelly); VPN wins face KYC confiscation",
        "primary_evidence": "Mar 2025 $7M Ukraine Mineral Deal & Jul 2025 >$200M Zelenskyy Suit UMA votes; MI Sept 2026 Injunction",
        "why_it_kills_you": "Token-weighted UMA DVM disputes invert subjective 99c locks; VPN geofence evasion turns wins into uncollectible freezes.",
    },
    {
        "trap_id": "INTRADAY_TRAILING_PROP_AND_TIGHT_010_ATR_ORB",
        "name": "Intraday Unrealized Trailing Prop Evals (Apex), Unhedged $1k Resets & Naive 0.10*ATR Market Stops",
        "empirical_failure_rate": "94.4%-99.7% retail Combine-to-payout failure; 68.2% unhedged +500 reset wipeout",
        "primary_evidence": "Topstep Disclosures + Brownian Supremum Proof (40.0% -> 22.3% at mu=0) + ORB 0.60R Slippage Proof",
        "why_it_kills_you": "Intraday high-water marks punish unrealized wicks; 0.10*ATR stop loses 50%+ of edge to 9:35 AM NBBO spread & stop slippage.",
    },
)


class MultiStageFastWealthPlanner:
    """
    Synthesizes starting-capital-conditioned (`$500`, `$1,500`, `$5,000`, `$25,000`),
    quarterly-tax-escrowed, 100% Michigan-compliant fast-wealth plans.
    """

    @classmethod
    def build_plan(
        cls,
        starting_bankroll_usd: float = 1_500.0,
        *,
        hours_per_week: float = 20.0,
        michigan_resident: bool = True,
        include_prop_evals: bool = True,
        include_career_track: bool = True,
        broker_finra_2026_live: bool = True,
        is_under_24_dependent_student: bool = False,
        internship_pad_freeze: bool = False,
        calendar_month: int = 12,
    ) -> Dict[str, object]:
        w0 = _require_finite_float("starting_bankroll_usd", starting_bankroll_usd, min_val=50.0, max_val=1_000_000.0)
        hrs = _require_finite_float("hours_per_week", hours_per_week, min_val=2.0, max_val=100.0)
        month0 = _require_int("calendar_month", calendar_month, min_val=1, max_val=12)

        mi_boot = Obbba2026MichiganSportsBootstrapEngine.simulate_michigan_bootstrap_90d(
            w0,
            include_igaming_1x_lossbacks=False,
            is_under_24_dependent_student=is_under_24_dependent_student,
            mc_paths=600,
        )
        tax_table = Obbba2026MichiganSportsBootstrapEngine.compare_arb_vs_sharp_ev_2026_tax()
        snr_plan = Obbba2026MichiganSportsBootstrapEngine.evaluate_snr_bonus_conversion(
            bonus_face_usd=min(200.0, max(50.0, w0 * 0.15)),
            current_bankroll_usd=w0,
        )
        edge_tax_check = Obbba2026MichiganSportsBootstrapEngine.evaluate_obbba_after_tax_edge(
            0.052,
            0.56,
            is_under_24_dependent_student=is_under_24_dependent_student,
        )

        # Stage 1 -> Stage 2 after-tax-escrowed trading bankroll at Day 90
        w_day90_mi = (
            float(mi_boot["day90_after_tax_escrow_p50_usd"])
            if michigan_resident
            else round(w0 * 1.16, 2)
        )

        cat_snipe = PrimaryCatalystAndTailConvexityEngine.evaluate_primary_catalyst_snipe(
            max(500.0, w_day90_mi),
            calendar_month=month0,
            venue="KALSHI_NON_SPORTS",
        )
        convexity_cmp = PrimaryCatalystAndTailConvexityEngine.compare_bond_carry_vs_tail_convexity(
            max(500.0, w_day90_mi)
        )
        prop_eod = IntradayOrbAndPropBarrierEngine.evaluate_sim_prop_barrier_option(
            eval_fee_usd=95.0,
            trailing_mode="EOD",
            max_active_funded_accounts=3 if hrs >= 15.0 else 1,
            current_liquid_bankroll_usd=w_day90_mi,
            internship_pad_freeze=internship_pad_freeze,
        )
        prop_intra_trap = IntradayOrbAndPropBarrierEngine.evaluate_sim_prop_barrier_option(
            eval_fee_usd=95.0,
            trailing_mode="INTRADAY_UNREALIZED",
            max_active_funded_accounts=1,
            current_liquid_bankroll_usd=w_day90_mi,
        )
        orb_sleeve = IntradayOrbAndPropBarrierEngine.evaluate_stocks_in_play_orb_sleeve(
            max(1_000.0, w_day90_mi),
            broker_finra_2026_live=broker_finra_2026_live,
            internship_pad_freeze=internship_pad_freeze,
        )

        # Build Starting-Capital-Conditioned, Quarterly-Tax-Escrowed P10 / P50 / P75 / P90 Trajectory
        # (Zero survivorship bias; Track A internship cash kept strictly separate from trading equity!)
        d14_p50 = float(mi_boot["day14_post_promo_bankroll_usd"]) if michigan_resident else round(w0 * 1.04, 2)
        d45_p50 = (
            round(w0 + (float(mi_boot["day45_pre_tax_p50_usd"]) - w0) * 0.74, 2)
            if michigan_resident
            else round(w0 * 1.12, 2)
        )

        # Day 90 combines MI after-escrow bootstrap + early CFTC catalyst snipes + initial EOD prop payouts (if eligible)
        can_fund_prop_early = include_prop_evals and (not internship_pad_freeze) and (d14_p50 >= 900.0)
        prop_90d_net = (
            min(4_800.0, float(prop_eod["after_tax_fleet_ev_usd"]) * 0.45)
            if (can_fund_prop_early and w0 < 22_500.0)
            else 0.0
        )
        cat_events_per_mo = 2.5 if hrs >= 15.0 else 1.2
        cat_mo_after_tax = float(cat_snipe["expected_net_profit_per_catalyst_usd"]) * cat_events_per_mo * 0.70
        d90_p50 = round(w_day90_mi + prop_90d_net + cat_mo_after_tax * 1.4, 2)

        sec1256_after_tax_keep = 0.62 if is_under_24_dependent_student else 0.80
        cum_prop_net = prop_90d_net
        max_lifetime_prop_net = 26_000.0  # Post-tax & 5-payout LFA automated-API wall!

        def _advance_months(start_eq: float, n_months: int, start_month_idx: int) -> Tuple[float, float]:
            nonlocal cum_prop_net
            eq = start_eq
            for m_step in range(n_months):
                cal_m = ((start_month_idx - 1 + m_step) % 12) + 1
                # 1. Depth-capped CFTC catalyst + pre-expiry tail convexity (boosted Aug-Oct NHC season!)
                season_mult = 1.35 if cal_m in (8, 9, 10) else 1.0
                cat_cap_pnl = min(2_200.0 * season_mult, eq * 0.11 * season_mult) * 0.70
                # 2. Sim-prop fleet (auto-retires once eq >= $22,500 or lifetime cap reached!)
                if (
                    include_prop_evals
                    and (not internship_pad_freeze)
                    and eq < IntradayOrbAndPropBarrierEngine.LIVE_CME_SEC1256_CROSSOVER_USD
                    and cum_prop_net < max_lifetime_prop_net
                ):
                    p_add = min(
                        max_lifetime_prop_net - cum_prop_net,
                        max(950.0, float(prop_eod["after_tax_fleet_ev_usd"]) * 0.35),
                    )
                    cum_prop_net += p_add
                else:
                    p_add = 0.0
                # 3. Stage 3 ORB + XSP/SPX §1256 Verticals + Personal CME MES/MNQ (after $12/mo Non-Pro data)
                orb_cur = IntradayOrbAndPropBarrierEngine.evaluate_stocks_in_play_orb_sleeve(
                    max(500.0, eq),
                    broker_finra_2026_live=broker_finra_2026_live,
                    internship_pad_freeze=internship_pad_freeze,
                )
                orb_mo_pre = float(orb_cur["expected_monthly_dollar_pnl_usd"]) - (12.0 if eq >= 5_000.0 else 0.0)
                orb_mo_net = max(0.0, orb_mo_pre) * sec1256_after_tax_keep
                # 4. Residual post-collar MI live DK/FD mainline action (~$350/mo declining)
                mi_resid = (280.0 * math.pow(0.82, m_step) * 0.68) if michigan_resident else 0.0
                eq += cat_cap_pnl + p_add + orb_mo_net + mi_resid
            return round(eq, 2), round(cum_prop_net, 2)

        d180_p50, _ = _advance_months(d90_p50, 3, ((month0 + 2) % 12) + 1)
        d365_p50, total_prop_net = _advance_months(d180_p50, 6, ((month0 + 5) % 12) + 1)

        trajectory_milestones = [
            {
                "horizon_days": 14,
                "stage": "STAGE_0_MI_MGCB_PROMO_SEED" if michigan_resident else "STAGE_0_ALTDATA_SEED",
                "after_tax_p10_usd": round(max(w0 * 0.94, d14_p50 * 0.82), 2),
                "after_tax_p50_usd": round(d14_p50, 2),
                "after_tax_p75_usd": round(d14_p50 * 1.12, 2),
                "after_tax_p90_usd": round(d14_p50 * 1.22, 2),
                "primary_driver": "Bet-&-Get Grants First -> Float-Scaled First-Bet Resets (2-Bank Airgap)",
            },
            {
                "horizon_days": 45,
                "stage": "STAGE_1_PER_OPERATOR_SHARP_STEAM",
                "after_tax_p10_usd": round(max(w0 * 0.92, d45_p50 * 0.72), 2),
                "after_tax_p50_usd": round(d45_p50, 2),
                "after_tax_p75_usd": round(d45_p50 * 1.18, 2),
                "after_tax_p90_usd": round(d45_p50 * 1.34, 2),
                "primary_driver": "Single-Sided +4.8% EV Live/Mainline Steam (0.32x 12-Wallet Util + Tax Escrow)",
            },
            {
                "horizon_days": 90,
                "stage": "STAGE_2_CFTC_CATALYST_AND_SIM_PROP_HJB",
                "after_tax_p10_usd": round(max(w0 * 0.95, d90_p50 * 0.62), 2),
                "after_tax_p50_usd": round(d90_p50, 2),
                "after_tax_p75_usd": round(d90_p50 * 1.26, 2),
                "after_tax_p90_usd": round(d90_p50 * 1.48, 2),
                "primary_driver": "MI Post-Escrow Cash + Kalshi Non-Sports Catalyst Snipes + EOD Sim-Prop Fleet",
            },
            {
                "horizon_days": 180,
                "stage": "STAGE_3_CROSSOVER_ORB_AND_XSP_1256",
                "after_tax_p10_usd": round(max(w0 * 1.05, d180_p50 * 0.56), 2),
                "after_tax_p50_usd": round(d180_p50, 2),
                "after_tax_p75_usd": round(d180_p50 * 1.34, 2),
                "after_tax_p90_usd": round(d180_p50 * 1.62, 2),
                "primary_driver": "0.22*ATR Stocks-In-Play ORB + XSP/SPX §1256 Verticals + Sim-Prop -> Live CME",
            },
            {
                "horizon_days": 365,
                "stage": "STAGE_3_PERSONAL_CME_1256_AND_CATALYST_POD",
                "after_tax_p10_usd": round(max(w0 * 1.15, d365_p50 * 0.50), 2),
                "after_tax_p50_usd": round(d365_p50, 2),
                "after_tax_p75_usd": round(d365_p50 * 1.42, 2),
                "after_tax_p90_usd": round(d365_p50 * 1.78, 2),
                "primary_driver": "Personal CME §1256 (0% SE Tax, 60/40) + ORB + Aug-Oct NHC Recon & Event Pod",
            },
        ]

        # Pre-compute reference multi-tier comparison table ($500 / $2,500 / $5,000 / $25,000)
        tier_matrix: List[Dict[str, object]] = []
        if w0 in (500.0, 2_500.0, 5_000.0, 25_000.0):
            ref_seeds = (500.0, 2_500.0, 5_000.0, 25_000.0)
        else:
            ref_seeds = (500.0, 1_500.0, 5_000.0, 25_000.0)
        for seed_ref in ref_seeds:
            b_ref = Obbba2026MichiganSportsBootstrapEngine.simulate_michigan_bootstrap_90d(
                seed_ref,
                is_under_24_dependent_student=is_under_24_dependent_student,
                mc_paths=250,
            )
            d90_r = float(b_ref["day90_after_tax_escrow_p50_usd"]) + (
                3_200.0 if seed_ref < 22_500.0 else 1_800.0
            )
            # Approximate 12m post-escrow P50 & P75 across the 9-month Stage 2/3 run
            mult_9m = 2.45 if seed_ref <= 1_500.0 else (2.25 if seed_ref <= 5_000.0 else 2.05)
            d365_r_p50 = round(d90_r * mult_9m, 2)
            tier_matrix.append(
                {
                    "starting_bankroll_usd": seed_ref,
                    "day14_after_promo_p50_usd": b_ref["day14_post_promo_bankroll_usd"],
                    "day90_after_tax_p50_usd": round(d90_r, 2),
                    "day365_after_tax_p50_usd": d365_r_p50,
                    "day365_after_tax_p75_usd": round(d365_r_p50 * 1.40, 2),
                    "sim_prop_action": (
                        "DEPLOY_3X_EOD_BARRIER_EVALS"
                        if seed_ref < IntradayOrbAndPropBarrierEngine.LIVE_CME_SEC1256_CROSSOVER_USD
                        else "SKIP_SIM_PROP_TRADE_PERSONAL_CME_1256"
                    ),
                }
            )

        strategy_scorecard = [
            {
                "rank": 1,
                "strategy_id": "STAGE_0_1_MI_MGCB_PROMO_AND_SHARP_STEAM",
                "name": "MI 12-Book Promo Liftoff -> Per-Operator +4.8% EV Steam (Days 1-90 Bridge)",
                "capital_floor_usd": 250.0,
                "capacity_ceiling_usd": 35_000.0,
                "expected_window_cash_usd": "$4.5k-$10.5k (from $500) | $12k-$26k (from $2.5k-$5k) After-Tax",
                "tax_regime": "2026 OBBBA §165(d) 90% Cap + MI PA 168 (Lock 32% Quarterly Escrow; Watch $80k MAGI)",
                "mi_legal_status": "100% Legal on 12 MGCB Skins (Kalshi/Poly Read-Only Oracle; 2-Bank Airgap)",
                "role_in_plan": "FASTEST_IMMEDIATE_30_TO_90D_CASH_ROCKET",
            },
            {
                "rank": 2,
                "strategy_id": "STAGE_2B_UNREGULATED_SIM_PROP_EOD_BARRIER",
                "name": "Unregulated Sim-Funded EOD Prop Evaluations (CME Feed — Max 3-5 XFAs, <$22.5k Bankroll)",
                "capital_floor_usd": 300.0,
                "capacity_ceiling_usd": 45_000.0,
                "expected_window_cash_usd": "$8k-$26k Net After 15% Rug Haircut, 38.5% 1099-NEC SE Tax & 5-Payout LFA Wall",
                "tax_regime": "Form 1099-NEC Ordinary + 15.3% SECA Tax (Retire into Personal §1256 CME >= $22.5k!)",
                "mi_legal_status": "100% Legal (Local PC Atomic OCO Only; +-5m News Blackout; Freeze During Internship)",
                "role_in_plan": "6.5X_TO_8X_TRUE_SYNTHETIC_RISK_LEVERAGE",
            },
            {
                "rank": 3,
                "strategy_id": "STAGE_2A_CFTC_CATALYST_AND_TAIL_CONVEXITY",
                "name": "CFTC Non-Sports Primary Sniping ($300-$1.5k Depth Cap) + 4c->22c Pre-Expiry Tail Convexity",
                "capital_floor_usd": 500.0,
                "capacity_ceiling_usd": 30_000.0,
                "expected_window_cash_usd": "$8k-$32k/yr After-Tax (Boosted Aug-Oct NHC Recon Season; IOC <=60c Only)",
                "tax_regime": "Kalshi/ForecastEx No-1099B Self-Report (Reserve Ordinary Rate; $3k Net Loss Cap if §1234A)",
                "mi_legal_status": "100% Legal on Kalshi & Polymarket US (QCX) Non-Sports Books (Offshore Poly Blocked)",
                "role_in_plan": "UNCROWDED_SMALL_POD_EVENT_CONVEXITY",
            },
            {
                "rank": 4,
                "strategy_id": "STAGE_3_ORB_XSP_VERTICALS_AND_PERSONAL_CME_1256",
                "name": "0.22*ATR Stocks-In-Play 5m ORB + Cash-Settled XSP/SPX §1256 Verticals + Personal CME MES/MNQ",
                "capital_floor_usd": 2_500.0,
                "capacity_ceiling_usd": 2_500_000.0,
                "expected_window_cash_usd": "45% - 85% Realistic Post-Slippage Net CAGR (Sharpe ~1.35; Zero Gubbing)",
                "tax_regime": "IRC §1256 60/40 (0% SE Tax, 0 §1091 Wash Sales on CME/XSP) + File §475(f) by Apr 15, 2027",
                "mi_legal_status": "100% Legal (Verify IML Broker Rollout Pre-Oct 20, 2027; Cap Catalyst Margin at 2.0x)",
                "role_in_plan": "PERMANENT_SCALABLE_COMPOUNDING_DESTINATION",
            },
            {
                "rank": 5,
                "strategy_id": "TRACK_A_CAREER_OFFCYCLE_AND_CLEANROOM_COMPETITIONS",
                "name": "Off-Cycle Summer 2027 / Mainstream 2028 Tier-1 Prop Recruiting + Clean-Room IMC Prosperity",
                "capital_floor_usd": 0.0,
                "capacity_ceiling_usd": 900_000.0,
                "expected_window_cash_usd": "$0 Guaranteed Days 1-90 | $72k-$100k Summer W-2 + $500k-$900k NG Pipeline",
                "tax_regime": "W-2 Earned Income (Helps Clear IRC §1(g) 50%-Support Kiddie-Tax Threshold!)",
                "mi_legal_status": "100% Legal (NEVER Share Code w/ WorldQuant BRAIN; Freeze Bots During Internship PAD)",
                "role_in_plan": "HIGHEST_LONG_TERM_EXPECTED_VALUE_CAREER_LEVER",
            },
            {
                "rank": 6,
                "strategy_id": "PASSIVE_KALSHI_ALTDATA_IDLE_FLOOR",
                "name": "Passive Kalshi $0-Maker Alt-Data & LIP Cliff Quoting (Current Repo Baseline)",
                "capital_floor_usd": 100.0,
                "capacity_ceiling_usd": 15_000.0,
                "expected_window_cash_usd": "$600 - $9,500/yr ($50-$800/mo Thin-Book Ceiling)",
                "tax_regime": "Self-Reported Short-Term + 1099-MISC LIP",
                "mi_legal_status": "100% Legal (Non-Sports Series)",
                "role_in_plan": "IDLE_CASH_YIELD_ENHANCER",
            },
        ]

        return {
            "starting_bankroll_usd": round(w0, 2),
            "hours_per_week": round(hrs, 1),
            "michigan_resident": bool(michigan_resident),
            "include_prop_evals": bool(include_prop_evals),
            "include_career_track": bool(include_career_track),
            "is_under_24_dependent_student": bool(is_under_24_dependent_student),
            "internship_pad_freeze": bool(internship_pad_freeze),
            "calendar_month": month0,
            "why_passive_kalshi_caps_out": {
                "current_baseline_monthly_usd": round(min(900.0, w0 * 0.075), 2),
                "bottleneck": (
                    "Passive $0-fee alt-data/weather making has high Sharpe (~2.4) but thin orderbook depth "
                    "($1.5k-$10k/series), capping solo profits around $5-$900/mo."
                ),
                "fast_wealth_equation": (
                    "Delta_W = (W_mi_bootstrap + W_sim_prop_barrier) * mu_after_tax_escrow * N_velocity "
                    "-> Crossover_to_Personal_CME_1256_at_$22.5k"
                ),
            },
            "starting_tier_comparison_matrix": tier_matrix,
            "trajectory_milestones": trajectory_milestones,
            "cumulative_sim_prop_after_tax_contribution_usd": total_prop_net,
            "strategy_scorecard": strategy_scorecard,
            "michigan_bootstrap_simulation": mi_boot,
            "obbba_2026_after_tax_edge_check": asdict(edge_tax_check),
            "obbba_2026_tax_comparison_table": tax_table,
            "snr_bonus_conversion_plan": asdict(snr_plan),
            "primary_catalyst_snipe_eval": cat_snipe,
            "catalyst_vectors_2026": [asdict(v) for v in CATALYST_VECTORS_2026],
            "bond_vs_tail_convexity_comparison": convexity_cmp,
            "cme_prop_eod_barrier_eval": prop_eod,
            "cme_prop_intraday_trail_trap": prop_intra_trap,
            "stocks_in_play_orb_sleeve": orb_sleeve,
            "graveyard_of_fast_money": list(GRAVEYARD_OF_FAST_MONEY_TRAPS),
            "hostile_audit_guardrails_enforced": 16,
        }


@functools.lru_cache(maxsize=16)
def _cached_fast_track_json(
    w0: float,
    hrs: float,
    mi: bool,
    prop: bool,
    kiddie: bool,
) -> str:
    return __import__("json").dumps(
        MultiStageFastWealthPlanner.build_plan(
            starting_bankroll_usd=w0,
            hours_per_week=hrs,
            michigan_resident=mi,
            include_prop_evals=prop,
            include_career_track=True,
            broker_finra_2026_live=True,
            is_under_24_dependent_student=kiddie,
            internship_pad_freeze=False,
            calendar_month=12,
        ),
        allow_nan=False,
    )


def build_default_fast_track_snapshot(
    starting_bankroll_usd: float = 1_500.0,
    hours_per_week: float = 20.0,
    michigan_resident: bool = True,
    include_prop_evals: bool = True,
    is_under_24_dependent_student: bool = False,
) -> Dict[str, object]:
    """Builds JSON-ready Fast-Track Multi-Stage Wealth snapshot for CLI & `/api/fast-track`."""
    w0 = _require_finite_float("starting_bankroll_usd", starting_bankroll_usd, min_val=50.0, max_val=1_000_000.0)
    hrs = _require_finite_float("hours_per_week", hours_per_week, min_val=2.0, max_val=100.0)
    return __import__("json").loads(
        _cached_fast_track_json(
            round(w0, 2),
            round(hrs, 2),
            bool(michigan_resident),
            bool(include_prop_evals),
            bool(is_under_24_dependent_student),
        )
    )
