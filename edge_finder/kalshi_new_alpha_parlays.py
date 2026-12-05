# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // NET-NEW KALSHI ALPHA & TAIL-PARLAY ENGINE  ·░▒▓ ║
# ║ ──── S-NEW-1..7 · Winner's Curse · Student-t5 Quadrature · Club Floor ─── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Net-New Kalshi Strategy (`S-NEW-1..S-NEW-7`), Directional Prediction Hurdle (`R2`),
Exact Student-t_5 Tail-Parlay Quadrature & Lundberg Ruin (`R3`), and Dual-Track
Surplus-Capital Quarter-Kelly Engine (`R4`).

Implements every verified analytical equation and worked benchmark from
`docs/KALSHI_STRATEGY_AND_MATH_BLUEPRINT.md`:
  * Exact Kalshi centicent fee ceiling (`ceil(raw * 10000 - 1e-11) / 10000`) across
    taker (`0.07 * M`), standard maker (`0.0` vs `0.0175 * M`), MVE combo maker (`0.035`),
    and legacy `$0.01` FCM comparison.
  * `S-NEW-1` Mutually-Exclusive `NO`-Basket Collateral Return velocity (`V_m = 5x..31x`)
    with gross-outlay-first caps and partial-fill collapse diagnostics (`1.18x`).
  * `S-NEW-2` `tapered_deci_cent` (`$0.001`) subpenny tail micro-spreads & toxic jump
    breakeven bounds (`4.47%` lower tail; `0.682%` `< 1 in 146.6` `99.1c -> 0c` upper tail).
  * `S-NEW-3` Non-Sports Multivariate Event (`MVE`) Fréchet super-replication (`+$0.0226/ct`)
    & 3s HVM RFQ confirm-window adverse-selection filter (`-$0.0248 -> +$0.0233/ct`).
  * `S-NEW-4` Incremental Settlement-Bound / Milestone-Floor early cash release float.
  * `S-NEW-5` Cross-Venue Kalshi `3.50%` APY vs Polymarket `0%` USDC `ASW` status-quo `NO` wedge.
  * `S-NEW-6` Cross-Product Range vs Above-K 3-leg parity (`M=0` vs `0.0175` hybrid + `-2c` leg risk).
  * `S-NEW-7` Discrete Skellam zero-mass (`12.78 pp` Gaussian error) & `.5` hook vs integer push
    (hard-tagged `[SPORTS — OUT-OF-STATE / READ-ONLY MI]` under *KalshiEX LLC v. Schuler*).
  * `R2` Directional Taker Break-Even (`2.749c` @ `50c`), `post_only` Winner's Curse (`+1.251c`
    IOC vs `-0.900c` Maker), Murphy `BSS > 0` negative-EV counterexample, & `$140k` Rebate wall.
  * `R3/R4` Deterministic Gauss-Legendre / Gamma-Mixture Student-t_5 copula quadrature,
    exact discrete Lundberg barrier exponent `r*`, and Surplus-Capital Quarter-Kelly sizing
    holding the `$25,000` MFAMS club mandate strictly above its `$23,125` (`92.5%`) floor.

NOTE: Do NOT re-export symbols from `edge_finder/__init__.py` (`len(edge_finder.__all__) == 227`
is a test-pinned package invariant). Import directly from `edge_finder.kalshi_new_alpha_parlays`.
"""

from __future__ import annotations

import copy
import functools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ═══════════════════════════════════════════════════════════════════════════
# 1. STRICT INPUT VALIDATION & EXACT QUADRATURE PRIMITIVES
# ═══════════════════════════════════════════════════════════════════════════


def _req_float(
    name: str,
    val: object,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    strictly_pos: bool = False,
) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite float (got {val!r})")
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric (got {val!r})") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {out!r})")
    if strictly_pos and out <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {out})")
    if lo is not None and out < lo:
        raise ValueError(f"{name} must be >= {lo} (got {out})")
    if hi is not None and out > hi:
        raise ValueError(f"{name} must be <= {hi} (got {out})")
    return out


def _req_int(name: str, val: object, *, lo: int = 1, hi: Optional[int] = None) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be an integer (got {val!r})")
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"{name} must be an exact integer (got {val!r})")
        out = int(val)
    else:
        try:
            out = int(val)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer (got {val!r})") from exc
    if out < lo:
        raise ValueError(f"{name} must be >= {lo} (got {out})")
    if hi is not None and out > hi:
        raise ValueError(f"{name} must be <= {hi} (got {out})")
    return out


def std_norm_cdf(x: float) -> float:
    """Exact standard normal CDF via `math.erfc`."""
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def inv_std_norm_cdf(p: float) -> float:
    """Acklam rational approximation + 2 Halley/Newton polish steps (`< 1e-14` error)."""
    u = _req_float("p", p, lo=1e-12, hi=1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if u < p_low:
        q = math.sqrt(-2.0 * math.log(u))
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif u <= p_high:
        q = u - 0.5
        r = q * q
        z = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - u))
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = std_norm_cdf(z) - u
        pdf = max(1e-300, inv_sqrt_2pi * math.exp(-0.5 * z * z))
        z -= err / pdf
    return z


# 20-point Gauss-Legendre nodes and weights on [-1, 1]
_GL20_NODES: Tuple[float, ...] = (
    -0.9931285991850949,
    -0.9639719272779138,
    -0.9122344282513259,
    -0.8391169718222188,
    -0.7463319064601508,
    -0.6360536807265150,
    -0.5108670019508271,
    -0.3737060887154195,
    -0.2277858511416451,
    -0.0765265211334973,
    0.0765265211334973,
    0.2277858511416451,
    0.3737060887154195,
    0.5108670019508271,
    0.6360536807265150,
    0.7463319064601508,
    0.8391169718222188,
    0.9122344282513259,
    0.9639719272779138,
    0.9931285991850949,
)
_GL20_WEIGHTS: Tuple[float, ...] = (
    0.0176140071391521,
    0.0406014298003869,
    0.0626720483341091,
    0.0832767415767048,
    0.1019301198172404,
    0.1181945319615184,
    0.1316886384491766,
    0.1420961093183820,
    0.1491729864726037,
    0.1527533871307258,
    0.1527533871307258,
    0.1491729864726037,
    0.1420961093183820,
    0.1316886384491766,
    0.1181945319615184,
    0.1019301198172404,
    0.0832767415767048,
    0.0626720483341091,
    0.0406014298003869,
    0.0176140071391521,
)


def _student_t5_cdf(x: float) -> float:
    """Exact closed-form CDF for univariate Student-t with `nu = 5` degrees of freedom."""
    t = float(x)
    denom = t * t + 5.0
    s5 = math.sqrt(5.0)
    term = math.atan(t / s5) + (t * s5 / denom) * (1.0 + (2.0 / 3.0) * (5.0 / denom))
    return max(0.0, min(1.0, 0.5 + term / math.pi))


def _inv_student_t5_cdf(p: float) -> float:
    """Exact inverse CDF for Student-t (`nu = 5`) via bisection + Newton polish (`< 1e-13`)."""
    u = _req_float("p", p, lo=1e-10, hi=1.0 - 1e-10)
    if abs(u - 0.5) < 1e-15:
        return 0.0
    lo_x, hi_x = -200.0, 200.0
    for _ in range(64):
        mid = 0.5 * (lo_x + hi_x)
        if _student_t5_cdf(mid) < u:
            lo_x = mid
        else:
            hi_x = mid
    x = 0.5 * (lo_x + hi_x)
    c_pdf = 8.0 / (3.0 * math.pi * math.sqrt(5.0))
    for _ in range(4):
        pdf = c_pdf * ((1.0 + x * x / 5.0) ** (-3.0))
        if pdf > 1e-20:
            x -= (_student_t5_cdf(x) - u) / pdf
    return x


def _build_adaptive_f_panels(
    cuts: Sequence[float],
    sr: float,
    s1: float,
    bound: float = 8.5,
) -> Tuple[Tuple[float, float], ...]:
    """
    Constructs non-overlapping quadrature panels in `[-bound, bound]` with a refined panel
    centered on the steepest conditional CDF cliff `f0 = min(cuts) / sr` (half-width `6 * s1 / sr`),
    eliminating aliasing at high `rho` (`0.90..0.999`) and `n_legs = 5..6`.
    """
    if sr <= 1e-12:
        return ((-bound, 0.0), (0.0, bound))
    f0 = min(cuts) / sr
    hw = max(0.25, 6.0 * s1 / sr)
    p_lo = max(-bound, f0 - hw)
    p_hi = min(bound, f0 + hw)
    pts = sorted({-bound, 0.0, bound, p_lo, p_hi})
    panels: List[Tuple[float, float]] = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a > 1e-9:
            panels.append((a, b))
    return tuple(panels) if panels else ((-bound, 0.0), (0.0, bound))


def exact_equicorrelated_gaussian_copula_prob(
    leg_probs: Sequence[float],
    rho: float,
) -> float:
    """
    Deterministic latent-factor Gauss-Legendre quadrature for equicorrelated Gaussian copula
    `P(U_1 <= p_1, ..., U_n <= p_n)` with pairwise correlation `rho in [0, 0.999]`:
        `Z_i = sqrt(rho) * F + sqrt(1 - rho) * eps_i`
    """
    probs = [_req_float("leg_prob", p, lo=1e-6, hi=1.0 - 1e-6) for p in leg_probs]
    r = _req_float("rho", rho, lo=0.0, hi=0.999)
    if not probs:
        raise ValueError("leg_probs must be non-empty")
    if r <= 1e-12:
        out = 1.0
        for p in probs:
            out *= p
        return out
    z_cuts = [inv_std_norm_cdf(p) for p in probs]
    sr = math.sqrt(r)
    s1 = math.sqrt(1.0 - r)
    panels = _build_adaptive_f_panels(z_cuts, sr, s1, bound=8.5)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    total = 0.0
    for a, b in panels:
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        for nd, wt in zip(_GL20_NODES, _GL20_WEIGHTS):
            f_val = mid + half * nd
            phi_f = inv_sqrt_2pi * math.exp(-0.5 * f_val * f_val)
            cond = 1.0
            for zc in z_cuts:
                cond *= std_norm_cdf((zc - sr * f_val) / s1)
            total += half * wt * phi_f * cond
    return max(0.0, min(min(probs), total))


def exact_equicorrelated_student_t5_copula_prob(
    leg_probs: Sequence[float],
    rho: float,
) -> float:
    """
    Deterministic scale-mixture quadrature for equicorrelated Student-t (`nu = 5`) copula:
        `T_i = (sqrt(rho) * F + sqrt(1 - rho) * eps_i) / sqrt(W / 5),   W ~ ChiSq(5)`
    Substitutes `w = u^2` (`dw = 2u du`) so the ChiSq(5) weight `2 / (3*sqrt(2*pi)) * u^4 * exp(-u^2/2)`
    is `C^inf` at `u = 0`, and uses adaptive `F` panels for high `rho` (`< 0.02 bps` error).
    """
    probs = [_req_float("leg_prob", p, lo=1e-6, hi=1.0 - 1e-6) for p in leg_probs]
    r = _req_float("rho", rho, lo=0.0, hi=0.999)
    if not probs:
        raise ValueError("leg_probs must be non-empty")
    t_cuts = [_inv_student_t5_cdf(p) for p in probs]
    sr = math.sqrt(max(0.0, r))
    s1 = math.sqrt(max(1e-12, 1.0 - r))
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    # With w = u^2, dw = 2u du: f_W(u^2) * 2u = (2 / (3 * sqrt(2*pi))) * u^4 * exp(-u^2 / 2)
    chi5_u_norm = 2.0 / (3.0 * math.sqrt(2.0 * math.pi))
    inv_sqrt_5 = 1.0 / math.sqrt(5.0)

    u_panels = ((0.0, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 7.5))

    total = 0.0
    for ua, ub in u_panels:
        u_half = 0.5 * (ub - ua)
        u_mid = 0.5 * (ua + ub)
        for u_nd, u_wt in zip(_GL20_NODES, _GL20_WEIGHTS):
            u_val = u_mid + u_half * u_nd
            if u_val <= 0.0:
                continue
            u2 = u_val * u_val
            f_u = chi5_u_norm * (u2 * u2) * math.exp(-0.5 * u2)
            scale = u_val * inv_sqrt_5
            scaled_cuts = [tc * scale for tc in t_cuts]
            if r <= 1e-12:
                cond_ind = 1.0
                for sc in scaled_cuts:
                    cond_ind *= std_norm_cdf(sc)
                total += u_half * u_wt * f_u * cond_ind
                continue

            f_panels = _build_adaptive_f_panels(scaled_cuts, sr, s1, bound=8.0)
            inner = 0.0
            for fa, fb in f_panels:
                f_half = 0.5 * (fb - fa)
                f_mid = 0.5 * (fa + fb)
                for f_nd, f_wt in zip(_GL20_NODES, _GL20_WEIGHTS):
                    f_val = f_mid + f_half * f_nd
                    phi_f = inv_sqrt_2pi * math.exp(-0.5 * f_val * f_val)
                    cond = 1.0
                    for sc in scaled_cuts:
                        cond *= std_norm_cdf((sc - sr * f_val) / s1)
                    inner += f_half * f_wt * phi_f * cond
            total += u_half * u_wt * f_u * inner
    return max(0.0, min(min(probs), total))


# ═══════════════════════════════════════════════════════════════════════════
# 2. KALSHI EXACT CENTICENT FEE ENGINE & SCHEDULE MATRIX
# ═══════════════════════════════════════════════════════════════════════════


class KalshiExactFeeCalculator:
    """Verified Kalshi centicent (`$0.0001`) ceiling vs legacy FCM `$0.01` fee calculator."""

    @staticmethod
    def ceil_centicent(raw_usd: float) -> float:
        if raw_usd <= 0.0:
            return 0.0
        scaled = raw_usd * 10_000.0
        return math.ceil(scaled - max(1e-11, scaled * 1e-12)) / 10_000.0

    @staticmethod
    def ceil_penny_fcm(raw_usd: float) -> float:
        if raw_usd <= 0.0:
            return 0.0
        scaled = raw_usd * 100.0
        return math.ceil(scaled - max(1e-11, scaled * 1e-12)) / 100.0

    @classmethod
    def fee_usd(
        cls,
        price_prob: float,
        contracts: int,
        *,
        coeff: float = 0.07,
        series_multiplier: float = 1.0,
        fcm_penny_ceil: bool = False,
    ) -> float:
        p = _req_float("price_prob", price_prob, lo=0.0001, hi=0.9999)
        c = _req_int("contracts", contracts, lo=1)
        cf = _req_float("coeff", coeff, lo=0.0, hi=1.0)
        mult = _req_float("series_multiplier", series_multiplier, lo=0.0, hi=2.0)
        raw = mult * cf * float(c) * p * (1.0 - p)
        return cls.ceil_penny_fcm(raw) if fcm_penny_ceil else cls.ceil_centicent(raw)

    @classmethod
    def build_verified_fee_schedule_table(cls) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for p in (0.005, 0.010, 0.020, 0.050, 0.100, 0.250, 0.500, 0.750, 0.900, 0.950):
            tk1 = cls.fee_usd(p, 1, coeff=0.07, series_multiplier=1.0)
            fcm1 = cls.fee_usd(p, 1, coeff=0.07, series_multiplier=1.0, fcm_penny_ceil=True)
            tk100 = cls.fee_usd(p, 100, coeff=0.07, series_multiplier=1.0)
            tk100_half = cls.fee_usd(p, 100, coeff=0.07, series_multiplier=0.5)
            mk100_desig = cls.fee_usd(p, 100, coeff=0.0175, series_multiplier=1.0)
            mk100_combo = cls.fee_usd(p, 100, coeff=0.035, series_multiplier=1.0)
            rows.append(
                {
                    "price_usd": p,
                    "price_cents": round(p * 100.0, 2),
                    "taker_c1_direct_usd": round(tk1, 4),
                    "taker_c1_stake_pct": round((tk1 / p) * 100.0, 2),
                    "fcm_c1_penny_usd": round(fcm1, 2),
                    "fcm_c1_stake_pct": round((fcm1 / p) * 100.0, 2),
                    "taker_c100_m1_usd": round(tk100, 4),
                    "taker_c100_m05_usd": round(tk100_half, 4),
                    "desig_maker_c100_usd": round(mk100_desig, 4),
                    "combo_maker_c100_usd": round(mk100_combo, 4),
                }
            )
        return rows


# ═══════════════════════════════════════════════════════════════════════════
# 3. R1: SEVEN NET-NEW KALSHI MONETIZATION STRATEGIES (`S-NEW-1..S-NEW-7`)
# ═══════════════════════════════════════════════════════════════════════════


class KalshiNetNewStrategiesEngine:
    """Evaluates all 7 disjoint net-new Kalshi strategies (`S-NEW-1` through `S-NEW-7`)."""

    KALSHI_COLLATERAL_APY: float = 0.035

    @classmethod
    def evaluate_s_new_1_collateral_return(
        cls,
        yes_probs: Sequence[float] = (0.30, 0.25, 0.20, 0.15),
        quantities: Optional[Sequence[int]] = None,
        *,
        opp_yield_annual: float = 0.25,
        hold_days: float = 30.0,
        bankroll_usd: float = 1_500.0,
    ) -> Dict[str, Any]:
        """`S-NEW-1` Mutually-Exclusive `NO`-Basket Collateral Return velocity harvester."""
        probs = [_req_float("yes_prob", p, lo=0.001, hi=0.999) for p in yes_probs]
        if len(probs) < 2:
            raise ValueError("S-NEW-1 requires >= 2 mutually exclusive legs")
        if sum(probs) >= 1.0:
            raise ValueError("Sum of mutually exclusive YES prices must be < 1.0 for positive Net_Locked")
        qs = (
            [_req_int("qty", q, lo=1) for q in quantities]
            if quantities is not None
            else [1 for _ in probs]
        )
        if len(qs) != len(probs):
            raise ValueError("quantities length must match yes_probs length")

        r_opp = _req_float("opp_yield_annual", opp_yield_annual, lo=0.0, hi=5.0)
        days = _req_float("hold_days", hold_days, strictly_pos=True, hi=730.0)
        w = _req_float("bankroll_usd", bankroll_usd, lo=50.0, hi=10_000_000.0)

        gross_outlay = sum(float(q) * (1.0 - p) for q, p in zip(qs, probs))
        max_q = float(max(qs))
        net_locked = max(0.0, max_q - sum(float(q) * p for q, p in zip(qs, probs)))
        collateral_returned = max(0.0, gross_outlay - net_locked)
        velocity_mult = gross_outlay / max(1e-9, net_locked)
        redeploy_wedge_usd = (r_opp - cls.KALSHI_COLLATERAL_APY) * (days / 365.0) * collateral_returned
        redeploy_wedge_pct_locked = (redeploy_wedge_usd / max(1e-9, net_locked)) * 100.0

        # Partial-fill collapse diagnostic (`[100, 10]` on `[0.40, 0.35]`)
        pf_gross = 100.0 * 0.60 + 10.0 * 0.65  # $66.50
        pf_locked = max(100.0, 10.0) - (100.0 * 0.40 + 10.0 * 0.35)  # $56.50
        pf_vm = pf_gross / pf_locked  # 1.1770x

        is_club = w >= 15_000.0
        max_gross_cap = min(w * 0.16, 4_000.0) if is_club else min(w * 0.30, 600.0)
        max_sets = max(1, int(max_gross_cap // max(0.01, gross_outlay / max_q)))
        rec_net_locked = max_sets * (net_locked / max_q)

        return {
            "id": "S-NEW-1",
            "title": "Mutually-Exclusive NO-Basket Collateral Return Velocity",
            "jurisdiction_tag": "[NON-SPORTS — MI LEGAL]",
            "michigan_executable": True,
            "leg_count": len(probs),
            "gross_no_outlay_usd": round(gross_outlay, 4),
            "collateral_returned_usd": round(collateral_returned, 4),
            "net_locked_usd": round(net_locked, 4),
            "velocity_multiplier_x": round(velocity_mult, 2),
            "redeploy_wedge_usd": round(redeploy_wedge_usd, 4),
            "redeploy_wedge_pct_of_locked": round(redeploy_wedge_pct_locked, 2),
            "partial_fill_diagnostic_vm_x": round(pf_vm, 2),
            "recommended_max_gross_outlay_usd": round(max_gross_cap, 2),
            "recommended_sets": max_sets,
            "recommended_net_locked_usd": round(rec_net_locked, 2),
            "key_guardrail": "Size by Gross Outlay FIRST (before Collateral Return); freed cash cannot re-enter same event & locks exit orders.",
        }

    @classmethod
    def evaluate_s_new_2_subpenny_tails(
        cls,
        bid_cents: float = 2.1,
        ask_cents: float = 2.9,
        contracts: int = 100,
        *,
        adverse_jump_target_cents: float = 20.0,
        designated_maker_series: bool = True,
    ) -> Dict[str, Any]:
        """`S-NEW-2` `tapered_deci_cent` (`$0.001`) tail micro-spread & jump-breakeven analyzer."""
        b_c = _req_float("bid_cents", bid_cents, lo=0.1, hi=99.8)
        a_c = _req_float("ask_cents", ask_cents, lo=0.2, hi=99.9)
        if a_c <= b_c:
            raise ValueError("ask_cents must exceed bid_cents")
        c = _req_int("contracts", contracts, lo=1)
        jmp_c = _req_float("adverse_jump_target_cents", adverse_jump_target_cents, lo=0.0, hi=100.0)

        p_b = b_c / 100.0
        p_a = a_c / 100.0
        coeff = 0.0175 if designated_maker_series else 0.0
        rt_fee = (
            KalshiExactFeeCalculator.fee_usd(p_b, c, coeff=coeff)
            + KalshiExactFeeCalculator.fee_usd(p_a, c, coeff=coeff)
            if coeff > 0.0
            else 0.0
        )
        gross_spread_per_ct = (a_c - b_c) / 100.0
        net_spread_per_ct = gross_spread_per_ct - (rt_fee / float(c))
        jump_loss_per_ct = abs(jmp_c - a_c) / 100.0 if jmp_c > a_c else max(0.0, b_c - jmp_c) / 100.0
        q_star_pct = (
            0.0
            if net_spread_per_ct <= 0.0
            else (net_spread_per_ct / max(1e-9, net_spread_per_ct + jump_loss_per_ct)) * 100.0
        )

        # Upper-tail 99.1c / 99.8c crash benchmark (`99.1c -> 0c`)
        up_fee_100 = KalshiExactFeeCalculator.fee_usd(0.991, 100, coeff=0.0175) + KalshiExactFeeCalculator.fee_usd(
            0.998, 100, coeff=0.0175
        )
        up_net_ct = 0.007 - up_fee_100 / 100.0
        up_q_star_pct = (up_net_ct / (up_net_ct + 0.991)) * 100.0

        return {
            "id": "S-NEW-2",
            "title": "tapered_deci_cent ($0.001) Tail Micro-Spread & Rounding Arb",
            "jurisdiction_tag": "[NON-SPORTS — MI LEGAL]",
            "michigan_executable": True,
            "bid_cents": round(b_c, 2),
            "ask_cents": round(a_c, 2),
            "contracts": c,
            "round_trip_maker_fee_usd": round(rt_fee, 4),
            "net_spread_per_contract_usd": round(net_spread_per_ct, 6),
            "return_on_bid_pct": round((net_spread_per_ct / p_b) * 100.0, 2),
            "max_tolerable_jump_prob_pct": round(q_star_pct, 2),
            "upper_tail_99_1c_crash_q_star_pct": round(up_q_star_pct, 3),
            "key_guardrail": "Watch 10.0c<->11c & 90.0c<->89c 10x tick cliffs; cap 99.1c+ size (q* = 0.682% wipeout bound).",
        }

    @classmethod
    def evaluate_s_new_3_nonsports_mve_rfq(
        cls,
        p1: float = 0.55,
        p2: float = 0.60,
        rho: float = 0.75,
        mve_yes_ask_cents: float = 12.0,
        contracts: int = 100,
    ) -> Dict[str, Any]:
        """`S-NEW-3` Non-Sports MVE Fréchet Super-Replication & 3s HVM RFQ Confirm Gate."""
        u1 = _req_float("p1", p1, lo=0.01, hi=0.99)
        u2 = _req_float("p2", p2, lo=0.01, hi=0.99)
        r = _req_float("rho", rho, lo=0.0, hi=0.99)
        mve_ask = _req_float("mve_yes_ask_cents", mve_yes_ask_cents, lo=0.1, hi=99.0) / 100.0
        c = _req_int("contracts", contracts, lo=1)

        frechet_lo = max(0.0, u1 + u2 - 1.0)
        frechet_hi = min(u1, u2)
        gauss_joint = exact_equicorrelated_gaussian_copula_prob((u1, u2), r)
        t5_joint = exact_equicorrelated_student_t5_copula_prob((u1, u2), r)

        mve_fee_ct = KalshiExactFeeCalculator.fee_usd(mve_ask, c, coeff=0.07) / float(c)
        total_lock_cost_ct = mve_ask + (1.0 - u1) + (1.0 - u2) + mve_fee_ct
        min_locked_arb_ct = 1.0 - total_lock_cost_ct

        # 3s HVM RFQ confirm-window filter benchmark (`NO @ 50c`, un-rebated `0.035` combo maker)
        rfq_fee_ct = KalshiExactFeeCalculator.fee_usd(0.50, c, coeff=0.035) / float(c)
        ev_unchecked_ct = (0.35 * 0.38 + 0.65 * 0.54) - 0.50 - rfq_fee_ct
        ev_filtered_ct = (0.05 * 0.38 + 0.95 * 0.54) - 0.50 - rfq_fee_ct

        return {
            "id": "S-NEW-3",
            "title": "Non-Sports MVE Fréchet Super-Replication & 3s RFQ Gate",
            "jurisdiction_tag": "[NON-SPORTS — MI LEGAL]",
            "michigan_executable": True,
            "frechet_bounds": [round(frechet_lo, 4), round(frechet_hi, 4)],
            "independent_joint_prob": round(u1 * u2, 4),
            "gaussian_copula_prob": round(gauss_joint, 6),
            "student_t5_copula_prob": round(t5_joint, 6),
            "super_replication_cost_per_ct_usd": round(total_lock_cost_ct, 4),
            "min_locked_arb_per_ct_usd": round(min_locked_arb_ct, 4),
            "rfq_benchmark_label": "Illustrative 3s HVM RFQ Gate (50c NO, 0.035 combo maker)",
            "rfq_unchecked_ev_per_ct_usd": round(ev_unchecked_ct, 4),
            "rfq_3s_filtered_ev_per_ct_usd": round(ev_filtered_ct, 4),
            "key_guardrail": "CLIFF (25%) applies ONLY to Sports Prop legs (0% on non-sports MVEs); abort 3s Confirm if legs move adversely.",
        }

    @classmethod
    def evaluate_s_new_4_settlement_floor_float(
        cls,
        contracts: int = 1_000,
        new_floor_prob: float = 0.25,
        opp_yield_annual: float = 0.25,
    ) -> Dict[str, Any]:
        """`S-NEW-4` Incremental Settlement-Bound / Milestone-Floor early cash release."""
        c = _req_int("contracts", contracts, lo=1)
        fl = _req_float("new_floor_prob", new_floor_prob, lo=0.01, hi=0.99)
        r_opp = _req_float("opp_yield_annual", opp_yield_annual, lo=0.0, hi=5.0)
        released_usd = float(c) * fl
        wedges = {
            f"{d}d_usd": round((r_opp - cls.KALSHI_COLLATERAL_APY) * (float(d) / 365.0) * released_usd, 2)
            for d in (30, 60, 90)
        }
        return {
            "id": "S-NEW-4",
            "title": "Incremental Settlement-Bound Floor Vacuum & Redeployment Float",
            "jurisdiction_tag": "[NON-SPORTS — MI LEGAL]",
            "michigan_executable": True,
            "early_released_cash_usd": round(released_usd, 2),
            "incremental_redeploy_alpha": wedges,
            "key_guardrail": "Direct Kalshi clearing ONLY (FCM accounts get $0 early floor release); verify series settlement_floor metadata.",
        }

    @classmethod
    def evaluate_s_new_5_collateral_apy_wedge(
        cls,
        entry_no_prob: float = 0.94,
        true_no_prob: float = 0.96,
        hold_days: float = 120.0,
    ) -> Dict[str, Any]:
        """`S-NEW-5` Kalshi `3.50%` APY vs Polymarket `0%` USDC `ASW` status-quo `NO` wedge."""
        p_mkt = _req_float("entry_no_prob", entry_no_prob, lo=0.50, hi=0.995)
        p_true = _req_float("true_no_prob", true_no_prob, lo=0.50, hi=0.999)
        days = _req_float("hold_days", hold_days, lo=7.0, hi=365.0)

        raw_alpha = (p_true - p_mkt) / p_mkt
        kalshi_carry = cls.KALSHI_COLLATERAL_APY * (days / 365.0)
        kalshi_tot = raw_alpha + kalshi_carry
        kalshi_ann = kalshi_tot * (365.0 / days)

        poly_tot = raw_alpha - 0.0050  # 50 bps UMA DVM lag/dispute friction, 0% USDC APY
        poly_ann = poly_tot * (365.0 / (days + 3.0))

        return {
            "id": "S-NEW-5",
            "title": "Kalshi 3.50% APY vs. Polymarket 0% USDC Status-Quo NO Wedge",
            "jurisdiction_tag": "[NON-SPORTS — MI LEGAL]",
            "michigan_executable": True,
            "kalshi_period_return_pct": round(kalshi_tot * 100.0, 2),
            "kalshi_annualized_pct": round(kalshi_ann * 100.0, 2),
            "polymarket_period_return_pct": round(poly_tot * 100.0, 2),
            "polymarket_annualized_pct": round(poly_ann * 100.0, 2),
            "key_guardrail": "Fund ONLY from idle Tranche-C reserve (>= $250 avg balance); never displace active 25%+ velocity pods.",
        }

    @classmethod
    def evaluate_s_new_6_range_threshold_parity(
        cls,
        ask_range_cents: float = 28.0,
        ask_no_a_cents: float = 38.0,
        ask_yes_b_cents: float = 31.0,
        contracts: int = 100,
    ) -> Dict[str, Any]:
        """`S-NEW-6` Cross-Product Range `(a, b]` vs Above-`K` 3-Leg Exact Parity."""
        pr = _req_float("ask_range_cents", ask_range_cents, lo=1.0, hi=98.0) / 100.0
        pna = _req_float("ask_no_a_cents", ask_no_a_cents, lo=1.0, hi=98.0) / 100.0
        pyb = _req_float("ask_yes_b_cents", ask_yes_b_cents, lo=1.0, hi=98.0) / 100.0
        c = _req_int("contracts", contracts, lo=1)

        gross_outlay = float(c) * (pr + pna + pyb)
        payout = float(c) * 1.0

        fees_all_taker_m1 = (
            KalshiExactFeeCalculator.fee_usd(pr, c, coeff=0.07, series_multiplier=1.0)
            + KalshiExactFeeCalculator.fee_usd(pna, c, coeff=0.07, series_multiplier=1.0)
            + KalshiExactFeeCalculator.fee_usd(pyb, c, coeff=0.07, series_multiplier=1.0)
        )
        fees_all_taker_m05 = (
            KalshiExactFeeCalculator.fee_usd(pr, c, coeff=0.07, series_multiplier=0.5)
            + KalshiExactFeeCalculator.fee_usd(pna, c, coeff=0.07, series_multiplier=0.5)
            + KalshiExactFeeCalculator.fee_usd(pyb, c, coeff=0.07, series_multiplier=0.5)
        )
        # Hybrid: 2 passive maker legs (NO_a, YES_b) + 1 taker completion leg (Range)
        fees_hybrid_m0 = KalshiExactFeeCalculator.fee_usd(pr, c, coeff=0.07, series_multiplier=1.0)
        fees_hybrid_desig = (
            KalshiExactFeeCalculator.fee_usd(pna, c, coeff=0.0175, series_multiplier=1.0)
            + KalshiExactFeeCalculator.fee_usd(pyb, c, coeff=0.0175, series_multiplier=1.0)
            + KalshiExactFeeCalculator.fee_usd(pr, c, coeff=0.07, series_multiplier=1.0)
        )
        # -2c adverse flatten loss on 1 orphaned passive leg @ pna
        exit_px = max(0.01, pna - 0.02)
        orphan_loss_m0 = -(float(c) * 0.02 + KalshiExactFeeCalculator.fee_usd(exit_px, c, coeff=0.07))
        orphan_loss_desig = -(
            float(c) * 0.02
            + KalshiExactFeeCalculator.fee_usd(pna, c, coeff=0.0175)
            + KalshiExactFeeCalculator.fee_usd(exit_px, c, coeff=0.07)
        )

        return {
            "id": "S-NEW-6",
            "title": "Cross-Product Range vs. Cumulative Above-K 3-Leg Parity",
            "jurisdiction_tag": "[NON-SPORTS — MI LEGAL]",
            "michigan_executable": True,
            "gross_outlay_usd": round(gross_outlay, 2),
            "net_all_taker_m1_usd": round(payout - gross_outlay - fees_all_taker_m1, 4),
            "net_all_taker_m05_usd": round(payout - gross_outlay - fees_all_taker_m05, 4),
            "net_hybrid_m0_weather_usd": round(payout - gross_outlay - fees_hybrid_m0, 4),
            "net_hybrid_desig_0175_usd": round(payout - gross_outlay - fees_hybrid_desig, 4),
            "orphan_leg_2c_flatten_loss_usd": [round(orphan_loss_m0, 2), round(orphan_loss_desig, 2)],
            "key_guardrail": "Verify exact > vs >= boundary non-overlap; zero Collateral Return across separate Range/Threshold events.",
        }

    @classmethod
    def evaluate_s_new_7_skellam_sports_hook(
        cls,
        lambda_a: float = 1.6,
        lambda_b: float = 1.2,
        ot_win_prob_a: float = 0.54,
        *,
        michigan_resident: bool = True,
    ) -> Dict[str, Any]:
        """`S-NEW-7` Discrete Skellam Regulation Tie Mass & `.5` Hook Parity (Sports Tagged)."""
        la = _req_float("lambda_a", lambda_a, strictly_pos=True, hi=25.0)
        lb = _req_float("lambda_b", lambda_b, strictly_pos=True, hi=25.0)
        p_ot = _req_float("ot_win_prob_a", ot_win_prob_a, lo=0.0, hi=1.0)

        # Exact dynamically-bounded Poisson convolution (> 1 - 1e-15 mass across lambda <= 25)
        k_max = max(40, int(math.ceil(max(la, lb) + 10.0 * math.sqrt(max(la, lb)) + 15.0)))

        def _pois_pmf(lam: float, limit: int) -> List[float]:
            out = [math.exp(-lam)]
            for k in range(1, limit + 1):
                out.append(out[-1] * lam / float(k))
            return out

        pa = _pois_pmf(la, k_max)
        pb = _pois_pmf(lb, k_max)
        p_tie = sum(pa[k] * pb[k] for k in range(len(pa)))
        p_reg_win = sum(pa[i] * pb[j] for i in range(len(pa)) for j in range(i))
        p_ot_incl = p_reg_win + p_ot * p_tie

        # Naive continuous Gaussian error on regulation win
        sigma = math.sqrt(la + lb)
        naive_gauss_gt0 = 1.0 - std_norm_cdf((0.0 - (la - lb)) / sigma)
        mispricing_pp = (naive_gauss_gt0 - p_reg_win) * 100.0

        # NCAAB -3.0 push vs -3.5 hook (`mu = 3.2, sigma = 11.0`)
        p_push_3 = std_norm_cdf((3.5 - 3.2) / 11.0) - std_norm_cdf((2.5 - 3.2) / 11.0)
        p_cover_3_5 = 1.0 - std_norm_cdf((3.5 - 3.2) / 11.0)

        return {
            "id": "S-NEW-7",
            "title": "Sports Alt-Line Derivative Consistency & Skellam Zero-Mass",
            "jurisdiction_tag": "[SPORTS — OUT-OF-STATE / READ-ONLY MI]",
            "michigan_executable": not bool(michigan_resident),
            "skellam_reg_tie_prob_pct": round(p_tie * 100.0, 2),
            "skellam_reg_win_prob_pct": round(p_reg_win * 100.0, 2),
            "skellam_ot_incl_prob_pct": round(p_ot_incl * 100.0, 2),
            "naive_gaussian_mispricing_pp": round(mispricing_pp, 2),
            "ncaab_push_3_prob_pct": round(p_push_3 * 100.0, 2),
            "ncaab_cover_3_5_prob_pct": round(p_cover_3_5 * 100.0, 2),
            "key_guardrail": (
                "MI BLOCKED ON KALSHI (KalshiEX v. Schuler): Use strictly read-only for MGCB +4.8% EV lines (or out-of-state teammates)."
                if michigan_resident
                else "Verify 60m/90m regulation vs OT-inclusive settlement rules before quoting alternate rungs."
            ),
        }


# ═══════════════════════════════════════════════════════════════════════════
# 4. R2: DIRECTIONAL PREDICTION & WINNER'S CURSE EVALUATOR
# ═══════════════════════════════════════════════════════════════════════════


class DirectionalPredictionEvaluator:
    """Quantifies directional taker hurdles, Maker Winner's Curse, and Murphy BSS traps."""

    @classmethod
    def evaluate_directional_diagnostics(
        cls,
        mid_prob: float = 0.50,
        half_spread_cents: float = 1.0,
        contracts: int = 100,
    ) -> Dict[str, Any]:
        p_mid = _req_float("mid_prob", mid_prob, lo=0.02, hi=0.98)
        hs = _req_float("half_spread_cents", half_spread_cents, lo=0.05, hi=10.0) / 100.0
        c = _req_int("contracts", contracts, lo=1)

        p_ask = min(0.999, p_mid + hs)
        tk_fee_m1 = KalshiExactFeeCalculator.fee_usd(p_ask, c, coeff=0.07, series_multiplier=1.0) / float(c)
        tk_fee_m05 = KalshiExactFeeCalculator.fee_usd(p_ask, c, coeff=0.07, series_multiplier=0.5) / float(c)
        breakeven_m1_c = ((p_ask - p_mid) + tk_fee_m1) * 100.0
        breakeven_m05_c = ((p_ask - p_mid) + tk_fee_m05) * 100.0

        # Winner's Curse benchmark at 50c mid (`E[P_true] = 54c`, 75% jump to 58c w/ 10% fill, 25% drop to 42c w/ 90% fill)
        ioc_fee_51 = KalshiExactFeeCalculator.fee_usd(0.51, 100, coeff=0.07) / 100.0
        ioc_ev_cents = (0.54 - 0.51 - ioc_fee_51) * 100.0
        pi_fill = 0.75 * 0.10 + 0.25 * 0.90  # 0.30
        cond_p_true = (0.75 * 0.10 * 0.58 + 0.25 * 0.90 * 0.42) / pi_fill  # 0.46
        mk_ev_m0_cents = pi_fill * (cond_p_true - 0.49) * 100.0  # -0.900c
        mk_fee_49 = KalshiExactFeeCalculator.fee_usd(0.49, 100, coeff=0.0175) / 100.0
        mk_ev_desig_cents = pi_fill * (cond_p_true - 0.49 - mk_fee_49) * 100.0  # -1.031c

        # Murphy (1973) BSS > 0 yet negative EV counterexample ({0.48, 0.52} vs 0.50 mid)
        bs_mkt = 0.2500
        bs_mod = 0.48 * 0.52  # 0.2496
        bss_pct = (1.0 - bs_mod / bs_mkt) * 100.0  # +0.1600%
        murphy_taker_ev_cents = (0.52 - 0.51 - ioc_fee_51) * 100.0  # -0.7493c

        hurdle_table: List[Dict[str, Any]] = []
        for pm in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95):
            pa = min(0.999, pm + 0.01)
            pb = max(0.001, pm - 0.01)
            f_m1 = KalshiExactFeeCalculator.fee_usd(pa, 100, coeff=0.07, series_multiplier=1.0) / 100.0
            f_m05 = KalshiExactFeeCalculator.fee_usd(pa, 100, coeff=0.07, series_multiplier=0.5) / 100.0
            f_mk = KalshiExactFeeCalculator.fee_usd(pb, 100, coeff=0.0175, series_multiplier=1.0) / 100.0
            hurdle_table.append(
                {
                    "mid_prob": pm,
                    "ask_prob": round(pa, 2),
                    "taker_fee_m1_cents": round(f_m1 * 100.0, 3),
                    "breakeven_edge_m1_cents": round((0.01 + f_m1) * 100.0, 3),
                    "breakeven_edge_m05_cents": round((0.01 + f_m05) * 100.0, 3),
                    "desig_maker_fee_cents": round(f_mk * 100.0, 3),
                }
            )

        return {
            "selected_mid_prob": round(p_mid, 3),
            "breakeven_taker_edge_m1_cents": round(breakeven_m1_c, 3),
            "breakeven_taker_edge_m05_cents": round(breakeven_m05_c, 3),
            "winners_curse_benchmark": {
                "unconditional_true_prob_cents": 54.0,
                "maker_fill_prob_pct": round(pi_fill * 100.0, 1),
                "conditional_true_prob_given_fill_cents": round(cond_p_true * 100.0, 2),
                "directional_ioc_taker_ev_cents": round(ioc_ev_cents, 3),
                "directional_post_only_m0_ev_cents": round(mk_ev_m0_cents, 3),
                "directional_post_only_desig_ev_cents": round(mk_ev_desig_cents, 3),
                "verdict": "USE_IOC_WHEN_INFORMED_FIRST_MOVER_NEVER_DIRECTIONAL_POST_ONLY",
            },
            "murphy_bss_counterexample": {
                "brier_skill_score_pct": round(bss_pct, 4),
                "edge_vs_mid_cents": 2.0,
                "net_taker_ev_cents": round(murphy_taker_ev_cents, 4),
                "lesson": "BSS > 0 (+0.16%) still loses -0.749c/ct when edge < 2.749c taker hurdle.",
            },
            "fee_rebate_tier1_wall": {
                "min_effective_volume": 2_000_000,
                "notional_at_50c_usd": 4_000_000.0,
                "gross_m1_taker_fees_required_usd": 140_000.0,
                "multiple_of_25k_club_fund_x": 5.60,
            },
            "ncaab_5451_game_empirical": {
                "optimistic_1m_pnl_usd": 97_863.05,
                "trade_backed_model_b_pnl_usd": 543.07,
                "breakeven_extra_slippage_cents": 0.612,
                "pm_moves_to_kalshi_1m_pct": 7.17,
                "kalshi_moves_to_pm_1m_pct": 2.07,
                "kalshi_leadership_ratio_x": 3.46,
            },
            "hurdle_table": hurdle_table,
        }


# ═══════════════════════════════════════════════════════════════════════════
# 5. R3 & R4: TAIL-PARLAY COPULA, LUNDBERG RUIN & DUAL-TRACK CLUB FLOOR ENGINE
# ═══════════════════════════════════════════════════════════════════════════


class TailParlayAndClubFloorEngine:
    """
    Prices low-probability multi-leg combos via exact Student-t_5 quadrature, solves
    exact discrete Lundberg ruin exponents `r*`, and enforces Surplus-Capital Quarter-Kelly
    so the `$25,000` MFAMS club mandate never breaches its `$23,125` (`92.5%`) floor.
    """

    CLUB_MANDATE_USD: float = 25_000.0
    CLUB_HARD_FLOOR_USD: float = 23_125.0  # 92.5% principal floor ($1,875 total risk budget)

    @staticmethod
    def solve_discrete_lundberg_exponent(
        p_true: float,
        b_net_odds: float,
        f_stake_frac: float,
    ) -> float:
        """
        Solves `p * (1 + b*f)^(-r) + (1 - p) * (1 - f)^(-r) = 1` for `r > 0` via bisection.
        Returns `0.0` if `EV <= 0` or `f >= f_max` (certain barrier breach).
        """
        p = _req_float("p_true", p_true, lo=1e-6, hi=1.0 - 1e-6)
        b = _req_float("b_net_odds", b_net_odds, strictly_pos=True)
        f = _req_float("f_stake_frac", f_stake_frac, strictly_pos=True, hi=0.999)
        if p * b - (1.0 - p) <= 1e-15:
            return 0.0

        log_win = math.log1p(b * f)
        log_loss = math.log1p(-f)
        # Positive log-growth rate g(f) = p*ln(1+bf) + (1-p)*ln(1-f) > 0 is necessary & sufficient for r* > 0
        if p * log_win + (1.0 - p) * log_loss <= 0.0:
            return 0.0

        def _mgf(r_val: float) -> float:
            try:
                return p * math.expm1(-r_val * log_win) + (1.0 - p) * math.expm1(-r_val * log_loss)
            except OverflowError:
                return 1e9

        lo_r = 1e-8
        if _mgf(lo_r) >= 0.0:
            return 0.0

        hi_r = 1.0
        while _mgf(hi_r) < 0.0 and hi_r < 1e7:
            hi_r *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo_r + hi_r)
            if _mgf(mid) < 0.0:
                lo_r = mid
            else:
                hi_r = mid
        return 0.5 * (lo_r + hi_r)

    @classmethod
    def evaluate_tail_parlay_ticket(
        cls,
        *,
        leg_prob: float = 0.15,
        n_legs: int = 2,
        rho: float = 0.60,
        market_ask_cents: float = 2.30,
        contracts: int = 100,
        bankroll_usd: float = 1_500.0,
        k_cluster: int = 5,
        is_combo_maker: bool = False,
        michigan_resident: bool = True,
        is_sports_parlay: bool = False,
    ) -> Dict[str, Any]:
        p_leg = _req_float("leg_prob", leg_prob, lo=0.01, hi=0.95)
        n = _req_int("n_legs", n_legs, lo=2, hi=6)
        r = _req_float("rho", rho, lo=0.0, hi=0.95)
        p_mkt = _req_float("market_ask_cents", market_ask_cents, lo=0.1, hi=95.0) / 100.0
        c = _req_int("contracts", contracts, lo=1, hi=100_000)
        w = _req_float("bankroll_usd", bankroll_usd, lo=50.0, hi=10_000_000.0)
        k_corr = _req_int("k_cluster", k_cluster, lo=1, hi=50)

        legs = tuple(p_leg for _ in range(n))
        p_ind = p_leg ** n
        p_gauss = exact_equicorrelated_gaussian_copula_prob(legs, r)
        p_t5 = exact_equicorrelated_student_t5_copula_prob(legs, r)

        fee_coeff = 0.035 if is_combo_maker else 0.07
        fee_total_usd = KalshiExactFeeCalculator.fee_usd(p_mkt, c, coeff=fee_coeff)
        fee_per_ct = fee_total_usd / float(c)
        fee_pct_stake = (fee_per_ct / p_mkt) * 100.0
        p_eff = p_mkt + fee_per_ct

        ev_per_ct = p_t5 - p_eff
        roi_pct = (ev_per_ct / p_eff) * 100.0
        f_full_kelly = max(0.0, (p_t5 - p_eff) / max(1e-9, 1.0 - p_eff))
        f_quarter_kelly = 0.25 * f_full_kelly
        b_odds = (1.0 - p_eff) / p_eff

        # Parameter-uncertainty 0.5x edge haircut diagnostic (shrinks model edge halfway toward market ask)
        p_t5_haircut = p_mkt + 0.5 * (p_t5 - p_mkt)
        ev_haircut_ct = p_t5_haircut - p_eff
        roi_haircut_pct = (ev_haircut_ct / p_eff) * 100.0
        f_full_kelly_haircut = max(0.0, ev_haircut_ct / max(1e-9, 1.0 - p_eff))

        # Losing streak probabilities `(1 - p_t5)^N`
        streak_20_pct = ((1.0 - p_t5) ** 20) * 100.0
        streak_40_pct = ((1.0 - p_t5) ** 40) * 100.0
        streak_60_pct = ((1.0 - p_t5) ** 60) * 100.0

        # Track 1 ($1,500, 20% soft DD -> alpha = 0.80) vs Track 2 ($25,000, $23,125 floor -> dynamic cushion)
        is_club = w >= 15_000.0
        r_qk = cls.solve_discrete_lundberg_exponent(p_t5, b_odds, f_quarter_kelly) if f_quarter_kelly > 0 else 0.0
        if is_club:
            club_cushion_usd = max(0.0, w - cls.CLUB_HARD_FLOOR_USD)
            surplus_ratio = club_cushion_usd / w
            alpha_club = min(1.0, cls.CLUB_HARD_FLOOR_USD / w)
        else:
            surplus_ratio = (cls.CLUB_MANDATE_USD - cls.CLUB_HARD_FLOOR_USD) / cls.CLUB_MANDATE_USD  # 0.075 reference
            alpha_club = cls.CLUB_HARD_FLOOR_USD / cls.CLUB_MANDATE_USD  # 0.925 reference
        f_surplus_qk = 0.25 * surplus_ratio * f_full_kelly
        r_surplus = cls.solve_discrete_lundberg_exponent(p_t5, b_odds, f_surplus_qk) if f_surplus_qk > 0 else 0.0

        # r == 0 implies certain barrier breach (alpha^0 = 100%), never 0.0%
        breach_t1_qk_pct = ((0.80 ** r_qk) * 100.0) if r_qk > 0 else 100.0
        breach_club_naive_qk_pct = ((alpha_club ** r_qk) * 100.0) if r_qk > 0 else 100.0
        breach_club_surplus_qk_pct = (
            100.0
            if (is_club and w <= cls.CLUB_HARD_FLOOR_USD)
            else (((alpha_club ** r_surplus) * 100.0) if r_surplus > 0 else 100.0)
        )

        # Recommended dollar sizing for current `w`
        if ev_per_ct <= 0.0:
            rec_total_slate_usd = 0.0
            rec_per_leg_usd = 0.0
            verdict = "REJECT_NEGATIVE_EV_LOTTO_TRAP"
        elif is_club:
            if w <= cls.CLUB_HARD_FLOOR_USD:
                rec_total_slate_usd = 0.0
                rec_per_leg_usd = 0.0
                verdict = "CLUB_BELOW_23125_FLOOR_HALTED"
            else:
                rec_total_slate_usd = min(25.0, w * f_surplus_qk)
                rec_per_leg_usd = rec_total_slate_usd / float(k_corr)
                verdict = "SURPLUS_QUARTER_KELLY_CLUSTER_CAPPED"
        else:
            rec_total_slate_usd = min(w * 0.04, w * f_quarter_kelly)
            rec_per_leg_usd = rec_total_slate_usd / float(k_corr)
            verdict = "PERSONAL_QUARTER_KELLY_DIV_K_CLUSTER"

        if is_sports_parlay and michigan_resident:
            rec_total_slate_usd = 0.0
            rec_per_leg_usd = 0.0
            verdict = "MI_KALSHI_SPORTS_BLOCKED_OUT_OF_STATE_ONLY"

        return {
            "jurisdiction_tag": (
                "[SPORTS — OUT-OF-STATE / READ-ONLY MI]"
                if is_sports_parlay
                else "[NON-SPORTS — MI LEGAL]"
            ),
            "is_sports_parlay": bool(is_sports_parlay),
            "is_combo_maker": bool(is_combo_maker),
            "leg_prob": round(p_leg, 4),
            "n_legs": n,
            "rho": round(r, 3),
            "market_ask_cents": round(p_mkt * 100.0, 3),
            "independent_prob_cents": round(p_ind * 100.0, 4),
            "gaussian_copula_prob_cents": round(p_gauss * 100.0, 4),
            "student_t5_copula_prob_cents": round(p_t5 * 100.0, 4),
            "fee_drag_pct_of_stake": round(fee_pct_stake, 2),
            "effective_cost_cents": round(p_eff * 100.0, 4),
            "ev_per_contract_cents": round(ev_per_ct * 100.0, 4),
            "roi_pct": round(roi_pct, 2),
            "haircut_50pct_true_prob_cents": round(p_t5_haircut * 100.0, 4),
            "haircut_50pct_ev_per_contract_cents": round(ev_haircut_ct * 100.0, 4),
            "haircut_50pct_roi_pct": round(roi_haircut_pct, 2),
            "haircut_50pct_full_kelly_pct": round(f_full_kelly_haircut * 100.0, 4),
            "full_kelly_pct": round(f_full_kelly * 100.0, 4),
            "quarter_kelly_pct": round(f_quarter_kelly * 100.0, 4),
            "surplus_club_kelly_pct": round(f_surplus_qk * 100.0, 4),
            "losing_streak_20_40_60_pct": [
                round(streak_20_pct, 2),
                round(streak_40_pct, 2),
                round(streak_60_pct, 2),
            ],
            "lundberg_r_quarter_kelly": round(r_qk, 4),
            "lundberg_r_surplus_kelly": round(r_surplus, 2),
            "track1_20pct_dd_breach_bound_pct": round(breach_t1_qk_pct, 2),
            "club_23125_floor_naive_qk_breach_pct": round(breach_club_naive_qk_pct, 2),
            "club_23125_floor_surplus_qk_breach_pct": round(breach_club_surplus_qk_pct, 4),
            "recommended_total_slate_stake_usd": round(rec_total_slate_usd, 2),
            "recommended_per_ticket_stake_usd": round(rec_per_leg_usd, 2),
            "k_cluster": k_corr,
            "verdict": verdict,
        }

    @classmethod
    def build_three_canonical_parlay_cases(cls) -> List[Dict[str, Any]]:
        """Builds the 3 verified blueprint archetypes (Case A Lotto Trap, Case B Correlated MVE, Case C NO RFQ)."""
        # Case A: 4-leg uncorrelated lotto (p_i=0.35, rho=0, ask=1.8c & 1.9c)
        p_ind_4 = 0.35 ** 4  # 1.5006c
        f_a18 = KalshiExactFeeCalculator.fee_usd(0.018, 100, coeff=0.07) / 100.0
        roi_a18 = ((p_ind_4 - (0.018 + f_a18)) / (0.018 + f_a18)) * 100.0
        f_a19 = KalshiExactFeeCalculator.fee_usd(0.019, 100, coeff=0.07) / 100.0
        roi_a19 = ((p_ind_4 - (0.019 + f_a19)) / (0.019 + f_a19)) * 100.0

        # Case B: 2-leg correlated cross-domain MVE (p=0.15, rho=0.60, ask=2.30c)
        case_b = cls.evaluate_tail_parlay_ticket(
            leg_prob=0.15, n_legs=2, rho=0.60, market_ask_cents=2.30, contracts=100, bankroll_usd=1_500.0
        )

        # Case C: Passive NO Combo Maker @ 94.0c (true NO = 95.8%, un-rebated 0.035 combo maker fee)
        f_c = KalshiExactFeeCalculator.fee_usd(0.94, 100, coeff=0.035) / 100.0  # $0.0020
        p_eff_c = 0.94 + f_c  # $0.9420
        ev_c = 0.958 - p_eff_c  # +$0.0160
        roc_c = (ev_c / p_eff_c) * 100.0  # +1.70%
        kelly_c = (0.958 - p_eff_c) / (1.0 - p_eff_c) * 100.0  # 27.62%

        return [
            {
                "case_id": "CASE_A_UNCORRELATED_LOTTO",
                "name": "4-Leg Uncorrelated Lotto (p=0.35^4, rho=0.00)",
                "tag": "[TRAP — DO NOT BUY]",
                "true_prob_cents": round(p_ind_4 * 100.0, 3),
                "effective_cost_cents": round((0.018 + f_a18) * 100.0, 3),
                "roi_pct": round(roi_a18, 2),
                "roi_with_moshrefi_pct": round(roi_a19, 2),
                "kelly_pct": 0.0,
                "verdict": "LOSES -22.0% TO -26.1% ROI (Compounded Spread + 6.9% Fee Drag)",
            },
            {
                "case_id": "CASE_B_CORRELATED_MVE_TAIL",
                "name": "2-Leg Cross-Domain Political/Macro MVE (p=0.15, rho=0.60, t_5)",
                "tag": "[NON-SPORTS — MI LEGAL]",
                "true_prob_cents": case_b["student_t5_copula_prob_cents"],
                "effective_cost_cents": case_b["effective_cost_cents"],
                "roi_pct": case_b["roi_pct"],
                "roi_with_moshrefi_pct": case_b["roi_pct"],
                "kelly_pct": case_b["full_kelly_pct"],
                "verdict": "+191.2% ROI WHEN RFQ PRICER MULTIPLIES MARGINALS NAIVELY",
            },
            {
                "case_id": "CASE_C_PASSIVE_NO_RFQ_MAKER",
                "name": "Passive NO Combo Maker Fading Overpriced Cross-Game Lotto (@94c)",
                "tag": "[OUT-OF-STATE SPORTS / MVE]",
                "true_prob_cents": 95.80,
                "effective_cost_cents": round(p_eff_c * 100.0, 2),
                "roi_pct": round(roc_c, 2),
                "roi_with_moshrefi_pct": round(roc_c, 2),
                "kelly_pct": round(kelly_c, 2),
                "verdict": "+1.70% ROC HARVESTING RETAIL MOSHREFI OVERPRICING (3s RFQ Gate)",
            },
        ]


# ═══════════════════════════════════════════════════════════════════════════
# 6. CACHED SNAPSHOT BUILDER FOR FASTAPI, CLI & COCKPIT WEBAPP
# ═══════════════════════════════════════════════════════════════════════════


@functools.lru_cache(maxsize=1)
def _cached_static_alpha_sections() -> Dict[str, Any]:
    """Computes parameter-independent strategy benchmarks, R2 diagnostics, canonical cases, and fee table once."""
    return {
        "s2": KalshiNetNewStrategiesEngine.evaluate_s_new_2_subpenny_tails(),
        "s3": KalshiNetNewStrategiesEngine.evaluate_s_new_3_nonsports_mve_rfq(),
        "s4": KalshiNetNewStrategiesEngine.evaluate_s_new_4_settlement_floor_float(),
        "s5": KalshiNetNewStrategiesEngine.evaluate_s_new_5_collateral_apy_wedge(),
        "s6": KalshiNetNewStrategiesEngine.evaluate_s_new_6_range_threshold_parity(),
        "directional": DirectionalPredictionEvaluator.evaluate_directional_diagnostics(),
        "canonical_cases": TailParlayAndClubFloorEngine.build_three_canonical_parlay_cases(),
        "fee_table": KalshiExactFeeCalculator.build_verified_fee_schedule_table(),
    }


@functools.lru_cache(maxsize=64)
def _cached_alpha_parlay_snapshot(
    bankroll_usd: float,
    leg_prob: float,
    n_legs: int,
    rho: float,
    combo_ask_cents: float,
    k_cluster: int,
    michigan_resident: bool,
    is_combo_maker: bool,
    is_sports_parlay: bool,
) -> Dict[str, Any]:
    static = _cached_static_alpha_sections()
    s1 = KalshiNetNewStrategiesEngine.evaluate_s_new_1_collateral_return(bankroll_usd=bankroll_usd)
    s7 = KalshiNetNewStrategiesEngine.evaluate_s_new_7_skellam_sports_hook(michigan_resident=michigan_resident)

    custom_parlay = TailParlayAndClubFloorEngine.evaluate_tail_parlay_ticket(
        leg_prob=leg_prob,
        n_legs=n_legs,
        rho=rho,
        market_ask_cents=combo_ask_cents,
        contracts=100,
        bankroll_usd=bankroll_usd,
        k_cluster=k_cluster,
        is_combo_maker=is_combo_maker,
        michigan_resident=michigan_resident,
        is_sports_parlay=is_sports_parlay,
    )

    return {
        "bankroll_usd": round(bankroll_usd, 2),
        "michigan_resident": bool(michigan_resident),
        "is_combo_maker": bool(is_combo_maker),
        "is_sports_parlay": bool(is_sports_parlay),
        "track_mode": "TRACK_2_MFAMS_CLUB_25K_FLOOR_23125" if bankroll_usd >= 15_000.0 else "TRACK_1_PERSONAL_HIGH_GROWTH",
        "net_new_strategies": [s1, static["s2"], static["s3"], static["s4"], static["s5"], static["s6"], s7],
        "directional_evaluation": static["directional"],
        "interactive_parlay_ticket": custom_parlay,
        "canonical_parlay_cases": static["canonical_cases"],
        "verified_fee_schedule": static["fee_table"],
    }


def build_default_kalshi_alpha_parlay_snapshot(
    bankroll_usd: float = 1_500.0,
    *,
    leg_prob: float = 0.15,
    n_legs: int = 2,
    rho: float = 0.60,
    combo_ask_cents: float = 2.30,
    k_cluster: int = 5,
    michigan_resident: bool = True,
    is_combo_maker: bool = False,
    is_sports_parlay: bool = False,
) -> Dict[str, Any]:
    """Public entrypoint returning a deep-copied fresh snapshot of the Kalshi New-Alpha & Parlay lab."""
    w = round(_req_float("bankroll_usd", bankroll_usd, lo=50.0, hi=10_000_000.0), 2)
    lp = round(_req_float("leg_prob", leg_prob, lo=0.01, hi=0.95), 4)
    nl = _req_int("n_legs", n_legs, lo=2, hi=6)
    rh = round(_req_float("rho", rho, lo=0.0, hi=0.95), 3)
    ask = round(_req_float("combo_ask_cents", combo_ask_cents, lo=0.1, hi=95.0), 3)
    kc = _req_int("k_cluster", k_cluster, lo=1, hi=50)
    snap = _cached_alpha_parlay_snapshot(
        w, lp, nl, rh, ask, kc, bool(michigan_resident), bool(is_combo_maker), bool(is_sports_parlay)
    )
    return copy.deepcopy(snap)
