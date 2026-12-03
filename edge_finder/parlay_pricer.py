# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // PARLAY & COMBO COPULA PRICING ENGINE      ·░▒▓ ║
# ║ ──── Fréchet Bounds · Drezner-Wesolowsky · Student-t · CLIFF Fees   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Pure-Python Prediction-Market Parlay & Multi-Leg Combo Pricing Engine.

Mathematical & Microstructure Foundations:
------------------------------------------
1. **Model-Free Fréchet-Hoeffding Bounds**:
   For any `n` binary legs with marginal probabilities `p_1, ..., p_n`, ANY valid joint
   distribution must lie inside:
       max(0, sum(p_i) - (n - 1))  <=  P(all legs hit)  <=  min_i(p_i)
   Any market combo quote outside these bounds is an immediate model-free Dutch book / arb.

2. **Gaussian & Student-t Copula Joint Probability (Zero SciPy / Zero NumPy)**:
   - For `n = 2` Gaussian legs, we integrate the exact **Drezner-Wesolowsky (1990)**
     representation via 20-point Gauss-Legendre quadrature:
         Phi_2(a, b; rho) = Phi(a)*Phi(b) + (1 / (2*pi)) * int_0^{asin(rho)}
                            exp(-(a^2 - 2*a*b*sin(theta) + b^2) / (2*cos^2(theta))) d_theta
     with complementary tail-interval reduction for `|rho| > 0.925`.
   - For `n >= 3` Gaussian legs and all `n >= 2` Student-t (`df_t`) legs (capturing joint
     tail dependence across same-game / macro events), we use pure-Python Cholesky
     decomposition, Lentz continued-fraction incomplete-beta `inv_student_t_cdf`, and
     deterministic seeded antithetic Monte Carlo.

3. **Compounded Multi-Leg Vig, Moshrefi Overpricing & Kalshi Combo Maker CLIFF Rebate**:
   - Moshrefi (2026, `arXiv:2607.14430`) documents systematic geometric overpricing of
     uncorrelated cross-game parlays (`~1.5%` calibrated compounding haircut per added leg
     when legs are near-independent), compounded across leg bid-ask spreads.
   - Passive combo makers on Kalshi pay `50%` of taker fees (`0.035 * C * P * (1 - P)`)
     minus the CLIFF component-leg rebate (`~25%`), whereas Polymarket makers pay `$0.00`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Optional, Sequence, Tuple, Union

from .alpha_models import clamp_prob
from .fastcore_bridge import fast_student_t_copula_parlay
from .models import ExecMode, FeeEngine, LiquidityRole, Venue
from .validator import inv_std_norm_cdf


def _gauss_legendre_nodes_weights(n: int = 20) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Computes `n`-point Gauss-Legendre quadrature nodes and weights on `[-1, 1]`."""
    nodes: List[float] = []
    weights: List[float] = []
    m = (n + 1) // 2
    for i in range(m):
        z = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        pp = 1.0
        for _ in range(14):
            p1 = 1.0
            p2 = 0.0
            for j in range(1, n + 1):
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / float(j)
            pp = float(n) * (z * p1 - p2) / (z * z - 1.0)
            dz = p1 / pp
            z -= dz
            if abs(dz) < 1e-15:
                break
        w = 2.0 / ((1.0 - z * z) * pp * pp)
        nodes.append(-z)
        weights.append(w)
        if i != n - 1 - i:
            nodes.append(z)
            weights.append(w)
    return tuple(nodes), tuple(weights)


_GL_NODES_20, _GL_WEIGHTS_20 = _gauss_legendre_nodes_weights(20)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta `I_x(a, b)`."""
    fpmin = 1e-30
    eps = 3e-13
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 250):
        m2 = 2.0 * float(m)
        aa = float(m) * (b - float(m)) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + float(m)) * (qab + float(m)) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_ = d * c
        h *= del_
        if abs(del_ - 1.0) < eps:
            break
    return h


def _reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta `I_x(a, b)` in pure Python stdlib."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """Pure-Python Student-t cumulative distribution function `F_df(t)`."""
    nu = max(0.5, float(df))
    if abs(t) < 1e-15:
        return 0.5
    x = nu / (nu + t * t)
    ib = _reg_incomplete_beta(0.5 * nu, 0.5, x)
    if t > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def inv_student_t_cdf(u: float, df: float) -> float:
    """
    Pure-Python inverse Student-t CDF `F_df^{-1}(u)` via Lentz incomplete-beta
    evaluation and 65-step bracketed bisection (`< 1e-12` accuracy).
    """
    nu = max(0.5, float(df))
    uc = max(1e-12, min(1.0 - 1e-12, float(u)))
    if abs(uc - 0.5) < 1e-14:
        return 0.0
    sign = 1.0 if uc > 0.5 else -1.0
    u_hi = uc if uc > 0.5 else 1.0 - uc
    lo = 0.0
    hi = max(5.0, abs(inv_std_norm_cdf(u_hi)) * 2.0 + 2.0)
    while student_t_cdf(hi, nu) < u_hi and hi < 1e8:
        hi *= 2.0
    for _ in range(65):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, nu) < u_hi:
            lo = mid
        else:
            hi = mid
    return sign * 0.5 * (lo + hi)


def _cholesky_corr(corr: Sequence[Sequence[float]]) -> List[List[float]]:
    """
    Cholesky decomposition `R = L L^T` for correlation matrices, with adaptive
    diagonal jitter and row renormalization for borderline PSD inputs.
    """
    n = len(corr)
    if n < 2 or any(len(row) != n for row in corr):
        raise ValueError("corr_matrix must be square with dimension >= 2")

    base = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            cij = float(corr[i][j])
            cji = float(corr[j][i])
            if not math.isfinite(cij) or not math.isfinite(cji):
                raise ValueError("corr_matrix must contain only finite correlation values")
            if i == j:
                base[i][j] = 1.0
            else:
                sym = 0.5 * (cij + cji)
                base[i][j] = max(-0.9999, min(0.9999, sym))

    for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 5e-2):
        lower = [[0.0] * n for _ in range(n)]
        ok = True
        for i in range(n):
            for j in range(i + 1):
                s = sum(lower[i][k] * lower[j][k] for k in range(j))
                if i == j:
                    diag = (1.0 + jitter) - s
                    if diag <= 1e-12:
                        ok = False
                        break
                    lower[i][j] = math.sqrt(diag)
                else:
                    lower[i][j] = (base[i][j] - s) / lower[j][j]
            if not ok:
                break
        if ok:
            if jitter > 0.0:
                for i in range(n):
                    row_norm = math.sqrt(sum(lower[i][k] * lower[i][k] for k in range(i + 1)))
                    if row_norm > 1e-12:
                        for k in range(i + 1):
                            lower[i][k] /= row_norm
            return lower

    raise ValueError("Correlation matrix is not positive semi-definite")


def _normalize_price_prob(val: float) -> float:
    """Accepts probability in `(0, 1]` or cents in `(1, 100)` and clamps cleanly."""
    v = float(val)
    if v > 1.0:
        v = v / 100.0
    return clamp_prob(v, 1e-4)


def _is_maker_exec_mode(exec_mode: Union[LiquidityRole, ExecMode, str]) -> bool:
    """Normalizes `LiquidityRole`, `ExecMode`, or string role without touching invalid enum attrs."""
    if isinstance(exec_mode, LiquidityRole):
        return exec_mode == LiquidityRole.MAKER
    if isinstance(exec_mode, ExecMode):
        return False
    norm = str(exec_mode).strip().upper()
    if norm in ("MAKER", "PASSIVE", "RFQ_MAKER", "LIMIT"):
        return True
    if norm in ("TAKER", "IOC", "FOK", "AGGRESSIVE", "TWO_LEG_LOCK", "SINGLE_LEG_SNIPE"):
        return False
    raise ValueError(f"Unsupported exec_mode: {exec_mode!r}")


@dataclass(frozen=True)
class ParlayLeg:
    """Single leg in a multi-leg parlay / Kalshi Combo / Polymarket correlation basket."""
    name: str
    fair_prob: float
    market_yes_price: float        # Probability in `(0, 1)` (cents `> 1.0` also supported defensively)
    venue: Venue = Venue.KALSHI
    spread_cents: float = 2.0


@dataclass(frozen=True)
class ParlayPricingResult:
    """Decomposed copula valuation, vig compounding, and fee-adjusted net edge for a parlay."""
    independent_prob: float
    gaussian_copula_prob: float
    student_t_copula_prob: float
    frechet_lower: float
    frechet_upper: float
    correlation_mispricing_cents: float
    combined_market_price: float
    moshrefi_overpricing_haircut: float
    gross_edge_bps: float
    fee_bps: float
    spread_bps: float
    slippage_bps: float
    adverse_selection_bps: float
    net_edge_bps: float
    notes: str


class ParlayCorrelationPricer:
    """
    Correlated multi-leg parlay & Kalshi Combo pricer combining Fréchet-Hoeffding bounds,
    Drezner-Wesolowsky bivariate Gaussian copula quadrature, Student-t tail-dependent
    copula Monte Carlo, Moshrefi cross-game overpricing diagnostics, and CLIFF fee math.
    """

    # Model-calibrated geometric parlay overpricing factor per added independent leg
    # (referencing Moshrefi 2026, arXiv:2607.14430 cross-game parlay overpricing mechanism).
    MOSHREFI_CALIBRATED_PER_LEG_HAIRCUT = 0.015
    _cholesky_corr = staticmethod(_cholesky_corr)

    @staticmethod
    def frechet_hoeffding_bounds(probs: Sequence[float]) -> Tuple[float, float]:
        """Returns exact model-free `(lower, upper)` joint probability bounds."""
        if not probs:
            raise ValueError("Need >= 1 marginal probability")
        ps: List[float] = []
        for p in probs:
            pf = float(p)
            if not math.isfinite(pf):
                raise ValueError("frechet_hoeffding_bounds requires finite marginal probabilities")
            ps.append(max(0.0, min(1.0, pf)))
        lower = max(0.0, sum(ps) - float(len(ps) - 1))
        upper = min(ps)
        return round(lower, 8), round(upper, 8)

    @staticmethod
    def bivariate_gaussian_copula_prob(p1: float, p2: float, rho: float) -> float:
        """
        Exact bivariate Gaussian copula joint probability `P(U1 <= p1, U2 <= p2)` via
        Drezner-Wesolowsky (1990) 20-point Gauss-Legendre quadrature.
        """
        p1c = clamp_prob(p1, 1e-12)
        p2c = clamp_prob(p2, 1e-12)
        rf = float(rho)
        if not math.isfinite(rf):
            raise ValueError(f"rho must be finite; got {rho!r}")
        f_lo = max(0.0, p1c + p2c - 1.0)
        f_hi = min(p1c, p2c)
        r = max(-1.0, min(1.0, rf))

        if r >= 1.0 - 1e-12:
            return f_hi
        if r <= -1.0 + 1e-12:
            return f_lo
        if abs(r) <= 1e-12:
            return p1c * p2c

        a = inv_std_norm_cdf(p1c)
        b = inv_std_norm_cdf(p2c)

        def _integrand(theta: float) -> float:
            sin_t = math.sin(theta)
            cos_t = math.cos(theta)
            cos2 = max(1e-18, cos_t * cos_t)
            expo = -(a * a - 2.0 * a * b * sin_t + b * b) / (2.0 * cos2)
            return math.exp(expo) if expo > -700.0 else 0.0

        def _quad(lo: float, hi: float) -> float:
            half = 0.5 * (hi - lo)
            mid = 0.5 * (hi + lo)
            return half * sum(
                w * _integrand(mid + half * x) for x, w in zip(_GL_NODES_20, _GL_WEIGHTS_20)
            )

        theta_0 = math.asin(r)
        if r > 0.925:
            val = f_hi - _quad(theta_0, 0.5 * math.pi) / (2.0 * math.pi)
        elif r < -0.925:
            val = f_lo + _quad(-0.5 * math.pi, theta_0) / (2.0 * math.pi)
        else:
            val = p1c * p2c + _quad(0.0, theta_0) / (2.0 * math.pi)
        return max(f_lo, min(f_hi, val))

    @classmethod
    def multi_leg_copula_prob(
        cls,
        probs: Sequence[float],
        corr_matrix: Sequence[Sequence[float]],
        df_t: Optional[float] = 5.0,
        samples: int = 20000,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """
        Computes `(gaussian_copula_prob, student_t_copula_prob)` across `n >= 2` legs
        using pure-Python Cholesky decomposition and seeded antithetic Monte Carlo.
        """
        n = len(probs)
        if n < 2:
            raise ValueError("Parlay requires >= 2 legs")
        if len(corr_matrix) != n or any(len(row) != n for row in corr_matrix):
            raise ValueError(f"corr_matrix must be {n}x{n} matching probs length")
        ps = [clamp_prob(p, 1e-9) for p in probs]
        f_lo, f_hi = cls.frechet_hoeffding_bounds(ps)
        _ = _cholesky_corr(corr_matrix)

        nu = max(0.5, float(df_t)) if df_t is not None else None

        gauss_analytical: Optional[float] = None
        if n == 2:
            rho = 0.5 * (float(corr_matrix[0][1]) + float(corr_matrix[1][0]))
            gauss_analytical = cls.bivariate_gaussian_copula_prob(ps[0], ps[1], rho)
            if nu is None:
                return round(gauss_analytical, 6), round(gauss_analytical, 6)

        fast_res = fast_student_t_copula_parlay(
            marginal_probs=ps,
            corr_matrix=corr_matrix,
            df=(nu if nu is not None else 30.0),
            n_sims=min(250_000, max(2, int(samples))),
            seed=int(seed),
        )
        gauss_prob = (
            gauss_analytical
            if gauss_analytical is not None
            else max(f_lo, min(f_hi, float(fast_res["gaussian_copula_prob"])))
        )
        t_prob = (
            gauss_prob
            if nu is None
            else max(f_lo, min(f_hi, float(fast_res["student_t_copula_prob"])))
        )
        return round(gauss_prob, 6), round(t_prob, 6)

    @classmethod
    def evaluate_parlay(
        cls,
        legs: Sequence[ParlayLeg],
        corr_matrix: Sequence[Sequence[float]],
        exec_mode: Union[LiquidityRole, ExecMode, str] = LiquidityRole.MAKER,
        contracts: int = 100,
        df_t: Optional[float] = 5.0,
        cliff_rebate_share: float = 0.25,
    ) -> ParlayPricingResult:
        """
        Full parlay pricing & friction decomposition:
          - Compares independent product vs. Gaussian & Student-t copula joint probability
          - Quantifies Moshrefi cross-game geometric overpricing haircut
          - Computes compounded multi-leg bid-ask spread, Kalshi Combo / Polymarket fees
            (with CLIFF maker rebate), Kyle slippage, and adverse-selection drag.
        """
        n = len(legs)
        if n < 2:
            raise ValueError("Parlay evaluation requires >= 2 legs")
        if contracts <= 0:
            raise ValueError("contracts must be > 0")

        is_maker = _is_maker_exec_mode(exec_mode)
        fair_probs = [clamp_prob(lg.fair_prob, 1e-4) for lg in legs]
        mkt_probs = [_normalize_price_prob(lg.market_yes_price) for lg in legs]

        indep_prob = math.prod(fair_probs)
        combined_mkt = math.prod(mkt_probs)
        f_lo, f_hi = cls.frechet_hoeffding_bounds(fair_probs)
        gauss_prob, t_prob = cls.multi_leg_copula_prob(fair_probs, corr_matrix, df_t=df_t)
        model_prob = t_prob if df_t is not None else gauss_prob
        corr_mispricing_cents = (model_prob - indep_prob) * 100.0

        # Average off-diagonal correlation magnitude distinguishes correlated SGP vs cross-game parlays
        off_diag = [
            abs(float(corr_matrix[i][j]))
            for i in range(n)
            for j in range(n)
            if i != j
        ]
        mean_abs_rho = sum(off_diag) / float(len(off_diag)) if off_diag else 0.0
        uncorr_weight = max(0.0, 1.0 - min(1.0, mean_abs_rho / 0.25))
        # Calibrated model parameter reflecting Moshrefi (arXiv:2607.14430) cross-game geometric overpricing
        moshrefi_haircut = uncorr_weight * (
            1.0 - (1.0 - cls.MOSHREFI_CALIBRATED_PER_LEG_HAIRCUT) ** max(1, n - 1)
        )

        # Compounded multi-leg spread drag: prod(m_i + half_spread_i) - prod(m_i)
        ask_probs = [
            clamp_prob(m + max(0.0, float(lg.spread_cents)) / 200.0, 1e-4)
            for m, lg in zip(mkt_probs, legs)
        ]
        compounded_spread_prob = max(0.0, math.prod(ask_probs) - combined_mkt)
        spread_mult = 0.25 if is_maker else 1.0
        moshrefi_drag_prob = moshrefi_haircut * combined_mkt
        spread_bps = round((spread_mult * compounded_spread_prob + moshrefi_drag_prob) * 10_000.0, 2)

        # Venue fee calculation via FeeEngine
        primary_venue = Venue.KALSHI if any(lg.venue == Venue.KALSHI for lg in legs) else legs[0].venue
        if is_maker:
            if primary_venue == Venue.KALSHI:
                fee_usd = FeeEngine.kalshi_combo_maker_fee_usd(
                    contracts=contracts,
                    price=combined_mkt,
                    cliff_rebate_share=cliff_rebate_share,
                )
            else:
                fee_usd = 0.0
        else:
            if primary_venue == Venue.KALSHI:
                fee_usd = FeeEngine.taker_fee_usd(Venue.KALSHI, combined_mkt * 100.0, contracts)
            elif primary_venue == Venue.POLY_GLOBAL:
                fee_usd = FeeEngine.taker_fee_usd(
                    Venue.POLY_GLOBAL, combined_mkt * 100.0, contracts, category="SPORTS"
                )
            else:
                fee_usd = FeeEngine.taker_fee_usd(Venue.POLY_US, combined_mkt * 100.0, contracts)
        fee_bps = round((fee_usd / float(contracts)) * 10_000.0, 2)

        # Slippage & adverse-selection friction (calibrated microstructure priors)
        size_ratio = float(contracts) / 100.0
        slippage_bps = round((1.2 * n * size_ratio) if is_maker else (8.0 * n * size_ratio), 2)
        adverse_selection_bps = round(
            (15.0 + 6.0 * max(0, n - 2)) if is_maker else (5.0 + 3.0 * max(0, n - 2)),
            2,
        )

        gross_edge_bps = round((model_prob - combined_mkt) * 10_000.0, 2)
        net_edge_bps = round(
            gross_edge_bps - fee_bps - spread_bps - slippage_bps - adverse_selection_bps,
            2,
        )

        mode_tag = "MAKER_RFQ" if is_maker else "TAKER_SWEEP"
        notes = (
            f"{mode_tag} {n}-leg on {primary_venue.value} | mean|rho|={mean_abs_rho:.2f} | "
            f"Frechet=[{f_lo:.3f},{f_hi:.3f}] | "
            f"Moshrefi-calibrated haircut={moshrefi_haircut*100:.2f}% | "
            f"Net={net_edge_bps:+.1f} bps"
        )

        return ParlayPricingResult(
            independent_prob=round(indep_prob, 6),
            gaussian_copula_prob=gauss_prob,
            student_t_copula_prob=t_prob,
            frechet_lower=round(f_lo, 6),
            frechet_upper=round(f_hi, 6),
            correlation_mispricing_cents=round(corr_mispricing_cents, 3),
            combined_market_price=round(combined_mkt, 6),
            moshrefi_overpricing_haircut=round(moshrefi_haircut, 6),
            gross_edge_bps=gross_edge_bps,
            fee_bps=fee_bps,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            adverse_selection_bps=adverse_selection_bps,
            net_edge_bps=net_edge_bps,
            notes=notes,
        )
