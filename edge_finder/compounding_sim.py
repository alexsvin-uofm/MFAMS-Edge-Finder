# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // SHORT-HORIZON COMPOUNDING OPTIMIZER       ·░▒▓ ║
# ║ ──── Grossman–Zhou DD Control · MacLean First-Passage · Kyle Waterfall ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Short-Horizon Multi-Pod Bankroll Compounding & Wealth-Target Simulator.

Implements Wave 3 Requirement R3 in pure Python standard library:
1. Grossman & Zhou (1993) Drawdown-Controlled Fractional Kelly:
   ``f_eff = kappa * max(0.0, 1.0 - current_dd / max_allowed_dd) * f_kelly``.
2. MacLean, Ziemba & Blazenko (1992) First-Passage Hit Probability before
   Drawdown Barrier (overflow-proof negative-exponent factorization + L'Hopital
   limit as growth rate -> 0).
3. Two-Pass Multi-Pod Capital Waterfall Reallocation anchored directly on
   ``_TIER_STRATEGY_TEMPLATES`` from ``edge_finder/crypto_futures_equities.py``:
   - Maintains exact ``0.00 bps`` algebraic & 2-decimal rounding parity with
     ``BankrollTierComparisonEngine._evaluate_tier``.
   - Enforces ``$5,000`` CME futures margin gating and configurable ``$25,000``
     FINRA Rule 4210 PDT gating (supporting the June 4, 2026 ``SR-FINRA-2025-017``
     / Regulatory Notice ``26-10`` intraday-margin phase-in toggle through
     October 20, 2027).
   - Routes overflow across Kyle-depth ceilings (``$28k`` Kalshi niche, ``$45k``
     15m crypto, ``$22k`` weather, ``$35k`` parlay, ``$500k`` equity VRP/PEAD,
     ``$1.5M`` CME micros, ``$2.5M`` cash-and-carry).
4. Deterministic seeded Monte Carlo trajectories (``30d / 90d / 180d / 365d``),
   milestone hit-day distributions (``$10k / $25k / $100k``), and head-to-head
   comparisons against ``Full Kelly 1.0x``, ``Naive 15m Crypto Taker``, and
   ``Uncapped 0DTE Buyer`` failure modes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .crypto_futures_equities import (
    _TIER_STRATEGY_TEMPLATES,
    BankrollTierComparisonEngine,
    BankrollTierSpec,
    StrategyEdgeDecomposition,
    _TierStrategyTemplate,
)


_DEFAULT_HORIZONS: Tuple[int, ...] = (30, 90, 180, 365)
_DEFAULT_MILESTONES_USD: Tuple[float, ...] = (10_000.0, 25_000.0, 100_000.0)
_DEFAULT_GRID_BANKROLLS: Tuple[float, ...] = (1_000.0, 2_500.0, 10_000.0, 25_000.0, 100_000.0)
_DEPLOYABLE_FRACTION: float = 0.65
_PASS1_DIVERSIFICATION_CAP: float = 0.55
_FUTURES_MARGIN_MIN_USD: float = 5_000.0
_PDT_RELAXED_EQUITY_POOL_USD: float = 5_000.0
_MILESTONE_SIM_FLOOR_DAYS: int = 1095


@dataclass(frozen=True)
class CompoundingConfig:
    """Configuration for short-horizon Grossman–Zhou multi-pod compounding simulation."""

    starting_bankroll_usd: float = 2_500.0
    horizons_days: Tuple[int, ...] = _DEFAULT_HORIZONS
    kappa: float = 0.25
    max_allowed_dd: float = 0.20
    pdt_threshold_usd: float = 25_000.0
    enforce_pdt_gate: bool = True
    num_paths: int = 500
    seed: int = 42


@dataclass(frozen=True)
class HorizonTrajectoryStats:
    """Closed-form & seeded Monte Carlo bankroll distribution at a fixed horizon."""

    horizon_days: int
    closed_form_median_usd: float
    closed_form_mean_usd: float
    p5_usd: float
    p25_usd: float
    p50_usd: float
    p75_usd: float
    p95_usd: float
    expected_cagr_pct: float
    dd_breach_prob: float
    avg_max_dd_pct: float


@dataclass(frozen=True)
class MilestoneHitStats:
    """First-passage probability and time-to-target statistics for a dollar milestone."""

    milestone_usd: float
    already_reached: bool
    maclean_hit_before_dd_prob: float
    mc_hit_prob: float
    expected_days_to_hit: Optional[float]
    median_days_to_hit: Optional[float]
    closed_form_expected_days: Optional[float] = None


@dataclass(frozen=True)
class FailureModeComparison:
    """Head-to-head 365-day & terminal comparison against naive sizing/strategy traps."""

    strategy_id: str
    strategy_name: str
    is_recommended: bool
    p5_365d_usd: float
    p50_365d_usd: float
    p95_365d_usd: float
    terminal_p50_usd: float
    dd_breach_prob: float
    severe_50pct_dd_prob: float
    avg_max_dd_pct: float
    annual_log_growth_pct: float
    verdict: str


@dataclass(frozen=True)
class CompoundingSimulationResult:
    """Complete output of ``ShortHorizonCompoundingOptimizer.simulate``."""

    config: CompoundingConfig
    starting_bankroll_usd: float
    pdt_unlocked_at_start: bool
    futures_margin_unlocked_at_start: bool
    initial_allocation: Tuple[Dict[str, Any], ...]
    initial_grossman_zhou_multiplier: float
    initial_annual_log_growth_pct: float
    initial_annual_vol_pct: float
    horizons: Tuple[HorizonTrajectoryStats, ...]
    milestones: Tuple[MilestoneHitStats, ...]
    failure_modes: Tuple[FailureModeComparison, ...]
    pdt_transition_note: str


# Pre-extracted immutable template kernel for fast inner-loop MC evaluation.
# Tuple fields:
# (idx, strategy_id, strategy_name, venue_asset_class, base_req_pool, cap,
#  gross_bps, fee_bps, half_spread_bps, base_slip_bps, as_bps, sig, sig2, inv_sig2,
#  f_kelly_cap, turns_per_year, requires_pdt, requires_futures_margin, edge_thesis)
_TemplateKernel = Tuple[
    int,
    str,
    str,
    str,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    bool,
    bool,
    str,
]


def _build_template_kernels() -> Tuple[_TemplateKernel, ...]:
    kernels: List[_TemplateKernel] = []
    for idx, tmpl in enumerate(_TIER_STRATEGY_TEMPLATES):
        cap = max(1.0, float(tmpl.capacity_ceiling_usd))
        sig = max(0.01, float(tmpl.win_std_pct) / 100.0)
        sig2 = sig * sig
        f_kelly_cap = 2.00 if tmpl.is_delta_neutral else 0.48
        kernels.append(
            (
                idx,
                tmpl.strategy_id,
                tmpl.strategy_name,
                tmpl.venue_asset_class,
                float(tmpl.required_pool_usd),
                cap,
                round(float(tmpl.gross_edge_bps), 2),
                round(float(tmpl.fee_bps), 2),
                round(float(tmpl.half_spread_bps), 2),
                float(tmpl.base_slippage_bps),
                round(float(tmpl.adverse_selection_bps), 2),
                sig,
                sig2,
                1.0 / sig2,
                f_kelly_cap,
                float(tmpl.turns_per_year),
                bool(tmpl.requires_pdt),
                bool(tmpl.requires_futures_margin),
                tmpl.edge_thesis,
            )
        )
    return tuple(kernels)


_TEMPLATE_KERNELS: Tuple[_TemplateKernel, ...] = _build_template_kernels()


def _get_template_by_id(strategy_id: str) -> _TierStrategyTemplate:
    for tmpl in _TIER_STRATEGY_TEMPLATES:
        if tmpl.strategy_id == strategy_id:
            return tmpl
    raise KeyError(f"Unknown strategy template: {strategy_id}")


def _sanitize_float(
    raw: Any,
    fallback: float,
    low: Optional[float] = None,
    high: Optional[float] = None,
) -> float:
    if raw is None or isinstance(raw, bool):
        val = float(fallback)
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            val = float(fallback)
    if not math.isfinite(val):
        val = float(fallback)
    if low is not None and val < low:
        val = low
    if high is not None and val > high:
        val = high
    return val


def _sanitize_int(raw: Any, fallback: int) -> int:
    if raw is None or isinstance(raw, bool):
        return fallback
    if isinstance(raw, float) and not math.isfinite(raw):
        return fallback
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return fallback


def _sanitize_config(config: Optional[CompoundingConfig]) -> CompoundingConfig:
    if config is None:
        return CompoundingConfig()
    w0 = _sanitize_float(config.starting_bankroll_usd, 2_500.0, low=100.0)
    kappa = _sanitize_float(config.kappa, 0.25, low=0.0, high=2.0)
    max_dd = _sanitize_float(config.max_allowed_dd, 0.20, low=0.0, high=0.99)
    pdt_usd = _sanitize_float(config.pdt_threshold_usd, 25_000.0, low=0.0)
    enforce_pdt = bool(config.enforce_pdt_gate)

    num_paths = max(1, _sanitize_int(config.num_paths, 500))
    seed = _sanitize_int(config.seed, 42)

    clean_horizons: List[int] = []
    seen = set()
    if isinstance(config.horizons_days, (str, bytes)):
        iter_h = list(_DEFAULT_HORIZONS)
    else:
        try:
            iter_h = list(config.horizons_days)
        except TypeError:
            iter_h = list(_DEFAULT_HORIZONS)
    for item in iter_h:
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, float) and not math.isfinite(item):
            continue
        try:
            h_int = int(item)
        except (TypeError, ValueError, OverflowError):
            continue
        if h_int >= 1 and h_int not in seen:
            seen.add(h_int)
            clean_horizons.append(h_int)
    horizons = tuple(sorted(clean_horizons)) if clean_horizons else _DEFAULT_HORIZONS

    return CompoundingConfig(
        starting_bankroll_usd=w0,
        horizons_days=horizons,
        kappa=kappa,
        max_allowed_dd=max_dd,
        pdt_threshold_usd=pdt_usd,
        enforce_pdt_gate=enforce_pdt,
        num_paths=num_paths,
        seed=seed,
    )


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    q_clamped = max(0.0, min(1.0, float(q)))
    pos = q_clamped * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _to_json_safe(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_json_safe(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    return obj


def _pdt_transition_note(enforce_pdt_gate: bool, pdt_threshold_usd: float) -> str:
    if enforce_pdt_gate:
        return (
            f"FINRA Rule 4210 PDT gate ACTIVE (${pdt_threshold_usd:,.0f} equity floor for "
            f"EQUITY_EARNINGS_VRP_PEAD). Note: SEC approved SR-FINRA-2025-017 (Release 34-105226; "
            f"FINRA Reg Notice 26-10, effective June 4, 2026) replacing the $25k/4-in-5 rule with "
            f"risk-based intraday margin under an 18-month broker-dealer phase-in through Oct 20, 2027; "
            f"house $25k minimums remain enforced here."
        )
    return (
        "FINRA Reg Notice 26-10 / SR-FINRA-2025-017 intraday-margin mode ACTIVE (effective June 4, 2026, "
        "18-month phase-in through Oct 20, 2027): $25k 4-in-5 PDT lock lifted; EQUITY_EARNINGS_VRP_PEAD "
        f"relaxes to ${_PDT_RELAXED_EQUITY_POOL_USD:,.0f} defined-risk options margin floor."
    )


def _compute_daily_portfolio_params(
    w: float,
    dd: float,
    kappa: float,
    max_allowed_dd: float,
    pdt_threshold_usd: float,
    enforce_pdt_gate: bool,
    apply_gz_throttle: bool = True,
    apply_quarter_kelly_cap: bool = True,
) -> Tuple[float, float]:
    """
    Lightweight inner-loop evaluator returning ``(g_day, sigma_day)`` with zero
    dict/dataclass allocation while preserving exact 2-decimal rounding parity.
    """
    if w <= 0.0 or not math.isfinite(w):
        return (0.0, 0.0)
    if apply_gz_throttle:
        if max_allowed_dd <= 0.0 or kappa <= 0.0 or dd >= max_allowed_dd - 1e-12:
            return (0.0, 0.0)
        dd_clean = max(0.0, dd)
        gz_mult = kappa * max(0.0, 1.0 - dd_clean / max_allowed_dd)
        if gz_mult <= 0.0:
            return (0.0, 0.0)
    else:
        gz_mult = 1.0

    deployable_budget = _DEPLOYABLE_FRACTION * w
    if deployable_budget <= 0.0:
        return (0.0, 0.0)

    margin_unlocked = w >= _FUTURES_MARGIN_MIN_USD
    pdt_unlocked = (not enforce_pdt_gate) or (w >= pdt_threshold_usd)

    # Rank eligible positive-EV templates by standalone (cagr_pct, net_bps, -req_pool)
    # at trial_alloc = min(deployable_budget, cap) — matching BankrollTierComparisonEngine.
    ranked: List[Tuple[float, float, float, _TemplateKernel]] = []
    for k in _TEMPLATE_KERNELS:
        (
            _idx,
            _sid,
            _sname,
            _venue,
            base_req,
            cap,
            gross_bps,
            fee_bps,
            half_spread_bps,
            base_slip_bps,
            as_bps,
            sig,
            sig2,
            inv_sig2,
            f_kelly_cap,
            turns,
            req_pdt,
            req_margin,
            _thesis,
        ) = k
        if req_pdt and not pdt_unlocked:
            continue
        if req_margin and not margin_unlocked:
            continue
        req_pool = _PDT_RELAXED_EQUITY_POOL_USD if (req_pdt and not enforce_pdt_gate) else base_req
        if w < req_pool:
            continue

        trial_alloc = deployable_budget if deployable_budget < cap else cap
        sat_ratio = trial_alloc / cap
        slip_bps = round(base_slip_bps * (1.0 + 1.5 * sat_ratio), 2)
        net_bps = round(gross_bps - fee_bps - half_spread_bps - slip_bps - as_bps, 2)
        if net_bps <= 0.0:
            continue

        mu = net_bps / 10_000.0
        raw_kelly = mu * inv_sig2
        if apply_quarter_kelly_cap:
            f_kelly = f_kelly_cap if raw_kelly > f_kelly_cap else raw_kelly
            f_pod = gz_mult * f_kelly
        else:
            f_pod = 1.0 if raw_kelly > 1.0 else raw_kelly
        alpha = trial_alloc / w
        f_eff = alpha * f_pod
        g_annual = turns * (f_eff * mu - 0.5 * f_eff * f_eff * sig2)
        cagr_pct = round(math.expm1(min(15.0, g_annual)) * 100.0, 2)
        ranked.append((cagr_pct, net_bps, -req_pool, k))

    n_elig = len(ranked)
    if n_elig == 0:
        return (0.0, 0.0)
    ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

    # Two-pass multi-pod waterfall
    allocs = [0.0] * n_elig
    remaining = deployable_budget
    pass1_cap = _PASS1_DIVERSIFICATION_CAP * deployable_budget if n_elig >= 2 else deployable_budget

    for i in range(n_elig):
        if remaining <= 1e-9:
            break
        cap = ranked[i][3][5]
        add = remaining
        if cap < add:
            add = cap
        if pass1_cap < add:
            add = pass1_cap
        allocs[i] = add
        remaining -= add

    if remaining > 1e-9:
        for i in range(n_elig):
            if remaining <= 1e-9:
                break
            cap = ranked[i][3][5]
            headroom = cap - allocs[i]
            if headroom > 1e-9:
                spill = remaining if remaining < headroom else headroom
                allocs[i] += spill
                remaining -= spill

    # Aggregate daily portfolio drift & variance across allocated pods
    mu_day = 0.0
    var_day = 0.0
    for i in range(n_elig):
        alloc_usd = allocs[i]
        if alloc_usd <= 1e-9:
            continue
        k = ranked[i][3]
        cap = k[5]
        gross_bps = k[6]
        fee_bps = k[7]
        half_spread_bps = k[8]
        base_slip_bps = k[9]
        as_bps = k[10]
        sig2 = k[12]
        inv_sig2 = k[13]
        f_kelly_cap = k[14]
        turns = k[15]

        sat_ratio = alloc_usd / cap
        slip_bps = round(base_slip_bps * (1.0 + 1.5 * sat_ratio), 2)
        net_bps = round(gross_bps - fee_bps - half_spread_bps - slip_bps - as_bps, 2)
        if net_bps <= 0.0:
            continue
        mu = net_bps / 10_000.0
        raw_kelly = mu * inv_sig2
        if apply_quarter_kelly_cap:
            f_kelly = f_kelly_cap if raw_kelly > f_kelly_cap else raw_kelly
            f_pod = gz_mult * f_kelly
        else:
            f_pod = 1.0 if raw_kelly > 1.0 else raw_kelly
        f_eff = (alloc_usd / w) * f_pod
        turns_day = turns / 365.0
        mu_day += turns_day * f_eff * mu
        var_day += turns_day * f_eff * f_eff * sig2

    g_day = mu_day - 0.5 * var_day
    sigma_day = math.sqrt(max(0.0, var_day))
    return (g_day, sigma_day)


class ShortHorizonCompoundingOptimizer:
    """
    Grossman–Zhou drawdown-controlled fractional Kelly + MacLean–Ziemba–Blazenko
    first-passage + multi-pod Kyle-cap waterfall simulator for short horizons.
    """

    @staticmethod
    def grossman_zhou_effective_fraction(
        f_kelly: float,
        current_dd: float,
        kappa: float = 0.25,
        max_allowed_dd: float = 0.20,
    ) -> float:
        """
        Normalized Grossman & Zhou (1993) drawdown-controlled fractional Kelly:
            ``f_eff = kappa * max(0.0, 1.0 - max(0.0, current_dd) / max_allowed_dd) * f_kelly``
        Returns ``0.0`` if any input is non-finite, ``max_allowed_dd <= 0``,
        ``kappa <= 0``, ``f_kelly <= 0``, or ``current_dd >= max_allowed_dd``.
        """
        if f_kelly is None or current_dd is None or kappa is None or max_allowed_dd is None:
            return 0.0
        if (
            isinstance(f_kelly, bool)
            or isinstance(current_dd, bool)
            or isinstance(kappa, bool)
            or isinstance(max_allowed_dd, bool)
        ):
            return 0.0
        try:
            f_k = float(f_kelly)
            dd_raw = float(current_dd)
            k = float(kappa)
            mdd = float(max_allowed_dd)
        except (TypeError, ValueError, OverflowError):
            return 0.0

        if not (math.isfinite(f_k) and math.isfinite(k) and math.isfinite(mdd)):
            return 0.0
        if not math.isfinite(dd_raw):
            return 0.0
        if mdd <= 0.0 or k <= 0.0 or f_k <= 0.0:
            return 0.0

        dd = max(0.0, dd_raw)
        cushion = max(0.0, 1.0 - dd / mdd)
        return k * cushion * f_k

    @staticmethod
    def maclean_first_passage_prob(
        growth_rate: float,
        vol: float,
        target_multiple: float,
        floor_ratio: float,
    ) -> float:
        """
        MacLean, Ziemba & Blazenko (1992) probability of reaching upper wealth
        multiple ``H = target_multiple > 1`` before drawdown floor ``lambda = floor_ratio < 1``:
            ``P = (lambda^(-theta) - 1) / (lambda^(-theta) - H^(-theta))``
        with ``theta = 2 * growth_rate / vol^2`` and L'Hopital limit
        ``-ln(lambda) / (ln(H) - ln(lambda))`` as ``growth_rate -> 0``.
        Uses strictly negative exponents to eliminate float64 overflow.
        """
        if growth_rate is None or vol is None or target_multiple is None or floor_ratio is None:
            return 0.0
        if (
            isinstance(growth_rate, bool)
            or isinstance(vol, bool)
            or isinstance(target_multiple, bool)
            or isinstance(floor_ratio, bool)
        ):
            return 0.0
        try:
            g = float(growth_rate)
            s = float(vol)
            h = float(target_multiple)
            lam = float(floor_ratio)
        except (TypeError, ValueError, OverflowError):
            return 0.0

        if not (math.isfinite(g) and math.isfinite(s) and math.isfinite(h) and math.isfinite(lam)):
            return 0.0

        if s < 0.0:
            raise ValueError(f"vol must be >= 0.0, got {vol!r}")
        if lam >= 1.0:
            return 0.0
        if h <= 1.0:
            return 1.0

        if abs(s) <= 1e-12:
            return 1.0 if g > 0.0 else 0.0

        theta = (2.0 * g) / (s * s)
        if lam <= 0.0:
            if g >= 0.0:
                return 1.0
            return max(0.0, min(1.0, math.exp(theta * math.log(h))))

        ln_lam = math.log(lam)
        ln_h = math.log(h)
        if abs(g) < 1e-12 or abs(theta * (ln_h - ln_lam)) < 1e-9:
            return max(0.0, min(1.0, -ln_lam / (ln_h - ln_lam)))

        if theta > 0.0:
            x1 = theta * ln_lam
            x2 = theta * (ln_lam - ln_h)
            num = -math.expm1(x1)
            den = -math.expm1(x2)
            if den <= 0.0:
                return 1.0
            return max(0.0, min(1.0, num / den))

        y1 = theta * ln_h
        y2 = theta * (ln_h - ln_lam)
        num = math.exp(y1) - math.exp(y2)
        den = -math.expm1(y2)
        if den <= 0.0:
            return 0.0
        return max(0.0, min(1.0, num / den))

    @classmethod
    def waterfall_allocate(
        cls,
        equity_usd: float,
        current_dd: float,
        config: Optional[CompoundingConfig] = None,
    ) -> List[Dict[str, Any]]:
        """
        Allocates ``0.65 * equity_usd`` across eligible positive-EV templates from
        ``_TIER_STRATEGY_TEMPLATES`` using a two-pass multi-pod Kyle-cap waterfall
        with Grossman–Zhou drawdown throttling and FINRA PDT / CME margin gating.
        """
        cfg = _sanitize_config(config)
        if equity_usd is None or isinstance(equity_usd, bool):
            w = 0.0
        else:
            try:
                w = float(equity_usd)
            except (TypeError, ValueError, OverflowError):
                w = 0.0
        if not math.isfinite(w) or w <= 0.0:
            return [
                {
                    "strategy_id": k[1],
                    "strategy_name": k[2],
                    "venue_asset_class": k[3],
                    "eligible": False,
                    "required_pool_usd": k[4],
                    "allocated_usd": 0.0,
                    "allocation_pct_of_bankroll": 0.0,
                    "capacity_ceiling_usd": k[5],
                    "saturated": False,
                    "slippage_bps": round(k[9], 2),
                    "net_edge_bps": round(k[6] - k[7] - k[8] - round(k[9], 2) - k[10], 2),
                    "kelly_fraction_full": 0.0,
                    "effective_kelly_fraction": 0.0,
                    "bankroll_stake_fraction": 0.0,
                    "expected_cagr_pct": 0.0,
                    "annual_log_growth_contrib_pct": 0.0,
                    "rationale": "NON-POSITIVE BANKROLL: Zero capital available for deployment.",
                }
                for k in _TEMPLATE_KERNELS
            ]

        dd_raw = _sanitize_float(current_dd, cfg.max_allowed_dd, low=0.0)
        if isinstance(current_dd, float) and math.isinf(current_dd) and current_dd > 0.0:
            dd_raw = cfg.max_allowed_dd
        gz_halted = (cfg.max_allowed_dd <= 0.0) or (cfg.kappa <= 0.0) or (dd_raw >= cfg.max_allowed_dd - 1e-12)

        deployable_budget = _DEPLOYABLE_FRACTION * w
        margin_unlocked = w >= _FUTURES_MARGIN_MIN_USD
        pdt_unlocked = (not cfg.enforce_pdt_gate) or (w >= cfg.pdt_threshold_usd)

        eligible_candidates: List[Tuple[float, float, float, _TemplateKernel, float]] = []
        ineligible_records: List[Tuple[float, float, Dict[str, Any]]] = []

        for k in _TEMPLATE_KERNELS:
            (
                _idx,
                strategy_id,
                strategy_name,
                venue_asset_class,
                base_req_pool,
                cap,
                gross_bps,
                fee_bps,
                half_spread_bps,
                base_slip_bps,
                as_bps,
                sig,
                sig2,
                inv_sig2,
                f_kelly_cap,
                turns,
                req_pdt,
                req_margin,
                edge_thesis,
            ) = k

            req_pool = _PDT_RELAXED_EQUITY_POOL_USD if (req_pdt and not cfg.enforce_pdt_gate) else base_req_pool
            pdt_ok = (not req_pdt) or pdt_unlocked
            margin_ok = (not req_margin) or margin_unlocked
            pool_ok = w >= req_pool

            trial_alloc = min(deployable_budget, cap) if (pdt_ok and margin_ok and pool_ok and gross_bps > 0.0) else 0.0
            sat_ratio = trial_alloc / cap
            slip_bps = round(base_slip_bps * (1.0 + 1.5 * sat_ratio), 2)
            net_bps = round(gross_bps - fee_bps - half_spread_bps - slip_bps - as_bps, 2)

            eligible = bool(pdt_ok and margin_ok and pool_ok and net_bps > 0.0)
            if eligible:
                mu = net_bps / 10_000.0
                f_kelly = min(f_kelly_cap, max(0.0, mu * inv_sig2))
                f_gz = cls.grossman_zhou_effective_fraction(
                    f_kelly, dd_raw, kappa=cfg.kappa, max_allowed_dd=cfg.max_allowed_dd
                )
                alpha = trial_alloc / w
                f_eff = alpha * f_gz
                g_annual = turns * (f_eff * mu - 0.5 * f_eff * f_eff * sig2)
                cagr_pct = round(math.expm1(min(15.0, g_annual)) * 100.0, 2)
                eligible_candidates.append((cagr_pct, net_bps, -req_pool, k, req_pool))
            else:
                if net_bps <= 0.0:
                    rationale = f"AVOID: Negative net edge ({net_bps:+.1f} bps). {edge_thesis}"
                elif not pdt_ok:
                    rationale = f"LOCKED (FINRA PDT Gate): Requires >= ${cfg.pdt_threshold_usd:,.0f} equity margin."
                elif not margin_ok:
                    rationale = f"LOCKED (Futures Margin Gate): Requires >= ${_FUTURES_MARGIN_MIN_USD:,.0f} CME futures margin."
                else:
                    rationale = f"LOCKED (Pool Minimum): Requires >= ${req_pool:,.0f} operating pool."

                ineligible_records.append(
                    (
                        net_bps,
                        -req_pool,
                        {
                            "strategy_id": strategy_id,
                            "strategy_name": strategy_name,
                            "venue_asset_class": venue_asset_class,
                            "eligible": False,
                            "required_pool_usd": req_pool,
                            "allocated_usd": 0.0,
                            "allocation_pct_of_bankroll": 0.0,
                            "capacity_ceiling_usd": cap,
                            "saturated": False,
                            "slippage_bps": slip_bps,
                            "net_edge_bps": net_bps,
                            "kelly_fraction_full": 0.0,
                            "effective_kelly_fraction": 0.0,
                            "bankroll_stake_fraction": 0.0,
                            "expected_cagr_pct": 0.0,
                            "annual_log_growth_contrib_pct": 0.0,
                            "rationale": rationale,
                        },
                    )
                )

        eligible_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        ineligible_records.sort(key=lambda item: (item[0], item[1]), reverse=True)

        n_elig = len(eligible_candidates)
        allocs = [0.0] * n_elig
        if n_elig > 0 and not gz_halted and deployable_budget > 0.0:
            remaining = deployable_budget
            pass1_cap = _PASS1_DIVERSIFICATION_CAP * deployable_budget if n_elig >= 2 else deployable_budget
            for i in range(n_elig):
                if remaining <= 1e-9:
                    break
                cap = eligible_candidates[i][3][5]
                add = min(remaining, cap, pass1_cap)
                allocs[i] = add
                remaining -= add

            if remaining > 1e-9:
                for i in range(n_elig):
                    if remaining <= 1e-9:
                        break
                    cap = eligible_candidates[i][3][5]
                    headroom = max(0.0, cap - allocs[i])
                    if headroom > 1e-9:
                        spill = min(remaining, headroom)
                        allocs[i] += spill
                        remaining -= spill

        rows: List[Dict[str, Any]] = []
        for i, (standalone_cagr, _standalone_net, _neg_req, k, req_pool) in enumerate(eligible_candidates):
            (
                _idx,
                strategy_id,
                strategy_name,
                venue_asset_class,
                _base_req,
                cap,
                gross_bps,
                fee_bps,
                half_spread_bps,
                base_slip_bps,
                as_bps,
                sig,
                sig2,
                inv_sig2,
                f_kelly_cap,
                turns,
                _req_pdt,
                _req_margin,
                edge_thesis,
            ) = k

            alloc_usd = round(allocs[i], 2)
            eval_alloc = allocs[i] if allocs[i] > 1e-9 else min(deployable_budget, cap)
            sat_ratio = eval_alloc / cap
            slip_bps = round(base_slip_bps * (1.0 + 1.5 * sat_ratio), 2)
            net_bps = round(gross_bps - fee_bps - half_spread_bps - slip_bps - as_bps, 2)
            mu = max(0.0, net_bps / 10_000.0)
            f_kelly = min(f_kelly_cap, max(0.0, mu * inv_sig2))
            f_gz = cls.grossman_zhou_effective_fraction(
                f_kelly, dd_raw, kappa=cfg.kappa, max_allowed_dd=cfg.max_allowed_dd
            )
            alpha = allocs[i] / w
            f_eff = alpha * f_gz
            g_annual = turns * (f_eff * mu - 0.5 * f_eff * f_eff * sig2)
            cagr_pct = round(math.expm1(min(15.0, g_annual)) * 100.0, 2)
            saturated = bool(allocs[i] > 0.0 and allocs[i] >= cap - 1e-6)

            if gz_halted:
                rationale = (
                    f"HALTED (Grossman-Zhou DD Brake): Drawdown {dd_raw * 100.0:.1f}% >= "
                    f"max {cfg.max_allowed_dd * 100.0:.1f}% limit; risk fraction clamped to 0."
                )
            elif allocs[i] <= 1e-9:
                rationale = (
                    f"Eligible (#{i + 1}, standalone CAGR {standalone_cagr:.1f}%), queued behind "
                    f"higher-velocity pods for ${deployable_budget:,.0f} deployable budget."
                )
            elif saturated:
                rationale = (
                    f"Saturated at ${cap:,.0f} Kyle cap ({net_bps:+.2f} bps net/turn); "
                    f"overflow spills to deeper pods. {edge_thesis}"
                )
            else:
                rationale = (
                    f"Active pod #{i + 1}: ${alloc_usd:,.2f} deployed ({alpha * 100.0:.1f}% of equity, "
                    f"{net_bps:+.2f} bps net/turn). {edge_thesis}"
                )

            rows.append(
                {
                    "strategy_id": strategy_id,
                    "strategy_name": strategy_name,
                    "venue_asset_class": venue_asset_class,
                    "eligible": True,
                    "required_pool_usd": req_pool,
                    "allocated_usd": alloc_usd,
                    "allocation_pct_of_bankroll": round(alpha * 100.0, 2),
                    "capacity_ceiling_usd": cap,
                    "saturated": saturated,
                    "slippage_bps": slip_bps,
                    "net_edge_bps": net_bps,
                    "kelly_fraction_full": round(f_kelly, 6),
                    "effective_kelly_fraction": round(f_gz, 6),
                    "bankroll_stake_fraction": round(f_eff, 6),
                    "expected_cagr_pct": cagr_pct,
                    "annual_log_growth_contrib_pct": round(g_annual * 100.0, 4),
                    "rationale": rationale,
                }
            )

        for _net, _neg_req, rec in ineligible_records:
            rows.append(rec)
        return rows

    @classmethod
    def _simulate_failure_mode(
        cls,
        mode_id: str,
        cfg: CompoundingConfig,
        eval_days_365: int,
        terminal_day: int,
    ) -> FailureModeComparison:
        w0 = cfg.starting_bankroll_usd
        n_paths = cfg.num_paths
        sim_days = max(eval_days_365, terminal_day)
        rng = random.Random(cfg.seed)

        eq_365: List[float] = []
        eq_term: List[float] = []
        max_dds_365: List[float] = []
        breach_365 = 0
        severe_365 = 0
        mdd_limit = cfg.max_allowed_dd
        breach_tol = mdd_limit - 1e-12

        if mode_id == "FULL_KELLY_1X":
            g_day_0, sigma_day_0 = _compute_daily_portfolio_params(
                w0,
                0.0,
                1.0,
                1e9,
                cfg.pdt_threshold_usd,
                cfg.enforce_pdt_gate,
                apply_gz_throttle=False,
                apply_quarter_kelly_cap=False,
            )
            for _ in range(n_paths):
                w = w0
                hwm = w0
                mdd = 0.0
                for day in range(1, sim_days + 1):
                    g_d, s_d = _compute_daily_portfolio_params(
                        w,
                        0.0,
                        1.0,
                        1e9,
                        cfg.pdt_threshold_usd,
                        cfg.enforce_pdt_gate,
                        apply_gz_throttle=False,
                        apply_quarter_kelly_cap=False,
                    )
                    z = rng.gauss(0.0, 1.0)
                    w = max(1e-6, w * math.exp(max(-20.0, min(20.0, g_d + s_d * z))))
                    if w > hwm:
                        hwm = w
                    dd = max(0.0, 1.0 - w / hwm)
                    if dd > mdd:
                        mdd = dd
                    if day == eval_days_365:
                        eq_365.append(w)
                        max_dds_365.append(mdd)
                        breached = (
                            (mdd > 0.0 and mdd >= breach_tol)
                            if mdd_limit <= 0.0
                            else (mdd >= breach_tol)
                        )
                        if breached:
                            breach_365 += 1
                        if mdd >= 0.50 - 1e-12:
                            severe_365 += 1
                    if day == terminal_day:
                        eq_term.append(w)

            strategy_name = "Full Kelly 1.0x (Uncapped, No Grossman-Zhou DD Brake)"
            verdict = (
                "EXCESSIVE VOLATILITY / DRAWDOWN TRAP: Unthrottled 1.0x Kelly maximizes asymptotic "
                "growth at the cost of frequent >20% and >50% drawdowns over short horizons."
            )

        elif mode_id == "NAIVE_15M_CRYPTO_TAKER":
            taker_tmpl = _get_template_by_id("MACRO_MAINLINE_TAKER_VS_SIG")
            net_bps = round(
                round(taker_tmpl.gross_edge_bps, 2)
                - round(taker_tmpl.fee_bps, 2)
                - round(taker_tmpl.half_spread_bps, 2)
                - round(taker_tmpl.base_slippage_bps, 2)
                - round(taker_tmpl.adverse_selection_bps, 2),
                2,
            )
            mu = net_bps / 10_000.0
            sig = max(0.01, taker_tmpl.win_std_pct / 100.0)
            f_eff = 0.05 * _DEPLOYABLE_FRACTION  # 0.0325 fixed retail taker stake
            turns_day = taker_tmpl.turns_per_year / 365.0
            mu_day = turns_day * f_eff * mu
            var_day = turns_day * f_eff * f_eff * sig * sig
            g_day_0 = mu_day - 0.5 * var_day
            s_d = math.sqrt(var_day)

            for _ in range(n_paths):
                w = w0
                hwm = w0
                mdd = 0.0
                for day in range(1, sim_days + 1):
                    z = rng.gauss(0.0, 1.0)
                    w = max(1e-6, w * math.exp(max(-20.0, min(20.0, g_day_0 + s_d * z))))
                    if w > hwm:
                        hwm = w
                    dd = max(0.0, 1.0 - w / hwm)
                    if dd > mdd:
                        mdd = dd
                    if day == eval_days_365:
                        eq_365.append(w)
                        max_dds_365.append(mdd)
                        breached = (
                            (mdd > 0.0 and mdd >= breach_tol)
                            if mdd_limit <= 0.0
                            else (mdd >= breach_tol)
                        )
                        if breached:
                            breach_365 += 1
                        if mdd >= 0.50 - 1e-12:
                            severe_365 += 1
                    if day == terminal_day:
                        eq_term.append(w)

            strategy_name = "Naive 15m Crypto Taker vs SIG/Jump (-170 bps/turn)"
            verdict = (
                "NEGATIVE-EV DECAY: Quadratic taker fees + HFT toxic adverse selection (-170 bps/turn) "
                "erode bankroll exponentially."
            )

        else:  # UNCAPPED_0DTE_BUYER (Beckmeyer, Branger & Gayda 2023, SSRN 4404704)
            mu = -300.0 / 10_000.0
            sig = 0.95
            f_eff = 0.05
            turns_day = 252.0 / 365.0
            mu_day = turns_day * f_eff * mu
            var_day = turns_day * f_eff * f_eff * sig * sig
            g_day_0 = mu_day - 0.5 * var_day
            s_d = math.sqrt(var_day)

            for _ in range(n_paths):
                w = w0
                hwm = w0
                mdd = 0.0
                for day in range(1, sim_days + 1):
                    z = rng.gauss(0.0, 1.0)
                    w = max(1e-6, w * math.exp(max(-20.0, min(20.0, g_day_0 + s_d * z))))
                    if w > hwm:
                        hwm = w
                    dd = max(0.0, 1.0 - w / hwm)
                    if dd > mdd:
                        mdd = dd
                    if day == eval_days_365:
                        eq_365.append(w)
                        max_dds_365.append(mdd)
                        breached = (
                            (mdd > 0.0 and mdd >= breach_tol)
                            if mdd_limit <= 0.0
                            else (mdd >= breach_tol)
                        )
                        if breached:
                            breach_365 += 1
                        if mdd >= 0.50 - 1e-12:
                            severe_365 += 1
                    if day == terminal_day:
                        eq_term.append(w)

            strategy_name = "Uncapped Retail 0DTE Buyer (-300 bps/turn, 95% std)"
            verdict = (
                "RUIN / LOTTERY DRAG: Spread/cost drag + extreme lottery variance destroys median "
                "wealth and triggers severe (>50%) drawdowns."
            )

        eq_365.sort()
        eq_term.sort()
        return FailureModeComparison(
            strategy_id=mode_id,
            strategy_name=strategy_name,
            is_recommended=False,
            p5_365d_usd=round(_percentile(eq_365, 0.05), 2),
            p50_365d_usd=round(_percentile(eq_365, 0.50), 2),
            p95_365d_usd=round(_percentile(eq_365, 0.95), 2),
            terminal_p50_usd=round(_percentile(eq_term, 0.50), 2),
            dd_breach_prob=round(breach_365 / n_paths, 4),
            severe_50pct_dd_prob=round(severe_365 / n_paths, 4),
            avg_max_dd_pct=round((sum(max_dds_365) / n_paths) * 100.0, 2),
            annual_log_growth_pct=round(g_day_0 * 365.0 * 100.0, 2),
            verdict=verdict,
        )

    @classmethod
    def simulate(cls, config: Optional[CompoundingConfig] = None) -> CompoundingSimulationResult:
        """
        Runs the closed-form + seeded Monte Carlo multi-pod compounding simulator
        across all configured horizons and wealth milestones.
        """
        cfg = _sanitize_config(config)
        w0 = cfg.starting_bankroll_usd
        pdt_unlocked_at_start = (not cfg.enforce_pdt_gate) or (w0 >= cfg.pdt_threshold_usd)
        futures_unlocked_at_start = w0 >= _FUTURES_MARGIN_MIN_USD

        initial_alloc = tuple(cls.waterfall_allocate(w0, current_dd=0.0, config=cfg))
        g_day_0, sigma_day_0 = _compute_daily_portfolio_params(
            w0,
            0.0,
            cfg.kappa,
            cfg.max_allowed_dd,
            cfg.pdt_threshold_usd,
            cfg.enforce_pdt_gate,
            apply_gz_throttle=True,
            apply_quarter_kelly_cap=True,
        )
        g_ann_0 = g_day_0 * 365.0
        sigma_ann_0 = sigma_day_0 * math.sqrt(365.0)
        initial_gz_mult = round(cfg.kappa, 6) if cfg.max_allowed_dd > 0.0 else 0.0

        max_horizon = max(cfg.horizons_days)
        eval_days_365 = 365
        sim_days = max(max_horizon, eval_days_365, _MILESTONE_SIM_FLOOR_DAYS)
        capture_days = set(cfg.horizons_days)
        capture_days.add(eval_days_365)
        capture_days.add(max_horizon)

        horizon_equities: Dict[int, List[float]] = {d: [] for d in capture_days}
        horizon_max_dds: Dict[int, List[float]] = {d: [] for d in capture_days}
        horizon_breaches: Dict[int, int] = {d: 0 for d in capture_days}
        severe_365_count = 0

        milestone_hit_days: Dict[float, List[int]] = {m: [] for m in _DEFAULT_MILESTONES_USD}
        unreached_milestones = [m for m in _DEFAULT_MILESTONES_USD if w0 < m]

        rng = random.Random(cfg.seed)
        n_paths = cfg.num_paths
        mdd_limit = cfg.max_allowed_dd
        breach_tol = mdd_limit - 1e-12

        for _ in range(n_paths):
            w = w0
            hwm = w0
            max_dd = 0.0
            dd_curr = 0.0
            hit_flags = {m: False for m in unreached_milestones}

            for day in range(1, sim_days + 1):
                g_d, s_d = _compute_daily_portfolio_params(
                    w,
                    dd_curr,
                    cfg.kappa,
                    mdd_limit,
                    cfg.pdt_threshold_usd,
                    cfg.enforce_pdt_gate,
                    apply_gz_throttle=True,
                    apply_quarter_kelly_cap=True,
                )
                z = rng.gauss(0.0, 1.0)
                if g_d != 0.0 or s_d != 0.0:
                    w = max(1e-6, w * math.exp(max(-20.0, min(20.0, g_d + s_d * z))))
                    if w > hwm:
                        hwm = w
                    dd_curr = max(0.0, 1.0 - w / hwm)
                    if dd_curr > max_dd:
                        max_dd = dd_curr

                for m in unreached_milestones:
                    if not hit_flags[m] and w >= m:
                        hit_flags[m] = True
                        milestone_hit_days[m].append(day)

                if day in capture_days:
                    horizon_equities[day].append(w)
                    horizon_max_dds[day].append(max_dd)
                    breached = (
                        (max_dd > 0.0 and max_dd >= breach_tol)
                        if mdd_limit <= 0.0
                        else (max_dd >= breach_tol)
                    )
                    if breached:
                        horizon_breaches[day] += 1
                    if day == eval_days_365 and max_dd >= 0.50 - 1e-12:
                        severe_365_count += 1

        horizon_stats: List[HorizonTrajectoryStats] = []
        for h in cfg.horizons_days:
            eqs = sorted(horizon_equities[h])
            mdds = horizon_max_dds[h]
            p50 = _percentile(eqs, 0.50)
            cf_med = w0 * math.exp(min(50.0, g_day_0 * h))
            cf_mean = w0 * math.exp(min(50.0, (g_day_0 + 0.5 * sigma_day_0 * sigma_day_0) * h))
            log_cagr_h = (365.0 / h) * math.log(max(1e-9, p50) / w0)
            cagr_h = math.expm1(max(-15.0, min(15.0, log_cagr_h))) * 100.0
            horizon_stats.append(
                HorizonTrajectoryStats(
                    horizon_days=h,
                    closed_form_median_usd=round(cf_med, 2),
                    closed_form_mean_usd=round(cf_mean, 2),
                    p5_usd=round(_percentile(eqs, 0.05), 2),
                    p25_usd=round(_percentile(eqs, 0.25), 2),
                    p50_usd=round(p50, 2),
                    p75_usd=round(_percentile(eqs, 0.75), 2),
                    p95_usd=round(_percentile(eqs, 0.95), 2),
                    expected_cagr_pct=round(cagr_h, 2),
                    dd_breach_prob=round(horizon_breaches[h] / n_paths, 4),
                    avg_max_dd_pct=round((sum(mdds) / n_paths) * 100.0, 2),
                )
            )

        floor_ratio = max(1e-6, 1.0 - mdd_limit)
        milestone_stats: List[MilestoneHitStats] = []
        for m in _DEFAULT_MILESTONES_USD:
            if w0 >= m:
                milestone_stats.append(
                    MilestoneHitStats(
                        milestone_usd=m,
                        already_reached=True,
                        maclean_hit_before_dd_prob=1.0,
                        mc_hit_prob=1.0,
                        expected_days_to_hit=0.0,
                        median_days_to_hit=0.0,
                        closed_form_expected_days=0.0,
                    )
                )
            else:
                target_mult = m / w0
                maclean_p = cls.maclean_first_passage_prob(g_ann_0, sigma_ann_0, target_mult, floor_ratio)
                cf_days = round(math.log(target_mult) / g_day_0, 1) if g_day_0 > 1e-12 else None
                hits = sorted(milestone_hit_days[m])
                if hits:
                    exp_days = round(sum(hits) / len(hits), 1)
                    med_days = round(_percentile(hits, 0.50), 1)
                else:
                    exp_days = None
                    med_days = None
                milestone_stats.append(
                    MilestoneHitStats(
                        milestone_usd=m,
                        already_reached=False,
                        maclean_hit_before_dd_prob=round(maclean_p, 4),
                        mc_hit_prob=round(len(hits) / n_paths, 4),
                        expected_days_to_hit=exp_days,
                        median_days_to_hit=med_days,
                        closed_form_expected_days=cf_days,
                    )
                )

        eqs_365 = sorted(horizon_equities[eval_days_365])
        eqs_term = sorted(horizon_equities[max_horizon])
        recommended_cmp = FailureModeComparison(
            strategy_id="GZ_QUARTER_KELLY_MULTIPOD",
            strategy_name=(
                f"Grossman-Zhou Quarter-Kelly Multi-Pod Waterfall "
                f"(kappa={cfg.kappa:.2f}, max_dd={mdd_limit * 100.0:.0f}%)"
            ),
            is_recommended=True,
            p5_365d_usd=round(_percentile(eqs_365, 0.05), 2),
            p50_365d_usd=round(_percentile(eqs_365, 0.50), 2),
            p95_365d_usd=round(_percentile(eqs_365, 0.95), 2),
            terminal_p50_usd=round(_percentile(eqs_term, 0.50), 2),
            dd_breach_prob=round(horizon_breaches[eval_days_365] / n_paths, 4),
            severe_50pct_dd_prob=round(severe_365_count / n_paths, 4),
            avg_max_dd_pct=round((sum(horizon_max_dds[eval_days_365]) / n_paths) * 100.0, 2),
            annual_log_growth_pct=round(g_ann_0 * 100.0, 2),
            verdict=(
                "RECOMMENDED: Drawdown-controlled fractional Kelly compounds positive-EV niche "
                "pods while routing overflow past Kyle caps with tightly bounded tail drawdowns."
            ),
        )

        failure_modes = (
            recommended_cmp,
            cls._simulate_failure_mode("FULL_KELLY_1X", cfg, eval_days_365, max_horizon),
            cls._simulate_failure_mode("NAIVE_15M_CRYPTO_TAKER", cfg, eval_days_365, max_horizon),
            cls._simulate_failure_mode("UNCAPPED_0DTE_BUYER", cfg, eval_days_365, max_horizon),
        )

        return CompoundingSimulationResult(
            config=cfg,
            starting_bankroll_usd=w0,
            pdt_unlocked_at_start=pdt_unlocked_at_start,
            futures_margin_unlocked_at_start=futures_unlocked_at_start,
            initial_allocation=initial_alloc,
            initial_grossman_zhou_multiplier=initial_gz_mult,
            initial_annual_log_growth_pct=round(g_ann_0 * 100.0, 2),
            initial_annual_vol_pct=round(sigma_ann_0 * 100.0, 2),
            horizons=tuple(horizon_stats),
            milestones=tuple(milestone_stats),
            failure_modes=failure_modes,
            pdt_transition_note=_pdt_transition_note(cfg.enforce_pdt_gate, cfg.pdt_threshold_usd),
        )


def _compute_tier_engine_parity(w0: float) -> Dict[str, Any]:
    """
    Cross-checks standalone single-pod evaluation at ``min(0.65 * w0, cap)`` against
    ``BankrollTierComparisonEngine`` (via ``BankrollTierSpec`` & ``StrategyEdgeDecomposition``)
    to guarantee ``0.00 bps`` numerical alignment.
    """
    w = max(100.0, float(w0))
    tier_spec = BankrollTierSpec(
        tier_name=f"Parity (${w:,.0f})",
        bankroll_usd=w,
        is_pdt_eligible=(w >= 25_000.0),
        futures_margin_eligible=(w >= _FUTURES_MARGIN_MIN_USD),
    )
    tier_rows: List[StrategyEdgeDecomposition] = BankrollTierComparisonEngine._evaluate_tier(tier_spec)
    rec = BankrollTierComparisonEngine.recommend_starting_strategy(w)
    top_id = str(rec["recommended_strategy_id"])
    matched_row = next((r for r in tier_rows if r.strategy_id == top_id), tier_rows[0])
    tmpl = _get_template_by_id(top_id)
    pdt_ok = (not tmpl.requires_pdt) or (tier_spec.is_pdt_eligible and w >= 25_000.0)
    margin_ok = (not tmpl.requires_futures_margin) or tier_spec.futures_margin_eligible
    pool_ok = w >= tmpl.required_pool_usd
    deployable = (
        min(_DEPLOYABLE_FRACTION * w, tmpl.capacity_ceiling_usd)
        if (matched_row.eligible and pdt_ok and margin_ok and pool_ok and tmpl.gross_edge_bps > 0.0)
        else 0.0
    )
    sat_ratio = deployable / max(1.0, tmpl.capacity_ceiling_usd)
    gross_bps = round(tmpl.gross_edge_bps, 2)
    fee_bps = round(tmpl.fee_bps, 2)
    half_spread_bps = round(tmpl.half_spread_bps, 2)
    slippage_bps = round(tmpl.base_slippage_bps * (1.0 + 1.5 * sat_ratio), 2)
    as_bps = round(tmpl.adverse_selection_bps, 2)
    net_bps = round(gross_bps - fee_bps - half_spread_bps - slippage_bps - as_bps, 2)

    eligible = bool(pdt_ok and margin_ok and pool_ok and net_bps > 0.0)
    if eligible and matched_row.eligible and deployable > 0.0:
        mu = net_bps / 10_000.0
        sig = max(0.01, tmpl.win_std_pct / 100.0)
        f_kelly_cap = 2.00 if tmpl.is_delta_neutral else 0.48
        f_kelly = min(f_kelly_cap, max(0.0, mu / (sig * sig)))
        f_gz = ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(
            f_kelly, 0.0, kappa=0.25, max_allowed_dd=0.20
        )
        f_eff = (deployable / w) * f_gz
        g_annual = tmpl.turns_per_year * (f_eff * mu - 0.5 * f_eff * f_eff * sig * sig)
        cagr_out = round(math.expm1(min(15.0, g_annual)) * 100.0, 2)
    else:
        cagr_out = 0.0

    return {
        "reference_strategy_id": top_id,
        "tier_engine_net_edge_bps": rec["net_edge_bps"],
        "optimizer_standalone_net_edge_bps": net_bps,
        "net_edge_bps_drift": round(abs(float(rec["net_edge_bps"]) - net_bps), 6),
        "tier_engine_cagr_pct": rec["expected_cagr_pct"],
        "optimizer_standalone_cagr_pct": cagr_out,
        "cagr_pct_drift": round(abs(float(rec["expected_cagr_pct"]) - cagr_out), 6),
        "exact_zero_bps_parity": bool(
            abs(float(rec["net_edge_bps"]) - net_bps) == 0.0
            and abs(float(rec["expected_cagr_pct"]) - cagr_out) == 0.0
        ),
    }


def _build_bankroll_grid(cfg: CompoundingConfig) -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    floor_ratio = max(1e-6, 1.0 - cfg.max_allowed_dd)
    for w in _DEFAULT_GRID_BANKROLLS:
        alloc = ShortHorizonCompoundingOptimizer.waterfall_allocate(w, current_dd=0.0, config=cfg)
        g_day, s_day = _compute_daily_portfolio_params(
            w,
            0.0,
            cfg.kappa,
            cfg.max_allowed_dd,
            cfg.pdt_threshold_usd,
            cfg.enforce_pdt_gate,
            apply_gz_throttle=True,
            apply_quarter_kelly_cap=True,
        )
        g_ann = g_day * 365.0
        s_ann = s_day * math.sqrt(365.0)
        active = [r for r in alloc if r["allocated_usd"] > 0.0]
        top = active[0] if active else alloc[0]
        grid.append(
            {
                "starting_bankroll_usd": w,
                "pdt_unlocked": bool((not cfg.enforce_pdt_gate) or (w >= cfg.pdt_threshold_usd)),
                "futures_margin_unlocked": bool(w >= _FUTURES_MARGIN_MIN_USD),
                "top_strategy_id": top["strategy_id"],
                "top_strategy_name": top["strategy_name"],
                "active_pods_count": len(active),
                "deployable_usd": round(sum(r["allocated_usd"] for r in active), 2),
                "annual_log_growth_pct": round(g_ann * 100.0, 2),
                "annual_vol_pct": round(s_ann * 100.0, 2),
                "closed_form_90d_p50_usd": round(w * math.exp(min(50.0, g_day * 90)), 2),
                "closed_form_180d_p50_usd": round(w * math.exp(min(50.0, g_day * 180)), 2),
                "closed_form_365d_p50_usd": round(w * math.exp(min(50.0, g_day * 365)), 2),
                "maclean_25k_prob": (
                    1.0
                    if w >= 25_000.0
                    else round(
                        ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(
                            g_ann, s_ann, 25_000.0 / w, floor_ratio
                        ),
                        4,
                    )
                ),
                "maclean_100k_prob": (
                    1.0
                    if w >= 100_000.0
                    else round(
                        ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(
                            g_ann, s_ann, 100_000.0 / w, floor_ratio
                        ),
                        4,
                    )
                ),
                "allocations": [
                    {
                        "strategy_id": r["strategy_id"],
                        "allocated_usd": r["allocated_usd"],
                        "net_edge_bps": r["net_edge_bps"],
                        "saturated": r["saturated"],
                    }
                    for r in active
                ],
            }
        )
    return grid


def build_default_compounding_snapshot(
    starting_bankroll_usd: float = 2_500.0,
    max_allowed_dd: float = 0.20,
    kappa: float = 0.25,
    enforce_pdt_gate: bool = True,
) -> Dict[str, Any]:
    """
    Produces a complete, JSON-safe snapshot for ``/api/compound`` and
    ``run_cockpit.py compound``. Sanitizes all inputs against non-finite values.
    """
    cfg = _sanitize_config(
        CompoundingConfig(
            starting_bankroll_usd=starting_bankroll_usd,
            max_allowed_dd=max_allowed_dd,
            kappa=kappa,
            enforce_pdt_gate=bool(enforce_pdt_gate),
        )
    )
    sim = ShortHorizonCompoundingOptimizer.simulate(cfg)
    payload: Dict[str, Any] = _to_json_safe(sim)
    payload["params"] = {
        "starting_bankroll_usd": cfg.starting_bankroll_usd,
        "max_allowed_dd": cfg.max_allowed_dd,
        "kappa": cfg.kappa,
        "enforce_pdt_gate": cfg.enforce_pdt_gate,
        "pdt_threshold_usd": cfg.pdt_threshold_usd,
        "horizons_days": list(cfg.horizons_days),
        "num_paths": cfg.num_paths,
        "seed": cfg.seed,
    }
    payload["tier_engine_parity"] = _compute_tier_engine_parity(cfg.starting_bankroll_usd)
    payload["bankroll_grid"] = _build_bankroll_grid(cfg)
    return _to_json_safe(payload)


__all__ = [
    "CompoundingConfig",
    "CompoundingSimulationResult",
    "FailureModeComparison",
    "HorizonTrajectoryStats",
    "MilestoneHitStats",
    "ShortHorizonCompoundingOptimizer",
    "build_default_compounding_snapshot",
]
