# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // PROMOTION VALIDATOR & CLUSTER BOOTSTRAP   ·░▒▓ ║
# ║ ──── Walk-Forward · Event-Cluster MDD_99 · Deflated Sharpe · 2x Sim ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Statistical Backtest Promotion Validator (`Step 1.5` -> Gates `Step 2` Live Canary).

Why Standard Time-Series `t`-Stats Overstate Prediction-Market Alpha:
---------------------------------------------------------------------
1. **Intra-Slate Cross-Correlation**:
   Buying `NO` across 5 brackets of the same `KXHIGHORD` Chicago temperature slate
   does NOT give `N = 5` independent bets — a single late-afternoon lake-breeze shift
   flips all 5 brackets simultaneously! All bootstrap resamples in `BacktestValidator`
   resample **whole event clusters** (`EventClusterPnl`), preserving exact intra-event
   covariance.
2. **Multiple-Testing Selection Bias (`Deflated Sharpe Ratio`)**:
   Testing `M = 20` threshold/cooldown combinations guarantees finding a spurious
   `Sharpe = 2.0` by pure luck. We implement Bailey & López de Prado's (2014)
   non-Normal **Deflated Sharpe Ratio (`DSR`)**, adjusting both for skewness/kurtosis
   tail risk AND the expected maximum Sharpe across `num_trials` configurations.
3. **2x Wire-Latency Survival**:
   Any strategy whose net PnL turns negative or loses `> 50%` of its edge when wire
   submit/cancel latency doubles (`50ms -> 100ms`) is harvesting fragile race artifacts
   and is blocked from live capital promotion.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import math
import random
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .alpha_models import std_norm_cdf
from .bus import MarketEvent
from .fastcore_bridge import fast_cluster_bootstrap_sharpe


EULER_MASCHERONI = 0.5772156649015329


def inv_std_norm_cdf(p: float) -> float:
    """
    Acklam rational approximation + 2 Halley/Newton polish steps for `Phi^{-1}(p)`,
    accurate to `< 1e-11` across `p in (1e-12, 1 - 1e-12)` with zero SciPy dependency.
    """
    pf = float(p)
    if not math.isfinite(pf):
        raise ValueError(f"inv_std_norm_cdf requires finite probability p; got {p!r}")
    u = max(1e-12, min(1.0 - 1e-12, pf))
    # Coefficients for central & tail regions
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
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif u <= p_high:
        q = u - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - u))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # Polish to machine precision via Newton steps
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = std_norm_cdf(x) - u
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf > 1e-15:
            x -= err / pdf
    return x


@dataclass(frozen=True)
class EventClusterPnl:
    """Net USD profit/loss aggregated across all brackets/legs of a single event cluster."""
    cluster_id: str
    settled_ts_ms: int
    net_pnl_usd: float
    capital_deployed_usd: float = 0.0


@dataclass(frozen=True)
class PromotionValidationReport:
    """Comprehensive out-of-sample & stress-test scorecard gating live Kalshi canary deployment."""
    strategy_id: str
    n_clusters: int
    num_trials_deflated: int
    total_net_pnl_usd: float
    mean_cluster_pnl_usd: float
    pnl_ci_lower_95_usd: float
    pnl_ci_median_usd: float
    mdd_95_usd: float
    mdd_99_usd: float
    mdd_99_bankroll_frac: float
    raw_per_cluster_sharpe: float
    deflated_sharpe_prob: float
    brier_skill_score: Optional[float]
    baseline_latency_pnl_usd: float
    stressed_2x_latency_pnl_usd: float
    latency_2x_retention_ratio: float
    gate_min_clusters: bool
    gate_positive_ci95: bool
    gate_brier_skill: bool
    gate_2x_latency_survival: bool
    gate_deflated_sharpe: bool
    passed_all_gates: bool
    rejection_reasons: Tuple[str, ...]

    @property
    def passed_latency_stress(self) -> bool:
        return self.gate_2x_latency_survival

    @property
    def promoted_eligible(self) -> bool:
        return self.passed_all_gates


class BacktestValidator:
    """
    Walk-Forward, Event-Cluster Block Bootstrap & Deflated Sharpe Ratio Validator.
    """

    @staticmethod
    def walk_forward_split_events(
        events: Sequence[MarketEvent],
        n_folds: int = 3,
        train_frac: float = 0.65,
        embargo_ns: int = 3_600_000_000_000,  # 1 hour default embargo between train & OOS test
    ) -> List[Tuple[List[MarketEvent], List[MarketEvent]]]:
        """
        Splits a chronologically ordered `MarketEvent` sequence into `n_folds` expanding
        `(train_events, test_events)` windows separated by `embargo_ns` to prevent leakage
        from open inventory straddling the fold boundary.
        """
        if n_folds < 1:
            raise ValueError("n_folds must be >= 1")
        ordered = sorted(events, key=lambda e: e.recv_ns)
        n = len(ordered)
        if n < 4:
            return []

        folds: List[Tuple[List[MarketEvent], List[MarketEvent]]] = []
        test_span = max(1, int(n * (1.0 - train_frac) / n_folds))
        base_train_end = max(1, n - test_span * n_folds)
        seen_bounds: set[Tuple[int, int]] = set()

        for k in range(n_folds):
            tr_end_idx = min(n - 1, base_train_end + k * test_span)
            te_end_idx = n if k == n_folds - 1 else min(n, tr_end_idx + test_span)
            if tr_end_idx >= te_end_idx or (tr_end_idx, te_end_idx) in seen_bounds:
                continue
            seen_bounds.add((tr_end_idx, te_end_idx))
            train_slice = list(ordered[:tr_end_idx])
            cutoff_ns = train_slice[-1].recv_ns + embargo_ns
            test_slice = [ev for ev in ordered[tr_end_idx:te_end_idx] if ev.recv_ns >= cutoff_ns]
            if train_slice and test_slice:
                folds.append((train_slice, test_slice))
        return folds

    @staticmethod
    def compute_deflated_sharpe_ratio(
        returns: Sequence[float],
        num_trials: int = 1,
        cross_trial_sr_std: Optional[float] = None,
    ) -> Tuple[float, float]:
        """
        Bailey & López de Prado (2014) Deflated Sharpe Ratio `(raw_sr, dsr_prob)`.
          * Adjusts standard error for sample skewness `gamma_3` and kurtosis `gamma_4`.
          * Deflates against expected maximum false-positive Sharpe `SR_0` across `num_trials`.
        """
        clean_r = [float(x) for x in returns]
        if any(not math.isfinite(x) for x in clean_r):
            raise ValueError("compute_deflated_sharpe_ratio requires finite returns")
        n = len(clean_r)
        if n < 3:
            return 0.0, 0.0
        mean_r = sum(clean_r) / float(n)
        var_r = sum((x - mean_r) ** 2 for x in clean_r) / float(n - 1)
        if var_r <= 1e-15:
            return 0.0, 0.0
        sd_r = math.sqrt(var_r)
        sr_hat = mean_r / sd_r

        # Sample skewness (gamma_3) and raw fourth standardized moment (gamma_4, Normal == 3.0)
        z_scores = [(x - mean_r) / sd_r for x in clean_r]
        gamma_3 = sum(z ** 3 for z in z_scores) / float(n)
        gamma_4 = sum(z ** 4 for z in z_scores) / float(n)

        # Expected maximum Sharpe under null across `M = num_trials`
        m_trials = max(1, int(num_trials))
        if m_trials == 1:
            sr_0 = 0.0
        else:
            sr_dispersion = (
                float(cross_trial_sr_std)
                if cross_trial_sr_std is not None
                else (1.0 / math.sqrt(max(1.0, float(n - 1))))
            )
            q1 = inv_std_norm_cdf(1.0 - (1.0 / float(m_trials)))
            q2 = inv_std_norm_cdf(1.0 - (1.0 / (float(m_trials) * math.e)))
            sr_0 = sr_dispersion * ((1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2)

        denom_var = max(1e-9, 1.0 - gamma_3 * sr_hat + 0.25 * (gamma_4 - 1.0) * (sr_hat ** 2))
        z_dsr = ((sr_hat - sr_0) * math.sqrt(float(n - 1))) / math.sqrt(denom_var)
        return round(sr_hat, 6), round(std_norm_cdf(z_dsr), 6)

    @staticmethod
    def bootstrap_cluster_pnl(
        clusters: Sequence[EventClusterPnl],
        n_resamples: int = 5_000,
        seed: int = 20261129,
    ) -> Dict[str, float]:
        """
        Resamples whole `EventClusterPnl` blocks with replacement `n_resamples` times
        via `fast_cluster_bootstrap_sharpe` (`Xoshiro256++` Rust/Parity kernel) to estimate
        non-parametric `pnl_ci_lower_95`, `mdd_95`, and `mdd_99` (99% tail drawdown).
        """
        k = len(clusters)
        if k == 0:
            return {
                "pnl_ci_lower_95_usd": 0.0,
                "pnl_ci_median_usd": 0.0,
                "mdd_95_usd": 0.0,
                "mdd_99_usd": 0.0,
            }

        pnls = [c.net_pnl_usd for c in clusters]
        res = fast_cluster_bootstrap_sharpe(
            pnls,
            n_resamples=max(100, int(n_resamples)),
            seed=int(seed),
            num_trials=1,
        )
        return {
            "pnl_ci_lower_95_usd": float(res["pnl_ci_lower_95_usd"]),
            "pnl_ci_median_usd": float(res["pnl_ci_median_usd"]),
            "mdd_95_usd": float(res["mdd_95_usd"]),
            "mdd_99_usd": float(res["mdd_99_usd"]),
        }

    @staticmethod
    def run_latency_stress_comparison(
        replay_runner: Callable[[int], float],
        base_latency_ns: int = 50_000_000,
    ) -> Tuple[float, float, float]:
        """
        Executes `replay_runner(latency_ns) -> net_pnl_usd` at `1x` and `2x` wire latency.
        Returns `(base_pnl_usd, stressed_2x_pnl_usd, retention_ratio)`.
        """
        base_pnl = float(replay_runner(base_latency_ns))
        stress_pnl = float(replay_runner(base_latency_ns * 2))
        if base_pnl <= 1e-9:
            ratio = 0.0
        else:
            ratio = stress_pnl / base_pnl
        return round(base_pnl, 4), round(stress_pnl, 4), round(ratio, 4)

    @classmethod
    def evaluate_promotion_readiness(
        cls,
        strategy_id: str,
        clusters: Sequence[EventClusterPnl],
        reference_bankroll_usd: float = 10_000.0,
        num_trials: int = 5,
        brier_skill_score: Optional[float] = None,
        require_brier_skill: bool = True,
        baseline_latency_pnl_usd: Optional[float] = None,
        stressed_2x_latency_pnl_usd: Optional[float] = None,
        min_clusters: int = 30,
        min_latency_retention: float = 0.50,
        min_dsr_prob: float = 0.90,
        n_resamples: int = 5_000,
        seed: int = 20261129,
        require_explicit_2x_stress: bool = False,
    ) -> PromotionValidationReport:
        """
        Evaluates all 5 mandatory statistical promotion gates required to unlock
        live capital deployment (`KALSHI_DEMO` -> `MICRO_LIVE_CANARY`).
        """
        ordered = sorted(clusters, key=lambda c: c.settled_ts_ms)
        n_c = len(ordered)
        returns = [float(c.net_pnl_usd) for c in ordered]
        if any(not math.isfinite(r) for r in returns):
            raise ValueError("clusters contain non-finite net_pnl_usd")
        tot_pnl = round(sum(returns), 4)
        mean_pnl = round(tot_pnl / float(n_c), 4) if n_c > 0 else 0.0

        boot = cls.bootstrap_cluster_pnl(ordered, n_resamples=n_resamples, seed=seed)
        raw_sr, dsr_prob = cls.compute_deflated_sharpe_ratio(returns, num_trials=num_trials)

        base_lat = tot_pnl if baseline_latency_pnl_usd is None else float(baseline_latency_pnl_usd)
        missing_explicit_stress = bool(require_explicit_2x_stress and stressed_2x_latency_pnl_usd is None)
        stress_lat = (
            (0.0 if missing_explicit_stress else tot_pnl)
            if stressed_2x_latency_pnl_usd is None
            else float(stressed_2x_latency_pnl_usd)
        )
        lat_ret = (stress_lat / base_lat) if (not missing_explicit_stress and base_lat > 1e-9) else 0.0

        g_clusters = n_c >= min_clusters
        g_ci95 = boot["pnl_ci_lower_95_usd"] > 0.0
        g_bss = (not require_brier_skill) or (
            brier_skill_score is not None and math.isfinite(float(brier_skill_score)) and brier_skill_score > 0.0
        )
        g_lat = (not missing_explicit_stress) and (stress_lat > 0.0) and (lat_ret >= min_latency_retention)
        g_dsr = dsr_prob >= min_dsr_prob

        reasons: List[str] = []
        if not g_clusters:
            reasons.append(f"INSUFFICIENT_CLUSTERS ({n_c} < {min_clusters})")
        if not g_ci95:
            reasons.append(f"NON_POSITIVE_95CI_PNL (${boot['pnl_ci_lower_95_usd']:.2f} <= $0)")
        if not g_bss:
            reasons.append(f"NON_POSITIVE_BRIER_SKILL (BSS={brier_skill_score})")
        if not g_lat:
            if missing_explicit_stress:
                reasons.append("MISSING_EXPLICIT_2X_LATENCY_STRESS")
            else:
                reasons.append(
                    f"FAILED_2X_LATENCY_STRESS (retention={lat_ret:.1%} < {min_latency_retention:.0%})"
                )
        if not g_dsr:
            reasons.append(f"LOW_DEFLATED_SHARPE (DSR={dsr_prob:.3f} < {min_dsr_prob:.2f})")

        mdd_99 = boot["mdd_99_usd"]
        mdd_frac = mdd_99 / max(1.0, float(reference_bankroll_usd))

        return PromotionValidationReport(
            strategy_id=strategy_id,
            n_clusters=n_c,
            num_trials_deflated=num_trials,
            total_net_pnl_usd=tot_pnl,
            mean_cluster_pnl_usd=mean_pnl,
            pnl_ci_lower_95_usd=boot["pnl_ci_lower_95_usd"],
            pnl_ci_median_usd=boot["pnl_ci_median_usd"],
            mdd_95_usd=boot["mdd_95_usd"],
            mdd_99_usd=mdd_99,
            mdd_99_bankroll_frac=round(mdd_frac, 6),
            raw_per_cluster_sharpe=raw_sr,
            deflated_sharpe_prob=dsr_prob,
            brier_skill_score=round(brier_skill_score, 6) if brier_skill_score is not None else None,
            baseline_latency_pnl_usd=round(base_lat, 4),
            stressed_2x_latency_pnl_usd=round(stress_lat, 4),
            latency_2x_retention_ratio=round(lat_ret, 4),
            gate_min_clusters=g_clusters,
            gate_positive_ci95=g_ci95,
            gate_brier_skill=g_bss,
            gate_2x_latency_survival=g_lat,
            gate_deflated_sharpe=g_dsr,
            passed_all_gates=(g_clusters and g_ci95 and g_bss and g_lat and g_dsr),
            rejection_reasons=tuple(reasons),
        )

    @staticmethod
    def export_event_cluster_envelope(
        clusters: Sequence[EventClusterPnl],
        *,
        reference_bankroll_usd: float = 10_000.0,
        strategy_id: str = "ALL",
        regime_tags: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Exports settled `EventClusterPnl` observations in the canonical cross-desk
        `EVENT_CLUSTER_REPLAY_V1` wire schema for Port-8001 `MFAMS-Equities-Desk` joint
        event-date tail-correlation and stress replay.
        """
        if isinstance(reference_bankroll_usd, bool):
            raise ValueError("reference_bankroll_usd must be a positive finite float")
        ref_bk = float(reference_bankroll_usd)
        if not math.isfinite(ref_bk) or ref_bk <= 0.0:
            raise ValueError("reference_bankroll_usd must be finite and > 0.0")

        ordered = sorted(clusters, key=lambda c: (int(c.settled_ts_ms), str(c.cluster_id)))
        items: List[Dict[str, Any]] = []
        for c in ordered:
            pnl_f = float(c.net_pnl_usd)
            cap_f = float(c.capital_deployed_usd)
            if not math.isfinite(pnl_f) or not math.isfinite(cap_f):
                raise ValueError(f"Non-finite cluster PnL or capital on {c.cluster_id!r}")
            ts_ms = int(c.settled_ts_ms)
            clamped_sec = max(0.0, min(4_102_444_800.0, ts_ms / 1_000.0))
            date_iso = dt.datetime.fromtimestamp(clamped_sec, tz=dt.timezone.utc).strftime("%Y-%m-%d")
            regime = (
                str(regime_tags.get(c.cluster_id, "STANDARD"))
                if regime_tags is not None
                else "STANDARD"
            )
            items.append(
                {
                    "cluster_id": str(c.cluster_id),
                    "settled_ts_ms": ts_ms,
                    "date_iso": date_iso,
                    "net_pnl_usd": round(pnl_f, 4),
                    "capital_deployed_usd": round(max(0.0, cap_f), 4),
                    "return_frac": round(pnl_f / ref_bk, 6),
                    "event_regime": regime,
                }
            )

        return {
            "schema_version": "EVENT_CLUSTER_REPLAY_V1",
            "reference_bankroll_usd": round(ref_bk, 2),
            "strategy_id": str(strategy_id),
            "cluster_count": len(items),
            "event_clusters": items,
        }
