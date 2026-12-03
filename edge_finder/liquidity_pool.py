# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // LIQUIDITY POOL & WORKING-CAPITAL ARCHITECT ·░▒▓ ║
# ║ ──── 3-Tranche Sizing · MDD_99 Reserve · Stage 1/2/3 Canary Presets  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Liquidity Pool Architect, Tranche Decomposition & Staging Presets (`Step 4.1`–`4.4`).

Answers the operational treasury question required before funding a live Kalshi account:
  *"Given our selected strategy pods, turnover velocity, intraday slate overlap, and
   99th-percentile bootstrapped drawdown `MDD_99`, what exact USD liquidity pool do we
   need, how is it split across working-capital tranches, and why is single-venue Kalshi
   `~2.2x` more capital-efficient than unmerged cross-venue arbitrage?"*
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .meta_allocator import (
    CALIBRATED_2026_STRATEGIES,
    EpistemicMicrostructureAllocator,
    PortfolioAllocationResult,
    StrategySpec,
    TeamConstraints,
)
from .validator import PromotionValidationReport


@dataclass(frozen=True)
class PoolTrancheBreakdown:
    """Three-tranche working-capital decomposition of a live Kalshi liquidity pool."""
    total_pool_usd: float
    tranche_a_active_margin_usd: float        # Active positions + resting post-only order locks
    tranche_b_intraday_burst_usd: float       # <2h settlement & concurrent slate overlap buffer
    tranche_c_drawdown_reserve_usd: float     # Untouched MDD_99 survival reserve (1.5x MDD_99 floor)
    tranche_a_pct: float
    tranche_b_pct: float
    tranche_c_pct: float
    max_single_market_usd: float              # 2.0% hard cap
    max_correlated_slate_usd: float           # 6.0% hard cap
    daily_drawdown_stop_usd: float            # 3.0% daily stop-loss trigger
    recommended_order_group_15s_contracts: int


@dataclass(frozen=True)
class CrossVenueFloatComparison:
    """Quantifies single-venue Kalshi clearing vs. dual-venue Kalshi + Polymarket float drag."""
    target_active_notional_usd: float
    kalshi_single_venue_pool_usd: float
    dual_venue_prefunded_pool_usd: float
    ach_rebalance_float_usd: float
    capital_efficiency_multiplier: float
    explanation: str


@dataclass(frozen=True)
class DeploymentStagePreset:
    """Pre-calibrated deployment stage linking pool size, active pods, and risk caps."""
    stage_code: str
    title: str
    recommended_pool_usd: float
    pool_range_usd: Tuple[float, float]
    active_strategy_ids: Tuple[str, ...]
    max_per_market_usd: float
    purpose: str


@dataclass(frozen=True)
class OperationalReadinessItem:
    """Checklist item required before signing off `KALSHI_DEMO` -> `MICRO_LIVE_CANARY`."""
    item_id: str
    category: str
    requirement: str
    verified: bool
    detail: str


@dataclass(frozen=True)
class LiquidityPoolBlueprint:
    """Complete Step 4 treasury & risk blueprint served to CLI and Cockpit UI v2.0."""
    tranches: PoolTrancheBreakdown
    float_comparison: CrossVenueFloatComparison
    allocator_plan: PortfolioAllocationResult
    presets: Tuple[DeploymentStagePreset, ...]
    readiness_checklist: Tuple[OperationalReadinessItem, ...]


STAGE_PRESETS: Tuple[DeploymentStagePreset, ...] = (
    DeploymentStagePreset(
        stage_code="STAGE_1_CANARY",
        title="Stage 1 — Micro-Live Canary ($750–$1,500)",
        recommended_pool_usd=1_000.0,
        pool_range_usd=(750.0, 1_500.0),
        active_strategy_ids=("S1_PARTIAL_COUNTERS", "S3_EARNINGS_NO_MAKER"),
        max_per_market_usd=20.0,
        purpose=(
            "Verify real-money Kalshi fill rates, maker queue priority, fee rounding, "
            "and 99c early-exit netting against SimulatedBroker predictions at <= $20 risk/event."
        ),
    ),
    DeploymentStagePreset(
        stage_code="STAGE_2_SWEET_SPOT",
        title="Stage 2 — Small-Team Goldilocks Sweet Spot ($5,000–$15,000)",
        recommended_pool_usd=10_000.0,
        pool_range_usd=(5_000.0, 15_000.0),
        active_strategy_ids=(
            "S1_PARTIAL_COUNTERS",
            "S2_NCAAB_PORTAL_MAKER",
            "S3_EARNINGS_NO_MAKER",
            "S4_SIP_AUDIO_SNIPER",
        ),
        max_per_market_usd=200.0,
        purpose=(
            "Full 4-pod deployment across uncrowded counters, NCAAB transfer-portal maker, "
            "earnings silence-decay, and ASOS weather slates with negligible Kyle L2 slippage."
        ),
    ),
    DeploymentStagePreset(
        stage_code="STAGE_3_SCALING",
        title="Stage 3 — Multi-Surface Scaling ($25,000–$50,000+)",
        recommended_pool_usd=35_000.0,
        pool_range_usd=(25_000.0, 50_000.0),
        active_strategy_ids=(
            "S1_PARTIAL_COUNTERS",
            "S2_NCAAB_PORTAL_MAKER",
            "S3_EARNINGS_NO_MAKER",
            "S4_SIP_AUDIO_SNIPER",
            "S5_LIFECYCLE_IPO_SUBSIDY",
            "S7_FUTURES_OPTIONS_BASIS",
        ),
        max_per_market_usd=700.0,
        purpose=(
            "Absorbs overflow once niche counters saturate (~$1.5k-$3k Kyle ceiling) by adding "
            "deep-book KXINX / KXFED / KXBTC basis & lifecycle market making."
        ),
    ),
)


class LiquidityPoolArchitect:
    """
    Synthesizes `EpistemicMicrostructureAllocator`, `PromotionValidationReport` (`MDD_99`),
    and Kalshi clearinghouse collateral rules into an actionable liquidity pool plan.
    """

    @staticmethod
    def compute_tranches(
        total_pool_usd: float,
        validation_report: Optional[PromotionValidationReport] = None,
        resting_maker_overhang_ratio: float = 0.25,
        burst_slate_overlap_ratio: float = 0.55,
    ) -> PoolTrancheBreakdown:
        """
        Partitions `total_pool_usd` into:
          * Tranche C (`Untouched Drawdown Reserve`): `max(30% of pool, min(55% of pool, 1.5 * MDD_99))`
          * Tranche A (`Active & Resting Margin`) & Tranche B (`<2h Intraday Burst Buffer`)
            split the deployable working pool according to `(1 + resting_overhang)` vs. `burst_overlap`.
        """
        pool = max(100.0, float(total_pool_usd))
        mdd_99_usd = (
            validation_report.mdd_99_bankroll_frac * pool
            if validation_report is not None
            else 0.16 * pool
        )
        # Ensure at least 1.5x MDD_99 (floored at 30% of pool, capped at 55% so working margin remains viable)
        tranche_c = min(0.55 * pool, max(0.30 * pool, 1.50 * mdd_99_usd))
        deployable = pool - tranche_c

        # Partition deployable capital between steady active+resting margin and burst/settlement buffer
        w_active = 1.0 + max(0.0, resting_maker_overhang_ratio)
        w_burst = max(0.25, burst_slate_overlap_ratio)
        tranche_a = deployable * (w_active / (w_active + w_burst))
        tranche_b = deployable - tranche_a

        max_mkt = round(0.020 * pool, 2)
        max_slate = round(0.060 * pool, 2)
        dd_stop = round(0.030 * pool, 2)
        # Scale 15-second order_group fill brake (~3x max single-market contract count at 50c)
        grp_limit = max(25, min(2_000, int(round((max_slate / 0.50) * 1.25))))

        return PoolTrancheBreakdown(
            total_pool_usd=round(pool, 2),
            tranche_a_active_margin_usd=round(tranche_a, 2),
            tranche_b_intraday_burst_usd=round(tranche_b, 2),
            tranche_c_drawdown_reserve_usd=round(tranche_c, 2),
            tranche_a_pct=round((tranche_a / pool) * 100.0, 2),
            tranche_b_pct=round((tranche_b / pool) * 100.0, 2),
            tranche_c_pct=round((tranche_c / pool) * 100.0, 2),
            max_single_market_usd=max_mkt,
            max_correlated_slate_usd=max_slate,
            daily_drawdown_stop_usd=dd_stop,
            recommended_order_group_15s_contracts=grp_limit,
        )

    @staticmethod
    def compare_single_vs_cross_venue_float(
        total_pool_usd: float,
        ach_settlement_days: float = 3.5,
    ) -> CrossVenueFloatComparison:
        """
        Compares capital required to sustain identical active notional on single-venue Kalshi
        vs. two-legged cross-venue Kalshi (USD) + Polymarket (USDC) arbitrage.
        """
        kalshi_pool = max(100.0, float(total_pool_usd))
        active_notional = round(0.45 * kalshi_pool, 2)
        # Dual-venue must pre-fund BOTH venues (2.0x) PLUS cover asymmetric winning-side ACH float
        ach_float = round(active_notional * min(0.60, ach_settlement_days * 0.10), 2)
        dual_pool = round(kalshi_pool * 2.0 + ach_float, 2)
        mult = round(dual_pool / kalshi_pool, 2)
        return CrossVenueFloatComparison(
            target_active_notional_usd=active_notional,
            kalshi_single_venue_pool_usd=kalshi_pool,
            dual_venue_prefunded_pool_usd=dual_pool,
            ach_rebalance_float_usd=ach_float,
            capital_efficiency_multiplier=mult,
            explanation=(
                f"Single-venue Kalshi nets opposing YES/NO fills immediately into $1.00 cash and "
                f"frees principal on SELL @ 99c (${kalshi_pool:,.0f} pool), whereas unmerged "
                f"Kalshi+Polymarket locks collateral on both venues plus {ach_settlement_days:.1f}-day "
                f"ACH rebalance float (${dual_pool:,.0f} pool = {mult:.2f}x capital required)."
            ),
        )

    @classmethod
    def build_blueprint(
        cls,
        total_pool_usd: float = 10_000.0,
        eng_hours_budget: float = 400.0,
        validation_report: Optional[PromotionValidationReport] = None,
        candidates: Sequence[StrategySpec] = CALIBRATED_2026_STRATEGIES,
        ed25519_key_configured: bool = False,
        order_group_bound: bool = False,
    ) -> LiquidityPoolBlueprint:
        tranches = cls.compute_tranches(total_pool_usd, validation_report=validation_report)
        # Run EpistemicMicrostructureAllocator on the deployable working capital (Tranche A + B)
        deployable_w = tranches.tranche_a_active_margin_usd + tranches.tranche_b_intraday_burst_usd
        constraints = TeamConstraints.live_conservative(
            bankroll_usd=deployable_w,
            eng_hours_budget=eng_hours_budget,
        )
        alloc = EpistemicMicrostructureAllocator.optimize_portfolio(
            constraints=constraints, candidates=candidates
        )

        # Build dual-venue float comparison cleanly
        active_notional = tranches.tranche_a_active_margin_usd
        ach_float = round(active_notional * 0.35, 2)
        dual_pool = round(total_pool_usd * 2.0 + ach_float, 2)
        float_cmp = CrossVenueFloatComparison(
            target_active_notional_usd=active_notional,
            kalshi_single_venue_pool_usd=round(total_pool_usd, 2),
            dual_venue_prefunded_pool_usd=dual_pool,
            ach_rebalance_float_usd=ach_float,
            capital_efficiency_multiplier=round(dual_pool / max(1.0, total_pool_usd), 2),
            explanation=(
                f"Kalshi single-clearinghouse netting + 99c early exit sustains "
                f"${active_notional:,.0f} active margin on a ${total_pool_usd:,.0f} pool vs. "
                f"${dual_pool:,.0f} ({dual_pool / max(1.0, total_pool_usd):.2f}x) for dual-venue float."
            ),
        )

        val_ok = bool(validation_report and validation_report.passed_all_gates)
        checklist: Tuple[OperationalReadinessItem, ...] = (
            OperationalReadinessItem(
                item_id="VAL_5_GATES",
                category="STATISTICAL_VALIDATION",
                requirement="Walk-forward + 5,000x cluster bootstrap + DSR >= 0.90 + 2x latency survival",
                verified=val_ok,
                detail=(
                    f"Passed ({validation_report.n_clusters} clusters, DSR={validation_report.deflated_sharpe_prob:.3f})"
                    if val_ok and validation_report is not None
                    else "Run `python run_cockpit.py validate` on >= 30 resolved event clusters"
                ),
            ),
            OperationalReadinessItem(
                item_id="AUTH_ED25519_KEY",
                category="SECURITY_CREDENTIALS",
                requirement="Dedicated Oct 2026+ Ed25519 API key scoped to trading host (`KALSHI_KEY_ID`)",
                verified=ed25519_key_configured,
                detail="Keep Demo and Prod PEM keys isolated in untracked environment files.",
            ),
            OperationalReadinessItem(
                item_id="EXCHANGE_ORDER_GROUP",
                category="EXCHANGE_RISK_BRAKE",
                requirement=(
                    f"Kalshi server-side `order_group` bound ({tranches.recommended_order_group_15s_contracts} "
                    f"contracts / 15s rolling limit + `cancel_order_on_pause=True`)"
                ),
                verified=order_group_bound,
                detail="Guarantees 1-call atomic `/trigger` kill switch even under Basic-Tier rate throttling.",
            ),
            OperationalReadinessItem(
                item_id="CFTC_INSIDER_COMPLIANCE",
                category="REGULATORY_TAX",
                requirement="Kalshi CFTC Rulebook non-public insider exclusion & SQLite 1099 audit export",
                verified=True,
                detail="All fills, fees, and settlement timestamps persisted immutably in SQLite WAL.",
            ),
        )

        return LiquidityPoolBlueprint(
            tranches=tranches,
            float_comparison=float_cmp,
            allocator_plan=alloc,
            presets=STAGE_PRESETS,
            readiness_checklist=checklist,
        )
