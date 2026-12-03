# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // EPISTEMIC-MICROSTRUCTURE META-ALLOCATOR   ·░▒▓ ║
# ║ ──── Joint Bankroll, Latency, L2 Kyle-Lambda & Engineering Optimizer ─── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
First-Principles Mathematical Theory & Solver for Category and Strategy Selection.

UNIFIED THEORETICAL FRAMEWORK
-----------------------------
Answers the meta-question every quantitative team faces before writing strategy code:
  *"Given liquid bankroll W, end-to-end reaction latency l_team, and engineering budget
   H_team, WHICH `(Category, Strategy)` pairs should we build and how much capital should
   each receive?"*

1. **Latency-Attenuated Epistemic Edge (`surviving_net_edge`)**:
   At signal arrival `t = 0`, our model or primary telemetry holds probability advantage
   `Delta_p0` over resting market price `P_s`. Public price discovery erodes that gap with
   characteristic half-life `tau_s`:
       delta_s(l) = Delta_p0 * 2^(-l / tau_s) - c_fee * P_s * (1 - P_s)
   - If `l >> tau_s` (e.g. `l = 350ms` vs. `tau_s = 59ms` on NBA cross-venue arbs), `2^(-l/tau)`
     collapses by >98% and `delta_s(l) < 0` -> mathematically untradable.
   - If `c_fee < 0` (post-only maker earning Polymarket liquidity rewards / rebates exceeding
     adverse selection), the fee term becomes a *tailwind* rather than a hurdle.

2. **Kyle-Lambda L2 Depth Saturation & Closed-Form Optimal Dollar Stake (`u_s^*`)**:
   Walking a finite Level-2 order book (`L2OrderBook.walk_vwap`) of inverse depth slope
   `lambda_s` (`d(VWAP_prob) / d(USD_staked)`) shifts average fill price by `0.5 * lambda_s * u_s`.
   Combined with estimation-inflated payoff variance `nu_s^2 = (p_s*(1 - p_s) + sigma_p^2) / P_s^2`,
   risk-adjusted expected log-wealth growth per trade for dollar stake `u_s` is:
       Delta_L_s(u_s; W) = ((delta_s - 0.5 * lambda_s * u_s) / (W * P_s)) * u_s
                           - (nu_s^2 / (2 * kappa * W^2)) * u_s^2
   Setting `d(Delta_L_s) / d(u_s) = 0` yields the exact unified bet-sizing law:
       u_s^*(W, mu_W) = max(0,  (delta_s - P_s * tau_lock_frac * mu_W) / (lambda_s + P_s * nu_s^2 / (kappa * W)))
   - **Small-W Limit (`W -> 0`)**: Reduces to uncertainty-shrunk Fractional Kelly `u_s^* ~ W`.
   - **Large-W Limit (`W -> inf`)**: Saturates at **Kyle's Monopolist Capacity Ceiling**
     `u_s^max = delta_s / lambda_s`, capping single-event profit at `delta_s^2 / (2 * P_s * lambda_s)`.

3. **Grossman-Stiglitz Institutional Exclusion ("The Goldilocks Uncrowded Basin")**:
   An HFT firm facing illustrative annual pod overhead `F_HFT` (~$300k/yr, heuristic prior)
   cannot rationally enter vertical `s` whenever maximum annual extractable profit across all
   `B_s` events satisfies:
       Pi_s^ceiling = B_s * (delta_s^HFT(0))^2 / (2 * P_s * lambda_s)  <  F_HFT
   Small teams (illustrative tooling overhead `F_team ~ $500/yr`) thrive strictly inside the
   Goldilocks Basin where `Pi_s^ceiling < F_HFT` AND `l_team << tau_s`.

Primary-Source Theoretical & Empirical References:
--------------------------------------------------
- Dalen (2025, `arXiv:2510.15205`): Belief-space logit jump-diffusion pricing
- Xi, Moallemi, Pai & Wang (2026, `arXiv:2607.08199`): DR-AS adverse-selection variance
- Dai, Jia & Yu (2026, `arXiv:2606.31675`): Arbitrage & market-microstructure limits
- Moshrefi (2026, `arXiv:2607.14430`): Geometric cross-game parlay overpricing
- Kim, et al. (2026, `arXiv:2602.21229`): MixMCP mention-market transcript / linguistic forecasting
- Kim & Hansen (2026, `arXiv:2607.09426`): Quarter-hour algorithmic clock volatility
- Sakuma (2026, `arXiv:2603.07600`): Short-tenor binary jump-diffusion pricing
- Saguillo et al. (2025, `arXiv:2508.03474`): NegRisk & multi-outcome rebalancing mechanics

4. **Lagrangian Collateral-Velocity & 0-1 Engineering Knapsack Solver**:
   Binary prediction contracts lock 100% collateral for `T_lock_days` (`v_s = 365 / T_lock_days`
   turns/yr), requiring concurrent tied-up capital `(B_s * T_lock_days / 365) * u_s`.
   `EpistemicMicrostructureAllocator` solves the exact inner convex dual over shadow collateral
   cost `mu_W >= 0` via bisection and optimizes the outer discrete engineering-budget subset
   `sum(z_s * h_s) <= H_team` so every engineering hour and bankroll dollar maximizes net CAGR.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .models import OrderSide
from .orderbook import L2OrderBook


@dataclass(frozen=True)
class StrategySpec:
    """
    Measurable 8-parameter epistemic & microstructure signature of a `(Category, Strategy)` pair.

    Units:
      - `raw_edge_prob`: Intrinsic probability edge `Delta_p0 in [0, 1)` at zero latency (`0.05` = 5c).
      - `model_std_error`: Posterior standard error `sigma_p` on our probability estimate.
      - `half_life_sec`: Characteristic decay half-life `tau_s` of the mispricing in seconds.
      - `rep_price_prob`: Representative contract entry price `P_s in (0, 1)`.
      - `eff_fee_coeff`: Net variance fee rate `c_fee` (`+0.07` Kalshi taker, `0.0` Poly maker,
                         negative when liquidity subsidies exceed adverse selection).
      - `kyle_lambda_per_usd`: L2 order-book VWAP price impact per USD staked (`dP / d$`).
                               E.g., `2e-5` means a `$1,000` clip moves fill probability by `+2.0c`.
      - `annual_breadth`: Total opportunities `B_s` per year across the category.
      - `intra_corr`: Average pairwise correlation `rho_s in [0, 1)` among concurrent bets.
      - `lockup_days`: Average days collateral stays locked before resolution/merge (`T_lock`).
      - `eng_hours_cost`: Engineering hours required to build, test, and maintain the pipeline.
      - `custom_latency_sec`: Optional transport-specific latency override (e.g. `0.65s` SIP audio).
      - `regulatory_active`: `False` if halted/stayed by CFTC or exchange rulebook.
    """

    strategy_id: str
    name: str
    category: str
    raw_edge_prob: float
    model_std_error: float
    half_life_sec: float
    rep_price_prob: float
    eff_fee_coeff: float
    kyle_lambda_per_usd: float
    annual_breadth: float
    intra_corr: float
    lockup_days: float
    eng_hours_cost: float
    custom_latency_sec: Optional[float] = None
    regulatory_active: bool = True


@dataclass(frozen=True)
class TeamConstraints:
    """Capital, latency, engineering-bandwidth, and risk-aversion constraints for the team."""

    bankroll_usd: float = 10_000.0
    default_latency_sec: float = 0.35       # 350ms Python WS loop on laptop / standard VPS
    eng_hours_budget: float = 400.0         # e.g. 5 teammates x 8 hrs/wk x 10 weeks
    kelly_fraction_kappa: float = 0.50      # Half-Kelly research default; 0.25 Quarter-Kelly for live
    hft_fixed_overhead_usd: float = 300_000.0  # Institutional annual pod hurdle `F_HFT`
    single_event_cap_frac: float = 0.25     # 0.25 research ceiling; 0.02 enforced in live_conservative()
    opportunity_cost_floor_annual: float = 0.0  # Optional e.g. 0.045 SGOV T-bill floor on cross-desk capital

    @classmethod
    def live_conservative(
        cls,
        bankroll_usd: float = 10_000.0,
        eng_hours_budget: float = 400.0,
        default_latency_sec: float = 0.25,
        opportunity_cost_floor_annual: float = 0.0,
    ) -> "TeamConstraints":
        """
        Production Kalshi Canary / Sweet-Spot risk profile (`Step 3` & `Step 4`):
        Enforces Quarter-Kelly (`kappa = 0.25`) and a strict `2.0%` per-market cap.
        """
        return cls(
            bankroll_usd=bankroll_usd,
            default_latency_sec=default_latency_sec,
            eng_hours_budget=eng_hours_budget,
            kelly_fraction_kappa=0.25,
            single_event_cap_frac=0.02,
            opportunity_cost_floor_annual=opportunity_cost_floor_annual,
        )


@dataclass(frozen=True)
class StrategyEvaluation:
    """Complete closed-form & dual-constrained diagnostic output for one `StrategySpec`."""

    spec: StrategySpec
    selected: bool
    effective_latency_sec: float
    surviving_edge_prob: float
    effective_breadth: float
    concurrent_slots: float
    kyle_max_clip_usd: float
    hft_profit_ceiling_usd: float
    in_goldilocks_basin: bool
    optimal_clip_usd: float
    locked_capital_usd: float
    capital_share_pct: float
    expected_annual_profit_usd: float
    risk_adj_annual_growth_pct: float
    status_reason: str


@dataclass(frozen=True)
class PortfolioAllocationResult:
    """Optimal joint `(Engineering Subset z^*, Bankroll Allocation u^*)` solution."""

    constraints: TeamConstraints
    shadow_collateral_rate_annual: float
    total_eng_hours_used: float
    total_locked_capital_usd: float
    expected_annual_profit_usd: float
    expected_risk_adj_cagr_pct: float
    evaluations: Tuple[StrategyEvaluation, ...]


# ══════════════════════════════════════════════════════════════════════════════
# MODEL-CALIBRATED PREDICTION-MARKET STRATEGY PRIORS (HEURISTIC PARAMETER TUPLES)
# Note: All numerical fields below are model-calibrated heuristic priors for portfolio
# sizing optimization rather than directly measured exchange guarantees.
# ══════════════════════════════════════════════════════════════════════════════

CALIBRATED_2026_STRATEGIES: Tuple[StrategySpec, ...] = (
    StrategySpec(
        strategy_id="S1_PARTIAL_COUNTERS",
        name="Partially-Observed Counters (KXTSA, KXRT, XTracker, ASOS DSM)",
        category="ALT_COUNTERS",
        raw_edge_prob=0.068,           # Model-calibrated prior edge on partial-observation counters
        model_std_error=0.025,
        half_life_sec=900.0,           # Heuristic 15-min adjustment window on public telemetry
        rep_price_prob=0.38,
        eff_fee_coeff=0.015,           # Blended maker/taker fee prior across Kalshi & Poly 1% cat fee
        kyle_lambda_per_usd=2.2e-5,    # Heuristic shallow-book Kyle slope (~$1.5k-$3k depth)
        annual_breadth=420.0,
        intra_corr=0.08,
        lockup_days=1.8,               # Rapid 1-3 day turnover prior
        eng_hours_cost=110.0,
    ),
    StrategySpec(
        strategy_id="S2_NCAAB_PORTAL_MAKER",
        name="Nov-Jan NCAAB Transfer-Portal & Late-Game S-Curve Maker",
        category="SPORTS_NCAAB",
        raw_edge_prob=0.048,           # Model-calibrated prior edge on early-season NCAAB lines
        model_std_error=0.032,
        half_life_sec=7_200.0,         # Multi-hour pre-game / multi-minute late-game persistence prior
        rep_price_prob=0.46,
        eff_fee_coeff=0.002,           # Post-only 0% Poly maker / low Kalshi maker fee prior
        kyle_lambda_per_usd=1.1e-5,    # Heuristic resting depth prior on mid-major slates
        annual_breadth=550.0,
        intra_corr=0.05,
        lockup_days=0.40,              # Sub-10-hour game-day lockup
        eng_hours_cost=95.0,
    ),
    StrategySpec(
        strategy_id="S3_EARNINGS_NO_MAKER",
        name="Corporate Earnings & FOMC Mention T-24h NO-Maker + MixMCP",
        category="MENTIONS_CORP",
        raw_edge_prob=0.078,           # Calibrated prior (+8.7% / 6.70 Sharpe in Kalshi-Analysis repo; MixMCP arXiv:2602.21229)
        model_std_error=0.035,
        half_life_sec=28_800.0,        # Heuristic 8-hour pre-call salience decay window
        rep_price_prob=0.58,           # Buying NO around 58c (fading retail YES salience)
        eff_fee_coeff=0.004,           # Passive maker fill prior
        kyle_lambda_per_usd=3.5e-5,    # Shallow mention-book Kyle slope prior
        annual_breadth=380.0,
        intra_corr=0.18,               # Multiple words on same earnings call share topic corr
        lockup_days=1.0,
        eng_hours_cost=75.0,
    ),
    StrategySpec(
        strategy_id="S4_SIP_AUDIO_SNIPER",
        name="Direct Chorus/Q4 SIP -> Deepgram Nova-3 Live Mention Sniper",
        category="MENTIONS_AUDIO",
        raw_edge_prob=0.140,           # Heuristic edge prior on live SIP audio lead over HLS streams
        model_std_error=0.040,         # Homophone / morphological rejection residual risk
        half_life_sec=14.0,            # Heuristic half-life vs slower broadcast feeds
        rep_price_prob=0.72,
        eff_fee_coeff=0.045,           # Aggressive IOC taker fee prior
        kyle_lambda_per_usd=6.0e-5,    # Thin resting ask stack per word
        annual_breadth=190.0,
        intra_corr=0.10,
        lockup_days=0.15,              # Settles within hours of call conclusion
        eng_hours_cost=90.0,
        custom_latency_sec=0.65,       # Heuristic transport latency: SIP + ASR + CLOB IOC
    ),
    StrategySpec(
        strategy_id="S5_LIFECYCLE_IPO_SUBSIDY",
        name="Virgin-Book Lifecycle IPO & 4h-Pool Logit Subsidy Maker",
        category="MM_SUBSIDY",
        raw_edge_prob=0.022,           # Model-calibrated spread merge + Q-score reward prior
        model_std_error=0.020,
        half_life_sec=8.0,             # Heuristic lifecycle quote window
        rep_price_prob=0.50,
        eff_fee_coeff=-0.006,          # Negative net fee = liquidity reward tailwind > AS prior
        kyle_lambda_per_usd=4.5e-6,    # Scalable across 4h crypto & sports pools
        annual_breadth=900.0,
        intra_corr=0.12,
        lockup_days=0.50,
        eng_hours_cost=105.0,
    ),
    StrategySpec(
        strategy_id="S6_NEGRISK_COMBINATORIAL",
        name="NegRisk Multi-Outcome NO-Bundle Conversion & Subset Arb",
        category="ARB_COMBINATORIAL",
        raw_edge_prob=0.021,           # Model-calibrated prior; Saguillo et al. (arXiv:2508.03474) NegRisk mechanism
        model_std_error=0.005,         # Near-deterministic when `Other` bucket verified
        half_life_sec=16.0,            # Heuristic combinatorial window half-life
        rep_price_prob=0.72,
        eff_fee_coeff=0.020,
        kyle_lambda_per_usd=3.8e-6,    # Medium capacity across NegRisk groups
        annual_breadth=320.0,
        intra_corr=0.05,
        lockup_days=2.0,               # Fast `convertPositions` collateral release
        eng_hours_cost=115.0,
    ),
    StrategySpec(
        strategy_id="S7_FUTURES_OPTIONS_BASIS",
        name="CME ZQ / Cboe SPXW / Deribit Skew-Adjusted Basis Maker",
        category="CROSS_ASSET_BASIS",
        raw_edge_prob=0.011,           # Tight institutional bps basis prior on FOMC/INX surfaces
        model_std_error=0.008,
        half_life_sec=6.0,             # Heuristic cross-market repricing half-life
        rep_price_prob=0.50,
        eff_fee_coeff=0.008,           # Kalshi Maker + CME/Deribit hedge fee prior
        kyle_lambda_per_usd=2.5e-7,    # Highest dollar capacity across BTC/ETH/INX/FOMC surfaces
        annual_breadth=1_400.0,
        intra_corr=0.15,
        lockup_days=3.5,               # Dual-venue collateral + futures variation margin buffer
        eng_hours_cost=150.0,
    ),
    StrategySpec(
        strategy_id="S8_WASH_FILTERED_WHALES",
        name="Polygon V2 Wash-Filtered Whale 1h-24h GTD Continuation",
        category="SMART_MONEY_FLOW",
        raw_edge_prob=0.014,           # Model-calibrated filtered wallet continuation prior
        model_std_error=0.028,
        half_life_sec=3_600.0,         # Targets 1h-24h slow drift via 0%-fee GTD passive orders
        rep_price_prob=0.52,
        eff_fee_coeff=0.000,           # Passive GTD limit execution
        kyle_lambda_per_usd=5.0e-6,
        annual_breadth=300.0,
        intra_corr=0.20,
        lockup_days=6.5,               # Longer multi-day political/geopolitical hold time
        eng_hours_cost=95.0,
        custom_latency_sec=6.0,        # Polygon block finality
    ),
    StrategySpec(
        strategy_id="S9_MAINLINE_NBA_TAKER_ARB",
        name="Mainline NBA/NFL Cross-Venue Taker Arbitrage (Crowded Trap)",
        category="HFT_TRAP",
        raw_edge_prob=0.026,           # Heuristic gross dislocation before latency & taker fees
        model_std_error=0.002,
        half_life_sec=0.059,           # Model-calibrated sub-100ms HFT race half-life prior
        rep_price_prob=0.50,
        eff_fee_coeff=0.090,           # Combined two-leg Kalshi (7%) + Poly US (2.09%) taker fee
        kyle_lambda_per_usd=1.2e-5,
        annual_breadth=1_500.0,
        intra_corr=0.02,
        lockup_days=0.25,
        eng_hours_cost=120.0,
    ),
    StrategySpec(
        strategy_id="S10_MACRO_BLS_WIRE_TAKER",
        name="Scheduled BLS CPI / NFP Macro Wire Sniping (HFT Kill Zone)",
        category="HFT_TRAP",
        raw_edge_prob=0.150,           # Heuristic macro jump magnitude prior at 8:30:00 AM ET
        model_std_error=0.010,
        half_life_sec=0.045,           # Model-calibrated <50ms co-located HFT race half-life prior
        rep_price_prob=0.50,
        eff_fee_coeff=0.070,
        kyle_lambda_per_usd=4.0e-6,
        annual_breadth=36.0,
        intra_corr=0.30,
        lockup_days=0.50,
        eng_hours_cost=140.0,
    ),
    StrategySpec(
        strategy_id="S11_CRYPTO_15M_MAKER_TWAP",
        name="15m Crypto Maker + 60s BRTI/Chainlink TWAP Lock-In",
        category="CRYPTO_15M",
        raw_edge_prob=0.032,           # Model-calibrated edge prior (Kim & Hansen arXiv:2607.09426; Sakuma arXiv:2603.07600)
        model_std_error=0.022,
        half_life_sec=25.0,            # Heuristic final-minute TWAP lock-in & maker skew window
        rep_price_prob=0.52,
        eff_fee_coeff=0.004,           # Passive maker fee net of Polymarket 15m rebate / Kalshi maker
        kyle_lambda_per_usd=1.8e-5,    # Niche 15m depth ceiling (~$1.7k Kyle cap)
        annual_breadth=320.0,
        intra_corr=0.10,
        lockup_days=0.05,              # 15-minute settlement velocity
        eng_hours_cost=95.0,
    ),
    StrategySpec(
        strategy_id="S12_PARLAY_COMBO_NEGRISK",
        name="Correlated Parlay/Combo RFQ Maker & Copula Pricer",
        category="ARB_COMBO",
        raw_edge_prob=0.028,           # Model-calibrated correlation mispricing prior (Moshrefi arXiv:2607.14430; Dai et al. arXiv:2606.31675)
        model_std_error=0.020,
        half_life_sec=60.0,            # Heuristic RFQ combo quote persistence window
        rep_price_prob=0.32,
        eff_fee_coeff=0.012,           # Kalshi Combo 50% maker fee (0.035) net of CLIFF rebate
        kyle_lambda_per_usd=8.0e-6,    # Thin combo RFQ depth (~$3.1k Kyle cap)
        annual_breadth=260.0,
        intra_corr=0.12,
        lockup_days=1.0,
        eng_hours_cost=115.0,
    ),
)

# Opt-in extended P1-14..P1-24 zero-fee alt-data & rounding-cliff specs (`Pod6AltDataAndCliffMaker`)
EXTENDED_ALTDATA_2026_STRATEGIES: Tuple[StrategySpec, ...] = (
    StrategySpec(
        strategy_id="S13_KALSHI_ZERO_FEE_ALTDATA_ORACLES",
        name="Zero-Fee Kalshi Alt-Data Suite: PMMS / AAA Gas / EIA / CDC / NHC / DTS (P1-18..24)",
        category="ALTDATA_ZERO_FEE",
        raw_edge_prob=0.055,
        model_std_error=0.020,
        half_life_sec=3_600.0,
        rep_price_prob=0.40,
        eff_fee_coeff=0.0,             # M = 0 zero-maker-fee Kalshi series
        kyle_lambda_per_usd=3.0e-5,
        annual_breadth=220.0,
        intra_corr=0.08,
        lockup_days=1.5,
        eng_hours_cost=55.0,
    ),
    StrategySpec(
        strategy_id="S14_CPI_ROUNDING_CLIFF_MAKER",
        name="KXCPI / KXPCE 0.05% BLS Half-Up Rounding Cliff Maker (P1-14)",
        category="MACRO",
        raw_edge_prob=0.048,
        model_std_error=0.022,
        half_life_sec=1_800.0,
        rep_price_prob=0.36,
        eff_fee_coeff=0.0175,
        kyle_lambda_per_usd=2.5e-5,
        annual_breadth=48.0,
        intra_corr=0.25,
        lockup_days=1.0,
        eng_hours_cost=35.0,
    ),
    StrategySpec(
        strategy_id="S15_SENATE_SCOTUS_CLOCK_MAKER",
        name="Senate Rule XXII 30h Cloture & SCOTUS Opinion Clock Maker (P1-17)",
        category="CIVIC_PROCEDURAL",
        raw_edge_prob=0.052,
        model_std_error=0.018,
        half_life_sec=7_200.0,
        rep_price_prob=0.28,
        eff_fee_coeff=0.0,
        kyle_lambda_per_usd=3.5e-5,
        annual_breadth=65.0,
        intra_corr=0.12,
        lockup_days=2.0,
        eng_hours_cost=30.0,
    ),
)


class EpistemicMicrostructureAllocator:
    """
    Solves the unified Epistemic-Microstructure Opportunity Functional across candidate
    `(Category, Strategy)` specifications.
    """

    @staticmethod
    def estimate_kyle_lambda_from_book(
        book: L2OrderBook,
        buy_side: OrderSide = OrderSide.YES,
        probe_usd: float = 500.0,
    ) -> Optional[float]:
        """
        Empirically measures local L2 book impact slope `lambda = d(VWAP_prob) / d(USD)`
        directly from a live `L2OrderBook` instance!

        Bridges abstract microstructure theory directly to `edge_finder/orderbook.py`:
          Walks 1 contract (`touch_cents`) vs. `N = probe_usd / (touch_cents / 100)` contracts
          (`vwap_cents`), returning `2 * (vwap_prob - touch_prob) / probe_usd` (since VWAP
          integrates `0.5 * lambda * u`, the marginal book slope is `2 * (VWAP - P_0) / u`).
        """
        touch = book.walk_vwap(buy_side, 1)
        if touch is None or touch.vwap_cents <= 0.0:
            return None
        probe_contracts = max(2, int(round(probe_usd / (touch.vwap_cents / 100.0))))
        deep = book.walk_vwap(buy_side, probe_contracts)
        if deep is None:
            # Book exhausted before `probe_usd` -> assign steep illiquidity penalty slope
            return 1.0e-3
        actual_usd = deep.filled_contracts * (deep.vwap_cents / 100.0)
        if actual_usd <= 1e-6:
            return None
        d_prob = max(0.0, (deep.vwap_cents - touch.vwap_cents) / 100.0)
        # Enforce a tiny minimum tick-granularity slope `1e-7` when top level absorbs whole probe
        return max(1.0e-7, (2.0 * d_prob) / actual_usd)

    @staticmethod
    def _validate_spec(spec: StrategySpec) -> None:
        vals = (
            float(spec.raw_edge_prob),
            float(spec.model_std_error),
            float(spec.half_life_sec),
            float(spec.rep_price_prob),
            float(spec.eff_fee_coeff),
            float(spec.kyle_lambda_per_usd),
            float(spec.annual_breadth),
            float(spec.intra_corr),
            float(spec.lockup_days),
            float(spec.eng_hours_cost),
        )
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"StrategySpec {spec.strategy_id!r} contains non-finite parameters")
        if spec.custom_latency_sec is not None:
            cl = float(spec.custom_latency_sec)
            if not math.isfinite(cl) or cl < 0.0:
                raise ValueError(
                    f"StrategySpec {spec.strategy_id!r} custom_latency_sec must be finite and >= 0"
                )
        if not (0.0 < float(spec.rep_price_prob) < 1.0):
            raise ValueError(f"StrategySpec {spec.strategy_id!r} rep_price_prob must lie in (0, 1)")
        if float(spec.annual_breadth) <= 0.0 or float(spec.half_life_sec) <= 0.0:
            raise ValueError(f"StrategySpec {spec.strategy_id!r} requires annual_breadth > 0 and half_life_sec > 0")

    @staticmethod
    def surviving_net_edge_prob(spec: StrategySpec, latency_sec: float = 0.35) -> float:
        """
        Computes surviving first-contract net probability edge at reaction latency `l`:
            delta_s(l) = Delta_p0 * 2^(-l / tau_s) - c_fee * P_s * (1 - P_s)
        """
        EpistemicMicrostructureAllocator._validate_spec(spec)
        if not math.isfinite(float(latency_sec)):
            raise ValueError("latency_sec must be finite")
        if not spec.regulatory_active:
            return -1.0
        ell = spec.custom_latency_sec if spec.custom_latency_sec is not None else latency_sec
        decay = 2.0 ** (-max(0.0, ell) / max(1e-6, spec.half_life_sec))
        fee_drag = spec.eff_fee_coeff * spec.rep_price_prob * (1.0 - spec.rep_price_prob)
        return spec.raw_edge_prob * decay - fee_drag

    @staticmethod
    def hft_annual_profit_ceiling_usd(spec: StrategySpec) -> float:
        """
        Grossman-Stiglitz (1980) / Kyle (1985) Institutional Annual Profit Ceiling:
          Evaluates maximum annual profit an infinite-bankroll, near-zero-latency (`5ms`) HFT
          pod could extract before order-book depth `lambda_s` self-cannibalizes the edge.
        """
        EpistemicMicrostructureAllocator._validate_spec(spec)
        if not spec.regulatory_active:
            return 0.0
        hft_edge = spec.raw_edge_prob * (2.0 ** (-0.005 / max(1e-6, spec.half_life_sec))) - (
            min(0.02, max(0.0, spec.eff_fee_coeff)) * spec.rep_price_prob * (1.0 - spec.rep_price_prob)
        )
        if hft_edge <= 0.0:
            return 0.0
        per_event_max = (hft_edge * hft_edge) / (
            2.0 * spec.rep_price_prob * max(1e-9, spec.kyle_lambda_per_usd)
        )
        return spec.annual_breadth * per_event_max

    @classmethod
    def _optimal_clip_given_shadow_rate(
        cls,
        spec: StrategySpec,
        constraints: TeamConstraints,
        shadow_mu_annual: float,
    ) -> Tuple[float, float, float]:
        """
        Returns `(u_star_usd, expected_annual_profit_usd, annual_risk_adj_dollar_obj)`
        under Lagrangian shadow cost of locked collateral `shadow_mu_annual` (`$/$-year`).
        """
        cls._validate_spec(spec)
        if (
            not math.isfinite(float(constraints.bankroll_usd))
            or float(constraints.bankroll_usd) <= 0.0
            or not math.isfinite(float(constraints.kelly_fraction_kappa))
            or float(constraints.kelly_fraction_kappa) <= 0.0
            or not math.isfinite(float(shadow_mu_annual))
        ):
            raise ValueError("TeamConstraints bankroll_usd and kelly_fraction_kappa must be finite and > 0")
        ell = (
            spec.custom_latency_sec
            if spec.custom_latency_sec is not None
            else constraints.default_latency_sec
        )
        delta = cls.surviving_net_edge_prob(spec, ell)
        if delta <= 0.0:
            return 0.0, 0.0, 0.0

        p_s = spec.rep_price_prob
        p_true = max(0.01, min(0.99, p_s + delta))
        nu_sq = (p_true * (1.0 - p_true) + spec.model_std_error ** 2) / (p_s * p_s)

        # Effective independent annual breadth penalized for concurrent intra-slate correlation
        conc_slots = max(1.0, (spec.annual_breadth * spec.lockup_days) / 365.0)
        b_eff = spec.annual_breadth / (1.0 + (conc_slots - 1.0) * max(0.0, spec.intra_corr))

        # Collateral lockup penalty per trade: holding $1 for `T_lock / 365` years costs `mu_W * T_lock / 365`
        # Note `b_eff * u * (...)` vs `conc_slots * u` in the constraint: per `b_eff`-weighted trade,
        # the Lagrangian multiplier shifts numerator by `p_s * (conc_slots / b_eff) * shadow_mu_annual`.
        lock_penalty = p_s * (conc_slots / b_eff) * shadow_mu_annual
        numer = delta - lock_penalty
        if numer <= 0.0:
            return 0.0, 0.0, 0.0

        denom = spec.kyle_lambda_per_usd + (p_s * nu_sq) / (
            constraints.kelly_fraction_kappa * constraints.bankroll_usd
        )
        u_star = numer / denom
        # Cap per-event risk (`0.25` theoretical ceiling or `0.02` via `TeamConstraints.live_conservative`)
        u_star = min(u_star, constraints.single_event_cap_frac * constraints.bankroll_usd)

        exp_profit_per_trade = ((delta - 0.5 * spec.kyle_lambda_per_usd * u_star) / p_s) * u_star
        risk_penalty_per_trade = (
            (nu_sq * u_star * u_star)
            / (2.0 * constraints.kelly_fraction_kappa * constraints.bankroll_usd)
        )
        ann_profit = b_eff * exp_profit_per_trade
        ann_risk_adj_obj = b_eff * (exp_profit_per_trade - risk_penalty_per_trade)
        return u_star, ann_profit, ann_risk_adj_obj

    @classmethod
    def _solve_subset_convex_allocation(
        cls,
        active_specs: Sequence[StrategySpec],
        constraints: TeamConstraints,
    ) -> Tuple[float, Dict[str, Tuple[float, float, float]]]:
        """
        Solves the exact KKT collateral-lockup water-filling dual over `shadow_mu_annual >= 0`:
            sum_{s in active} conc_slots_s * u_s^*(mu_W) <= W
        with complementary slackness `mu_W * (TotalLocked - W) == 0`.
        """
        def _total_locked(mu: float) -> Tuple[float, Dict[str, Tuple[float, float, float]]]:
            tot = 0.0
            per_s: Dict[str, Tuple[float, float, float]] = {}
            for sp in active_specs:
                u, prof, obj = cls._optimal_clip_given_shadow_rate(sp, constraints, mu)
                conc = max(1.0, (sp.annual_breadth * sp.lockup_days) / 365.0)
                tot += conc * u
                per_s[sp.strategy_id] = (u, prof, obj)
            return tot, per_s

        mu_floor = max(0.0, float(constraints.opportunity_cost_floor_annual))
        locked_floor, map_floor = _total_locked(mu_floor)
        if locked_floor <= constraints.bankroll_usd + 1e-6:
            return mu_floor, map_floor

        # Bisection on annual shadow collateral hurdle `mu_W` (`mu_floor` to `>=50.0` = 5,000%/yr opportunity cost)
        lo, hi = mu_floor, max(50.0, mu_floor * 2.0 + 1.0)
        while _total_locked(hi)[0] > constraints.bankroll_usd:
            hi *= 2.0

        best_map = map_floor
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            l_mid, m_mid = _total_locked(mid)
            best_map = m_mid
            if abs(l_mid - constraints.bankroll_usd) < 1e-3:
                lo = hi = mid
                break
            if l_mid > constraints.bankroll_usd:
                lo = mid
            else:
                hi = mid

        return 0.5 * (lo + hi), best_map

    @classmethod
    def optimize_portfolio(
        cls,
        constraints: TeamConstraints,
        candidates: Sequence[StrategySpec] = CALIBRATED_2026_STRATEGIES,
        *,
        include_extended_altdata: bool = False,
    ) -> PortfolioAllocationResult:
        """
        Jointly optimizes:
          1. **Outer 0-1 Engineering-Budget Selection (`sum z_s h_s <= H_team`)** over all viable
             positive-edge strategies, and
          2. **Inner Exact KKT Convex Bankroll & Collateral-Velocity Allocation (`u_s^*`)**.
        """
        if include_extended_altdata:
            seen_ids = {s.strategy_id for s in candidates}
            eff_candidates: List[StrategySpec] = list(candidates) + [
                s for s in EXTENDED_ALTDATA_2026_STRATEGIES if s.strategy_id not in seen_ids
            ]
        else:
            eff_candidates = list(candidates)

        viable: List[StrategySpec] = []
        for sp in eff_candidates:
            ell = (
                sp.custom_latency_sec
                if sp.custom_latency_sec is not None
                else constraints.default_latency_sec
            )
            if cls.surviving_net_edge_prob(sp, ell) > 0.0 and sp.eng_hours_cost <= constraints.eng_hours_budget:
                viable.append(sp)

        best_obj = -1.0
        best_subset_ids: Set[str] = set()
        best_mu = 0.0
        best_alloc_map: Dict[str, Tuple[float, float, float]] = {}

        mu_floor = max(0.0, float(constraints.opportunity_cost_floor_annual))

        # Exact combinatorial subset search when `len(viable) <= 14` (2^8 = 256 evaluations -> <3ms!)
        if len(viable) <= 14:
            for r in range(0, len(viable) + 1):
                for combo in itertools.combinations(viable, r):
                    hrs = sum(x.eng_hours_cost for x in combo)
                    if hrs > constraints.eng_hours_budget:
                        continue
                    mu, amap = cls._solve_subset_convex_allocation(combo, constraints)
                    locked_cap = sum(
                        max(1.0, (x.annual_breadth * x.lockup_days) / 365.0)
                        * amap.get(x.strategy_id, (0.0, 0.0, 0.0))[0]
                        for x in combo
                    )
                    total_obj = sum(v[2] for v in amap.values()) - mu_floor * locked_cap
                    if total_obj > best_obj:
                        best_obj = total_obj
                        best_subset_ids = {x.strategy_id for x in combo}
                        best_mu = mu
                        best_alloc_map = amap
        else:
            # Greedy marginal-obj-per-engineering-hour fallback for massive candidate catalogs
            chosen: List[StrategySpec] = []
            rem_h = constraints.eng_hours_budget

            def _net_marginal_score(s: StrategySpec) -> float:
                u_s, _p_s, obj_s = cls._optimal_clip_given_shadow_rate(s, constraints, mu_floor)
                conc_s = max(1.0, (s.annual_breadth * s.lockup_days) / 365.0)
                return (obj_s - mu_floor * conc_s * u_s) / max(1.0, s.eng_hours_cost)

            ranked = sorted(viable, key=_net_marginal_score, reverse=True)
            for sp in ranked:
                if sp.eng_hours_cost <= rem_h:
                    chosen.append(sp)
                    rem_h -= sp.eng_hours_cost
            best_mu, best_alloc_map = cls._solve_subset_convex_allocation(chosen, constraints)
            best_subset_ids = {x.strategy_id for x in chosen}
            locked_chosen = sum(
                max(1.0, (x.annual_breadth * x.lockup_days) / 365.0)
                * best_alloc_map.get(x.strategy_id, (0.0, 0.0, 0.0))[0]
                for x in chosen
            )
            best_obj = sum(v[2] for v in best_alloc_map.values()) - mu_floor * locked_chosen

        evals: List[StrategyEvaluation] = []
        tot_locked = 0.0
        tot_profit = 0.0
        tot_hours = 0.0

        for sp in eff_candidates:
            ell = (
                sp.custom_latency_sec
                if sp.custom_latency_sec is not None
                else constraints.default_latency_sec
            )
            delta = cls.surviving_net_edge_prob(sp, ell)
            conc = max(1.0, (sp.annual_breadth * sp.lockup_days) / 365.0)
            b_eff = sp.annual_breadth / (1.0 + (conc - 1.0) * max(0.0, sp.intra_corr))
            kyle_cap = max(0.0, delta / max(1e-9, sp.kyle_lambda_per_usd))
            hft_ceil = cls.hft_annual_profit_ceiling_usd(sp)
            goldilocks = (delta > 0.005) and (hft_ceil < constraints.hft_fixed_overhead_usd)

            is_sel = sp.strategy_id in best_subset_ids
            u_star, ann_prof, ann_obj = best_alloc_map.get(sp.strategy_id, (0.0, 0.0, 0.0))
            if not is_sel or u_star <= 1e-4:
                is_sel = False
                u_star, ann_prof, ann_obj = 0.0, 0.0, 0.0

            locked = conc * u_star
            tot_locked += locked
            tot_profit += ann_prof
            if is_sel:
                tot_hours += sp.eng_hours_cost

            if not sp.regulatory_active:
                reason = "REJECTED: Halted under regulatory stay"
            elif delta <= 0.0:
                reason = (
                    f"DEAD ZONE: Latency ({ell*1000:.0f}ms vs {sp.half_life_sec*1000:.0f}ms half-life) "
                    f"& fees leaves {delta*100:+.2f}c/share"
                )
            elif is_sel:
                reason = (
                    "ACTIVE (Goldilocks Uncrowded Basin)"
                    if goldilocks
                    else "ACTIVE (Scalable Institutional Overflow)"
                )
            else:
                reason = "DEFERRED: Dominated on risk-adjusted CAGR per engineering hour / collateral day"

            evals.append(
                StrategyEvaluation(
                    spec=sp,
                    selected=is_sel,
                    effective_latency_sec=ell,
                    surviving_edge_prob=round(delta, 6),
                    effective_breadth=round(b_eff, 2),
                    concurrent_slots=round(conc, 2),
                    kyle_max_clip_usd=round(kyle_cap, 2),
                    hft_profit_ceiling_usd=round(hft_ceil, 2),
                    in_goldilocks_basin=goldilocks,
                    optimal_clip_usd=round(u_star, 2),
                    locked_capital_usd=round(locked, 2),
                    capital_share_pct=round((locked / constraints.bankroll_usd) * 100.0, 2),
                    expected_annual_profit_usd=round(ann_prof, 2),
                    risk_adj_annual_growth_pct=round((ann_obj / constraints.bankroll_usd) * 100.0, 2),
                    status_reason=reason,
                )
            )

        # Sort active allocations first by risk-adjusted growth contribution, then rejected items
        evals.sort(key=lambda e: (e.selected, e.risk_adj_annual_growth_pct, e.surviving_edge_prob), reverse=True)

        return PortfolioAllocationResult(
            constraints=constraints,
            shadow_collateral_rate_annual=round(best_mu, 4),
            total_eng_hours_used=round(tot_hours, 1),
            total_locked_capital_usd=round(tot_locked, 2),
            expected_annual_profit_usd=round(tot_profit, 2),
            expected_risk_adj_cagr_pct=round((max(0.0, best_obj) / constraints.bankroll_usd) * 100.0, 2),
            evaluations=tuple(evals),
        )
