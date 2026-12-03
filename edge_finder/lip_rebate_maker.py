# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // KALSHI LIP 1/5TH SHIELD & REBATE MAKER    ·░▒▓ ║
# ║ ──── Rule 3.13(f) LIP Queue Shield · CLIFF/Poly Rebates · DMM Card  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Kalshi Liquidity Incentive Program (`LIP`) `1/5th Target Size` Queue-Shielded Maker,
Dual-Bid Complete-Set Rebate Harvester (`CLIFF` & Polymarket Taker-Fee Pool), and
60-Day Designated Market Maker (`DMM`) Agreement Scorecard.

CORE MICROSTRUCTURE INSIGHT
---------------------------
1. **Kalshi `LIP` `1/5th Target Size` Queue Shielding (Rule 3.13(f))**:
   Kalshi takes 1 random order-book snapshot per second on `LIP`-eligible markets.
   Crucially, Kalshi does NOT anchor its `Reference Price` at the Level-1 Best Bid/Ask.
   Instead, Kalshi walks down the resting ladder until cumulative size reaches
   `1/5th` (`20%`) of the market's `Target Size` (`100..20,000` contracts).
     * Example: `Target Size = 1,000` (`1/5th = 200`). Bids are `60 @ 54c`, `70 @ 53c`,
       `110 @ 51c`. Cumulative depth reaches `200` at **`51c`**, NOT `54c`!
     * Parking our passive `post_only` quote at `51c` earns **`100%` (`d = 0` distance
       discount) of the `LIP` Reference-Price weight** while sitting behind `130`
       contracts (`60 + 70`) of higher-priced cannon-fodder quotes that absorb small
       informed sweeps first!

2. **Complete-Set Rebate Harvesting (`Master Maker Equation`)**:
   Posting `BUY YES @ bid_yes` + `BUY NO @ bid_no` (`bid_yes + bid_no < 100c`) locks
   `$1.00` (`100c`) clearinghouse collateral merge value whenever two impatient retail
   takers hit opposite sides, governed by:
       Net Maker Edge = Spread/2 - Maker_Fee + Taker_Fee_Rebate + LIP_Credit - Adverse_Selection
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import tempfile
from typing import Any, Deque, Dict, List, Optional, Tuple

from .bus import BookTopology, MarketEvent, UnifiedEventBus
from .maker_sim import BrokerPort, SimulatedBroker
from .models import (
    BookSide,
    FeeEngine,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TelemetryEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
)
from .orderbook import CrossVenueBookPair, EventSlateState, L2OrderBook, SingleMarketState
from .risk_guardian import RiskGuardian, RiskLimits
from .storage import LedgerStore, PortfolioLedger


class MakerRebateRegime(str, Enum):
    """Fee-waiver and taker-fee rebate regimes across Kalshi and Polymarket."""
    KALSHI_STANDARD_ZERO_FEE = "KALSHI_STANDARD_ZERO_FEE"       # M=0 standard series ($0 maker fee + LIP)
    KALSHI_CLIFF_COMBO_LEG = "KALSHI_CLIFF_COMBO_LEG"           # Component leg earning ~25% CLIFF combo-fee share
    KALSHI_DMM_WAIVED = "KALSHI_DMM_WAIVED"                     # Formal Kalshi Market Maker Agreement (100% fee waiver)
    POLYMARKET_TAKER_REBATE_POOL = "POLYMARKET_TAKER_REBATE_POOL"  # $0 maker fee + daily USDC cut of taker fees


@dataclass(frozen=True)
class LipProgramParams:
    """Kalshi Rule 3.13(f) Liquidity Incentive Program (`LIP`) parameters for a market."""
    target_size_contracts: float = 1_000.0     # Configured by Kalshi in (100, 20_000)
    discount_factor: float = 0.80              # Distance penalty delta in (0.0, 1.0]; score *= delta^(dist_cents)
    daily_pool_usd: float = 150.0              # Daily reward pool allocated to this market
    cliff_taker_rebate_share: float = 0.25     # Share of retail combo taker fees rebated to leg makers
    poly_taker_rebate_share: float = 0.20      # Share of Polymarket taker fees rebated daily to makers

    def __post_init__(self) -> None:
        if self.target_size_contracts <= 0.0 or not math.isfinite(self.target_size_contracts):
            raise ValueError(f"target_size_contracts must be > 0, got {self.target_size_contracts}")
        if not (0.0 < self.discount_factor <= 1.0) or not math.isfinite(self.discount_factor):
            raise ValueError(f"discount_factor must be in (0, 1], got {self.discount_factor}")
        if self.daily_pool_usd < 0.0 or not math.isfinite(self.daily_pool_usd):
            raise ValueError(f"daily_pool_usd must be >= 0, got {self.daily_pool_usd}")

    @property
    def ref_depth_threshold_contracts(self) -> float:
        """Exact `1/5th` (`20%`) cumulative contract threshold defining Kalshi's Reference Price."""
        return round(0.20 * self.target_size_contracts, 4)


@dataclass(frozen=True)
class LipBookEvaluation:
    """Exact Level-2 evaluation of Kalshi `LIP` `1/5th` Reference Prices and queue shields."""
    pair_id: str
    target_size_contracts: float
    ref_depth_threshold_contracts: float
    best_yes_bid_cents: Optional[float]
    best_yes_ask_cents: Optional[float]
    ref_yes_bid_cents: float
    ref_yes_ask_cents: float
    ref_no_bid_cents: float
    queue_shield_contracts_yes_bid: float      # Contracts strictly better than ref_yes_bid absorbing flow first
    queue_shield_contracts_no_bid: float       # Contracts strictly better than ref_no_bid absorbing flow first
    total_visible_yes_bid_depth: float
    total_visible_no_bid_depth: float
    bid_depth_shortfall: bool                  # True when visible side depth < 1/5th target_size
    ask_depth_shortfall: bool
    est_lip_credit_per_hour_usd: float
    est_lip_share_pct: float


@dataclass(frozen=True)
class CompleteSetQuotePlan:
    """
    Two-sided passive `post_only` quote plan (`BUY YES @ bid_yes` + `BUY NO @ bid_no`)
    combining Logit inventory skew, `LIP` `1/5th` queue shielding, and fee rebates.
    """
    pair_id: str
    regime: MakerRebateRegime
    fair_yes_prob: float
    net_yes_inventory: int
    bid_yes_cents: float
    bid_no_cents: float                        # Equivalent to resting YES Ask @ (100 - bid_no_cents)
    implied_yes_ask_cents: float
    complete_set_cost_cents: float             # bid_yes + bid_no (< 100c => positive locked spread)
    gross_locked_spread_cents: float           # 100 - (bid_yes + bid_no)
    maker_fee_roundtrip_cents: float
    taker_fee_rebate_roundtrip_cents: float
    lip_stipend_equiv_cents: float
    expected_adverse_selection_cents: float
    net_roundtrip_edge_cents: float            # Gross spread - maker fees + rebates + LIP - 2*AS
    net_single_leg_edge_cents: float           # Per-leg expected profit in cents/contract
    lip_yes_distance_cents: float
    lip_no_distance_cents: float
    lip_yes_weight: float
    lip_no_weight: float
    should_quote_yes: bool
    should_quote_no: bool
    rationale: str


@dataclass(frozen=True)
class MarketMakerApplicationScorecard:
    """
    30/60-Day Operational Scorecard formatted for applying to Kalshi's formal
    Designated Market Maker (`DMM`) Agreement (100% fee waivers + LP auctions).
    """
    total_book_snapshots: int
    two_sided_quoting_snapshots: int
    two_sided_uptime_pct: float
    median_quoted_spread_cents: float
    total_orders_submitted: int
    total_maker_fills: int
    total_contracts_filled: int
    total_cancels: int
    cancel_to_fill_ratio: float
    self_trade_prevention_incidents: int
    vpin_toxic_pulls: int
    queue_shielded_quote_pct: float
    mean_markout_10s_cents: float
    mean_markout_5m_cents: float
    est_cumulative_lip_usd: float
    est_cumulative_rebates_usd: float
    net_realized_plus_mtm_pnl_usd: float
    dmm_application_ready: bool
    readiness_notes: str


def _clamp_cent_grid(
    price_cents: float,
    low: float = 1.0,
    high: float = 99.0,
    tick_deci_cent: bool = False,
) -> float:
    """Snaps a quote onto Kalshi's integer `1c..99c` or `tapered_deci_cent` `0.1c..99.9c` grid."""
    if not math.isfinite(price_cents):
        return 50.0
    if tick_deci_cent:
        clamped = max(max(0.1, float(low)), min(min(99.9, float(high)), float(price_cents)))
        if clamped <= 10.0 or clamped >= 90.0:
            return math.floor(clamped * 10.0 + 0.5) / 10.0
        return float(max(int(math.ceil(low)), min(int(math.floor(high)), int(math.floor(clamped + 0.5)))))
    return float(max(int(low), min(int(high), int(math.floor(max(0.0, float(price_cents)) + 0.5)))))


def floor_valid_tick(
    price_cents: float,
    tick_deci_cent: bool = False,
    low: float = 0.1,
    high: float = 99.9,
) -> float:
    """Largest valid Kalshi tick (`1c..99c` or `tapered_deci_cent`) `<= price_cents`."""
    if not math.isfinite(price_cents):
        return 50.0
    if not tick_deci_cent:
        lo_i = max(1, int(math.ceil(low - 1e-9)))
        hi_i = min(99, int(math.floor(high + 1e-9)))
        return float(max(lo_i, min(hi_i, int(math.floor(float(price_cents) + 1e-9)))))
    lo_c = max(0.1, float(low))
    hi_c = min(99.9, float(high))
    v = max(lo_c, min(hi_c, float(price_cents)))
    if v <= 10.0 + 1e-9:
        res = round(math.floor(v * 10.0 + 1e-9) / 10.0, 1)
    elif v < 90.0 - 1e-9:
        res = float(int(math.floor(v + 1e-9)))
    else:
        res = round(math.floor(v * 10.0 + 1e-9) / 10.0, 1)
    return max(lo_c, min(hi_c, res))


def ceil_valid_tick(
    price_cents: float,
    tick_deci_cent: bool = False,
    low: float = 0.1,
    high: float = 99.9,
) -> float:
    """Smallest valid Kalshi tick (`1c..99c` or `tapered_deci_cent`) `>= price_cents`."""
    if not math.isfinite(price_cents):
        return 50.0
    if not tick_deci_cent:
        lo_i = max(1, int(math.ceil(low - 1e-9)))
        hi_i = min(99, int(math.floor(high + 1e-9)))
        return float(max(lo_i, min(hi_i, int(math.ceil(float(price_cents) - 1e-9)))))
    lo_c = max(0.1, float(low))
    hi_c = min(99.9, float(high))
    v = max(lo_c, min(hi_c, float(price_cents)))
    if v <= 10.0 + 1e-9:
        res = round(math.ceil(v * 10.0 - 1e-9) / 10.0, 1)
    elif v <= 89.0 + 1e-9:
        res = float(int(math.ceil(v - 1e-9)))
    elif v <= 90.0 + 1e-9:
        res = 90.0
    else:
        res = round(math.ceil(v * 10.0 - 1e-9) / 10.0, 1)
    return max(lo_c, min(hi_c, res))


def prev_valid_tick(price_cents: float, tick_deci_cent: bool = False) -> float:
    """Strictly largest valid Kalshi tick `< price_cents` (floored at `0.1c` / `1.0c`)."""
    if not tick_deci_cent:
        return max(1.0, float(int(math.ceil(float(price_cents) - 1e-9)) - 1))
    px = float(price_cents)
    if px <= 10.0 + 1e-9:
        return max(0.1, round((math.ceil(px * 10.0 - 1e-9) - 1) / 10.0, 1))
    if px <= 11.0 + 1e-9:
        return 10.0
    if px <= 90.0 + 1e-9:
        return float(int(math.ceil(px - 1e-9)) - 1)
    return max(90.0, round((math.ceil(px * 10.0 - 1e-9) - 1) / 10.0, 1))


def next_valid_tick(price_cents: float, tick_deci_cent: bool = False) -> float:
    """Strictly smallest valid Kalshi tick `> price_cents` (capped at `99.9c` / `99.0c`)."""
    if not tick_deci_cent:
        return min(99.0, float(int(math.floor(float(price_cents) + 1e-9)) + 1))
    px = float(price_cents)
    if px < 10.0 - 1e-9:
        return min(10.0, round((math.floor(px * 10.0 + 1e-9) + 1) / 10.0, 1))
    if px < 89.0 - 1e-9:
        return float(int(math.floor(px + 1e-9)) + 1)
    if px < 90.0 - 1e-9:
        return 90.0
    return min(99.9, round((math.floor(px * 10.0 + 1e-9) + 1) / 10.0, 1))


def _logit(p: float) -> float:
    p_c = max(0.005, min(0.995, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _inv_logit(x: float) -> float:
    x_c = max(-12.0, min(12.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_c))


class LipOptimalPlacementEngine:
    """
    Pure, stateless mathematical engine computing Kalshi `LIP` `1/5th` Reference Prices,
    distance-discounted reward shares, and dual-bid complete-set rebate quotes.
    """

    @staticmethod
    def compute_lip_reference_prices(
        book: L2OrderBook,
        params: LipProgramParams,
        our_clip_contracts: int = 50,
        *,
        tick_deci_cent: bool = False,
        own_resting_yes_bid_sz: float = 0.0,
        own_resting_yes_ask_sz: float = 0.0,
        own_yes_bid_cents: Optional[float] = None,
        own_yes_ask_cents: Optional[float] = None,
    ) -> LipBookEvaluation:
        """
        Walks `book` on both sides via `FastDeciCentBook` to locate Kalshi's exact `1/5th Target Size`
        Reference Prices and measures the cannon-fodder queue shield strictly ahead of each Reference Price.
        """
        thresh = params.ref_depth_threshold_contracts
        if hasattr(book._fast_book, "evaluate_lip_reference"):
            (
                best_bid,
                best_ask,
                ref_bid,
                ref_ask,
                ref_no_bid,
                shield_bid,
                shield_ask,
                total_bid_depth,
                total_ask_depth,
                bid_shortfall,
                ask_shortfall,
                hourly_usd,
                share_pct,
            ) = book._fast_book.evaluate_lip_reference(
                params.target_size_contracts,
                params.discount_factor,
                params.daily_pool_usd / 24.0,
                tick_deci_cent,
                float(own_resting_yes_bid_sz),
                float(own_resting_yes_ask_sz),
                own_yes_bid_cents,
                own_yes_ask_cents,
                float(our_clip_contracts),
            )
            return LipBookEvaluation(
                pair_id=book.pair_id,
                target_size_contracts=params.target_size_contracts,
                ref_depth_threshold_contracts=thresh,
                best_yes_bid_cents=best_bid,
                best_yes_ask_cents=best_ask,
                ref_yes_bid_cents=ref_bid,
                ref_yes_ask_cents=ref_ask,
                ref_no_bid_cents=ref_no_bid,
                queue_shield_contracts_yes_bid=shield_bid,
                queue_shield_contracts_no_bid=shield_ask,
                total_visible_yes_bid_depth=total_bid_depth,
                total_visible_no_bid_depth=total_ask_depth,
                bid_depth_shortfall=bid_shortfall,
                ask_depth_shortfall=ask_shortfall,
                est_lip_credit_per_hour_usd=hourly_usd,
                est_lip_share_pct=share_pct,
            )

        (
            best_bid,
            best_ask,
            ref_bid,
            ref_ask,
            ref_no_bid,
            shield_bid,
            shield_ask,
            total_bid_depth,
            total_ask_depth,
            bid_shortfall,
            ask_shortfall,
        ) = book._fast_book.compute_lip_reference(
            params.target_size_contracts, tick_deci_cent
        )
        bids_desc = book.top_yes_bids(depth=10_000)
        asks_asc = book.top_yes_asks(depth=10_000)

        # 3. Estimate existing ex-self book's distance-weighted LIP score vs. our 2-sided Reference-Price clip
        own_bid_rem = max(0.0, float(own_resting_yes_bid_sz))
        own_ask_rem = max(0.0, float(own_resting_yes_ask_sz))
        bid_existing_score = 0.0
        capped_bid_rem = params.target_size_contracts
        for p_c, sz in bids_desc:
            if capped_bid_rem <= 0.0:
                break
            ex_sz = sz
            if own_bid_rem > 0.0 and own_yes_bid_cents is not None and abs(p_c - own_yes_bid_cents) <= 0.005:
                deduct = min(ex_sz, own_bid_rem)
                ex_sz -= deduct
                own_bid_rem -= deduct
            if ex_sz <= 0.0:
                continue
            eligible_sz = min(ex_sz, capped_bid_rem)
            dist = max(0.0, ref_bid - p_c)
            bid_existing_score += eligible_sz * (params.discount_factor ** dist)
            capped_bid_rem -= eligible_sz
        if own_bid_rem > 0.0 and own_yes_bid_cents is None:
            bid_existing_score = max(0.0, bid_existing_score - min(own_bid_rem, params.target_size_contracts))

        ask_existing_score = 0.0
        capped_ask_rem = params.target_size_contracts
        for p_c, sz in asks_asc:
            if capped_ask_rem <= 0.0:
                break
            ex_sz = sz
            if own_ask_rem > 0.0 and own_yes_ask_cents is not None and abs(p_c - own_yes_ask_cents) <= 0.005:
                deduct = min(ex_sz, own_ask_rem)
                ex_sz -= deduct
                own_ask_rem -= deduct
            if ex_sz <= 0.0:
                continue
            eligible_sz = min(ex_sz, capped_ask_rem)
            dist = max(0.0, p_c - ref_ask)
            ask_existing_score += eligible_sz * (params.discount_factor ** dist)
            capped_ask_rem -= eligible_sz
        if own_ask_rem > 0.0 and own_yes_ask_cents is None:
            ask_existing_score = max(0.0, ask_existing_score - min(own_ask_rem, params.target_size_contracts))

        existing_score = max(0.0, bid_existing_score + ask_existing_score)
        clip_eff = min(float(max(1, our_clip_contracts)), params.target_size_contracts)
        our_two_sided_score = 2.0 * clip_eff  # Placed at d=0 on both sides => weight 1.0 each
        denom = existing_score + our_two_sided_score
        share = (our_two_sided_score / denom) if denom > 0.0 else 0.0
        hourly_usd = (params.daily_pool_usd / 24.0) * share

        return LipBookEvaluation(
            pair_id=book.pair_id,
            target_size_contracts=params.target_size_contracts,
            ref_depth_threshold_contracts=thresh,
            best_yes_bid_cents=best_bid,
            best_yes_ask_cents=best_ask,
            ref_yes_bid_cents=round(ref_bid, 2),
            ref_yes_ask_cents=round(ref_ask, 2),
            ref_no_bid_cents=ref_no_bid,
            queue_shield_contracts_yes_bid=round(shield_bid, 2),
            queue_shield_contracts_no_bid=round(shield_ask, 2),
            total_visible_yes_bid_depth=round(total_bid_depth, 2),
            total_visible_no_bid_depth=round(total_ask_depth, 2),
            bid_depth_shortfall=bid_shortfall,
            ask_depth_shortfall=ask_shortfall,
            est_lip_credit_per_hour_usd=round(hourly_usd, 4),
            est_lip_share_pct=round(share * 100.0, 4),
        )

    @staticmethod
    def evaluate_complete_set_rebate_quotes(
        book: L2OrderBook,
        params: LipProgramParams,
        *,
        regime: MakerRebateRegime = MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG,
        fair_yes_prob: Optional[float] = None,
        net_yes_inventory: int = 0,
        max_inventory_contracts: int = 300,
        clip_contracts: int = 50,
        inv_skew_logit_per_100: float = 0.14,
        min_half_spread_logit: float = 0.05,
        vpin_spread_multiplier: float = 1.0,
        expected_adverse_selection_cents: float = 0.35,
        est_fills_per_hour_per_side: float = 2.0,
        poly_category: str = "CRYPTO_15M",
        tick_deci_cent: bool = False,
        precomputed_lip_eval: Optional[LipBookEvaluation] = None,
        own_resting_yes_bid_sz: float = 0.0,
        own_resting_yes_ask_sz: float = 0.0,
        own_yes_bid_cents: Optional[float] = None,
        own_yes_ask_cents: Optional[float] = None,
    ) -> CompleteSetQuotePlan:
        """
        Derives optimal passive `BUY YES` + `BUY NO` prices combining:
          1. Logit Avellaneda-Stoikov inventory reservation & VPIN spread widening,
          2. Kalshi `LIP` `1/5th` Reference-Price queue-shield anchoring (never overpaying
             past the `1/5th` Reference Price unless inventory flatten skew demands it, and
             strictly respecting `post_only` non-crossing bounds),
          3. Exact fee-waiver + taker-fee rebate accounting (`Master Maker Equation`).
        """
        lip_eval = (
            precomputed_lip_eval
            if precomputed_lip_eval is not None
            else LipOptimalPlacementEngine.compute_lip_reference_prices(
                book=book,
                params=params,
                our_clip_contracts=clip_contracts,
                tick_deci_cent=tick_deci_cent,
                own_resting_yes_bid_sz=own_resting_yes_bid_sz,
                own_resting_yes_ask_sz=own_resting_yes_ask_sz,
                own_yes_bid_cents=own_yes_bid_cents,
                own_yes_ask_cents=own_yes_ask_cents,
            )
        )

        # Anchor fair value on explicit model belief or book midpoint
        if fair_yes_prob is not None and math.isfinite(fair_yes_prob):
            p_mid = max(0.02, min(0.98, float(fair_yes_prob)))
        elif lip_eval.best_yes_bid_cents is not None and lip_eval.best_yes_ask_cents is not None:
            p_mid = max(
                0.02,
                min(0.98, 0.5 * (lip_eval.best_yes_bid_cents + lip_eval.best_yes_ask_cents) / 100.0),
            )
        else:
            p_mid = 0.50

        # Logit reservation price skewed away from accumulated side inventory
        x_mid = _logit(p_mid)
        x_res = x_mid - (float(net_yes_inventory) / 100.0) * float(inv_skew_logit_per_100)
        eff_mult = max(1.0, min(4.0, float(vpin_spread_multiplier)))
        half_x = max(0.02, float(min_half_spread_logit) * eff_mult)

        model_bid_yes = _inv_logit(x_res - half_x) * 100.0
        model_ask_yes = _inv_logit(x_res + half_x) * 100.0

        # Queue-shielded placement with smooth inventory-unwind unclamping:
        #   - When flat or adding risk, cap passive quotes at the 1/5th Reference Price so we
        #     never step ahead of the cannon-fodder shield.
        #   - When unwinding inventory (`net_yes_inventory < 0` on YES bid, `net_yes_inventory > 0`
        #     on YES ask / NO bid), interpolate proportionally toward `model_bid_yes` / `model_ask_yes`
        #     past the Reference Price so inventory can mean-revert while staying strictly `post_only`.
        max_inv_eff = float(max(1, abs(int(max_inventory_contracts))))
        unwind_frac = min(1.0, abs(float(net_yes_inventory)) / max_inv_eff)
        if net_yes_inventory < 0 and model_bid_yes > lip_eval.ref_yes_bid_cents:
            raw_bid_yes = lip_eval.ref_yes_bid_cents + unwind_frac * (
                model_bid_yes - lip_eval.ref_yes_bid_cents
            )
        else:
            raw_bid_yes = min(model_bid_yes, lip_eval.ref_yes_bid_cents)

        if net_yes_inventory > 0 and model_ask_yes < lip_eval.ref_yes_ask_cents:
            raw_ask_yes = lip_eval.ref_yes_ask_cents - unwind_frac * (
                lip_eval.ref_yes_ask_cents - model_ask_yes
            )
        else:
            raw_ask_yes = max(model_ask_yes, lip_eval.ref_yes_ask_cents)

        # Enforce strict directional post_only non-crossing across tapered_deci_cent boundaries
        if lip_eval.best_yes_ask_cents is not None:
            raw_bid_yes = min(
                raw_bid_yes,
                prev_valid_tick(lip_eval.best_yes_ask_cents, tick_deci_cent),
            )
        if lip_eval.best_yes_bid_cents is not None:
            raw_ask_yes = max(
                raw_ask_yes,
                next_valid_tick(lip_eval.best_yes_bid_cents, tick_deci_cent),
            )

        bid_lo = 0.1 if tick_deci_cent else 1.0
        bid_hi = 99.8 if tick_deci_cent else 98.0
        ask_hi = 99.9 if tick_deci_cent else 99.0
        bid_yes = floor_valid_tick(
            raw_bid_yes, tick_deci_cent=tick_deci_cent, low=bid_lo, high=bid_hi
        )
        min_ask_yes = next_valid_tick(bid_yes, tick_deci_cent)
        ask_yes = ceil_valid_tick(
            max(min_ask_yes, raw_ask_yes),
            tick_deci_cent=tick_deci_cent,
            low=min_ask_yes,
            high=ask_hi,
        )
        bid_no = round(100.0 - ask_yes, 2)

        complete_cost = round(bid_yes + bid_no, 2)
        gross_spread = round(100.0 - complete_cost, 4)

        # Fee Waiver & Taker-Fee Rebate Calculation (cents per contract across a 2-leg complete set)
        c = max(1, int(clip_contracts))
        p_y = bid_yes / 100.0
        p_n = bid_no / 100.0

        if regime == MakerRebateRegime.KALSHI_STANDARD_ZERO_FEE:
            zero_pair = MatchedPair("TMP", "TMP", "OTHER", "TMP", "", "", "", kalshi_multiplier=0.0)
            fee_y_c = (FeeEngine.maker_fee_usd(Venue.KALSHI, bid_yes, c, zero_pair) / c) * 100.0
            fee_n_c = (FeeEngine.maker_fee_usd(Venue.KALSHI, bid_no, c, zero_pair) / c) * 100.0
            reb_y_c = 0.0
            reb_n_c = 0.0
        elif regime == MakerRebateRegime.KALSHI_DMM_WAIVED:
            fee_y_c = 0.0
            fee_n_c = 0.0
            reb_y_c = 0.0
            reb_n_c = 0.0
        elif regime == MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG:
            std_pair = MatchedPair("TMP", "TMP", "NCAAB", "TMP", "", "", "", kalshi_multiplier=1.0)
            fee_y_c = (FeeEngine.maker_fee_usd(Venue.KALSHI, bid_yes, c, std_pair) / c) * 100.0
            fee_n_c = (FeeEngine.maker_fee_usd(Venue.KALSHI, bid_no, c, std_pair) / c) * 100.0
            # CLIFF pools ~25% of retail combo taker fees (0.07 * P * (1-P)) back to leg makers
            # weighted by expected fraction (~35%) of fills sourced from combo leg routing:
            combo_flow_share = 0.35
            reb_y_c = 100.0 * FeeEngine.KALSHI_TAKER_COEFF * p_y * (1.0 - p_y) * params.cliff_taker_rebate_share * combo_flow_share
            reb_n_c = 100.0 * FeeEngine.KALSHI_TAKER_COEFF * p_n * (1.0 - p_n) * params.cliff_taker_rebate_share * combo_flow_share
        else:
            # POLYMARKET_TAKER_REBATE_POOL: $0 maker fee + daily USDC share of takers' fees
            fee_y_c = 0.0
            fee_n_c = 0.0
            reb_y_bps = FeeEngine.poly_maker_rebate_bps(
                category=poly_category,
                price_cents=bid_yes,
                rebate_share=params.poly_taker_rebate_share,
            )
            reb_n_bps = FeeEngine.poly_maker_rebate_bps(
                category=poly_category,
                price_cents=bid_no,
                rebate_share=params.poly_taker_rebate_share,
            )
            reb_y_c = reb_y_bps / 100.0
            reb_n_c = reb_n_bps / 100.0

        maker_fee_rt = round(fee_y_c + fee_n_c, 4)
        rebate_rt = round(reb_y_c + reb_n_c, 4)

        dist_yes = max(0.0, lip_eval.ref_yes_bid_cents - bid_yes)
        dist_no = max(0.0, lip_eval.ref_no_bid_cents - bid_no)
        w_yes = round(params.discount_factor ** dist_yes, 4)
        w_no = round(params.discount_factor ** dist_no, 4)

        # Convert distance-discounted hourly LIP dollar credit into equivalent cents per filled complete-set contract
        expected_sets_per_hr = max(0.25, float(est_fills_per_hour_per_side)) * float(c)
        eff_lip_hourly_usd = lip_eval.est_lip_credit_per_hour_usd * 0.5 * (w_yes + w_no)
        lip_equiv_rt_c = round((eff_lip_hourly_usd * 100.0) / expected_sets_per_hr, 4)

        # Queue-shield attenuation of adverse selection: sitting behind >= 50 contracts cuts toxic hits
        shield_avg = 0.5 * (lip_eval.queue_shield_contracts_yes_bid + lip_eval.queue_shield_contracts_no_bid)
        shield_as_dampener = 1.0 / (1.0 + shield_avg / 150.0)
        eff_as_per_leg = round(max(0.0, float(expected_adverse_selection_cents)) * shield_as_dampener, 4)

        net_rt_edge = round(
            gross_spread - maker_fee_rt + rebate_rt + lip_equiv_rt_c - 2.0 * eff_as_per_leg,
            4,
        )
        net_leg_edge = round(0.5 * net_rt_edge, 4)

        allow_yes = (net_yes_inventory < max_inventory_contracts) and (
            net_rt_edge > 0.0 or net_yes_inventory <= -c
        )
        allow_no = (net_yes_inventory > -max_inventory_contracts) and (
            net_rt_edge > 0.0 or net_yes_inventory >= c
        )

        rationale = (
            f"LIP Ref(YES={lip_eval.ref_yes_bid_cents:.0f}c, NO={lip_eval.ref_no_bid_cents:.0f}c | "
            f"Shield={lip_eval.queue_shield_contracts_yes_bid:.0f}/{lip_eval.queue_shield_contracts_no_bid:.0f}c) -> "
            f"DualBid({bid_yes:.0f}c + {bid_no:.0f}c = {complete_cost:.0f}c) | "
            f"NetRT={net_rt_edge:+.2f}c ({regime.value})"
        )

        return CompleteSetQuotePlan(
            pair_id=book.pair_id,
            regime=regime,
            fair_yes_prob=round(p_mid, 4),
            net_yes_inventory=int(net_yes_inventory),
            bid_yes_cents=bid_yes,
            bid_no_cents=bid_no,
            implied_yes_ask_cents=ask_yes,
            complete_set_cost_cents=complete_cost,
            gross_locked_spread_cents=gross_spread,
            maker_fee_roundtrip_cents=maker_fee_rt,
            taker_fee_rebate_roundtrip_cents=rebate_rt,
            lip_stipend_equiv_cents=lip_equiv_rt_c,
            expected_adverse_selection_cents=eff_as_per_leg,
            net_roundtrip_edge_cents=net_rt_edge,
            net_single_leg_edge_cents=net_leg_edge,
            lip_yes_distance_cents=round(dist_yes, 2),
            lip_no_distance_cents=round(dist_no, 2),
            lip_yes_weight=w_yes,
            lip_no_weight=w_no,
            should_quote_yes=allow_yes,
            should_quote_no=allow_no,
            rationale=rationale,
        )


class LipQueueShieldedMakerStrategy:
    """
    Stateful `UnifiedEventBus` strategy pod executing `LIP` `1/5th` Queue-Shielded
    Dual-Bid Complete-Set Rebate Making across backtests, shadow sessions, and live runs.
    """

    STRATEGY_ID = "POD_LIP_SHIELD_REBATE_MAKER"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        lip_params: Optional[LipProgramParams] = None,
        *,
        regime: MakerRebateRegime = MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG,
        clip_contracts: int = 40,
        max_inventory_contracts: int = 200,
        amend_hysteresis_cents: float = 1.0,
        risk_guardian: Optional[RiskGuardian] = None,
        target_venue: Venue = Venue.KALSHI,
        enforce_mod4_congruence: bool = False,
        tick_deci_cent: bool = False,
        enable_queue_hazard_ev_shield: bool = False,
        queue_hazard_horizon_sec: float = 20.0,
        uninformed_rate_per_sec: float = 4.0,
        toxic_jump_cents: float = 3.5,
    ) -> None:
        if (
            isinstance(queue_hazard_horizon_sec, bool)
            or not math.isfinite(float(queue_hazard_horizon_sec))
            or not (0.0 < float(queue_hazard_horizon_sec) <= 1e9)
        ):
            raise ValueError("queue_hazard_horizon_sec must be finite and in (0.0, 1e9]")
        if (
            isinstance(uninformed_rate_per_sec, bool)
            or not math.isfinite(float(uninformed_rate_per_sec))
            or not (0.0 <= float(uninformed_rate_per_sec) <= 1e9)
        ):
            raise ValueError("uninformed_rate_per_sec must be finite and in [0.0, 1e9]")
        if (
            isinstance(toxic_jump_cents, bool)
            or not math.isfinite(float(toxic_jump_cents))
            or not (0.0 <= float(toxic_jump_cents) <= 1e6)
        ):
            raise ValueError("toxic_jump_cents must be finite and in [0.0, 1e6]")
        self.broker = broker
        self.portfolio = portfolio
        self.lip_params = lip_params or LipProgramParams()
        self.regime = regime
        raw_clip = max(1, int(clip_contracts))
        if enforce_mod4_congruence and raw_clip >= 4:
            raw_clip = max(4, (raw_clip // 4) * 4)
        self.clip_contracts = raw_clip
        self.enforce_mod4_congruence = bool(enforce_mod4_congruence)
        self.tick_deci_cent = bool(tick_deci_cent)
        self.enable_queue_hazard_ev_shield = bool(enable_queue_hazard_ev_shield)
        self.queue_hazard_horizon_sec = float(queue_hazard_horizon_sec)
        self.uninformed_rate_per_sec = float(uninformed_rate_per_sec)
        self.toxic_jump_cents = float(toxic_jump_cents)
        self.max_inventory_contracts = int(max_inventory_contracts)
        self.amend_hysteresis_cents = float(amend_hysteresis_cents)
        self.risk_guardian = risk_guardian
        self.target_venue = target_venue

        self._seq_id: int = 0
        self._fair_belief_by_pair: Dict[str, float] = {}
        self._vpin_mult_by_pair: Dict[str, float] = {}
        self._vpin_raw_by_pair: Dict[str, float] = {}
        self._vpin_pull_by_pair: Dict[str, bool] = {}

        # Scorecard telemetry (`O(1)` 281-bin deci-cent spread histogram + incremental fill counters)
        self.book_snapshots_seen: int = 0
        self.two_sided_snapshots: int = 0
        self.shielded_quote_decisions: int = 0
        self.total_quote_decisions: int = 0
        self.orders_submitted: int = 0
        self.orders_amended: int = 0
        self.orders_cancelled: int = 0
        self.vpin_pulls_triggered: int = 0
        self.poly_lead_pulls_triggered: int = 0
        self.shield_hazard_pulls: int = 0
        self.queue_hazard_ev_blocks: int = 0
        self.queue_hazard_ev_stepdowns: int = 0
        self._spread_hist_bins: List[int] = [0] * 282  # 0.0c..28.0c in 0.1c steps + bin 281 overflow
        self._spread_samples_count: int = 0
        self._maker_fills_count: int = 0
        self._maker_contracts_filled: int = 0
        self._taker_contracts_filled: int = 0
        self._accrued_rebate_usd: float = 0.0
        self._seen_fill_ids: Dict[str, None] = {}
        self._prev_shield_by_pair: Dict[str, Tuple[int, float, float]] = {}
        self._shield_window_by_pair: Dict[str, Deque[Tuple[int, float, float]]] = {}
        self._hazard_block_until_ns: Dict[str, Tuple[int, int]] = {}
        self._poly_pull_side_state: Dict[str, Tuple[bool, bool]] = {}
        self._accrued_lip_usd: float = 0.0
        self._last_lip_eval_ns_by_pair: Dict[str, int] = {}
        self.last_evaluations: Dict[str, LipBookEvaluation] = {}
        self.last_plans: Dict[str, CompleteSetQuotePlan] = {}
        self.portfolio.register_fill_listener(self._on_portfolio_fill)

    def _compute_fill_rebate_usd(self, fill_price_cents: float, contracts: int) -> float:
        p = max(0.01, min(0.99, float(fill_price_cents) / 100.0))
        qty = max(0, int(contracts))
        if self.regime == MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG:
            return (
                FeeEngine.KALSHI_TAKER_COEFF
                * qty
                * p
                * (1.0 - p)
                * self.lip_params.cliff_taker_rebate_share
                * 0.35
            )
        if self.regime == MakerRebateRegime.POLYMARKET_TAKER_REBATE_POOL:
            bps = FeeEngine.poly_maker_rebate_bps(
                price_cents=fill_price_cents,
                rebate_share=self.lip_params.poly_taker_rebate_share,
            )
            return FeeEngine.poly_maker_rebate_usd(fill_price_cents, qty, bps)
        return 0.0

    def _on_portfolio_fill(self, fill_obj: Any) -> None:
        if getattr(fill_obj, "strategy_id", "") != self.STRATEGY_ID:
            return
        fid = str(getattr(fill_obj, "fill_id", "") or "")
        if fid:
            if fid in self._seen_fill_ids:
                return
            if len(self._seen_fill_ids) >= 4096:
                self._seen_fill_ids.pop(next(iter(self._seen_fill_ids)), None)
            self._seen_fill_ids[fid] = None
        qty = int(getattr(fill_obj, "contracts", 0))
        if getattr(fill_obj, "liquidity_role", None) == LiquidityRole.MAKER:
            self._maker_fills_count += 1
            self._maker_contracts_filled += qty
            self._accrued_rebate_usd += self._compute_fill_rebate_usd(
                float(getattr(fill_obj, "fill_price_cents", 50.0)), qty
            )
        else:
            self._taker_contracts_filled += qty

    def _record_quoted_spread(self, spread_cents: float) -> None:
        if not math.isfinite(spread_cents):
            return
        idx = int(math.floor(max(0.0, float(spread_cents)) * 10.0 + 0.5))
        if idx > 280:
            idx = 281
        self._spread_hist_bins[idx] += 1
        self._spread_samples_count += 1

    def _rank_value_cents(self, target_rank: int) -> float:
        cum = 0
        for idx, count in enumerate(self._spread_hist_bins):
            cum += count
            if cum >= target_rank:
                return 28.1 if idx >= 281 else round(idx * 0.1, 2)
        return 28.1

    def _spread_quantile_cents(self, quantile: float) -> float:
        n = self._spread_samples_count
        if n == 0:
            return 0.0
        q = max(0.0, min(1.0, float(quantile)))
        if abs(q - 0.5) <= 1e-9:
            if n % 2 == 1:
                return self._rank_value_cents((n // 2) + 1)
            v_lo = self._rank_value_cents(n // 2)
            v_hi = self._rank_value_cents((n // 2) + 1)
            return round(0.5 * (v_lo + v_hi), 2)
        target = max(1, min(n, int(math.ceil(q * n))))
        return self._rank_value_cents(target)

    def median_quoted_spread_cents(self) -> float:
        """`O(1)` median spread from the 281-bin deci-cent histogram."""
        return self._spread_quantile_cents(0.50)

    def p90_quoted_spread_cents(self) -> float:
        """`O(1)` 90th-percentile spread from the 281-bin deci-cent histogram."""
        return self._spread_quantile_cents(0.90)

    def _next_client_id(self, pair_id: str, side: OrderSide) -> str:
        self._seq_id += 1
        return f"lip_{pair_id}_{side.value.lower()}_{self._seq_id}"

    def _resolve_book_and_meta(
        self, pair_id: str, state: BookTopology
    ) -> Tuple[Optional[L2OrderBook], str, Optional[str]]:
        if isinstance(state, CrossVenueBookPair):
            return state.book_for(self.target_venue), state.pair.kalshi_ticker, None
        if isinstance(state, SingleMarketState):
            if state.instrument.venue == self.target_venue:
                return state.book, state.instrument.kalshi_ticker, state.instrument.slate_id
            return None, "", None
        if isinstance(state, EventSlateState):
            leg = state.legs.get(pair_id)
            if leg is not None and leg.instrument.venue == self.target_venue:
                return leg.book, leg.instrument.kalshi_ticker, state.slate_id
        return None, "", None

    def _net_yes_inventory(self, pair_id: str) -> int:
        pos_yes = self.portfolio.positions.get((self.target_venue, pair_id, OrderSide.YES))
        pos_no = self.portfolio.positions.get((self.target_venue, pair_id, OrderSide.NO))
        y_qty = pos_yes.open_contracts if pos_yes is not None else 0
        n_qty = pos_no.open_contracts if pos_no is not None else 0
        return int(y_qty - n_qty)

    def _cancel_resting_for_pair(self, pair_id: str, now_ns: int, reason: str) -> None:
        for ord_rec in list(self.broker.active_orders(pair_id=pair_id, strategy_id=self.STRATEGY_ID)):
            res = self.broker.cancel_order(ord_rec.order_id, now_ns=now_ns, reason=reason)
            if res is not None:
                self.orders_cancelled += 1

    def _sync_side_quote(
        self,
        *,
        pair_id: str,
        kalshi_ticker: str,
        slate_id: Optional[str],
        side: OrderSide,
        desired_price_cents: float,
        should_quote: bool,
        now_ns: int,
        rationale: str,
        override_contracts: Optional[int] = None,
        cancel_reason: str = "LIP_SIDE_DISABLED",
        is_hazard_stepdown: bool = False,
    ) -> bool:
        eff_clip = (
            max(1, int(override_contracts))
            if override_contracts is not None
            else self.clip_contracts
        )
        resting = [
            o
            for o in self.broker.active_orders(pair_id=pair_id, strategy_id=self.STRATEGY_ID)
            if o.side == side and o.action == OrderAction.BUY
        ]
        if not should_quote:
            for o in resting:
                if self.broker.cancel_order(o.order_id, now_ns=now_ns, reason=cancel_reason) is not None:
                    self.orders_cancelled += 1
            return False

        if resting:
            primary = resting[0]
            for extra in resting[1:]:
                if self.broker.cancel_order(extra.order_id, now_ns=now_ns, reason="DEDUP_SIDE") is not None:
                    self.orders_cancelled += 1
            if primary.status == OrderStatus.PENDING_NEW:
                if is_hazard_stepdown and (
                    desired_price_cents < primary.limit_price_cents - 1e-9
                    or primary.remaining_contracts > eff_clip
                ):
                    if (
                        self.broker.cancel_order(
                            primary.order_id,
                            now_ns=now_ns,
                            reason="LIP_QUEUE_HAZARD_SHIELD",
                        )
                        is not None
                    ):
                        self.orders_cancelled += 1
                    if primary.status not in (
                        OrderStatus.CANCELED,
                        OrderStatus.FILLED,
                        OrderStatus.REJECTED,
                    ):
                        return False
                else:
                    return False
            else:
                reload_needed = primary.remaining_contracts < max(
                    1, int(math.ceil(0.5 * eff_clip))
                ) or (override_contracts is not None and primary.remaining_contracts > eff_clip)
                hazard_retreat = is_hazard_stepdown and (
                    desired_price_cents < primary.limit_price_cents - 1e-9
                    or primary.remaining_contracts > eff_clip
                )
                if (
                    abs(primary.limit_price_cents - desired_price_cents) >= self.amend_hysteresis_cents
                    or reload_needed
                    or hazard_retreat
                ):
                    new_total = primary.filled_contracts + eff_clip
                    amended = self.broker.amend_order(
                        primary.order_id,
                        new_limit_price_cents=desired_price_cents,
                        new_total_contracts=new_total,
                        now_ns=now_ns,
                    )
                    if amended is not None:
                        self.orders_amended += 1
                        return True
                return False

        intent = OrderIntent(
            client_order_id=self._next_client_id(pair_id, side),
            strategy_id=self.STRATEGY_ID,
            pair_id=pair_id,
            kalshi_ticker=kalshi_ticker or pair_id,
            venue=self.target_venue,
            action=OrderAction.BUY,
            side=side,
            limit_price_cents=desired_price_cents,
            contracts=eff_clip,
            tif=TimeInForce.GTC,
            post_only=True,
            slate_id=slate_id,
            submitted_recv_ns=now_ns,
            rationale=rationale,
        )
        rec = self.broker.submit_order(intent, now_ns=now_ns)
        if rec.status != OrderStatus.REJECTED:
            self.orders_submitted += 1
            return True
        return False

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        """Deterministic `UnifiedEventBus` callback handling telemetry, resolutions, and L2 ticks."""
        now_ns = event.recv_ns

        if isinstance(event, ResolutionEvent):
            self._cancel_resting_for_pair(event.pair_id, now_ns=now_ns, reason="MARKET_RESOLVED")
            return

        if isinstance(event, TelemetryEvent):
            payload = event.payload or {}
            if "fair_yes_prob" in payload and payload["fair_yes_prob"] is not None and not isinstance(payload["fair_yes_prob"], bool):
                try:
                    p_val = float(payload["fair_yes_prob"])
                    if math.isfinite(p_val):
                        self._fair_belief_by_pair[event.pair_id] = max(0.02, min(0.98, p_val))
                except (TypeError, ValueError, OverflowError):
                    pass
            if (
                "vpin_spread_multiplier" in payload
                and payload["vpin_spread_multiplier"] is not None
                and not isinstance(payload["vpin_spread_multiplier"], bool)
            ):
                try:
                    vm_val = float(payload["vpin_spread_multiplier"])
                    if math.isfinite(vm_val):
                        self._vpin_mult_by_pair[event.pair_id] = max(1.0, min(100.0, vm_val))
                except (TypeError, ValueError, OverflowError):
                    pass
            if "vpin" in payload and payload["vpin"] is not None and not isinstance(payload["vpin"], bool):
                try:
                    vp_in = float(payload["vpin"])
                    if math.isfinite(vp_in):
                        self._vpin_raw_by_pair[event.pair_id] = max(0.0, min(1.0, vp_in))
                except (TypeError, ValueError, OverflowError):
                    pass
            if bool(payload.get("should_pull_quotes", False)):
                if not self._vpin_pull_by_pair.get(event.pair_id, False):
                    self.vpin_pulls_triggered += 1
                self._vpin_pull_by_pair[event.pair_id] = True
                self._cancel_resting_for_pair(event.pair_id, now_ns=now_ns, reason="VPIN_TOXIC_PULL")
                return
            if "should_pull_quotes" in payload and not bool(payload["should_pull_quotes"]):
                self._vpin_pull_by_pair[event.pair_id] = False

        if not isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TradePrintEvent, TelemetryEvent)):
            return

        book, kalshi_ticker, slate_id = self._resolve_book_and_meta(event.pair_id, state)
        if book is None or not book.synced:
            return

        is_target_book_event = (
            isinstance(event, (L2SnapshotEvent, L2DeltaEvent))
            and getattr(event, "venue", None) == self.target_venue
        )
        if is_target_book_event:
            self.book_snapshots_seen += 1

        # Respect external RiskGuardian halt or VPIN toxicity pull
        if (
            self.risk_guardian is not None and self.risk_guardian.kill_switch_latched
        ) or self._vpin_pull_by_pair.get(event.pair_id, False):
            self._cancel_resting_for_pair(event.pair_id, now_ns=now_ns, reason="GUARDIAN_OR_VPIN_PULL")
            return

        vpin_mult = self._vpin_mult_by_pair.get(event.pair_id, 1.0)
        if self.risk_guardian is not None:
            vpin_mult = max(vpin_mult, self.risk_guardian.active_spread_multiplier(event.pair_id))

        active_pair_orders = self.broker.active_orders(pair_id=event.pair_id, strategy_id=self.STRATEGY_ID)
        own_bid_sz = 0.0
        own_ask_sz = 0.0
        own_bid_px: Optional[float] = None
        own_ask_px: Optional[float] = None
        for o_act in active_pair_orders:
            if o_act.status not in (OrderStatus.RESTING, OrderStatus.PARTIAL):
                continue
            if o_act.action == OrderAction.BUY and o_act.side == OrderSide.YES:
                own_bid_sz += float(o_act.remaining_contracts)
                own_bid_px = o_act.limit_price_cents
            elif o_act.action == OrderAction.BUY and o_act.side == OrderSide.NO:
                own_ask_sz += float(o_act.remaining_contracts)
                own_ask_px = round(100.0 - o_act.limit_price_cents, 2)

        # Cross-venue Polymarket `rule_verified` log-odds precision fusion & toxic lead pull (`>= 3.5c`)
        eff_fair_prob = self._fair_belief_by_pair.get(event.pair_id)
        poly_block_yes = False
        poly_block_no = False
        if (
            isinstance(state, CrossVenueBookPair)
            and state.pair.rule_verified
            and state.poly_book.synced
            and book.mid_yes_cents is not None
        ):
            p_bids = state.poly_book.top_yes_bids(1)
            p_asks = state.poly_book.top_yes_asks(1)
            if p_bids and p_asks:
                pb_px, pb_sz = p_bids[0]
                pa_px, pa_sz = p_asks[0]
                tot_sz = pb_sz + pa_sz
                p_poly_micro_c = (
                    (pb_px * pa_sz + pa_px * pb_sz) / tot_sz
                    if tot_sz > 1e-9
                    else 0.5 * (pb_px + pa_px)
                )
                poly_spread_c = max(0.5, pa_px - pb_px)
            elif state.poly_book.mid_yes_cents is not None:
                p_poly_micro_c = state.poly_book.mid_yes_cents
                poly_spread_c = max(1.0, state.poly_book.spread_cents or 2.0)
            else:
                p_poly_micro_c = None
                poly_spread_c = 2.0

            if p_poly_micro_c is not None:
                lead_diff_c = p_poly_micro_c - book.mid_yes_cents
                if lead_diff_c <= -3.5:
                    poly_block_yes = True
                elif lead_diff_c >= 3.5:
                    poly_block_no = True

                kalshi_spread_c = max(0.5, book.spread_cents or 2.0)
                tau_poly = 1.0 / (poly_spread_c * poly_spread_c)
                tau_kalshi = 1.0 / (kalshi_spread_c * kalshi_spread_c)
                x_fused = (
                    tau_poly * _logit(p_poly_micro_c / 100.0)
                    + tau_kalshi * _logit(book.mid_yes_cents / 100.0)
                ) / (tau_poly + tau_kalshi)
                if eff_fair_prob is not None:
                    eff_fair_prob = _inv_logit(0.5 * _logit(eff_fair_prob) + 0.5 * x_fused)
                else:
                    eff_fair_prob = _inv_logit(x_fused)

        prev_pby, prev_pbn = self._poly_pull_side_state.get(event.pair_id, (False, False))
        if (poly_block_yes and not prev_pby) or (poly_block_no and not prev_pbn):
            self.poly_lead_pulls_triggered += 1
        self._poly_pull_side_state[event.pair_id] = (poly_block_yes, poly_block_no)

        lip_eval = LipOptimalPlacementEngine.compute_lip_reference_prices(
            book=book,
            params=self.lip_params,
            our_clip_contracts=self.clip_contracts,
            tick_deci_cent=self.tick_deci_cent,
            own_resting_yes_bid_sz=own_bid_sz,
            own_resting_yes_ask_sz=own_ask_sz,
            own_yes_bid_cents=own_bid_px,
            own_yes_ask_cents=own_ask_px,
        )
        plan = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
            book=book,
            params=self.lip_params,
            regime=self.regime,
            fair_yes_prob=eff_fair_prob,
            net_yes_inventory=self._net_yes_inventory(event.pair_id),
            max_inventory_contracts=self.max_inventory_contracts,
            clip_contracts=self.clip_contracts,
            vpin_spread_multiplier=vpin_mult,
            tick_deci_cent=self.tick_deci_cent,
            precomputed_lip_eval=lip_eval,
        )
        prev_eval = self.last_evaluations.get(event.pair_id)
        prev_plan = self.last_plans.get(event.pair_id)
        self.last_evaluations[event.pair_id] = lip_eval
        self.last_plans[event.pair_id] = plan

        # Queue-Shield Depletion Hazard (H_dep): 500ms rolling peak window + 2.0s cooldown latch
        until_y, until_n = self._hazard_block_until_ns.get(event.pair_id, (0, 0))
        if is_target_book_event:
            win = self._shield_window_by_pair.setdefault(event.pair_id, deque())
            while win and (now_ns - win[0][0]) > 500_000_000:
                win.popleft()
            if win:
                peak_yes = max(item[1] for item in win)
                peak_no = max(item[2] for item in win)
                min_sh_floor = max(20.0, 0.5 * float(self.clip_contracts))
                if peak_yes >= min_sh_floor and lip_eval.queue_shield_contracts_yes_bid <= 0.25 * peak_yes:
                    if now_ns >= until_y:
                        self.shield_hazard_pulls += 1
                    until_y = max(until_y, now_ns + 2_000_000_000)
                if peak_no >= min_sh_floor and lip_eval.queue_shield_contracts_no_bid <= 0.25 * peak_no:
                    if now_ns >= until_n:
                        self.shield_hazard_pulls += 1
                    until_n = max(until_n, now_ns + 2_000_000_000)
                self._hazard_block_until_ns[event.pair_id] = (until_y, until_n)
            win.append(
                (
                    now_ns,
                    lip_eval.queue_shield_contracts_yes_bid,
                    lip_eval.queue_shield_contracts_no_bid,
                )
            )
            self._prev_shield_by_pair[event.pair_id] = (
                now_ns,
                lip_eval.queue_shield_contracts_yes_bid,
                lip_eval.queue_shield_contracts_no_bid,
            )
        hazard_block_yes = now_ns < until_y
        hazard_block_no = now_ns < until_n

        # Accrue continuous LIP time-weighted credits across elapsed clock intervals
        # using the quote weights & book evaluation that were resting over `[prev_ns, now_ns]`
        prev_ns = self._last_lip_eval_ns_by_pair.get(event.pair_id)
        has_yes = any(o.side == OrderSide.YES for o in active_pair_orders)
        has_no = any(o.side == OrderSide.NO for o in active_pair_orders)
        if prev_ns is not None and now_ns > prev_ns and (has_yes or has_no):
            accrual_plan = prev_plan if prev_plan is not None else plan
            accrual_eval = prev_eval if prev_eval is not None else lip_eval
            dt_hours = min(1.0, (now_ns - prev_ns) / 3_600_000_000_000.0)
            side_factor = (0.5 * accrual_plan.lip_yes_weight if has_yes else 0.0) + (
                0.5 * accrual_plan.lip_no_weight if has_no else 0.0
            )
            self._accrued_lip_usd += (
                accrual_eval.est_lip_credit_per_hour_usd * dt_hours * side_factor
            )
        self._last_lip_eval_ns_by_pair[event.pair_id] = max(prev_ns or 0, now_ns)

        self.total_quote_decisions += 1
        if (
            lip_eval.queue_shield_contracts_yes_bid > 0.0
            or lip_eval.queue_shield_contracts_no_bid > 0.0
        ):
            self.shielded_quote_decisions += 1

        des_yes_px = plan.bid_yes_cents
        des_no_px = plan.bid_no_cents
        quote_yes = bool(plan.should_quote_yes and not poly_block_yes and not hazard_block_yes)
        quote_no = bool(plan.should_quote_no and not poly_block_no and not hazard_block_no)
        ovr_yes_cts: Optional[int] = None
        ovr_no_cts: Optional[int] = None
        cancel_reason_yes = "LIP_SIDE_DISABLED"
        cancel_reason_no = "LIP_SIDE_DISABLED"
        stepdown_yes = False
        stepdown_no = False

        if self.enable_queue_hazard_ev_shield:
            net_inv = self._net_yes_inventory(event.pair_id)
            vpin_now = self._vpin_raw_by_pair.get(event.pair_id)
            if vpin_now is None and self.risk_guardian is not None:
                ev_map = getattr(self.risk_guardian, "_vpin_evals", None)
                if isinstance(ev_map, dict) and event.pair_id in ev_map:
                    vp_attr = getattr(ev_map[event.pair_id], "vpin", None)
                    if vp_attr is not None and not isinstance(vp_attr, bool) and math.isfinite(float(vp_attr)):
                        vpin_now = max(0.0, min(1.0, float(vp_attr)))
            if vpin_now is None:
                vpin_now = (
                    min(0.95, 0.25 + 0.20 * max(0.0, vpin_mult - 1.0))
                    if vpin_mult > 1.0
                    else 0.25
                )

            half_sprd_c = 0.5 * plan.gross_locked_spread_cents
            base_rebate_c = max(0.0, 0.5 * plan.taker_fee_rebate_roundtrip_cents)
            base_lip_c = max(0.0, 0.5 * plan.lip_stipend_equiv_cents)
            rebate_leg_c = base_rebate_c + base_lip_c
            fee_leg_c = max(0.0, 0.5 * plan.maker_fee_roundtrip_cents)
            half_clip_raw = max(1, self.clip_contracts // 2)
            if self.enforce_mod4_congruence:
                step_clip = (
                    max(4, (half_clip_raw // 4) * 4)
                    if self.clip_contracts >= 8
                    else (4 if self.clip_contracts >= 4 else half_clip_raw)
                )
            else:
                step_clip = half_clip_raw

            unwind_yes_cap = abs(net_inv) if net_inv < 0 else 0
            if quote_yes and (net_inv >= 0 or self.clip_contracts > unwind_yes_cap):
                hz_y = book.evaluate_maker_queue_hazard(
                    OrderSide.YES,
                    des_yes_px,
                    float(self.clip_contracts),
                    horizon_sec=self.queue_hazard_horizon_sec,
                    uninformed_rate_per_sec=self.uninformed_rate_per_sec,
                    own_resting_contracts=own_bid_sz,
                    vpin=vpin_now,
                    gross_edge_or_half_spread_cents=half_sprd_c,
                    maker_rebate_cents=rebate_leg_c,
                    maker_fee_cents=fee_leg_c,
                    toxic_jump_cents=self.toxic_jump_cents,
                    own_resting_price_cents=own_bid_px,
                )
                if float(hz_y["expected_net_ev_cents_per_ct"]) <= 0.0:
                    ret_y_px = prev_valid_tick(des_yes_px, tick_deci_cent=self.tick_deci_cent)
                    delta_y = max(0.0, des_yes_px - ret_y_px)
                    ret_y_sprd = half_sprd_c + delta_y
                    ret_y_reb = base_rebate_c + base_lip_c * (
                        self.lip_params.discount_factor ** max(0.0, delta_y)
                    )
                    hz_y_ret = book.evaluate_maker_queue_hazard(
                        OrderSide.YES,
                        ret_y_px,
                        float(step_clip),
                        horizon_sec=self.queue_hazard_horizon_sec,
                        uninformed_rate_per_sec=self.uninformed_rate_per_sec,
                        own_resting_contracts=own_bid_sz,
                        vpin=vpin_now,
                        gross_edge_or_half_spread_cents=ret_y_sprd,
                        maker_rebate_cents=ret_y_reb,
                        maker_fee_cents=fee_leg_c,
                        toxic_jump_cents=self.toxic_jump_cents,
                        own_resting_price_cents=own_bid_px,
                    )
                    if (
                        ret_y_px < des_yes_px or step_clip < self.clip_contracts
                    ) and float(hz_y_ret["expected_net_ev_cents_per_ct"]) > 0.0:
                        des_yes_px = ret_y_px
                        ovr_yes_cts = max(unwind_yes_cap, step_clip) if unwind_yes_cap > 0 else step_clip
                        stepdown_yes = True
                    elif unwind_yes_cap > 0:
                        ovr_yes_cts = unwind_yes_cap
                        stepdown_yes = True
                    else:
                        quote_yes = False
                        cancel_reason_yes = "LIP_QUEUE_HAZARD_SHIELD"
                        self.queue_hazard_ev_blocks += 1

            unwind_no_cap = net_inv if net_inv > 0 else 0
            if quote_no and (net_inv <= 0 or self.clip_contracts > unwind_no_cap):
                own_no_bid_px = round(100.0 - own_ask_px, 2) if own_ask_px is not None else None
                hz_n = book.evaluate_maker_queue_hazard(
                    OrderSide.NO,
                    des_no_px,
                    float(self.clip_contracts),
                    horizon_sec=self.queue_hazard_horizon_sec,
                    uninformed_rate_per_sec=self.uninformed_rate_per_sec,
                    own_resting_contracts=own_ask_sz,
                    vpin=vpin_now,
                    gross_edge_or_half_spread_cents=half_sprd_c,
                    maker_rebate_cents=rebate_leg_c,
                    maker_fee_cents=fee_leg_c,
                    toxic_jump_cents=self.toxic_jump_cents,
                    own_resting_price_cents=own_no_bid_px,
                )
                if float(hz_n["expected_net_ev_cents_per_ct"]) <= 0.0:
                    ret_n_px = prev_valid_tick(des_no_px, tick_deci_cent=self.tick_deci_cent)
                    delta_n = max(0.0, des_no_px - ret_n_px)
                    ret_n_sprd = half_sprd_c + delta_n
                    ret_n_reb = base_rebate_c + base_lip_c * (
                        self.lip_params.discount_factor ** max(0.0, delta_n)
                    )
                    hz_n_ret = book.evaluate_maker_queue_hazard(
                        OrderSide.NO,
                        ret_n_px,
                        float(step_clip),
                        horizon_sec=self.queue_hazard_horizon_sec,
                        uninformed_rate_per_sec=self.uninformed_rate_per_sec,
                        own_resting_contracts=own_ask_sz,
                        vpin=vpin_now,
                        gross_edge_or_half_spread_cents=ret_n_sprd,
                        maker_rebate_cents=ret_n_reb,
                        maker_fee_cents=fee_leg_c,
                        toxic_jump_cents=self.toxic_jump_cents,
                        own_resting_price_cents=own_no_bid_px,
                    )
                    if (
                        ret_n_px < des_no_px or step_clip < self.clip_contracts
                    ) and float(hz_n_ret["expected_net_ev_cents_per_ct"]) > 0.0:
                        des_no_px = ret_n_px
                        ovr_no_cts = max(unwind_no_cap, step_clip) if unwind_no_cap > 0 else step_clip
                        stepdown_no = True
                    elif unwind_no_cap > 0:
                        ovr_no_cts = unwind_no_cap
                        stepdown_no = True
                    else:
                        quote_no = False
                        cancel_reason_no = "LIP_QUEUE_HAZARD_SHIELD"
                        self.queue_hazard_ev_blocks += 1

        acted_yes = self._sync_side_quote(
            pair_id=event.pair_id,
            kalshi_ticker=kalshi_ticker,
            slate_id=slate_id,
            side=OrderSide.YES,
            desired_price_cents=des_yes_px,
            should_quote=quote_yes,
            now_ns=now_ns,
            rationale=plan.rationale,
            override_contracts=ovr_yes_cts,
            cancel_reason=cancel_reason_yes,
            is_hazard_stepdown=stepdown_yes,
        )
        if stepdown_yes and acted_yes:
            self.queue_hazard_ev_stepdowns += 1

        acted_no = self._sync_side_quote(
            pair_id=event.pair_id,
            kalshi_ticker=kalshi_ticker,
            slate_id=slate_id,
            side=OrderSide.NO,
            desired_price_cents=des_no_px,
            should_quote=quote_no,
            now_ns=now_ns,
            rationale=plan.rationale,
            override_contracts=ovr_no_cts,
            cancel_reason=cancel_reason_no,
            is_hazard_stepdown=stepdown_no,
        )
        if stepdown_no and acted_no:
            self.queue_hazard_ev_stepdowns += 1

        refreshed = self.broker.active_orders(pair_id=event.pair_id, strategy_id=self.STRATEGY_ID)
        if is_target_book_event and any(o.side == OrderSide.YES for o in refreshed) and any(
            o.side == OrderSide.NO for o in refreshed
        ):
            self.two_sided_snapshots += 1
            self._record_quoted_spread(plan.gross_locked_spread_cents)

    def build_dmm_scorecard(
        self, bus: Optional[UnifiedEventBus] = None
    ) -> MarketMakerApplicationScorecard:
        """Compiles a formal Kalshi Designated Market Maker (`DMM`) readiness scorecard in `O(1)`."""
        recent_rows = self.portfolio.store.list_fills(strategy_id=self.STRATEGY_ID, limit=250)
        recent_maker = [
            r for r in recent_rows if str(r.get("liquidity_role", "")) == "MAKER"
        ]
        if self._maker_fills_count > 0:
            maker_fills_total = self._maker_fills_count
            total_filled_contracts = self._maker_contracts_filled
            rebate_usd = self._accrued_rebate_usd
        else:
            maker_fills_total = len(recent_maker)
            total_filled_contracts = sum(int(r.get("contracts", 0)) for r in recent_maker)
            rebate_usd = sum(
                self._compute_fill_rebate_usd(
                    float(r.get("fill_price_cents", 50.0)),
                    int(r.get("contracts", 0)),
                )
                for r in recent_maker
            )

        m10 = [
            float(r["markout_10s_cents"])
            for r in recent_maker
            if r.get("markout_10s_cents") is not None
        ]
        m5m = [
            float(r["markout_5m_cents"])
            for r in recent_maker
            if r.get("markout_5m_cents") is not None
        ]
        mean_10s = sum(m10) / len(m10) if m10 else 0.0
        mean_5m = sum(m5m) / len(m5m) if m5m else 0.0

        uptime_pct = (
            (self.two_sided_snapshots / self.book_snapshots_seen) * 100.0
            if self.book_snapshots_seen > 0
            else 0.0
        )
        med_spread = self.median_quoted_spread_cents()
        c2f_ratio = self.orders_cancelled / max(1, maker_fills_total)
        shield_pct = (
            (self.shielded_quote_decisions / self.total_quote_decisions) * 100.0
            if self.total_quote_decisions > 0
            else 0.0
        )

        eq = self.portfolio.snapshot_equity(recv_ns=0, bus=bus, persist=False)
        trading_pnl = eq.total_equity_usd - self.portfolio.initial_cash_usd
        net_with_incentives = trading_pnl + self._accrued_lip_usd + rebate_usd

        dmm_ready = (
            uptime_pct >= 70.0
            and med_spread <= 10.0
            and maker_fills_total >= 2
            and c2f_ratio <= 8.0
            and mean_10s >= -0.25
        )
        notes = (
            "QUALIFIES FOR KALSHI DMM APPLICATION PACKET: High two-sided uptime, positive/benign "
            "post-fill markouts, and controlled cancel-to-fill discipline."
            if dmm_ready
            else "CONTINUE SOAK: Accumulate >=70% two-sided uptime and >=2 clean maker fills with benign markouts."
        )

        return MarketMakerApplicationScorecard(
            total_book_snapshots=self.book_snapshots_seen,
            two_sided_quoting_snapshots=self.two_sided_snapshots,
            two_sided_uptime_pct=round(uptime_pct, 2),
            median_quoted_spread_cents=round(med_spread, 2),
            total_orders_submitted=self.orders_submitted,
            total_maker_fills=maker_fills_total,
            total_contracts_filled=int(total_filled_contracts),
            total_cancels=self.orders_cancelled,
            cancel_to_fill_ratio=round(c2f_ratio, 2),
            self_trade_prevention_incidents=0,
            vpin_toxic_pulls=self.vpin_pulls_triggered,
            queue_shielded_quote_pct=round(shield_pct, 2),
            mean_markout_10s_cents=round(mean_10s, 4),
            mean_markout_5m_cents=round(mean_5m, 4),
            est_cumulative_lip_usd=round(self._accrued_lip_usd, 4),
            est_cumulative_rebates_usd=round(rebate_usd, 4),
            net_realized_plus_mtm_pnl_usd=round(net_with_incentives, 4),
            dmm_application_ready=dmm_ready,
            readiness_notes=notes,
        )


def run_lip_rebate_backtest_demo(
    bankroll_usd: float = 10_000.0,
    target_size_contracts: float = 1_000.0,
    daily_pool_usd: float = 180.0,
    regime: MakerRebateRegime = MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG,
) -> Dict[str, Any]:
    """
    Executes an end-to-end deterministic `UnifiedEventBus` + `SimulatedBroker` + `PortfolioLedger`
    simulation of `LipQueueShieldedMakerStrategy` proving:
      1. `1/5th Target Size` Reference-Price queue shielding (`51c` YES bid / `51c` NO bid
         sheltered behind `130` top-of-book contracts at `53c-54c` / `46c-47c`),
      2. Cannon-fodder absorption (small aggressive sweeps hit top-of-book traders while
         our shielded `LIP` quotes accrue continuous reward credits untouched),
      3. Complete-set dual-leg fill (`1 YES + 1 NO -> $1.00` automatic Kalshi clearinghouse
         netting inside `PortfolioLedger`!) + `+10s`/`+5m` markout tracking,
      4. `VPIN` toxic-flow emergency quote pull before an informed downward crash.
    """
    import asyncio

    safe_bankroll = max(50.0, float(bankroll_usd))
    clip = (
        max(2, int(safe_bankroll * 0.01 / 0.50))
        if safe_bankroll < 500.0
        else max(10, min(100, int(safe_bankroll * 0.005 / 0.50)))
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "lip_demo.db"
        store = LedgerStore(db_path)
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=safe_bankroll)
            bus = UnifiedEventBus()

            inst = MarketInstrument(
                market_id="KXNCAAMB-26NOV29-MICH-ML",
                kalshi_ticker="KXNCAAMB-26NOV29-MICH-ML",
                title="Michigan vs Purdue (Moneyline — LIP + CLIFF Eligible)",
                category="NCAAB",
                venue=Venue.KALSHI,
                kalshi_multiplier=0.0 if regime == MakerRebateRegime.KALSHI_STANDARD_ZERO_FEE else 1.0,
            )
            portfolio.register_fee_pair(inst.as_matched_pair())
            sm = SingleMarketState(inst)
            bus.register_market(sm)

            sim_broker = SimulatedBroker(
                bus=bus,
                portfolio=portfolio,
                submit_latency_ns=5_000_000,   # 5ms us-east-1 cloud RTT
                cancel_latency_ns=5_000_000,
            )
            bus.subscribe_universal(sim_broker.on_event)

            guardian = RiskGuardian(
                inner_broker=sim_broker,
                bus=bus,
                portfolio=portfolio,
                limits=RiskLimits(
                    vpin_guard_enabled=True,
                    max_single_market_frac=(
                        0.020 if safe_bankroll >= 500.0 else max(0.06, (4.0 * clip) / safe_bankroll)
                    ),
                ),
            )

            lip_params = LipProgramParams(
                target_size_contracts=target_size_contracts,
                discount_factor=0.80,
                daily_pool_usd=daily_pool_usd,
            )
            strat = LipQueueShieldedMakerStrategy(
                broker=guardian,
                portfolio=portfolio,
                lip_params=lip_params,
                regime=regime,
                clip_contracts=clip,
                risk_guardian=guardian,
            )
            bus.subscribe_universal(strat.on_event)

            t0_ms = 1_764_432_000_000
            t0_ns = t0_ms * 1_000_000

            init_snap = L2SnapshotEvent(
                pair_id=inst.market_id,
                venue=Venue.KALSHI,
                yes_bids=((50.0, 60.0), (49.0, 70.0), (48.0, 90.0), (46.0, 150.0)),
                yes_asks=((51.0, 60.0), (52.0, 70.0), (53.0, 90.0), (55.0, 150.0)),
                exchange_ts_ms=t0_ms,
                recv_ns=t0_ns,
                seq=1,
            )
            probe_book = L2OrderBook(inst.market_id, Venue.KALSHI)
            probe_book.apply_snapshot(init_snap)
            probe_plan = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
                probe_book, lip_params, regime=regime, clip_contracts=clip
            )
            target_yes_bid = probe_plan.bid_yes_cents
            target_yes_ask = probe_plan.implied_yes_ask_cents

            events: List[MarketEvent] = [
                # T+0s: Initial book with 130 cannon-fodder contracts on each side ahead of the 200-contract (1/5th) Reference Price!
                # YES Bids: 60 @ 50c, 70 @ 49c, 90 @ 48c (cum=220 >= 200 -> ref_yes_bid = 48c!)
                # YES Asks: 60 @ 51c, 70 @ 52c, 90 @ 53c (cum=220 >= 200 -> ref_yes_ask = 53c => ref_no_bid = 47c!)
                init_snap,
                # T+600s (10m): Small informed nibble hits 50c top bid (cannon fodder absorbs 100%, our 48c LIP quote stays safe & earns 10m of LIP!)
                TradePrintEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    side=OrderSide.NO,
                    price_cents=50.0,
                    size=45.0,
                    exchange_ts_ms=t0_ms + 600_000,
                    recv_ns=t0_ns + 600_000_000_000,
                    trade_id="tr_fodder_1",
                ),
                # T+1800s (30m): Impatient retail seller sweeps down to our resting LIP YES bid -> FIFO depletes queue ahead & fills 100% of clip!
                TradePrintEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    side=OrderSide.NO,
                    price_cents=target_yes_bid,
                    size=float(160 + clip + 15),
                    exchange_ts_ms=t0_ms + 1_800_000,
                    recv_ns=t0_ns + 1_800_000_000_000,
                    trade_id="tr_fill_yes",
                ),
                # T+1815s (+15s later): Book mean-reverts back to 50c/51c -> records positive +10s markout on our YES fill!
                L2SnapshotEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    yes_bids=((50.0, 65.0), (49.0, 75.0), (48.0, 90.0), (46.0, 150.0)),
                    yes_asks=((51.0, 55.0), (52.0, 65.0), (53.0, 95.0), (55.0, 150.0)),
                    exchange_ts_ms=t0_ms + 1_815_000,
                    recv_ns=t0_ns + 1_815_000_000_000,
                    seq=2,
                ),
                # T+2400s (40m): Impatient retail bull sweeps YES asks up to our resting LIP NO bid -> fills 100% of clip!
                # PortfolioLedger automatically nets YES + NO -> $1.00 instant cash release (+5c gross locked spread)!
                TradePrintEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    side=OrderSide.YES,
                    price_cents=target_yes_ask,
                    size=float(160 + clip + 15),
                    exchange_ts_ms=t0_ms + 2_400_000,
                    recv_ns=t0_ns + 2_400_000_000_000,
                    trade_id="tr_fill_no",
                ),
                # T+2415s (+15s after NO fill): Records positive +10s markout on our NO fill!
                L2SnapshotEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    yes_bids=((50.0, 60.0), (49.0, 70.0), (48.0, 90.0), (46.0, 150.0)),
                    yes_asks=((51.0, 60.0), (52.0, 70.0), (53.0, 90.0), (55.0, 150.0)),
                    exchange_ts_ms=t0_ms + 2_415_000,
                    recv_ns=t0_ns + 2_415_000_000_000,
                    seq=3,
                ),
                # T+2750s (+5m50s after NO fill): Calm book confirms positive +5m markouts on both legs!
                L2SnapshotEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    yes_bids=((50.0, 60.0), (49.0, 70.0), (48.0, 90.0), (46.0, 150.0)),
                    yes_asks=((51.0, 60.0), (52.0, 70.0), (53.0, 90.0), (55.0, 150.0)),
                    exchange_ts_ms=t0_ms + 2_750_000,
                    recv_ns=t0_ns + 2_750_000_000_000,
                    seq=4,
                ),
                # T+3600s (60m): Breaking injury tweet spikes VPIN -> strategy pulls resting quotes BEFORE crash to 24c!
                TelemetryEvent(
                    pair_id=inst.market_id,
                    source="VPIN_MONITOR",
                    observed_ts_ms=t0_ms + 3_600_000,
                    published_ts_ms=t0_ms + 3_600_000,
                    recv_ns=t0_ns + 3_600_000_000_000,
                    payload={"should_pull_quotes": True, "vpin_spread_multiplier": 3.5},
                ),
                L2SnapshotEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    yes_bids=((24.0, 150.0),),
                    yes_asks=((27.0, 150.0),),
                    exchange_ts_ms=t0_ms + 3_605_000,
                    recv_ns=t0_ns + 3_605_000_000_000,
                    seq=5,
                ),
            ]

            async def _drive() -> None:
                for ev in events:
                    await bus.publish(ev)

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop is not None and loop.is_running():
                # Inside an active ASGI loop (e.g., FastAPI endpoint): run in synchronous helper thread
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(lambda: asyncio.run(_drive())).result()
            else:
                asyncio.run(_drive())

            scorecard = strat.build_dmm_scorecard(bus=bus)
            eq = portfolio.snapshot_equity(recv_ns=t0_ns + 3_605_000_000_000, bus=bus, persist=False)
            portfolio.assert_double_entry_invariant()

            # Also expose a clean reference-book snapshot on the canonical 60/70/90 ladder for UI/CLI inspection
            ref_book = L2OrderBook(inst.market_id, Venue.KALSHI)
            ref_book.apply_snapshot(events[0])  # type: ignore[arg-type]
            ref_eval = LipOptimalPlacementEngine.compute_lip_reference_prices(
                ref_book, lip_params, our_clip_contracts=clip
            )
            ref_plan = LipOptimalPlacementEngine.evaluate_complete_set_rebate_quotes(
                ref_book, lip_params, regime=regime, clip_contracts=clip
            )

            return {
                "bankroll_usd": safe_bankroll,
                "clip_contracts": clip,
                "regime": regime.value,
                "lip_evaluation": {
                    "pair_id": ref_eval.pair_id,
                    "target_size_contracts": ref_eval.target_size_contracts,
                    "ref_depth_threshold_contracts": ref_eval.ref_depth_threshold_contracts,
                    "best_yes_bid_cents": ref_eval.best_yes_bid_cents,
                    "best_yes_ask_cents": ref_eval.best_yes_ask_cents,
                    "ref_yes_bid_cents": ref_eval.ref_yes_bid_cents,
                    "ref_yes_ask_cents": ref_eval.ref_yes_ask_cents,
                    "ref_no_bid_cents": ref_eval.ref_no_bid_cents,
                    "queue_shield_contracts_yes_bid": ref_eval.queue_shield_contracts_yes_bid,
                    "queue_shield_contracts_no_bid": ref_eval.queue_shield_contracts_no_bid,
                    "est_lip_credit_per_hour_usd": ref_eval.est_lip_credit_per_hour_usd,
                    "est_lip_share_pct": ref_eval.est_lip_share_pct,
                },
                "quote_plan": {
                    "bid_yes_cents": ref_plan.bid_yes_cents,
                    "bid_no_cents": ref_plan.bid_no_cents,
                    "implied_yes_ask_cents": ref_plan.implied_yes_ask_cents,
                    "complete_set_cost_cents": ref_plan.complete_set_cost_cents,
                    "gross_locked_spread_cents": ref_plan.gross_locked_spread_cents,
                    "maker_fee_roundtrip_cents": ref_plan.maker_fee_roundtrip_cents,
                    "taker_fee_rebate_roundtrip_cents": ref_plan.taker_fee_rebate_roundtrip_cents,
                    "lip_stipend_equiv_cents": ref_plan.lip_stipend_equiv_cents,
                    "expected_adverse_selection_cents": ref_plan.expected_adverse_selection_cents,
                    "net_roundtrip_edge_cents": ref_plan.net_roundtrip_edge_cents,
                    "net_single_leg_edge_cents": ref_plan.net_single_leg_edge_cents,
                    "lip_yes_weight": ref_plan.lip_yes_weight,
                    "lip_no_weight": ref_plan.lip_no_weight,
                    "rationale": ref_plan.rationale,
                },
                "backtest_summary": {
                    "initial_cash_usd": round(safe_bankroll, 2),
                    "ending_cash_usd": round(eq.total_cash_usd, 4),
                    "trading_realized_pnl_usd": round(eq.net_realized_pnl_usd, 4),
                    "cumulative_fees_usd": round(eq.cumulative_fees_usd, 4),
                    "accrued_lip_usd": scorecard.est_cumulative_lip_usd,
                    "accrued_taker_rebates_usd": scorecard.est_cumulative_rebates_usd,
                    "total_net_profit_with_incentives_usd": scorecard.net_realized_plus_mtm_pnl_usd,
                    "double_entry_balanced": True,
                },
                "dmm_scorecard": {
                    "two_sided_uptime_pct": scorecard.two_sided_uptime_pct,
                    "median_quoted_spread_cents": scorecard.median_quoted_spread_cents,
                    "total_maker_fills": scorecard.total_maker_fills,
                    "total_contracts_filled": scorecard.total_contracts_filled,
                    "cancel_to_fill_ratio": scorecard.cancel_to_fill_ratio,
                    "vpin_toxic_pulls": scorecard.vpin_toxic_pulls,
                    "queue_shielded_quote_pct": scorecard.queue_shielded_quote_pct,
                    "mean_markout_10s_cents": scorecard.mean_markout_10s_cents,
                    "mean_markout_5m_cents": scorecard.mean_markout_5m_cents,
                    "dmm_application_ready": scorecard.dmm_application_ready,
                    "readiness_notes": scorecard.readiness_notes,
                },
            }
        finally:
            store.close()


def build_default_lip_maker_snapshot(
    bankroll_usd: float = 10_000.0,
    target_size_contracts: float = 1_000.0,
    daily_pool_usd: float = 180.0,
    regime: str = "KALSHI_CLIFF_COMBO_LEG",
) -> Dict[str, Any]:
    """Safe, sanitized JSON snapshot builder for `/api/lip-maker` and `run_cockpit.py lip-backtest`."""
    try:
        parsed_regime = MakerRebateRegime(regime.strip().upper())
    except ValueError:
        parsed_regime = MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG
    return run_lip_rebate_backtest_demo(
        bankroll_usd=max(50.0, float(bankroll_usd)),
        target_size_contracts=max(100.0, min(20_000.0, float(target_size_contracts))),
        daily_pool_usd=max(0.0, float(daily_pool_usd)),
        regime=parsed_regime,
    )
