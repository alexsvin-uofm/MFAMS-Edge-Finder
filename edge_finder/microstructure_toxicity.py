# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // MICROSTRUCTURE TOXICITY & COMPLETENESS    ·░▒▓ ║
# ║ ──── VPIN (BVC) · Slate Sum-to-100c & Butterfly · Dispersion & ZQ  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Microstructure Flow Toxicity, Multi-Strike Completeness & Spillover Engines.

Implements Wave 2 Milestone M3 across three institutional market-making modules:
  1. **VPIN Flow-Toxicity Engine (`VpinToxicityEngine`)**:
     - Exact Easley, López de Prado & O'Hara (2012) Volume-Synchronized Probability
       of Informed Trading (`VPIN`) using Bulk Volume Classification (`BVC`), plus
       `"direct_aggressor"` and `"blended"` wire classification modes.
     - Trade splitting across fixed volume buckets `V_bar`, inter-bucket `delta_P`
       tracking, zero/constant `sigma_dp` guarding, warmup empirical CDF priors,
       dynamic Logit spread widening (`spread_multiplier`), and quote-pull signals.
  2. **Multi-Strike Completeness & Butterfly Scanner (`MultiStrikeCompletenessScanner`)**:
     - Evaluates `EventSlateState` mutually-exclusive complete-set Dutch books
       (`sum(YES_ask) < 100c - fees` and `sum(YES_bid) > 100c + fees`) using exact
       per-leg `FeeEngine.maker_fee_usd` schedules.
     - Detects negative implied density, threshold monotonicity inversions, and
       general non-uniform 3-strike butterfly convexity violations (`B < 0`).
  3. **Spillover Dispersion & CME `ZQ` FOMC Jump Engine (`SpilloverDispersionAndFomcEngine`)**:
     - Cboe Implied Correlation (`rho_imp`), correlation risk premium (`CRP`), and
       single-stock idiosyncratic earnings variance isolation (`sigma_idio^2`).
     - CME FedWatch `ZQ` 30-Day Fed Funds futures FOMC meeting-date jump and
       discrete move probability extraction.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

from .alpha_models import BinaryMakerQuote, clamp_prob, logit, sigmoid, std_norm_cdf
from .fastcore_bridge import create_fast_vpin_ring, fast_vpin_bvc_eval
from .models import (
    FeeEngine,
    L2SnapshotEvent,
    MarketInstrument,
    OrderSide,
    TradePrintEvent,
    Venue,
)
from .orderbook import EventSlateState, SingleMarketState


# ══════════════════════════════════════════════════════════════════════════════
# 1. FROZEN JSON-SAFE RESULT DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class VpinBucket:
    """One completed fixed-volume VPIN bucket with classified buy/sell volumes."""

    bucket_index: int
    volume: float
    buy_volume: float
    sell_volume: float
    imbalance: float
    price_open: float
    price_close: float


@dataclass(frozen=True)
class VpinEvaluation:
    """Rolling VPIN toxicity state, empirical percentile, and quoting directive."""

    vpin: float
    vpin_cdf: float
    alert_level: str
    spread_multiplier: float
    should_pull_quotes: bool
    bucket_count: int
    window_n: int
    sigma_dp: float
    classification_mode: str


@dataclass(frozen=True)
class SlateCompletenessSignal:
    """Mutually-exclusive EventSlateState complete-set or density anomaly signal."""

    slate_id: str
    arbitrage_type: str
    leg_count: int
    sum_yes_asks_cents: Optional[float]
    sum_yes_bids_cents: Optional[float]
    sum_yes_mids_cents: Optional[float]
    total_fees_cents: float
    gross_edge_cents: float
    net_edge_cents: float
    executable_contracts: float
    is_arbitrage: bool
    rationale: str


@dataclass(frozen=True)
class ButterflyViolationSignal:
    """Multi-strike threshold monotonicity, density, or butterfly convexity signal."""

    violation_type: str
    market_ids: Tuple[str, ...]
    strikes: Tuple[float, ...]
    prices_cents: Tuple[float, ...]
    violation_cents: float
    net_edge_cents: float
    executable_contracts: float
    rationale: str


# ══════════════════════════════════════════════════════════════════════════════
# 2. VPIN FLOW-TOXICITY ENGINE (EASLEY, LOPEZ DE PRADO & O'HARA 2012)
# ══════════════════════════════════════════════════════════════════════════════


class VpinToxicityEngine:
    """
    Volume-Synchronized Probability of Informed Trading (`VPIN`) toxicity engine.

    Supports:
      * `"bvc"`: Bulk Volume Classification `V_buy = V_bar * Phi(delta_P / sigma_dp)`.
      * `"direct_aggressor"`: Wire taker-side volume attribution (falls back to BVC when missing).
      * `"blended"`: Convex combination `w * V_direct + (1 - w) * V_bvc`.
    """

    VALID_MODES = ("bvc", "direct_aggressor", "blended")

    def __init__(
        self,
        bucket_volume: float = 500.0,
        window_n: int = 10,
        classification_mode: str = "bvc",
        aggressor_weight: float = 0.5,
        cdf_history_size: int = 250,
        min_cdf_history: Optional[int] = None,
        widen_cdf: float = 0.90,
        pull_cdf: float = 0.95,
        widen_raw: float = 0.55,
        pull_raw: float = 0.70,
        sigma_floor: float = 1e-4,
    ) -> None:
        if not math.isfinite(bucket_volume) or not (1e-3 <= float(bucket_volume) <= 1e12):
            raise ValueError(
                f"bucket_volume must be finite and in [1e-3, 1e12], got {bucket_volume}"
            )
        if not (1 <= int(window_n) <= 10_000):
            raise ValueError(f"window_n must be in [1, 10000], got {window_n}")
        mode = str(classification_mode).strip().lower()
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"classification_mode must be one of {self.VALID_MODES}, got {classification_mode!r}"
            )
        if not (0.0 <= aggressor_weight <= 1.0):
            raise ValueError(f"aggressor_weight must be in [0, 1], got {aggressor_weight}")
        if not (1 <= int(cdf_history_size) <= 1_000_000):
            raise ValueError(f"cdf_history_size must be in [1, 1000000], got {cdf_history_size}")
        if min_cdf_history is not None and not (1 <= int(min_cdf_history) <= 100_000):
            raise ValueError(f"min_cdf_history must be in [1, 100000], got {min_cdf_history}")
        if not math.isfinite(sigma_floor) or not (1e-12 <= float(sigma_floor) <= 1e9):
            raise ValueError(
                f"sigma_floor must be finite and in [1e-12, 1e9], got {sigma_floor}"
            )

        self.bucket_volume = float(bucket_volume)
        self.window_n = int(window_n)
        self.classification_mode = mode
        self.aggressor_weight = float(aggressor_weight)
        self.cdf_history_size = int(cdf_history_size)
        self.min_cdf_history = (
            int(min_cdf_history) if min_cdf_history is not None else max(10, self.window_n)
        )
        self.widen_cdf = float(widen_cdf)
        self.pull_cdf = float(pull_cdf)
        self.widen_raw = float(widen_raw)
        self.pull_raw = float(pull_raw)
        self.sigma_floor = float(sigma_floor)
        self._max_retained_buckets: int = max(2_048, self.window_n * 8)

        self._ring = create_fast_vpin_ring(
            bucket_volume=self.bucket_volume,
            window_n=self.window_n,
            classification_mode=self.classification_mode,
            aggressor_weight=self.aggressor_weight,
            cdf_history_size=self.cdf_history_size,
            min_cdf_history=self.min_cdf_history,
            sigma_floor=self.sigma_floor,
            ring_capacity=self._max_retained_buckets,
        )

    @property
    def _total_buckets_completed(self) -> int:
        return int(self._ring.total_buckets_completed)

    @property
    def current_bucket_volume(self) -> float:
        """Returns accumulated volume inside the currently open partial VPIN bucket."""
        return float(self._ring.current_bucket_volume)

    @property
    def buckets(self) -> List[VpinBucket]:
        """Returns a copy of all retained completed classified VPIN buckets."""
        return [VpinBucket(*b) for b in self._ring.buckets()]

    @property
    def completed_buckets(self) -> List[VpinBucket]:
        """Alias returning all retained completed classified VPIN buckets."""
        return self.buckets

    @property
    def history(self) -> List[float]:
        """Returns a copy of trailing historical VPIN observations."""
        return list(self._ring.history())

    @staticmethod
    def _normalize_aggressor(aggressor_side: Optional[Union[str, OrderSide, int, float]]) -> Optional[str]:
        if aggressor_side is None:
            return None
        if isinstance(aggressor_side, OrderSide):
            return "BUY" if aggressor_side == OrderSide.YES else "SELL"
        if isinstance(aggressor_side, (int, float)) and not isinstance(aggressor_side, bool):
            if aggressor_side > 0:
                return "BUY"
            if aggressor_side < 0:
                return "SELL"
            return None
        token = str(aggressor_side).strip().upper()
        if token in ("BUY", "B", "YES", "+1", "1"):
            return "BUY"
        if token in ("SELL", "S", "NO", "-1"):
            return "SELL"
        return None

    @staticmethod
    def spread_multiplier_from_cdf(vpin_cdf: float) -> float:
        """
        Exact dynamic Logit spread multiplier:
            spread_multiplier = min(3.5, 1.0 + max(0.0, (vpin_cdf - 0.70) * 5.0))
        """
        if not math.isfinite(vpin_cdf):
            return 1.0
        raw = 1.0 + max(0.0, (float(vpin_cdf) - 0.70) * 5.0)
        return round(min(3.5, raw), 6)

    @staticmethod
    def widen_logit_quotes(
        quote: BinaryMakerQuote,
        spread_multiplier: float,
    ) -> BinaryMakerQuote:
        """
        Widens a `BinaryMakerQuote` symmetrically around `reservation_yes_cents` in
        logit space by `spread_multiplier >= 1.0`, preserving `[1.0, 99.0]` tick bounds.
        """
        mult = float(spread_multiplier) if math.isfinite(spread_multiplier) else 1.0
        if mult <= 1.0 + 1e-12:
            return quote

        r_prob = clamp_prob(quote.reservation_yes_cents / 100.0, 0.005)
        b_prob = clamp_prob(quote.bid_yes_cents / 100.0, 0.005)
        a_prob = clamp_prob(quote.ask_yes_cents / 100.0, 0.005)

        r_x = logit(r_prob)
        half_bid_x = max(1e-4, r_x - logit(b_prob)) * mult
        half_ask_x = max(1e-4, logit(a_prob) - r_x) * mult

        new_bid = round(max(1.0, min(98.0, sigmoid(r_x - half_bid_x) * 100.0)), 2)
        new_ask = round(min(99.0, max(2.0, sigmoid(r_x + half_ask_x) * 100.0)), 2)
        if new_bid >= new_ask:
            mid = round(0.5 * (new_bid + new_ask), 2)
            new_bid = max(1.0, round(mid - 0.5, 2))
            new_ask = min(99.0, round(mid + 0.5, 2))

        bid_no = round(100.0 - new_ask, 2)
        spread_c = round(new_ask - new_bid, 2)
        merge_edge = round(100.0 - (new_bid + bid_no), 2)

        return BinaryMakerQuote(
            reservation_yes_cents=quote.reservation_yes_cents,
            bid_yes_cents=new_bid,
            ask_yes_cents=new_ask,
            bid_no_cents=bid_no,
            spread_cents=spread_c,
            complete_set_merge_edge_cents=merge_edge,
            dr_as_logit_var=quote.dr_as_logit_var,
        )

    def reset(self) -> None:
        """Clears all ring state, open-bucket accumulators, `last_closed_price`, and history."""
        self._ring.reset()

    def ingest_trade(
        self,
        price: float,
        volume: float,
        aggressor_side: Optional[Union[str, OrderSide, int, float]] = None,
    ) -> List[VpinBucket]:
        """
        Ingests one executed trade `(price, volume, aggressor_side)` into `FastVpinRing`,
        slicing across `bucket_volume` boundaries and returning newly completed `VpinBucket`s.
        """
        px = float(price)
        rem = float(volume)
        norm_side = self._normalize_aggressor(aggressor_side)
        closed_tuples = self._ring.ingest_trade(px, rem, norm_side)
        return [VpinBucket(*t) for t in closed_tuples]

    def ingest_trade_event(self, event: TradePrintEvent) -> List[VpinBucket]:
        """Adapts a normalized `TradePrintEvent` (`OrderSide.YES -> BUY`, `NO -> SELL`)."""
        agg = "BUY" if event.side == OrderSide.YES else "SELL"
        return self.ingest_trade(event.price_cents, event.size, aggressor_side=agg)

    def evaluate(
        self,
        historical_vpins: Optional[Sequence[float]] = None,
    ) -> VpinEvaluation:
        """Evaluates current rolling VPIN, empirical CDF, alert tier, and spread multiplier."""
        hist_arg = list(historical_vpins) if historical_vpins is not None else None
        vpin, vpin_cdf, sigma_dp, bucket_count = self._ring.evaluate(hist_arg)
        spread_mult = self.spread_multiplier_from_cdf(vpin_cdf)

        if vpin_cdf >= self.pull_cdf - 1e-12 or vpin >= self.pull_raw - 1e-12:
            alert_level = "PULL_QUOTES"
            should_pull = True
        elif vpin_cdf >= self.widen_cdf - 1e-12 or vpin >= self.widen_raw - 1e-12:
            alert_level = "WIDEN_SPREADS"
            should_pull = False
        else:
            alert_level = "NORMAL"
            should_pull = False

        return VpinEvaluation(
            vpin=round(float(vpin), 6),
            vpin_cdf=round(float(vpin_cdf), 6),
            alert_level=alert_level,
            spread_multiplier=round(spread_mult, 6),
            should_pull_quotes=should_pull,
            bucket_count=int(bucket_count),
            window_n=self.window_n,
            sigma_dp=round(float(sigma_dp), 6),
            classification_mode=self.classification_mode,
        )

    @classmethod
    def evaluate_trades(
        cls,
        trades: Sequence[Tuple[Any, ...]],
        bucket_volume: float = 500.0,
        window_n: int = 10,
        classification_mode: str = "bvc",
        historical_vpins: Optional[Sequence[float]] = None,
    ) -> Tuple[VpinEvaluation, List[VpinBucket]]:
        """Batch convenience entrypoint returning `(VpinEvaluation, List[VpinBucket])`."""
        engine = cls(
            bucket_volume=bucket_volume,
            window_n=window_n,
            classification_mode=classification_mode,
        )
        for item in trades:
            if len(item) == 2:
                px, vol = item
                agg = None
            elif len(item) >= 3:
                px, vol, agg = item[0], item[1], item[2]
            else:
                continue
            engine.ingest_trade(px, vol, aggressor_side=agg)
        return engine.evaluate(historical_vpins=historical_vpins), engine.buckets


# ══════════════════════════════════════════════════════════════════════════════
# 3. MULTI-STRIKE COMPLETENESS & BUTTERFLY CONVEXITY SCANNER
# ══════════════════════════════════════════════════════════════════════════════


class MultiStrikeCompletenessScanner:
    """
    Structural consistency and arbitrage scanner over `EventSlateState` order books.

    Detects:
      1. `LONG_ALL_YES`: Mutually-exclusive `sum(YES_ask) < 100c - total_fees_cents`.
      2. `SHORT_ALL_YES`: Mutually-exclusive `sum(YES_bid) > 100c + total_fees_cents`.
      3. `NEGATIVE_IMPLIED_DENSITY`: Overround bid sum `> 100c` on mutually-exclusive
         brackets or `p(K_low) < p(K_high)` on ordered threshold strikes.
      4. `MONOTONICITY_INVERSION`: Executable `bid(K_high) - ask(K_low) - fees > 0`.
      5. `BUTTERFLY_CONVEXITY`: Non-uniform convexity / density-slope diagnostic
         `p(K1) - (1 + w)*p(K2) + w*p(K3) < 0` with `w = (K2 - K1)/(K3 - K2)`
         (structural warning on binary threshold curves, not riskless arbitrage).
    """

    @staticmethod
    def _leg_fee_cents(
        leg: SingleMarketState,
        price_cents: float,
        fee_per_leg_cents: float,
        use_kalshi_maker_fees: bool,
        clip_contracts: int,
        use_taker_fees: bool = False,
    ) -> float:
        if fee_per_leg_cents > 0.0:
            return float(fee_per_leg_cents)
        safe_clip = max(1, int(clip_contracts))
        if use_taker_fees:
            return (
                FeeEngine.taker_fee_usd(
                    leg.instrument.venue,
                    price_cents,
                    safe_clip,
                    leg.instrument.as_matched_pair(),
                )
                * 100.0
                / float(safe_clip)
            )
        if use_kalshi_maker_fees:
            return (
                FeeEngine.maker_fee_usd(
                    leg.instrument.venue,
                    price_cents,
                    safe_clip,
                    leg.instrument.as_matched_pair(),
                )
                * 100.0
                / float(safe_clip)
            )
        return 0.0

    @classmethod
    def scan_event_slate(
        cls,
        slate: EventSlateState,
        fee_per_leg_cents: float = 0.0,
        use_kalshi_maker_fees: bool = True,
        clip_contracts: int = 100,
        *,
        walk_vwap_depth: bool = False,
        use_taker_fees: bool = False,
    ) -> Dict[str, Any]:
        """
        Scans an `EventSlateState` for complete-set, implied-density, monotonicity,
        and 3-strike butterfly arbitrage/structural anomalies.
        """
        legs = list(slate.legs.values())
        leg_count = len(legs)
        all_synced = slate.all_synced()

        if leg_count == 0 or not all_synced:
            return {
                "slate_id": slate.slate_id,
                "all_synced": all_synced,
                "mutually_exclusive": slate.mutually_exclusive,
                "leg_count": leg_count,
                "sum_yes_asks_cents": None,
                "sum_yes_bids_cents": None,
                "sum_yes_mids_cents": None,
                "completeness_signals": [],
                "butterfly_violations": [],
                "is_arbitrage": False,
                "best_net_edge_cents": 0.0,
            }

        ask_tops = [leg.book.top_yes_asks(1) for leg in legs]
        bid_tops = [leg.book.top_yes_bids(1) for leg in legs]
        has_all_asks = all(bool(lv) for lv in ask_tops)
        has_all_bids = all(bool(lv) for lv in bid_tops)

        sum_yes_asks: Optional[float] = None
        sum_yes_bids: Optional[float] = None
        sum_yes_mids = slate.sum_yes_mids_cents()

        total_ask_fees = 0.0
        ask_exec_contracts = 0.0
        if has_all_asks:
            if walk_vwap_depth:
                vwaps = [leg.book.walk_vwap(OrderSide.YES, max(1, int(clip_contracts))) for leg in legs]
                if all(v is not None and not v.exhausted_depth for v in vwaps):
                    sum_yes_asks = round(sum(v.vwap_cents for v in vwaps if v is not None), 4)
                    ask_exec_contracts = min(v.filled_contracts for v in vwaps if v is not None)
                    total_ask_fees = round(
                        sum(
                            cls._leg_fee_cents(
                                leg,
                                v.vwap_cents,  # type: ignore[union-attr]
                                fee_per_leg_cents,
                                use_kalshi_maker_fees,
                                clip_contracts,
                                use_taker_fees=use_taker_fees,
                            )
                            for leg, v in zip(legs, vwaps)
                        ),
                        6,
                    )
            else:
                sum_yes_asks = round(sum(lv[0][0] for lv in ask_tops), 4)
                ask_exec_contracts = min(lv[0][1] for lv in ask_tops)
                total_ask_fees = round(
                    sum(
                        cls._leg_fee_cents(
                            leg,
                            lv[0][0],
                            fee_per_leg_cents,
                            use_kalshi_maker_fees,
                            clip_contracts,
                            use_taker_fees=use_taker_fees,
                        )
                        for leg, lv in zip(legs, ask_tops)
                    ),
                    6,
                )

        total_bid_fees = 0.0
        bid_exec_contracts = 0.0
        if has_all_bids:
            sum_yes_bids = round(sum(lv[0][0] for lv in bid_tops), 4)
            bid_exec_contracts = min(lv[0][1] for lv in bid_tops)
            total_bid_fees = round(
                sum(
                    cls._leg_fee_cents(
                        leg,
                        lv[0][0],
                        fee_per_leg_cents,
                        use_kalshi_maker_fees,
                        clip_contracts,
                        use_taker_fees=use_taker_fees,
                    )
                    for leg, lv in zip(legs, bid_tops)
                ),
                6,
            )

        completeness_signals: List[SlateCompletenessSignal] = []
        butterfly_violations: List[ButterflyViolationSignal] = []

        # 1. Mutually-exclusive complete-set arbitrage & residual density checks
        if slate.mutually_exclusive and leg_count >= 2:
            if sum_yes_asks is not None:
                gross_long = round(100.0 - sum_yes_asks, 4)
                net_long = round(gross_long - total_ask_fees, 4)
                if sum_yes_asks < 100.0 - total_ask_fees - 1e-9:
                    completeness_signals.append(
                        SlateCompletenessSignal(
                            slate_id=slate.slate_id,
                            arbitrage_type="LONG_ALL_YES",
                            leg_count=leg_count,
                            sum_yes_asks_cents=sum_yes_asks,
                            sum_yes_bids_cents=sum_yes_bids,
                            sum_yes_mids_cents=sum_yes_mids,
                            total_fees_cents=round(total_ask_fees, 4),
                            gross_edge_cents=gross_long,
                            net_edge_cents=net_long,
                            executable_contracts=round(ask_exec_contracts, 4),
                            is_arbitrage=True,
                            rationale=(
                                f"Long-all-YES Dutch book: sum(YES_ask)={sum_yes_asks:.2f}c "
                                f"+ fees={total_ask_fees:.4f}c < 100.00c"
                            ),
                        )
                    )

            if sum_yes_bids is not None:
                gross_short = round(sum_yes_bids - 100.0, 4)
                net_short = round(gross_short - total_bid_fees, 4)
                if sum_yes_bids > 100.0 + total_bid_fees + 1e-9:
                    completeness_signals.append(
                        SlateCompletenessSignal(
                            slate_id=slate.slate_id,
                            arbitrage_type="SHORT_ALL_YES",
                            leg_count=leg_count,
                            sum_yes_asks_cents=sum_yes_asks,
                            sum_yes_bids_cents=sum_yes_bids,
                            sum_yes_mids_cents=sum_yes_mids,
                            total_fees_cents=round(total_bid_fees, 4),
                            gross_edge_cents=gross_short,
                            net_edge_cents=net_short,
                            executable_contracts=round(bid_exec_contracts, 4),
                            is_arbitrage=True,
                            rationale=(
                                f"Short-all-YES / Mint-and-sell Dutch book: sum(YES_bid)={sum_yes_bids:.2f}c "
                                f"- fees={total_bid_fees:.4f}c > 100.00c"
                            ),
                        )
                    )
                elif sum_yes_bids > 100.0 + 1e-9:
                    completeness_signals.append(
                        SlateCompletenessSignal(
                            slate_id=slate.slate_id,
                            arbitrage_type="NEGATIVE_IMPLIED_DENSITY",
                            leg_count=leg_count,
                            sum_yes_asks_cents=sum_yes_asks,
                            sum_yes_bids_cents=sum_yes_bids,
                            sum_yes_mids_cents=sum_yes_mids,
                            total_fees_cents=round(total_bid_fees, 4),
                            gross_edge_cents=gross_short,
                            net_edge_cents=net_short,
                            executable_contracts=round(bid_exec_contracts, 4),
                            is_arbitrage=False,
                            rationale=(
                                f"Bid sum overround {sum_yes_bids:.2f}c > 100.00c (negative residual density, "
                                f"absorbed by fees={total_bid_fees:.4f}c)"
                            ),
                        )
                    )

        # 2. Strike-ordered threshold monotonicity & butterfly convexity (non-mutually-exclusive)
        strike_legs = [
            leg for leg in legs if leg.instrument.strike_floor is not None and leg.book.mid_yes_cents is not None
        ]
        strike_legs.sort(key=lambda lg: float(lg.instrument.strike_floor))

        if not slate.mutually_exclusive and len(strike_legs) >= 2:
            for i in range(len(strike_legs)):
                lg_lo = strike_legs[i]
                k_lo = float(lg_lo.instrument.strike_floor)
                mid_lo = float(lg_lo.book.mid_yes_cents)
                asks_lo = lg_lo.book.top_yes_asks(1)

                for j in range(i + 1, len(strike_legs)):
                    lg_hi = strike_legs[j]
                    k_hi = float(lg_hi.instrument.strike_floor)
                    if k_hi <= k_lo + 1e-12:
                        continue
                    mid_hi = float(lg_hi.book.mid_yes_cents)
                    bids_hi = lg_hi.book.top_yes_bids(1)

                    if asks_lo and bids_hi:
                        ask_lo, sz_lo = asks_lo[0]
                        bid_hi, sz_hi = bids_hi[0]
                        pair_fees = cls._leg_fee_cents(
                            lg_lo, ask_lo, fee_per_leg_cents, use_kalshi_maker_fees, clip_contracts
                        ) + cls._leg_fee_cents(
                            lg_hi, bid_hi, fee_per_leg_cents, use_kalshi_maker_fees, clip_contracts
                        )
                        net_inv = round((bid_hi - ask_lo) - pair_fees, 4)
                        if net_inv > 1e-9:
                            butterfly_violations.append(
                                ButterflyViolationSignal(
                                    violation_type="MONOTONICITY_INVERSION",
                                    market_ids=(lg_lo.instrument.market_id, lg_hi.instrument.market_id),
                                    strikes=(k_lo, k_hi),
                                    prices_cents=(ask_lo, bid_hi),
                                    violation_cents=round(bid_hi - ask_lo, 4),
                                    net_edge_cents=net_inv,
                                    executable_contracts=round(min(sz_lo, sz_hi), 4),
                                    rationale=(
                                        f"Executable threshold inversion: sell K={k_hi} @ {bid_hi:.2f}c "
                                        f"and buy K={k_lo} @ {ask_lo:.2f}c (net +{net_inv:.4f}c)"
                                    ),
                                )
                            )
                            continue

                    if mid_hi > mid_lo + 1e-9:
                        viol = round(mid_hi - mid_lo, 4)
                        butterfly_violations.append(
                            ButterflyViolationSignal(
                                violation_type="NEGATIVE_IMPLIED_DENSITY",
                                market_ids=(lg_lo.instrument.market_id, lg_hi.instrument.market_id),
                                strikes=(k_lo, k_hi),
                                prices_cents=(round(mid_lo, 4), round(mid_hi, 4)),
                                violation_cents=viol,
                                net_edge_cents=0.0,
                                executable_contracts=0.0,
                                rationale=(
                                    f"Negative discrete density d = p({k_lo}) - p({k_hi}) = -{viol:.2f}c < 0"
                                ),
                            )
                        )

        if not slate.mutually_exclusive and len(strike_legs) >= 3:
            for idx in range(len(strike_legs) - 2):
                lg1, lg2, lg3 = strike_legs[idx], strike_legs[idx + 1], strike_legs[idx + 2]
                k1 = float(lg1.instrument.strike_floor)
                k2 = float(lg2.instrument.strike_floor)
                k3 = float(lg3.instrument.strike_floor)
                if k2 <= k1 + 1e-12 or k3 <= k2 + 1e-12:
                    continue

                p1 = float(lg1.book.mid_yes_cents)
                p2 = float(lg2.book.mid_yes_cents)
                p3 = float(lg3.book.mid_yes_cents)
                w = (k2 - k1) / (k3 - k2)
                butterfly_cost = p1 - (1.0 + w) * p2 + w * p3
                if butterfly_cost < -1e-9:
                    viol = round(-butterfly_cost, 4)
                    butterfly_violations.append(
                        ButterflyViolationSignal(
                            violation_type="BUTTERFLY_CONVEXITY",
                            market_ids=(
                                lg1.instrument.market_id,
                                lg2.instrument.market_id,
                                lg3.instrument.market_id,
                            ),
                            strikes=(k1, k2, k3),
                            prices_cents=(round(p1, 4), round(p2, 4), round(p3, 4)),
                            violation_cents=viol,
                            net_edge_cents=0.0,
                            executable_contracts=0.0,
                            rationale=(
                                f"Structural convexity/density-slope anomaly on binary threshold "
                                f"contracts (not riskless arbitrage) at ({k1:g}, {k2:g}, {k3:g}) "
                                f"w={w:.4f}: B={butterfly_cost:.4f}c < 0"
                            ),
                        )
                    )

        true_completeness_arb_types = {"LONG_ALL_YES", "SHORT_ALL_YES"}
        true_butterfly_arb_types = {"MONOTONICITY_INVERSION"}
        is_arb = any(
            s.is_arbitrage and s.arbitrage_type in true_completeness_arb_types
            for s in completeness_signals
        ) or any(
            v.violation_type in true_butterfly_arb_types and v.net_edge_cents > 0.0
            for v in butterfly_violations
        )
        edge_candidates = [
            s.net_edge_cents
            for s in completeness_signals
            if s.is_arbitrage and s.arbitrage_type in true_completeness_arb_types
        ] + [
            v.net_edge_cents
            for v in butterfly_violations
            if v.violation_type in true_butterfly_arb_types and v.net_edge_cents > 0.0
        ]
        best_net_edge = round(max(edge_candidates), 4) if edge_candidates else 0.0

        return {
            "slate_id": slate.slate_id,
            "all_synced": all_synced,
            "mutually_exclusive": slate.mutually_exclusive,
            "leg_count": leg_count,
            "sum_yes_asks_cents": sum_yes_asks,
            "sum_yes_bids_cents": sum_yes_bids,
            "sum_yes_mids_cents": sum_yes_mids,
            "completeness_signals": [asdict(s) for s in completeness_signals],
            "butterfly_violations": [asdict(v) for v in butterfly_violations],
            "is_arbitrage": is_arb,
            "best_net_edge_cents": best_net_edge,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 4. SPILLOVER DISPERSION & CME ZQ FOMC JUMP EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════


class SpilloverDispersionAndFomcEngine:
    """
    Cross-asset spillover fair-value extractors for higher bankroll tiers (`>=$25k`/`>=$75k`):
      * ETF-vs-single-name earnings dispersion (`rho_imp`, `corr_risk_premium`, `sigma_idio`).
      * CME Fed Funds (`ZQ`) FOMC meeting-date jump and discrete move probability chain.
    """

    @staticmethod
    def evaluate_etf_earnings_dispersion(
        index_iv: float,
        weights: Sequence[float],
        constituent_ivs: Sequence[float],
        realized_corr: float,
        target_ticker_iv: float,
        target_beta: float,
    ) -> Dict[str, Any]:
        """
        Computes Cboe Implied Correlation `rho_imp` and isolates idiosyncratic earnings
        variance `sigma_idio^2 = max(0, target_ticker_iv^2 - target_beta^2 * index_iv^2)`.
        """
        if len(weights) != len(constituent_ivs) or len(weights) < 2:
            raise ValueError(
                "weights and constituent_ivs must have equal length >= 2."
            )
        idx_iv = float(index_iv)
        tgt_iv = float(target_ticker_iv)
        r_corr = float(realized_corr)
        beta = float(target_beta)
        if (
            not math.isfinite(idx_iv)
            or idx_iv < 0.0
            or not math.isfinite(tgt_iv)
            or tgt_iv < 0.0
            or not math.isfinite(r_corr)
            or not math.isfinite(beta)
        ):
            raise ValueError("Dispersion inputs must be finite with non-negative volatilities.")

        w_list = [float(w) for w in weights]
        iv_list = [float(s) for s in constituent_ivs]
        if any(not math.isfinite(w) or w < 0.0 for w in w_list):
            raise ValueError("All constituent weights must be finite and non-negative.")
        if any(not math.isfinite(s) or s < 0.0 for s in iv_list):
            raise ValueError("All constituent IVs must be finite and non-negative.")

        sum_w = sum(w_list)
        if not math.isfinite(sum_w) or sum_w <= 0.0:
            raise ValueError("weights must have positive sum")
        if abs(sum_w - 1.0) > 1e-9:
            w_list = [w / sum_w for w in w_list]

        sum_w_sigma = sum(w * s for w, s in zip(w_list, iv_list))
        sum_w2_s2 = sum((w * s) ** 2 for w, s in zip(w_list, iv_list))
        idx_var = idx_iv ** 2
        denom = (sum_w_sigma ** 2) - sum_w2_s2

        rho_imp_raw = 0.0 if denom <= 1e-12 else (idx_var - sum_w2_s2) / denom
        rho_imp = max(-1.0, min(1.0, rho_imp_raw))
        corr_rp = rho_imp - r_corr

        target_var = tgt_iv ** 2
        sys_var = (beta ** 2) * idx_var
        sigma_idio_sq = max(0.0, target_var - sys_var)
        sigma_idio = math.sqrt(sigma_idio_sq)
        idio_share = (sigma_idio_sq / target_var) if target_var > 1e-12 else 0.0

        if corr_rp > 0.05 and idio_share >= 0.40:
            signal = "SELL_INDEX_CORR_BUY_SINGLE_IDIO"
        elif idio_share >= 0.50:
            signal = "ISOLATE_IDIO_EARNINGS_VOL"
        else:
            signal = "NEUTRAL"

        return {
            "index_iv": round(idx_iv, 6),
            "index_variance": round(idx_var, 6),
            "rho_imp": round(rho_imp, 6),
            "rho_imp_raw": round(rho_imp_raw, 6),
            "realized_corr": round(r_corr, 6),
            "corr_risk_premium": round(corr_rp, 6),
            "target_ticker_iv": round(tgt_iv, 6),
            "target_beta": round(beta, 6),
            "systematic_variance": round(sys_var, 6),
            "sigma_idio_sq": round(sigma_idio_sq, 6),
            "sigma_idio": round(sigma_idio, 6),
            "idio_variance_share": round(idio_share, 6),
            "dispersion_signal": signal,
        }

    @staticmethod
    def extract_cme_zq_fomc_jump(
        zq_price: float,
        effr_start_pct: float,
        total_days_in_month: int,
        days_before_effective: int,
        move_size_bps: float = 25.0,
    ) -> Dict[str, Any]:
        """
        Exact CME FedWatch `ZQ` day-count chain:
            effr_avg = 100.0 - zq_price
            M = days_before_effective
            N = total_days_in_month - M
            effr_end = ((M + N) * effr_avg - M * effr_start_pct) / N
            implied_jump_bps = (effr_end - effr_start_pct) * 100.0
            prob_move = implied_jump_bps / move_size_bps
        """
        zq = float(zq_price)
        start_pct = float(effr_start_pct)
        move_bps = float(move_size_bps)
        d_total = int(total_days_in_month)
        m_days = int(days_before_effective)
        n_days = d_total - m_days

        if not math.isfinite(zq) or zq <= 0.0 or zq > 100.0:
            raise ValueError(f"zq_price must be in (0, 100], got {zq_price}")
        if not math.isfinite(start_pct) or start_pct < 0.0:
            raise ValueError(f"effr_start_pct must be finite and >= 0, got {effr_start_pct}")
        if d_total <= 0 or m_days < 0 or n_days <= 0:
            raise ValueError(
                f"Invalid day counts: total_days_in_month={d_total}, days_before_effective={m_days}, N={n_days}"
            )
        if not math.isfinite(move_bps) or move_bps <= 0.0:
            raise ValueError(f"move_size_bps must be finite and > 0, got {move_size_bps}")

        effr_avg = 100.0 - zq
        effr_end = ((m_days + n_days) * effr_avg - m_days * start_pct) / float(n_days)
        implied_jump_bps = (effr_end - start_pct) * 100.0
        prob_move = implied_jump_bps / move_bps

        sign = -1 if implied_jump_bps < 0.0 else 1
        h = abs(implied_jump_bps) / move_bps
        k = int(math.floor(h + 1e-12))
        alpha = max(0.0, min(1.0, h - k))

        step_num: Union[int, float] = (
            int(round(move_bps)) if abs(move_bps - round(move_bps)) < 1e-9 else round(move_bps, 4)
        )
        move_lo = sign * step_num * k if k > 0 else 0
        move_hi = sign * step_num * (k + 1)

        def _fmt_bps(val: Union[int, float]) -> str:
            return "0bps" if val == 0 else (f"+{val}bps" if val > 0 else f"{val}bps")

        if alpha <= 1e-9:
            move_probs = {_fmt_bps(move_lo): 1.0}
        else:
            move_probs = {
                _fmt_bps(move_lo): round(1.0 - alpha, 6),
                _fmt_bps(move_hi): round(alpha, 6),
            }

        return {
            "zq_price": round(zq, 4),
            "effr_start_pct": round(start_pct, 6),
            "effr_avg_pct": round(effr_avg, 6),
            "effr_end_pct": round(effr_end, 6),
            "total_days_in_month": d_total,
            "days_before_effective": m_days,
            "days_effective": n_days,
            "move_size_bps": round(move_bps, 4),
            "implied_jump_bps": round(implied_jump_bps, 4),
            "prob_move": round(prob_move, 6),
            "abs_prob_single_move": round(min(1.0, abs(prob_move)), 6),
            "move_probabilities_bps": move_probs,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 5. DEFAULT TOXICITY & SPILLOVER SNAPSHOT HELPER (FOR SERVER & CLI)
# ══════════════════════════════════════════════════════════════════════════════


def build_default_toxicity_snapshot(
    vpin_cdf: Optional[float] = None,
    bucket_volume: float = 500.0,
    zq_price: float = 95.54,
) -> Dict[str, Any]:
    """
    Produces a deterministic, strictly finite JSON-safe snapshot combining VPIN toxicity,
    3-leg EventSlateState completeness, ETF earnings dispersion, and CME `ZQ` jump metrics.
    """
    safe_bucket = (
        max(10.0, float(bucket_volume))
        if bucket_volume is not None and math.isfinite(float(bucket_volume))
        else 500.0
    )
    safe_zq = (
        float(zq_price)
        if zq_price is not None and math.isfinite(float(zq_price)) and 0.0 < float(zq_price) <= 100.0
        else 95.54
    )

    engine = VpinToxicityEngine(bucket_volume=safe_bucket, window_n=5, classification_mode="bvc")
    base_trades: List[Tuple[float, float]] = [
        (50.0, 0.50 * safe_bucket),
        (50.5, 0.50 * safe_bucket),
        (51.5, 1.00 * safe_bucket),
        (52.8, 1.25 * safe_bucket),
        (53.2, 0.75 * safe_bucket),
        (53.0, 1.00 * safe_bucket),
        (52.4, 1.00 * safe_bucket),
    ]
    for px, vol in base_trades:
        engine.ingest_trade(px, vol)

    hist_override: Optional[List[float]] = None
    if vpin_cdf is not None and math.isfinite(float(vpin_cdf)):
        target_cdf = max(0.0, min(1.0, float(vpin_cdf)))
        raw_eval = engine.evaluate()
        base_v = raw_eval.vpin
        n_hist = 1000
        leq_cnt = int(round(target_cdf * n_hist))
        lo_val = max(0.0, base_v - 0.05)
        hi_val = min(1.0, base_v + 0.10) if base_v < 0.99 else 1.01
        hist_override = [lo_val] * leq_cnt + [hi_val] * (n_hist - leq_cnt)

    vpin_eval = engine.evaluate(historical_vpins=hist_override)

    # Demo 3-leg mutually-exclusive slate (sum_asks = 97.0c -> +1.9011c net LONG_ALL_YES)
    slate = EventSlateState(
        slate_id="KXTSA-DEMO-SLATE",
        title="TSA Daily Passengers Mutually-Exclusive Bracket Slate",
        category="COUNTER",
        mutually_exclusive=True,
    )
    leg_specs = [
        ("KXTSA-B1", 22.0, 24.0, 150.0),
        ("KXTSA-B2", 44.0, 46.0, 120.0),
        ("KXTSA-B3", 25.0, 27.0, 200.0),
    ]
    for idx, (ticker, bid_c, ask_c, sz) in enumerate(leg_specs):
        inst = MarketInstrument(
            market_id=ticker,
            kalshi_ticker=ticker,
            title=f"Bracket {idx + 1}",
            category="OTHER",
            slate_id=slate.slate_id,
            venue=Venue.KALSHI,
            mutually_exclusive_slate=True,
        )
        leg_state = slate.add_leg(inst)
        leg_state.book.apply_snapshot(
            L2SnapshotEvent(
                pair_id=ticker,
                venue=Venue.KALSHI,
                yes_bids=((bid_c, sz),),
                yes_asks=((ask_c, sz),),
                exchange_ts_ms=1_763_760_000_000,
                recv_ns=1_000_000_000 + idx,
                seq=1,
            )
        )

    slate_completeness = MultiStrikeCompletenessScanner.scan_event_slate(
        slate, fee_per_leg_cents=0.0, use_kalshi_maker_fees=True, clip_contracts=100
    )

    dispersion_snapshot = SpilloverDispersionAndFomcEngine.evaluate_etf_earnings_dispersion(
        index_iv=0.26,
        weights=[0.50, 0.30, 0.20],
        constituent_ivs=[0.32, 0.28, 0.40],
        realized_corr=0.35,
        target_ticker_iv=0.45,
        target_beta=1.20,
    )

    fomc_zq_snapshot = SpilloverDispersionAndFomcEngine.extract_cme_zq_fomc_jump(
        zq_price=safe_zq,
        effr_start_pct=4.50,
        total_days_in_month=30,
        days_before_effective=18,
        move_size_bps=25.0,
    )

    return {
        "vpin_evaluation": asdict(vpin_eval),
        "slate_completeness": slate_completeness,
        "dispersion_snapshot": dispersion_snapshot,
        "fomc_zq_snapshot": fomc_zq_snapshot,
        "buckets": [asdict(b) for b in engine.buckets],
        "params": {
            "vpin_cdf": vpin_eval.vpin_cdf,
            "bucket_volume": safe_bucket,
            "zq_price": round(safe_zq, 4),
        },
    }
