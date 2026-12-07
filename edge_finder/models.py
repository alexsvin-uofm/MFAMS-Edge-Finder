# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // DOMAIN MODELS & QUADRATIC FEE ENGINE      ·░▒▓ ║
# ║ ──── Normalized L2 Events · Kalshi & Polymarket 2026 Fee Schedules  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Canonical domain dataclasses and exact 2026 exchange fee mathematics.

Why Every Price Is Normalized to the YES Cents Scale (1..99):
-------------------------------------------------------------
Kalshi and Polymarket represent binary $1.00 payout contracts differently on
the wire:
  * Kalshi's legacy orderbook reports resting bids on BOTH the YES leg and the
    NO leg (where a resting NO bid at 43c is economically an offer to sell YES
    at `100 - 43 = 57c`), whereas Kalshi's V2 `use_yes_price: true` flag shifts
    both sides onto a single dollar scale (`"0.5700"`).
  * Polymarket's CLOB quotes separate ERC-1155 token books for the YES token
    and NO token in decimal dollars (`"0.57"`).

To eliminate sign/complement bugs in downstream strategies, adapters translate
all incoming quotes at the boundary into a single invariant scale:
  **YES probability in cents `(0.0, 100.0)`**, where `100.0 cents == $1.00`.

Why Dual Timestamps (`exchange_ts_ms` AND `recv_ns`) Are Mandatory:
-------------------------------------------------------------------
  * `exchange_ts_ms`: Wall-clock epoch milliseconds reported by Kalshi or
    Polymarket servers. Useful for aligning historical archives, but subject to
    inter-exchange NTP clock skew (often 20-150 ms) and coarse ms resolution.
  * `recv_ns`: Captured immediately upon socket read via `time.monotonic_ns()`.
    Monotonic clocks never jump backward during NTP adjustments, giving us an
    uncorrupted local timeline to measure whether Venue A repriced before Venue B.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import time
from typing import Any, Dict, Optional, Tuple


_BOOT_WALL_NS: int = time.time_ns()
_BOOT_MONO_NS: int = time.monotonic_ns()


def monotonic_epoch_ns() -> int:
    """
    Returns strictly-monotonic wall-anchored epoch nanoseconds (`~1.76e18`).

    Anchored once at module import (`_BOOT_WALL_NS`, `_BOOT_MONO_NS`) so live L2
    WebSocket events, external oracle telemetry, `WriteTokenBucketScheduler`,
    `+10s/+5m` markouts, LIP accrual timers, and `ParquetReplayReader` share one
    strictly-monotonic epoch-ns clock domain immune to NTP backward slews.
    """
    return _BOOT_WALL_NS + (time.monotonic_ns() - _BOOT_MONO_NS)


class Venue(str, Enum):
    """Supported prediction-market execution venues."""
    KALSHI = "KALSHI"             # CFTC-regulated USD exchange (api.elections / external-api.kalshi.com)
    POLY_GLOBAL = "POLY_GLOBAL"   # Polygon USDC CLOB (clob.polymarket.com; 2026 Fee Structure V2)
    POLY_US = "POLY_US"           # CFTC-regulated Polymarket US DCM (api.polymarket.us)


class OrderSide(str, Enum):
    """Economic exposure direction on the underlying binary event."""
    YES = "YES"                   # Pays $1.00 if event occurs, $0.00 otherwise
    NO = "NO"                     # Pays $1.00 if event does NOT occur, $0.00 otherwise


class BookSide(str, Enum):
    """Resting side on the unified YES order book."""
    BID = "BID"                   # Resting limit order to BUY YES (equivalently, supply NO)
    ASK = "ASK"                   # Resting limit order to SELL YES (equivalently, buy NO bid complement)


class ExecMode(str, Enum):
    """Paper-execution strategy mode."""
    TWO_LEG_LOCK = "TWO_LEG_LOCK"         # Simultaneous YES_A + NO_B lock guaranteeing $1.00 payout
    SINGLE_LEG_SNIPE = "SINGLE_LEG_SNIPE" # Lift stale laggard leg only; exit passively on convergence


class FidelityTier(str, Enum):
    """
    Data provenance tier governing which strategy classes may legally consume an event.
      * `L2_TICK`: Authoritative WebSocket / Predexon full Level-2 book & sub-second trade stream.
      * `L1_QUOTE`: Top-of-book best bid/ask stream (depth beyond Level-1 unknown).
      * `BAR_1M_SYNTH`: Reconstructed 1-minute bid/ask candlestick bars; strictly forbidden for
        sub-minute lead-lag sniping or FIFO passive maker queue depletion simulations.
    """
    L2_TICK = "L2_TICK"
    L1_QUOTE = "L1_QUOTE"
    BAR_1M_SYNTH = "BAR_1M_SYNTH"


class OrderAction(str, Enum):
    """Order action relative to `OrderSide` (`BUY YES`, `SELL YES`, `BUY NO`, `SELL NO`)."""
    BUY = "BUY"
    SELL = "SELL"


class TimeInForce(str, Enum):
    """Execution time-in-force semantics across simulation and Kalshi Trade API v2."""
    GTC = "GTC"                   # Good-Til-Canceled resting order (paired with post_only for makers)
    IOC = "IOC"                   # Immediate-Or-Cancel aggressive sweep capped at limit_price_cents
    FOK = "FOK"                   # Fill-Or-Kill all-or-nothing sweep


class OrderStatus(str, Enum):
    """Authoritative OMS lifecycle states."""
    PENDING_NEW = "PENDING_NEW"
    RESTING = "RESTING"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


class LiquidityRole(str, Enum):
    """Fee & adverse-selection classification for an individual fill."""
    MAKER = "MAKER"
    TAKER = "TAKER"


class PromotionStage(str, Enum):
    """Four-stage capital deployment gate from offline replay to live Kalshi canary."""
    BACKTEST = "BACKTEST"
    LIVE_SHADOW = "LIVE_SHADOW"
    KALSHI_DEMO = "KALSHI_DEMO"
    MICRO_LIVE_CANARY = "MICRO_LIVE_CANARY"


@dataclass(frozen=True)
class MatchedPair:
    """
    Immutable specification linking one Kalshi market to one Polymarket condition.

    Attributes:
        pair_id: Internal canonical key (e.g., 'NCAAB-MICH-VILL-261121').
        title: Human-readable display label for the UI.
        category: Market vertical ('NCAAB', 'WEATHER', 'MACRO', 'CRYPTO_15M', 'CRYPTO_5M', 'CRYPTO', 'OTHER').
        kalshi_ticker: Exact Kalshi market ticker (e.g., 'KXNCAAMBGAME-...').
        poly_condition_id: Polymarket Gamma/Data condition hex ID.
        poly_yes_token_id: Polymarket CLOB ERC-1155 token ID for the YES outcome.
        poly_no_token_id: Polymarket CLOB ERC-1155 token ID for the NO outcome.
        poly_fee_rate: Polymarket Global V2 quadratic taker rate (0.05 5m/15m Crypto & Weather, 0.03 CBB/Sports, 0.01 Std Crypto).
        kalshi_multiplier: Kalshi series fee multiplier M (default 1.0).
        rule_verified: True ONLY after overtime/cancellation/station settlement parity is confirmed.
        settlement_notes: Audit trail explaining any subtle resolution edge cases.
    """
    pair_id: str
    title: str
    category: str
    kalshi_ticker: str
    poly_condition_id: str
    poly_yes_token_id: str
    poly_no_token_id: str
    poly_fee_rate: float = 0.03
    kalshi_multiplier: float = 1.0
    rule_verified: bool = True
    settlement_notes: str = ""
    close_ts_ms: Optional[int] = None


@dataclass(frozen=True)
class L2SnapshotEvent:
    """
    Full Level-2 book replacement for `(pair_id, venue)` on the unified YES scale.
    Emitted immediately upon WebSocket subscription (`orderbook_snapshot` / `book`)
    and during historical PMXT L2 archive replay.
    """
    pair_id: str
    venue: Venue
    yes_bids: Tuple[Tuple[float, float], ...]   # ((price_cents, contracts), ...)
    yes_asks: Tuple[Tuple[float, float], ...]   # ((price_cents, contracts), ...)
    exchange_ts_ms: int
    recv_ns: int
    seq: Optional[int] = None                   # Kalshi per-subscription monotonic sequence ID
    clock: Optional[int] = None                 # Kalshi Nov 2026 cross-connection market clock
    fidelity: FidelityTier = FidelityTier.L2_TICK


@dataclass(frozen=True)
class L2DeltaEvent:
    """
    Incremental Level-2 price-level update on the unified YES scale.

    Wire Difference Handled via `is_absolute_size`:
      * Polymarket `price_change` sends the NEW total resting size at `price_cents`
        (`is_absolute_size = True`; `new_size == 0.0` deletes the price level).
      * Kalshi `orderbook_delta` sends a signed CHANGE (`delta_fp`, e.g. `-25.00`)
        relative to the prior resting quantity (`is_absolute_size = False`).
    """
    pair_id: str
    venue: Venue
    side: BookSide
    price_cents: float
    new_size: float
    is_absolute_size: bool
    exchange_ts_ms: int
    recv_ns: int
    seq: Optional[int] = None
    clock: Optional[int] = None
    fidelity: FidelityTier = FidelityTier.L2_TICK


@dataclass(frozen=True)
class TradePrintEvent:
    """
    Executed market trade print.
    Crucial for Phase 2 Lead-Lag verification: a genuine information shock on the
    leader venue is accompanied by aggressive executed volume, whereas a widen-only
    quote pull (`size -> 0` with zero trade prints) may just be a maker cancelling.
    """
    pair_id: str
    venue: Venue
    side: OrderSide
    price_cents: float
    size: float
    exchange_ts_ms: int
    recv_ns: int
    trade_id: str = ""
    fidelity: FidelityTier = FidelityTier.L2_TICK


@dataclass(frozen=True)
class MarketInstrument:
    """
    Single-venue or multi-strike slate instrument metadata.
    Allows single-venue Kalshi pods (`KXTSA`, `KXHIGH`, `KXEARNINGS`, `KXBTC`) to
    run natively on `UnifiedEventBus` without requiring synthetic Polymarket token IDs.
    """
    market_id: str
    kalshi_ticker: str
    title: str
    category: str = "OTHER"
    slate_id: Optional[str] = None
    strike_floor: Optional[float] = None
    strike_cap: Optional[float] = None
    venue: Venue = Venue.KALSHI
    kalshi_multiplier: float = 1.0
    poly_fee_rate: float = 0.03
    close_ts_ms: Optional[int] = None
    settlement_ts_ms: Optional[int] = None
    mutually_exclusive_slate: bool = True
    rule_verified: bool = True
    strike_type: str = ""
    tick_size_cents: float = 1.0
    event_ticker: str = ""
    series_ticker: str = ""

    def as_matched_pair(self) -> MatchedPair:
        """Adapter providing `MatchedPair` fee parameters for `FeeEngine` calls."""
        cat_up = self.category.upper()
        eff_poly_rate = (
            FeeEngine.POLY_CRYPTO_15M_FEE_RATE
            if cat_up in ("CRYPTO_15M", "CRYPTO_5M", "CRYPTO_15M_BINARIES")
            and abs(self.poly_fee_rate - 0.03) < 1e-12
            else self.poly_fee_rate
        )
        return MatchedPair(
            pair_id=self.market_id,
            title=self.title,
            category=cat_up if cat_up in ("NCAAB", "WEATHER", "MACRO", "CRYPTO_15M", "CRYPTO_5M", "CRYPTO", "OTHER") else "OTHER",
            kalshi_ticker=self.kalshi_ticker,
            poly_condition_id="",
            poly_yes_token_id="",
            poly_no_token_id="",
            poly_fee_rate=eff_poly_rate,
            kalshi_multiplier=self.kalshi_multiplier,
            rule_verified=self.rule_verified,
            close_ts_ms=self.close_ts_ms,
        )


@dataclass(frozen=True)
class TelemetryEvent:
    """
    Zero-lookahead external sensor / oracle observation injected into `UnifiedEventBus`.

    Anti-Lookahead Invariant:
      `published_ts_ms` MUST be >= `observed_ts_ms`. For example, an airport ASOS METAR
      observation recorded at `:53Z` (`observed_ts_ms`) is only visible on FAA/NWS wires
      at `:57Z-:59Z` (`published_ts_ms`). Backtests sort by `recv_ns` derived from
      `published_ts_ms` + wire jitter, never `observed_ts_ms`.
    """
    pair_id: str
    source: str
    observed_ts_ms: int
    published_ts_ms: int
    recv_ns: int
    payload: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.published_ts_ms < self.observed_ts_ms:
            raise ValueError(
                f"Telemetry lookahead violation on {self.pair_id} ({self.source}): "
                f"published_ts_ms={self.published_ts_ms} < observed_ts_ms={self.observed_ts_ms}"
            )


@dataclass(frozen=True)
class ResolutionEvent:
    """
    Authoritative exchange settlement sweep converting open YES/NO contracts into cash.
    Models post-close resolution lockup (`settlement_ts_ms >= close_ts_ms`) explicitly.
    """
    pair_id: str
    venue: Venue
    outcome_yes: int
    close_ts_ms: int
    settlement_ts_ms: int
    recv_ns: int
    payout_per_contract_usd: float = 1.0
    resolution_source: str = ""

    def __post_init__(self) -> None:
        if self.outcome_yes not in (0, 1):
            raise ValueError(f"outcome_yes must be 0 or 1, got {self.outcome_yes}")
        if self.settlement_ts_ms < self.close_ts_ms:
            raise ValueError(
                f"Resolution settlement_ts_ms ({self.settlement_ts_ms}) < close_ts_ms ({self.close_ts_ms})"
            )


@dataclass(frozen=True)
class OrderIntent:
    """
    Venue-agnostic order submission request routed through `RiskGuardian` -> `BrokerPort`.

    Price Scale Convention:
      `limit_price_cents` (`1..99`) is expressed on the target `side`'s contract scale
      (matching Kalshi Trade API v2 `yes_price` / `no_price` semantics):
        * `BUY YES @ 54c`  -> unified YES `BID @ 54c`
        * `SELL YES @ 99c` -> unified YES `ASK @ 99c` (early exit releasing locked collateral!)
        * `BUY NO @ 43c`   -> unified YES `ASK @ 57c` (`100 - 43`)
        * `SELL NO @ 99c`  -> unified YES `BID @ 1c`  (`100 - 99`)
    """
    client_order_id: str
    strategy_id: str
    pair_id: str
    kalshi_ticker: str
    venue: Venue
    action: OrderAction
    side: OrderSide
    limit_price_cents: float
    contracts: int
    tif: TimeInForce = TimeInForce.GTC
    post_only: bool = True
    order_group_id: Optional[str] = None
    slate_id: Optional[str] = None
    submitted_recv_ns: int = 0
    rationale: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.limit_price_cents) or not (0.1 - 1e-9 <= self.limit_price_cents <= 99.9 + 1e-9):
            raise ValueError(
                f"limit_price_cents must be finite and in [0.1, 99.9], got {self.limit_price_cents}"
            )
        if self.contracts <= 0:
            raise ValueError(f"contracts must be > 0, got {self.contracts}")

    def to_yes_book_level(self) -> Tuple[BookSide, float]:
        """Maps `(action, side, limit_price_cents)` bijectively onto `(BookSide, yes_price_cents)`."""
        p = round(self.limit_price_cents, 2)
        if self.action == OrderAction.BUY and self.side == OrderSide.YES:
            return BookSide.BID, p
        if self.action == OrderAction.SELL and self.side == OrderSide.YES:
            return BookSide.ASK, p
        if self.action == OrderAction.BUY and self.side == OrderSide.NO:
            return BookSide.ASK, round(100.0 - p, 2)
        # OrderAction.SELL and OrderSide.NO
        return BookSide.BID, round(100.0 - p, 2)

    @staticmethod
    def yes_price_to_side_price(side: OrderSide, yes_price_cents: float) -> float:
        """Converts unified YES execution price (`0.1..99.9`) back to `side`-native contract cents."""
        return round(yes_price_cents if side == OrderSide.YES else (100.0 - yes_price_cents), 4)


@dataclass
class OrderRecord:
    """Mutable OMS order state tracked in memory and persisted to SQLite `orders`."""
    order_id: str
    client_order_id: str
    strategy_id: str
    pair_id: str
    kalshi_ticker: str
    venue: Venue
    action: OrderAction
    side: OrderSide
    limit_price_cents: float
    requested_contracts: int
    filled_contracts: int
    remaining_contracts: int
    tif: TimeInForce
    post_only: bool
    status: OrderStatus
    reserved_cash_usd: float
    queue_ahead_contracts: float = 0.0
    order_group_id: Optional[str] = None
    slate_id: Optional[str] = None
    submitted_recv_ns: int = 0
    active_recv_ns: int = 0
    updated_recv_ns: int = 0
    reject_reason: str = ""
    rationale: str = ""
    exact_fee_accrued_usd: float = 0.0
    billed_fee_accrued_usd: float = 0.0

    @property
    def contracts(self) -> int:
        """Convenience alias returning total requested contract quantity."""
        return self.requested_contracts


@dataclass(frozen=True)
class FillRecord:
    """Immutable execution fill persisted to SQLite `fills`."""
    fill_id: str
    order_id: str
    client_order_id: str
    strategy_id: str
    pair_id: str
    venue: Venue
    action: OrderAction
    side: OrderSide
    fill_price_cents: float
    yes_price_cents: float
    contracts: int
    liquidity_role: LiquidityRole
    fee_usd: float
    realized_pnl_delta_usd: float
    fill_recv_ns: int
    markout_10s_cents: Optional[float] = None
    markout_5m_cents: Optional[float] = None


@dataclass
class PositionRecord:
    """Per-`(venue, pair_id, side)` open inventory & cost-basis ledger row."""
    venue: Venue
    pair_id: str
    side: OrderSide
    open_contracts: int = 0
    avg_entry_cents: float = 0.0
    cost_basis_usd: float = 0.0
    realized_pnl_usd: float = 0.0
    fees_paid_usd: float = 0.0
    updated_recv_ns: int = 0


@dataclass(frozen=True)
class EquitySnapshot:
    """Point-in-time portfolio valuation separating settled cash, locked collateral, and MTM equity."""
    recv_ns: int
    total_cash_usd: float
    reserved_order_cash_usd: float
    available_cash_usd: float
    open_cost_basis_usd: float
    unrealized_mtm_pnl_usd: float
    net_realized_pnl_usd: float
    cumulative_fees_usd: float
    total_equity_usd: float


@dataclass(frozen=True)
class ArbitrageQuote:
    """
    Depth-walked, fee-inclusive cross-venue arbitrage evaluation for `clip_contracts`.
    `net_edge_cents > 0` means a guaranteed positive locked payout survives both
    multi-level order-book slippage (VWAP) AND both exchanges' quadratic taker fees.
    """
    pair_id: str
    clip_contracts: int
    leg1_venue: Venue
    leg1_side: OrderSide
    leg1_vwap_cents: float
    leg1_fee_cents: float
    leg2_venue: Venue
    leg2_side: OrderSide
    leg2_vwap_cents: float
    leg2_fee_cents: float
    gross_gap_cents: float
    net_edge_cents: float
    recv_ns: int

    @property
    def total_fee_cents(self) -> float:
        """Combined taker fee drag per paired $1.00 contract in cents."""
        return self.leg1_fee_cents + self.leg2_fee_cents


@dataclass(frozen=True)
class PaperTradeRecord:
    """Immutable record persisted into SQLite `paper_trades` via `LedgerStore`."""
    trade_id: str
    idempotency_key: str
    strategy_id: str
    pair_id: str
    exec_mode: ExecMode
    contracts: int
    leg1_venue: Venue
    leg1_side: OrderSide
    leg1_vwap_cents: float
    leg1_fee_usd: float
    leg2_venue: Optional[Venue]
    leg2_side: Optional[OrderSide]
    leg2_vwap_cents: Optional[float]
    leg2_fee_usd: float
    gross_gap_cents: float
    net_edge_cents: float
    total_outlay_usd: float
    locked_profit_usd: Optional[float]
    signal_recv_ns: int
    rationale: str = ""


class FeeEngine:
    """
    Exact November 2026 quadratic fee schedules across all three venues.

    Mathematical Insight (Why 50/50 Markets Destroy Naive Arbitrage):
    -----------------------------------------------------------------
    Every major prediction market prices taker fees proportional to Bernoulli
    variance `P * (1 - P)`, where `P in (0, 1)` is the contract's dollar price:
      * At `P = 0.50` (even-money CBB toss-up), `P * (1 - P) = 0.25` (GLOBAL MAXIMUM).
        - Kalshi Taker (`0.07 * 0.25`)      = 1.75c / contract
        - Polymarket Global CBB (`0.03`)    = 0.75c / contract  -> Combined = 2.50c!
        - Polymarket Global Weather (`0.05`)= 1.25c / contract  -> Combined = 3.00c!
      * At `P = 0.85` (heavy favorite / tail), `P * (1 - P) = 0.1275` (~50% lower!).
      * At `P = 0.94` (deep longshot complement), `P * (1 - P) = 0.0564` (~77% lower!).

    This single `P * (1 - P)` curve explains why the MFAMS spec's `54c + 43c = 97c`
    example loses ~60-100% of its 3c raw spread to explicit fees before slippage.
    """

    KALSHI_TAKER_COEFF = 0.07
    KALSHI_MAKER_COEFF = 0.0175
    KALSHI_COMBO_MAKER_COEFF = 0.035  # 50% of Kalshi taker fee on Combos/Parlays
    POLY_US_BASE_COEFF = 0.0695
    POLY_US_API_REBATE = 0.70     # Nov 21 - Dec 31, 2026 API promotional taker rebate
    POLY_CRYPTO_15M_FEE_RATE = 0.05
    POLY_15M_CRYPTO_FEE_RATE = 0.05
    POLY_CRYPTO_STD_FEE_RATE = 0.01
    POLY_STD_CRYPTO_FEE_RATE = 0.01
    POLY_SPORTS_FEE_RATE = 0.03
    POLY_WEATHER_FEE_RATE = 0.05
    POLY_CATEGORY_FEE_RATES: Dict[str, float] = {
        "CRYPTO_15M": 0.05,
        "CRYPTO_5M": 0.05,
        "CRYPTO_15M_BINARIES": 0.05,
        "CRYPTO": 0.01,
        "CRYPTO_STD": 0.01,
        "WEATHER": 0.05,
        "NCAAB": 0.03,
        "SPORTS": 0.03,
        "MACRO": 0.00,
        "POLITICS": 0.00,
        "GEOPOLITICS": 0.00,
        "OTHER": 0.03,
    }
    POLY_CATEGORY_FEE_RATES_2026_V2: Dict[str, float] = {
        "CRYPTO_15M": 0.05,
        "CRYPTO_5M": 0.05,
        "CRYPTO_15M_BINARIES": 0.05,
        "CRYPTO": 0.01,
        "CRYPTO_STD": 0.01,
        "WEATHER": 0.01,
        "NCAAB": 0.05,
        "SPORTS": 0.05,
        "MACRO": 0.01,
        "POLITICS": 0.05,
        "GEOPOLITICS": 0.00,
        "OTHER": 0.03,
    }

    @classmethod
    def effective_poly_us_api_rebate(cls, as_of_year: int = 2026) -> float:
        """Returns active Polymarket US API promotional taker rebate (`0.70` in 2026; expires `2027+`)."""
        return 0.0 if int(as_of_year) >= 2027 else cls.POLY_US_API_REBATE

    @classmethod
    def resolve_poly_fee_rate(
        cls,
        category: Optional[str] = None,
        explicit_rate: Optional[float] = None,
        *,
        use_v2_2026_schedule: bool = False,
    ) -> float:
        """Resolves Polymarket Global V2 dynamic `feeRate` by category or explicit override."""
        if explicit_rate is not None:
            ef = float(explicit_rate)
            if not math.isfinite(ef):
                raise ValueError("explicit_rate must be finite")
            return max(0.0, ef)
        schedule = (
            cls.POLY_CATEGORY_FEE_RATES_2026_V2
            if use_v2_2026_schedule
            else cls.POLY_CATEGORY_FEE_RATES
        )
        if category:
            return schedule.get(category.strip().upper(), cls.POLY_SPORTS_FEE_RATE)
        return cls.POLY_SPORTS_FEE_RATE

    @classmethod
    def taker_fee_usd(
        cls,
        venue: Venue,
        price_cents: float,
        contracts: int,
        pair: Optional[MatchedPair] = None,
        *,
        category: Optional[str] = None,
        poly_fee_rate: Optional[float] = None,
        as_of_year: int = 2026,
        use_v2_2026_schedule: bool = False,
    ) -> float:
        """Computes total USD taker fee for `contracts` executed at `price_cents`."""
        pf_cents = float(price_cents)
        if not math.isfinite(pf_cents):
            raise ValueError("price_cents must be finite")
        p = max(0.0001, min(0.9999, pf_cents / 100.0))
        variance = p * (1.0 - p)
        mult = max(0.0, float(pair.kalshi_multiplier)) if pair is not None else 1.0

        if venue == Venue.KALSHI:
            raw = cls.KALSHI_TAKER_COEFF * mult * contracts * variance
            # Kalshi rounds fractional fee obligations up to the centicent ($0.0001)
            return math.ceil(raw * 10000.0 - 1e-11) / 10000.0

        if venue == Venue.POLY_US:
            # Polymarket US API charges 0.0695 * C * P * (1 - P) and rebates 70% through Dec 31, 2026
            rebate = cls.effective_poly_us_api_rebate(as_of_year=as_of_year)
            eff_coeff = cls.POLY_US_BASE_COEFF * (1.0 - rebate)
            return round(eff_coeff * contracts * variance, 6)

        # Polymarket Global Fee Structure V2: category rate * C * P * (1 - P)
        if poly_fee_rate is not None:
            pfr = float(poly_fee_rate)
            if not math.isfinite(pfr):
                raise ValueError("poly_fee_rate must be finite")
            eff_rate = max(0.0, pfr)
        elif category is not None:
            eff_rate = cls.resolve_poly_fee_rate(
                category=category, use_v2_2026_schedule=use_v2_2026_schedule
            )
        elif pair is not None:
            if (
                pair.category.upper() in ("CRYPTO_15M", "CRYPTO_5M", "CRYPTO_15M_BINARIES")
                and abs(pair.poly_fee_rate - 0.03) < 1e-12
            ):
                eff_rate = cls.POLY_CRYPTO_15M_FEE_RATE
            else:
                eff_rate = max(0.0, float(pair.poly_fee_rate))
        else:
            eff_rate = cls.POLY_SPORTS_FEE_RATE
        return round(eff_rate * contracts * variance, 6)

    @classmethod
    def maker_fee_usd(
        cls,
        venue: Venue,
        price_cents: float,
        contracts: int,
        pair: Optional[MatchedPair] = None,
    ) -> float:
        """
        Computes passive limit-order maker fee in USD.
        Kalshi charges makers 0.0175 * M * C * P * (1 - P) (4x lower than takers);
        Polymarket Global and Polymarket US charge makers $0.00 (and pay rebates).
        """
        pf_cents = float(price_cents)
        if not math.isfinite(pf_cents):
            raise ValueError("price_cents must be finite")
        p = max(0.0001, min(0.9999, pf_cents / 100.0))
        if venue == Venue.KALSHI:
            mult = max(0.0, float(pair.kalshi_multiplier)) if pair is not None else 1.0
            raw = cls.KALSHI_MAKER_COEFF * mult * contracts * p * (1.0 - p)
            return math.ceil(raw * 10000.0 - 1e-11) / 10000.0
        return 0.0

    @classmethod
    def poly_maker_rebate_bps(
        cls,
        category: str = "CRYPTO_15M",
        price_cents: float = 50.0,
        rebate_share: float = 0.20,
        configured_rebate_bps: Optional[float] = None,
    ) -> float:
        """
        Estimates Polymarket Global maker rebate in basis points of $1.00 contract face
        from the pooled dynamic taker fee (`feeRate * p * (1 - p) * rebate_share`).
        """
        if configured_rebate_bps is not None:
            return round(max(0.0, float(configured_rebate_bps)), 4)
        fee_rate = cls.resolve_poly_fee_rate(category=category)
        p = max(0.0001, min(0.9999, float(price_cents) / 100.0))
        return round(fee_rate * p * (1.0 - p) * max(0.0, float(rebate_share)) * 10_000.0, 4)

    @classmethod
    def poly_maker_rebate_usd(
        cls,
        price_cents: float,
        contracts: int,
        rebate_bps: float = 8.0,
    ) -> float:
        """Computes expected Polymarket maker USDC rebate (100 bps = 1c on $1.00 binary face)."""
        _ = max(0.0001, min(0.9999, float(price_cents) / 100.0))
        c = max(0, int(contracts))
        bps = max(0.0, float(rebate_bps))
        return round(c * (bps / 10_000.0), 6)

    @classmethod
    def kalshi_combo_maker_fee_usd(
        cls,
        contracts: int,
        price: float,
        cliff_rebate_share: float = 0.25,
        multiplier: float = 1.0,
        *,
        price_in_cents: Optional[bool] = None,
    ) -> float:
        """
        Computes Kalshi Combo/Parlay maker fee (`0.035 * M * C * p * (1 - p)`, i.e. 50% of
        taker fee) net of CLIFF component-leg maker fee rebate (`cliff_rebate_share`),
        accepting `price` in either `(0, 1]` dollars or `(1, 100)` cents (or explicit
        `price_in_cents=True` for `0.1c..1.0c` deci-cent tails) with centicent ceiling.
        """
        if price_in_cents is True:
            p_raw = float(price) / 100.0
        elif price_in_cents is False:
            p_raw = float(price)
        else:
            p_raw = float(price) / 100.0 if float(price) > 1.0 else float(price)
        p = max(0.0001, min(0.9999, p_raw))
        c = max(0, int(contracts))
        mult = max(0.0, float(multiplier))
        rebate = max(0.0, min(1.0, float(cliff_rebate_share)))
        gross = cls.KALSHI_COMBO_MAKER_COEFF * mult * c * p * (1.0 - p)
        net = gross * (1.0 - rebate)
        if net <= 0.0:
            return 0.0
        return math.ceil(net * 10000.0 - 1e-11) / 10000.0

    @classmethod
    def incremental_order_fill_fee_usd(
        cls,
        venue: Venue,
        price_cents: float,
        contracts: int,
        liquidity_role: LiquidityRole,
        pair: Optional[MatchedPair] = None,
        *,
        exact_fee_accrued_usd: float = 0.0,
        billed_fee_accrued_usd: float = 0.0,
        cent_ceiling: bool = False,
    ) -> Tuple[float, float, float]:
        """
        Stateful per-`order_id` Kalshi Fee Accumulator (`(incremental_fee, new_exact, new_billed)`).

        Prevents repeated ceiling over-billing when a single resting order receives multiple
        1-by-1 partial fills: exact fractional obligations accumulate across the order's life,
        and only the incremental ceiling delta above `billed_fee_accrued_usd` is charged!
        """
        if venue != Venue.KALSHI:
            fee = (
                cls.maker_fee_usd(venue, price_cents, contracts, pair)
                if liquidity_role == LiquidityRole.MAKER
                else cls.taker_fee_usd(venue, price_cents, contracts, pair)
            )
            new_ex = round(exact_fee_accrued_usd + fee, 8)
            new_bi = round(billed_fee_accrued_usd + fee, 6)
            return fee, new_ex, new_bi

        p = max(0.0001, min(0.9999, float(price_cents) / 100.0))
        mult = max(0.0, float(pair.kalshi_multiplier)) if pair is not None else 1.0
        coeff = cls.KALSHI_MAKER_COEFF if liquidity_role == LiquidityRole.MAKER else cls.KALSHI_TAKER_COEFF
        raw_slice = coeff * mult * max(0, int(contracts)) * p * (1.0 - p)
        new_exact = exact_fee_accrued_usd + raw_slice
        scale = 100.0 if cent_ceiling else 10_000.0
        target_billed = (
            math.ceil(new_exact * scale - 1e-11) / scale if new_exact > 0.0 else 0.0
        )
        inc_fee = max(0.0, round(target_billed - billed_fee_accrued_usd, 6))
        return inc_fee, round(new_exact, 8), round(billed_fee_accrued_usd + inc_fee, 6)

    @staticmethod
    def build_idempotency_key(
        strategy_id: str,
        pair_id: str,
        exec_mode: ExecMode,
        leg1_venue: Venue,
        leg1_side: OrderSide,
        bucket_ns: int,
    ) -> str:
        """
        Generates a deterministic SHA-256 idempotency token scoped to a time bucket.
        Guarantees that multiple L2 delta frames arriving inside the same shock window
        produce the exact same key and therefore execute at most once in SQLite.
        """
        payload = f"{strategy_id}|{pair_id}|{exec_mode.value}|{leg1_venue.value}|{leg1_side.value}|{bucket_ns}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
        return f"idemp_{digest}"
