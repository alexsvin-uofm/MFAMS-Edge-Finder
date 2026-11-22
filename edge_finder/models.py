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

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
from typing import Optional, Tuple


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


@dataclass(frozen=True)
class MatchedPair:
    """
    Immutable specification linking one Kalshi market to one Polymarket condition.

    Attributes:
        pair_id: Internal canonical key (e.g., 'NCAAB-MICH-VILL-261121').
        title: Human-readable display label for the UI.
        category: Market vertical ('NCAAB', 'WEATHER', 'MACRO', 'OTHER').
        kalshi_ticker: Exact Kalshi market ticker (e.g., 'KXNCAAMBGAME-...').
        poly_condition_id: Polymarket Gamma/Data condition hex ID.
        poly_yes_token_id: Polymarket CLOB ERC-1155 token ID for the YES outcome.
        poly_no_token_id: Polymarket CLOB ERC-1155 token ID for the NO outcome.
        poly_fee_rate: Polymarket Global V2 quadratic taker rate (0.03 CBB, 0.05 Weather).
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
    POLY_US_BASE_COEFF = 0.0695
    POLY_US_API_REBATE = 0.70     # Nov 21 - Dec 31, 2026 API promotional taker rebate

    @classmethod
    def taker_fee_usd(
        cls,
        venue: Venue,
        price_cents: float,
        contracts: int,
        pair: MatchedPair,
    ) -> float:
        """Computes total USD taker fee for `contracts` executed at `price_cents`."""
        p = max(0.0001, min(0.9999, price_cents / 100.0))
        variance = p * (1.0 - p)

        if venue == Venue.KALSHI:
            raw = cls.KALSHI_TAKER_COEFF * pair.kalshi_multiplier * contracts * variance
            # Kalshi rounds fractional fee obligations up to the centicent ($0.0001)
            return math.ceil(raw * 10000.0 - 1e-12) / 10000.0

        if venue == Venue.POLY_US:
            # Polymarket US API charges 0.0695 * C * P * (1 - P) and rebates 70% on straight API trades
            eff_coeff = cls.POLY_US_BASE_COEFF * (1.0 - cls.POLY_US_API_REBATE)
            return round(eff_coeff * contracts * variance, 6)

        # Polymarket Global Fee Structure V2: category rate * C * P * (1 - P)
        return round(pair.poly_fee_rate * contracts * variance, 6)

    @classmethod
    def maker_fee_usd(
        cls,
        venue: Venue,
        price_cents: float,
        contracts: int,
        pair: MatchedPair,
    ) -> float:
        """
        Computes passive limit-order maker fee in USD.
        Kalshi charges makers 0.0175 * M * C * P * (1 - P) (4x lower than takers);
        Polymarket Global and Polymarket US charge makers $0.00 (and pay rebates).
        """
        p = max(0.0001, min(0.9999, price_cents / 100.0))
        if venue == Venue.KALSHI:
            raw = cls.KALSHI_MAKER_COEFF * pair.kalshi_multiplier * contracts * p * (1.0 - p)
            return math.ceil(raw * 10000.0 - 1e-12) / 10000.0
        return 0.0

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
