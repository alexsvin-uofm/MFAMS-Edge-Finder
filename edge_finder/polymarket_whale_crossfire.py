# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // AL-01 POLYMARKET WHALE CROSS-FIRE ENGINE  ·░▒▓ ║
# ║ ──── Fresh-Wallet Polygon Sweeps · PairMatcher Join · MI Geofence   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
AL-01: Polymarket Fresh-Wallet Whale Sweep Detector & Kalshi Cross-Fire Engine.

Monitors Polymarket Data API trade sweeps and Polygon RPC USDC funding events
to detect newly funded wallets (`age_hours < 48.0`, freshly funded `>= $10,000`
USDC) aggressively sweeping thin or sleepy order books.

Detected sweeps are joined against deterministic Kalshi <-> Polymarket mappings
via `edge_finder.pair_matcher.PairMatcher` (or pre-matched `MatchedPair` lists)
to emit:
  * **Kalshi Cross-Fire Buy Signals** on non-sports contracts with verified
    settlement parity and positive cross-venue edge.
  * **Defensive Re-Quote Alerts** telling passive Kalshi makers to pull or
    widen resting quotes ahead of adverse-selection spillover.
  * **Michigan Sports Injunction Enforcement (*KalshiEX LLC v. Schuler*)**:
    When `michigan_resident=True` (default), NEVER emits a Kalshi buy signal on
    any sports ticker/category — sports sweeps are downgraded strictly to
    `OBSERVE_ONLY_MI_INJUNCTION` (`kalshi_buy_allowed=False`).

NOTE: Do NOT re-export symbols in `edge_finder/__init__.py` (`len(__all__) == 227`
is a CI-pinned invariant). Import directly from
`edge_finder.polymarket_whale_crossfire`.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import re
import time
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union
import urllib.request

from .catalyst_sniper import is_sports_kalshi_contract
from .live_oracles import _parse_oracle_ts_ms, sanitize_json_payload
from .models import MatchedPair
from .pair_matcher import PairMatcher
from .security_guard import open_hardened_https, redact_secrets, validate_outbound_https_url


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS & ALLOWLISTED POLYMARKET / POLYGON ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════

FRESH_WALLET_MAX_AGE_HOURS: float = 48.0
MIN_FRESH_FUNDING_USDC: float = 10_000.0
DEFAULT_THIN_BOOK_MAX_DEPTH_USDC: float = 25_000.0
DEFAULT_MIN_SWEEP_NOTIONAL_USDC: float = 2_500.0
DEFAULT_MIN_SWEEP_BOOK_RATIO: float = 0.25
DEFAULT_SLEEPY_IDLE_MINUTES: float = 30.0
DEFAULT_CROSSFIRE_MIN_EDGE_CENTS: float = 2.5

DEFAULT_POLY_DATA_TRADES_URL: str = "https://data-api.polymarket.com/trades"
DEFAULT_POLYGON_RPC_URL: str = "https://polygon-bor-rpc.publicnode.com"

ALLOWED_POLYMARKET_WHALE_HOSTS: FrozenSet[str] = frozenset(
    {
        "data-api.polymarket.com",
        "gamma-api.polymarket.com",
        "clob.polymarket.com",
        "polygon-rpc.com",
        "polygon-bor-rpc.publicnode.com",
        "rpc-mainnet.matic.quiknode.pro",
    }
)

# Standard ERC-20 Transfer(address indexed from, address indexed to, uint256 value) topic0
ERC20_TRANSFER_TOPIC0: str = (
    "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
)

_ETH_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")

HttpFetcher = Callable[[str, Optional[Dict[str, str]], Optional[bytes]], Union[object, Awaitable[object]]]


# ═══════════════════════════════════════════════════════════════════════════
# VALIDATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _require_finite_float(
    name: str,
    val: Any,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number (got {val!r})")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric (got {val!r})") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {val!r})")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {out})")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {out})")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {out})")
    return out


def _safe_finite_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        val = s
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _normalize_wallet_address(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if not s:
        return None
    if _ETH_ADDR_RE.match(s):
        return s
    # Handle 32-byte ABI-padded topic address (`0x000...<40 hex chars>`)
    if _HEX_RE.match(s) and len(s) == 66:
        candidate = "0x" + s[-40:]
        if _ETH_ADDR_RE.match(candidate):
            return candidate
    return None


def _parse_hex_or_int(raw: Any, default: Optional[int] = None) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) else default
    s = str(raw).strip()
    if not s:
        return default
    try:
        if s.lower().startswith("0x"):
            return int(s, 16)
        return int(float(s))
    except (TypeError, ValueError):
        return default


def _normalize_price_cents(raw_price: Any) -> Optional[float]:
    """Converts a Polymarket price (`0.0..1.0` dollars OR `1.0..99.9` cents) into cents."""
    val = _safe_finite_float(raw_price)
    if val is None or val <= 0.0:
        return None
    if val <= 1.0:
        cents = val * 100.0
    elif val <= 100.0:
        cents = val
    else:
        return None
    return max(0.1, min(99.9, cents))


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN MODELS
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class WalletFundingProfile:
    """Polygon wallet age & USDC funding provenance."""

    wallet: str
    first_seen_ts_ms: int
    age_hours: float
    funded_usdc: float
    funding_source: str = "POLYGON_RPC"
    tx_count: int = 1
    is_fresh_whale: bool = False


@dataclass(frozen=True)
class PolymarketWhaleSweep:
    """Aggregated Polymarket trade sweep annotated with wallet freshness and book thinness."""

    sweep_id: str
    wallet: str
    condition_id: str
    asset_token_id: str
    market_slug: str
    title: str
    outcome: str
    side: str  # BUY | SELL
    notional_usdc: float
    size_shares: float
    avg_price_cents: float
    book_depth_usdc: float
    sweep_to_book_ratio: float
    book_idle_minutes: float
    is_thin_or_sleepy_book: bool
    wallet_age_hours: float
    wallet_funded_usdc: float
    is_fresh_whale: bool
    flagged: bool
    observed_ts_ms: int
    fill_count: int = 1
    reasons: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class KalshiCrossfireAlert:
    """Kalshi cross-fire buy signal or defensive re-quote alert derived from a Polymarket whale sweep."""

    alert_id: str
    pair_id: str
    kalshi_ticker: str
    category: str
    title: str
    poly_condition_id: str
    wallet: str
    alert_type: str
    recommended_action: str
    kalshi_buy_allowed: bool
    mi_sports_blocked: bool
    rule_verified: bool
    poly_sweep_notional_usdc: float
    poly_implied_yes_cents: float
    kalshi_mid_cents: Optional[float]
    cross_venue_edge_cents: Optional[float]
    suggested_requote_shift_cents: float
    confidence: float
    observed_ts_ms: int
    reasons: Tuple[str, ...] = field(default_factory=tuple)


# ═══════════════════════════════════════════════════════════════════════════
# POLYGON RPC / WALLET FUNDING PARSER
# ═══════════════════════════════════════════════════════════════════════════


def parse_polygon_rpc_usdc_funding(
    rpc_payload: Any,
    *,
    now_ts_ms: Optional[int] = None,
    usdc_decimals: int = 6,
    max_wallet_age_hours: float = FRESH_WALLET_MAX_AGE_HOURS,
    min_fresh_funding_usdc: float = MIN_FRESH_FUNDING_USDC,
) -> Dict[str, WalletFundingProfile]:
    """
    Parses Polygon JSON-RPC `eth_getLogs` ERC-20 USDC `Transfer` logs OR pre-decoded
    wallet funding records into a `wallet -> WalletFundingProfile` lookup map.

    Supports:
      * Polygon RPC envelope: `{"jsonrpc": "2.0", "result": [log_obj, ...]}`
      * Raw list of RPC log objects (`topics`, `data`, `blockTimestamp` / `timestamp`)
      * Simplified wallet funding dicts (`wallet` / `address`, `funded_usdc`, `age_hours` / `first_seen_ts_ms`)
    """
    max_age = _require_finite_float("max_wallet_age_hours", max_wallet_age_hours, strictly_positive=True)
    min_fund = _require_finite_float("min_fresh_funding_usdc", min_fresh_funding_usdc, min_val=0.0)
    if isinstance(usdc_decimals, bool) or not isinstance(usdc_decimals, int) or usdc_decimals < 0 or usdc_decimals > 18:
        raise ValueError(f"usdc_decimals must be an int in [0, 18] (got {usdc_decimals!r})")

    now_ms = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
    scale = float(10**usdc_decimals)

    if rpc_payload is None:
        return {}

    records: Sequence[Any]
    if isinstance(rpc_payload, dict):
        if isinstance(rpc_payload.get("result"), list):
            records = rpc_payload["result"]
        elif isinstance(rpc_payload.get("wallets"), list):
            records = rpc_payload["wallets"]
        elif isinstance(rpc_payload.get("transfers"), list):
            records = rpc_payload["transfers"]
        else:
            # Possibly a mapping of `wallet -> profile_dict`
            records = [
                {"wallet": k, **(v if isinstance(v, dict) else {})}
                for k, v in rpc_payload.items()
                if _normalize_wallet_address(k) is not None
            ]
    elif isinstance(rpc_payload, list):
        records = rpc_payload
    else:
        return {}

    # Accumulate funding per recipient wallet
    acc: Dict[str, Dict[str, Any]] = {}
    for item in records:
        if not isinstance(item, dict):
            continue

        # Case A: Polygon JSON-RPC eth_getLogs Transfer event
        topics = item.get("topics")
        if isinstance(topics, list) and len(topics) >= 3:
            topic0 = str(topics[0]).strip().lower()
            if topic0 and topic0 != ERC20_TRANSFER_TOPIC0:
                continue
            recipient = _normalize_wallet_address(topics[2])
            if not recipient:
                continue
            raw_amt = _parse_hex_or_int(item.get("data"))
            if raw_amt is None or raw_amt <= 0:
                continue
            usdc_amt = float(raw_amt) / scale
            if not math.isfinite(usdc_amt):
                continue

            raw_ts = (
                item.get("blockTimestamp")
                or item.get("timestamp")
                or item.get("observed_ts_ms")
            )
            if isinstance(raw_ts, str) and raw_ts.lower().startswith("0x"):
                ts_sec = _parse_hex_or_int(raw_ts)
                ts_ms = int(ts_sec * 1000) if ts_sec is not None else now_ms
            else:
                ts_ms = _parse_oracle_ts_ms(raw_ts, fallback_ms=now_ms)

            entry = acc.setdefault(
                recipient,
                {
                    "first_seen_ts_ms": ts_ms,
                    "funded_usdc": 0.0,
                    "tx_count": 0,
                    "funding_source": "POLYGON_RPC_USDC_TRANSFER",
                },
            )
            entry["first_seen_ts_ms"] = min(int(entry["first_seen_ts_ms"]), ts_ms)
            entry["funded_usdc"] = float(entry["funded_usdc"]) + usdc_amt
            entry["tx_count"] = int(entry["tx_count"]) + 1
            continue

        # Case B: Pre-decoded wallet funding record
        wallet = _normalize_wallet_address(
            item.get("wallet")
            or item.get("address")
            or item.get("proxyWallet")
            or item.get("to")
        )
        if not wallet:
            continue

        funded = _safe_finite_float(
            item.get("funded_usdc", item.get("usdc_funded", item.get("amount_usdc")))
        )
        if funded is None or funded < 0.0:
            continue

        age_h = _safe_finite_float(item.get("age_hours", item.get("wallet_age_hours")))
        if age_h is not None and age_h >= 0.0:
            first_seen_ms = int(now_ms - age_h * 3_600_000.0)
        else:
            raw_first = (
                item.get("first_seen_ts_ms")
                or item.get("first_seen_ts")
                or item.get("created_at")
                or item.get("timestamp")
            )
            first_seen_ms = _parse_oracle_ts_ms(raw_first, fallback_ms=now_ms)

        tx_cnt = _parse_hex_or_int(item.get("tx_count"), default=1) or 1
        src = str(item.get("funding_source") or "POLYGON_FUNDING_API").strip() or "POLYGON_FUNDING_API"

        entry = acc.setdefault(
            wallet,
            {
                "first_seen_ts_ms": first_seen_ms,
                "funded_usdc": 0.0,
                "tx_count": 0,
                "funding_source": src,
            },
        )
        entry["first_seen_ts_ms"] = min(int(entry["first_seen_ts_ms"]), first_seen_ms)
        entry["funded_usdc"] = float(entry["funded_usdc"]) + funded
        entry["tx_count"] = int(entry["tx_count"]) + max(1, tx_cnt)

    profiles: Dict[str, WalletFundingProfile] = {}
    for wallet, st in acc.items():
        first_ms = int(st["first_seen_ts_ms"])
        age_hours = max(0.0, (now_ms - first_ms) / 3_600_000.0)
        funded_usdc = round(float(st["funded_usdc"]), 4)
        is_fresh = (age_hours < max_age) and (funded_usdc >= min_fund)
        profiles[wallet] = WalletFundingProfile(
            wallet=wallet,
            first_seen_ts_ms=first_ms,
            age_hours=round(age_hours, 4),
            funded_usdc=funded_usdc,
            funding_source=str(st["funding_source"]),
            tx_count=int(st["tx_count"]),
            is_fresh_whale=is_fresh,
        )
    return profiles


# ═══════════════════════════════════════════════════════════════════════════
# POLYMARKET DATA API WHALE SWEEP PARSER
# ═══════════════════════════════════════════════════════════════════════════


def parse_polymarket_whale_sweeps(
    trades_payload: Any,
    *,
    wallet_profiles: Optional[Dict[str, WalletFundingProfile]] = None,
    polygon_rpc_payload: Optional[Any] = None,
    book_depths_usdc: Optional[Dict[str, float]] = None,
    now_ts_ms: Optional[int] = None,
    max_wallet_age_hours: float = FRESH_WALLET_MAX_AGE_HOURS,
    min_fresh_funding_usdc: float = MIN_FRESH_FUNDING_USDC,
    thin_book_max_depth_usdc: float = DEFAULT_THIN_BOOK_MAX_DEPTH_USDC,
    min_sweep_notional_usdc: float = DEFAULT_MIN_SWEEP_NOTIONAL_USDC,
    min_sweep_book_ratio: float = DEFAULT_MIN_SWEEP_BOOK_RATIO,
    sleepy_min_idle_minutes: float = DEFAULT_SLEEPY_IDLE_MINUTES,
) -> List[PolymarketWhaleSweep]:
    """
    Parses Polymarket Data API trade payloads + Polygon RPC wallet funding into
    aggregated `PolymarketWhaleSweep` records.

    A sweep is flagged (`flagged=True`) when ALL three conditions hold:
      1. **Fresh Whale Wallet**: `age_hours < max_wallet_age_hours` (default `48.0h`)
         AND `funded_usdc >= min_fresh_funding_usdc` (default `$10,000` USDC).
      2. **Thin or Sleepy Book**: visible resting `book_depth_usdc <= thin_book_max_depth_usdc`,
         OR `sweep_to_book_ratio >= min_sweep_book_ratio`, OR `book_idle_minutes >= sleepy_min_idle_minutes`.
      3. **Material Sweep Size**: `notional_usdc >= min_sweep_notional_usdc`.
    """
    max_age = _require_finite_float("max_wallet_age_hours", max_wallet_age_hours, strictly_positive=True)
    min_fund = _require_finite_float("min_fresh_funding_usdc", min_fresh_funding_usdc, min_val=0.0)
    thin_depth = _require_finite_float("thin_book_max_depth_usdc", thin_book_max_depth_usdc, strictly_positive=True)
    min_sweep = _require_finite_float("min_sweep_notional_usdc", min_sweep_notional_usdc, min_val=0.0)
    min_ratio = _require_finite_float("min_sweep_book_ratio", min_sweep_book_ratio, min_val=0.0, max_val=100.0)
    sleepy_min = _require_finite_float("sleepy_min_idle_minutes", sleepy_min_idle_minutes, min_val=0.0)

    now_ms = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)

    merged_profiles: Dict[str, WalletFundingProfile] = {}
    if polygon_rpc_payload is not None:
        merged_profiles.update(
            parse_polygon_rpc_usdc_funding(
                polygon_rpc_payload,
                now_ts_ms=now_ms,
                max_wallet_age_hours=max_age,
                min_fresh_funding_usdc=min_fund,
            )
        )
    if wallet_profiles:
        for w, prof in wallet_profiles.items():
            norm_w = _normalize_wallet_address(w) or _normalize_wallet_address(prof.wallet)
            if norm_w:
                merged_profiles[norm_w] = prof

    if isinstance(trades_payload, dict):
        raw_trades = trades_payload.get("trades") or trades_payload.get("data") or trades_payload.get("result") or []
    elif isinstance(trades_payload, list):
        raw_trades = trades_payload
    else:
        raw_trades = []

    depths_map = book_depths_usdc or {}

    # Aggregate fills by `(wallet, condition_id, asset_token_id, side)`
    buckets: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for row in raw_trades:
        if not isinstance(row, dict):
            continue

        wallet = _normalize_wallet_address(
            row.get("proxyWallet")
            or row.get("wallet")
            or row.get("maker_address")
            or row.get("taker")
            or row.get("user")
        )
        if not wallet:
            continue

        cond_id = str(row.get("conditionId") or row.get("condition_id") or "").strip()
        asset_id = str(row.get("asset") or row.get("asset_id") or row.get("token_id") or "").strip()
        if not cond_id and not asset_id:
            continue

        side = str(row.get("side") or "BUY").strip().upper()
        if side not in ("BUY", "SELL"):
            continue

        price_cents = _normalize_price_cents(row.get("price", row.get("price_cents")))
        size = _safe_finite_float(row.get("size", row.get("shares")))
        usdc_size = _safe_finite_float(row.get("usdcSize", row.get("notional_usdc")))

        if price_cents is None:
            continue
        if usdc_size is None:
            if size is None or size <= 0.0:
                continue
            usdc_size = size * (price_cents / 100.0)
        elif size is None or size <= 0.0:
            size = usdc_size / (price_cents / 100.0)

        if not math.isfinite(usdc_size) or usdc_size <= 0.0 or not math.isfinite(size) or size <= 0.0:
            continue

        ts_ms = _parse_oracle_ts_ms(
            row.get("timestamp", row.get("matchTime", row.get("observed_ts_ms"))),
            fallback_ms=now_ms,
        )
        slug = str(row.get("slug") or row.get("eventSlug") or row.get("market_slug") or "").strip()
        title = str(row.get("title") or row.get("question") or slug or cond_id).strip()
        outcome = str(row.get("outcome") or "YES").strip()

        # Book depth lookup: explicit row field -> `book_depths_usdc[asset_id]` -> `[cond_id]` -> default
        row_depth = _safe_finite_float(row.get("book_depth_usdc", row.get("resting_depth_usdc")))
        if row_depth is None:
            row_depth = _safe_finite_float(depths_map.get(asset_id))
        if row_depth is None:
            row_depth = _safe_finite_float(depths_map.get(cond_id))
        if row_depth is None or row_depth < 0.0:
            row_depth = 0.0

        idle_min = _safe_finite_float(row.get("book_idle_minutes", row.get("minutes_since_last_trade")), default=0.0)
        idle_min = max(0.0, idle_min if idle_min is not None else 0.0)

        # Inline wallet funding fallback if not in `merged_profiles`
        inline_age = _safe_finite_float(row.get("wallet_age_hours"))
        inline_funded = _safe_finite_float(row.get("wallet_funded_usdc"))

        key = (wallet, cond_id, asset_id, side)
        b = buckets.setdefault(
            key,
            {
                "wallet": wallet,
                "condition_id": cond_id,
                "asset_token_id": asset_id,
                "side": side,
                "market_slug": slug,
                "title": title,
                "outcome": outcome,
                "notional_usdc": 0.0,
                "size_shares": 0.0,
                "weighted_price_cents": 0.0,
                "book_depth_usdc": row_depth,
                "book_idle_minutes": idle_min,
                "observed_ts_ms": ts_ms,
                "fill_count": 0,
                "inline_age": inline_age,
                "inline_funded": inline_funded,
            },
        )
        b["notional_usdc"] += usdc_size
        b["size_shares"] += size
        b["weighted_price_cents"] += price_cents * size
        b["observed_ts_ms"] = max(int(b["observed_ts_ms"]), ts_ms)
        b["fill_count"] += 1
        if row_depth > 0.0 and b["book_depth_usdc"] <= 0.0:
            b["book_depth_usdc"] = row_depth
        b["book_idle_minutes"] = max(float(b["book_idle_minutes"]), idle_min)
        if b["inline_age"] is None and inline_age is not None:
            b["inline_age"] = inline_age
        if b["inline_funded"] is None and inline_funded is not None:
            b["inline_funded"] = inline_funded

    sweeps: List[PolymarketWhaleSweep] = []
    for key, b in buckets.items():
        wallet = b["wallet"]
        prof = merged_profiles.get(wallet)
        if prof is not None:
            age_hours = prof.age_hours
            funded_usdc = prof.funded_usdc
        else:
            age_hours = float(b["inline_age"]) if b["inline_age"] is not None else 9999.0
            funded_usdc = float(b["inline_funded"]) if b["inline_funded"] is not None else 0.0

        is_fresh = (0.0 <= age_hours < max_age) and (funded_usdc >= min_fund)

        notional = float(b["notional_usdc"])
        shares = float(b["size_shares"])
        avg_price_c = float(b["weighted_price_cents"]) / shares if shares > 0.0 else 50.0
        book_depth = float(b["book_depth_usdc"])
        idle_min = float(b["book_idle_minutes"])
        ratio = notional / max(book_depth, 1.0) if book_depth > 0.0 else 0.0

        is_thin_or_sleepy = (
            (book_depth > 0.0 and book_depth <= thin_depth)
            or (book_depth > 0.0 and ratio >= min_ratio)
            or (idle_min >= sleepy_min)
        )

        reasons: List[str] = []
        if is_fresh:
            reasons.append(f"FRESH_WHALE_WALLET(age={age_hours:.1f}h<{max_age:g}h,funded=${funded_usdc:,.0f})")
        else:
            reasons.append(f"NOT_FRESH_WHALE(age={age_hours:.1f}h,funded=${funded_usdc:,.0f})")
        if book_depth > 0.0 and book_depth <= thin_depth:
            reasons.append(f"THIN_BOOK(depth=${book_depth:,.0f}<=${thin_depth:,.0f})")
        if book_depth > 0.0 and ratio >= min_ratio:
            reasons.append(f"HIGH_SWEEP_IMPACT(ratio={ratio:.2f}>={min_ratio:.2f})")
        if idle_min >= sleepy_min:
            reasons.append(f"SLEEPY_BOOK(idle={idle_min:.0f}m>={sleepy_min:g}m)")
        if notional < min_sweep:
            reasons.append(f"BELOW_MIN_SWEEP(${notional:,.0f}<${min_sweep:,.0f})")

        flagged = bool(is_fresh and is_thin_or_sleepy and notional >= min_sweep)
        raw_id = f"{wallet}|{b['condition_id']}|{b['asset_token_id']}|{b['side']}|{b['observed_ts_ms']}"
        sweep_id = f"al01_swp_{hashlib.sha256(raw_id.encode('utf-8')).hexdigest()[:14]}"

        sweeps.append(
            PolymarketWhaleSweep(
                sweep_id=sweep_id,
                wallet=wallet,
                condition_id=b["condition_id"],
                asset_token_id=b["asset_token_id"],
                market_slug=b["market_slug"],
                title=b["title"],
                outcome=b["outcome"],
                side=b["side"],
                notional_usdc=round(notional, 4),
                size_shares=round(shares, 4),
                avg_price_cents=round(avg_price_c, 3),
                book_depth_usdc=round(book_depth, 4),
                sweep_to_book_ratio=round(ratio, 4),
                book_idle_minutes=round(idle_min, 2),
                is_thin_or_sleepy_book=is_thin_or_sleepy,
                wallet_age_hours=round(age_hours, 4),
                wallet_funded_usdc=round(funded_usdc, 4),
                is_fresh_whale=is_fresh,
                flagged=flagged,
                observed_ts_ms=int(b["observed_ts_ms"]),
                fill_count=int(b["fill_count"]),
                reasons=tuple(reasons),
            )
        )

    # Sort flagged sweeps first, then largest notional descending
    sweeps.sort(key=lambda s: (not s.flagged, -s.notional_usdc, s.sweep_id))
    return sweeps


# ═══════════════════════════════════════════════════════════════════════════
# PAIRMATCHER JOIN & KALSHI CROSS-FIRE / RE-QUOTE ALERT ENGINE
# ═══════════════════════════════════════════════════════════════════════════


def compute_kalshi_crossfire_alerts(
    sweeps: Sequence[PolymarketWhaleSweep],
    *,
    matched_pairs: Optional[Sequence[MatchedPair]] = None,
    pair_matcher: Optional[PairMatcher] = None,
    kalshi_events_payload: Optional[Sequence[Dict[str, object]]] = None,
    gamma_events_payload: Optional[Sequence[Dict[str, object]]] = None,
    kalshi_mids_cents: Optional[Dict[str, float]] = None,
    michigan_resident: bool = True,
    min_edge_cents: float = DEFAULT_CROSSFIRE_MIN_EDGE_CENTS,
    include_unflagged: bool = False,
) -> List[KalshiCrossfireAlert]:
    """
    Joins Polymarket whale sweeps to Kalshi contracts via `MatchedPair` mappings
    (either passed directly or discovered via `PairMatcher.match_catalogs`) and
    computes Kalshi cross-fire buy signals or defensive maker re-quote alerts.

    Hard Compliance Guardrail (*KalshiEX LLC v. Schuler*):
      When `michigan_resident=True`, NEVER emits a Kalshi sports buy signal.
      Any matched sports ticker/category is forced to `kalshi_buy_allowed=False`,
      `mi_sports_blocked=True`, `alert_type="OBSERVE_ONLY_MI_INJUNCTION"`, and
      `recommended_action="BLOCKED_MI_SPORTS_INJUNCTION"`.
    """
    edge_min = _require_finite_float("min_edge_cents", min_edge_cents, min_val=0.0, max_val=99.0)

    pairs: List[MatchedPair] = list(matched_pairs or [])
    if not pairs and kalshi_events_payload is not None and gamma_events_payload is not None:
        matcher = pair_matcher if pair_matcher is not None else PairMatcher()
        pairs, _ = matcher.match_catalogs(kalshi_events_payload, gamma_events_payload)

    by_condition: Dict[str, MatchedPair] = {}
    by_token: Dict[str, Tuple[MatchedPair, str]] = {}
    for pair in pairs:
        if pair.poly_condition_id:
            by_condition[pair.poly_condition_id] = pair
        if pair.poly_yes_token_id:
            by_token[pair.poly_yes_token_id] = (pair, "YES")
        if pair.poly_no_token_id:
            by_token[pair.poly_no_token_id] = (pair, "NO")

    mids_map = kalshi_mids_cents or {}
    alerts: List[KalshiCrossfireAlert] = []

    for sw in sweeps:
        if not sw.flagged and not include_unflagged:
            continue

        pair: Optional[MatchedPair] = None
        token_leg: Optional[str] = None
        if sw.asset_token_id and sw.asset_token_id in by_token:
            pair, token_leg = by_token[sw.asset_token_id]
        elif sw.condition_id and sw.condition_id in by_condition:
            pair = by_condition[sw.condition_id]
            out_up = sw.outcome.strip().upper()
            token_leg = "NO" if out_up == "NO" else "YES"

        if pair is None:
            continue

        # Convert Polymarket trade price & side into implied YES probability & direction
        if token_leg == "NO":
            poly_yes_cents = round(100.0 - sw.avg_price_cents, 3)
            # Buying NO pushes YES down; selling NO pushes YES up
            direction = "NO" if sw.side == "BUY" else "YES"
        else:
            poly_yes_cents = round(sw.avg_price_cents, 3)
            direction = "YES" if sw.side == "BUY" else "NO"

        k_mid = _safe_finite_float(mids_map.get(pair.kalshi_ticker))
        if k_mid is None:
            k_mid = _safe_finite_float(mids_map.get(pair.pair_id))
        if k_mid is not None and not (0.1 <= k_mid <= 99.9):
            k_mid = None

        # Signed edge in favor of following the Polymarket whale on Kalshi
        edge_cents: Optional[float] = None
        if k_mid is not None:
            edge_cents = round(
                (poly_yes_cents - k_mid) if direction == "YES" else (k_mid - poly_yes_cents),
                3,
            )

        # Suggested defensive shift for passive Kalshi makers (in cents, signed toward YES)
        raw_shift = min(12.0, max(1.0, (sw.notional_usdc / 5_000.0) * 1.5))
        if edge_cents is not None and edge_cents > 0.0:
            raw_shift = max(raw_shift, min(15.0, edge_cents * 0.8))
        requote_shift = round(raw_shift if direction == "YES" else -raw_shift, 2)

        # Confidence score in [0.1, 0.99]
        freshness_bonus = max(0.0, 1.0 - (sw.wallet_age_hours / FRESH_WALLET_MAX_AGE_HOURS)) * 0.25
        size_bonus = min(0.30, (sw.notional_usdc / 25_000.0) * 0.30)
        ratio_bonus = min(0.20, sw.sweep_to_book_ratio * 0.20)
        confidence = round(min(0.99, max(0.10, 0.25 + freshness_bonus + size_bonus + ratio_bonus)), 4)

        is_sports = (
            is_sports_kalshi_contract(pair.kalshi_ticker, category=pair.category, title=pair.title)
            or is_sports_kalshi_contract(sw.market_slug, title=sw.title)
            or is_sports_kalshi_contract("", title=sw.market_slug.replace("-", " ").replace("_", " "))
        )
        reasons = list(sw.reasons)

        if michigan_resident and is_sports:
            alert_type = "OBSERVE_ONLY_MI_INJUNCTION"
            recommended_action = "BLOCKED_MI_SPORTS_INJUNCTION"
            kalshi_buy_allowed = False
            mi_sports_blocked = True
            reasons.append("MI_SPORTS_INJUNCTION_ACTIVE_NO_KALSHI_BUY")
        elif not pair.rule_verified:
            alert_type = "OBSERVE_ONLY_UNVERIFIED_RULES"
            recommended_action = "OBSERVE_ONLY"
            kalshi_buy_allowed = False
            mi_sports_blocked = False
            reasons.append("SETTLEMENT_RULES_UNVERIFIED")
        elif edge_cents is not None and edge_cents >= edge_min:
            alert_type = "CROSSFIRE_BUY_SIGNAL"
            recommended_action = "BUY_YES" if direction == "YES" else "BUY_NO"
            kalshi_buy_allowed = True
            mi_sports_blocked = False
            reasons.append(f"CROSS_VENUE_EDGE({edge_cents:.2f}c>={edge_min:.2f}c)")
        else:
            alert_type = "REQUOTE_DEFENSIVE_PULL"
            recommended_action = "PULL_AND_REQUOTE"
            kalshi_buy_allowed = False
            mi_sports_blocked = False
            reasons.append("DEFENSIVE_MAKER_REQUOTE_ONLY")

        raw_aid = f"{sw.sweep_id}|{pair.kalshi_ticker}|{alert_type}"
        alert_id = f"al01_alt_{hashlib.sha256(raw_aid.encode('utf-8')).hexdigest()[:14]}"

        alerts.append(
            KalshiCrossfireAlert(
                alert_id=alert_id,
                pair_id=pair.pair_id,
                kalshi_ticker=pair.kalshi_ticker,
                category=pair.category,
                title=pair.title,
                poly_condition_id=pair.poly_condition_id,
                wallet=sw.wallet,
                alert_type=alert_type,
                recommended_action=recommended_action,
                kalshi_buy_allowed=kalshi_buy_allowed,
                mi_sports_blocked=mi_sports_blocked,
                rule_verified=pair.rule_verified,
                poly_sweep_notional_usdc=sw.notional_usdc,
                poly_implied_yes_cents=poly_yes_cents,
                kalshi_mid_cents=k_mid,
                cross_venue_edge_cents=edge_cents,
                suggested_requote_shift_cents=requote_shift,
                confidence=confidence,
                observed_ts_ms=sw.observed_ts_ms,
                reasons=tuple(reasons),
            )
        )

    return alerts


# ═══════════════════════════════════════════════════════════════════════════
# SSRF / TLS-SAFE ASYNC POLLER
# ═══════════════════════════════════════════════════════════════════════════


class PolymarketWhaleCrossfirePoller:
    """
    SSRF-hardened, TLS 1.2+ zero-redirect async poller for Polymarket Data API
    trades and Polygon RPC USDC funding logs.
    """

    def __init__(
        self,
        *,
        trades_url: str = DEFAULT_POLY_DATA_TRADES_URL,
        polygon_rpc_url: Optional[str] = None,
        allowed_hosts: Iterable[str] = ALLOWED_POLYMARKET_WHALE_HOSTS,
        timeout_sec: float = 10.0,
        max_bytes: int = 4_194_304,
        michigan_resident: bool = True,
        http_fetcher: Optional[HttpFetcher] = None,
    ) -> None:
        self.allowed_hosts: FrozenSet[str] = frozenset(h.strip().lower() for h in allowed_hosts if h.strip())
        self.timeout_sec = _require_finite_float("timeout_sec", timeout_sec, strictly_positive=True, max_val=120.0)
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError(f"max_bytes must be a positive int (got {max_bytes!r})")
        self.max_bytes = max_bytes
        self.michigan_resident = bool(michigan_resident)
        self._http_fetcher = http_fetcher

        self.trades_url = self._validate_url(trades_url)
        self.polygon_rpc_url = self._validate_url(polygon_rpc_url) if polygon_rpc_url else None

    def _validate_url(self, url: str) -> str:
        clean = validate_outbound_https_url(url, allow_loopback_override=False, resolve_dns=False)
        import urllib.parse

        host = (urllib.parse.urlsplit(clean).hostname or "").lower()
        if host not in self.allowed_hosts:
            raise PermissionError(
                f"Outbound host {redact_secrets(host)!r} is not in pinned Polymarket/Polygon allowlist"
            )
        return clean

    def _sync_fetch_json(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
    ) -> object:
        clean = self._validate_url(url)
        req_headers = {"User-Agent": "MFAMS-Edge-Finder/AL01", "Accept": "application/json"}
        if body is not None:
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(clean, data=body, headers=req_headers, method="POST" if body else "GET")
        _, raw_bytes = open_hardened_https(
            req,
            timeout_sec=self.timeout_sec,
            max_bytes=self.max_bytes,
            allowed_hosts=self.allowed_hosts,
        )
        return json.loads(raw_bytes.decode("utf-8"))

    async def _fetch_json(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
    ) -> object:
        clean = self._validate_url(url)
        if self._http_fetcher is not None:
            res = self._http_fetcher(clean, headers, body)
            if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                return await res
            return res
        return await asyncio.to_thread(self._sync_fetch_json, clean, headers=headers, body=body)

    async def poll_once(
        self,
        *,
        matched_pairs: Optional[Sequence[MatchedPair]] = None,
        pair_matcher: Optional[PairMatcher] = None,
        kalshi_mids_cents: Optional[Dict[str, float]] = None,
        book_depths_usdc: Optional[Dict[str, float]] = None,
        rpc_body: Optional[Dict[str, Any]] = None,
        now_ts_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Executes one SSRF-safe async poll cycle and computes cross-fire alerts."""
        ts_ms = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
        trades_payload = await self._fetch_json(self.trades_url)

        rpc_payload: Optional[object] = None
        if self.polygon_rpc_url is not None:
            encoded_body = json.dumps(rpc_body).encode("utf-8") if rpc_body is not None else None
            rpc_payload = await self._fetch_json(self.polygon_rpc_url, body=encoded_body)

        sweeps = parse_polymarket_whale_sweeps(
            trades_payload,
            polygon_rpc_payload=rpc_payload,
            book_depths_usdc=book_depths_usdc,
            now_ts_ms=ts_ms,
        )
        alerts = compute_kalshi_crossfire_alerts(
            sweeps,
            matched_pairs=matched_pairs,
            pair_matcher=pair_matcher,
            kalshi_mids_cents=kalshi_mids_cents,
            michigan_resident=self.michigan_resident,
        )
        return sanitize_json_payload(
            {
                "polled_ts_ms": ts_ms,
                "michigan_resident": self.michigan_resident,
                "sweep_count": len(sweeps),
                "flagged_sweep_count": sum(1 for s in sweeps if s.flagged),
                "alert_count": len(alerts),
                "kalshi_buy_signal_count": sum(1 for a in alerts if a.kalshi_buy_allowed),
                "mi_sports_blocked_count": sum(1 for a in alerts if a.mi_sports_blocked),
                "sweeps": [asdict(s) for s in sweeps],
                "alerts": [asdict(a) for a in alerts],
            }
        )


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT SNAPSHOT BUILDER (OFFLINE DETERMINISTIC DEMO)
# ═══════════════════════════════════════════════════════════════════════════


def build_default_whale_crossfire_snapshot(*, michigan_resident: bool = True) -> Dict[str, Any]:
    """
    Builds a deterministic offline AL-01 snapshot demonstrating:
      1. Fresh Polygon whale (`age=6.5h`, `$45,000` USDC funded via RPC Transfer log)
         sweeping a thin non-sports macro book -> actionable Kalshi `CROSSFIRE_BUY_SIGNAL`.
      2. Fresh Polygon whale (`age=4.0h`, `$22,000` USDC) sweeping a thin NCAAB book ->
         strictly blocked from Kalshi buying (`OBSERVE_ONLY_MI_INJUNCTION`) when
         `michigan_resident=True`.
    """
    now_ms = 1_764_000_000_000  # Deterministic epoch ms
    w_macro = "0x111111111111111111111111111111111111aaaa"
    w_sports = "0x222222222222222222222222222222222222bbbb"

    # Encode $45,000 USDC (6 decimals) and $22,000 USDC as Polygon ERC-20 Transfer logs
    rpc_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": [
            {
                "topics": [
                    ERC20_TRANSFER_TOPIC0,
                    "0x" + "0" * 24 + "333333333333333333333333333333333333cccc",
                    "0x" + "0" * 24 + w_macro[2:],
                ],
                "data": hex(45_000 * 1_000_000),
                "blockTimestamp": hex(int((now_ms - int(6.5 * 3_600_000)) // 1000)),
            },
            {
                "topics": [
                    ERC20_TRANSFER_TOPIC0,
                    "0x" + "0" * 24 + "333333333333333333333333333333333333cccc",
                    "0x" + "0" * 24 + w_sports[2:],
                ],
                "data": hex(22_000 * 1_000_000),
                "blockTimestamp": hex(int((now_ms - int(4.0 * 3_600_000)) // 1000)),
            },
        ],
    }

    trades_payload = [
        {
            "proxyWallet": w_macro,
            "conditionId": "0xcond_fed_cut_dec26",
            "asset": "tok_fed_yes",
            "slug": "fed-25bps-cut-dec-2026",
            "title": "Will the Fed cut rates by 25 bps in December?",
            "outcome": "YES",
            "side": "BUY",
            "price": 0.64,
            "usdcSize": 11_200.0,
            "timestamp": now_ms - 15_000,
            "book_depth_usdc": 16_000.0,
            "book_idle_minutes": 42.0,
        },
        {
            "proxyWallet": w_sports,
            "conditionId": "0xcond_ncaab_mich_vill",
            "asset": "tok_mich_yes",
            "slug": "michigan-vs-villanova-ncaab",
            "title": "Michigan at Villanova Winner?",
            "outcome": "Michigan",
            "side": "BUY",
            "price": 0.61,
            "usdcSize": 8_500.0,
            "timestamp": now_ms - 8_000,
            "book_depth_usdc": 14_000.0,
            "book_idle_minutes": 18.0,
        },
    ]

    pairs = [
        MatchedPair(
            pair_id="MACRO-FED-25BPS-DEC26",
            title="Fed 25 bps Rate Cut in December",
            category="ECONOMICS",
            kalshi_ticker="KXFEDDECISION-26DEC-C25",
            poly_condition_id="0xcond_fed_cut_dec26",
            poly_yes_token_id="tok_fed_yes",
            poly_no_token_id="tok_fed_no",
            poly_fee_rate=0.01,
            rule_verified=True,
            settlement_notes="FOMC official statement parity verified.",
        ),
        MatchedPair(
            pair_id="NCAAB-MICH-VILL-261121-ML",
            title="Michigan at Villanova Winner?",
            category="NCAAB",
            kalshi_ticker="KXNCAAMBGAME-26NOV21MICHVILL-MICH",
            poly_condition_id="0xcond_ncaab_mich_vill",
            poly_yes_token_id="tok_mich_yes",
            poly_no_token_id="tok_vill_no",
            poly_fee_rate=0.03,
            rule_verified=True,
            settlement_notes="Overtime included on both venues.",
        ),
    ]

    sweeps = parse_polymarket_whale_sweeps(
        trades_payload,
        polygon_rpc_payload=rpc_payload,
        now_ts_ms=now_ms,
    )
    alerts = compute_kalshi_crossfire_alerts(
        sweeps,
        matched_pairs=pairs,
        kalshi_mids_cents={
            "KXFEDDECISION-26DEC-C25": 58.0,
            "KXNCAAMBGAME-26NOV21MICHVILL-MICH": 55.0,
        },
        michigan_resident=michigan_resident,
    )

    return sanitize_json_payload(
        {
            "module": "AL-01_POLYMARKET_WHALE_CROSSFIRE",
            "michigan_resident": bool(michigan_resident),
            "thresholds": {
                "fresh_wallet_max_age_hours": FRESH_WALLET_MAX_AGE_HOURS,
                "min_fresh_funding_usdc": MIN_FRESH_FUNDING_USDC,
                "thin_book_max_depth_usdc": DEFAULT_THIN_BOOK_MAX_DEPTH_USDC,
                "min_sweep_notional_usdc": DEFAULT_MIN_SWEEP_NOTIONAL_USDC,
            },
            "sweep_count": len(sweeps),
            "flagged_sweep_count": sum(1 for s in sweeps if s.flagged),
            "alert_count": len(alerts),
            "kalshi_buy_signal_count": sum(1 for a in alerts if a.kalshi_buy_allowed),
            "mi_sports_blocked_count": sum(1 for a in alerts if a.mi_sports_blocked),
            "sweeps": [asdict(s) for s in sweeps],
            "alerts": [asdict(a) for a in alerts],
        }
    )
