# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // LIVE DUAL-VENUE WEBSOCKET INGESTOR        ·░▒▓ ║
# ║ ──── Kalshi WS v2 (Ed25519 + RSA-PSS) · Polymarket CLOB & US WS     ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Asynchronous Dual-Venue Level-2 WebSocket Ingestion & Normalization Layer.

ARCHITECTURAL ROLE
------------------
Replaces the legacy synchronous REST poller (`collector.py` v4, which suffered ~2-5s loop
latency across HTTP roundtrips) with concurrent, event-driven WebSocket streams that push
every resting book mutation and trade print in sub-50ms real time into:
  1. `ParquetTickRecorder` (append-only Zstd columnar tick archive for deterministic replay)
  2. `UnifiedEventBus`     (state-first L2 book updater -> downstream strategy subscribers)

WIRE-PROTOCOL & CRYPTOGRAPHIC QUIRKS HANDLED HERE
-------------------------------------------------
1. Kalshi WebSocket v2 (`wss://external-api-ws.kalshi.com/trade-api/ws/v2`):
   - **Authentication**: Requires signing the literal UTF-8 prehash string
     `f"{timestamp_ms}GET/trade-api/ws/v2"` (no query string, exact HTTP upgrade verb + path)
     and passing `KALSHI-ACCESS-KEY`, `KALSHI-ACCESS-TIMESTAMP`, and `KALSHI-ACCESS-SIGNATURE`
     during the WebSocket HTTP Upgrade handshake.
   - **Key-Type Polymorphism (Oct 2026 Transition)**: Beginning October 1, 2026, newly generated
     Kalshi API keys default to `Ed25519` (RFC 8032 pure EdDSA), while older keys use 2048-bit
     `RSA-PSS` (`MGF1(SHA-256)`, salt length = SHA-256 digest size = 32 bytes). `sign_kalshi_ws_headers`
     inspects the parsed PEM key type at runtime and dispatches transparently.
   - **Coordinate System & Signed Deltas**: Subscribing to `"orderbook_delta"` with
     `"use_yes_price": True` delivers one full `orderbook_snapshot` (`yes_dollars_fp`,
     `no_dollars_fp`) followed by incremental `orderbook_delta` frames carrying signed size
     changes (`delta_fp`, so `is_absolute_size=False`), per-subscription `seq` integers, and
     exchange `clock` logical timestamps (added Nov 20, 2026). Legacy `no` cent arrays (where
     prices are quoted in NO-bid space) are inverted via `YES_ask = 100 - NO_bid`.

2. Polymarket Global CLOB (`wss://ws-subscriptions-clob.polymarket.com/ws/market`) &
   Polymarket US (`wss://api.polymarket.us/v1/ws/markets`):
   - **Zero-Auth Public Feed**: Keyed by ERC-1155 outcome `assets_ids`. We subscribe strictly
     to each pair's **YES** token ID (`poly_yes_token_id`) because binary complementarity maps
     YES Bids `(p_bid, sz)` directly onto synthetic NO Asks `(100 - p_bid, sz)` inside `L2OrderBook`,
     eliminating redundant double-counting across YES/NO token channels.
   - **Absolute Level Replacement**: Unlike Kalshi's signed deltas, Polymarket `price_change`
     messages report the **new total resting size** at `(price, side)` (`is_absolute_size=True`),
     where `size == 0` instructs the local book to delete that price level immediately.
   - **Batched vs. Flat Payloads**: Polymarket frames can arrive as a JSON list `[...]` or a
     single dict, and `price_change` can either nest an array under `"changes"` or inline a
     single `(asset_id, price, side, size)` tuple at the top level. Both shapes are normalized.

3. Automatic Sequence-Gap Resynchronization:
   - If `UnifiedEventBus` detects a skipped Kalshi `seq` number (`SequenceGapError`), it marks
     the affected book `synced = False` and appends to `bus.sequence_gaps`. `_kalshi_loop()`
     checks `len(bus.sequence_gaps)` after each frame and immediately tears down + reconnects
     the socket so Kalshi transmits a fresh `orderbook_snapshot` before any further trading.
"""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import json
import math
import time
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from .bus import MarketEvent, UnifiedEventBus
from .models import (
    BookSide,
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderSide,
    TradePrintEvent,
    Venue,
    monotonic_epoch_ns,
)
from .orderbook import EventSlateState, SingleMarketState
from .storage import ParquetTickRecorder


# Canonical November 2026 WebSocket endpoints
KALSHI_PROD_WS_URL = "wss://external-api-ws.kalshi.com/trade-api/ws/v2"
KALSHI_DEMO_WS_URL = "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2"
KALSHI_WS_SIGN_PATH = "/trade-api/ws/v2"

POLY_GLOBAL_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
POLY_US_WS_URL = "wss://api.polymarket.us/v1/ws/markets"


def sign_kalshi_request_headers(
    api_key_id: str,
    private_key_pem: bytes | ed25519.Ed25519PrivateKey | rsa.RSAPrivateKey,
    method: str,
    path: str,
    timestamp_ms: Optional[int] = None,
) -> Dict[str, str]:
    """
    Constructs authenticated headers (`KALSHI-ACCESS-KEY`, `KALSHI-ACCESS-TIMESTAMP`,
    `KALSHI-ACCESS-SIGNATURE`) for any Kalshi Trade API v2 REST or WebSocket request.

    Kalshi V2 Signing Specification:
      * Strip any `?query=...` string from `path` before signing.
      * Sign `UTF8(f"{timestamp_ms}{method.upper()}{clean_path}")` using either:
          - `Ed25519PrivateKey` (Kalshi Oct 2026+ default; RFC 8032 pure EdDSA)
          - `RSAPrivateKey`     (`>= 2048` bits; RSA-PSS with MGF1-SHA256 and 32-byte salt)
    """
    from .security_guard import load_and_audit_private_key

    ts_str = str(timestamp_ms if timestamp_ms is not None else int(time.time() * 1000))
    clean_path = path.split("?", 1)[0]
    if ".." in clean_path or "\r" in clean_path or "\n" in clean_path:
        raise PermissionError(f"Refusing to sign malformed Kalshi path: {clean_path!r}")
    message = f"{ts_str}{method.upper()}{clean_path}".encode("utf-8")

    priv_key = load_and_audit_private_key(private_key_pem)
    if isinstance(priv_key, ed25519.Ed25519PrivateKey):
        sig_bytes = priv_key.sign(message)
    elif isinstance(priv_key, rsa.RSAPrivateKey):
        sig_bytes = priv_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=hashes.SHA256.digest_size,
            ),
            hashes.SHA256(),
        )
    else:
        raise TypeError(f"Unsupported Kalshi private key type: {type(priv_key).__name__}")

    return {
        "KALSHI-ACCESS-KEY": api_key_id,
        "KALSHI-ACCESS-TIMESTAMP": ts_str,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig_bytes).decode("ascii"),
    }


def sign_kalshi_ws_headers(
    api_key_id: str,
    private_key_pem: bytes | ed25519.Ed25519PrivateKey | rsa.RSAPrivateKey,
    timestamp_ms: Optional[int] = None,
) -> Dict[str, str]:
    """
    Constructs authenticated HTTP Upgrade headers for Kalshi WebSocket v2
    (`GET /trade-api/ws/v2`).
    """
    return sign_kalshi_request_headers(
        api_key_id=api_key_id,
        private_key_pem=private_key_pem,
        method="GET",
        path=KALSHI_WS_SIGN_PATH,
        timestamp_ms=timestamp_ms,
    )


def _has_val(value: object) -> bool:
    """Returns True if `value` is non-None and (when string) non-empty after stripping."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return True


def _safe_finite_float(raw: object, default: Optional[float] = None) -> Optional[float]:
    """Parses `raw` as a finite float; returns `default` on None/bool/malformed/NaN/Inf."""
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return default
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _safe_ws_int(
    val: Any,
    default: Optional[int] = None,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> Optional[int]:
    """Safely parses a WebSocket integer field, rejecting bools, floats with fractions, and out-of-range values."""
    if val is None or isinstance(val, bool):
        return default
    try:
        if isinstance(val, int):
            iv = val
        elif isinstance(val, float):
            if not math.isfinite(val) or not val.is_integer():
                return default
            iv = int(val)
        elif isinstance(val, str):
            s = val.strip()
            if not s:
                return default
            iv = int(s)
        else:
            return default
    except (TypeError, ValueError, OverflowError):
        return default
    if min_val is not None and iv < min_val:
        return default
    if max_val is not None and iv > max_val:
        return default
    return iv


def _to_cents(raw_price: object, from_dollars: Optional[bool] = None) -> float:
    """
    Normalizes wire prices onto our unified YES-cent scale `(0.0, 100.0]`.

    Examples:
      - Fixed-point dollar string `"0.5600"` -> `56.0` cents
      - Boundary dollar string `"1.0000"`    -> `100.0` cents
      - Boundary dollar string `"0.0000"`    -> `0.0` cents
      - Float `1.0` with `from_dollars=True` -> `100.0` cents
      - Legacy integer cents `56`            -> `56.0` cents
      - Empty / `None`                       -> `0.0` cents
    """
    if raw_price is None or isinstance(raw_price, bool):
        return 0.0
    if isinstance(raw_price, str):
        s = raw_price.strip()
        if not s:
            return 0.0
        has_decimal_dot = "." in s
        frac_digits = len(s.split(".")[-1]) if has_decimal_dot else 0
        try:
            val = float(s)
        except ValueError:
            return 0.0
    else:
        has_decimal_dot = False
        frac_digits = 0
        try:
            val = float(raw_price)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0

    if not math.isfinite(val):
        return 0.0
    if from_dollars is True:
        return round(val * 100.0, 2)
    if from_dollars is False:
        return round(val, 2)
    if has_decimal_dot and frac_digits >= 2 and 0.0 <= val <= 1.0:
        return round(val * 100.0, 2)
    return round(val, 2)


def _parse_ts_ms(raw_ts: object, fallback_ms: Optional[int] = None) -> int:
    """
    Normalizes exchange timestamps (Unix seconds, Unix ms, numeric strings, or ISO-8601)
    to integer epoch milliseconds.
    """
    fb = fallback_ms if fallback_ms is not None else int(time.time() * 1000)
    if not _has_val(raw_ts) or isinstance(raw_ts, bool):
        return fb

    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        if not math.isfinite(val):
            return fb
        if 0.0 < val < 1_000_000_000_000.0:
            return int(round(val * 1000.0))
        return int(round(val))

    s = str(raw_ts).strip()
    try:
        val = float(s)
        if not math.isfinite(val):
            return fb
        if 0.0 < val < 1_000_000_000_000.0:
            return int(round(val * 1000.0))
        return int(round(val))
    except ValueError:
        pass

    s_iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        dt_obj = datetime.fromisoformat(s_iso)
    except ValueError:
        return fb
    if dt_obj.tzinfo is None:
        dt_obj = dt_obj.replace(tzinfo=timezone.utc)
    return int(round(dt_obj.timestamp() * 1000.0))


def _extract_kalshi_ts_ms(
    frame: Dict[str, object],
    msg: Dict[str, object],
    fallback_ms: Optional[int] = None,
) -> int:
    """
    Extracts Kalshi exchange timestamp in ms across `ts_ms`, `sending_ts_ms`, ISO `time`,
    and Unix-seconds `ts` fields.
    """
    fb = fallback_ms if fallback_ms is not None else int(time.time() * 1000)
    candidates = (
        msg.get("ts_ms"),
        msg.get("sending_ts_ms"),
        frame.get("sending_ts_ms"),
        frame.get("ts_ms"),
        msg.get("time"),
        frame.get("time"),
        msg.get("ts"),
        frame.get("ts"),
    )
    for cand in candidates:
        if _has_val(cand):
            return _parse_ts_ms(cand, fallback_ms=fb)
    return fb


def parse_kalshi_ws_frame(
    raw_json: str,
    ticker_to_pair: Dict[str, str],
    recv_ns: Optional[int] = None,
    default_use_yes_price: bool = False,
) -> List[MarketEvent]:
    """
    Translates a single raw Kalshi WebSocket JSON frame into normalized `MarketEvent` instances.

    Timestamping Discipline:
      - `recv_ns` is stamped immediately on arrival via `time.monotonic_ns()` so local
        lead-lag latency measurements are immune to NTP wall-clock slews.
      - `exchange_ts_ms` normalizes Kalshi's `ts_ms` / `sending_ts_ms` / ISO `time` /
        Unix-seconds `ts` to epoch milliseconds.
    """
    now_ns = recv_ns if recv_ns is not None else monotonic_epoch_ns()
    frame = json.loads(raw_json)
    if not isinstance(frame, dict):
        return []
    mtype = frame.get("type")
    msg = frame.get("msg") or {}
    if not isinstance(msg, dict):
        return []
    raw_seq = frame.get("seq") if frame.get("seq") is not None else msg.get("seq")
    seq_val = (
        _safe_ws_int(raw_seq, default=-1, min_val=0, max_val=10**15)
        if raw_seq is not None
        else None
    )
    ticker = str(msg.get("market_ticker") or "")

    # Ignore control acks (`type == "subscribed"`), heartbeats, or unsubscribed tickers
    pair_id = ticker_to_pair.get(ticker)
    if not pair_id:
        return []

    exch_ts_ms = _extract_kalshi_ts_ms(frame, msg)
    raw_clock = msg.get("clock")
    clock_val = (
        _safe_ws_int(raw_clock, default=None, min_val=0, max_val=10**18)
        if raw_clock is not None
        else None
    )

    if msg.get("use_yes_price") is not None:
        use_yes_price = bool(msg["use_yes_price"])
    elif frame.get("use_yes_price") is not None:
        use_yes_price = bool(frame["use_yes_price"])
    else:
        use_yes_price = bool(default_use_yes_price)

    if mtype == "orderbook_snapshot":
        yes_bids: List[Tuple[float, float]] = []
        yes_asks: List[Tuple[float, float]] = []

        # 1. Extract resting YES bids (either V2 fixed-point `yes_dollars_fp`/`yes_dollars` or legacy `yes`)
        if isinstance(msg.get("yes_dollars_fp"), list) and msg["yes_dollars_fp"]:
            raw_yes = msg["yes_dollars_fp"]
            yes_from_dollars: Optional[bool] = True
        elif isinstance(msg.get("yes_dollars"), list) and msg["yes_dollars"]:
            raw_yes = msg["yes_dollars"]
            yes_from_dollars = True
        else:
            raw_yes = msg.get("yes") or []
            yes_from_dollars = None

        for lvl in raw_yes:
            if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                continue
            p_raw, sz_raw = lvl[0], lvl[1]
            if _safe_finite_float(p_raw) is None:
                continue
            sz = _safe_finite_float(sz_raw)
            if sz is None or sz < 0.0:
                continue
            yes_p = _to_cents(p_raw, from_dollars=yes_from_dollars)
            if 0.0 <= yes_p <= 100.0:
                yes_bids.append((yes_p, sz))

        # 2. Extract resting NO bids -> map onto YES Asks:
        #    - When `use_yes_price` is True, `no_dollars_fp` / `no_dollars` is ALREADY expressed
        #      as the equivalent YES ask price in dollars (e.g., "0.5600" -> 56c YES ask).
        #    - When `use_yes_price` is False (Kalshi WS v2 default), `no_dollars_fp` / `no_dollars`
        #      and legacy `no` arrays quote NO-bid prices, which invert to `100.0 - p_no`.
        raw_no_dollars = None
        if isinstance(msg.get("no_dollars_fp"), list) and msg["no_dollars_fp"]:
            raw_no_dollars = msg["no_dollars_fp"]
        elif isinstance(msg.get("no_dollars"), list) and msg["no_dollars"]:
            raw_no_dollars = msg["no_dollars"]

        if raw_no_dollars is not None:
            for lvl in raw_no_dollars:
                if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                    continue
                p_raw, sz_raw = lvl[0], lvl[1]
                if _safe_finite_float(p_raw) is None:
                    continue
                sz = _safe_finite_float(sz_raw)
                if sz is None or sz < 0.0:
                    continue
                p_c = _to_cents(p_raw, from_dollars=True)
                yes_p = p_c if use_yes_price else round(100.0 - p_c, 2)
                if 0.0 <= yes_p <= 100.0:
                    yes_asks.append((yes_p, sz))
        elif isinstance(msg.get("no"), list) and msg["no"]:
            for lvl in msg["no"]:
                if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                    continue
                p_raw, sz_raw = lvl[0], lvl[1]
                if _safe_finite_float(p_raw) is None:
                    continue
                sz = _safe_finite_float(sz_raw)
                if sz is None or sz < 0.0:
                    continue
                no_c = _to_cents(p_raw, from_dollars=None)
                yes_p = round(100.0 - no_c, 2)
                if 0.0 <= yes_p <= 100.0:
                    yes_asks.append((yes_p, sz))

        return [
            L2SnapshotEvent(
                pair_id=pair_id,
                venue=Venue.KALSHI,
                yes_bids=tuple(yes_bids),
                yes_asks=tuple(yes_asks),
                exchange_ts_ms=exch_ts_ms,
                recv_ns=now_ns,
                seq=seq_val,
                clock=clock_val,
            )
        ]

    if mtype == "orderbook_delta":
        raw_side = str(msg.get("side") or "yes").lower()
        if _has_val(msg.get("price_dollars")):
            if _safe_finite_float(msg["price_dollars"]) is None:
                return []
            p_c = _to_cents(msg["price_dollars"], from_dollars=True)
            has_price_dollars = True
        elif _has_val(msg.get("price")):
            if _safe_finite_float(msg["price"]) is None:
                return []
            p_c = _to_cents(msg["price"], from_dollars=None)
            has_price_dollars = False
        else:
            return []

        if _has_val(msg.get("delta_fp")):
            d_raw = msg["delta_fp"]
        elif _has_val(msg.get("delta")):
            d_raw = msg["delta"]
        else:
            d_raw = 0.0
        d_val = _safe_finite_float(d_raw)
        if d_val is None:
            return []

        if raw_side == "yes":
            book_side = BookSide.BID
            yes_price = p_c
        else:
            # A resting limit order on Kalshi's NO side is liquidity offering to take the other
            # side of a YES buy -> maps to `BookSide.ASK` in unified YES space.
            book_side = BookSide.ASK
            if use_yes_price and (has_price_dollars or msg.get("use_yes_price") is True):
                yes_price = p_c
            else:
                yes_price = round(100.0 - p_c, 2)

        if yes_price < 0.0 or yes_price > 100.0:
            return []

        return [
            L2DeltaEvent(
                pair_id=pair_id,
                venue=Venue.KALSHI,
                side=book_side,
                price_cents=yes_price,
                new_size=d_val,
                is_absolute_size=False,  # Kalshi deltas are signed increments/decrements!
                exchange_ts_ms=exch_ts_ms,
                recv_ns=now_ns,
                seq=seq_val,
                clock=clock_val,
            )
        ]

    if mtype == "ticker":
        out: List[MarketEvent] = []
        yes_bids = []
        yes_asks = []

        if _has_val(msg.get("yes_bid_dollars")) and _safe_finite_float(msg["yes_bid_dollars"]) is not None:
            bid_c = _to_cents(msg["yes_bid_dollars"], from_dollars=True)
        elif _has_val(msg.get("yes_bid")) and _safe_finite_float(msg["yes_bid"]) is not None:
            bid_c = _to_cents(msg["yes_bid"], from_dollars=None)
        else:
            bid_c = 0.0

        if 0.0 < bid_c <= 100.0:
            bid_sz_raw = (
                msg["yes_bid_size_fp"]
                if _has_val(msg.get("yes_bid_size_fp"))
                else msg.get("yes_bid_size")
            )
            bid_sz = _safe_finite_float(bid_sz_raw, 1.0) if _has_val(bid_sz_raw) else 1.0
            if bid_sz is not None and bid_sz > 0.0:
                yes_bids.append((bid_c, bid_sz))

        used_no_bid = False
        if _has_val(msg.get("yes_ask_dollars")) and _safe_finite_float(msg["yes_ask_dollars"]) is not None:
            ask_c = _to_cents(msg["yes_ask_dollars"], from_dollars=True)
        elif _has_val(msg.get("yes_ask")) and _safe_finite_float(msg["yes_ask"]) is not None:
            ask_c = _to_cents(msg["yes_ask"], from_dollars=None)
        elif _has_val(msg.get("no_bid_dollars")) and _safe_finite_float(msg["no_bid_dollars"]) is not None:
            used_no_bid = True
            ask_c = round(100.0 - _to_cents(msg["no_bid_dollars"], from_dollars=True), 2)
        elif _has_val(msg.get("no_bid")) and _safe_finite_float(msg["no_bid"]) is not None:
            used_no_bid = True
            ask_c = round(100.0 - _to_cents(msg["no_bid"], from_dollars=None), 2)
        else:
            ask_c = 0.0

        if 0.0 < ask_c <= 100.0:
            if _has_val(msg.get("yes_ask_size_fp")):
                ask_sz_raw = msg["yes_ask_size_fp"]
            elif _has_val(msg.get("yes_ask_size")):
                ask_sz_raw = msg["yes_ask_size"]
            elif used_no_bid and _has_val(msg.get("no_bid_size_fp")):
                ask_sz_raw = msg["no_bid_size_fp"]
            elif used_no_bid and _has_val(msg.get("no_bid_size")):
                ask_sz_raw = msg["no_bid_size"]
            else:
                ask_sz_raw = None
            ask_sz = _safe_finite_float(ask_sz_raw, 1.0) if _has_val(ask_sz_raw) else 1.0
            if ask_sz is not None and ask_sz > 0.0:
                yes_asks.append((ask_c, ask_sz))

        if yes_bids or yes_asks:
            out.append(
                L2SnapshotEvent(
                    pair_id=pair_id,
                    venue=Venue.KALSHI,
                    yes_bids=tuple(yes_bids),
                    yes_asks=tuple(yes_asks),
                    exchange_ts_ms=exch_ts_ms,
                    recv_ns=now_ns,
                    seq=seq_val,
                    clock=clock_val,
                    fidelity=FidelityTier.L1_QUOTE,
                )
            )

        if _has_val(msg.get("price_dollars")) and _safe_finite_float(msg["price_dollars"]) is not None:
            tp_c = _to_cents(msg["price_dollars"], from_dollars=True)
        elif _has_val(msg.get("last_price_dollars")) and _safe_finite_float(msg["last_price_dollars"]) is not None:
            tp_c = _to_cents(msg["last_price_dollars"], from_dollars=True)
        elif _has_val(msg.get("price")) and _safe_finite_float(msg["price"]) is not None:
            tp_c = _to_cents(msg["price"], from_dollars=None)
        elif _has_val(msg.get("last_price")) and _safe_finite_float(msg["last_price"]) is not None:
            tp_c = _to_cents(msg["last_price"], from_dollars=None)
        else:
            tp_c = 0.0

        ts_raw = (
            msg["last_trade_size_fp"]
            if _has_val(msg.get("last_trade_size_fp"))
            else msg.get("last_trade_size")
        )
        t_sz = _safe_finite_float(ts_raw) if _has_val(ts_raw) else None
        if 0.0 < tp_c <= 100.0 and t_sz is not None and t_sz > 0.0:
            raw_tside = str(
                msg.get("taker_side")
                or msg.get("taker_outcome_side")
                or msg.get("taker_book_side")
                or msg.get("side")
                or "yes"
            ).lower()
            tside = OrderSide.NO if raw_tside in ("no", "sell") else OrderSide.YES
            out.append(
                TradePrintEvent(
                    pair_id=pair_id,
                    venue=Venue.KALSHI,
                    side=tside,
                    price_cents=tp_c,
                    size=t_sz,
                    exchange_ts_ms=exch_ts_ms,
                    recv_ns=now_ns,
                    trade_id=str(msg.get("trade_id", "")),
                    fidelity=FidelityTier.L1_QUOTE,
                )
            )

        return out

    if mtype == "trade":
        raw_tside = str(
            msg.get("taker_side")
            or msg.get("taker_outcome_side")
            or msg.get("taker_book_side")
            or "yes"
        ).lower()
        taker_side = OrderSide.NO if raw_tside in ("no", "sell") else OrderSide.YES

        if _has_val(msg.get("yes_price_dollars")):
            if _safe_finite_float(msg["yes_price_dollars"]) is None:
                return []
            yes_price_c = _to_cents(msg["yes_price_dollars"], from_dollars=True)
        elif _has_val(msg.get("yes_price")):
            if _safe_finite_float(msg["yes_price"]) is None:
                return []
            yes_price_c = _to_cents(msg["yes_price"], from_dollars=None)
        elif _has_val(msg.get("no_price_dollars")):
            if _safe_finite_float(msg["no_price_dollars"]) is None:
                return []
            yes_price_c = round(100.0 - _to_cents(msg["no_price_dollars"], from_dollars=True), 2)
        elif _has_val(msg.get("no_price")):
            if _safe_finite_float(msg["no_price"]) is None:
                return []
            yes_price_c = round(100.0 - _to_cents(msg["no_price"], from_dollars=None), 2)
        elif _has_val(msg.get("price_dollars")):
            if _safe_finite_float(msg["price_dollars"]) is None:
                return []
            yes_price_c = _to_cents(msg["price_dollars"], from_dollars=True)
        elif _has_val(msg.get("price")):
            if _safe_finite_float(msg["price"]) is None:
                return []
            yes_price_c = _to_cents(msg["price"], from_dollars=None)
        else:
            return []

        c_raw = (
            msg["count_fp"]
            if _has_val(msg.get("count_fp"))
            else (msg["count"] if _has_val(msg.get("count")) else 1)
        )
        c_val = _safe_finite_float(c_raw)
        if c_val is None or c_val <= 0.0 or yes_price_c < 0.0 or yes_price_c > 100.0:
            return []
        return [
            TradePrintEvent(
                pair_id=pair_id,
                venue=Venue.KALSHI,
                side=taker_side,
                price_cents=yes_price_c,
                size=c_val,
                exchange_ts_ms=exch_ts_ms,
                recv_ns=now_ns,
                trade_id=str(msg.get("trade_id", "")),
            )
        ]

    return []


def parse_polymarket_ws_frame(
    raw_json: str,
    yes_token_to_pair: Dict[str, str],
    venue: Venue = Venue.POLY_GLOBAL,
    recv_ns: Optional[int] = None,
) -> List[MarketEvent]:
    """
    Translates Polymarket CLOB WebSocket frames (`book`, `price_change`, `last_trade_price`)
    into normalized `MarketEvent` instances.

    Handles three Polymarket wire nuances:
      1. Top-level JSON may be either a single event dict or a batched `list[dict]`.
      2. `price_change` may contain a `"changes"` array of level updates OR flat fields on `item`.
      3. `size` on `price_change` is ALWAYS the absolute remaining depth at that price level
         (`is_absolute_size=True`); `0` removes the level from `L2OrderBook`.
    """
    now_ns = recv_ns if recv_ns is not None else monotonic_epoch_ns()
    decoded = json.loads(raw_json)
    frames = decoded if isinstance(decoded, list) else [decoded]
    events: List[MarketEvent] = []

    for item in frames:
        if not isinstance(item, dict):
            continue
        etype = item.get("event_type") or item.get("type")
        asset_id = str(item.get("asset_id", ""))
        raw_ts = (
            item.get("timestamp")
            if _has_val(item.get("timestamp"))
            else (
                item.get("ts_ms")
                if _has_val(item.get("ts_ms"))
                else (item.get("time") if _has_val(item.get("time")) else item.get("ts"))
            )
        )
        ts_ms = _parse_ts_ms(raw_ts)

        if etype in ("book", "book_snapshot"):
            pair_id = yes_token_to_pair.get(asset_id)
            if not pair_id:
                continue
            bids_list: List[Tuple[float, float]] = []
            for b in item.get("bids", []):
                if not isinstance(b, dict):
                    continue
                if _safe_finite_float(b.get("price")) is None:
                    continue
                sz = _safe_finite_float(b.get("size"))
                if sz is None or sz < 0.0:
                    continue
                p_c = _to_cents(b["price"], from_dollars=True)
                if 0.0 <= p_c <= 100.0:
                    bids_list.append((p_c, sz))
            asks_list: List[Tuple[float, float]] = []
            for a in item.get("asks", []):
                if not isinstance(a, dict):
                    continue
                if _safe_finite_float(a.get("price")) is None:
                    continue
                sz = _safe_finite_float(a.get("size"))
                if sz is None or sz < 0.0:
                    continue
                p_c = _to_cents(a["price"], from_dollars=True)
                if 0.0 <= p_c <= 100.0:
                    asks_list.append((p_c, sz))
            events.append(
                L2SnapshotEvent(
                    pair_id=pair_id,
                    venue=venue,
                    yes_bids=tuple(bids_list),
                    yes_asks=tuple(asks_list),
                    exchange_ts_ms=ts_ms,
                    recv_ns=now_ns,
                )
            )

        elif etype == "price_change":
            changes = item.get("changes")
            if changes is None:
                # Flat single-update schema: {"event_type": "price_change", "asset_id": ..., "price": ..., "side": ..., "size": ...}
                changes = [item]
            for ch in changes:
                if not isinstance(ch, dict):
                    continue
                aid = str(ch.get("asset_id", asset_id))
                pair_id = yes_token_to_pair.get(aid)
                if not pair_id:
                    continue
                raw_side = str(ch.get("side") or ch.get("change_side") or "BUY").upper()
                bside = BookSide.BID if raw_side in ("BUY", "BID") else BookSide.ASK
                if _has_val(ch.get("price")):
                    p_val = ch["price"]
                elif _has_val(ch.get("change_price")):
                    p_val = ch["change_price"]
                else:
                    continue
                s_val = (
                    ch["size"]
                    if _has_val(ch.get("size"))
                    else (ch["change_size"] if _has_val(ch.get("change_size")) else 0.0)
                )
                if _safe_finite_float(p_val) is None:
                    continue
                s_num = _safe_finite_float(s_val)
                if s_num is None or s_num < 0.0:
                    continue
                p_c = _to_cents(p_val, from_dollars=True)
                if p_c < 0.0 or p_c > 100.0:
                    continue
                events.append(
                    L2DeltaEvent(
                        pair_id=pair_id,
                        venue=venue,
                        side=bside,
                        price_cents=p_c,
                        new_size=s_num,
                        is_absolute_size=True,  # Polymarket sends absolute remaining level depth!
                        exchange_ts_ms=ts_ms,
                        recv_ns=now_ns,
                    )
                )

        elif etype == "last_trade_price":
            pair_id = yes_token_to_pair.get(asset_id)
            if not pair_id:
                continue
            side = OrderSide.YES if str(item.get("side", "BUY")).upper() == "BUY" else OrderSide.NO
            if not _has_val(item.get("price")):
                continue
            p_val = item["price"]
            s_val = item["size"] if _has_val(item.get("size")) else 1.0
            if _safe_finite_float(p_val) is None:
                continue
            s_num = _safe_finite_float(s_val)
            if s_num is None or s_num <= 0.0:
                continue
            p_c = _to_cents(p_val, from_dollars=True)
            if p_c < 0.0 or p_c > 100.0:
                continue
            events.append(
                TradePrintEvent(
                    pair_id=pair_id,
                    venue=venue,
                    side=side,
                    price_cents=p_c,
                    size=s_num,
                    exchange_ts_ms=ts_ms,
                    recv_ns=now_ns,
                )
            )

    return events


class LiveIngestorSupervisor:
    """
    Supervises concurrent Kalshi + Polymarket WebSocket connections with exponential-backoff
    reconnection, Zstd-Parquet tick recording, and automatic sequence-gap resync.

    Supports cross-venue `MatchedPair`s as well as single-venue Kalshi `SingleMarketState`
    / `MarketInstrument` markets and multi-strike `EventSlateState` legs.

    DESIGN FOR TESTABILITY
    ----------------------
    `ingest_kalshi_stream` and `ingest_polymarket_stream` accept generic `AsyncIterator[str]`
    frame streams so deterministic unit tests can feed synthetic wire transcripts (including
    sequence-gap injections) without opening network sockets. `run_live_websockets` wraps them
    with production TLS sockets via lazy `import websockets`.
    """

    def __init__(
        self,
        pairs: Iterable[MatchedPair],
        bus: UnifiedEventBus,
        recorder: Optional[ParquetTickRecorder] = None,
        poly_venue: Venue = Venue.POLY_GLOBAL,
        single_markets: Optional[Iterable[Union[MarketInstrument, SingleMarketState]]] = None,
        slates: Optional[Iterable[EventSlateState]] = None,
        include_bus_markets: bool = True,
        use_yes_price: bool = False,
        kalshi_channels: Optional[Sequence[str]] = None,
        private_ws_callback: Optional[Any] = None,
        kalshi_client: Optional[Any] = None,
    ) -> None:
        self.pairs = list(pairs)
        self.bus = bus
        self.recorder = recorder
        self.poly_venue = poly_venue
        self.use_yes_price = bool(use_yes_price)
        self.private_ws_callback = private_ws_callback
        self.kalshi_client = kalshi_client
        self.gap_resync_count: int = 0
        self.kalshi_channels: Tuple[str, ...] = (
            tuple(kalshi_channels) if kalshi_channels is not None else ("orderbook_delta", "trade")
        )

        # O(1) lookup tables mapping venue-native identifiers -> canonical internal `pair_id`/`market_id`
        self.ticker_to_pair: Dict[str, str] = {}
        self.yes_token_to_pair: Dict[str, str] = {}

        for p in self.pairs:
            if p.kalshi_ticker:
                self.ticker_to_pair[p.kalshi_ticker] = p.pair_id
            if p.poly_yes_token_id:
                self.yes_token_to_pair[p.poly_yes_token_id] = p.pair_id

        for item in single_markets or ():
            sm = item if isinstance(item, SingleMarketState) else SingleMarketState(item)
            inst = sm.instrument
            if inst.market_id not in self.bus.single_markets:
                self.bus.register_market(sm)
            if inst.kalshi_ticker and inst.venue == Venue.KALSHI:
                self.ticker_to_pair.setdefault(inst.kalshi_ticker, inst.market_id)

        for sl in slates or ():
            if sl.slate_id not in self.bus.slates:
                self.bus.register_slate(sl)
            for leg in sl.legs.values():
                inst = leg.instrument
                if inst.kalshi_ticker and inst.venue == Venue.KALSHI:
                    self.ticker_to_pair.setdefault(inst.kalshi_ticker, inst.market_id)

        if include_bus_markets:
            for sm in self.bus.single_markets.values():
                inst = sm.instrument
                if inst.kalshi_ticker and inst.venue == Venue.KALSHI:
                    self.ticker_to_pair.setdefault(inst.kalshi_ticker, inst.market_id)
            for sl in self.bus.slates.values():
                for leg in sl.legs.values():
                    inst = leg.instrument
                    if inst.kalshi_ticker and inst.venue == Venue.KALSHI:
                        self.ticker_to_pair.setdefault(inst.kalshi_ticker, inst.market_id)

    async def _publish_kalshi_event(self, ev: MarketEvent) -> None:
        """
        Records and publishes a parsed Kalshi event while preventing L1 `"ticker"` snapshots
        from overwriting deeper L2 levels or wiping `book.last_seq` on an already-synced
        L2 book (`orderbook_snapshot`/`orderbook_delta`).
        """
        if isinstance(ev, L2SnapshotEvent) and ev.fidelity == FidelityTier.L1_QUOTE:
            book = self.bus.resolve_book(ev.pair_id, ev.venue)
            if book is not None and book.synced and book.last_seq is not None:
                has_bids = book.best_yes_bid is not None
                has_asks = book.best_yes_ask is not None
                if has_bids and has_asks:
                    return
                # Backfill any side that had zero depth in the initial L2 snapshot using
                # non-destructive seq=None absolute deltas so `book.last_seq` stays intact.
                backfill_events: List[MarketEvent] = []
                if not has_bids:
                    for px_c, sz in ev.yes_bids:
                        backfill_events.append(
                            L2DeltaEvent(
                                pair_id=ev.pair_id,
                                venue=ev.venue,
                                side=BookSide.BID,
                                price_cents=px_c,
                                new_size=sz,
                                is_absolute_size=True,
                                exchange_ts_ms=ev.exchange_ts_ms,
                                recv_ns=ev.recv_ns,
                                seq=None,
                                clock=ev.clock,
                                fidelity=FidelityTier.L1_QUOTE,
                            )
                        )
                if not has_asks:
                    for px_c, sz in ev.yes_asks:
                        backfill_events.append(
                            L2DeltaEvent(
                                pair_id=ev.pair_id,
                                venue=ev.venue,
                                side=BookSide.ASK,
                                price_cents=px_c,
                                new_size=sz,
                                is_absolute_size=True,
                                exchange_ts_ms=ev.exchange_ts_ms,
                                recv_ns=ev.recv_ns,
                                seq=None,
                                clock=ev.clock,
                                fidelity=FidelityTier.L1_QUOTE,
                            )
                        )
                for dev in backfill_events:
                    if self.recorder:
                        self.recorder.record(dev)
                    await self.bus.publish(dev)
                return

        if self.recorder:
            self.recorder.record(ev)
        await self.bus.publish(ev)

    async def resync_gapped_kalshi_markets(self, gapped_pair_ids: Iterable[str]) -> int:
        """
        Fetches authoritative Kalshi REST `/markets/{ticker}/orderbook` snapshots on a
        worker thread (`asyncio.to_thread`) and publishes `L2SnapshotEvent`s to resync
        quarantined books without blocking the event loop.
        """
        if self.kalshi_client is None or not hasattr(self.kalshi_client, "get_market_orderbook"):
            return 0
        pair_to_ticker = {pid: tkr for tkr, pid in self.ticker_to_pair.items()}
        resynced = 0
        for pid in dict.fromkeys(gapped_pair_ids):
            ticker = pair_to_ticker.get(pid)
            if not ticker:
                continue
            try:
                resp = await asyncio.to_thread(self.kalshi_client.get_market_orderbook, ticker)
            except Exception:
                continue
            if not isinstance(resp, dict):
                continue
            ob_msg: Dict[str, Any] = {"market_ticker": ticker}
            if isinstance(resp.get("orderbook"), dict):
                ob_msg.update(resp["orderbook"])
            if isinstance(resp.get("orderbook_fp"), dict):
                ob_msg.update(resp["orderbook_fp"])
            if "yes" not in ob_msg and "yes_dollars" not in ob_msg and "yes_dollars_fp" not in ob_msg:
                if "no" not in ob_msg and "no_dollars" not in ob_msg and "no_dollars_fp" not in ob_msg:
                    continue
            synth_raw = json.dumps({"type": "orderbook_snapshot", "msg": ob_msg})
            for ev in parse_kalshi_ws_frame(
                synth_raw,
                self.ticker_to_pair,
                recv_ns=monotonic_epoch_ns(),
                default_use_yes_price=False,
            ):
                await self._publish_kalshi_event(ev)
                resynced += 1
                self.gap_resync_count += 1
        return resynced

    async def ingest_kalshi_stream(self, raw_frames: AsyncIterator[str]) -> None:
        """Consumes an async iterator of raw Kalshi JSON frames -> Parquet recorder -> EventBus."""
        async for raw in raw_frames:
            if self.private_ws_callback is not None and (
                '"fill"' in raw or '"user_order' in raw or '"order_group_update' in raw
            ):
                self.private_ws_callback(raw)
            for ev in parse_kalshi_ws_frame(
                raw,
                self.ticker_to_pair,
                default_use_yes_price=self.use_yes_price,
            ):
                await self._publish_kalshi_event(ev)

    async def ingest_polymarket_stream(self, raw_frames: AsyncIterator[str]) -> None:
        """Consumes an async iterator of raw Polymarket JSON frames -> Parquet recorder -> EventBus."""
        async for raw in raw_frames:
            for ev in parse_polymarket_ws_frame(raw, self.yes_token_to_pair, venue=self.poly_venue):
                if self.recorder:
                    self.recorder.record(ev)
                await self.bus.publish(ev)

    async def run_live_websockets(
        self,
        kalshi_key_id: str,
        kalshi_private_pem: object,
        kalshi_ws_url: str = KALSHI_PROD_WS_URL,
        poly_ws_url: str = POLY_GLOBAL_WS_URL,
    ) -> None:
        """
        Production laptop entrypoint (`pip install websockets`).
        Runs Kalshi WS v2 and Polymarket CLOB WS concurrently inside a single `asyncio` loop.
        """
        import websockets  # Lazy import keeps offline test environments dependency-light
        from .security_guard import build_hardened_ssl_context, load_and_audit_private_key

        parsed_priv_key = (
            load_and_audit_private_key(kalshi_private_pem)
            if (kalshi_key_id and kalshi_private_pem is not None)
            else None
        )
        tls_ctx = build_hardened_ssl_context()

        async def _kalshi_loop() -> None:
            if not self.ticker_to_pair or parsed_priv_key is None or not kalshi_key_id:
                return
            if not str(kalshi_ws_url).lower().startswith("wss://"):
                raise PermissionError(f"Refusing non-WSS authenticated Kalshi URL: {kalshi_ws_url!r}")
            backoff = 1.0
            gap_retries = 0
            while True:
                try:
                    # Re-sign fresh timestamp headers on every connection / reconnection attempt
                    # (Kalshi rejects handshake timestamps skewed by more than ~30 seconds).
                    headers = sign_kalshi_ws_headers(kalshi_key_id, parsed_priv_key)
                    async with websockets.connect(
                        kalshi_ws_url,
                        additional_headers=headers,
                        ssl=tls_ctx,
                        max_size=2_097_152,
                        ping_interval=20,
                        ping_timeout=10,
                    ) as ws:
                        backoff = 1.0
                        params: Dict[str, object] = {
                            "channels": list(self.kalshi_channels),
                            "market_tickers": list(self.ticker_to_pair.keys()),
                        }
                        if self.use_yes_price:
                            params["use_yes_price"] = True
                        sub_cmd = {
                            "id": 1,
                            "cmd": "subscribe",
                            "params": params,
                        }
                        await ws.send(json.dumps(sub_cmd))
                        prev_gaps = len(self.bus.sequence_gaps)
                        async for raw in ws:
                            if self.private_ws_callback is not None and (
                                '"fill"' in raw or '"user_order' in raw or '"order_group_update' in raw
                            ):
                                await asyncio.to_thread(self.private_ws_callback, raw)
                            for ev in parse_kalshi_ws_frame(
                                raw,
                                self.ticker_to_pair,
                                default_use_yes_price=self.use_yes_price,
                            ):
                                await self._publish_kalshi_event(ev)
                            if len(self.bus.sequence_gaps) > prev_gaps:
                                gap_events = getattr(self.bus, "sequence_gap_events", [])
                                gapped_pids = [
                                    pid for pid, _g_ns, _g_msg in gap_events[prev_gaps:]
                                ] or list(self.ticker_to_pair.values())
                                prev_gaps = len(self.bus.sequence_gaps)
                                if self.kalshi_client is not None:
                                    await self.resync_gapped_kalshi_markets(gapped_pids)
                                gap_sleep = min(5.0, 0.25 * (2 ** min(4, gap_retries)))
                                gap_retries += 1
                                await asyncio.sleep(gap_sleep)
                                # Break after bounded backoff so Kalshi sends fresh `seq`-tracked snapshots.
                                break
                            gap_retries = 0
                except Exception:
                    await asyncio.sleep(backoff)
                    backoff = min(30.0, backoff * 2.0)

        async def _poly_loop() -> None:
            if not self.yes_token_to_pair:
                return
            if not str(poly_ws_url).lower().startswith("wss://"):
                raise PermissionError(f"Refusing non-WSS Polymarket URL: {poly_ws_url!r}")
            backoff = 1.0
            while True:
                try:
                    async with websockets.connect(
                        poly_ws_url,
                        ssl=tls_ctx,
                        max_size=2_097_152,
                        ping_interval=20,
                        ping_timeout=10,
                    ) as ws:
                        backoff = 1.0
                        sub_cmd = {
                            "assets_ids": list(self.yes_token_to_pair.keys()),
                            "type": "market",
                        }
                        await ws.send(json.dumps(sub_cmd))
                        async for raw in ws:
                            for ev in parse_polymarket_ws_frame(
                                raw, self.yes_token_to_pair, venue=self.poly_venue
                            ):
                                if self.recorder:
                                    self.recorder.record(ev)
                                await self.bus.publish(ev)
                except Exception:
                    await asyncio.sleep(backoff)
                    backoff = min(30.0, backoff * 2.0)

        await asyncio.gather(_kalshi_loop(), _poly_loop())
