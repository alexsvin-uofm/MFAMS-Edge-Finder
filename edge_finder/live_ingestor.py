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
import json
import time
from typing import AsyncIterator, Dict, Iterable, List, Optional, Tuple

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from .bus import MarketEvent, UnifiedEventBus
from .models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    MatchedPair,
    OrderSide,
    TradePrintEvent,
    Venue,
)
from .storage import ParquetTickRecorder


# Canonical November 2026 WebSocket endpoints
KALSHI_PROD_WS_URL = "wss://external-api-ws.kalshi.com/trade-api/ws/v2"
KALSHI_DEMO_WS_URL = "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2"
KALSHI_WS_SIGN_PATH = "/trade-api/ws/v2"

POLY_GLOBAL_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
POLY_US_WS_URL = "wss://api.polymarket.us/v1/ws/markets"


def sign_kalshi_ws_headers(
    api_key_id: str,
    private_key_pem: bytes,
    timestamp_ms: Optional[int] = None,
) -> Dict[str, str]:
    """
    Constructs authenticated HTTP Upgrade headers for Kalshi WebSocket v2.

    Prehash specification:
        message = UTF8(str(timestamp_ms) + "GET" + "/trade-api/ws/v2")

    Supports both:
      - `Ed25519PrivateKey` (Kalshi default since Oct 1, 2026; deterministic 64-byte signature)
      - `RSAPrivateKey`     (Legacy Kalshi RSA-PSS with MGF1-SHA256 and 32-byte salt)
    """
    ts_str = str(timestamp_ms if timestamp_ms is not None else int(time.time() * 1000))
    message = f"{ts_str}GET{KALSHI_WS_SIGN_PATH}".encode("utf-8")

    priv_key = serialization.load_pem_private_key(private_key_pem, password=None)
    if isinstance(priv_key, ed25519.Ed25519PrivateKey):
        # Pure Ed25519 signs the raw message directly without external hash pre-wrapping
        sig_bytes = priv_key.sign(message)
    elif isinstance(priv_key, rsa.RSAPrivateKey):
        # Legacy Kalshi RSA keys require probabilistic RSA-PSS padding with SHA-256 digest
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


def _to_cents(raw_price: object) -> float:
    """
    Normalizes wire prices onto our unified YES-cent scale `(0.0, 100.0)`.

    Examples:
      - Fixed-point dollar string `"0.5600"` -> `56.0` cents
      - Legacy integer cents `56`            -> `56.0` cents

    NOTE: Binary prediction-market contracts trade strictly between $0.01 (1c) and $0.99 (99c).
    Values strictly inside `(0.0, 1.0)` are therefore unambiguously dollar-denominated fractions.
    """
    val = float(raw_price)
    if 0.0 < val < 1.0:
        return round(val * 100.0, 2)
    return round(val, 2)


def parse_kalshi_ws_frame(
    raw_json: str,
    ticker_to_pair: Dict[str, str],
    recv_ns: Optional[int] = None,
) -> List[MarketEvent]:
    """
    Translates a single raw Kalshi WebSocket JSON frame into zero or one normalized `MarketEvent`.

    Timestamping Discipline:
      - `recv_ns` is stamped immediately on arrival via `time.monotonic_ns()` so local
        lead-lag latency measurements are immune to NTP wall-clock slews.
      - `exchange_ts_ms` preserves Kalshi's matching-engine millisecond timestamp (`msg.ts`).
    """
    now_ns = recv_ns if recv_ns is not None else time.monotonic_ns()
    frame = json.loads(raw_json)
    mtype = frame.get("type")
    msg = frame.get("msg") or {}
    seq = frame.get("seq")
    ticker = msg.get("market_ticker", "")

    # Ignore control acks (`type == "subscribed"`), heartbeats, or unsubscribed tickers
    pair_id = ticker_to_pair.get(ticker)
    if not pair_id:
        return []

    exch_ts_ms = int(msg.get("ts", int(time.time() * 1000)))
    clock = msg.get("clock")

    if mtype == "orderbook_snapshot":
        yes_bids: List[Tuple[float, float]] = []
        yes_asks: List[Tuple[float, float]] = []

        # 1. Extract resting YES bids (either V2 fixed-point `yes_dollars_fp` or legacy `yes`)
        raw_yes = msg.get("yes_dollars_fp") or msg.get("yes") or []
        for p_raw, sz_raw in raw_yes:
            yes_bids.append((_to_cents(p_raw), float(sz_raw)))

        # 2. Extract resting NO bids -> map onto YES Asks:
        #    - When subscribed with `use_yes_price: True`, `no_dollars_fp` is ALREADY expressed
        #      as the equivalent YES ask price in dollars (e.g., "0.5600" -> 56c YES ask).
        #    - When falling back to legacy `no` cent arrays, prices are NO bids (e.g., 44c NO bid),
        #      which correspond to a synthetic YES ask at `100 - 44 = 56c`.
        if "no_dollars_fp" in msg:
            for p_raw, sz_raw in msg["no_dollars_fp"]:
                p_c = _to_cents(p_raw)
                yes_asks.append((p_c, float(sz_raw)))
        elif "no" in msg:
            for p_raw, sz_raw in msg["no"]:
                no_c = _to_cents(p_raw)
                yes_asks.append((round(100.0 - no_c, 2), float(sz_raw)))

        return [
            L2SnapshotEvent(
                pair_id=pair_id,
                venue=Venue.KALSHI,
                yes_bids=tuple(yes_bids),
                yes_asks=tuple(yes_asks),
                exchange_ts_ms=exch_ts_ms,
                recv_ns=now_ns,
                seq=int(seq) if seq is not None else None,
                clock=int(clock) if clock is not None else None,
            )
        ]

    if mtype == "orderbook_delta":
        raw_side = str(msg.get("side", "yes")).lower()
        p_raw = msg.get("price_dollars") if "price_dollars" in msg else msg.get("price", 50)
        d_raw = msg.get("delta_fp") if "delta_fp" in msg else msg.get("delta", 0)
        p_c = _to_cents(p_raw)

        if raw_side == "yes":
            book_side = BookSide.BID
            yes_price = p_c
        else:
            # A resting limit order on Kalshi's NO side is liquidity offering to take the other
            # side of a YES buy -> maps to `BookSide.ASK` in unified YES space.
            book_side = BookSide.ASK
            yes_price = (
                p_c
                if msg.get("use_yes_price", True) and "price_dollars" in msg
                else round(100.0 - p_c, 2)
            )

        return [
            L2DeltaEvent(
                pair_id=pair_id,
                venue=Venue.KALSHI,
                side=book_side,
                price_cents=yes_price,
                new_size=float(d_raw),
                is_absolute_size=False,  # Kalshi deltas are signed increments/decrements!
                exchange_ts_ms=exch_ts_ms,
                recv_ns=now_ns,
                seq=int(seq) if seq is not None else None,
                clock=int(clock) if clock is not None else None,
            )
        ]

    if mtype == "trade":
        taker_side = (
            OrderSide.YES if str(msg.get("taker_side", "yes")).lower() == "yes" else OrderSide.NO
        )
        p_raw = msg.get("yes_price_dollars") if "yes_price_dollars" in msg else msg.get("yes_price", 50)
        c_raw = msg.get("count_fp") if "count_fp" in msg else msg.get("count", 1)
        return [
            TradePrintEvent(
                pair_id=pair_id,
                venue=Venue.KALSHI,
                side=taker_side,
                price_cents=_to_cents(p_raw),
                size=float(c_raw),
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
    now_ns = recv_ns if recv_ns is not None else time.monotonic_ns()
    decoded = json.loads(raw_json)
    frames = decoded if isinstance(decoded, list) else [decoded]
    events: List[MarketEvent] = []

    for item in frames:
        etype = item.get("event_type") or item.get("type")
        asset_id = str(item.get("asset_id", ""))
        ts_ms = int(item.get("timestamp", int(time.time() * 1000)))

        if etype in ("book", "book_snapshot"):
            pair_id = yes_token_to_pair.get(asset_id)
            if not pair_id:
                continue
            bids = tuple((_to_cents(b["price"]), float(b["size"])) for b in item.get("bids", []))
            asks = tuple((_to_cents(a["price"]), float(a["size"])) for a in item.get("asks", []))
            events.append(
                L2SnapshotEvent(
                    pair_id=pair_id,
                    venue=venue,
                    yes_bids=bids,
                    yes_asks=asks,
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
                aid = str(ch.get("asset_id", asset_id))
                pair_id = yes_token_to_pair.get(aid)
                if not pair_id:
                    continue
                raw_side = str(ch.get("side") or ch.get("change_side", "BUY")).upper()
                bside = BookSide.BID if raw_side in ("BUY", "BID") else BookSide.ASK
                p_val = ch.get("price") if "price" in ch else ch.get("change_price", 0.5)
                s_val = ch.get("size") if "size" in ch else ch.get("change_size", 0.0)
                events.append(
                    L2DeltaEvent(
                        pair_id=pair_id,
                        venue=venue,
                        side=bside,
                        price_cents=_to_cents(p_val),
                        new_size=float(s_val),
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
            events.append(
                TradePrintEvent(
                    pair_id=pair_id,
                    venue=venue,
                    side=side,
                    price_cents=_to_cents(item.get("price", 0.5)),
                    size=float(item.get("size", 1.0)),
                    exchange_ts_ms=ts_ms,
                    recv_ns=now_ns,
                )
            )

    return events


class LiveIngestorSupervisor:
    """
    Supervises concurrent Kalshi + Polymarket WebSocket connections with exponential-backoff
    reconnection, Zstd-Parquet tick recording, and automatic sequence-gap resync.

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
    ) -> None:
        self.pairs = list(pairs)
        self.bus = bus
        self.recorder = recorder
        self.poly_venue = poly_venue
        # O(1) lookup tables mapping venue-native identifiers -> canonical internal `pair_id`
        self.ticker_to_pair = {p.kalshi_ticker: p.pair_id for p in self.pairs}
        self.yes_token_to_pair = {p.poly_yes_token_id: p.pair_id for p in self.pairs}

    async def ingest_kalshi_stream(self, raw_frames: AsyncIterator[str]) -> None:
        """Consumes an async iterator of raw Kalshi JSON frames -> Parquet recorder -> EventBus."""
        async for raw in raw_frames:
            for ev in parse_kalshi_ws_frame(raw, self.ticker_to_pair):
                if self.recorder:
                    self.recorder.record(ev)
                await self.bus.publish(ev)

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
        kalshi_private_pem: bytes,
        kalshi_ws_url: str = KALSHI_PROD_WS_URL,
        poly_ws_url: str = POLY_GLOBAL_WS_URL,
    ) -> None:
        """
        Production laptop entrypoint (`pip install websockets`).
        Runs Kalshi WS v2 and Polymarket CLOB WS concurrently inside a single `asyncio` loop.
        """
        import websockets  # Lazy import keeps offline test environments dependency-light

        async def _kalshi_loop() -> None:
            backoff = 1.0
            while True:
                try:
                    # Re-sign fresh timestamp headers on every connection / reconnection attempt
                    # (Kalshi rejects handshake timestamps skewed by more than ~30 seconds).
                    headers = sign_kalshi_ws_headers(kalshi_key_id, kalshi_private_pem)
                    async with websockets.connect(
                        kalshi_ws_url,
                        additional_headers=headers,
                        ping_interval=20,
                        ping_timeout=10,
                    ) as ws:
                        backoff = 1.0
                        sub_cmd = {
                            "id": 1,
                            "cmd": "subscribe",
                            "params": {
                                "channels": ["orderbook_delta", "trade"],
                                "market_tickers": list(self.ticker_to_pair.keys()),
                                "use_yes_price": True,
                            },
                        }
                        await ws.send(json.dumps(sub_cmd))
                        prev_gaps = len(self.bus.sequence_gaps)
                        async for raw in ws:
                            for ev in parse_kalshi_ws_frame(raw, self.ticker_to_pair):
                                if self.recorder:
                                    self.recorder.record(ev)
                                await self.bus.publish(ev)
                            if len(self.bus.sequence_gaps) > prev_gaps:
                                # Sequence gap detected on Kalshi delta stream -> break immediately
                                # to force a clean reconnect and fresh `orderbook_snapshot`.
                                break
                except Exception:
                    await asyncio.sleep(backoff)
                    backoff = min(30.0, backoff * 2.0)

        async def _poly_loop() -> None:
            backoff = 1.0
            while True:
                try:
                    async with websockets.connect(
                        poly_ws_url, ping_interval=20, ping_timeout=10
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
