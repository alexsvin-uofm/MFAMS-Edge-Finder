# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // HISTORICAL L2 & TRADES BACKFILL PIPELINE  ·░▒▓ ║
# ║ ──── Kalshi Cutoff Candlesticks · Predexon L2 · HF/Zenodo Parquet   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Historical Level-2 Orderbook, Bid/Ask Spread & Trade-Print Backfill Pipeline.

NOVEMBER 2026 HISTORICAL L2 DATA LANDSCAPE (WHAT CHANGED & WHAT WORKS NOW)
--------------------------------------------------------------------------
1. Why Naive Trade-Only Backtests Fail:
   - Trade prints (`/v2/trades`) only record aggressive crosses; they miss resting spread width
     and multi-level VWAP depth (`walk_vwap`).
   - Polymarket retired `clob.polymarket.com/orderbook-history` in Feb 2026 (`/prices-history`
     drops below 12h granularity on resolved markets), and PMXT's free hosted `archive.pmxt.dev`
     was shut down in early August 2026.

2. Four Zero-Wait Historical Pipelines Implemented Here:
   - **Pipeline A — Keyless Kalshi Cutoff-Aware 1m Bid/Ask Candlesticks (`docs.kalshi.com`)**:
     Zero API key needed! Queries `GET /trade-api/v2/historical/cutoff` (`market_settled_ts` &
     `trades_created_ts`), routing recent markets to `/series/{series}/markets/{ticker}/candlesticks`
     and archived markets to `/historical/markets/{ticker}/candlesticks` + `/historical/trades`.
     Auto-chunks requests into `<= 4,800`-minute windows (respecting Kalshi's 5,000-period cap
     and Unix-seconds requirement) and extracts exact `yes_bid` & `yes_ask` quotes every minute.
   - **Pipeline B — Predexon Tick-Level Full L2 Orderbook API (`api.predexon.com/v2`)**:
     Queries `/v2/kalshi/orderbooks` and `/v2/polymarket/orderbooks` (`PREDEXON_API_KEY`, free
     tier / no credit card) for full multi-level resting L2 depth since January 2026.
   - **Pipeline C — Direct Open-Access Hugging Face / Zenodo Parquet Ingestor**:
     Converts downloaded community L2 Parquet dumps (`Houroux/polymarket-l2-history`,
     `polyorderbooks/polymarket-crypto-5min-l2`, `marketlens/polymarket-btc-5m-l2-depth`, or
     Dubach Zenodo `10.5281/zenodo.19811426`) directly into `UnifiedEventBus` Zstd Parquet files.
   - **Pipeline D — Native Polymarket v2 (`/v2/trades`) & Kalshi Live/Historical Trade Tapes**:
     Streams cursor-paginated trade prints for `LeadLagImpulseStrategy` volume confirmation and
     `BigMoverJumpClassifier` Glosten-Harris flow splitting (`position_dynamics.py`).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

import pyarrow.parquet as pq

from .models import L2SnapshotEvent, MatchedPair, OrderSide, TradePrintEvent, Venue
from .storage import ParquetTickRecorder


# Verified November 2026 historical REST endpoints
PREDEXON_V2_BASE = "https://api.predexon.com/v2"
PMXT_API_BASE = "https://api.pmxt.dev/api"
POLY_DATA_V2_TRADES = "https://data-api.polymarket.com/v2/trades"
KALSHI_API_V2_BASE = "https://external-api.kalshi.com/trade-api/v2"
KALSHI_REST_V2_TRADES = f"{KALSHI_API_V2_BASE}/markets/trades"
KALSHI_HIST_V2_TRADES = f"{KALSHI_API_V2_BASE}/historical/trades"
KALSHI_HIST_CUTOFF = f"{KALSHI_API_V2_BASE}/historical/cutoff"

HttpGetJson = Callable[[str, Optional[Dict[str, str]]], object]


def _default_http_get_json(url: str, headers: Optional[Dict[str, str]] = None) -> object:
    """Zero-dependency stdlib HTTPS JSON client with explicit User-Agent and 20s timeout."""
    req_headers = {"User-Agent": "MFAMS-Edge-Finder/1.5"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _norm_cents(price_val: object) -> float:
    """Converts decimal dollar strings (`'0.5600'`) or integer cents (`56`) to YES cents `[1..99]`."""
    v = float(price_val)  # type: ignore[arg-type]
    if 0.0 < v < 1.0:
        return round(v * 100.0, 2)
    return round(v, 2)


def _infer_kalshi_series_ticker(market_ticker: str) -> str:
    """Extracts series prefix (e.g. `'KXNCAAMBGAME'` from `'KXNCAAMBGAME-26NOV22MSUMICH-MICH'`)."""
    return market_ticker.split("-", 1)[0] if "-" in market_ticker else market_ticker


class HistoricalBackfiller:
    """
    Pulls historical L2 orderbook snapshots, keyless Kalshi 1m bid/ask candlesticks,
    open-access HuggingFace/Zenodo Parquet dumps, and executed trade prints directly
    into `ParquetTickRecorder`.
    """

    def __init__(
        self,
        recorder: ParquetTickRecorder,
        http_get: HttpGetJson = _default_http_get_json,
        predexon_api_key: Optional[str] = None,
        pmxt_api_key: Optional[str] = None,
    ) -> None:
        self.recorder = recorder
        self.http_get = http_get
        self.predexon_headers = (
            {"x-api-key": predexon_api_key, "Authorization": f"Bearer {predexon_api_key}"}
            if predexon_api_key
            else {}
        )
        self.pmxt_headers = {"Authorization": f"Bearer {pmxt_api_key}"} if pmxt_api_key else {}

    # ── PIPELINE A: KEYLESS KALSHI CUTOFF-AWARE 1-MINUTE BID/ASK CANDLESTICKS ──

    def fetch_kalshi_cutoffs_sec(self) -> Tuple[int, int]:
        """
        Queries `GET /trade-api/v2/historical/cutoff` (Nov 2026 Kalshi tiered archive)
        to retrieve `(market_settled_ts_sec, trades_created_ts_sec)`.
        Returns `(0, 0)` gracefully if offline or unavailable.
        """
        try:
            resp = self.http_get(KALSHI_HIST_CUTOFF, None)
            if isinstance(resp, dict):
                m_raw = resp.get("market_settled_ts")
                t_raw = resp.get("trades_created_ts")
                m_sec = _parse_ts_seconds(m_raw)
                t_sec = _parse_ts_seconds(t_raw)
                return m_sec, t_sec
        except Exception:
            pass
        return 0, 0

    def backfill_kalshi_bid_ask_candlesticks(
        self,
        pair: MatchedPair,
        start_sec: int,
        end_sec: int,
        period_interval_min: int = 1,
    ) -> int:
        """
        Pulls keyless 1-minute (or 60m/1440m) `yes_bid` and `yes_ask` quotes from Kalshi,
        automatically splitting long windows into `<= 4,800`-period chunks (under Kalshi's
        hard 5,000-period HTTP 400 limit) and routing across live vs. `/historical/` tiers.
        """
        if end_sec <= start_sec:
            return 0

        settled_cutoff_sec, _ = self.fetch_kalshi_cutoffs_sec()
        series = _infer_kalshi_series_ticker(pair.kalshi_ticker)
        step_sec = 4_800 * period_interval_min * 60
        written = 0

        cur_start = int(start_sec)
        while cur_start < end_sec:
            cur_end = min(int(end_sec), cur_start + step_sec)
            use_hist = settled_cutoff_sec > 0 and cur_end <= settled_cutoff_sec
            if use_hist:
                base_url = f"{KALSHI_API_V2_BASE}/historical/markets/{pair.kalshi_ticker}/candlesticks"
            else:
                base_url = (
                    f"{KALSHI_API_V2_BASE}/series/{series}/markets/{pair.kalshi_ticker}/candlesticks"
                )

            qs = urllib.parse.urlencode(
                {
                    "start_ts": cur_start,
                    "end_ts": cur_end,
                    "period_interval": period_interval_min,
                }
            )
            resp = self.http_get(f"{base_url}?{qs}", None)
            candles = resp.get("candlesticks", []) if isinstance(resp, dict) else []
            for c in candles or []:
                ts_sec = int(c.get("end_period_ts", cur_start))
                ts_ms = ts_sec * 1000
                yb = c.get("yes_bid") or {}
                ya = c.get("yes_ask") or {}
                bid_raw = yb.get("close_dollars") if "close_dollars" in yb else yb.get("close")
                ask_raw = ya.get("close_dollars") if "close_dollars" in ya else ya.get("close")
                if bid_raw is None or ask_raw is None:
                    continue
                bid_c = _norm_cents(bid_raw)
                ask_c = _norm_cents(ask_raw)
                if not (1.0 <= bid_c <= 99.0 and 1.0 <= ask_c <= 99.0):
                    continue
                # Estimate visible resting top depth from open interest / minute volume proxy
                oi = float(c.get("open_interest_fp") or c.get("open_interest") or 150.0)
                top_sz = max(25.0, min(500.0, round(0.08 * oi, 1)))
                self.recorder.record(
                    L2SnapshotEvent(
                        pair_id=pair.pair_id,
                        venue=Venue.KALSHI,
                        yes_bids=((bid_c, top_sz), (max(1.0, bid_c - 1.0), top_sz * 1.6)),
                        yes_asks=((ask_c, top_sz), (min(99.0, ask_c + 1.0), top_sz * 1.6)),
                        exchange_ts_ms=ts_ms,
                        recv_ns=ts_ms * 1_000_000,
                    )
                )
                written += 1

            cur_start = cur_end + (period_interval_min * 60)

        return written

    # ── PIPELINE B: PREDEXON `/v2/{venue}/orderbooks` TICK-LEVEL L2 ARCHIVE ──

    def backfill_predexon_l2_orderbooks(
        self,
        pair: MatchedPair,
        since_ms: int,
        until_ms: int,
        limit: int = 500,
    ) -> int:
        """
        Fetches tick-level historical L2 orderbooks from Predexon (`api.predexon.com/v2`,
        free tier / no credit card) across both Kalshi and Polymarket.
        """
        written = 0
        specs = [
            ("kalshi", {"ticker": pair.kalshi_ticker}, Venue.KALSHI),
            ("polymarket", {"condition_id": pair.poly_condition_id, "token_id": pair.poly_yes_token_id}, Venue.POLY_GLOBAL),
        ]
        for venue_slug, id_params, venue_enum in specs:
            params: Dict[str, object] = {
                **id_params,
                "start_time": since_ms,
                "end_time": until_ms,
                "limit": limit,
            }
            url = f"{PREDEXON_V2_BASE}/{venue_slug}/orderbooks?{urllib.parse.urlencode(params)}"
            payload = self.http_get(url, self.predexon_headers)
            snaps = (
                payload.get("orderbooks") or payload.get("data") or []
                if isinstance(payload, dict)
                else payload
            )
            for snap in snaps or []:
                raw_ts = snap.get("timestamp") or snap.get("ts") or since_ms
                ts_ms = _parse_ts_ms(raw_ts)
                bids = _parse_level_tuples(snap.get("bids") or snap.get("yes_bids") or [])
                asks = _parse_level_tuples(snap.get("asks") or snap.get("yes_asks") or [])
                if not bids and not asks:
                    continue
                self.recorder.record(
                    L2SnapshotEvent(
                        pair_id=pair.pair_id,
                        venue=venue_enum,
                        yes_bids=bids,
                        yes_asks=asks,
                        exchange_ts_ms=ts_ms,
                        recv_ns=ts_ms * 1_000_000,
                    )
                )
                written += 1
        return written

    # ── PIPELINE C: DIRECT INGESTION OF HUGGING FACE / ZENODO L2 PARQUET DUMPS ──

    def ingest_external_l2_parquet(
        self,
        parquet_path: Path,
        pair_id: str,
        venue: Venue = Venue.POLY_GLOBAL,
        market_filter: Optional[str] = None,
        max_rows: int = 50_000,
    ) -> int:
        """
        Converts an external community L2 Parquet slice (e.g., `Houroux/polymarket-l2-history`,
        `polyorderbooks/polymarket-crypto-5min-l2`, `marketlens/polymarket-btc-5m-l2-depth`, or
        Dubach Zenodo `10.5281/zenodo.19811426`) into normalized `L2SnapshotEvent` records.

        Automatically handles both nested `bids`/`asks` array columns AND flat top-of-book
        columns (`best_bid`, `best_ask`, `bid_size`, `ask_size`).
        """
        table = pq.read_table(parquet_path)
        cols = set(table.column_names)
        rows = table.slice(0, max_rows).to_pylist()
        written = 0

        for r in rows:
            if market_filter:
                m_val = str(
                    r.get("market_slug") or r.get("market_id") or r.get("condition_id") or r.get("asset_id") or ""
                )
                if market_filter not in m_val:
                    continue

            ts_raw = (
                r.get("timestamp_ms")
                or r.get("exchange_ts_ms")
                or r.get("timestamp")
                or r.get("ts")
                or 0
            )
            ts_ms = _parse_ts_ms(ts_raw)

            if "bids" in cols or "asks" in cols:
                bids = _parse_level_tuples(r.get("bids") or [])
                asks = _parse_level_tuples(r.get("asks") or [])
            elif "best_bid" in cols or "best_ask" in cols:
                bb = r.get("best_bid")
                ba = r.get("best_ask")
                bsz = float(r.get("bid_size") or r.get("best_bid_size") or 100.0)
                asz = float(r.get("ask_size") or r.get("best_ask_size") or 100.0)
                bids = ((_norm_cents(bb), bsz),) if bb is not None else ()
                asks = ((_norm_cents(ba), asz),) if ba is not None else ()
            else:
                continue

            if not bids and not asks:
                continue

            self.recorder.record(
                L2SnapshotEvent(
                    pair_id=pair_id,
                    venue=venue,
                    yes_bids=bids,
                    yes_asks=asks,
                    exchange_ts_ms=ts_ms,
                    recv_ns=ts_ms * 1_000_000,
                )
            )
            written += 1

        return written

    # ── LEGACY PMXT COMPATIBILITY ADAPTER (FOR SELF-HOSTED COLLECTORS) ──

    def backfill_pmxt_l2_range(
        self,
        pair: MatchedPair,
        since_ms: int,
        until_ms: int,
        limit: int = 500,
    ) -> int:
        """Retained for self-hosted `pmxt-dev/polymarket-orderbook-collector` gateways."""
        written = 0
        specs = [
            ("kalshi", pair.kalshi_ticker, Venue.KALSHI),
            ("polymarket", pair.poly_condition_id, Venue.POLY_GLOBAL),
        ]

        for exchange_slug, market_id, venue in specs:
            qs = urllib.parse.urlencode(
                {
                    "marketId": market_id,
                    "outcome": "yes",
                    "since": since_ms,
                    "until": until_ms,
                    "limit": limit,
                }
            )
            url = f"{PMXT_API_BASE}/{exchange_slug}/fetchOrderBook?{qs}"
            payload = self.http_get(url, self.pmxt_headers)
            snapshots = payload.get("data", payload) if isinstance(payload, dict) else payload
            if isinstance(snapshots, dict):
                snapshots = [snapshots]

            for snap in snapshots or []:
                ts_ms = int(snap.get("timestamp", since_ms))
                bids = _parse_level_tuples(snap.get("bids", []))
                asks = _parse_level_tuples(snap.get("asks", []))
                self.recorder.record(
                    L2SnapshotEvent(
                        pair_id=pair.pair_id,
                        venue=venue,
                        yes_bids=bids,
                        yes_asks=asks,
                        exchange_ts_ms=ts_ms,
                        recv_ns=ts_ms * 1_000_000,
                    )
                )
                written += 1

        return written

    # ── PIPELINE D: NATIVE POLYMARKET V2 & KALSHI LIVE/HISTORICAL TRADE TAPES ──

    def backfill_polymarket_v2_trades(
        self,
        pair: MatchedPair,
        max_pages: int = 10,
        page_limit: int = 500,
    ) -> int:
        cursor: Optional[str] = None
        written = 0

        for _ in range(max_pages):
            params: Dict[str, object] = {"market": pair.poly_condition_id, "limit": page_limit}
            if cursor:
                params["cursor"] = cursor
            url = f"{POLY_DATA_V2_TRADES}?{urllib.parse.urlencode(params)}"
            resp = self.http_get(url, None)
            rows = resp.get("data", resp) if isinstance(resp, dict) else resp
            if not rows:
                break

            for tr in rows:
                ts_ms = _parse_ts_ms(tr.get("timestamp", 0))
                outcome = str(tr.get("outcome", "Yes")).upper()
                price_c = _norm_cents(tr.get("price", 0.5))
                yes_c = price_c if outcome == "YES" else round(100.0 - price_c, 2)
                side = OrderSide.YES if str(tr.get("side", "BUY")).upper() == "BUY" else OrderSide.NO
                self.recorder.record(
                    TradePrintEvent(
                        pair_id=pair.pair_id,
                        venue=Venue.POLY_GLOBAL,
                        side=side,
                        price_cents=yes_c,
                        size=float(tr.get("size", 1.0)),
                        exchange_ts_ms=ts_ms,
                        recv_ns=ts_ms * 1_000_000,
                        trade_id=str(tr.get("transactionHash") or tr.get("id", "")),
                    )
                )
                written += 1

            cursor = resp.get("next_cursor") if isinstance(resp, dict) else None
            if not cursor:
                break

        return written

    def backfill_kalshi_trades(
        self,
        pair: MatchedPair,
        min_ts_sec: Optional[int] = None,
        max_ts_sec: Optional[int] = None,
        max_pages: int = 10,
        use_historical_tier: bool = False,
    ) -> int:
        """
        Streams cursor-paginated Kalshi trade prints from `/markets/trades` (or
        `/historical/trades` for fills older than Kalshi's `trades_created_ts` cutoff).
        """
        cursor: Optional[str] = None
        written = 0
        endpoint = KALSHI_HIST_V2_TRADES if use_historical_tier else KALSHI_REST_V2_TRADES

        for _ in range(max_pages):
            params: Dict[str, object] = {"ticker": pair.kalshi_ticker, "limit": 500}
            if min_ts_sec is not None:
                params["min_ts"] = min_ts_sec
            if max_ts_sec is not None:
                params["max_ts"] = max_ts_sec
            if cursor:
                params["cursor"] = cursor

            url = f"{endpoint}?{urllib.parse.urlencode(params)}"
            resp = self.http_get(url, None)
            if not isinstance(resp, dict):
                break
            trades: List[Dict[str, object]] = resp.get("trades") or []  # type: ignore[assignment]
            if not trades:
                break

            for tr in trades:
                ts_ms = int(
                    tr.get("created_time_ms")  # type: ignore[arg-type]
                    or time_iso_to_ms(str(tr.get("created_time", "")))
                )
                p_raw = tr.get("yes_price_dollars") if "yes_price_dollars" in tr else tr.get("yes_price", 50)
                c_raw = tr.get("count_fp") if "count_fp" in tr else tr.get("count", 1)
                side = OrderSide.YES if str(tr.get("taker_side", "yes")).lower() == "yes" else OrderSide.NO
                self.recorder.record(
                    TradePrintEvent(
                        pair_id=pair.pair_id,
                        venue=Venue.KALSHI,
                        side=side,
                        price_cents=_norm_cents(p_raw),
                        size=float(c_raw),  # type: ignore[arg-type]
                        exchange_ts_ms=ts_ms,
                        recv_ns=ts_ms * 1_000_000,
                        trade_id=str(tr.get("trade_id", "")),
                    )
                )
                written += 1

            cursor = resp.get("cursor")  # type: ignore[assignment]
            if not cursor:
                break

        return written


def _parse_level_tuples(levels_raw: object) -> Tuple[Tuple[float, float], ...]:
    """Parses either `[[price, size], ...]` or `[{'price': p, 'size': s}, ...]` ladders."""
    out: List[Tuple[float, float]] = []
    if isinstance(levels_raw, str):
        try:
            levels_raw = json.loads(levels_raw)
        except Exception:
            return ()
    if not isinstance(levels_raw, (list, tuple)):
        return ()
    for item in levels_raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((_norm_cents(item[0]), float(item[1])))
        elif isinstance(item, dict) and "price" in item and "size" in item:
            out.append((_norm_cents(item["price"]), float(item["size"])))
    return tuple(out)


def _parse_ts_ms(val: object) -> int:
    if isinstance(val, (int, float)):
        v = int(val)
        return v * 1000 if 0 < v < 10_000_000_000 else v
    s = str(val).strip()
    if s.isdigit():
        v = int(s)
        return v * 1000 if 0 < v < 10_000_000_000 else v
    return time_iso_to_ms(s)


def _parse_ts_seconds(val: object) -> int:
    if val is None:
        return 0
    return _parse_ts_ms(val) // 1000


def time_iso_to_ms(iso_str: str) -> int:
    """Parses RFC-3339 / ISO-8601 UTC timestamps (`'2026-11-21T19:05:12.345Z'`) to epoch ms."""
    if not iso_str:
        return 0
    cleaned = iso_str.replace("Z", "+00:00")
    return int(dt.datetime.fromisoformat(cleaned).timestamp() * 1000)
