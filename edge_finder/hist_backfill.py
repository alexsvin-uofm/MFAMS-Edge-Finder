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

from dataclasses import dataclass
import datetime as dt
import json
import math
from pathlib import Path
import random
import urllib.parse
import urllib.request
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import pyarrow.parquet as pq

from .bus import MarketEvent
from .models import (
    FidelityTier,
    L2SnapshotEvent,
    MatchedPair,
    OrderSide,
    ResolutionEvent,
    TradePrintEvent,
    Venue,
)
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
    """Hardened TLS 1.2+ zero-redirect HTTPS JSON client with 8 MiB response ceiling."""
    from .security_guard import open_hardened_https

    req_headers = {"User-Agent": "MFAMS-Edge-Finder/3.2"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    _, raw_bytes = open_hardened_https(req, timeout_sec=20.0, max_bytes=8_388_608)
    return json.loads(raw_bytes.decode("utf-8"))


def _norm_cents(price_val: object) -> float:
    """Converts decimal dollar strings (`'0.5600'`) or integer cents (`56`) to YES cents `[1..99]`."""
    v = float(price_val)  # type: ignore[arg-type]
    if 0.0 < v < 1.0:
        return round(v * 100.0, 2)
    return round(v, 2)


def _infer_kalshi_series_ticker(market_ticker: str) -> str:
    """Extracts series prefix (e.g. `'KXNCAAMBGAME'` from `'KXNCAAMBGAME-26NOV22MSUMICH-MICH'`)."""
    return market_ticker.split("-", 1)[0] if "-" in market_ticker else market_ticker


class WireLatencyJitterModel:
    """
    Seeded venue-specific log-normal wire-latency model (`ms -> ns`) breaking artificial
    exact-millisecond timestamp ties when aligning archived Kalshi and Polymarket feeds.
    """

    def __init__(
        self,
        seed: int = 42,
        kalshi_median_ms: float = 30.0,
        poly_median_ms: float = 65.0,
        sigma_ln: float = 0.35,
    ) -> None:
        self._rng = random.Random(seed)
        self.kalshi_mu = math.log(max(1.0, kalshi_median_ms))
        self.poly_mu = math.log(max(1.0, poly_median_ms))
        self.sigma_ln = max(0.01, sigma_ln)

    def sample_recv_ns(self, exchange_ts_ms: int, venue: Venue) -> int:
        mu = self.kalshi_mu if venue == Venue.KALSHI else self.poly_mu
        delay_ms = self._rng.lognormvariate(mu, self.sigma_ln)
        return int(exchange_ts_ms * 1_000_000 + round(delay_ms * 1_000_000.0))


@dataclass(frozen=True)
class TimestampGranularityAudit:
    """Summary of timestamp precision across a historical dataset."""
    total_events: int
    coarse_second_events: int
    coarse_fraction: float
    synth_bar_events: int
    disqualified_for_subsecond_lead_lag: bool


def audit_timestamp_granularity(events: Iterable[MarketEvent]) -> TimestampGranularityAudit:
    """
    Detects `1s`-quantized historical streams (e.g., Polymarket `/v2/trades` integer-second
    epochs where `exchange_ts_ms % 1000 == 0`) and `BAR_1M_SYNTH` candlestick replays so
    sub-second lead-lag claims are automatically flagged before capital promotion.
    """
    total = 0
    coarse = 0
    synth = 0
    for ev in events:
        if isinstance(ev, (L2SnapshotEvent, TradePrintEvent)):
            total += 1
            if ev.exchange_ts_ms % 1000 == 0:
                coarse += 1
            if ev.fidelity == FidelityTier.BAR_1M_SYNTH:
                synth += 1
    frac = (coarse / float(total)) if total > 0 else 0.0
    disq = (synth > 0) or (total >= 5 and frac >= 0.90)
    return TimestampGranularityAudit(
        total_events=total,
        coarse_second_events=coarse,
        coarse_fraction=round(frac, 4),
        synth_bar_events=synth,
        disqualified_for_subsecond_lead_lag=disq,
    )


class HistoricalBackfiller:
    """
    Pulls historical L2 orderbook snapshots, keyless Kalshi 1m bid/ask candlesticks,
    open-access HuggingFace/Zenodo Parquet dumps, executed trade prints, and official
    Kalshi contract settlement resolutions directly into `ParquetTickRecorder`.
    """

    def __init__(
        self,
        recorder: ParquetTickRecorder,
        http_get: HttpGetJson = _default_http_get_json,
        predexon_api_key: Optional[str] = None,
        pmxt_api_key: Optional[str] = None,
        jitter_model: Optional[WireLatencyJitterModel] = None,
    ) -> None:
        self.recorder = recorder
        self.http_get = http_get
        self.jitter_model = jitter_model
        self.predexon_headers = (
            {"x-api-key": predexon_api_key, "Authorization": f"Bearer {predexon_api_key}"}
            if predexon_api_key
            else {}
        )
        self.pmxt_headers = {"Authorization": f"Bearer {pmxt_api_key}"} if pmxt_api_key else {}

    def _to_recv_ns(self, ts_ms: int, venue: Venue) -> int:
        if self.jitter_model is not None:
            return self.jitter_model.sample_recv_ns(ts_ms, venue)
        return ts_ms * 1_000_000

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
            safe_ticker = urllib.parse.quote(pair.kalshi_ticker, safe="")
            safe_series = urllib.parse.quote(series, safe="")
            use_hist = settled_cutoff_sec > 0 and cur_end <= settled_cutoff_sec
            if use_hist:
                base_url = f"{KALSHI_API_V2_BASE}/historical/markets/{safe_ticker}/candlesticks"
            else:
                base_url = (
                    f"{KALSHI_API_V2_BASE}/series/{safe_series}/markets/{safe_ticker}/candlesticks"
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
                        recv_ns=self._to_recv_ns(ts_ms, Venue.KALSHI),
                        fidelity=FidelityTier.BAR_1M_SYNTH,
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
                        recv_ns=self._to_recv_ns(ts_ms, venue_enum),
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
        p_obj = Path(parquet_path)
        if not p_obj.is_file() or p_obj.is_symlink():
            raise ValueError(f"Invalid or symlinked Parquet path: {parquet_path}")
        if p_obj.stat().st_size > 268_435_456:
            raise ValueError(f"Parquet file exceeds 256 MiB safety limit: {parquet_path}")
        pf = pq.ParquetFile(p_obj)
        cols = set(pf.schema_arrow.names)
        rows: List[Dict[str, Any]] = []
        cap = max(1, int(max_rows))
        for batch in pf.iter_batches(batch_size=min(cap, 10_000)):
            need = cap - len(rows)
            if need <= 0:
                break
            rows.extend(batch.slice(0, need).to_pylist())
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
                row_fidelity = FidelityTier.L2_TICK
            elif "best_bid" in cols or "best_ask" in cols:
                bb = r.get("best_bid")
                ba = r.get("best_ask")
                bsz = float(r.get("bid_size") or r.get("best_bid_size") or 100.0)
                asz = float(r.get("ask_size") or r.get("best_ask_size") or 100.0)
                bids = ((_norm_cents(bb), bsz),) if bb is not None else ()
                asks = ((_norm_cents(ba), asz),) if ba is not None else ()
                row_fidelity = FidelityTier.L1_QUOTE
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
                    recv_ns=self._to_recv_ns(ts_ms, venue),
                    fidelity=row_fidelity,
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
                        recv_ns=self._to_recv_ns(ts_ms, venue),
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
                asset_tok = str(tr.get("asset") or tr.get("asset_id") or "")
                outcome = str(tr.get("outcome", "Yes")).upper()
                price_c = _norm_cents(tr.get("price", 0.5))
                is_no_token = (
                    bool(pair.poly_no_token_id and asset_tok == pair.poly_no_token_id)
                    or outcome in ("NO", "UNDER")
                )
                yes_c = round(100.0 - price_c, 2) if is_no_token else price_c
                raw_buy = str(tr.get("side", "BUY")).upper() == "BUY"
                if is_no_token:
                    side = OrderSide.NO if raw_buy else OrderSide.YES
                else:
                    side = OrderSide.YES if raw_buy else OrderSide.NO
                self.recorder.record(
                    TradePrintEvent(
                        pair_id=pair.pair_id,
                        venue=Venue.POLY_GLOBAL,
                        side=side,
                        price_cents=yes_c,
                        size=float(tr.get("size", 1.0)),
                        exchange_ts_ms=ts_ms,
                        recv_ns=self._to_recv_ns(ts_ms, Venue.POLY_GLOBAL),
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
                        recv_ns=self._to_recv_ns(ts_ms, Venue.KALSHI),
                        trade_id=str(tr.get("trade_id", "")),
                    )
                )
                written += 1

            cursor = resp.get("cursor")  # type: ignore[assignment]
            if not cursor:
                break

        return written

    def backfill_kalshi_resolution(
        self,
        pair_id: str,
        kalshi_ticker: str,
        use_historical_tier: bool = False,
    ) -> Optional[ResolutionEvent]:
        """
        Queries Kalshi `GET /trade-api/v2/markets/{ticker}` (or `/historical/markets/{ticker}`)
        and records an authoritative `ResolutionEvent` if the market has settled (`result` in `{'yes', 'no'}`).
        """
        path_prefix = "historical/markets" if use_historical_tier else "markets"
        safe_ticker = urllib.parse.quote(kalshi_ticker, safe="")
        url = f"{KALSHI_API_V2_BASE}/{path_prefix}/{safe_ticker}"
        resp = self.http_get(url, None)
        if not isinstance(resp, dict):
            return None
        mkt = resp.get("market", resp)
        if not isinstance(mkt, dict):
            return None

        res_str = str(mkt.get("result") or "").strip().lower()
        if res_str not in ("yes", "no"):
            return None

        outcome_yes = 1 if res_str == "yes" else 0
        close_ms = _parse_ts_ms(mkt.get("close_time") or mkt.get("expiration_time") or 0)
        settle_ms = _parse_ts_ms(
            mkt.get("settlement_ts")
            or mkt.get("settled_time")
            or mkt.get("expiration_time")
            or close_ms
        )
        settle_ms = max(close_ms, settle_ms)
        ev = ResolutionEvent(
            pair_id=pair_id,
            venue=Venue.KALSHI,
            outcome_yes=outcome_yes,
            close_ts_ms=close_ms,
            settlement_ts_ms=settle_ms,
            recv_ns=settle_ms * 1_000_000,
            payout_per_contract_usd=float(mkt.get("settlement_value_dollars") or 1.0),
            resolution_source=str(mkt.get("expiration_value") or "KALSHI_OFFICIAL"),
        )
        self.recorder.record(ev)
        return ev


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
