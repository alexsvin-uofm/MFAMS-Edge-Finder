# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // LIVE WEBSOCKET INGESTOR & ROUTING SUITE   ·░▒▓ ║
# ║ ──── Kalshi V2 Wire Quirks · Single/Slate Routing · Parquet Replay  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Comprehensive Unit, Integration, and Replay-Parity Test Suite for
`edge_finder/live_ingestor.py` and `UnifiedEventBus` multi-topology routing.

Covers:
  1. Kalshi WS v2 `_to_cents` (`"1.0000" -> 100.0`, `"0.5500" -> 55.0`, `"0.0100" -> 1.0`,
     and legacy integer fallback).
  2. Timestamp normalization (`ts_ms` vs `sending_ts_ms` vs ISO `time` vs Unix seconds `ts`).
  3. `default_use_yes_price=False` NO-leg inversion (`100.0 - p_no` -> `BookSide.ASK`,
     never `BookSide.YES_ASK`) vs `default_use_yes_price=True` on snapshots & deltas.
  4. `"ticker"`, `"orderbook_snapshot"`, `"orderbook_delta"`, `"trade"`, and unknown
     ticker / control frame filtering.
  5. `LiveIngestorSupervisor` backward compatibility `(pairs, bus, recorder=...)`,
     `SingleMarketState` (`single_markets` & `include_bus_markets`), `EventSlateState`
     (`slates` & sequence-gap `all_synced()` halt), `subscribe` vs `subscribe_universal`,
     and end-to-end `ParquetTickRecorder` / `ParquetReplayReader` replay parity.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from typing import AsyncIterator, List, Tuple

from edge_finder.bus import MarketEvent, BookTopology, UnifiedEventBus
from edge_finder.live_ingestor import (
    LiveIngestorSupervisor,
    parse_kalshi_ws_frame,
    parse_polymarket_ws_frame,
)
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderSide,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import CrossVenueBookPair, EventSlateState, SingleMarketState
from edge_finder.storage import ParquetReplayReader, ParquetTickRecorder


async def _iter_frames(frames: List[str]) -> AsyncIterator[str]:
    for raw in frames:
        yield raw


class KalshiWsFrameParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ticker_to_pair = {"KXTEST-YES": "PAIR-TEST-1"}
        self.recv_ns = 1_764_000_000_000_000_000

    def test_to_cents_one_dollar_boundary_and_fractions(self) -> None:
        """Verifies `'1.0000' -> 100.0` (not `1.0`), `'0.5500' -> 55.0`, and legacy ints."""
        snap_raw = json.dumps(
            {
                "type": "orderbook_snapshot",
                "seq": 1,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "ts_ms": 1_764_000_000_000,
                    "yes_dollars_fp": [["0.5500", "120.00"], ["0.0100", "50.00"]],
                    "no_dollars_fp": [["1.0000", "10.00"], ["0.4500", "80.00"]],
                },
            }
        )
        events = parse_kalshi_ws_frame(
            snap_raw,
            self.ticker_to_pair,
            recv_ns=self.recv_ns,
            default_use_yes_price=True,
        )
        self.assertEqual(len(events), 1)
        snap = events[0]
        self.assertIsInstance(snap, L2SnapshotEvent)
        assert isinstance(snap, L2SnapshotEvent)
        self.assertEqual(snap.yes_bids, ((55.0, 120.0), (1.0, 50.0)))
        self.assertEqual(snap.yes_asks, ((100.0, 10.0), (45.0, 80.0)))

        # Delta with price_dollars="1.0000" -> 100.0c
        delta_dollar_raw = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 2,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "yes",
                    "price_dollars": "1.0000",
                    "delta_fp": "15.00",
                    "ts_ms": 1_764_000_000_010,
                },
            }
        )
        d_ev = parse_kalshi_ws_frame(delta_dollar_raw, self.ticker_to_pair, recv_ns=self.recv_ns + 1)[0]
        self.assertIsInstance(d_ev, L2DeltaEvent)
        assert isinstance(d_ev, L2DeltaEvent)
        self.assertAlmostEqual(d_ev.price_cents, 100.0, places=4)

        # Legacy integer cents fallback
        delta_int_raw = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 3,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "yes",
                    "price": 55,
                    "delta": -10,
                    "ts_ms": 1_764_000_000_020,
                },
            }
        )
        d_int = parse_kalshi_ws_frame(delta_int_raw, self.ticker_to_pair, recv_ns=self.recv_ns + 2)[0]
        assert isinstance(d_int, L2DeltaEvent)
        self.assertAlmostEqual(d_int.price_cents, 55.0, places=4)
        self.assertAlmostEqual(d_int.new_size, -10.0, places=4)
        self.assertFalse(d_int.is_absolute_size)

    def test_timestamp_normalization_seconds_vs_ms_vs_iso(self) -> None:
        """Verifies `ts` seconds (<1e12 -> *1000), `ts_ms` precedence, `sending_ts_ms`, and ISO `time`."""
        # Case A: Unix seconds `ts`
        raw_sec = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 10,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "yes",
                    "price_dollars": "0.5500",
                    "delta_fp": "10.00",
                    "ts": 1_764_000_000,
                },
            }
        )
        ev_sec = parse_kalshi_ws_frame(raw_sec, self.ticker_to_pair, recv_ns=self.recv_ns)[0]
        self.assertEqual(ev_sec.exchange_ts_ms, 1_764_000_000_000)

        # Case B: `ts_ms` overrides coarse `ts`
        raw_ms = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 11,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "yes",
                    "price_dollars": "0.5500",
                    "delta_fp": "10.00",
                    "ts": 1_764_000_000,
                    "ts_ms": 1_764_000_000_456,
                },
            }
        )
        ev_ms = parse_kalshi_ws_frame(raw_ms, self.ticker_to_pair, recv_ns=self.recv_ns)[0]
        self.assertEqual(ev_ms.exchange_ts_ms, 1_764_000_000_456)

        # Case C: top-level `sending_ts_ms` fallback when `msg` omits `ts`/`ts_ms`
        raw_send_ms = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 12,
                "sending_ts_ms": 1_764_000_000_789,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "yes",
                    "price_dollars": "0.5500",
                    "delta_fp": "5.00",
                },
            }
        )
        ev_send = parse_kalshi_ws_frame(raw_send_ms, self.ticker_to_pair, recv_ns=self.recv_ns)[0]
        self.assertEqual(ev_send.exchange_ts_ms, 1_764_000_000_789)

        # Case D: ISO `time` string
        iso_str = "2026-11-29T07:30:00.250000Z"
        expected_iso_ms = int(
            dt.datetime(2026, 11, 29, 7, 30, 0, 250000, tzinfo=dt.timezone.utc).timestamp() * 1000
        )
        raw_iso = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 13,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "yes",
                    "price_dollars": "0.5500",
                    "delta_fp": "5.00",
                    "time": iso_str,
                },
            }
        )
        ev_iso = parse_kalshi_ws_frame(raw_iso, self.ticker_to_pair, recv_ns=self.recv_ns)[0]
        self.assertEqual(ev_iso.exchange_ts_ms, expected_iso_ms)

    def test_use_yes_price_no_leg_inversion_snapshot_and_delta(self) -> None:
        """
        Verifies NO-leg quotes invert `100.0 - p_no` onto `BookSide.ASK` when
        `default_use_yes_price=False`, and stay in YES-space when `True`.
        """
        delta_no_raw = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 20,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "no",
                    "price_dollars": "0.4200",
                    "delta_fp": "25.00",
                    "ts_ms": 1_764_000_000_100,
                },
            }
        )
        ev_inv = parse_kalshi_ws_frame(
            delta_no_raw,
            self.ticker_to_pair,
            recv_ns=self.recv_ns,
            default_use_yes_price=False,
        )[0]
        self.assertIsInstance(ev_inv, L2DeltaEvent)
        assert isinstance(ev_inv, L2DeltaEvent)
        self.assertEqual(ev_inv.side, BookSide.ASK)
        self.assertAlmostEqual(ev_inv.price_cents, 58.0, places=4)
        self.assertAlmostEqual(ev_inv.new_size, 25.0, places=4)
        self.assertFalse(ev_inv.is_absolute_size)

        ev_yes_mode = parse_kalshi_ws_frame(
            delta_no_raw,
            self.ticker_to_pair,
            recv_ns=self.recv_ns,
            default_use_yes_price=True,
        )[0]
        assert isinstance(ev_yes_mode, L2DeltaEvent)
        self.assertEqual(ev_yes_mode.side, BookSide.ASK)
        self.assertAlmostEqual(ev_yes_mode.price_cents, 42.0, places=4)

        # Snapshot NO-leg inversion vs YES-space
        snap_raw = json.dumps(
            {
                "type": "orderbook_snapshot",
                "seq": 1,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "ts_ms": 1_764_000_000_200,
                    "yes_dollars_fp": [["0.5400", "40.00"]],
                    "no_dollars_fp": [["0.4200", "30.00"]],
                },
            }
        )
        snap_inv = parse_kalshi_ws_frame(
            snap_raw,
            self.ticker_to_pair,
            recv_ns=self.recv_ns,
            default_use_yes_price=False,
        )[0]
        assert isinstance(snap_inv, L2SnapshotEvent)
        self.assertEqual(snap_inv.yes_bids, ((54.0, 40.0),))
        self.assertEqual(snap_inv.yes_asks, ((58.0, 30.0),))

        snap_yes = parse_kalshi_ws_frame(
            snap_raw,
            self.ticker_to_pair,
            recv_ns=self.recv_ns,
            default_use_yes_price=True,
        )[0]
        assert isinstance(snap_yes, L2SnapshotEvent)
        self.assertEqual(snap_yes.yes_bids, ((54.0, 40.0),))
        self.assertEqual(snap_yes.yes_asks, ((42.0, 30.0),))

        # YES-side delta maps to BookSide.BID regardless of mode
        delta_yes_raw = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 21,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "side": "yes",
                    "price_dollars": "0.5500",
                    "delta_fp": "12.00",
                    "ts_ms": 1_764_000_000_300,
                },
            }
        )
        for flag in (False, True):
            d_yes = parse_kalshi_ws_frame(
                delta_yes_raw,
                self.ticker_to_pair,
                recv_ns=self.recv_ns,
                default_use_yes_price=flag,
            )[0]
            assert isinstance(d_yes, L2DeltaEvent)
            self.assertEqual(d_yes.side, BookSide.BID)
            self.assertAlmostEqual(d_yes.price_cents, 55.0, places=4)

    def test_ticker_frame_emits_l2_snapshot_and_optional_trade_print(self) -> None:
        """Verifies `"ticker"` channel emits BBO `L2SnapshotEvent` and optional `TradePrintEvent`."""
        ticker_with_trade = json.dumps(
            {
                "type": "ticker",
                "sending_ts_ms": 1_764_000_001_123,
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "yes_bid_dollars": "0.5400",
                    "yes_ask_dollars": "0.5600",
                    "yes_bid_size_fp": "120.00",
                    "yes_ask_size_fp": "85.00",
                    "price_dollars": "0.5500",
                    "last_trade_size_fp": "15.00",
                    "ts": 1_764_000_001,
                },
            }
        )
        evs = parse_kalshi_ws_frame(ticker_with_trade, self.ticker_to_pair, recv_ns=self.recv_ns)
        snaps = [e for e in evs if isinstance(e, L2SnapshotEvent)]
        trades = [e for e in evs if isinstance(e, TradePrintEvent)]
        self.assertEqual(len(snaps), 1)
        self.assertEqual(len(trades), 1)
        self.assertEqual(snaps[0].yes_bids, ((54.0, 120.0),))
        self.assertEqual(snaps[0].yes_asks, ((56.0, 85.0),))
        self.assertEqual(snaps[0].exchange_ts_ms, 1_764_000_001_123)
        self.assertEqual(trades[0].exchange_ts_ms, 1_764_000_001_123)
        self.assertAlmostEqual(trades[0].price_cents, 55.0, places=4)
        self.assertAlmostEqual(trades[0].size, 15.0, places=4)

        # BBO-only ticker frame without last_trade_size_fp emits only L2SnapshotEvent
        ticker_bbo_only = json.dumps(
            {
                "type": "ticker",
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "yes_bid_dollars": "0.5300",
                    "yes_ask_dollars": "0.5700",
                    "yes_bid_size_fp": "60.00",
                    "yes_ask_size_fp": "70.00",
                    "ts_ms": 1_764_000_001_500,
                },
            }
        )
        evs_bbo = parse_kalshi_ws_frame(ticker_bbo_only, self.ticker_to_pair, recv_ns=self.recv_ns)
        self.assertEqual(len(evs_bbo), 1)
        self.assertIsInstance(evs_bbo[0], L2SnapshotEvent)
        assert isinstance(evs_bbo[0], L2SnapshotEvent)
        self.assertEqual(evs_bbo[0].yes_bids, ((53.0, 60.0),))
        self.assertEqual(evs_bbo[0].yes_asks, ((57.0, 70.0),))
        self.assertEqual(evs_bbo[0].exchange_ts_ms, 1_764_000_001_500)

        # Ticker no_bid_dollars fallback when yes_ask_dollars / yes_ask are omitted ("0.4300" -> 57.0c YES ask)
        ticker_no_bid_fallback = json.dumps(
            {
                "type": "ticker",
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "yes_bid_dollars": "0.5400",
                    "no_bid_dollars": "0.4300",
                    "yes_bid_size_fp": "25.00",
                    "yes_ask_size_fp": "30.00",
                    "ts_ms": 1_764_000_001_600,
                },
            }
        )
        evs_nobid = parse_kalshi_ws_frame(ticker_no_bid_fallback, self.ticker_to_pair, recv_ns=self.recv_ns)
        self.assertEqual(len(evs_nobid), 1)
        assert isinstance(evs_nobid[0], L2SnapshotEvent)
        self.assertEqual(evs_nobid[0].yes_bids, ((54.0, 25.0),))
        self.assertEqual(evs_nobid[0].yes_asks, ((57.0, 30.0),))

    def test_trade_frame_and_unknown_ticker_filtering(self) -> None:
        """Verifies `"trade"` frame normalization and dropping unknown tickers / control acks."""
        trade_raw = json.dumps(
            {
                "type": "trade",
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "taker_side": "no",
                    "yes_price_dollars": "0.6100",
                    "count_fp": "40.00",
                    "trade_id": "tr-99",
                    "ts": 1_764_000_002,
                },
            }
        )
        tr_evs = parse_kalshi_ws_frame(trade_raw, self.ticker_to_pair, recv_ns=self.recv_ns)
        self.assertEqual(len(tr_evs), 1)
        tr = tr_evs[0]
        self.assertIsInstance(tr, TradePrintEvent)
        assert isinstance(tr, TradePrintEvent)
        self.assertEqual(tr.side, OrderSide.NO)
        self.assertAlmostEqual(tr.price_cents, 61.0, places=4)
        self.assertAlmostEqual(tr.size, 40.0, places=4)
        self.assertEqual(tr.trade_id, "tr-99")
        self.assertEqual(tr.exchange_ts_ms, 1_764_000_002_000)

        # Trade with no_price_dollars inversion when yes_price_dollars / yes_price are absent ("0.3900" -> 61.0c)
        trade_no_px_raw = json.dumps(
            {
                "type": "trade",
                "msg": {
                    "market_ticker": "KXTEST-YES",
                    "taker_side": "no",
                    "no_price_dollars": "0.3900",
                    "count_fp": "12.00",
                    "trade_id": "tr-100",
                    "ts": 1_764_000_002,
                },
            }
        )
        tr_no_evs = parse_kalshi_ws_frame(trade_no_px_raw, self.ticker_to_pair, recv_ns=self.recv_ns)
        self.assertEqual(len(tr_no_evs), 1)
        tr_no = tr_no_evs[0]
        assert isinstance(tr_no, TradePrintEvent)
        self.assertEqual(tr_no.side, OrderSide.NO)
        self.assertAlmostEqual(tr_no.price_cents, 61.0, places=4)
        self.assertAlmostEqual(tr_no.size, 12.0, places=4)

        unknown_raw = json.dumps(
            {
                "type": "orderbook_delta",
                "seq": 1,
                "msg": {
                    "market_ticker": "KXUNKNOWN",
                    "side": "yes",
                    "price_dollars": "0.5000",
                    "delta_fp": "10.00",
                    "ts": 1_764_000_002,
                },
            }
        )
        ctrl_raw = json.dumps({"type": "subscribed", "id": 1, "msg": {"channel": "orderbook_delta"}})
        heartbeat_raw = json.dumps({"type": "heartbeat"})
        self.assertEqual(parse_kalshi_ws_frame(unknown_raw, self.ticker_to_pair, recv_ns=self.recv_ns), [])
        self.assertEqual(parse_kalshi_ws_frame(ctrl_raw, self.ticker_to_pair, recv_ns=self.recv_ns), [])
        self.assertEqual(parse_kalshi_ws_frame(heartbeat_raw, self.ticker_to_pair, recv_ns=self.recv_ns), [])

        # Polymarket batched frame + size="0" level delete check
        poly_raw = json.dumps(
            [
                {
                    "event_type": "book",
                    "asset_id": "poly_yes_1",
                    "timestamp": 1_764_000_002_100,
                    "bids": [{"price": "0.50", "size": "100"}],
                    "asks": [{"price": "0.52", "size": "80"}],
                },
                {
                    "event_type": "price_change",
                    "asset_id": "poly_yes_1",
                    "timestamp": 1_764_000_002_200,
                    "changes": [{"side": "SELL", "price": "0.52", "size": "0"}],
                },
            ]
        )
        poly_evs = parse_polymarket_ws_frame(
            poly_raw, {"poly_yes_1": "PAIR-TEST-1"}, venue=Venue.POLY_GLOBAL, recv_ns=self.recv_ns
        )
        self.assertEqual(len(poly_evs), 2)
        self.assertIsInstance(poly_evs[0], L2SnapshotEvent)
        self.assertIsInstance(poly_evs[1], L2DeltaEvent)
        assert isinstance(poly_evs[1], L2DeltaEvent)
        self.assertTrue(poly_evs[1].is_absolute_size)
        self.assertEqual(poly_evs[1].new_size, 0.0)

        # Polymarket flat price_change (without "changes" array) & last_trade_price (BUY, SELL, unknown)
        poly_flat_raw = json.dumps(
            [
                {
                    "event_type": "price_change",
                    "asset_id": "poly_yes_1",
                    "timestamp": 1_764_000_002_300,
                    "side": "BUY",
                    "price": "0.51",
                    "size": "45",
                },
                {
                    "event_type": "last_trade_price",
                    "asset_id": "poly_yes_1",
                    "timestamp": 1_764_000_002_400,
                    "side": "SELL",
                    "price": "0.51",
                    "size": "12.5",
                },
                {
                    "event_type": "last_trade_price",
                    "asset_id": "poly_yes_1",
                    "timestamp": 1_764_000_002_500,
                    "side": "BUY",
                    "price": "0.52",
                    "size": "7.5",
                },
                {
                    "event_type": "last_trade_price",
                    "asset_id": "poly_unknown",
                    "timestamp": 1_764_000_002_600,
                    "side": "BUY",
                    "price": "0.52",
                    "size": "5.0",
                },
            ]
        )
        poly_flat_evs = parse_polymarket_ws_frame(
            poly_flat_raw, {"poly_yes_1": "PAIR-TEST-1"}, venue=Venue.POLY_GLOBAL, recv_ns=self.recv_ns
        )
        self.assertEqual(len(poly_flat_evs), 3)
        flat_d = poly_flat_evs[0]
        assert isinstance(flat_d, L2DeltaEvent)
        self.assertEqual(flat_d.side, BookSide.BID)
        self.assertAlmostEqual(flat_d.price_cents, 51.0, places=4)
        self.assertAlmostEqual(flat_d.new_size, 45.0, places=4)
        self.assertTrue(flat_d.is_absolute_size)
        self.assertEqual(flat_d.exchange_ts_ms, 1_764_000_002_300)

        ltp_sell = poly_flat_evs[1]
        assert isinstance(ltp_sell, TradePrintEvent)
        self.assertEqual(ltp_sell.side, OrderSide.NO)
        self.assertAlmostEqual(ltp_sell.price_cents, 51.0, places=4)
        self.assertAlmostEqual(ltp_sell.size, 12.5, places=4)
        self.assertEqual(ltp_sell.exchange_ts_ms, 1_764_000_002_400)

        ltp_buy = poly_flat_evs[2]
        assert isinstance(ltp_buy, TradePrintEvent)
        self.assertEqual(ltp_buy.side, OrderSide.YES)
        self.assertAlmostEqual(ltp_buy.price_cents, 52.0, places=4)
        self.assertAlmostEqual(ltp_buy.size, 7.5, places=4)
        self.assertEqual(ltp_buy.exchange_ts_ms, 1_764_000_002_500)


class LiveIngestorSupervisorRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_backward_compatible_signature_and_matched_pair_routing(self) -> None:
        """Verifies `(pairs, bus, recorder=...)` legacy signature & `MatchedPair` book updates."""
        pair = MatchedPair(
            pair_id="PAIR-CBB",
            title="CBB Test",
            category="NCAAB",
            kalshi_ticker="KX-CBB-1",
            poly_condition_id="0xc1",
            poly_yes_token_id="poly_yes_1",
            poly_no_token_id="poly_no_1",
        )
        bus = UnifiedEventBus()
        bp = CrossVenueBookPair(pair, poly_venue=Venue.POLY_GLOBAL)
        bus.register_pair(bp)

        legacy_events: List[Tuple[MarketEvent, BookTopology]] = []
        bus.subscribe(lambda ev, st: legacy_events.append((ev, st)))

        # Original 2-positional + keyword signature MUST continue to work unchanged
        sup = LiveIngestorSupervisor([pair], bus, recorder=None)

        k_frames = [
            json.dumps(
                {
                    "type": "orderbook_snapshot",
                    "seq": 1,
                    "msg": {
                        "market_ticker": "KX-CBB-1",
                        "ts": 1_764_000_000,
                        "yes_dollars_fp": [["0.5400", "100.00"]],
                        "no_dollars_fp": [["0.4300", "90.00"]],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "orderbook_delta",
                    "seq": 2,
                    "msg": {
                        "market_ticker": "KX-CBB-1",
                        "side": "no",
                        "price_dollars": "0.4300",
                        "delta_fp": "-20.00",
                        "use_yes_price": False,
                        "ts": 1_764_000_001,
                    },
                }
            ),
            json.dumps(
                {
                    "type": "trade",
                    "msg": {
                        "market_ticker": "KX-CBB-1",
                        "taker_side": "yes",
                        "yes_price_dollars": "0.5700",
                        "count_fp": "20.00",
                        "trade_id": "cbb-1",
                        "ts": 1_764_000_002,
                    },
                }
            ),
        ]
        p_frames = [
            json.dumps(
                {
                    "event_type": "book",
                    "asset_id": "poly_yes_1",
                    "timestamp": 1_764_000_000_500,
                    "bids": [{"price": "0.58", "size": "110"}],
                    "asks": [{"price": "0.60", "size": "95"}],
                }
            ),
            json.dumps(
                {
                    "event_type": "price_change",
                    "asset_id": "poly_yes_1",
                    "timestamp": 1_764_000_001_500,
                    "changes": [{"side": "SELL", "price": "0.60", "size": "0"}],
                }
            ),
        ]

        await sup.ingest_kalshi_stream(_iter_frames(k_frames))
        await sup.ingest_polymarket_stream(_iter_frames(p_frames))

        self.assertTrue(bp.kalshi_book.synced)
        self.assertTrue(bp.poly_book.synced)
        self.assertEqual(bp.kalshi_book.top_yes_asks(1), [(57.0, 70.0)])
        self.assertEqual(bp.poly_book.top_yes_asks(1), [])
        self.assertEqual(len(legacy_events), 5)
        self.assertTrue(all(isinstance(st, CrossVenueBookPair) for _, st in legacy_events))

    async def test_single_market_routing_explicit_and_bus_auto_discovery(self) -> None:
        """
        Verifies `SingleMarketState` registration via `single_markets` arg and `bus.single_markets`
        (`include_bus_markets=True` vs `False`), plus `subscribe` vs `subscribe_universal`.
        """
        mkt_a = MarketInstrument("MKT-EXPLICIT", "KX-EXP", "Explicit Single", category="NCAAB")
        mkt_b = MarketInstrument("MKT-BUS", "KX-BUS", "Bus Auto Single", category="CRYPTO_15M")
        sm_a = SingleMarketState(mkt_a)
        sm_b = SingleMarketState(mkt_b)

        bus = UnifiedEventBus()
        bus.register_market(sm_a)
        bus.register_market(sm_b)

        sup_no_bus = LiveIngestorSupervisor(
            [],
            bus,
            single_markets=[sm_a],
            include_bus_markets=False,
        )
        self.assertIn("KX-EXP", sup_no_bus.ticker_to_pair)
        self.assertNotIn("KX-BUS", sup_no_bus.ticker_to_pair)

        sup_with_bus = LiveIngestorSupervisor(
            [],
            bus,
            single_markets=[sm_a],
            include_bus_markets=True,
            use_yes_price=False,
        )
        self.assertIn("KX-EXP", sup_with_bus.ticker_to_pair)
        self.assertIn("KX-BUS", sup_with_bus.ticker_to_pair)

        legacy_calls: List[Tuple[MarketEvent, BookTopology]] = []
        univ_calls: List[Tuple[MarketEvent, BookTopology]] = []
        bus.subscribe(lambda ev, st: legacy_calls.append((ev, st)))
        bus.subscribe_universal(lambda ev, st: univ_calls.append((ev, st)))

        frames = [
            json.dumps(
                {
                    "type": "orderbook_snapshot",
                    "seq": 1,
                    "msg": {
                        "market_ticker": "KX-EXP",
                        "ts": 1_764_000_010,
                        "yes_dollars_fp": [["0.4800", "50.00"]],
                        "no_dollars_fp": [["0.4900", "50.00"]],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "orderbook_snapshot",
                    "seq": 1,
                    "msg": {
                        "market_ticker": "KX-BUS",
                        "ts": 1_764_000_011,
                        "yes_dollars_fp": [["0.6000", "75.00"]],
                        "no_dollars_fp": [["0.3800", "75.00"]],
                    },
                }
            ),
        ]
        await sup_with_bus.ingest_kalshi_stream(_iter_frames(frames))

        # Legacy subscribers must NOT receive single-market events
        self.assertEqual(len(legacy_calls), 0)
        self.assertEqual(len(univ_calls), 2)
        self.assertTrue(all(isinstance(st, SingleMarketState) for _, st in univ_calls))
        self.assertTrue(sm_a.book.synced)
        self.assertTrue(sm_b.book.synced)
        self.assertEqual(sm_a.book.top_yes_asks(1), [(51.0, 50.0)])
        self.assertEqual(sm_b.book.top_yes_asks(1), [(62.0, 75.0)])

        # MarketInstrument passed directly in single_markets auto-wraps into SingleMarketState & registers on bus
        raw_inst = MarketInstrument("MKT-RAW-INST", "KX-RAW-INST", "Raw Instrument", category="WEATHER")
        sup_raw = LiveIngestorSupervisor([], bus, single_markets=[raw_inst], include_bus_markets=False)
        self.assertIn("MKT-RAW-INST", bus.single_markets)
        self.assertIn("KX-RAW-INST", sup_raw.ticker_to_pair)
        self.assertNotIn("KX-BUS", sup_raw.ticker_to_pair)
        await sup_raw.ingest_kalshi_stream(
            _iter_frames(
                [
                    json.dumps(
                        {
                            "type": "orderbook_snapshot",
                            "seq": 1,
                            "msg": {
                                "market_ticker": "KX-RAW-INST",
                                "ts": 1_764_000_012,
                                "yes_dollars_fp": [["0.4000", "20.00"]],
                                "no_dollars_fp": [["0.5700", "20.00"]],
                            },
                        }
                    )
                ]
            )
        )
        self.assertTrue(bus.single_markets["MKT-RAW-INST"].book.synced)
        self.assertEqual(bus.single_markets["MKT-RAW-INST"].book.top_yes_asks(1), [(43.0, 20.0)])

    async def test_event_slate_routing_and_sequence_gap_halt(self) -> None:
        """
        Verifies `EventSlateState` multi-leg Kalshi routing (`slates` arg & `bus.slates`)
        and verifies a skipped `seq` sets `slate.all_synced() == False` and logs `bus.sequence_gaps`.
        """
        slate = EventSlateState("SLATE-WX", "NYC High Temp", category="WEATHER", mutually_exclusive=True)
        slate.add_leg(MarketInstrument("WX-B1", "KXHIGH-B1", "Bucket 1", category="WEATHER", slate_id="SLATE-WX"))
        slate.add_leg(MarketInstrument("WX-B2", "KXHIGH-B2", "Bucket 2", category="WEATHER", slate_id="SLATE-WX"))

        bus = UnifiedEventBus()
        bus.register_slate(slate)

        legacy_calls: List[MarketEvent] = []
        univ_calls: List[Tuple[MarketEvent, BookTopology]] = []
        bus.subscribe(lambda ev, _st: legacy_calls.append(ev))
        bus.subscribe_universal(lambda ev, st: univ_calls.append((ev, st)))

        sup = LiveIngestorSupervisor([], bus, slates=[slate], use_yes_price=False)

        snap_frames = [
            json.dumps(
                {
                    "type": "orderbook_snapshot",
                    "seq": 1,
                    "msg": {
                        "market_ticker": "KXHIGH-B1",
                        "ts": 1_764_000_020,
                        "yes_dollars_fp": [["0.4000", "50.00"]],
                        "no_dollars_fp": [["0.5800", "50.00"]],  # YES ask = 42.0c
                    },
                }
            ),
            json.dumps(
                {
                    "type": "orderbook_snapshot",
                    "seq": 1,
                    "msg": {
                        "market_ticker": "KXHIGH-B2",
                        "ts": 1_764_000_020,
                        "yes_dollars_fp": [["0.5500", "50.00"]],
                        "no_dollars_fp": [["0.4200", "50.00"]],  # YES ask = 58.0c
                    },
                }
            ),
        ]
        await sup.ingest_kalshi_stream(_iter_frames(snap_frames))

        self.assertEqual(len(legacy_calls), 0)
        self.assertEqual(len(univ_calls), 2)
        self.assertTrue(all(isinstance(st, EventSlateState) for _, st in univ_calls))
        self.assertTrue(slate.all_synced())
        self.assertAlmostEqual(slate.sum_yes_asks_cents() or 0.0, 100.0, places=4)

        # Inject seq=3 skipping seq=2 on KXHIGH-B1 -> must halt dispatch and unsync slate
        gap_frame = [
            json.dumps(
                {
                    "type": "orderbook_delta",
                    "seq": 3,
                    "msg": {
                        "market_ticker": "KXHIGH-B1",
                        "side": "yes",
                        "price_dollars": "0.4100",
                        "delta_fp": "20.00",
                        "ts": 1_764_000_021,
                    },
                }
            )
        ]
        events_before = bus.events_processed
        univ_before = len(univ_calls)
        await sup.ingest_kalshi_stream(_iter_frames(gap_frame))

        self.assertEqual(len(bus.sequence_gaps), 1)
        self.assertFalse(slate.legs["WX-B1"].book.synced)
        self.assertFalse(slate.all_synced())
        self.assertEqual(bus.events_processed, events_before)
        self.assertEqual(len(univ_calls), univ_before)

    async def test_end_to_end_parquet_record_and_replay_parity(self) -> None:
        """
        Tier 4 E2E: Streams `MatchedPair` + `SingleMarketState` + `EventSlateState` into
        `ParquetTickRecorder` (using valid epoch ms `1_764_000_000_000`), replays via
        `ParquetReplayReader`, and asserts exact Live == Replay book parity.
        """
        def _build_topology() -> Tuple[
            UnifiedEventBus,
            CrossVenueBookPair,
            SingleMarketState,
            EventSlateState,
        ]:
            bus = UnifiedEventBus()
            pair = MatchedPair(
                pair_id="PAIR-E2E",
                title="E2E Pair",
                category="NCAAB",
                kalshi_ticker="KX-E2E-PAIR",
                poly_condition_id="0xe2e",
                poly_yes_token_id="poly_e2e_yes",
                poly_no_token_id="poly_e2e_no",
            )
            bp = CrossVenueBookPair(pair)
            bus.register_pair(bp)

            sm = SingleMarketState(
                MarketInstrument("SINGLE-E2E", "KX-E2E-SINGLE", "Single E2E", category="CRYPTO_15M")
            )
            bus.register_market(sm)

            sl = EventSlateState("SLATE-E2E", "E2E Slate", category="WEATHER", mutually_exclusive=True)
            sl.add_leg(MarketInstrument("SL-L1", "KX-SL-1", "Leg 1", category="WEATHER", slate_id="SLATE-E2E"))
            sl.add_leg(MarketInstrument("SL-L2", "KX-SL-2", "Leg 2", category="WEATHER", slate_id="SLATE-E2E"))
            bus.register_slate(sl)
            return bus, bp, sm, sl

        with tempfile.TemporaryDirectory() as tmp:
            tick_dir = Path(tmp) / "ticks"
            bus_live, bp_live, sm_live, sl_live = _build_topology()
            recorder = ParquetTickRecorder(tick_dir, flush_every=100)
            sup = LiveIngestorSupervisor(
                [bp_live.pair],
                bus_live,
                recorder=recorder,
                include_bus_markets=True,
                use_yes_price=False,
            )

            kalshi_frames = [
                json.dumps(
                    {
                        "type": "orderbook_snapshot",
                        "seq": 1,
                        "msg": {
                            "market_ticker": "KX-E2E-PAIR",
                            "ts": 1_764_000_000,
                            "yes_dollars_fp": [["0.5000", "100.00"]],
                            "no_dollars_fp": [["0.4500", "80.00"]],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "orderbook_delta",
                        "seq": 2,
                        "msg": {
                            "market_ticker": "KX-E2E-PAIR",
                            "side": "no",
                            "price_dollars": "0.4500",
                            "delta_fp": "-30.00",
                            "ts": 1_764_000_001,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "orderbook_snapshot",
                        "seq": 1,
                        "msg": {
                            "market_ticker": "KX-E2E-SINGLE",
                            "ts_ms": 1_764_000_002_250,
                            "yes_dollars_fp": [["0.9800", "40.00"]],
                            "no_dollars_fp": [["0.0000", "0.00"]],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "ticker",
                        "msg": {
                            "market_ticker": "KX-E2E-SINGLE",
                            "yes_bid_dollars": "0.9800",
                            "yes_ask_dollars": "1.0000",
                            "yes_bid_size_fp": "40.00",
                            "yes_ask_size_fp": "15.00",
                            "price_dollars": "0.9900",
                            "last_trade_size_fp": "5.00",
                            "ts": 1_764_000_003,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "orderbook_snapshot",
                        "seq": 1,
                        "msg": {
                            "market_ticker": "KX-SL-1",
                            "ts": 1_764_000_004,
                            "yes_dollars_fp": [["0.3800", "50.00"]],
                            "no_dollars_fp": [["0.6000", "50.00"]],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "orderbook_snapshot",
                        "seq": 1,
                        "msg": {
                            "market_ticker": "KX-SL-2",
                            "ts": 1_764_000_005,
                            "yes_dollars_fp": [["0.5600", "50.00"]],
                            "no_dollars_fp": [["0.4200", "50.00"]],
                        },
                    }
                ),
            ]
            poly_frames = [
                json.dumps(
                    {
                        "event_type": "book",
                        "asset_id": "poly_e2e_yes",
                        "timestamp": 1_764_000_001_500,
                        "bids": [{"price": "0.52", "size": "90"}],
                        "asks": [{"price": "0.55", "size": "70"}],
                    }
                ),
                json.dumps(
                    {
                        "event_type": "price_change",
                        "asset_id": "poly_e2e_yes",
                        "timestamp": 1_764_000_002_500,
                        "changes": [{"side": "SELL", "price": "0.55", "size": "0"}],
                    }
                ),
            ]

            await sup.ingest_kalshi_stream(_iter_frames(kalshi_frames))
            await sup.ingest_polymarket_stream(_iter_frames(poly_frames))
            out_path = recorder.flush()
            self.assertIsNotNone(out_path)
            assert out_path is not None
            self.assertTrue(out_path.exists())

            bus_rep, bp_rep, sm_rep, sl_rep = _build_topology()
            replayed_events = list(ParquetReplayReader(tick_dir).iter_events())
            self.assertGreaterEqual(len(replayed_events), 8)

            prev_recv_ns = -1
            for ev in replayed_events:
                self.assertGreaterEqual(ev.recv_ns, prev_recv_ns)
                prev_recv_ns = ev.recv_ns
                await bus_rep.publish(ev)

            self.assertEqual(bus_live.events_processed, bus_rep.events_processed)
            self.assertEqual(bp_live.kalshi_book.top_yes_bids(5), bp_rep.kalshi_book.top_yes_bids(5))
            self.assertEqual(bp_live.kalshi_book.top_yes_asks(5), bp_rep.kalshi_book.top_yes_asks(5))
            self.assertEqual(bp_live.poly_book.top_yes_bids(5), bp_rep.poly_book.top_yes_bids(5))
            self.assertEqual(bp_live.poly_book.top_yes_asks(5), bp_rep.poly_book.top_yes_asks(5))
            self.assertEqual(sm_live.book.top_yes_bids(5), sm_rep.book.top_yes_bids(5))
            self.assertEqual(sm_live.book.top_yes_asks(5), sm_rep.book.top_yes_asks(5))
            self.assertEqual(sm_rep.book.top_yes_asks(1), [(100.0, 15.0)])
            self.assertTrue(sl_rep.all_synced())
            self.assertEqual(sl_live.sum_yes_asks_cents(), sl_rep.sum_yes_asks_cents())
            self.assertAlmostEqual(sl_rep.sum_yes_asks_cents() or 0.0, 98.0, places=4)


if __name__ == "__main__":
    unittest.main()
