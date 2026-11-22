"""
End-to-end integration test for `edge_finder/server.py` + `ui/index.html`:
Verifies FastAPI serves the refined Cockpit UI (`GET /`), JSON state (`GET /api/state`),
and live WebSocket `STATE_SNAPSHOT` broadcasts (`WS /ws`) with full L2 ladders and trades.
"""

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from edge_finder.bus import UnifiedEventBus
from edge_finder.models import L2SnapshotEvent, MatchedPair, Venue
from edge_finder.orderbook import CrossVenueBookPair
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore


class CockpitUiServerTests(unittest.TestCase):
    def test_cockpit_server_http_and_websocket_hydration(self) -> None:
        """Verifies `/` HTML delivery, `/api/state`, and `/ws` live L2 + trade snapshot push."""
        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"
        self.assertTrue(ui_path.exists())

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_ui.db")
            bus = UnifiedEventBus()
            pair = MatchedPair(
                pair_id="CBB-MICH-MSU-TEST",
                title="Michigan vs Michigan State",
                category="NCAAB",
                kalshi_ticker="KXNCAAMBGAME-TEST",
                poly_condition_id="0xabc",
                poly_yes_token_id="1001",
                poly_no_token_id="1002",
                poly_fee_rate=0.03,
                kalshi_multiplier=0.07,
                rule_verified=True,
                settlement_notes="Verified regulation + OT",
            )
            ledger.upsert_pair(pair)
            bp = CrossVenueBookPair(pair, poly_venue=Venue.POLY_GLOBAL)
            bp.kalshi_book.apply_snapshot(
                L2SnapshotEvent(
                    pair_id=pair.pair_id,
                    venue=Venue.KALSHI,
                    yes_bids=((54.0, 150.0),),
                    yes_asks=((56.0, 180.0), (57.0, 250.0)),
                    exchange_ts_ms=1000,
                    recv_ns=1_000_000,
                    seq=1,
                )
            )
            bp.poly_book.apply_snapshot(
                L2SnapshotEvent(
                    pair_id=pair.pair_id,
                    venue=Venue.POLY_GLOBAL,
                    yes_bids=((63.0, 200.0), (62.0, 300.0)),
                    yes_asks=((65.0, 190.0),),
                    exchange_ts_ms=1005,
                    recv_ns=1_005_000,
                )
            )
            bus.register_pair(bp)

            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            resp_html = client.get("/")
            self.assertEqual(resp_html.status_code, 200)
            self.assertIn("walkAskLadder", resp_html.text)
            self.assertIn("step-slider", resp_html.text)

            resp_state = client.get("/api/state")
            self.assertEqual(resp_state.status_code, 200)
            data = resp_state.json()
            self.assertEqual(data["type"], "STATE_SNAPSHOT")
            self.assertEqual(len(data["markets"]), 1)
            self.assertGreater(data["markets"][0]["net_edge_cents"], 3.0)

            with client.websocket_connect("/ws") as ws:
                snap = ws.receive_json()
                self.assertEqual(snap["type"], "STATE_SNAPSHOT")
                self.assertEqual(snap["markets"][0]["pair_id"], "CBB-MICH-MSU-TEST")
                self.assertEqual(len(snap["markets"][0]["kalshi_asks"]), 2)

            ledger.close()



    def test_cli_demo_allocate_and_lab_smoke(self) -> None:
        """Verifies `run_demo()`, `allocate`, and `run_position_and_mover_lab()` execute cleanly."""
        import asyncio
        import io
        from contextlib import redirect_stdout
        import run_cockpit

        buf = io.StringIO()
        with redirect_stdout(buf):
            asyncio.run(run_cockpit.run_demo(serve=False))
            run_cockpit.run_position_and_mover_lab()
        out = buf.getvalue()
        self.assertIn("Null Hypothesis Verified", out)
        self.assertIn("Phase 2 Lead-Lag Engine", out)
        self.assertIn("60s TWAP Wick Lock-In", out)



    def test_nov2026_zero_wait_historical_pipelines(self) -> None:
        """Verifies Keyless Kalshi cutoff candlesticks, Predexon v2 L2, and HF Parquet import."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from edge_finder.hist_backfill import HistoricalBackfiller
        from edge_finder.storage import ParquetReplayReader, ParquetTickRecorder

        pair = MatchedPair(
            pair_id="CBB-HIST-TEST",
            title="Michigan vs Creighton",
            category="NCAAB",
            kalshi_ticker="KXNCAAMBGAME-26NOV24-MICH",
            poly_condition_id="0xcond123",
            poly_yes_token_id="9991",
            poly_no_token_id="9992",
            poly_fee_rate=0.03,
            kalshi_multiplier=0.07,
            rule_verified=True,
        )

        def mock_http(url: str, _hdrs: object = None) -> object:
            if "historical/cutoff" in url:
                return {"market_settled_ts": 1_760_000_000, "trades_created_ts": 1_760_000_000}
            if "/candlesticks" in url:
                return {
                    "ticker": pair.kalshi_ticker,
                    "candlesticks": [
                        {
                            "end_period_ts": 1_763_700_060,
                            "yes_bid": {"close_dollars": "0.5500"},
                            "yes_ask": {"close_dollars": "0.5700"},
                            "open_interest_fp": "1200.00",
                        }
                    ],
                }
            if "api.predexon.com/v2/" in url:
                return {
                    "orderbooks": [
                        {
                            "timestamp": 1_763_700_065_000,
                            "bids": [{"price": "0.56", "size": 210}],
                            "asks": [{"price": "0.58", "size": 195}],
                        }
                    ]
                }
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "ticks"
            rec = ParquetTickRecorder(tdir)
            bf = HistoricalBackfiller(rec, http_get=mock_http, predexon_api_key="px_free_key")

            n_kc = bf.backfill_kalshi_bid_ask_candlesticks(pair, 1_763_700_000, 1_763_700_120)
            n_px = bf.backfill_predexon_l2_orderbooks(pair, 1_763_700_000_000, 1_763_700_120_000)
            self.assertEqual(n_kc, 1)
            self.assertEqual(n_px, 2)

            # Create a mock HuggingFace L2 Parquet slice (`polyorderbooks` flat schema)
            hf_pq = Path(tmp) / "hf_sample.parquet"
            tbl = pa.table(
                {
                    "market_slug": ["mich-crei", "other-mkt"],
                    "timestamp": [1_763_700_070, 1_763_700_071],
                    "best_bid": [0.56, 0.40],
                    "best_ask": [0.58, 0.42],
                    "bid_size": [320.0, 100.0],
                    "ask_size": [290.0, 100.0],
                }
            )
            pq.write_table(tbl, hf_pq)
            n_hf = bf.ingest_external_l2_parquet(hf_pq, pair_id=pair.pair_id, market_filter="mich-crei")
            self.assertEqual(n_hf, 1)

            rec.flush()
            events = list(ParquetReplayReader(tdir).iter_events())
            self.assertEqual(len(events), 4)


if __name__ == "__main__":
    unittest.main()
