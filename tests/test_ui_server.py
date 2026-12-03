"""
End-to-end integration test for `edge_finder/server.py` + `ui/index.html`:
Verifies FastAPI serves the refined Cockpit UI (`GET /`), JSON state (`GET /api/state`),
and live WebSocket `STATE_SNAPSHOT` broadcasts (`WS /ws`) with full L2 ladders and trades.
"""

import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from edge_finder.bus import UnifiedEventBus
from edge_finder.models import L2SnapshotEvent, MatchedPair, Venue
from edge_finder.orderbook import CrossVenueBookPair
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore
from edge_finder.validator import PromotionValidationReport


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
                kalshi_multiplier=1.0,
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
            self.assertIn('id="viz-tiers"', resp_html.text)
            self.assertIn('id="tiers-stage"', resp_html.text)
            self.assertIn('id="data-origin-badge"', resp_html.text)
            self.assertIn("Paper Trade (50 contracts)", resp_html.text)
            self.assertNotIn("Paper Trade (50c)", resp_html.text)
            self.assertIn("applyStateSnapshot", resp_html.text)
            self.assertIn("compareKalshiVsPolymarket15mOffline", resp_html.text)
            self.assertIn("evaluateParlayOffline", resp_html.text)
            self.assertIn('id="parlay-rho"', resp_html.text)
            self.assertIn("3-leg PSD floor", resp_html.text)
            self.assertIn("isHttpServed", resp_html.text)

            resp_state = client.get("/api/state")
            self.assertEqual(resp_state.status_code, 200)
            data = resp_state.json()
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["type"], "STATE_SNAPSHOT")
            self.assertEqual(len(data["markets"]), 1)
            mkt0 = data["markets"][0]
            self.assertAlmostEqual(mkt0["poly_fee_rate"], 0.03, places=6)
            self.assertEqual(mkt0["kalshi_no_asks"], [[46.0, 150.0]])
            self.assertEqual(mkt0["poly_yes_asks"], [[65.0, 190.0]])
            self.assertGreater(mkt0["net_edge_cents"], 3.0)
            self.assertAlmostEqual(mkt0["net_edge_cents"], 4.58, places=2)

            with client.websocket_connect("/ws") as ws:
                snap = ws.receive_json()
                self.assertEqual(snap["type"], "STATE_SNAPSHOT")
                self.assertEqual(snap["markets"][0]["pair_id"], "CBB-MICH-MSU-TEST")
                self.assertEqual(len(snap["markets"][0]["kalshi_asks"]), 2)

            ledger.close()

    def test_markets_empty_book_validation_gates_and_quant_snapshots(self) -> None:
        """Verifies empty/CRYPTO_15M books, dynamic validation_gates, and strict JSON quant payloads."""
        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_gates.db")
            bus = UnifiedEventBus()

            crypto_pair = MatchedPair(
                pair_id="BTC-15M-EMPTY-TEST",
                title="BTC > 95k 15m",
                category="CRYPTO_15M",
                kalshi_ticker="KXBTC15M-TEST",
                poly_condition_id="0xbtc15m",
                poly_yes_token_id="2001",
                poly_no_token_id="2002",
                poly_fee_rate=0.03,
                kalshi_multiplier=1.0,
                rule_verified=True,
            )
            ledger.upsert_pair(crypto_pair)
            bus.register_pair(CrossVenueBookPair(crypto_pair, poly_venue=Venue.POLY_GLOBAL))

            # 1. Unattached PromotionValidationReport
            app_unattached = create_cockpit_app(bus, ledger, ui_path)
            client_unattached = TestClient(app_unattached)
            snap_un = client_unattached.get("/api/state").json()
            json.dumps(snap_un, allow_nan=False)

            self.assertEqual(len(snap_un["markets"]), 1)
            em = snap_un["markets"][0]
            self.assertAlmostEqual(em["poly_fee_rate"], 0.05, places=6)
            self.assertEqual(em["kalshi_asks"], [])
            self.assertEqual(em["kalshi_no_asks"], [])
            self.assertEqual(em["poly_yes_asks"], [])
            self.assertEqual(em["poly_no_asks"], [])
            self.assertIsNone(em["net_edge_cents"])
            self.assertIsNone(em["total_fee_cents"])

            gates_un = {g["name"]: g for g in snap_un["validation_gates"]}
            self.assertIn("5-Gate Cluster Validation", gates_un)
            self.assertFalse(gates_un["5-Gate Cluster Validation"]["passed"])
            self.assertIn("2x Latency Stress", gates_un)
            self.assertFalse(gates_un["2x Latency Stress"]["passed"])

            self.assertEqual(len(snap_un["tier_comparison"]), 24)
            self.assertEqual(snap_un["starting_recommendation"]["bankroll_usd"], 10000.0)
            self.assertIn("correlated_sgp_maker", snap_un["parlay_diagnostics"])
            self.assertIn("cross_game_parlay_taker", snap_un["parlay_diagnostics"])
            self.assertGreater(snap_un["parlay_diagnostics"]["correlated_sgp_maker"]["net_edge_bps"], 0.0)
            self.assertLess(snap_un["parlay_diagnostics"]["cross_game_parlay_taker"]["net_edge_bps"], 0.0)
            for k in (
                "kalshi_naive_taker",
                "polymarket_naive_taker",
                "kalshi_maker_twap",
                "polymarket_maker_rebate",
                "verdict",
            ):
                self.assertIn(k, snap_un["btc_15m_comparison"])

            # 2. Attached PromotionValidationReport (all 23 fields)
            report = PromotionValidationReport(
                strategy_id="POD1_TEST",
                n_clusters=42,
                num_trials_deflated=4,
                total_net_pnl_usd=420.0,
                mean_cluster_pnl_usd=10.0,
                pnl_ci_lower_95_usd=185.0,
                pnl_ci_median_usd=410.0,
                mdd_95_usd=32.0,
                mdd_99_usd=48.0,
                mdd_99_bankroll_frac=0.0048,
                raw_per_cluster_sharpe=1.45,
                deflated_sharpe_prob=0.962,
                brier_skill_score=0.14,
                baseline_latency_pnl_usd=420.0,
                stressed_2x_latency_pnl_usd=340.0,
                latency_2x_retention_ratio=0.8095,
                gate_min_clusters=True,
                gate_positive_ci95=True,
                gate_brier_skill=True,
                gate_2x_latency_survival=True,
                gate_deflated_sharpe=True,
                passed_all_gates=True,
                rejection_reasons=(),
            )
            app_attached = create_cockpit_app(bus, ledger, ui_path, validation_report=report)
            client_attached = TestClient(app_attached)
            snap_att = client_attached.get("/api/state").json()
            json.dumps(snap_att, allow_nan=False)

            gates_att = {g["name"]: g for g in snap_att["validation_gates"]}
            self.assertEqual(len(snap_att["validation_gates"]), 6)
            self.assertTrue(gates_att["Min Clusters (>=30)"]["passed"])
            self.assertTrue(gates_att["95% CI PnL > $0"]["passed"])
            self.assertTrue(gates_att["Brier Skill > 0"]["passed"])
            self.assertTrue(gates_att["2x Latency Survival"]["passed"])
            self.assertTrue(gates_att["Deflated Sharpe (DSR >= 0.90)"]["passed"])
            self.assertFalse(gates_att["Risk Firewall"]["passed"])

            pool_att = client_attached.get("/api/pool?pool_usd=15000").json()
            chk = {c["item_id"]: c for c in pool_att["readiness_checklist"]}
            self.assertTrue(chk["VAL_5_GATES"]["verified"])

            ledger.close()

    def test_api_tiers_and_pool_clamping_and_recommendations(self) -> None:
        """Verifies /api/tiers across bankrolls, _clamp_finite NaN/Inf/neg handling, and /api/pool."""
        from edge_finder.server import _clamp_finite

        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_tiers.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            # $2,500 Small Retail -> KALSHI_NICHE_MAKER, PDT=False, Margin=False
            r_2500 = client.get("/api/tiers?bankroll_usd=2500")
            self.assertEqual(r_2500.status_code, 200)
            d_2500 = r_2500.json()
            json.dumps(d_2500, allow_nan=False)
            self.assertEqual(d_2500["bankroll_usd"], 2500.0)
            self.assertEqual(d_2500["starting_recommendation"]["recommended_strategy_id"], "KALSHI_NICHE_MAKER")
            self.assertTrue(d_2500["starting_recommendation"]["eligible"])
            self.assertFalse(d_2500["starting_recommendation"]["pdt_eligible"])
            self.assertFalse(d_2500["starting_recommendation"]["futures_margin_eligible"])
            self.assertEqual(len(d_2500["tier_comparison"]), 24)

            # $15,000 Mid Pod -> KALSHI_NICHE_MAKER + CME futures overflow
            r_15k = client.get("/api/tiers?bankroll_usd=15000")
            self.assertEqual(r_15k.status_code, 200)
            d_15k = r_15k.json()
            json.dumps(d_15k, allow_nan=False)
            self.assertEqual(d_15k["bankroll_usd"], 15000.0)
            self.assertEqual(d_15k["starting_recommendation"]["recommended_strategy_id"], "KALSHI_NICHE_MAKER")
            self.assertTrue(d_15k["starting_recommendation"]["futures_margin_eligible"])
            self.assertFalse(d_15k["starting_recommendation"]["pdt_eligible"])
            self.assertEqual(d_15k["starting_recommendation"]["overflow_strategy_id"], "CME_MICRO_FUTURES_OFI")

            # $100,000 Larger Pool -> PDT unlocked, saturated niche overtaken by EQUITY_EARNINGS_VRP_PEAD
            r_100k = client.get("/api/tiers?bankroll_usd=100000")
            self.assertEqual(r_100k.status_code, 200)
            d_100k = r_100k.json()
            json.dumps(d_100k, allow_nan=False)
            self.assertEqual(d_100k["bankroll_usd"], 100000.0)
            self.assertTrue(d_100k["starting_recommendation"]["pdt_eligible"])
            self.assertEqual(d_100k["starting_recommendation"]["recommended_strategy_id"], "EQUITY_EARNINGS_VRP_PEAD")

            # NaN / Inf / Negative clamping via _clamp_finite
            for q in ("nan", "NaN", "inf", "-inf"):
                resp = client.get(f"/api/tiers?bankroll_usd={q}")
                self.assertEqual(resp.status_code, 200)
                payload = resp.json()
                json.dumps(payload, allow_nan=False)
                self.assertEqual(payload["bankroll_usd"], 10000.0)

            r_neg = client.get("/api/tiers?bankroll_usd=-500")
            self.assertEqual(r_neg.status_code, 200)
            self.assertEqual(r_neg.json()["bankroll_usd"], 100.0)
            self.assertEqual(_clamp_finite(float("nan"), 10000.0, 100.0), 10000.0)
            self.assertEqual(_clamp_finite(float("inf"), 10000.0, 100.0), 10000.0)
            self.assertEqual(_clamp_finite(float("-inf"), 10000.0, 100.0), 10000.0)
            self.assertEqual(_clamp_finite("invalid", 10000.0, 100.0), 10000.0)

            # GET /api/pool?pool_usd=15000 includes starting_recommendation
            r_pool = client.get("/api/pool?pool_usd=15000")
            self.assertEqual(r_pool.status_code, 200)
            d_pool = r_pool.json()
            json.dumps(d_pool, allow_nan=False)
            self.assertEqual(d_pool["tranches"]["total_pool_usd"], 15000.0)
            self.assertIn("starting_recommendation", d_pool)
            self.assertEqual(d_pool["starting_recommendation"]["bankroll_usd"], 15000.0)
            self.assertEqual(d_pool["starting_recommendation"]["recommended_strategy_id"], "KALSHI_NICHE_MAKER")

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
            kalshi_multiplier=1.0,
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

    def test_api_scanner_endpoint_and_clamping(self) -> None:
        """Verifies GET /api/scanner default/bankroll payloads, rule-hazard verdicts, ordering, and clamping."""
        from edge_finder.server import _clamp_finite

        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_scanner.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            for url in ("/api/scanner", "/api/scanner?bankroll_usd=2500.0"):
                resp = client.get(url)
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                json.dumps(data, allow_nan=False)

                self.assertEqual(data["source"], "default_offline_snapshot")
                self.assertEqual(data["bankroll_usd"], 2500.0)
                self.assertEqual(data["errors"], [])
                self.assertEqual(data["summary"]["total_markets"], 12)
                self.assertEqual(data["summary"]["cross_venue_pairs"], 1)
                self.assertEqual(
                    data["summary"]["by_strategy_family"],
                    {
                        "KALSHI_NICHE_MAKER": 6,
                        "CRYPTO_15M_MAKER_TWAP": 2,
                        "PARLAY_COMBO_NEGRISK": 2,
                        "CROSS_VENUE_ARB": 2,
                    },
                )
                self.assertEqual(
                    data["summary"]["by_recommended_action"],
                    {
                        "ALLOW": 9,
                        "CAUTION_WIDEN": 1,
                        "REJECT_TRAP": 2,
                    },
                )
                self.assertEqual(len(data["cross_venue_pairs"]), 1)
                self.assertEqual(data["cross_venue_pairs"][0]["pair_id"], "NCAAB-MICH-VILL-261129-ML")
                self.assertTrue(data["cross_venue_pairs"][0]["rule_verified"])

                opps = data["opportunities"]
                self.assertEqual(len(opps), 12)
                scores = [o["rank_score"] for o in opps]
                self.assertEqual(scores, sorted(scores, reverse=True))

                by_id = {o["market_id"]: o for o in opps}

                rt = by_id["KXRT-26NOV29-ABOVE75"]
                self.assertAlmostEqual(rt["yes_bid_cents"], 99.0, places=4)
                self.assertAlmostEqual(rt["yes_ask_cents"], 100.0, places=4)
                self.assertTrue(rt["hazard"]["strict_vs_inclusive_flag"])
                self.assertAlmostEqual(rt["hazard"]["hazard_score"], 0.2, places=6)
                self.assertEqual(rt["hazard"]["recommended_action"], "ALLOW")

                trap_btc = by_id["KXBTC15M-26NOV29-TRAP"]
                self.assertAlmostEqual(trap_btc["hazard"]["hazard_score"], 0.7, places=6)
                self.assertEqual(trap_btc["hazard"]["recommended_action"], "REJECT_TRAP")
                self.assertAlmostEqual(trap_btc["adjusted_velocity_annual_pct"], 0.0, places=6)
                self.assertAlmostEqual(trap_btc["rank_score"], -70.0, places=4)

                trap_uma = by_id["0xcond_disputed_trap"]
                self.assertAlmostEqual(trap_uma["hazard"]["hazard_score"], 0.95, places=6)
                self.assertEqual(trap_uma["hazard"]["recommended_action"], "REJECT_TRAP")
                self.assertAlmostEqual(trap_uma["adjusted_velocity_annual_pct"], 0.0, places=6)
                self.assertAlmostEqual(trap_uma["rank_score"], -95.0, places=4)

                pend_uma = by_id["0xcond_nyc_pending"]
                self.assertAlmostEqual(pend_uma["hazard"]["hazard_score"], 0.3, places=6)
                self.assertEqual(pend_uma["hazard"]["recommended_action"], "CAUTION_WIDEN")

            r_100k = client.get("/api/scanner?bankroll_usd=100000.0")
            self.assertEqual(r_100k.status_code, 200)
            d_100k = r_100k.json()
            json.dumps(d_100k, allow_nan=False)
            self.assertEqual(d_100k["bankroll_usd"], 100000.0)
            self.assertEqual(d_100k["summary"]["total_markets"], 12)

            for q in ("nan", "NaN", "inf", "-inf"):
                r_nf = client.get(f"/api/scanner?bankroll_usd={q}")
                self.assertEqual(r_nf.status_code, 200)
                d_nf = r_nf.json()
                json.dumps(d_nf, allow_nan=False)
                self.assertEqual(d_nf["bankroll_usd"], 2500.0)

            for q in ("-1", "0", "-500"):
                r_fl = client.get(f"/api/scanner?bankroll_usd={q}")
                self.assertEqual(r_fl.status_code, 200)
                d_fl = r_fl.json()
                json.dumps(d_fl, allow_nan=False)
                self.assertEqual(d_fl["bankroll_usd"], 100.0)

            r_bad = client.get("/api/scanner?bankroll_usd=invalid")
            self.assertEqual(r_bad.status_code, 422)

            self.assertEqual(_clamp_finite(float("nan"), 2500.0, 100.0), 2500.0)
            self.assertEqual(_clamp_finite(float("inf"), 2500.0, 100.0), 2500.0)
            self.assertEqual(_clamp_finite(float("-inf"), 2500.0, 100.0), 2500.0)
            self.assertEqual(_clamp_finite("invalid", 2500.0, 100.0), 2500.0)
            self.assertEqual(_clamp_finite(-50.0, 2500.0, 100.0), 100.0)
            self.assertEqual(_clamp_finite(None, 2500.0, 100.0), 2500.0)

            ledger.close()

    def test_api_toxicity_endpoint_and_sanitization(self) -> None:
        """Verifies GET /api/toxicity VPIN/slate/dispersion/ZQ payloads, thresholds, and sanitizers."""
        from edge_finder.server import _sanitize_optional_unit, _sanitize_zq_price

        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_toxicity.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            # 1. Default GET /api/toxicity
            r_def = client.get("/api/toxicity")
            self.assertEqual(r_def.status_code, 200)
            d_def = r_def.json()
            json.dumps(d_def, allow_nan=False)
            for key in (
                "vpin_evaluation",
                "slate_completeness",
                "dispersion_snapshot",
                "fomc_zq_snapshot",
                "buckets",
                "params",
            ):
                self.assertIn(key, d_def)

            ve_def = d_def["vpin_evaluation"]
            self.assertEqual(len(d_def["buckets"]), 6)
            self.assertEqual(ve_def["bucket_count"], 6)
            self.assertEqual(ve_def["window_n"], 5)
            self.assertEqual(ve_def["classification_mode"], "bvc")
            self.assertAlmostEqual(ve_def["sigma_dp"], 0.794984, places=6)
            self.assertEqual(ve_def["alert_level"], "WIDEN_SPREADS")
            self.assertFalse(ve_def["should_pull_quotes"])

            sc = d_def["slate_completeness"]
            self.assertEqual(sc["slate_id"], "KXTSA-DEMO-SLATE")
            self.assertTrue(sc["all_synced"])
            self.assertTrue(sc["mutually_exclusive"])
            self.assertEqual(sc["leg_count"], 3)
            self.assertAlmostEqual(sc["sum_yes_asks_cents"], 97.0, places=4)
            self.assertAlmostEqual(sc["sum_yes_bids_cents"], 91.0, places=4)
            self.assertAlmostEqual(sc["best_net_edge_cents"], 1.9011, places=4)
            self.assertTrue(sc["is_arbitrage"])
            self.assertEqual(len(sc["completeness_signals"]), 1)
            self.assertEqual(sc["completeness_signals"][0]["arbitrage_type"], "LONG_ALL_YES")

            ds = d_def["dispersion_snapshot"]
            self.assertAlmostEqual(ds["rho_imp"], 0.43301, places=5)
            self.assertAlmostEqual(ds["corr_risk_premium"], 0.08301, places=5)
            self.assertAlmostEqual(ds["sigma_idio"], 0.324278, places=6)
            self.assertEqual(ds["dispersion_signal"], "SELL_INDEX_CORR_BUY_SINGLE_IDIO")

            zq_def = d_def["fomc_zq_snapshot"]
            self.assertAlmostEqual(zq_def["zq_price"], 95.54, places=4)
            self.assertAlmostEqual(zq_def["effr_end_pct"], 4.4, places=6)
            self.assertAlmostEqual(zq_def["implied_jump_bps"], -10.0, places=4)
            self.assertAlmostEqual(zq_def["prob_move"], -0.4, places=6)
            self.assertEqual(zq_def["move_probabilities_bps"], {"0bps": 0.6, "-25bps": 0.4})
            self.assertAlmostEqual(d_def["params"]["bucket_volume"], 500.0, places=4)
            self.assertAlmostEqual(d_def["params"]["zq_price"], 95.54, places=4)

            # 2. Parameterized GET /api/toxicity?vpin_cdf=0.92&bucket_volume=500.0&zq_price=95.525
            r_par = client.get("/api/toxicity?vpin_cdf=0.92&bucket_volume=500.0&zq_price=95.525")
            self.assertEqual(r_par.status_code, 200)
            d_par = r_par.json()
            json.dumps(d_par, allow_nan=False)
            ve_par = d_par["vpin_evaluation"]
            self.assertAlmostEqual(ve_par["vpin_cdf"], 0.92, places=6)
            self.assertAlmostEqual(ve_par["spread_multiplier"], 2.1, places=6)
            self.assertFalse(ve_par["should_pull_quotes"])
            self.assertEqual(ve_par["alert_level"], "WIDEN_SPREADS")
            zq_par = d_par["fomc_zq_snapshot"]
            self.assertAlmostEqual(zq_par["zq_price"], 95.525, places=4)
            self.assertAlmostEqual(zq_par["effr_end_pct"], 4.4375, places=6)
            self.assertAlmostEqual(zq_par["implied_jump_bps"], -6.25, places=4)
            self.assertEqual(zq_par["move_probabilities_bps"], {"0bps": 0.75, "-25bps": 0.25})
            self.assertEqual(d_par["params"], {"vpin_cdf": 0.92, "bucket_volume": 500.0, "zq_price": 95.525})

            # 3. High-toxicity quote-pull regime (vpin_cdf=0.97)
            r_pull = client.get("/api/toxicity?vpin_cdf=0.97")
            self.assertEqual(r_pull.status_code, 200)
            d_pull = r_pull.json()
            json.dumps(d_pull, allow_nan=False)
            self.assertEqual(d_pull["vpin_evaluation"]["alert_level"], "PULL_QUOTES")
            self.assertTrue(d_pull["vpin_evaluation"]["should_pull_quotes"])
            self.assertAlmostEqual(d_pull["vpin_evaluation"]["spread_multiplier"], 2.35, places=6)

            # 4. Invalid / out-of-range / non-finite query clamping
            r_neg = client.get("/api/toxicity?vpin_cdf=-1&bucket_volume=-5&zq_price=-1")
            self.assertEqual(r_neg.status_code, 200)
            d_neg = r_neg.json()
            json.dumps(d_neg, allow_nan=False)
            self.assertAlmostEqual(d_neg["params"]["vpin_cdf"], 0.0, places=6)
            self.assertAlmostEqual(d_neg["params"]["bucket_volume"], 10.0, places=4)
            self.assertAlmostEqual(d_neg["params"]["zq_price"], 95.54, places=4)
            self.assertAlmostEqual(d_neg["vpin_evaluation"]["spread_multiplier"], 1.0, places=6)

            r_hi = client.get("/api/toxicity?vpin_cdf=100&bucket_volume=0&zq_price=0")
            self.assertEqual(r_hi.status_code, 200)
            d_hi = r_hi.json()
            json.dumps(d_hi, allow_nan=False)
            self.assertAlmostEqual(d_hi["params"]["vpin_cdf"], 1.0, places=6)
            self.assertAlmostEqual(d_hi["params"]["bucket_volume"], 10.0, places=4)
            self.assertAlmostEqual(d_hi["params"]["zq_price"], 95.54, places=4)
            self.assertEqual(d_hi["vpin_evaluation"]["alert_level"], "PULL_QUOTES")
            self.assertTrue(d_hi["vpin_evaluation"]["should_pull_quotes"])

            for qs in (
                "vpin_cdf=nan&bucket_volume=inf&zq_price=105",
                "vpin_cdf=inf&bucket_volume=-inf&zq_price=nan",
            ):
                r_nf = client.get(f"/api/toxicity?{qs}")
                self.assertEqual(r_nf.status_code, 200)
                d_nf = r_nf.json()
                json.dumps(d_nf, allow_nan=False)
                self.assertAlmostEqual(d_nf["params"]["bucket_volume"], 500.0, places=4)
                self.assertAlmostEqual(d_nf["params"]["zq_price"], 95.54, places=4)

            r_zq_max = client.get("/api/toxicity?zq_price=100.0")
            self.assertEqual(r_zq_max.status_code, 200)
            d_zq_max = r_zq_max.json()
            json.dumps(d_zq_max, allow_nan=False)
            self.assertAlmostEqual(d_zq_max["params"]["zq_price"], 100.0, places=4)
            self.assertAlmostEqual(d_zq_max["fomc_zq_snapshot"]["effr_avg_pct"], 0.0, places=6)

            r_bad = client.get("/api/toxicity?zq_price=invalid")
            self.assertEqual(r_bad.status_code, 422)

            # 5. Direct sanitizer helper checks
            self.assertIsNone(_sanitize_optional_unit(None))
            self.assertIsNone(_sanitize_optional_unit(float("nan")))
            self.assertIsNone(_sanitize_optional_unit(float("inf")))
            self.assertIsNone(_sanitize_optional_unit("invalid"))
            self.assertEqual(_sanitize_optional_unit(-0.5), 0.0)
            self.assertEqual(_sanitize_optional_unit(1.5), 1.0)
            self.assertEqual(_sanitize_optional_unit(0.92), 0.92)

            self.assertEqual(_sanitize_zq_price(None), 95.54)
            self.assertEqual(_sanitize_zq_price(float("nan")), 95.54)
            self.assertEqual(_sanitize_zq_price(float("inf")), 95.54)
            self.assertEqual(_sanitize_zq_price(0.0), 95.54)
            self.assertEqual(_sanitize_zq_price(-1.0), 95.54)
            self.assertEqual(_sanitize_zq_price(100.5), 95.54)
            self.assertEqual(_sanitize_zq_price("invalid"), 95.54)
            self.assertEqual(_sanitize_zq_price(100.0), 100.0)
            self.assertEqual(_sanitize_zq_price(95.525), 95.525)

            ledger.close()

    def test_ui_wave2_scanner_vpin_dom_parity_and_single_market_ws(self) -> None:
        """Verifies Wave 2 UI DOM/JS parity anchors, unique IDs, and SingleMarketState WS hydration."""
        import re
        from edge_finder.market_scanner import build_default_scanner_snapshot
        from edge_finder.models import MarketInstrument
        from edge_finder.orderbook import SingleMarketState

        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_wave2_ui.db")
            bus = UnifiedEventBus()
            inst = MarketInstrument(
                market_id="KXTSA-SINGLE-TEST",
                kalshi_ticker="KXTSA-SINGLE-TEST",
                title="TSA > 2.45M",
                category="COUNTERS",
                slate_id="KXTSA-DEMO-SLATE",
            )
            sm = SingleMarketState(inst)
            sm.book.apply_snapshot(
                L2SnapshotEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    yes_bids=((58.0, 120.0),),
                    yes_asks=((61.0, 140.0),),
                    exchange_ts_ms=2000,
                    recv_ns=2_000_000,
                    seq=1,
                )
            )
            bus.register_market(sm)

            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            resp_html = client.get("/")
            self.assertEqual(resp_html.status_code, 200)
            html_text = resp_html.text

            for marker in (
                'id="viz-scanner"',
                'id="scanner-stage"',
                "scoreRuleHazardOffline",
                "evaluateVpinOffline",
                "scanSlateCompletenessOffline",
                "extractCmeZqJumpOffline",
                "evaluateEtfDispersionOffline",
                "buildDefaultScannerOffline",
                "DEFAULT_SCANNER_CATALOG",
                "widenLogitQuotesOffline",
                "state.vizMode === 'L2' || state.vizMode === 'OMS' || state.vizMode === 'TIERS' || state.vizMode === 'SCANNER'",
                "SCANNER: 'viz-scanner'",
                "/api/scanner",
                "/api/toxicity",
                "fetchScannerSnapshot",
                "fetchToxicitySnapshot",
                "escapeHtml",
                "safeCssColor",
            ):
                self.assertIn(marker, html_text)
            self.assertNotIn("Paper Trade (50c)", html_text)

            for ctrl_id in (
                "scanner-bankroll-slider",
                "scanner-family-filter",
                "scanner-action-filter",
                "scanner-table-body",
                "rule-title",
                "rule-hazard-result",
                "vpin-cdf-slider",
                "vpin-bucket-vol",
                "vpin-mode-select",
                "vpin-result-wrap",
                "slate-legs-input",
                "slate-result-wrap",
                "zq-price-input",
                "disp-index-iv",
                "spillover-result-wrap",
            ):
                self.assertIn(f'id="{ctrl_id}"', html_text)

            # Verify zero duplicate static id="..." attributes across ui/index.html
            all_ids = re.findall(r'\bid="([^"]+)"', html_text)
            self.assertGreater(len(all_ids), 50)
            self.assertEqual(len(all_ids), len(set(all_ids)))

            # Cross-check DEFAULT_SCANNER_CATALOG and parity constants against Python snapshot
            py_scan = build_default_scanner_snapshot(2500.0)
            cat_start = html_text.index("const DEFAULT_SCANNER_CATALOG = [")
            cat_end = html_text.index("];", cat_start)
            catalog_js = html_text[cat_start:cat_end]
            for opp in py_scan["opportunities"]:
                self.assertIn(f"'{opp['market_id']}'", catalog_js)

            rule_start = html_text.index("function scoreRuleHazardOffline(opts)")
            rule_end = html_text.index("const DEFAULT_SCANNER_CATALOG", rule_start)
            rule_js = html_text[rule_start:rule_end]
            for weight in ("0.25", "0.20", "0.45", "0.30", "0.18", "0.15", "0.55"):
                self.assertIn(weight, rule_js)

            vpin_start = html_text.index("function evaluateVpinOffline(opts)")
            vpin_end = html_text.index("function scanSlateCompletenessOffline(opts)", vpin_start)
            vpin_js = html_text[vpin_start:vpin_end]
            for thresh in ("0.95", "0.90", "0.70", "3.5"):
                self.assertIn(thresh, vpin_js)

            zq_start = html_text.index("function extractCmeZqJumpOffline(opts)")
            zq_end = html_text.index("function evaluateEtfDispersionOffline(opts)", zq_start)
            self.assertIn("95.54", html_text[zq_start:zq_end])

            # SingleMarketState serialization on /api/state and WS /ws
            resp_state = client.get("/api/state")
            self.assertEqual(resp_state.status_code, 200)
            state_data = resp_state.json()
            json.dumps(state_data, allow_nan=False)
            self.assertEqual(len(state_data["single_markets"]), 1)
            sm0 = state_data["single_markets"][0]
            self.assertEqual(sm0["market_id"], "KXTSA-SINGLE-TEST")
            self.assertEqual(sm0["kalshi_ticker"], "KXTSA-SINGLE-TEST")
            self.assertAlmostEqual(sm0["mid_yes_cents"], 59.5, places=4)
            self.assertAlmostEqual(sm0["spread_cents"], 3.0, places=4)
            self.assertEqual(sm0["yes_bids"], [[58.0, 120.0]])
            self.assertEqual(sm0["yes_asks"], [[61.0, 140.0]])

            with client.websocket_connect("/ws") as ws:
                ws_snap = ws.receive_json()
                json.dumps(ws_snap, allow_nan=False)
                self.assertEqual(ws_snap["type"], "STATE_SNAPSHOT")
                self.assertEqual(len(ws_snap["single_markets"]), 1)
                self.assertEqual(ws_snap["single_markets"][0]["market_id"], "KXTSA-SINGLE-TEST")
                self.assertAlmostEqual(ws_snap["single_markets"][0]["mid_yes_cents"], 59.5, places=4)

            ledger.close()

    def test_cli_scan_toxicity_subcommands_and_package_exports(self) -> None:
        """Verifies `run_cockpit.py` scan/toxicity CLI subcommands and `edge_finder.__all__` exports."""
        from contextlib import redirect_stdout
        import io
        import sys
        from unittest.mock import AsyncMock, patch

        import edge_finder
        from edge_finder.market_scanner import MarketAutoDiscoveryScanner, build_default_scanner_snapshot
        import run_cockpit

        # 1. `scan --bankroll-usd 2500 --json`
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "scan", "--bankroll-usd", "2500", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        scan_2500 = json.loads(buf.getvalue())
        json.dumps(scan_2500, allow_nan=False)
        self.assertEqual(scan_2500["bankroll_usd"], 2500.0)
        self.assertEqual(scan_2500["summary"]["total_markets"], 12)
        self.assertEqual(
            set(scan_2500["summary"]["by_strategy_family"].keys()),
            {
                "KALSHI_NICHE_MAKER",
                "CRYPTO_15M_MAKER_TWAP",
                "PARLAY_COMBO_NEGRISK",
                "CROSS_VENUE_ARB",
            },
        )
        self.assertEqual(
            scan_2500["summary"]["by_recommended_action"],
            {"ALLOW": 9, "CAUTION_WIDEN": 1, "REJECT_TRAP": 2},
        )

        # 2. `scan --bankroll 15000 --json` (--bankroll alias)
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "scan", "--bankroll", "15000", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        scan_15k = json.loads(buf.getvalue())
        json.dumps(scan_15k, allow_nan=False)
        self.assertEqual(scan_15k["bankroll_usd"], 15000.0)

        # 3. `scan --live --limit 5 --json` (mocked AsyncMock, zero network)
        mock_live = AsyncMock(return_value=build_default_scanner_snapshot(2500.0))
        buf = io.StringIO()
        with patch.object(MarketAutoDiscoveryScanner, "fetch_and_scan_live", new=mock_live):
            with patch.object(sys, "argv", ["run_cockpit.py", "scan", "--live", "--limit", "5", "--json"]):
                with redirect_stdout(buf):
                    run_cockpit.main()
        mock_live.assert_awaited_once_with(bankroll_usd=2500.0, limit=5)
        scan_live = json.loads(buf.getvalue())
        json.dumps(scan_live, allow_nan=False)
        self.assertEqual(scan_live["summary"]["total_markets"], 12)

        # 4. `scan` human-readable mode
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "scan"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        scan_txt = buf.getvalue()
        self.assertIn("WAVE 2 // MARKET AUTO-DISCOVERY & RULE-TRAP SCANNER", scan_txt)
        self.assertIn("ALLOW=9", scan_txt)

        # 5. `toxicity --vpin-cdf 0.92 --bucket-volume 500 --zq-price 95.525 --json`
        buf = io.StringIO()
        with patch.object(
            sys,
            "argv",
            [
                "run_cockpit.py",
                "toxicity",
                "--vpin-cdf",
                "0.92",
                "--bucket-volume",
                "500",
                "--zq-price",
                "95.525",
                "--json",
            ],
        ):
            with redirect_stdout(buf):
                run_cockpit.main()
        tox_json = json.loads(buf.getvalue())
        json.dumps(tox_json, allow_nan=False)
        self.assertAlmostEqual(tox_json["vpin_evaluation"]["spread_multiplier"], 2.1, places=6)
        self.assertAlmostEqual(tox_json["fomc_zq_snapshot"]["implied_jump_bps"], -6.25, places=4)

        # 6. `toxicity` human-readable mode
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "toxicity"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        tox_txt = buf.getvalue()
        self.assertIn("WAVE 2 // VPIN TOXICITY, SLATE COMPLETENESS & SPILLOVER", tox_txt)
        self.assertIn("[CME ZQ FOMC Jump", tox_txt)

        # 7. `edge_finder.__init__.__all__` completeness: 36 Wave 2 + 21 Wave 3 + 15 v3.1 + 13 P1-14..17 + 11 P1-18..24 + 8 FastCore exports
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)
        for name in edge_finder.__all__:
            self.assertTrue(hasattr(edge_finder, name), f"Missing package export: {name}")

        wave2_exports = (
            "AVIATION_WEATHER_METAR_URL",
            "BINANCE_PERP_WS_URL",
            "ButterflyViolationSignal",
            "COINBASE_WS_URL",
            "KALSHI_DEMO_WS_URL",
            "KALSHI_PROD_WS_URL",
            "KALSHI_REST_V2_EVENTS_URL",
            "KALSHI_REST_V2_MARKETS_URL",
            "KALSHI_WS_SIGN_PATH",
            "LiveIngestorSupervisor",
            "LiveOraclePoller",
            "MarketAutoDiscoveryScanner",
            "MetarAsosDecoder",
            "MultiStrikeCompletenessScanner",
            "POLY_GAMMA_EVENTS_URL",
            "POLY_GAMMA_MARKETS_URL",
            "POLY_GLOBAL_WS_URL",
            "POLY_US_WS_URL",
            "RuleHazardBreakdown",
            "RuleTrapAuditor",
            "ScannedMarketOpportunity",
            "SlateCompletenessSignal",
            "SpilloverDispersionAndFomcEngine",
            "StrategyFamily",
            "SyntheticBrtiAggregator",
            "TranscriptAndNcaabNormalizer",
            "VpinBucket",
            "VpinEvaluation",
            "VpinToxicityEngine",
            "build_default_scanner_snapshot",
            "build_default_toxicity_snapshot",
            "build_telemetry_event",
            "clamp_zero_lookahead",
            "parse_kalshi_ws_frame",
            "parse_polymarket_ws_frame",
            "sanitize_json_payload",
        )
        self.assertEqual(len(wave2_exports), 36)
        for name in wave2_exports:
            self.assertIn(name, edge_finder.__all__)

        wave3_exports = (
            "AutonomousShadowDesk",
            "PromotionGateCheck",
            "PromotionReadinessCard",
            "ShadowSessionConfig",
            "ShadowSessionReport",
            "build_default_shadow_snapshot",
            "CompoundingConfig",
            "CompoundingSimulationResult",
            "FailureModeComparison",
            "HorizonTrajectoryStats",
            "MilestoneHitStats",
            "ShortHorizonCompoundingOptimizer",
            "build_default_compounding_snapshot",
            "EquitiesAnd0dteSpilloverEngine",
            "EtfSpilloverImpact",
            "KxinxSpxwWedgeSignal",
            "MICRO_FUTURES_SPECS",
            "MicroFuturesOrbSignal",
            "MicroFuturesSpec",
            "OvernightIntradaySignal",
            "build_default_equities_snapshot",
        )
        self.assertEqual(len(wave3_exports), 21)
        for name in wave3_exports:
            self.assertIn(name, edge_finder.__all__)
            self.assertTrue(hasattr(edge_finder, name), f"Missing Wave 3 export: {name}")

        v31_exports = (
            "AlertSeverity",
            "CloudDaemonConfig",
            "CloudDaemonMode",
            "CloudTraderDaemon",
            "CompleteSetQuotePlan",
            "DiscordAlertNotifier",
            "DiscordAlertResult",
            "LipBookEvaluation",
            "LipOptimalPlacementEngine",
            "LipProgramParams",
            "LipQueueShieldedMakerStrategy",
            "MakerRebateRegime",
            "MarketMakerApplicationScorecard",
            "build_default_cloud_status_snapshot",
            "build_default_lip_maker_snapshot",
        )
        self.assertEqual(len(v31_exports), 15)
        for name in v31_exports:
            self.assertIn(name, edge_finder.__all__)
            self.assertTrue(hasattr(edge_finder, name), f"Missing v3.1 export: {name}")

    def test_api_wave3_shadow_compound_equities_endpoints(self) -> None:
        """Verifies GET /api/shadow, /api/compound, /api/equities payloads, clamping, and 422s."""
        from edge_finder.server import _clamp_range

        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_wave3_api.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            # 1. GET /api/shadow (default, scaled, NaN/Inf/negative clamping, and 422)
            for url, expected_bankroll in (
                ("/api/shadow", 10_000.0),
                ("/api/shadow?bankroll_usd=100", 100.0),
                ("/api/shadow?bankroll_usd=nan", 10_000.0),
                ("/api/shadow?bankroll_usd=inf", 10_000.0),
                ("/api/shadow?bankroll_usd=-inf", 10_000.0),
                ("/api/shadow?bankroll_usd=-500", 100.0),
            ):
                r_sh = client.get(url)
                self.assertEqual(r_sh.status_code, 200)
                d_sh = r_sh.json()
                json.dumps(d_sh, allow_nan=False)
                self.assertEqual(d_sh["bankroll_usd"], expected_bankroll)
                rep = d_sh["report"]
                self.assertTrue(rep["readiness"]["ready_for_canary"])
                self.assertTrue(rep["double_entry_ok"])
                self.assertEqual(rep["events_processed"], 66)
                self.assertEqual(rep["sequence_gaps"], 0)
                self.assertEqual(rep["lookahead_violations"], 0)
                self.assertEqual(rep["orders_submitted"], 11)
                self.assertEqual(rep["fills_count"], 6)
                self.assertGreaterEqual(rep["vpin_pulls"], 1)
                self.assertGreater(rep["net_pnl_usd"], 0.0)
                self.assertGreater(rep["markout_10s_avg_bps"], 0.0)
                self.assertGreater(rep["markout_5m_avg_bps"], 0.0)
                self.assertEqual(rep["completeness_signals_count"], 2)
                self.assertEqual(d_sh["pod_activity"]["pod1_cluster_quotes_sent"], 1)
                checks_sh = {c["name"]: c for c in rep["readiness"]["checks"]}
                self.assertIn("saves=2", checks_sh["vpin_toxic_flow_guard"]["observed"])

            self.assertEqual(client.get("/api/shadow?bankroll_usd=invalid").status_code, 422)

            # 2. GET /api/compound (default, explicit, PDT toggle, clamping, _clamp_range, and 422)
            for url in (
                "/api/compound",
                "/api/compound?bankroll_usd=2500&max_dd=0.20&kappa=0.25&enforce_pdt=true",
            ):
                r_cp = client.get(url)
                self.assertEqual(r_cp.status_code, 200)
                d_cp = r_cp.json()
                json.dumps(d_cp, allow_nan=False)
                self.assertEqual(d_cp["params"]["starting_bankroll_usd"], 2_500.0)
                self.assertAlmostEqual(d_cp["params"]["max_allowed_dd"], 0.20, places=6)
                self.assertAlmostEqual(d_cp["params"]["kappa"], 0.25, places=6)
                self.assertTrue(d_cp["params"]["enforce_pdt_gate"])
                self.assertFalse(d_cp["pdt_unlocked_at_start"])
                self.assertTrue(d_cp["tier_engine_parity"]["exact_zero_bps_parity"])
                self.assertEqual(len(d_cp["horizons"]), 4)
                self.assertEqual(len(d_cp["milestones"]), 3)
                self.assertEqual(len(d_cp["failure_modes"]), 4)
                self.assertEqual(len(d_cp["bankroll_grid"]), 5)

            r_cp_2500_nopdt = client.get("/api/compound?bankroll_usd=2500&enforce_pdt=false")
            self.assertEqual(r_cp_2500_nopdt.status_code, 200)
            d_cp_2500_nopdt = r_cp_2500_nopdt.json()
            json.dumps(d_cp_2500_nopdt, allow_nan=False)
            self.assertTrue(d_cp_2500_nopdt["pdt_unlocked_at_start"])
            self.assertFalse(d_cp_2500_nopdt["params"]["enforce_pdt_gate"])

            r_cp_25k = client.get("/api/compound?bankroll_usd=25000&enforce_pdt=false")
            self.assertEqual(r_cp_25k.status_code, 200)
            d_cp_25k = r_cp_25k.json()
            json.dumps(d_cp_25k, allow_nan=False)
            self.assertEqual(d_cp_25k["params"]["starting_bankroll_usd"], 25_000.0)
            self.assertTrue(d_cp_25k["pdt_unlocked_at_start"])
            self.assertTrue(d_cp_25k["tier_engine_parity"]["exact_zero_bps_parity"])

            r_cp_25k_pdt = client.get("/api/compound?bankroll_usd=25000&enforce_pdt=true")
            self.assertEqual(r_cp_25k_pdt.status_code, 200)
            self.assertTrue(r_cp_25k_pdt.json()["pdt_unlocked_at_start"])

            r_cp_nf = client.get("/api/compound?bankroll_usd=nan&max_dd=inf&kappa=-2.0")
            self.assertEqual(r_cp_nf.status_code, 200)
            d_cp_nf = r_cp_nf.json()
            json.dumps(d_cp_nf, allow_nan=False)
            self.assertEqual(d_cp_nf["params"]["starting_bankroll_usd"], 2_500.0)
            self.assertAlmostEqual(d_cp_nf["params"]["max_allowed_dd"], 0.20, places=6)
            self.assertAlmostEqual(d_cp_nf["params"]["kappa"], 0.0, places=6)
            self.assertTrue(d_cp_nf["tier_engine_parity"]["exact_zero_bps_parity"])

            r_cp_hi = client.get("/api/compound?max_dd=5.0&kappa=10.0")
            self.assertEqual(r_cp_hi.status_code, 200)
            d_cp_hi = r_cp_hi.json()
            json.dumps(d_cp_hi, allow_nan=False)
            self.assertAlmostEqual(d_cp_hi["params"]["max_allowed_dd"], 0.99, places=6)
            self.assertAlmostEqual(d_cp_hi["params"]["kappa"], 2.0, places=6)

            self.assertEqual(_clamp_range(None, 0.20, 0.0, 0.99), 0.20)
            self.assertEqual(_clamp_range(True, 0.20, 0.0, 0.99), 0.20)
            self.assertEqual(_clamp_range(False, 0.25, 0.0, 2.0), 0.25)
            self.assertEqual(_clamp_range(float("nan"), 0.20, 0.0, 0.99), 0.20)
            self.assertEqual(_clamp_range(float("inf"), 0.20, 0.0, 0.99), 0.20)
            self.assertEqual(_clamp_range(float("-inf"), 0.20, 0.0, 0.99), 0.20)
            self.assertEqual(_clamp_range("invalid", 0.20, 0.0, 0.99), 0.20)
            self.assertEqual(_clamp_range(-1.0, 0.20, 0.0, 0.99), 0.0)
            self.assertEqual(_clamp_range(5.0, 0.20, 0.0, 0.99), 0.99)
            self.assertEqual(_clamp_range(0.15, 0.20, 0.0, 0.99), 0.15)

            for bad_qs in ("bankroll_usd=invalid", "max_dd=invalid", "kappa=invalid"):
                self.assertEqual(client.get(f"/api/compound?{bad_qs}").status_code, 422)

            # 3. GET /api/equities (default, PDT flip at 30k, clamping, and 422)
            for url, expected_eq, expected_pdt, expected_margin in (
                ("/api/equities", 15_000.0, False, True),
                ("/api/equities?equity_usd=15000", 15_000.0, False, True),
                ("/api/equities?equity_usd=30000", 30_000.0, True, True),
                ("/api/equities?equity_usd=nan", 15_000.0, False, True),
                ("/api/equities?equity_usd=inf", 15_000.0, False, True),
                ("/api/equities?equity_usd=-1000", 100.0, False, False),
            ):
                r_eq = client.get(url)
                self.assertEqual(r_eq.status_code, 200)
                d_eq = r_eq.json()
                json.dumps(d_eq, allow_nan=False)
                self.assertEqual(d_eq["starting_equity_usd"], expected_eq)
                self.assertEqual(d_eq["pdt_eligible"], expected_pdt)
                self.assertEqual(d_eq["futures_margin_eligible"], expected_margin)
                self.assertEqual(d_eq["kxinx_spxw_wedge"]["gex_regime"], "POSITIVE_GEX_PIN")
                self.assertEqual(
                    d_eq["kxinx_spxw_negative_gex_scenario"]["gex_regime"],
                    "NEGATIVE_GEX_CASCADE",
                )
                self.assertEqual(len(d_eq["micro_futures_suite"]), 3)
                self.assertEqual(len(d_eq["etf_macro_spillover"]), 4)

            self.assertEqual(client.get("/api/equities?equity_usd=invalid").status_code, 422)

            ledger.close()

    def test_ui_wave3_dom_js_parity_and_unique_ids(self) -> None:
        """Verifies Wave 3 UI DOM/JS parity markers, unique static IDs, and JS constant alignment."""
        import re
        from edge_finder.equities_spillover import MICRO_FUTURES_SPECS

        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_wave3_ui.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            resp_html = client.get("/")
            self.assertEqual(resp_html.status_code, 200)
            html_text = resp_html.text

            for marker in (
                'id="viz-wave3"',
                'id="wave3-stage"',
                "WAVE3: 'viz-wave3'",
                "state.vizMode === 'WAVE3'",
                "state.vizMode === 'L2' || state.vizMode === 'OMS' || state.vizMode === 'TIERS' || state.vizMode === 'SCANNER' || state.vizMode === 'WAVE3'",
                "function grossmanZhouFractionOffline(",
                "function macleanFirstPassageProbOffline(",
                "function waterfallAllocateOffline(",
                "function simulateCompoundingOffline(",
                "function evaluateKxinxSpxwWedgeOffline(",
                "function decomposeOvernightIntradayOffline(",
                "function evaluateMicroOrbOffline(",
                "function mapKalshiMacroToEtfBetasOffline(",
                "function buildDefaultEquitiesOffline(",
                "function buildDefaultShadowOffline(",
                "function kalshiTakerFeePerContractCents(",
                "/api/shadow",
                "/api/compound",
                "/api/equities",
                "fetchShadowSnapshot",
                "fetchCompoundSnapshot",
                "fetchEquitiesSnapshot",
                "escapeHtml",
                "safeCssColor",
            ):
                self.assertIn(marker, html_text)
            self.assertNotIn("Paper Trade (50c)", html_text)

            for ctrl_id in (
                "w3-subtabs",
                "btn-w3-refresh",
                "w3-origin-badge",
                "w3-compounding-panel",
                "comp-bankroll-lbl",
                "comp-bankroll-slider",
                "comp-kappa-lbl",
                "comp-kappa-slider",
                "comp-mdd-lbl",
                "comp-mdd-slider",
                "comp-dd-lbl",
                "comp-dd-slider",
                "comp-pdt-toggle",
                "comp-kpi-strip",
                "comp-waterfall-body",
                "comp-horizons-body",
                "comp-milestones-body",
                "comp-failure-body",
                "w3-shadow-panel",
                "btn-shadow-run",
                "shadow-readiness-strip",
                "shadow-metrics-grid",
                "shadow-pods-body",
                "w3-equities-panel",
                "eq-equity-lbl",
                "eq-equity-slider",
                "eq-wedge-card",
                "eq-spx-spot",
                "eq-spx-strike",
                "eq-spx-call-lo",
                "eq-spx-call-hi",
                "eq-kxinx-bid",
                "eq-kxinx-ask",
                "eq-dealer-gex",
                "eq-iv-skew",
                "eq-wedge-result",
                "eq-orb-card",
                "eq-orb-symbol",
                "eq-orb-price",
                "eq-orb-rvol",
                "eq-orb-high",
                "eq-orb-low",
                "eq-orb-atr",
                "eq-orb-result",
                "eq-overnight-result",
            ):
                self.assertIn(f'id="{ctrl_id}"', html_text)

            # Verify zero duplicate static id="..." attributes across entire ui/index.html
            all_ids = re.findall(r'\bid="([^"]+)"', html_text)
            self.assertGreater(len(all_ids), 90)
            self.assertEqual(len(all_ids), len(set(all_ids)))

            # Verify Wave 3 JS constant parity against Python models
            gz_start = html_text.index("function grossmanZhouFractionOffline(")
            gz_end = html_text.index("function macleanFirstPassageProbOffline(", gz_start)
            gz_js = html_text[gz_start:gz_end]
            self.assertIn("0.25", gz_js)
            self.assertIn("0.20", gz_js)

            tpl_start = html_text.index("const _TIER_STRATEGY_TEMPLATES = [")
            tpl_end = html_text.index("function evaluateTierOffline(", tpl_start)
            tpl_js = html_text[tpl_start:tpl_end]
            self.assertIn("28000", tpl_js)
            self.assertIn("5000", tpl_js)

            w3_const_start = html_text.index("const _W3_DEPLOYABLE_FRAC = 0.65;")
            w3_const_end = html_text.index("function _sanitizeCompCfgOffline(", w3_const_start)
            self.assertIn("5000", html_text[w3_const_start:w3_const_end])

            specs_start = html_text.index("const MICRO_FUTURES_SPECS = {")
            specs_end = html_text.index("};", specs_start)
            specs_js = html_text[specs_start:specs_end]
            parsed_specs = {
                m.group(1): tuple(float(m.group(i)) for i in range(2, 6))
                for m in re.finditer(
                    r"(\w+):\s*\{[^}]*multiplier_usd:\s*([0-9.]+),\s*tick_size:\s*([0-9.]+),\s*"
                    r"tick_value_usd:\s*([0-9.]+),\s*default_fee_per_side_usd:\s*([0-9.]+)",
                    specs_js,
                )
            }
            self.assertEqual(set(parsed_specs.keys()), set(MICRO_FUTURES_SPECS.keys()))
            for sym, spec in MICRO_FUTURES_SPECS.items():
                mult, tick_sz, tick_val, fee_side = parsed_specs[sym]
                self.assertAlmostEqual(mult, spec.multiplier_usd, places=6)
                self.assertAlmostEqual(tick_sz, spec.tick_size, places=6)
                self.assertAlmostEqual(tick_val, spec.tick_value_usd, places=6)
                self.assertAlmostEqual(fee_side, spec.default_fee_per_side_usd, places=6)

            taker_start = html_text.index("function kalshiTakerFeePerContractCents(")
            taker_end = html_text.index("function _w3CleanZero(", taker_start)
            self.assertIn("0.07", html_text[taker_start:taker_end])

            maker_start = html_text.index("function kalshiMakerFeePerContractCents(")
            maker_end = html_text.index("function buildDefaultScannerOffline(", maker_start)
            self.assertIn("0.0175", html_text[maker_start:maker_end])

            wedge_start = html_text.index("function evaluateKxinxSpxwWedgeOffline(")
            wedge_end = html_text.index("function decomposeOvernightIntradayOffline(", wedge_start)
            self.assertIn("(cLo - cHi) / (2.0 * dkVal)", html_text[wedge_start:wedge_end])

            shadow_start = html_text.index("function buildDefaultShadowOffline(")
            shadow_end = html_text.index("function _resolveCompoundingData(", shadow_start)
            shadow_js = html_text[shadow_start:shadow_end]
            for tok in (
                "events_processed: 66",
                "ordersSubmitted = 11",
                "m10Bps = 100.0",
                "m5mBps = 1300.0",
                "vpinSaves = vpinEval.should_pull_quotes ? 2 : 0",
                "pod1_cluster_quotes_sent: 1",
                "pod2_maker_quotes_posted: 3",
                "pod2_maker_amends_sent: 7",
                "pod3_silence_decay_quotes: 2",
                "vpin_widen_adjustments: 1",
                "bid: 61.0, ask: 64.0",
            ):
                self.assertIn(tok, shadow_js)

            ledger.close()

    def test_cli_wave3_shadow_compound_equities_subcommands(self) -> None:
        """Verifies `run_cockpit.py` shadow, compound, and equities CLI subcommands."""
        from contextlib import redirect_stdout
        import io
        import sys
        from unittest.mock import patch

        import run_cockpit

        # 1. `shadow --json`
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "shadow", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        sh_json = json.loads(buf.getvalue())
        json.dumps(sh_json, allow_nan=False)
        self.assertEqual(sh_json["bankroll_usd"], 10_000.0)
        self.assertTrue(sh_json["report"]["readiness"]["ready_for_canary"])
        self.assertTrue(sh_json["report"]["double_entry_ok"])
        self.assertEqual(sh_json["report"]["events_processed"], 66)
        self.assertEqual(sh_json["report"]["orders_submitted"], 11)
        self.assertEqual(sh_json["report"]["fills_count"], 6)
        self.assertEqual(sh_json["report"]["sequence_gaps"], 0)
        self.assertEqual(sh_json["report"]["lookahead_violations"], 0)
        self.assertGreaterEqual(sh_json["report"]["vpin_pulls"], 1)
        self.assertGreater(sh_json["report"]["markout_10s_avg_bps"], 0.0)
        self.assertEqual(sh_json["report"]["completeness_signals_count"], 2)
        self.assertEqual(sh_json["pod_activity"]["pod1_cluster_quotes_sent"], 1)

        # 2. `shadow` human-readable mode
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "shadow"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        sh_txt = buf.getvalue()
        self.assertIn("WAVE 3 // AUTONOMOUS SHADOW DESK", sh_txt)
        self.assertIn("Canary Readiness: READY=True", sh_txt)
        self.assertIn("DoubleEntry=True", sh_txt)

        # 3. `compound --bankroll-usd 2500 --max-dd 0.20 --kappa 0.25 --json`
        buf = io.StringIO()
        with patch.object(
            sys,
            "argv",
            [
                "run_cockpit.py",
                "compound",
                "--bankroll-usd",
                "2500",
                "--max-dd",
                "0.20",
                "--kappa",
                "0.25",
                "--json",
            ],
        ):
            with redirect_stdout(buf):
                run_cockpit.main()
        cp_json = json.loads(buf.getvalue())
        json.dumps(cp_json, allow_nan=False)
        self.assertEqual(cp_json["params"]["starting_bankroll_usd"], 2_500.0)
        self.assertAlmostEqual(cp_json["params"]["max_allowed_dd"], 0.20, places=6)
        self.assertAlmostEqual(cp_json["params"]["kappa"], 0.25, places=6)
        self.assertTrue(cp_json["params"]["enforce_pdt_gate"])
        self.assertFalse(cp_json["pdt_unlocked_at_start"])
        self.assertTrue(cp_json["tier_engine_parity"]["exact_zero_bps_parity"])
        self.assertEqual(len(cp_json["horizons"]), 4)
        self.assertEqual(len(cp_json["milestones"]), 3)
        self.assertEqual(len(cp_json["failure_modes"]), 4)
        self.assertEqual(len(cp_json["bankroll_grid"]), 5)

        # 4. `compound --no-pdt` human-readable mode
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "compound", "--no-pdt"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        cp_txt = buf.getvalue()
        self.assertIn("WAVE 3 // SHORT-HORIZON COMPOUNDING OPTIMIZER", cp_txt)
        self.assertIn("PDTGate=False", cp_txt)
        self.assertIn("PDT_Unlocked=True", cp_txt)
        self.assertIn("TierParity=True", cp_txt)

        # 5. `equities --equity-usd 15000 --json`
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "equities", "--equity-usd", "15000", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        eq_json = json.loads(buf.getvalue())
        json.dumps(eq_json, allow_nan=False)
        self.assertEqual(eq_json["starting_equity_usd"], 15_000.0)
        self.assertFalse(eq_json["pdt_eligible"])
        self.assertTrue(eq_json["futures_margin_eligible"])
        self.assertEqual(eq_json["kxinx_spxw_wedge"]["gex_regime"], "POSITIVE_GEX_PIN")
        self.assertEqual(
            eq_json["kxinx_spxw_negative_gex_scenario"]["gex_regime"],
            "NEGATIVE_GEX_CASCADE",
        )
        self.assertEqual(len(eq_json["micro_futures_suite"]), 3)
        self.assertEqual(len(eq_json["etf_macro_spillover"]), 4)

        # 6. `equities` human-readable mode
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "equities"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        eq_txt = buf.getvalue()
        self.assertIn("WAVE 3 // EQUITIES, 0DTE GAMMA & MICRO-FUTURES SPILLOVER", eq_txt)
        self.assertIn("POSITIVE_GEX_PIN", eq_txt)
        self.assertIn("NEGATIVE_GEX_CASCADE", eq_txt)
        self.assertIn("Micro ORB MES", eq_txt)
        self.assertIn("ETF Beta TLT", eq_txt)

        # 7. `lip-backtest --json` & human-readable mode
        buf = io.StringIO()
        with patch.object(
            sys,
            "argv",
            [
                "run_cockpit.py",
                "lip-backtest",
                "--bankroll-usd",
                "10000",
                "--target-size",
                "1000",
                "--daily-pool-usd",
                "180",
                "--regime",
                "KALSHI_CLIFF_COMBO_LEG",
                "--json",
            ],
        ):
            with redirect_stdout(buf):
                run_cockpit.main()
        lip_json = json.loads(buf.getvalue())
        json.dumps(lip_json, allow_nan=False)
        self.assertEqual(lip_json["lip_evaluation"]["ref_yes_bid_cents"], 48.0)
        self.assertEqual(lip_json["lip_evaluation"]["ref_no_bid_cents"], 47.0)
        self.assertEqual(lip_json["lip_evaluation"]["queue_shield_contracts_yes_bid"], 130.0)
        self.assertTrue(lip_json["backtest_summary"]["double_entry_balanced"])
        self.assertTrue(lip_json["dmm_scorecard"]["dmm_application_ready"])

        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "lip-backtest"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        lip_txt = buf.getvalue()
        self.assertIn("KALSHI LIP 1/5TH QUEUE-SHIELD & REBATE MAKER", lip_txt)
        self.assertIn("DMM_Ready=True", lip_txt)

        # 8. `cloud-daemon --check --json` & human-readable mode
        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "cloud-daemon", "--check", "--json"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        cld_json = json.loads(buf.getvalue())
        json.dumps(cld_json, allow_nan=False)
        self.assertTrue(cld_json["healthy"])
        self.assertEqual(cld_json["cloud_region"], "us-east-1")
        self.assertEqual(cld_json["mode"], "SHADOW_PAPER")

        buf = io.StringIO()
        with patch.object(sys, "argv", ["run_cockpit.py", "cloud-daemon", "--check"]):
            with redirect_stdout(buf):
                run_cockpit.main()
        cld_txt = buf.getvalue()
        self.assertIn("24/7 HYBRID CLOUD DAEMON SELF-CHECK", cld_txt)
        self.assertIn("ssh -N -L 8000:127.0.0.1:8000", cld_txt)

    def test_api_and_ui_v31_lip_cloud_discord_endpoints(self) -> None:
        """Verifies v3.1 GET /api/lip-maker, /api/cloud-status, POST /api/discord-test, and UI IDs."""
        repo_root = Path(__file__).resolve().parent.parent
        ui_path = repo_root / "ui" / "index.html"

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "test_v31_api.db")
            bus = UnifiedEventBus()
            app = create_cockpit_app(bus, ledger, ui_path)
            client = TestClient(app)

            r_lip = client.get("/api/lip-maker")
            self.assertEqual(r_lip.status_code, 200)
            d_lip = r_lip.json()
            json.dumps(d_lip, allow_nan=False)
            self.assertEqual(d_lip["lip_evaluation"]["ref_yes_bid_cents"], 48.0)
            self.assertEqual(d_lip["lip_evaluation"]["ref_no_bid_cents"], 47.0)
            self.assertTrue(d_lip["dmm_scorecard"]["dmm_application_ready"])

            r_lip_poly = client.get(
                "/api/lip-maker?bankroll_usd=5000&target_size=1500&daily_pool_usd=240&regime=POLYMARKET_TAKER_REBATE_POOL"
            )
            self.assertEqual(r_lip_poly.status_code, 200)
            d_lip_poly = r_lip_poly.json()
            json.dumps(d_lip_poly, allow_nan=False)
            self.assertEqual(d_lip_poly["regime"], "POLYMARKET_TAKER_REBATE_POOL")
            self.assertEqual(d_lip_poly["quote_plan"]["maker_fee_roundtrip_cents"], 0.0)
            self.assertGreater(d_lip_poly["quote_plan"]["taker_fee_rebate_roundtrip_cents"], 0.0)

            r_cld = client.get("/api/cloud-status")
            self.assertEqual(r_cld.status_code, 200)
            d_cld = r_cld.json()
            json.dumps(d_cld, allow_nan=False)
            self.assertTrue(d_cld["healthy"])
            self.assertEqual(d_cld["cloud_region"], "us-east-1")
            self.assertIn("ssh -N -L 8000:127.0.0.1:8000", d_cld["ssh_cockpit_tunnel_cmd"])

            r_disc = client.post("/api/discord-test")
            self.assertEqual(r_disc.status_code, 200)
            d_disc = r_disc.json()
            json.dumps(d_disc, allow_nan=False)
            self.assertTrue(d_disc["delivered"])
            self.assertFalse(d_disc["throttled"])

            html_text = client.get("/").text
            for v31_id in (
                "w3-lip-cloud-panel",
                "lip-target-lbl",
                "lip-target-slider",
                "lip-pool-lbl",
                "lip-pool-slider",
                "lip-regime-select",
                "btn-discord-ping",
                "lip-quote-result",
                "lip-dmm-result",
                "cloud-status-result",
            ):
                self.assertIn(f'id="{v31_id}"', html_text)
            for v31_tok in (
                "function evaluateLipShieldOffline(",
                "function fetchLipAndCloudSnapshots(",
                "function renderWave3LipAndCloud(",
                "/api/lip-maker",
                "/api/cloud-status",
                "/api/discord-test",
            ):
                self.assertIn(v31_tok, html_text)

            ledger.close()


if __name__ == "__main__":
    unittest.main()
