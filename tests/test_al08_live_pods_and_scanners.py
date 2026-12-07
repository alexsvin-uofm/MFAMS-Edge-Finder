from __future__ import annotations

import json
from pathlib import Path
import unittest

import httpx

import edge_finder
from edge_finder.al08_pods import (
    Al08PodSuite,
    SNew1CollateralReturnPod,
    SNew2SubpennyTailPod,
    SNew3NonSportsMveRfqPod,
    SNew6RangeParityPod,
    build_al08_live_scanner_snapshot,
    run_al08_replay_session,
)
from edge_finder.bus import UnifiedEventBus
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.market_scanner import (
    KALSHI_REST_V2_MULTIVARIATE_EVENTS_URL,
    MarketAutoDiscoveryScanner,
    ScannedMarketOpportunity,
    build_default_scanner_snapshot,
    parse_kalshi_multivariate_events_payload,
)
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TelemetryEvent,
    Venue,
)
from edge_finder.orderbook import EventSlateState, SingleMarketState
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.storage import LedgerStore, PortfolioLedger


class TestAl08LivePodsAndScanners(unittest.IsolatedAsyncioTestCase):
    def test_market_instrument_and_scanner_opportunity_backward_compat(self) -> None:
        # Positional construction with original fields must remain 100% compatible
        inst_pos = MarketInstrument("M1", "KXM1", "Title", "MACRO")
        self.assertEqual(inst_pos.strike_type, "")
        self.assertAlmostEqual(inst_pos.tick_size_cents, 1.0)
        self.assertEqual(inst_pos.event_ticker, "")
        self.assertEqual(inst_pos.series_ticker, "")

        # Keyword construction with new AL-08 fields
        inst_kw = MarketInstrument(
            market_id="M2",
            kalshi_ticker="KXBTC-26NOV29-B95T96",
            title="BTC Range",
            category="CRYPTO",
            strike_floor=95000.0,
            strike_cap=96000.0,
            strike_type="between",
            tick_size_cents=0.1,
            event_ticker="KXBTC-26NOV29",
            series_ticker="KXBTC",
        )
        self.assertEqual(inst_kw.strike_type, "between")
        self.assertAlmostEqual(inst_kw.tick_size_cents, 0.1)

        snap = build_default_scanner_snapshot(2500.0)
        self.assertEqual(snap["summary"]["total_markets"], 12)
        self.assertEqual(
            snap["summary"]["by_strategy_family"],
            {
                "KALSHI_NICHE_MAKER": 6,
                "CRYPTO_15M_MAKER_TWAP": 2,
                "PARLAY_COMBO_NEGRISK": 2,
                "CROSS_VENUE_ARB": 2,
            },
        )
        self.assertEqual(
            snap["summary"]["by_recommended_action"],
            {"ALLOW": 9, "CAUTION_WIDEN": 1, "REJECT_TRAP": 2},
        )
        self.assertEqual(len(edge_finder.__all__), 227)

    def test_parse_tapered_decicent_and_multivariate_events(self) -> None:
        scanner = MarketAutoDiscoveryScanner()
        events = {
            "events": [
                {
                    "event_ticker": "KXBTC-26NOV29",
                    "series_ticker": "KXBTC",
                    "mutually_exclusive": True,
                    "strike_date": "2026-11-29T22:00:00Z",
                }
            ]
        }
        markets = {
            "markets": [
                {
                    "ticker": "KXBTC-26NOV29-B95000T96000",
                    "event_ticker": "KXBTC-26NOV29",
                    "title": "BTC 95k-96k",
                    "yes_bid_dollars": "0.0210",
                    "yes_ask_dollars": "0.0290",
                    "strike_type": "between",
                    "floor_strike": 95000.0,
                    "cap_strike": 96000.0,
                    "price_level_structure": "tapered_deci_cent",
                    "price_ranges": [
                        {"start": "0.001", "end": "0.100", "step": "0.001"},
                        {"start": "0.100", "end": "0.900", "step": "0.010"},
                    ],
                },
                {
                    "ticker": "KXSTD-26NOV29-A100",
                    "event_ticker": "KXSTD-26NOV29",
                    "title": "Standard 1c Book",
                    "yes_bid_dollars": "0.4500",
                    "yes_ask_dollars": "0.4900",
                    "strike_type": "greater",
                    "floor_strike": 100.0,
                    "price_ranges": [{"start": "0.01", "end": "0.99", "step": "0.01"}],
                },
            ]
        }
        norm = scanner.parse_kalshi_markets_payload(markets, events)
        by_id = {m["ticker"]: m for m in norm}

        sub = by_id["KXBTC-26NOV29-B95000T96000"]
        self.assertAlmostEqual(sub["tick_size_cents"], 0.1, places=4)
        self.assertTrue(sub["is_tapered_deci_cent"])
        self.assertEqual(sub["strike_type"], "between")
        self.assertEqual(sub["floor_strike"], 95000.0)
        self.assertEqual(sub["cap_strike"], 96000.0)
        self.assertIsNotNone(sub["close_ts_ms"])
        self.assertTrue(sub["mutually_exclusive_slate"])
        self.assertAlmostEqual(sub["yes_bid_cents"], 2.1, places=4)
        self.assertAlmostEqual(sub["yes_ask_cents"], 2.9, places=4)

        std = by_id["KXSTD-26NOV29-A100"]
        self.assertAlmostEqual(std["tick_size_cents"], 1.0, places=4)
        self.assertFalse(std["is_tapered_deci_cent"])
        self.assertEqual(std["strike_type"], "greater")

        mve_raw = {
            "collections": [
                {
                    "collection_ticker": "KXMVE-MACRO-COL1",
                    "event_ticker": "KXMVE-MACRO-26NOV29",
                    "category": "MACRO",
                    "title": "CPI + Fed Hold",
                    "legs": [
                        {"event_ticker": "KXCPI-26NOV", "side": "yes", "yes_prob": 0.55},
                        {"event_ticker": "KXFED-26NOV", "side": "yes", "yes_prob": float("nan")},
                    ],
                },
                {
                    "collection_ticker": "KXNFL-SGP-COL2",
                    "event_ticker": "KXNFL-26NOV29",
                    "category": "SPORTS",
                    "title": "NFL Same Game Combo",
                    "legs": [
                        {"event_ticker": "KXNFL-DET", "side": "yes", "yes_prob": 0.60},
                        {"event_ticker": "KXNFL-OVR", "side": "yes", "yes_prob": 0.52},
                    ],
                },
            ]
        }
        parsed_mve = parse_kalshi_multivariate_events_payload(mve_raw)
        self.assertEqual(len(parsed_mve), 2)
        self.assertFalse(parsed_mve[0]["is_sports"])
        self.assertIsNone(parsed_mve[0]["legs"][1]["yes_prob"])  # NaN sanitized to None
        self.assertTrue(parsed_mve[1]["is_sports"])

    async def test_fetch_and_scan_live_fetches_multivariate_events_gracefully(self) -> None:
        self.assertEqual(
            KALSHI_REST_V2_MULTIVARIATE_EVENTS_URL,
            "https://api.elections.kalshi.com/trade-api/v2/events/multivariate",
        )
        seen_urls: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            seen_urls.append(url)
            if "/events/multivariate" in url:
                return httpx.Response(
                    200,
                    json={
                        "events": [
                            {
                                "collection_ticker": "KXMVE-FED-COL",
                                "event_ticker": "KXMVE-FED-26NOV29",
                                "category": "MACRO",
                                "title": "Macro MVE",
                                "legs": [
                                    {"event_ticker": "KXCPI-26NOV", "side": "yes", "yes_prob": 0.55},
                                    {"event_ticker": "KXFED-26NOV", "side": "yes", "yes_prob": 0.60},
                                ],
                                "markets": [
                                    {
                                        "ticker": "KXMVE-FED-26NOV29-C1",
                                        "event_ticker": "KXMVE-FED-26NOV29",
                                        "yes_bid_dollars": "0.3500",
                                        "yes_ask_dollars": "0.3800",
                                    }
                                ],
                            }
                        ]
                    },
                )
            if "/trade-api/v2/events" in url:
                return httpx.Response(200, json={"events": []})
            if "/trade-api/v2/markets" in url:
                return httpx.Response(
                    200,
                    json={
                        "markets": [
                            {
                                "ticker": "KXHIGH-26NOV29-T50",
                                "event_ticker": "KXHIGH-26NOV29",
                                "title": "High >= 50",
                                "yes_bid_dollars": "0.4800",
                                "yes_ask_dollars": "0.5200",
                                "volume_fp": "500.0",
                            }
                        ]
                    },
                )
            return httpx.Response(200, json=[])

        scanner = MarketAutoDiscoveryScanner()
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            res = await scanner.fetch_and_scan_live(bankroll_usd=2500.0, client=client)

        self.assertTrue(any("/events/multivariate" in u for u in seen_urls))
        self.assertEqual(len(scanner.last_multivariate_events), 1)
        self.assertEqual(scanner.last_al08_opportunities["summary"]["s_new_3_count"], 1)
        json.dumps(res, allow_nan=False)

        # If /events/multivariate fails with 500, core scan still succeeds cleanly
        def _handler_mve_fail(request: httpx.Request) -> httpx.Response:
            if "/events/multivariate" in str(request.url):
                return httpx.Response(500, json={"error": "down"})
            return _handler(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_mve_fail)) as client2:
            res2 = await scanner.fetch_and_scan_live(bankroll_usd=2500.0, client=client2)
        self.assertEqual(len(res2["opportunities"]), 1)
        self.assertTrue(any("kalshi_multivariate_events" in e for e in res2["errors"]))

    def test_scan_al08_opportunities_cross_event_snew6_and_all_strategies(self) -> None:
        scanner = MarketAutoDiscoveryScanner()
        events = {
            "events": [
                {
                    "event_ticker": "KXFED-26NOV29",
                    "series_ticker": "KXFED",
                    "category": "MACRO",
                    "mutually_exclusive": True,
                },
                {
                    "event_ticker": "KXBTC-26NOV29",
                    "series_ticker": "KXBTC",
                    "category": "CRYPTO",
                    "strike_date": "2026-11-29T22:00:00Z",
                },
                {
                    "event_ticker": "KXBTCD-26NOV29",
                    "series_ticker": "KXBTCD",
                    "category": "CRYPTO",
                    "strike_date": "2026-11-29T22:00:00Z",
                },
                {
                    "event_ticker": "KXBTCD-26NOV30",
                    "series_ticker": "KXBTCD",
                    "category": "CRYPTO",
                    "strike_date": "2026-11-30T22:00:00Z",
                },
            ]
        }
        markets = {
            "markets": [
                # S-NEW-1 basket (sum = 0.75 < 1.0)
                {"ticker": "KXFED-26NOV29-A", "event_ticker": "KXFED-26NOV29", "yes_bid_dollars": "0.28", "yes_ask_dollars": "0.30"},
                {"ticker": "KXFED-26NOV29-B", "event_ticker": "KXFED-26NOV29", "yes_bid_dollars": "0.23", "yes_ask_dollars": "0.25"},
                {"ticker": "KXFED-26NOV29-C", "event_ticker": "KXFED-26NOV29", "yes_bid_dollars": "0.18", "yes_ask_dollars": "0.20"},
                # S-NEW-2 tapered_deci_cent 0.1c tail
                {
                    "ticker": "KXTAIL-26NOV29-LOW",
                    "event_ticker": "KXTAIL-26NOV29",
                    "yes_bid_dollars": "0.0210",
                    "yes_ask_dollars": "0.0290",
                    "price_level_structure": "tapered_deci_cent",
                    "price_ranges": [{"start": "0.001", "end": "0.100", "step": "0.001"}],
                },
                # S-NEW-6 cross-event Arb A (27 + 30 + (100 - 64) = 93c < 100c)
                {
                    "ticker": "KXBTC-26NOV29-B95T96",
                    "event_ticker": "KXBTC-26NOV29",
                    "series_ticker": "KXBTC",
                    "strike_type": "between",
                    "floor_strike": 95000.0,
                    "cap_strike": 96000.0,
                    "yes_bid_dollars": "0.2600",
                    "yes_ask_dollars": "0.2700",
                },
                {
                    "ticker": "KXBTCD-26NOV29-A95000",
                    "event_ticker": "KXBTCD-26NOV29",
                    "series_ticker": "KXBTCD",
                    "strike_type": "greater",
                    "floor_strike": 95000.0,
                    "yes_bid_dollars": "0.6400",
                    "yes_ask_dollars": "0.6600",
                },
                {
                    "ticker": "KXBTCD-26NOV29-A96000",
                    "event_ticker": "KXBTCD-26NOV29",
                    "series_ticker": "KXBTCD",
                    "strike_type": "greater",
                    "floor_strike": 96000.0,
                    "yes_bid_dollars": "0.2800",
                    "yes_ask_dollars": "0.3000",
                },
                # Mismatched horizon (26NOV30) must NOT pair with 26NOV29
                {
                    "ticker": "KXBTCD-26NOV30-A95000",
                    "event_ticker": "KXBTCD-26NOV30",
                    "series_ticker": "KXBTCD",
                    "strike_type": "greater",
                    "floor_strike": 95000.0,
                    "yes_bid_dollars": "0.6400",
                    "yes_ask_dollars": "0.6600",
                },
            ]
        }
        mves = {
            "events": [
                {
                    "collection_ticker": "KXMVE-CPIFED",
                    "event_ticker": "KXMVE-CPIFED-26NOV29",
                    "category": "MACRO",
                    "legs": [
                        {"event_ticker": "KXCPI", "side": "yes", "yes_prob": 0.55},
                        {"event_ticker": "KXFED", "side": "yes", "yes_prob": 0.60},
                    ],
                    "markets": [
                        {"ticker": "KXMVE-CPIFED-C1", "event_ticker": "KXMVE-CPIFED-26NOV29", "yes_bid_dollars": "0.38", "yes_ask_dollars": "0.41"}
                    ],
                },
                {
                    "collection_ticker": "KXNBA-SGP",
                    "event_ticker": "KXNBA-26NOV29",
                    "category": "SPORTS",
                    "legs": [
                        {"event_ticker": "KXNBA-BOS", "side": "yes", "yes_prob": 0.65},
                        {"event_ticker": "KXNBA-OVR", "side": "yes", "yes_prob": 0.55},
                    ],
                    "markets": [
                        {"ticker": "KXNBA-SGP-C1", "event_ticker": "KXNBA-26NOV29", "yes_bid_dollars": "0.30", "yes_ask_dollars": "0.34"}
                    ],
                },
            ]
        }
        res = scanner.scan_al08_opportunities(markets, events, mves, bankroll_usd=1500.0, michigan_resident=True)
        json.dumps(res, allow_nan=False)

        self.assertEqual(len(res["s_new_1_baskets"]), 1)
        self.assertGreater(res["s_new_1_baskets"][0]["velocity_multiplier"], 1.0)

        self.assertEqual(len(res["s_new_2_subpenny_tails"]), 1)
        self.assertTrue(res["s_new_2_subpenny_tails"][0]["is_tapered_deci_cent"])
        self.assertGreater(res["s_new_2_subpenny_tails"][0]["net_maker_edge_cents"], 0.0)

        self.assertEqual(len(res["s_new_3_mve_rfqs"]), 2)
        by_mve = {r["market_id"]: r for r in res["s_new_3_mve_rfqs"]}
        self.assertEqual(by_mve["KXMVE-CPIFED-C1"]["rfq_confirm_delay_sec"], 3.0)
        self.assertEqual(by_mve["KXMVE-CPIFED-C1"]["status"], "ELIGIBLE_NONSPORTS_MVE")
        self.assertEqual(by_mve["KXNBA-SGP-C1"]["status"], "MI_BLOCKED_SPORTS_MVE")
        self.assertEqual(by_mve["KXNBA-SGP-C1"]["action"], "SKIP")

        self.assertEqual(len(res["s_new_6_range_parity"]), 1)
        arb = res["s_new_6_range_parity"][0]
        self.assertTrue(arb["cross_event"])
        self.assertEqual(arb["arb_type"], "ARB_A_LOWER_BOUND")
        self.assertEqual(arb["gt_k1_ticker"], "KXBTCD-26NOV29-A95000")
        self.assertGreater(arb["net_edge_cents"], 0.5)

    def test_s_new_1_pod_dedup_cooldown_and_resolution_clear(self) -> None:
        import asyncio

        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=5000.0)
            broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
            broker.attach_to_bus()
            guardian = RiskGuardian(broker, bus, portfolio, limits=RiskLimits.for_bankroll(5000.0))
            guardian.attach_to_bus()
            pod = SNew1CollateralReturnPod(guardian, portfolio, cooldown_ns=5_000_000_000, max_gross_outlay_usd=300.0)
            bus.subscribe_universal(pod.on_event)

            slate = EventSlateState("KXFED-26NOV29", "Fed", "MACRO", mutually_exclusive=True)
            specs = [("KXFED-A", 28.0, 30.0), ("KXFED-B", 23.0, 25.0), ("KXFED-C", 18.0, 20.0)]
            for tkr, _, _ in specs:
                inst = MarketInstrument(tkr, tkr, tkr, "MACRO", slate_id="KXFED-26NOV29", mutually_exclusive_slate=True)
                slate.add_leg(inst)
                portfolio.register_fee_pair(inst.as_matched_pair())
            bus.register_slate(slate)

            t0_ms = 1_795_900_000_000
            t0_ns = t0_ms * 1_000_000

            async def _run() -> None:
                for i, (tkr, yb, ya) in enumerate(specs):
                    await bus.publish(
                        L2SnapshotEvent(tkr, Venue.KALSHI, ((yb, 40.0),), ((ya, 40.0),), t0_ms + i, t0_ns + i * 1_000_000, seq=1)
                    )
                # Duplicate delta tick 1s later -> must be deduplicated (latched + positioned)
                await bus.publish(
                    L2DeltaEvent("KXFED-A", Venue.KALSHI, BookSide.BID, 28.0, 5.0, False, t0_ms + 1_000, t0_ns + 1_000_000_000, seq=2)
                )
                # Resolution of leg clears latch
                await bus.publish(
                    ResolutionEvent("KXFED-A", Venue.KALSHI, 0, t0_ms + 2_000, t0_ms + 2_000, t0_ns + 2_000_000_000)
                )

            asyncio.run(_run())
            self.assertEqual(pod.baskets_submitted, 1)
            self.assertEqual(pod.orders_submitted, 3)
            self.assertGreaterEqual(pod.dedup_skips, 1)
            self.assertNotIn("KXFED-26NOV29", pod._latched_slates)
            # Equal-size NO legs
            sizes = {o.requested_contracts for o in portfolio.orders.values()}
            self.assertEqual(len(sizes), 1)
        finally:
            store.close()

    def test_s_new_2_pod_subpenny_tick_gating_and_cancellation(self) -> None:
        import asyncio

        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=2500.0)
            broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
            broker.attach_to_bus()
            guardian = RiskGuardian(broker, bus, portfolio, limits=RiskLimits.for_bankroll(2500.0))
            guardian.attach_to_bus()
            pod = SNew2SubpennyTailPod(guardian, portfolio, min_edge_cents=0.15, base_contracts=20)
            bus.subscribe_universal(pod.on_event)

            sub_inst = MarketInstrument(
                "KXSUB-1", "KXSUB-1", "Subpenny Tail", "MACRO", tick_size_cents=0.1, mutually_exclusive_slate=False
            )
            std_tight_inst = MarketInstrument(
                "KXSTD-TIGHT", "KXSTD-TIGHT", "Standard 1c Book Tight", "MACRO", tick_size_cents=1.0, mutually_exclusive_slate=False
            )
            bus.register_market(SingleMarketState(sub_inst))
            bus.register_market(SingleMarketState(std_tight_inst))
            portfolio.register_fee_pair(sub_inst.as_matched_pair())
            portfolio.register_fee_pair(std_tight_inst.as_matched_pair())

            t0_ms = 1_795_900_000_000
            t0_ns = t0_ms * 1_000_000

            async def _run() -> None:
                # 1. Subpenny 0.1c book: bid=2.0, ask=3.0 -> quotes 2.1c post_only
                await bus.publish(
                    L2SnapshotEvent("KXSUB-1", Venue.KALSHI, ((2.0, 100.0),), ((3.0, 100.0),), t0_ms, t0_ns, seq=1)
                )
                # 2. Standard 1.0c book with 0.5c spread: MUST skip fractional quoting
                await bus.publish(
                    L2SnapshotEvent("KXSTD-TIGHT", Venue.KALSHI, ((2.0, 100.0),), ((2.5, 100.0),), t0_ms + 1, t0_ns + 1_000_000, seq=1)
                )
                # 3. Spread collapses to 0.1c (2.0 / 2.1) -> edge < min_edge -> pod cancels resting quote!
                await bus.publish(
                    L2SnapshotEvent("KXSUB-1", Venue.KALSHI, ((2.0, 100.0),), ((2.1, 100.0),), t0_ms + 1_000, t0_ns + 1_000_000_000, seq=2)
                )
                # 4. Resolution also clean
                await bus.publish(
                    ResolutionEvent("KXSUB-1", Venue.KALSHI, 0, t0_ms + 2_000, t0_ms + 2_000, t0_ns + 2_000_000_000)
                )

            asyncio.run(_run())
            self.assertEqual(pod.quotes_submitted, 1)
            self.assertGreaterEqual(pod.subpenny_tick_ineligible_skips, 1)
            self.assertGreaterEqual(pod.quotes_canceled, 1)
            sub_orders = [o for o in portfolio.orders.values() if o.pair_id == "KXSUB-1"]
            self.assertEqual(len(sub_orders), 1)
            self.assertAlmostEqual(sub_orders[0].limit_price_cents, 2.1, places=2)
            self.assertTrue(sub_orders[0].post_only)
            self.assertEqual(sub_orders[0].status, OrderStatus.CANCELED)
            self.assertEqual([o for o in portfolio.orders.values() if o.pair_id == "KXSTD-TIGHT"], [])
        finally:
            store.close()

    def test_s_new_3_pod_3s_confirm_gate_abort_latch_and_mi_geofence(self) -> None:
        import asyncio

        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=2500.0)
            broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
            broker.attach_to_bus()
            guardian = RiskGuardian(broker, bus, portfolio, limits=RiskLimits.for_bankroll(2500.0))
            guardian.attach_to_bus()
            pod = SNew3NonSportsMveRfqPod(
                guardian, portfolio, confirm_delay_ns=3_000_000_000, michigan_resident=True, min_edge_cents=1.5
            )
            bus.subscribe_universal(pod.on_event)

            ns_inst = MarketInstrument("KXMVE-NS", "KXMVE-NS", "Macro MVE", "MACRO", mutually_exclusive_slate=False)
            abort_inst = MarketInstrument("KXMVE-ABORT", "KXMVE-ABORT", "Stale Edge MVE", "MACRO", mutually_exclusive_slate=False)
            sp_inst = MarketInstrument("KXMVE-NFL", "KXMVE-NFL", "NFL Parlay", "SPORTS", series_ticker="KXNFL", mutually_exclusive_slate=False)
            for inst in (ns_inst, abort_inst, sp_inst):
                bus.register_market(SingleMarketState(inst))
                portfolio.register_fee_pair(inst.as_matched_pair())

            t0_ms = 1_795_900_000_000
            t0_ns = t0_ms * 1_000_000

            async def _run() -> None:
                # Sports MVE -> MI blocked immediately
                await bus.publish(L2SnapshotEvent("KXMVE-NFL", Venue.KALSHI, ((20.0, 50.0),), ((24.0, 50.0),), t0_ms, t0_ns, seq=1))
                await bus.publish(
                    TelemetryEvent("KXMVE-NFL", "MVE_RFQ_QUOTE", t0_ms, t0_ms, t0_ns, payload={"is_sports": True, "leg_probs": [0.6, 0.55]})
                )

                # Non-sports MVE -> t=0s stage, t=1.5s wait, t=3.1s confirm, t=3.2s latch no-op
                await bus.publish(L2SnapshotEvent("KXMVE-NS", Venue.KALSHI, ((38.0, 50.0),), ((41.0, 50.0),), t0_ms, t0_ns, seq=1))
                await bus.publish(
                    TelemetryEvent("KXMVE-NS", "MVE_RFQ_QUOTE", t0_ms, t0_ms, t0_ns, payload={"leg_probs": [0.55, 0.60], "rho": 0.75})
                )
                self.assertEqual(pod.gate_state_for("KXMVE-NS"), "PENDING_CONFIRM")
                self.assertEqual(pod.rfqs_confirmed_submitted, 0)
                self.assertEqual(len(portfolio.orders), 0)

                # t = +1.5s (< 3.0s) -> MUST wait, 0 orders
                await bus.publish(
                    L2DeltaEvent("KXMVE-NS", Venue.KALSHI, BookSide.BID, 38.0, 5.0, False, t0_ms + 1_500, t0_ns + 1_500_000_000, seq=2)
                )
                self.assertEqual(pod.gate_state_for("KXMVE-NS"), "PENDING_CONFIRM")
                self.assertEqual(pod.rfqs_waiting_confirm, 1)
                self.assertEqual(len(portfolio.orders), 0)

                # t = +3.1s (>= 3.0s) -> MUST submit once and transition to CONFIRMED
                await bus.publish(
                    L2DeltaEvent("KXMVE-NS", Venue.KALSHI, BookSide.BID, 38.0, 5.0, False, t0_ms + 3_100, t0_ns + 3_100_000_000, seq=3)
                )
                self.assertEqual(pod.gate_state_for("KXMVE-NS"), "CONFIRMED")
                self.assertEqual(pod.rfqs_confirmed_submitted, 1)
                self.assertEqual(len(portfolio.orders), 1)

                # t = +3.2s -> Post-confirm latch NO-OP (no duplicate order spam)
                await bus.publish(
                    L2DeltaEvent("KXMVE-NS", Venue.KALSHI, BookSide.BID, 38.0, 5.0, False, t0_ms + 3_200, t0_ns + 3_200_000_000, seq=4)
                )
                self.assertEqual(pod.rfqs_confirmed_submitted, 1)
                self.assertEqual(len(portfolio.orders), 1)

                # Stale edge abort path: stage at t=0, then edge vanishes (t5 ~ 0.397 vs 38c/41c) at t=1.5s -> aborts to IDLE
                await bus.publish(L2SnapshotEvent("KXMVE-ABORT", Venue.KALSHI, ((38.0, 50.0),), ((41.0, 50.0),), t0_ms, t0_ns, seq=1))
                await bus.publish(
                    TelemetryEvent("KXMVE-ABORT", "MVE_RFQ_QUOTE", t0_ms, t0_ms, t0_ns, payload={"leg_probs": [0.55, 0.60], "rho": 0.75})
                )
                self.assertEqual(pod.gate_state_for("KXMVE-ABORT"), "PENDING_CONFIRM")
                await bus.publish(
                    TelemetryEvent(
                        "KXMVE-ABORT", "MVE_RFQ_QUOTE", t0_ms + 1_500, t0_ms + 1_500, t0_ns + 1_500_000_000,
                        payload={"leg_probs": [0.63, 0.63], "rho": 0.0}
                    )
                )
                self.assertEqual(pod.gate_state_for("KXMVE-ABORT"), "IDLE")
                self.assertEqual(pod.rfqs_aborted_stale, 1)

            asyncio.run(_run())
            self.assertGreaterEqual(pod.mi_sports_blocked, 1)
            self.assertEqual([o for o in portfolio.orders.values() if o.pair_id == "KXMVE-NFL"], [])
            self.assertEqual([o for o in portfolio.orders.values() if o.pair_id == "KXMVE-ABORT"], [])
        finally:
            store.close()

    def test_s_new_6_pod_cross_event_parity_fills_and_horizon_guard(self) -> None:
        import asyncio

        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=5000.0)
            broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
            broker.attach_to_bus()
            guardian = RiskGuardian(broker, bus, portfolio, limits=RiskLimits.for_bankroll(5000.0))
            guardian.attach_to_bus()
            pod = SNew6RangeParityPod(guardian, portfolio, min_arb_edge_cents=0.5, max_clip_contracts=10)
            bus.subscribe_universal(pod.on_event)

            close_ms = 1_795_989_600_000
            specs = [
                ("KXBTC-26NOV29-B95T96", "KXBTC-26NOV29", "KXBTC", "between", 95000.0, 96000.0, close_ms),
                ("KXBTCD-26NOV29-A95", "KXBTCD-26NOV29", "KXBTCD", "greater", 95000.0, None, close_ms),
                ("KXBTCD-26NOV29-A96", "KXBTCD-26NOV29", "KXBTCD", "greater", 96000.0, None, close_ms),
                # Different settlement horizon (+2h) must NEVER pair
                ("KXBTCD-26NOV29-LATE-A95", "KXBTCD-26NOV2919", "KXBTCD", "greater", 95000.0, None, close_ms + 7_200_000),
            ]
            for tkr, ev_t, ser_t, st_t, fl, cp, cts in specs:
                inst = MarketInstrument(
                    market_id=tkr,
                    kalshi_ticker=tkr,
                    title=tkr,
                    category="CRYPTO",
                    strike_floor=fl,
                    strike_cap=cp,
                    strike_type=st_t,
                    close_ts_ms=cts,
                    event_ticker=ev_t,
                    series_ticker=ser_t,
                    mutually_exclusive_slate=False,
                )
                bus.register_market(SingleMarketState(inst))
                portfolio.register_fee_pair(inst.as_matched_pair())

            t0_ms = 1_795_900_000_000
            t0_ns = t0_ms * 1_000_000

            async def _run() -> None:
                await bus.publish(
                    L2SnapshotEvent("KXBTCD-26NOV29-LATE-A95", Venue.KALSHI, ((95.0, 20.0),), ((96.0, 20.0),), t0_ms, t0_ns, seq=1)
                )
                await bus.publish(
                    L2SnapshotEvent("KXBTC-26NOV29-B95T96", Venue.KALSHI, ((26.0, 20.0),), ((27.0, 20.0),), t0_ms + 1, t0_ns + 1_000_000, seq=1)
                )
                await bus.publish(
                    L2SnapshotEvent("KXBTCD-26NOV29-A96", Venue.KALSHI, ((28.0, 20.0),), ((30.0, 20.0),), t0_ms + 2, t0_ns + 2_000_000, seq=1)
                )
                # Mismatched horizon alone must not fire
                self.assertEqual(pod.parity_arbs_submitted, 0)
                await bus.publish(
                    L2SnapshotEvent("KXBTCD-26NOV29-A95", Venue.KALSHI, ((64.0, 20.0),), ((66.0, 20.0),), t0_ms + 3, t0_ns + 3_000_000, seq=1)
                )

            asyncio.run(_run())
            self.assertEqual(pod.parity_arbs_submitted, 1)
            self.assertEqual(pod.orders_submitted, 3)
            self.assertEqual(len(store.list_fills()), 3)
            portfolio.assert_double_entry_invariant()
        finally:
            store.close()

    def test_al08_replay_session_and_live_scanner_snapshot(self) -> None:
        rep = run_al08_replay_session(2500.0)
        json.dumps(rep, allow_nan=False)
        self.assertTrue(rep["double_entry_ok"])
        m = rep["metrics"]
        self.assertEqual(m["s_new_1_baskets_submitted"], 1)
        self.assertEqual(m["s_new_2_tail_quotes"], 1)
        self.assertEqual(m["s_new_3_rfqs_confirmed"], 1)
        self.assertGreaterEqual(m["s_new_3_mi_blocked"], 1)
        self.assertEqual(m["s_new_6_parity_arbs"], 1)
        self.assertGreaterEqual(rep["fills_count"], 6)

        snap = build_al08_live_scanner_snapshot(bankroll_usd=1500.0, michigan_resident=True)
        json.dumps(snap, allow_nan=False)
        self.assertEqual(snap["summary"]["s_new_1_count"], 1)
        self.assertEqual(snap["summary"]["s_new_2_count"], 1)
        self.assertEqual(snap["summary"]["s_new_3_count"], 2)
        self.assertEqual(snap["summary"]["s_new_3_mi_blocked_count"], 1)
        self.assertEqual(snap["summary"]["s_new_6_count"], 1)

    def test_al08_skips_resolved_bus_legs_and_non_active_market_statuses(self) -> None:
        scanner = MarketAutoDiscoveryScanner()
        events = {
            "events": [
                {"event_ticker": "KXFED-26NOV29", "series_ticker": "KXFED", "mutually_exclusive": True}
            ]
        }
        markets = {
            "markets": [
                {"ticker": "KXFED-26NOV29-A", "event_ticker": "KXFED-26NOV29", "status": "settled", "yes_bid_dollars": "0.28", "yes_ask_dollars": "0.30"},
                {"ticker": "KXFED-26NOV29-B", "event_ticker": "KXFED-26NOV29", "status": "open", "yes_bid_dollars": "0.23", "yes_ask_dollars": "0.25"},
                {
                    "ticker": "KXTAIL-CLOSED",
                    "event_ticker": "KXTAIL-CLOSED",
                    "status": "closed",
                    "yes_bid_dollars": "0.0210",
                    "yes_ask_dollars": "0.0290",
                    "price_level_structure": "tapered_deci_cent",
                },
                {
                    "ticker": "KXBTC-FIN-B95T96",
                    "event_ticker": "KXBTC-FIN-26NOV29",
                    "series_ticker": "KXBTC",
                    "status": "finalized",
                    "strike_type": "between",
                    "floor_strike": 95000.0,
                    "cap_strike": 96000.0,
                    "yes_bid_dollars": "0.10",
                    "yes_ask_dollars": "0.12",
                },
                {
                    "ticker": "KXBTCD-FIN-A95",
                    "event_ticker": "KXBTCD-FIN-26NOV29",
                    "series_ticker": "KXBTCD",
                    "status": "open",
                    "strike_type": "greater",
                    "floor_strike": 95000.0,
                    "yes_bid_dollars": "0.64",
                    "yes_ask_dollars": "0.66",
                },
                {
                    "ticker": "KXBTCD-FIN-A96",
                    "event_ticker": "KXBTCD-FIN-26NOV29",
                    "series_ticker": "KXBTCD",
                    "status": "open",
                    "strike_type": "greater",
                    "floor_strike": 96000.0,
                    "yes_bid_dollars": "0.20",
                    "yes_ask_dollars": "0.22",
                },
            ]
        }
        mves = {
            "events": [
                {
                    "collection_ticker": "KXMVE-DET",
                    "event_ticker": "KXMVE-DET-26NOV29",
                    "status": "determined",
                    "category": "MACRO",
                    "legs": [
                        {"event_ticker": "KXCPI", "side": "yes", "yes_prob": 0.60},
                        {"event_ticker": "KXFED", "side": "yes", "yes_prob": 0.65},
                    ],
                }
            ]
        }
        res = scanner.scan_al08_opportunities(markets, events, mves)
        self.assertEqual(res["summary"]["total_al08_signals"], 0)

        # Bus with resolved S-NEW-2 leg must not surface stale S-NEW-2 signal
        bus = UnifiedEventBus()
        inst = MarketInstrument(
            market_id="KXTAIL-RES",
            kalshi_ticker="KXTAIL-RES",
            title="Resolved Subpenny Tail",
            category="MACRO",
            tick_size_cents=0.1,
            event_ticker="KXTAIL-RES",
            series_ticker="KXTAIL",
        )
        sm = SingleMarketState(inst)
        sm.book.apply_snapshot(
            L2SnapshotEvent(
                "KXTAIL-RES", Venue.KALSHI, ((2.1, 50.0),), ((2.9, 50.0),),
                1_795_900_000_000, 1_795_900_000_000_000_000, seq=1
            )
        )
        sm.resolution = ResolutionEvent(
            "KXTAIL-RES", Venue.KALSHI, 0,
            1_795_900_001_000, 1_795_900_001_000, 1_795_900_001_000_000_000
        )
        bus.register_market(sm)
        snap_bus = build_al08_live_scanner_snapshot(bus=bus)
        self.assertEqual(snap_bus["source"], "live_event_bus")
        self.assertEqual(snap_bus["summary"]["total_al08_signals"], 0)

    def test_al08_partial_resolved_slate_blocks_remaining_legs(self) -> None:
        bus = UnifiedEventBus()
        slate = EventSlateState("KXFED-PARTIAL", "Fed Partial", "MACRO", mutually_exclusive=True)
        for tkr, yb, ya in [
            ("KXFED-PARTIAL-A", 28.0, 30.0),
            ("KXFED-PARTIAL-B", 23.0, 25.0),
            ("KXFED-PARTIAL-C", 18.0, 20.0),
        ]:
            inst = MarketInstrument(
                market_id=tkr,
                kalshi_ticker=tkr,
                title=tkr,
                category="MACRO",
                slate_id="KXFED-PARTIAL",
                event_ticker="KXFED-PARTIAL",
                series_ticker="KXFED",
                mutually_exclusive_slate=True,
            )
            leg = slate.add_leg(inst)
            leg.book.apply_snapshot(
                L2SnapshotEvent(
                    tkr, Venue.KALSHI, ((yb, 50.0),), ((ya, 50.0),),
                    1_795_900_000_000, 1_795_900_000_000_000_000, seq=1
                )
            )
        bus.register_slate(slate)
        # Resolve 1 leg while 2 legs remain synced & unresolved
        slate.legs["KXFED-PARTIAL-A"].resolution = ResolutionEvent(
            "KXFED-PARTIAL-A", Venue.KALSHI, 0,
            1_795_900_001_000, 1_795_900_001_000, 1_795_900_001_000_000_000
        )
        snap = build_al08_live_scanner_snapshot(bus=bus)
        self.assertEqual(snap["source"], "live_event_bus")
        self.assertEqual(snap["summary"]["s_new_1_count"], 0)


if __name__ == "__main__":
    unittest.main()
