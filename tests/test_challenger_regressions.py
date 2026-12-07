"""
Gate 2 Empirical Challenger Regression & Boundary Tests (`AL-08`, `DX-01`, `OR-01/OR-04`).
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from edge_finder import live_oracles as lo
from edge_finder.al08_pods import (
    SNew2SubpennyTailPod,
    SNew3NonSportsMveRfqPod,
    SNew6RangeParityPod,
    build_al08_live_scanner_snapshot,
)
from edge_finder.bus import UnifiedEventBus
from edge_finder.custom_pod_loader import (
    MAX_CUSTOM_POD_FILE_BYTES,
    discover_and_instantiate_custom_pods,
    inspect_custom_pods_metadata,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.market_scanner import MarketAutoDiscoveryScanner
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    OrderAction,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TelemetryEvent,
    Venue,
)
from edge_finder.orderbook import SingleMarketState
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.server import create_cockpit_app
from edge_finder.shadow_desk import _VpinSpreadWideningProxy
from edge_finder.storage import LedgerStore, PortfolioLedger

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestChallengerAl08BoundaryProbes(unittest.TestCase):
    def test_snew3_3s_confirm_gate_exact_ns_boundary_collapse_mi_and_cap(self) -> None:
        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=5000.0)
            broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
            broker.attach_to_bus()
            guardian = RiskGuardian(broker, bus, portfolio, limits=RiskLimits.for_bankroll(5000.0))
            guardian.attach_to_bus()
            pod = SNew3NonSportsMveRfqPod(
                guardian,
                portfolio,
                confirm_delay_ns=3_000_000_000,
                max_active_rfqs=2,
                michigan_resident=True,
                min_edge_cents=1.5,
            )
            bus.subscribe_universal(pod.on_event)

            for mid in ("MVE-A", "MVE-B", "MVE-C", "MVE-COLLAPSE"):
                inst = MarketInstrument(
                    market_id=mid,
                    kalshi_ticker=mid,
                    title=f"Macro {mid}",
                    category="MACRO",
                    event_ticker=f"EV-{mid}",
                    series_ticker="KXMVEMACRO",
                )
                bus.register_market(SingleMarketState(inst))
                portfolio.register_fee_pair(inst.as_matched_pair())

            sp_inst = MarketInstrument(
                market_id="MVE-SPORTS",
                kalshi_ticker="MVE-SPORTS",
                title="NFL Parlay",
                category="SPORTS",
                event_ticker="KXNFL-MVE",
                series_ticker="KXNFL",
            )
            bus.register_market(SingleMarketState(sp_inst))
            portfolio.register_fee_pair(sp_inst.as_matched_pair())

            t0_ms = 1_795_900_000_000
            t0_ns = t0_ms * 1_000_000

            async def _run() -> None:
                await bus.publish(
                    L2SnapshotEvent(
                        pair_id="MVE-A",
                        venue=Venue.KALSHI,
                        yes_bids=((30.0, 100.0),),
                        yes_asks=((34.0, 100.0),),
                        exchange_ts_ms=t0_ms,
                        recv_ns=t0_ns,
                        seq=1,
                    )
                )
                await bus.publish(
                    TelemetryEvent(
                        pair_id="MVE-A",
                        source="MVE_RFQ_QUOTE",
                        observed_ts_ms=t0_ms,
                        published_ts_ms=t0_ms,
                        recv_ns=t0_ns,
                        payload={"is_sports": False, "leg_probs": [0.60, 0.65], "rho": 0.75, "is_combo_maker": True},
                    )
                )
                self.assertEqual(pod.gate_state_for("MVE-A"), "PENDING_CONFIRM")
                self.assertEqual(pod.rfqs_confirmed_submitted, 0)

                # t = 2_999_999_999 ns -> MUST NOT submit
                await bus.publish(
                    L2DeltaEvent(
                        pair_id="MVE-A",
                        venue=Venue.KALSHI,
                        side=BookSide.BID,
                        price_cents=30.0,
                        new_size=105.0,
                        is_absolute_size=True,
                        exchange_ts_ms=t0_ms + 2999,
                        recv_ns=t0_ns + 2_999_999_999,
                        seq=2,
                    )
                )
                self.assertEqual(pod.gate_state_for("MVE-A"), "PENDING_CONFIRM")
                self.assertEqual(pod.rfqs_confirmed_submitted, 0)
                self.assertEqual(len(portfolio.orders), 0)

                # t = 3_000_000_000 ns -> submits & latches CONFIRMED
                await bus.publish(
                    L2DeltaEvent(
                        pair_id="MVE-A",
                        venue=Venue.KALSHI,
                        side=BookSide.BID,
                        price_cents=30.0,
                        new_size=110.0,
                        is_absolute_size=True,
                        exchange_ts_ms=t0_ms + 3000,
                        recv_ns=t0_ns + 3_000_000_000,
                        seq=3,
                    )
                )
                self.assertEqual(pod.gate_state_for("MVE-A"), "CONFIRMED")
                self.assertEqual(pod.rfqs_confirmed_submitted, 1)
                self.assertEqual(len(portfolio.orders), 1)

                # Post-confirm latch NO-OP
                await bus.publish(
                    L2DeltaEvent(
                        pair_id="MVE-A",
                        venue=Venue.KALSHI,
                        side=BookSide.BID,
                        price_cents=30.0,
                        new_size=115.0,
                        is_absolute_size=True,
                        exchange_ts_ms=t0_ms + 3001,
                        recv_ns=t0_ns + 3_000_000_001,
                        seq=4,
                    )
                )
                self.assertEqual(pod.rfqs_confirmed_submitted, 1)
                self.assertEqual(len(portfolio.orders), 1)

                # Edge collapse during PENDING_CONFIRM aborts to IDLE
                await bus.publish(
                    L2SnapshotEvent(
                        pair_id="MVE-COLLAPSE",
                        venue=Venue.KALSHI,
                        yes_bids=((30.0, 100.0),),
                        yes_asks=((34.0, 100.0),),
                        exchange_ts_ms=t0_ms + 10,
                        recv_ns=t0_ns + 10_000_000,
                        seq=1,
                    )
                )
                await bus.publish(
                    TelemetryEvent(
                        pair_id="MVE-COLLAPSE",
                        source="MVE_RFQ_QUOTE",
                        observed_ts_ms=t0_ms + 10,
                        published_ts_ms=t0_ms + 10,
                        recv_ns=t0_ns + 10_000_000,
                        payload={"is_sports": False, "leg_probs": [0.60, 0.65], "rho": 0.75, "is_combo_maker": True},
                    )
                )
                self.assertEqual(pod.gate_state_for("MVE-COLLAPSE"), "PENDING_CONFIRM")
                await bus.publish(
                    TelemetryEvent(
                        pair_id="MVE-COLLAPSE",
                        source="MVE_RFQ_QUOTE",
                        observed_ts_ms=t0_ms + 1500,
                        published_ts_ms=t0_ms + 1500,
                        recv_ns=t0_ns + 1_500_000_000,
                        payload={"is_sports": False, "leg_probs": [0.55, 0.58], "rho": 0.0, "is_combo_maker": True},
                    )
                )
                self.assertEqual(pod.gate_state_for("MVE-COLLAPSE"), "IDLE")
                self.assertEqual(pod.rfqs_aborted_stale, 1)

                # MI sports block
                await bus.publish(
                    L2SnapshotEvent(
                        pair_id="MVE-SPORTS",
                        venue=Venue.KALSHI,
                        yes_bids=((15.0, 100.0),),
                        yes_asks=((18.0, 100.0),),
                        exchange_ts_ms=t0_ms + 20,
                        recv_ns=t0_ns + 20_000_000,
                        seq=1,
                    )
                )
                await bus.publish(
                    TelemetryEvent(
                        pair_id="MVE-SPORTS",
                        source="MVE_RFQ_QUOTE",
                        observed_ts_ms=t0_ms + 20,
                        published_ts_ms=t0_ms + 20,
                        recv_ns=t0_ns + 20_000_000,
                        payload={"is_sports": True, "leg_probs": [0.70, 0.70], "rho": 0.75},
                    )
                )
                self.assertGreaterEqual(pod.mi_sports_blocked, 1)
                self.assertEqual(pod.gate_state_for("MVE-SPORTS"), "IDLE")

                # max_active_rfqs = 2 bound (MVE-A CONFIRMED + MVE-B PENDING -> MVE-C stays IDLE)
                for mid in ("MVE-B", "MVE-C"):
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id=mid,
                            venue=Venue.KALSHI,
                            yes_bids=((30.0, 100.0),),
                            yes_asks=((34.0, 100.0),),
                            exchange_ts_ms=t0_ms + 50,
                            recv_ns=t0_ns + 50_000_000,
                            seq=1,
                        )
                    )
                    await bus.publish(
                        TelemetryEvent(
                            pair_id=mid,
                            source="MVE_RFQ_QUOTE",
                            observed_ts_ms=t0_ms + 50,
                            published_ts_ms=t0_ms + 50,
                            recv_ns=t0_ns + 50_000_000,
                            payload={"is_sports": False, "leg_probs": [0.60, 0.65], "rho": 0.75},
                        )
                    )
                self.assertEqual(pod.gate_state_for("MVE-B"), "PENDING_CONFIRM")
                self.assertEqual(pod.gate_state_for("MVE-C"), "IDLE")

            asyncio.run(_run())
        finally:
            store.close()

    def test_snew2_subpenny_vpin_proxy_not_clamped_and_non_crossing(self) -> None:
        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=5000.0)
            broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
            broker.attach_to_bus()
            guardian = RiskGuardian(broker, bus, portfolio, limits=RiskLimits.for_bankroll(5000.0))
            guardian.attach_to_bus()
            guardian.active_spread_multiplier = lambda _pid: 1.5  # type: ignore[method-assign]
            proxy = _VpinSpreadWideningProxy(guardian, bus, portfolio)
            pod2 = SNew2SubpennyTailPod(proxy, portfolio, min_edge_cents=0.05)

            for mid, yb, ya in [("HI-994", 99.4, 99.6), ("LO-002", 0.2, 0.4)]:
                inst = MarketInstrument(
                    market_id=mid,
                    kalshi_ticker=mid,
                    title=mid,
                    category="MACRO",
                    tick_size_cents=0.1,
                )
                sm = SingleMarketState(inst)
                bus.register_market(sm)
                portfolio.register_fee_pair(inst.as_matched_pair())
                snap = L2SnapshotEvent(
                    pair_id=mid,
                    venue=Venue.KALSHI,
                    yes_bids=((yb, 100.0),),
                    yes_asks=((ya, 100.0),),
                    exchange_ts_ms=1_795_900_000_000,
                    recv_ns=1_795_900_000_000_000_000,
                    seq=1,
                )
                sm.book.apply_snapshot(snap)
                pod2.on_event(snap, sm)
                ords = [o for o in portfolio.orders.values() if o.pair_id == mid]
                self.assertEqual(len(ords), 1)
                self.assertIn(ords[0].status, (OrderStatus.RESTING, OrderStatus.PARTIAL, OrderStatus.FILLED))
                if mid == "HI-994":
                    self.assertGreater(ords[0].limit_price_cents, 99.0)
                    self.assertLess(ords[0].limit_price_cents, 99.6)
                else:
                    self.assertGreaterEqual(ords[0].limit_price_cents, 0.1)
                    self.assertLess(ords[0].limit_price_cents, 0.4)

            # Non-crossing across tight spreads
            sm_hi = bus.single_markets["HI-994"]
            for bid_c, ask_c in [(0.1, 0.2), (0.2, 0.3), (0.2, 0.4), (99.4, 99.5), (99.4, 99.8), (99.7, 99.9)]:
                sm_hi.book.apply_snapshot(
                    L2SnapshotEvent(
                        pair_id="HI-994",
                        venue=Venue.KALSHI,
                        yes_bids=((bid_c, 50.0),),
                        yes_asks=((ask_c, 50.0),),
                        exchange_ts_ms=1_795_900_000_000,
                        recv_ns=1_795_900_000_000_000_000,
                        seq=2,
                    )
                )
                for mult in (1.05, 1.5, 3.0):
                    guardian.active_spread_multiplier = lambda _pid, m=mult: m  # type: ignore[method-assign]
                    wb = proxy._widen_price("HI-994", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, bid_c)
                    ws = proxy._widen_price("HI-994", Venue.KALSHI, OrderAction.SELL, OrderSide.YES, ask_c)
                    wno = proxy._widen_price("HI-994", Venue.KALSHI, OrderAction.BUY, OrderSide.NO, round(100.0 - ask_c, 1))
                    self.assertLess(wb, ask_c)
                    self.assertGreater(ws, bid_c)
                    self.assertLess(wno, round(100.0 - bid_c, 1))
        finally:
            store.close()

    def test_snew6_horizon_mismatch_and_05c_threshold(self) -> None:
        scanner = MarketAutoDiscoveryScanner()
        m_jan_feb = {
            "markets": [
                {
                    "ticker": "KXBTC-26JAN31-B95000T96000",
                    "event_ticker": "KXBTC-26JAN31",
                    "series_ticker": "KXBTC",
                    "strike_type": "between",
                    "floor_strike": 95000.0,
                    "cap_strike": 96000.0,
                    "yes_bid_dollars": "0.2000",
                    "yes_ask_dollars": "0.2100",
                },
                {
                    "ticker": "KXBTCD-26FEB28-A95000",
                    "event_ticker": "KXBTCD-26FEB28",
                    "series_ticker": "KXBTCD",
                    "strike_type": "greater",
                    "floor_strike": 95000.0,
                    "yes_bid_dollars": "0.7000",
                    "yes_ask_dollars": "0.7200",
                },
                {
                    "ticker": "KXBTCD-26FEB28-A96000",
                    "event_ticker": "KXBTCD-26FEB28",
                    "series_ticker": "KXBTCD",
                    "strike_type": "greater",
                    "floor_strike": 96000.0,
                    "yes_bid_dollars": "0.2000",
                    "yes_ask_dollars": "0.2200",
                },
            ]
        }
        self.assertEqual(len(scanner.scan_al08_opportunities(m_jan_feb)["s_new_6_range_parity"]), 0)

        def _mk_thresh(ya_r_dollars: str) -> dict:
            return {
                "markets": [
                    {
                        "ticker": "KXBTC-26NOV29-B95000T96000",
                        "event_ticker": "KXBTC-26NOV29",
                        "series_ticker": "KXBTC",
                        "strike_type": "between",
                        "floor_strike": 95000.0,
                        "cap_strike": 96000.0,
                        "yes_bid_dollars": "0.0900",
                        "yes_ask_dollars": ya_r_dollars,
                    },
                    {
                        "ticker": "KXBTCD-26NOV29-A95000",
                        "event_ticker": "KXBTCD-26NOV29",
                        "series_ticker": "KXBTCD",
                        "strike_type": "greater",
                        "floor_strike": 95000.0,
                        "yes_bid_dollars": "0.3400",
                        "yes_ask_dollars": "0.3600",
                    },
                    {
                        "ticker": "KXBTCD-26NOV29-A96000",
                        "event_ticker": "KXBTCD-26NOV29",
                        "series_ticker": "KXBTCD",
                        "strike_type": "greater",
                        "floor_strike": 96000.0,
                        "yes_bid_dollars": "0.1800",
                        "yes_ask_dollars": "0.2000",
                    },
                ]
            }

        self.assertEqual(len(scanner.scan_al08_opportunities(_mk_thresh("0.1010"))["s_new_6_range_parity"]), 1)
        self.assertEqual(len(scanner.scan_al08_opportunities(_mk_thresh("0.1020"))["s_new_6_range_parity"]), 0)

    def test_al08_live_scanner_skips_resolved_bus_leg_and_finalized_market(self) -> None:
        """
        Regression: resolved bus legs (`sm.resolution is not None`) and settled/finalized
        markets in `scan_al08_opportunities` MUST NOT be surfaced as active AL-08 signals.
        """
        bus = UnifiedEventBus()
        for tkr, ev_t, ser_t, st_type, fl, cp, bids, asks in [
            ("KXBTC-26NOV29-B95000T96000", "KXBTC-26NOV29", "KXBTC", "between", 95000.0, 96000.0, ((26.0, 50.0),), ((27.0, 50.0),)),
            ("KXBTCD-26NOV29-A95000", "KXBTCD-26NOV29", "KXBTCD", "greater", 95000.0, None, ((64.0, 50.0),), ((66.0, 50.0),)),
            ("KXBTCD-26NOV29-A96000", "KXBTCD-26NOV29", "KXBTCD", "greater", 96000.0, None, ((28.0, 50.0),), ((30.0, 50.0),)),
        ]:
            inst = MarketInstrument(
                market_id=tkr,
                kalshi_ticker=tkr,
                title=tkr,
                category="CRYPTO",
                strike_floor=fl,
                strike_cap=cp,
                strike_type=st_type,
                close_ts_ms=1_795_989_600_000,
                event_ticker=ev_t,
                series_ticker=ser_t,
            )
            sm = SingleMarketState(inst)
            sm.book.apply_snapshot(
                L2SnapshotEvent(
                    pair_id=tkr,
                    venue=Venue.KALSHI,
                    yes_bids=bids,
                    yes_asks=asks,
                    exchange_ts_ms=1_795_900_000_000,
                    recv_ns=1_795_900_000_000_000_000,
                    seq=1,
                )
            )
            bus.register_market(sm)

        bus.single_markets["KXBTCD-26NOV29-A95000"].resolution = ResolutionEvent(
            pair_id="KXBTCD-26NOV29-A95000",
            venue=Venue.KALSHI,
            outcome_yes=1,
            close_ts_ms=1_795_900_001_000,
            settlement_ts_ms=1_795_900_001_000,
            recv_ns=1_795_900_001_000_000_000,
        )
        snap = build_al08_live_scanner_snapshot(bus=bus)
        self.assertEqual(snap["summary"]["s_new_6_count"], 0)

        scanner = MarketAutoDiscoveryScanner()
        finalized_payload = {
            "markets": [
                {
                    "ticker": "KXBTC-26NOV29-B95000T96000",
                    "event_ticker": "KXBTC-26NOV29",
                    "series_ticker": "KXBTC",
                    "status": "finalized",
                    "strike_type": "between",
                    "floor_strike": 95000.0,
                    "cap_strike": 96000.0,
                    "yes_bid_dollars": "0.1000",
                    "yes_ask_dollars": "0.1200",
                },
                {
                    "ticker": "KXBTCD-26NOV29-A95000",
                    "event_ticker": "KXBTCD-26NOV29",
                    "series_ticker": "KXBTCD",
                    "status": "open",
                    "strike_type": "greater",
                    "floor_strike": 95000.0,
                    "yes_bid_dollars": "0.6400",
                    "yes_ask_dollars": "0.6600",
                },
                {
                    "ticker": "KXBTCD-26NOV29-A96000",
                    "event_ticker": "KXBTCD-26NOV29",
                    "series_ticker": "KXBTCD",
                    "status": "open",
                    "strike_type": "greater",
                    "floor_strike": 96000.0,
                    "yes_bid_dollars": "0.2000",
                    "yes_ask_dollars": "0.2200",
                },
            ]
        }
        res_fin = scanner.scan_al08_opportunities(finalized_payload)
        self.assertEqual(len(res_fin["s_new_6_range_parity"]), 0)

    def test_kalshi_alpha_parlays_cache_isolation(self) -> None:
        bus = UnifiedEventBus()
        ledger = LedgerStore(Path(":memory:"))
        try:
            app = create_cockpit_app(bus=bus, ledger=ledger, ui_html_path=REPO_ROOT / "ui" / "index.html")
            with TestClient(app) as client:
                r1 = client.get("/api/kalshi-alpha-parlays")
                self.assertEqual(r1.status_code, 200)
                d1 = r1.json()
                orig_bankroll = d1["bankroll_usd"]
                d1["bankroll_usd"] = 999999.0
                d1["net_new_strategies"].append("CORRUPTED")
                d1["live_scanners"]["source"] = "CORRUPTED"

                r2 = client.get("/api/kalshi-alpha-parlays")
                d2 = r2.json()
                self.assertEqual(d2["bankroll_usd"], orig_bankroll)
                self.assertNotIn("CORRUPTED", d2["net_new_strategies"])
                self.assertEqual(d2["live_scanners"]["source"], "offline_benchmark")
        finally:
            ledger.close()


class TestChallengerDx01AndOracles(unittest.TestCase):
    def test_dx01_loader_security_and_isolation(self) -> None:
        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            portfolio = PortfolioLedger(store, initial_cash_usd=1000.0)
            broker = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
            broker.attach_to_bus()
            guardian = RiskGuardian(broker, bus, portfolio, limits=RiskLimits.for_bankroll(1000.0))
            guardian.attach_to_bus()

            with tempfile.TemporaryDirectory() as tmp:
                pods_dir = Path(tmp) / "custom"
                pods_dir.mkdir()
                outside = Path(tmp) / "outside.py"
                outside.write_text("", encoding="utf-8")

                (pods_dir / "oversized.py").write_text("# " + ("A" * (MAX_CUSTOM_POD_FILE_BYTES + 10)), encoding="utf-8")
                (pods_dir / "syntax_bad.py").write_text("def broken(:\n", encoding="utf-8")
                (pods_dir / "collide.py").write_text(
                    "class C1:\n    STRATEGY_ID='POD1_COUNTER_SLATE'\n    def __init__(self,b,p): pass\n    def on_event(self,e,s): pass\n"
                    "class C2:\n    STRATEGY_ID='al08_test'\n    def __init__(self,b,p): pass\n    def on_event(self,e,s): pass\n",
                    encoding="utf-8",
                )
                (pods_dir / "trav.py").write_text(
                    "class T:\n    STRATEGY_ID='TRAV_1'\n    def __init__(self,b,p): pass\n    def on_event(self,e,s): pass\n",
                    encoding="utf-8",
                )

                orig_resolve = Path.resolve

                def _fake_resolve(self_p: Path, *a: object, **kw: object) -> Path:
                    if self_p.name == "trav.py":
                        return outside
                    return orig_resolve(self_p, *a, **kw)  # type: ignore[arg-type]

                with patch.object(Path, "resolve", _fake_resolve):
                    res = discover_and_instantiate_custom_pods(guardian, portfolio, pods_dir)

                self.assertEqual(len(res.adapters), 0)
                self.assertTrue(any("path traversal" in e.lower() for e in res.errors))
                self.assertTrue(any("exceeds" in e.lower() for e in res.errors))
                self.assertTrue(any("syntaxerror" in e.lower() for e in res.errors))
                self.assertTrue(any("collides" in e.lower() for e in res.errors))
                self.assertGreaterEqual(len(inspect_custom_pods_metadata(pods_dir)), 1)
        finally:
            store.close()

    def test_tsa_negative_passenger_count_does_not_promote_prior_year(self) -> None:
        """
        Regression: if current-day TSA column (`row[1]`) is negative, `parse_tsa_passenger_html`
        MUST NOT skip it and silently promote `prior_year_passengers` (`row[2]`) to `passengers`.
        """
        html = "<table><tr><td>12/01/2026</td><td>-2,500,000</td><td>2,400,000</td></tr></table>"
        rows = lo.parse_tsa_passenger_html(html)
        self.assertEqual(rows, [])

    def test_oracles_ssrf_redirects_and_zero_lookahead(self) -> None:
        async def _run() -> None:
            for code in (301, 302, 307, 308):
                transport = httpx.MockTransport(
                    lambda req, sc=code: httpx.Response(sc, headers={"Location": "https://169.254.169.254/latest/meta-data/"})
                )
                async with httpx.AsyncClient(transport=transport) as client:
                    poller = lo.LiveOraclePoller(bus=UnifiedEventBus(), http_client=client)
                    with self.assertRaises(PermissionError):
                        await poller.poll_tsa_passengers_once("TSA-1")

            xt_transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"handle": "elonmusk", "current_count": 42, "observed_ts_ms": 2_000_000_000_000},
                )
            )
            async with httpx.AsyncClient(transport=xt_transport) as client:
                poller = lo.LiveOraclePoller(bus=UnifiedEventBus(), http_client=client)
                evs = await poller.poll_xtracker_once("XT-1", "elonmusk", now_ms=1_795_900_000_000)
                self.assertGreaterEqual(evs[0].published_ts_ms, evs[0].observed_ts_ms)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
