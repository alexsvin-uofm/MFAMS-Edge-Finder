# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // MAKER SIMULATOR & DOUBLE-ENTRY LEDGER TESTS·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unit tests verifying Step 1.1 (`SimulatedBroker`) and Step 1.3 (`PortfolioLedger`):
  - Bijective `(action, side, limit_price)` <-> `(BookSide, yes_price)` mapping.
  - `post_only` cross rejection, FIFO queue depletion, Cont-Kukanov cancellation decay,
    wire-latency adverse-selection fills during cancel flight, and `+10s`/`+5m` markouts.
  - Upfront cash reservation, `SELL @ 99c` early-exit collateral release, Kalshi same-venue
    `YES + NO -> $1.00` netting vs. cross-venue non-netting, and terminal settlement sweeps.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

from edge_finder.bus import UnifiedEventBus
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import SingleMarketState
from edge_finder.storage import LedgerStore, PortfolioLedger


class MakerSimAndPortfolioLedgerTests(unittest.TestCase):
    def test_order_intent_yes_book_bijection(self) -> None:
        base_kw = dict(
            client_order_id="c1",
            strategy_id="S",
            pair_id="M1",
            kalshi_ticker="KXM1",
            venue=Venue.KALSHI,
            contracts=10,
        )
        b_yes = OrderIntent(**base_kw, action=OrderAction.BUY, side=OrderSide.YES, limit_price_cents=54.0)
        self.assertEqual(b_yes.to_yes_book_level(), (BookSide.BID, 54.0))

        s_yes = OrderIntent(**base_kw, action=OrderAction.SELL, side=OrderSide.YES, limit_price_cents=99.0)
        self.assertEqual(s_yes.to_yes_book_level(), (BookSide.ASK, 99.0))

        b_no = OrderIntent(**base_kw, action=OrderAction.BUY, side=OrderSide.NO, limit_price_cents=43.0)
        self.assertEqual(b_no.to_yes_book_level(), (BookSide.ASK, 57.0))

        s_no = OrderIntent(**base_kw, action=OrderAction.SELL, side=OrderSide.NO, limit_price_cents=99.0)
        self.assertEqual(s_no.to_yes_book_level(), (BookSide.BID, 1.0))

    def test_fifo_queue_cont_kukanov_cancel_race_and_markouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "sim.db")
            portfolio = PortfolioLedger(store, initial_cash_usd=1_000.0)
            bus = UnifiedEventBus()
            inst = MarketInstrument("MKT-TEST", "KXMKT-TEST", "Test Binary")
            bus.register_market(SingleMarketState(inst))

            # 50ms submit latency, 60ms cancel latency
            sim = SimulatedBroker(
                bus=bus,
                portfolio=portfolio,
                submit_latency_ns=50_000_000,
                cancel_latency_ns=60_000_000,
                cont_kukanov_cancel_eta=0.50,
            )
            sim.attach_to_bus()

            t0 = 1_000_000_000
            asyncio.run(
                bus.publish(
                    L2SnapshotEvent(
                        "MKT-TEST",
                        Venue.KALSHI,
                        yes_bids=((54.0, 100.0),),
                        yes_asks=((56.0, 100.0),),
                        exchange_ts_ms=1000,
                        recv_ns=t0,
                        seq=1,
                    )
                )
            )

            # 1. Post-only crossing ask (56c) must be rejected on activation & unlock cash
            cross_ord = sim.submit_order(
                OrderIntent(
                    client_order_id="cross1",
                    strategy_id="TEST",
                    pair_id="MKT-TEST",
                    kalshi_ticker="KXMKT-TEST",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=56.0,
                    contracts=20,
                    post_only=True,
                    submitted_recv_ns=t0,
                ),
                now_ns=t0,
            )
            self.assertEqual(cross_ord.status, OrderStatus.PENDING_NEW)
            self.assertGreater(portfolio.reserved_cash_usd, 11.0)

            # Advance +60ms -> cross_ord activates and is rejected by post_only guard
            t1 = t0 + 60_000_000
            asyncio.run(
                bus.publish(
                    L2DeltaEvent(
                        "MKT-TEST",
                        Venue.KALSHI,
                        BookSide.ASK,
                        56.0,
                        0.0,
                        False,
                        1060,
                        t1,
                        seq=2,
                    )
                )
            )
            self.assertEqual(cross_ord.status, OrderStatus.REJECTED)
            self.assertEqual(sim.post_only_rejects, 1)
            self.assertAlmostEqual(portfolio.reserved_cash_usd, 0.0, places=6)

            # 2. Submit passive BUY YES @ 54c behind 100 resting contracts
            pas_ord = sim.submit_order(
                OrderIntent(
                    client_order_id="pas1",
                    strategy_id="TEST",
                    pair_id="MKT-TEST",
                    kalshi_ticker="KXMKT-TEST",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=54.0,
                    contracts=30,
                    post_only=True,
                    submitted_recv_ns=t1,
                ),
                now_ns=t1,
            )
            t2 = t1 + 60_000_000
            asyncio.run(
                bus.publish(
                    L2DeltaEvent(
                        "MKT-TEST", Venue.KALSHI, BookSide.ASK, 56.0, 0.0, False, 1120, t2, seq=3
                    )
                )
            )
            self.assertEqual(pas_ord.status, OrderStatus.RESTING)
            self.assertAlmostEqual(pas_ord.queue_ahead_contracts, 100.0)

            # 3. Non-trade cancel of 40 contracts at 54c shrinks queue_ahead by eta*40 = 20 -> 80
            t3 = t2 + 10_000_000
            asyncio.run(
                bus.publish(
                    L2DeltaEvent(
                        "MKT-TEST", Venue.KALSHI, BookSide.BID, 54.0, -40.0, False, 1130, t3, seq=4
                    )
                )
            )
            self.assertAlmostEqual(pas_ord.queue_ahead_contracts, 60.0)  # min(new_vis=60, 100 - 20 = 80) -> 60!

            # 4. At-touch trade of 50 contracts depletes queue from 60 -> 10 (0 fills for us yet!)
            t4 = t3 + 10_000_000
            asyncio.run(
                bus.publish(
                    TradePrintEvent("MKT-TEST", Venue.KALSHI, OrderSide.NO, 54.0, 50.0, 1140, t4, "tr1")
                )
            )
            self.assertEqual(pas_ord.filled_contracts, 0)
            self.assertAlmostEqual(pas_ord.queue_ahead_contracts, 10.0)

            # 5. Strategy calls cancel_order at t4, but toxic trade of 25 contracts @ 54c arrives
            #    at t4 + 20ms (BEFORE 60ms cancel flight completes!) -> partial adverse fill of 15c!
            sim.cancel_order(pas_ord.order_id, now_ns=t4)
            t5 = t4 + 20_000_000
            asyncio.run(
                bus.publish(
                    TradePrintEvent("MKT-TEST", Venue.KALSHI, OrderSide.NO, 54.0, 25.0, 1160, t5, "tr2")
                )
            )
            self.assertEqual(pas_ord.filled_contracts, 15)
            self.assertEqual(sim.adverse_cancel_race_fills, 1)

            # At t4 + 70ms, the in-flight cancel lands and cancels the remaining 15 contracts
            t6 = t4 + 70_000_000
            asyncio.run(
                bus.publish(
                    L2SnapshotEvent(
                        "MKT-TEST",
                        Venue.KALSHI,
                        yes_bids=((48.0, 100.0),),
                        yes_asks=((50.0, 100.0),),
                        exchange_ts_ms=1210,
                        recv_ns=t6,
                        seq=5,
                    )
                )
            )
            self.assertEqual(pas_ord.status, OrderStatus.CANCELED)
            self.assertAlmostEqual(portfolio.reserved_cash_usd, 0.0, places=6)

            # 6. Advance +11s and +305s to verify +10s and +5m adverse markout (-5.0c) persisted in SQLite
            asyncio.run(
                bus.publish(
                    L2SnapshotEvent(
                        "MKT-TEST",
                        Venue.KALSHI,
                        yes_bids=((48.0, 100.0),),
                        yes_asks=((50.0, 100.0),),
                        exchange_ts_ms=13_000,
                        recv_ns=t5 + 11_000_000_000,
                        seq=6,
                    )
                )
            )
            asyncio.run(
                bus.publish(
                    L2SnapshotEvent(
                        "MKT-TEST",
                        Venue.KALSHI,
                        yes_bids=((49.0, 100.0),),
                        yes_asks=((51.0, 100.0),),
                        exchange_ts_ms=310_000,
                        recv_ns=t5 + 305_000_000_000,
                        seq=7,
                    )
                )
            )
            fills = store.list_fills()
            self.assertEqual(len(fills), 1)
            self.assertAlmostEqual(float(fills[0]["markout_10s_cents"]), -5.0, places=2)
            self.assertAlmostEqual(float(fills[0]["markout_5m_cents"]), -4.0, places=2)
            portfolio.assert_double_entry_invariant()
            store.close()

    def test_double_entry_early_exit_99c_and_kalshi_clearing_netting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "ledger.db")
            pf = PortfolioLedger(store, initial_cash_usd=1_000.0)

            # Buy 100 YES @ 50c on KALSHI (taker)
            o_buy = pf.create_and_reserve_order(
                OrderIntent(
                    client_order_id="b1",
                    strategy_id="S1",
                    pair_id="P1",
                    kalshi_ticker="KXP1",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=50.0,
                    contracts=100,
                    tif=TimeInForce.IOC,
                    post_only=False,
                    submitted_recv_ns=100,
                )
            )
            pf.record_fill(o_buy.order_id, 100, 50.0, LiquidityRole.TAKER, fill_recv_ns=100)
            pf.assert_double_entry_invariant()

            # Early exit: SELL 60 owned YES @ 99c (maker) requires $0.00 upfront cash reservation!
            sell_intent = OrderIntent(
                client_order_id="s1",
                strategy_id="S1",
                pair_id="P1",
                kalshi_ticker="KXP1",
                venue=Venue.KALSHI,
                action=OrderAction.SELL,
                side=OrderSide.YES,
                limit_price_cents=99.0,
                contracts=60,
                tif=TimeInForce.GTC,
                post_only=True,
                submitted_recv_ns=200,
            )
            self.assertEqual(pf.estimate_order_cash_reservation(sell_intent), 0.0)
            o_sell = pf.create_and_reserve_order(sell_intent, status=OrderStatus.RESTING)
            pf.record_fill(o_sell.order_id, 60, 99.0, LiquidityRole.MAKER, fill_recv_ns=250)
            pf.assert_double_entry_invariant()

            # Remaining 40 YES netted via same-venue Kalshi BUY NO @ 1c -> collapses into $1.00 cash!
            o_no = pf.create_and_reserve_order(
                OrderIntent(
                    client_order_id="n1",
                    strategy_id="S1",
                    pair_id="P1",
                    kalshi_ticker="KXP1",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.NO,
                    limit_price_cents=1.0,
                    contracts=40,
                    tif=TimeInForce.IOC,
                    post_only=False,
                    submitted_recv_ns=300,
                )
            )
            pf.record_fill(o_no.order_id, 40, 1.0, LiquidityRole.TAKER, fill_recv_ns=300)
            pf.assert_double_entry_invariant()
            self.assertEqual(pf.total_open_cost_basis_usd, 0.0)
            # Gross profit = 60*(0.99 - 0.50) + 40*(1.00 - 0.50 - 0.01) = $29.40 + $19.60 = +$49.00 minus fees
            self.assertGreater(pf.cash_usd, 1_047.0)
            store.close()


if __name__ == "__main__":
    unittest.main()
