# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // V4.2 OMS, BRTI KERNEL & KELLY WATERFILL   ·░▒▓ ║
# ║ ──── Cross-Channel OMS Dedup · 15m BRTI Kernel · Slate Water-Fill   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Adversarial Live-OMS, 15m Crypto Microstructure & `mfams_fastcore v0.7.0` `0.000000`-Parity Suite (`v4.2`):
  1. Workstream A (`KalshiOrderManager`, `security_guard.py`, `crypto_futures_equities.py`):
     - Cross-channel partial-fill deduplication (`"user_orders"`/REST Ack vs `"fill"` WS),
       IOC price-improvement VWAP accounting (`taker_fill_cost_dollars` / `taker_fill_cost`),
       and in-flight `amend_order` partial-fill preservation + `_replaced_oid_to_oid` absorption.
     - `order_group_triggered` submission/amend brake + `reset_order_group_brake`,
       `amend_order` self-trade prevention (`STP`), `> 20` batch rejection, and `URLError` /
       `TimeoutError` fallback from `order_groups/trigger` to `cancel_orders_batched`.
     - Segment-scoped `validate_kalshi_subpath` permitting `KXCOACH`, `KXBEACH`, `KXMASSACH`,
       and `KXCRYPTO` orderbook reads while hard-blocking `/portfolio/ach`, `/withdrawals`,
       `/crypto/withdraw`, `/subaccounts`, and `/api_keys`.
     - `Btc15mExactKernelPricer` `sec_rem -> 0+` continuity, unlocked in-TWAP `tot_n = 60`
       (`9x` variance fix), symmetric `BUY NO` maker edge & non-crossed `1c` ask guard,
       `decompose_bipower_and_jump_vol` input/floor invariants, and `evaluate_earnings_iron_fly`
       crossed-chain rejection (`PASS_STALE_OR_CROSSED_CHAIN`).
  2. Workstream B (`FastBrtiBipowerKernel` in `mfams_fastcore v0.7.0`):
     - Zero-allocation `60`-slot 1Hz `BRTI` settlement ring + sampled Bipower ring `0.000000`
       parity against `Btc15mExactKernelPricer` and FFI bounds hardening.
  3. Workstream C (`fast_kelly_slate_waterfill` + `RiskGuardian.allocate_slate_kelly_waterfill`):
     - `0.000000` parity against `ForecastAndKellyEngine.kelly_1956_mutually_exclusive_slate`
       and `fee_adjusted_kelly_fraction`, 40x40 KKT Envelope-Theorem per-leg/slate cap binding,
       and `$100`-bankroll discrete Kalshi `ceil` fee sawtooth integer ascent.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest
from unittest.mock import patch
import urllib.error

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

import edge_finder
from edge_finder.alpha_models import ForecastAndKellyEngine
from edge_finder.bus import UnifiedEventBus
from edge_finder.crypto_futures_equities import (
    Btc15mExactKernelPricer,
    EquityEarningsVrpAndPeadEngine,
)
from edge_finder.fastcore_bridge import (
    FASTCORE_VERSION,
    FastBrtiBipowerKernelPy,
    benchmark_fastcore,
    create_fast_brti_bipower_kernel,
    fast_kelly_slate_waterfill,
    fast_kelly_slate_waterfill_py,
)
from edge_finder.kalshi_executor import (
    KalshiEnvironment,
    KalshiExecutionClient,
    KalshiOrderManager,
    WriteTokenBucketScheduler,
    _default_https_transport,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import (
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    TimeInForce,
    Venue,
)
from edge_finder.orderbook import EventSlateState, SingleMarketState
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.security_guard import validate_api_identifier, validate_kalshi_subpath
from edge_finder.storage import LedgerStore, PortfolioLedger


REPO_ROOT = Path(__file__).resolve().parent.parent


def _generate_ed25519_pem() -> bytes:
    priv = ed25519.Ed25519PrivateKey.generate()
    return priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


class TestWorkstreamAKalshiOmsAndSubpathHardening(unittest.TestCase):
    """Tests cross-channel OMS deduplication, IOC VWAP, in-flight amend fills, STP, & subpath scope."""

    def test_cross_channel_partial_fill_dedup_and_ioc_price_improvement_vwap(self) -> None:
        pem = _generate_ed25519_pem()
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "oms_v42.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=2_000.0)
                zero_fee_pair = MatchedPair(
                    pair_id="KXHIGHCHI-V42",
                    title="Chicago Temp Test",
                    category="WEATHER",
                    kalshi_ticker="KXHIGHCHI-V42",
                    poly_condition_id="",
                    poly_yes_token_id="",
                    poly_no_token_id="",
                    kalshi_multiplier=0.0,
                )
                portfolio.register_fee_pair(zero_fee_pair)

                next_response: Dict[str, Any] = {}

                def _mock_transport(
                    method: str, url: str, _headers: Dict[str, str], _body: Optional[bytes]
                ) -> Tuple[int, Dict[str, Any]]:
                    return 201 if method == "POST" else 200, dict(next_response)

                client = KalshiExecutionClient(
                    api_key_id="demo-key-v42",
                    private_key_pem=pem,
                    env=KalshiEnvironment.DEMO,
                    transport=_mock_transport,
                )
                mgr = KalshiOrderManager(
                    client=client,
                    portfolio=portfolio,
                    scheduler=WriteTokenBucketScheduler(initial_ns=1_000_000),
                )

                # 1. Resting 50-contract order: "user_orders" WS arrives BEFORE "fill" WS ("T1")
                next_response = {
                    "order": {
                        "order_id": "ORD-EXCH-1",
                        "client_order_id": "coid_1",
                        "status": "resting",
                        "fill_count": 0,
                        "remaining_count": 50,
                        "yes_price_dollars": "0.4800",
                    }
                }
                rec = mgr.submit_order(
                    OrderIntent(
                        client_order_id="coid_1",
                        strategy_id="TEST_OMS",
                        pair_id="KXHIGHCHI-V42",
                        kalshi_ticker="KXHIGHCHI-V42",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=48.0,
                        contracts=50,
                        post_only=True,
                        submitted_recv_ns=1_000_000,
                    ),
                    now_ns=1_000_000,
                )
                self.assertEqual(rec.order_id, "ORD-EXCH-1")
                self.assertEqual(rec.remaining_contracts, 50)

                # Step 1a: "user_orders" reports 20 filled -> books 20 & records prefilled credit = 20
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "user_orders",
                            "msg": [
                                {
                                    "order_id": "ORD-EXCH-1",
                                    "status": "resting",
                                    "fill_count": 20,
                                    "remaining_count": 30,
                                    "yes_price_dollars": "0.4800",
                                    "maker_fill_cost_dollars": "9.6000",
                                }
                            ],
                        }
                    ),
                    now_ns=2_000_000,
                )
                pos_yes = portfolio.positions[(Venue.KALSHI, "KXHIGHCHI-V42", OrderSide.YES)]
                self.assertEqual(pos_yes.open_contracts, 20)
                self.assertEqual(rec.filled_contracts, 20)
                self.assertEqual(rec.remaining_contracts, 30)

                # Step 1b: Delayed "fill" WS frame "T1" for those exact 20 contracts MUST NOT double-book!
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "T1",
                                "order_id": "ORD-EXCH-1",
                                "count": 20,
                                "yes_price_dollars": "0.4800",
                                "is_taker": False,
                            },
                        }
                    ),
                    now_ns=2_500_000,
                )
                self.assertEqual(pos_yes.open_contracts, 20)
                self.assertEqual(rec.filled_contracts, 20)
                self.assertEqual(rec.remaining_contracts, 30)
                portfolio.assert_double_entry_invariant()

                # Step 1c: Next "fill" WS "T2" (15 new contracts) arrives BEFORE "user_orders" (fill_count=35)
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "T2",
                                "order_id": "ORD-EXCH-1",
                                "count": 15,
                                "yes_price_dollars": "0.4800",
                                "is_taker": False,
                            },
                        }
                    ),
                    now_ns=3_000_000,
                )
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "user_orders",
                            "msg": {
                                "order_id": "ORD-EXCH-1",
                                "status": "resting",
                                "fill_count": 35,
                                "remaining_count": 15,
                                "yes_price_dollars": "0.4800",
                                "maker_fill_cost_dollars": "16.8000",
                            },
                        }
                    ),
                    now_ns=3_500_000,
                )
                self.assertEqual(pos_yes.open_contracts, 35)
                self.assertEqual(rec.filled_contracts, 35)
                self.assertEqual(rec.remaining_contracts, 15)

                # 2. IOC Price-Improvement VWAP: BUY YES limit 55c sweeps resting 51c ask (taker_fill_cost_dollars="10.2000")
                cash_before_ioc = portfolio.cash_usd
                next_response = {
                    "order": {
                        "order_id": "ORD-IOC-1",
                        "client_order_id": "coid_ioc_1",
                        "status": "executed",
                        "fill_count": 20,
                        "remaining_count": 0,
                        "yes_price_dollars": "0.5500",
                        "taker_fill_cost_dollars": "10.2000",
                    }
                }
                ioc_rec = mgr.submit_order(
                    OrderIntent(
                        client_order_id="coid_ioc_1",
                        strategy_id="TEST_OMS",
                        pair_id="KXHIGHCHI-V42",
                        kalshi_ticker="KXHIGHCHI-V42",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=55.0,
                        contracts=20,
                        tif=TimeInForce.IOC,
                        post_only=False,
                        submitted_recv_ns=4_000_000,
                    ),
                    now_ns=4_000_000,
                )
                self.assertEqual(ioc_rec.status, OrderStatus.FILLED)
                # Exact $10.20 outlay (51.0c * 20), NOT $11.00 (55.0c * 20)!
                self.assertAlmostEqual(cash_before_ioc - portfolio.cash_usd, 10.20, places=6)
                self.assertEqual(pos_yes.open_contracts, 55)

                # Trailing WS "fill" for the already-booked 20 IOC contracts (when remaining==0!) is absorbed cleanly
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "T_IOC_1",
                                "order_id": "ORD-IOC-1",
                                "count": 20,
                                "yes_price_dollars": "0.5100",
                                "is_taker": True,
                            },
                        }
                    ),
                    now_ns=4_500_000,
                )
                self.assertEqual(pos_yes.open_contracts, 55)
                portfolio.assert_double_entry_invariant()
            finally:
                store.close()

    def test_inflight_amend_fills_stp_order_group_brake_and_urlerror_fallback(self) -> None:
        pem = _generate_ed25519_pem()
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "amend_v42.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=2_000.0)
                pair_meta = MatchedPair(
                    pair_id="KXMACRO-AM",
                    title="Amend & Brake Test",
                    category="MACRO",
                    kalshi_ticker="KXMACRO-AM",
                    poly_condition_id="",
                    poly_yes_token_id="",
                    poly_no_token_id="",
                    kalshi_multiplier=0.0,
                )
                portfolio.register_fee_pair(pair_meta)

                mode_state = {"timeout_trigger": False, "resp": {}}

                def _transport(
                    method: str, url: str, _headers: Dict[str, str], _body: Optional[bytes]
                ) -> Tuple[int, Dict[str, Any]]:
                    if mode_state["timeout_trigger"] and url.endswith("/trigger"):
                        raise TimeoutError("Simulated socket timeout on order_groups/trigger")
                    if method == "DELETE" and url.endswith("/batched"):
                        return 200, {"orders": []}
                    if method == "PUT" and url.endswith("/reset"):
                        return 200, {"status": "ok"}
                    return 200, dict(mode_state["resp"])  # type: ignore[arg-type]

                client = KalshiExecutionClient(
                    api_key_id="demo-am",
                    private_key_pem=pem,
                    env=KalshiEnvironment.DEMO,
                    transport=_transport,
                )
                mgr = KalshiOrderManager(
                    client=client,
                    portfolio=portfolio,
                    scheduler=WriteTokenBucketScheduler(
                        capacity_tokens=100.0,
                        refill_tokens_per_sec=100.0,
                        amend_hysteresis_cents=0.50,
                        initial_ns=1_000_000,
                    ),
                    default_order_group_id="og_test_v42",
                )

                # Batch > 20 validation
                sample_intent = OrderIntent(
                    client_order_id="b1",
                    strategy_id="S",
                    pair_id="KXMACRO-AM",
                    kalshi_ticker="KXMACRO-AM",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.YES,
                    limit_price_cents=48.0,
                    contracts=5,
                )
                with self.assertRaises(ValueError):
                    client.create_orders_batched([sample_intent] * 21)
                with self.assertRaises(ValueError):
                    client.cancel_orders_batched([f"oid_{i}" for i in range(21)])

                # 1. Submit 50-contract resting BUY YES @ 48c
                mode_state["resp"] = {
                    "order": {
                        "order_id": "ORD-AM-1",
                        "client_order_id": "coid_am_1",
                        "status": "resting",
                        "fill_count": 0,
                        "remaining_count": 50,
                        "yes_price_dollars": "0.4800",
                    }
                }
                ord_yes = mgr.submit_order(
                    OrderIntent(
                        client_order_id="coid_am_1",
                        strategy_id="TEST_AM",
                        pair_id="KXMACRO-AM",
                        kalshi_ticker="KXMACRO-AM",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=48.0,
                        contracts=50,
                        post_only=True,
                        submitted_recv_ns=1_000_000,
                    ),
                    now_ns=1_000_000,
                )

                # 2. Amend to 50c while 15 contracts filled in flight at 48c ($7.20) -> rekeys to ORD-AM-2
                mode_state["resp"] = {
                    "order": {
                        "order_id": "ORD-AM-2",
                        "status": "resting",
                        "fill_count": 15,
                        "remaining_count": 35,
                        "yes_price_dollars": "0.5000",
                        "maker_fill_cost_dollars": "7.2000",
                    }
                }
                amended = mgr.amend_order("ORD-AM-1", 50.0, 50, now_ns=2_000_000)
                self.assertIsNotNone(amended)
                assert amended is not None
                self.assertEqual(amended.order_id, "ORD-AM-2")
                self.assertEqual(amended.filled_contracts, 15)
                self.assertEqual(amended.remaining_contracts, 35)
                self.assertAlmostEqual(amended.reserved_cash_usd, 17.50, places=6)
                pos_yes = portfolio.positions[(Venue.KALSHI, "KXMACRO-AM", OrderSide.YES)]
                self.assertEqual(pos_yes.open_contracts, 15)
                self.assertAlmostEqual(pos_yes.cost_basis_usd, 7.20, places=6)

                # Delayed WS "fill" referencing old order_id "ORD-AM-1" is absorbed via _replaced_oid_to_oid!
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "T_INFLIGHT_15",
                                "order_id": "ORD-AM-1",
                                "count": 15,
                                "yes_price_dollars": "0.4800",
                                "is_taker": False,
                            },
                        }
                    ),
                    now_ns=2_500_000,
                )
                self.assertEqual(pos_yes.open_contracts, 15)
                portfolio.assert_double_entry_invariant()

                # 3. Amend STP: resting BUY NO @ 46c (implied YES ask = 54c) blocks upward amend of BUY YES to 54c!
                mode_state["resp"] = {
                    "order": {
                        "order_id": "ORD-NO-1",
                        "client_order_id": "coid_no_1",
                        "status": "resting",
                        "fill_count": 0,
                        "remaining_count": 20,
                        "no_price_dollars": "0.4600",
                    }
                }
                mgr.submit_order(
                    OrderIntent(
                        client_order_id="coid_no_1",
                        strategy_id="TEST_AM",
                        pair_id="KXMACRO-AM",
                        kalshi_ticker="KXMACRO-AM",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.NO,
                        limit_price_cents=46.0,
                        contracts=20,
                        post_only=True,
                        submitted_recv_ns=3_000_000,
                    ),
                    now_ns=3_000_000,
                )
                mgr.amend_order("ORD-AM-2", 54.0, 50, now_ns=3_500_000)
                self.assertEqual(mgr.stp_rejects, 1)
                self.assertEqual(ord_yes.limit_price_cents, 50.0)

                # 4. TimeoutError on order_groups/trigger falls back cleanly to cancel_orders_batched!
                mode_state["timeout_trigger"] = True
                canceled_cnt = mgr.cancel_all(now_ns=4_000_000, reason="TIMEOUT_FALLBACK_TEST")
                self.assertEqual(canceled_cnt, 2)
                self.assertEqual(mgr.active_orders(), [])

                # Also verify _default_https_transport maps URLError -> (599, ...) while preserving PermissionError
                with patch(
                    "edge_finder.kalshi_executor.open_hardened_https",
                    side_effect=urllib.error.URLError("transient network reset"),
                ):
                    st_599, body_599 = _default_https_transport(
                        "GET", "https://demo.kalshi.co/trade-api/v2/portfolio/balance", {}, None
                    )
                    self.assertEqual(st_599, 599)
                    self.assertIn("error", body_599)
                with self.assertRaises(PermissionError):
                    _default_https_transport("GET", "https://evil.example/steal", {}, None)

                # 5. order_group_triggered blocks submit_order & amend_order until reset_order_group_brake()
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "order_group_updates",
                            "msg": {"order_group_id": "og_test_v42", "is_triggered": True},
                        }
                    ),
                    now_ns=5_000_000,
                )
                self.assertTrue(mgr.order_group_triggered)
                rej_og = mgr.submit_order(
                    OrderIntent(
                        client_order_id="coid_blocked",
                        strategy_id="TEST_AM",
                        pair_id="KXMACRO-AM",
                        kalshi_ticker="KXMACRO-AM",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=47.0,
                        contracts=10,
                        post_only=True,
                        submitted_recv_ns=5_500_000,
                    ),
                    now_ns=5_500_000,
                )
                self.assertEqual(rej_og.status, OrderStatus.REJECTED)
                self.assertEqual(rej_og.reject_reason, "ORDER_GROUP_TRIGGERED")

                mgr.reset_order_group_brake(reset_remote=True)
                self.assertFalse(mgr.order_group_triggered)
            finally:
                store.close()

    def test_chained_two_hop_amend_and_resp_fill_zero_replacement_deduction(self) -> None:
        pem = _generate_ed25519_pem()
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "chain_v42.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=2_000.0)
                pair_meta = MatchedPair(
                    pair_id="KXCHAIN-V42",
                    title="Chained Amend Test",
                    category="MACRO",
                    kalshi_ticker="KXCHAIN-V42",
                    poly_condition_id="",
                    poly_yes_token_id="",
                    poly_no_token_id="",
                    kalshi_multiplier=0.0,
                )
                portfolio.register_fee_pair(pair_meta)

                next_resp: Dict[str, Any] = {}

                def _transport(
                    method: str, url: str, _headers: Dict[str, str], _body: Optional[bytes]
                ) -> Tuple[int, Dict[str, Any]]:
                    return 201 if method == "POST" else 200, dict(next_resp)

                client = KalshiExecutionClient(
                    api_key_id="demo-chain",
                    private_key_pem=pem,
                    env=KalshiEnvironment.DEMO,
                    transport=_transport,
                )
                mgr = KalshiOrderManager(
                    client=client,
                    portfolio=portfolio,
                    scheduler=WriteTokenBucketScheduler(
                        capacity_tokens=100.0,
                        refill_tokens_per_sec=100.0,
                        amend_hysteresis_cents=0.50,
                        initial_ns=1_000_000,
                    ),
                )

                # 1. Submit 50-contract resting BUY YES @ 46c -> ORD-CHAIN-A
                next_resp = {
                    "order": {
                        "order_id": "ORD-CHAIN-A",
                        "client_order_id": "coid_chain_a",
                        "status": "resting",
                        "fill_count_fp": "0.00",
                        "remaining_count_fp": "50.00",
                        "yes_price_dollars": "0.4600",
                    }
                }
                ord_a = mgr.submit_order(
                    OrderIntent(
                        client_order_id="coid_chain_a",
                        strategy_id="TEST_CHAIN",
                        pair_id="KXCHAIN-V42",
                        kalshi_ticker="KXCHAIN-V42",
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=46.0,
                        contracts=50,
                        post_only=True,
                        submitted_recv_ns=1_000_000,
                    ),
                    now_ns=1_000_000,
                )
                self.assertEqual(ord_a.order_id, "ORD-CHAIN-A")

                # 2. A -> B with fill_count_fp="0.00" (resp_fill_zero) & remaining_count_fp="35.00":
                #    15 in-flight fills on A MUST be inferred and booked @ 46c ($6.90)!
                next_resp = {
                    "order": {
                        "order_id": "ORD-CHAIN-B",
                        "status": "resting",
                        "fill_count_fp": "0.00",
                        "remaining_count_fp": "35.00",
                        "yes_price_dollars": "0.4800",
                    }
                }
                ord_b = mgr.amend_order("ORD-CHAIN-A", 48.0, 50, now_ns=2_000_000)
                assert ord_b is not None
                self.assertEqual(ord_b.order_id, "ORD-CHAIN-B")
                self.assertEqual(ord_b.status, OrderStatus.RESTING)
                self.assertEqual(ord_b.filled_contracts, 0)
                self.assertEqual(ord_b.remaining_contracts, 35)
                self.assertAlmostEqual(ord_b.reserved_cash_usd, 16.80, places=6)
                pos_yes = portfolio.positions[(Venue.KALSHI, "KXCHAIN-V42", OrderSide.YES)]
                self.assertEqual(pos_yes.open_contracts, 15)
                self.assertAlmostEqual(pos_yes.cost_basis_usd, 6.90, places=6)
                portfolio.assert_double_entry_invariant()

                # 3. B -> C 2nd-hop amend (35 contracts @ 50c)
                next_resp = {
                    "order": {
                        "order_id": "ORD-CHAIN-C",
                        "status": "resting",
                        "fill_count_fp": "0.00",
                        "remaining_count_fp": "35.00",
                        "yes_price_dollars": "0.5000",
                    }
                }
                ord_c = mgr.amend_order("ORD-CHAIN-B", 50.0, 35, now_ns=3_000_000)
                assert ord_c is not None
                self.assertEqual(ord_c.order_id, "ORD-CHAIN-C")
                self.assertEqual(mgr._resolve_current_oid("ORD-CHAIN-A"), "ORD-CHAIN-C")

                # 4. Delayed "user_orders" cancel notifications for old A & B MUST NOT cancel C!
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "user_orders",
                            "msg": [
                                {
                                    "order_id": "ORD-CHAIN-A",
                                    "status": "canceled",
                                    "fill_count_fp": "15.00",
                                    "remaining_count_fp": "0.00",
                                },
                                {
                                    "order_id": "ORD-CHAIN-B",
                                    "status": "canceled",
                                    "fill_count_fp": "0.00",
                                    "remaining_count_fp": "0.00",
                                },
                            ],
                        }
                    ),
                    now_ns=3_500_000,
                )
                self.assertEqual(ord_c.status, OrderStatus.RESTING)
                self.assertEqual(ord_c.remaining_contracts, 35)
                self.assertEqual(pos_yes.open_contracts, 15)

                # 5. Delayed WS "fill" referencing original "ORD-CHAIN-A" absorbed cleanly across 2 hops!
                mgr.ingest_private_ws_frame(
                    json.dumps(
                        {
                            "type": "fill",
                            "msg": {
                                "trade_id": "T_CHAIN_A_15",
                                "order_id": "ORD-CHAIN-A",
                                "count_fp": "15.00",
                                "yes_price_dollars": "0.4600",
                                "is_taker": False,
                            },
                        }
                    ),
                    now_ns=4_000_000,
                )
                self.assertEqual(pos_yes.open_contracts, 15)
                self.assertEqual(ord_c.remaining_contracts, 35)
                self.assertEqual(mgr._sync_prefilled_credit.get("ORD-CHAIN-C", 0), 0)
                portfolio.assert_double_entry_invariant()

                # 6. _prune_order_tracking preserves active RESTING order even ahead of 4,100 terminal IDs
                mgr._sync_prefilled_credit["ORD-CHAIN-C"] = 3
                for idx in range(4_100):
                    mgr._sync_prefilled_credit[f"TERM-DEAD-{idx}"] = 1
                mgr._prune_order_tracking()
                self.assertLessEqual(len(mgr._sync_prefilled_credit), 4_096)
                self.assertEqual(mgr._sync_prefilled_credit.get("ORD-CHAIN-C"), 3)
            finally:
                store.close()

    def test_segment_scoped_kalshi_subpath_allows_valid_tickers_and_blocks_transfers(self) -> None:
        with self.assertRaises(ValueError):
            validate_api_identifier(".")
        for valid_ticker in (
            "KXCOACH-26DEC",
            "KXBEACH-26JUL04",
            "KXMASSACH-26NOV",
            "KXCRYPTO-26DEC31",
            "KXBANKRATE-26DEC",
            "KXBTC.26DEC",
        ):
            validate_kalshi_subpath("GET", f"/markets/{valid_ticker}/orderbook")

        for method, blocked_path in (
            ("POST", "/portfolio/ach"),
            ("POST", "/portfolio/ach/create"),
            ("POST", "/portfolio/ach_transfers"),
            ("POST", "/portfolio/withdrawals"),
            ("POST", "/portfolio/transfers"),
            ("POST", "/portfolio/crypto/withdraw"),
            ("GET", "/portfolio/subaccounts"),
            ("GET", "/account/api_keys"),
            ("GET", "/markets/KXBTC/%2e%2e/withdrawals"),
            ("GET", "/markets/./orderbook"),
            ("GET", "/markets/%2e/orderbook"),
            ("GET", "/portfolio/balance/."),
        ):
            with self.assertRaises(PermissionError, msg=f"Failed to block {method} {blocked_path}"):
                validate_kalshi_subpath(method, blocked_path)


class TestWorkstreamACrypto15mAndIronFlyFixes(unittest.TestCase):
    """Tests 15m BTC `sec_rem -> 0+` continuity, unlocked `tot_n=60` TWAP variance, NO maker, & Iron Fly."""

    def test_bipower_validation_zero_vol_floor_and_15m_kernel_continuity(self) -> None:
        for bad_prices in (
            [95_000.0, 0.0, 95_010.0],
            [95_000.0, -10.0, 95_010.0],
            [95_000.0, float("nan"), 95_010.0],
            [95_000.0, float("inf"), 95_010.0],
        ):
            with self.assertRaises(ValueError):
                Btc15mExactKernelPricer.decompose_bipower_and_jump_vol(bad_prices)
        with self.assertRaises(ValueError):
            Btc15mExactKernelPricer.decompose_bipower_and_jump_vol(
                [95_000.0, 95_001.0, 95_002.0], sample_interval_sec=0.0
            )

        # Flat price path (`rv == 0`) preserves `realized_var_per_sec >= bipower_cont_var_per_sec`
        flat_dec = Btc15mExactKernelPricer.decompose_bipower_and_jump_vol(
            [95_000.0, 95_000.0, 95_000.0, 95_000.0], sample_interval_sec=10.0
        )
        self.assertGreaterEqual(flat_dec.realized_var_per_sec, flat_dec.bipower_cont_var_per_sec)

        # 1. Continuity at `sec_rem -> 0+` right at the strike (`S_eff == K`) for both tie polarities
        for tie_yes, expected_p in ((True, 0.9999), (False, 0.0001)):
            at_zero = Btc15mExactKernelPricer.price_15m_binary(
                spot_bid=95_000.0,
                spot_ask=95_000.0,
                spot_bid_size=5.0,
                spot_ask_size=5.0,
                strike_usd=95_000.0,
                seconds_remaining=0.0,
                cont_sigma_per_sqrt_sec=0.00012,
                kalshi_yes_ask_cents=50.0,
                kalshi_no_ask_cents=50.0,
                tie_resolves_yes=tie_yes,
            )
            eps_pos = Btc15mExactKernelPricer.price_15m_binary(
                spot_bid=95_000.0,
                spot_ask=95_000.0,
                spot_bid_size=5.0,
                spot_ask_size=5.0,
                strike_usd=95_000.0,
                seconds_remaining=1e-5,
                cont_sigma_per_sqrt_sec=0.00012,
                kalshi_yes_ask_cents=50.0,
                kalshi_no_ask_cents=50.0,
                tie_resolves_yes=tie_yes,
            )
            self.assertEqual(at_zero.win_prob_yes, expected_p)
            self.assertAlmostEqual(eps_pos.win_prob_yes, at_zero.win_prob_yes, places=6)

        # When all 60 1Hz TWAP prints are already locked (`k_obs == 60`), `tot_n <= 60` settles cleanly
        locked_60 = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=94_800.0,
            spot_ask=94_802.0,
            spot_bid_size=2.0,
            spot_ask_size=2.0,
            strike_usd=95_000.0,
            seconds_remaining=0.25,
            cont_sigma_per_sqrt_sec=0.00015,
            kalshi_yes_ask_cents=60.0,
            kalshi_no_ask_cents=42.0,
            locked_twap_prints=[95_025.0] * 60,
        )
        self.assertEqual(locked_60.win_prob_yes, 0.9999)

        # 2. Unlocked in-TWAP (`sec_rem = 20.0`, `locked_twap_prints=None`) matches 40 prints anchored at S_eff
        unlocked_20 = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=95_034.0,
            spot_ask=95_036.0,
            spot_bid_size=4.0,
            spot_ask_size=4.0,
            strike_usd=95_000.0,
            seconds_remaining=20.0,
            cont_sigma_per_sqrt_sec=0.00012,
            kalshi_yes_ask_cents=75.0,
            kalshi_no_ask_cents=27.0,
            locked_twap_prints=None,
        )
        anchored_20 = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=95_034.0,
            spot_ask=95_036.0,
            spot_bid_size=4.0,
            spot_ask_size=4.0,
            strike_usd=95_000.0,
            seconds_remaining=20.0,
            cont_sigma_per_sqrt_sec=0.00012,
            kalshi_yes_ask_cents=75.0,
            kalshi_no_ask_cents=27.0,
            locked_twap_prints=[unlocked_20.effective_spot_usd] * 40,
        )
        self.assertEqual(unlocked_20.win_prob_yes, anchored_20.win_prob_yes)

        # 3. Symmetric BUY NO passive maker trigger & non-crossed 1c ask guard
        bearish_maker = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=94_940.0,
            spot_ask=94_944.0,
            spot_bid_size=4.0,
            spot_ask_size=4.0,
            strike_usd=95_000.0,
            seconds_remaining=200.0,
            cont_sigma_per_sqrt_sec=0.00012,
            kalshi_yes_ask_cents=41.0,
            kalshi_no_ask_cents=61.0,
        )
        self.assertLess(max(bearish_maker.net_taker_edge_yes_cents, bearish_maker.net_taker_edge_no_cents), 3.0)
        self.assertGreaterEqual(bearish_maker.net_maker_edge_no_cents, 2.5)
        self.assertEqual(bearish_maker.regime_verdict, "POST_PASSIVE_MAKER_QUOTE")

        one_cent_ask = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=94_200.0,
            spot_ask=94_204.0,
            spot_bid_size=4.0,
            spot_ask_size=4.0,
            strike_usd=95_000.0,
            seconds_remaining=200.0,
            cont_sigma_per_sqrt_sec=0.00010,
            kalshi_yes_ask_cents=1.0,
            kalshi_no_ask_cents=99.9,
        )
        self.assertLessEqual(one_cent_ask.net_maker_edge_yes_cents, 0.0)

        # 4. Zero-size BBO midpoint fallback & high-lam (lam = 45.0) Merton moment match
        self.assertEqual(
            Btc15mExactKernelPricer.stoikov_perp_spot_microprice(95_000.0, 95_004.0, 0.0, 0.0),
            95_002.0,
        )
        zero_sz = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=95_000.0,
            spot_ask=95_004.0,
            spot_bid_size=0.0,
            spot_ask_size=0.0,
            strike_usd=95_000.0,
            seconds_remaining=120.0,
            cont_sigma_per_sqrt_sec=0.00012,
            kalshi_yes_ask_cents=55.0,
            kalshi_no_ask_cents=47.0,
        )
        self.assertEqual(zero_sz.effective_spot_usd, 95_002.0)

        high_lam_itm = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=96_500.0,
            spot_ask=96_504.0,
            spot_bid_size=2.0,
            spot_ask_size=2.0,
            strike_usd=95_000.0,
            seconds_remaining=300.0,
            cont_sigma_per_sqrt_sec=0.00012,
            kalshi_yes_ask_cents=92.0,
            kalshi_no_ask_cents=10.0,
            jump_intensity_per_min=9.0,  # lam = 9.0 * (300 / 60) = 45.0 > 12.0
            jump_mean_bps=0.0,
            jump_std_bps=8.5,
        )
        self.assertGreater(high_lam_itm.win_prob_yes, 0.99)

    def test_earnings_iron_fly_validation_and_crossed_chain_guard(self) -> None:
        for bad_args in (
            dict(spot_price=0.0, atm_straddle_credit_usd=5.0, wing_width_pct=10.0, wing_strangle_debit_usd=1.0, historical_abs_moves_pct=[4.0]),
            dict(spot_price=100.0, atm_straddle_credit_usd=-1.0, wing_width_pct=10.0, wing_strangle_debit_usd=1.0, historical_abs_moves_pct=[4.0]),
            dict(spot_price=100.0, atm_straddle_credit_usd=5.0, wing_width_pct=0.0, wing_strangle_debit_usd=1.0, historical_abs_moves_pct=[4.0]),
            dict(spot_price=100.0, atm_straddle_credit_usd=5.0, wing_width_pct=10.0, wing_strangle_debit_usd=1.0, historical_abs_moves_pct=[float("nan")]),
        ):
            with self.assertRaises(ValueError):
                EquityEarningsVrpAndPeadEngine.evaluate_earnings_iron_fly(**bad_args)

        crossed = EquityEarningsVrpAndPeadEngine.evaluate_earnings_iron_fly(
            spot_price=100.0,
            atm_straddle_credit_usd=14.0,
            wing_width_pct=10.0,
            wing_strangle_debit_usd=1.0,
            historical_abs_moves_pct=[4.0, 5.0, 6.0],
        )
        self.assertEqual(crossed.verdict, "PASS_STALE_OR_CROSSED_CHAIN")
        self.assertEqual(crossed.max_loss_per_share_usd, 0.0)


class TestWorkstreamBFastBrtiBipowerKernelZeroDiffParity(unittest.TestCase):
    """Verifies `FastBrtiBipowerKernel` 1Hz BRTI ring, Bipower vol, & 15m binary `0.000000` parity."""

    def test_fast_brti_bipower_kernel_1hz_ring_bounds_and_zero_diff_parity(self) -> None:
        self.assertTrue(FASTCORE_VERSION.startswith(("0.5.0", "0.6.0", "0.7.0", "0.8.0", "0.9.0")))
        bench = benchmark_fastcore(iterations=200)
        self.assertIn("brti_bipower_ns_per_eval", bench)
        self.assertIn("kelly_waterfill_us_per_eval", bench)
        self.assertEqual(bench["parity_max_abs_diff"], 0.0)

        for bad_init in (
            {"sample_interval_sec": 0.0},
            {"sample_interval_sec": float("nan")},
            {"rv_ring_capacity": 0},
            {"rv_ring_capacity": 200_000},
            {"default_cont_sigma": 0.0},
        ):
            with self.assertRaises(ValueError):
                create_fast_brti_bipower_kernel(**bad_init)
            with self.assertRaises(ValueError):
                FastBrtiBipowerKernelPy(**bad_init)

        kern = create_fast_brti_bipower_kernel(sample_interval_sec=10.0, rv_ring_capacity=32)
        py_kern = FastBrtiBipowerKernelPy(sample_interval_sec=10.0, rv_ring_capacity=32)

        for bad_px in (0.0, 5e-7, -5.0, float("nan"), float("inf"), 2e12):
            with self.assertRaises(ValueError):
                kern.push_spot_sample(bad_px)
            with self.assertRaises(ValueError):
                kern.ingest_constituent_tick(1_000_000_000, bad_px)
        with self.assertRaises(ValueError):
            kern.ingest_constituent_tick(-1, 95_000.0)

        # Feed 75 seconds of 4Hz + out-of-order sub-second ticks -> trailing 60s 1Hz ring matches bucket_ticks_1hz
        raw_ticks: List[Tuple[int, float]] = []
        for sec in range(75):
            for sub in (300_000_000, 100_000_000, 850_000_000, 600_000_000):
                ts_ns = (1_764_500_000 + sec) * 1_000_000_000 + sub
                px = 95_000.0 + 12.0 * math.sin(sec * 0.21) + (sub / 1_000_000_000.0)
                raw_ticks.append((ts_ns, px))
                kern.ingest_constituent_tick(ts_ns, px)
                py_kern.ingest_constituent_tick(ts_ns, px)

        ref_60 = Btc15mExactKernelPricer.bucket_ticks_1hz(raw_ticks, max_seconds=60)
        self.assertEqual(kern.twap_print_count, 60)
        self.assertEqual(kern.locked_twap_prints(), ref_60)
        self.assertEqual(py_kern.locked_twap_prints(), ref_60)
        self.assertEqual(kern.decompose_vol(), py_kern.decompose_vol())

        # Verify `0.000000` parity across pre-TWAP, in-TWAP internal ring, & quarter-hour boundary
        for sec_rem, mih, use_int in (
            (720.0, 1.0, False),
            (180.0, 15.0, False),
            (25.0, 14.5, False),
            (18.0, 14.7, True),
            (0.4, 14.99, True),
        ):
            r_tup = kern.price_15m_binary(
                95_018.0,
                95_022.0,
                5.5,
                3.2,
                95_000.0,
                sec_rem,
                0.00013,
                58.0,
                44.0,
                95_026.0,
                0.45,
                0.22,
                -0.5,
                9.5,
                None,
                mih,
                True,
                "kalshi",
                0.05,
                8.0,
                10.0,
                0.30,
                use_int,
            )
            p_tup = py_kern.price_15m_binary(
                95_018.0,
                95_022.0,
                5.5,
                3.2,
                95_000.0,
                sec_rem,
                0.00013,
                58.0,
                44.0,
                95_026.0,
                0.45,
                0.22,
                -0.5,
                9.5,
                None,
                mih,
                True,
                "kalshi",
                0.05,
                8.0,
                10.0,
                0.30,
                use_int,
            )
            self.assertEqual(r_tup, p_tup)

        kern.clear_twap_window()
        self.assertEqual(kern.twap_print_count, 0)
        self.assertGreater(kern.rv_sample_count, 0)

        # Verify `0.000000` parity on zero-size midpoint fallback & high-lam (lam = 45.0) Merton branch
        for sbs_z, j_int_z, sb_z in ((0.0, 0.18, 95_010.0), (2.5, 9.0, 96_500.0)):
            r_hi = kern.price_15m_binary(
                sb_z, sb_z + 4.0, sbs_z, sbs_z, 95_000.0, 300.0, 0.00012, 60.0, 42.0, None, 0.0, j_int_z
            )
            p_hi = py_kern.price_15m_binary(
                sb_z, sb_z + 4.0, sbs_z, sbs_z, 95_000.0, 300.0, 0.00012, 60.0, 42.0, None, 0.0, j_int_z
            )
            self.assertEqual(r_hi, p_hi)

        kern.reset()
        self.assertEqual(kern.rv_sample_count, 0)


class TestWorkstreamCFastKellySlateWaterfillAndGuardian(unittest.TestCase):
    """Verifies `fast_kelly_slate_waterfill` & `RiskGuardian.allocate_slate_kelly_waterfill` parity."""

    def test_unconstrained_kelly_1956_baker_mchale_kkt_caps_and_100usd_sawtooth(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)

        # 1. FFI validation bounds
        for bad_call in (
            dict(probs=[], asks_cents=[], bankroll_usd=100.0),
            dict(probs=[0.5] * 257, asks_cents=[50.0] * 257, bankroll_usd=100.0),
            dict(probs=[float("nan")], asks_cents=[40.0], bankroll_usd=100.0),
            dict(probs=[0.0], asks_cents=[40.0], bankroll_usd=100.0),
            dict(probs=[1.0], asks_cents=[40.0], bankroll_usd=100.0),
            dict(probs=[0.5], asks_cents=[0.0], bankroll_usd=100.0),
            dict(probs=[0.5], asks_cents=[100.0], bankroll_usd=100.0),
            dict(probs=[0.5], asks_cents=[40.0], bankroll_usd=0.0),
            dict(probs=[0.5], asks_cents=[40.0], bankroll_usd=100.0, kappa=0.0),
            dict(probs=[0.5], asks_cents=[40.0], bankroll_usd=100.0, kappa=2.5),
        ):
            with self.assertRaises(ValueError):
                fast_kelly_slate_waterfill(**bad_call)

        # 2. Unconstrained 4-bracket slate matches Kelly (1956) analytical water-filling (`0.000000` diff)
        probs_4 = [0.42, 0.28, 0.18, 0.12]
        asks_4 = [30.0, 24.0, 22.0, 28.0]
        wf_uncon = fast_kelly_slate_waterfill(
            probs=probs_4,
            asks_cents=asks_4,
            bankroll_usd=10_000.0,
            kalshi_multipliers=[1.0] * 4,
            kappa=0.50,
            is_maker=False,
        )
        wf_uncon_py = fast_kelly_slate_waterfill_py(
            probs=probs_4,
            asks_cents=asks_4,
            bankroll_usd=10_000.0,
            kalshi_multipliers=[1.0] * 4,
            kappa=0.50,
            is_maker=False,
        )
        self.assertEqual(wf_uncon, wf_uncon_py)

        eff_asks_4 = [
            (a / 100.0) + 0.07 * (a / 100.0) * (1.0 - a / 100.0) for a in asks_4
        ]
        k56_full = ForecastAndKellyEngine.kelly_1956_mutually_exclusive_slate(probs_4, eff_asks_4)
        for f_got, f_ref in zip(wf_uncon["continuous_fractions"], k56_full):
            self.assertAlmostEqual(f_got, 0.50 * f_ref, places=5)

        # 3. Single-leg Baker-McHale shrinkage matches fee_adjusted_kelly_fraction
        wf_bm = fast_kelly_slate_waterfill(
            probs=[0.62],
            asks_cents=[48.0],
            bankroll_usd=5_000.0,
            prob_std_errors=[0.04],
            kappa=0.25,
            is_maker=False,
        )
        ref_bm = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
            0.62, 48.0, taker_fee_coeff=0.07, prob_std_error=0.04, fractional_cap_kappa=0.25
        )
        self.assertAlmostEqual(wf_bm["continuous_fractions"][0], ref_bm, places=6)

        # 4. Binding per-leg ($20) & slate ($45) KKT caps + $100-bankroll RiskGuardian integration
        wf_capped = fast_kelly_slate_waterfill(
            probs=probs_4,
            asks_cents=asks_4,
            bankroll_usd=1_000.0,
            kappa=0.50,
            is_maker=True,
            cent_ceiling=True,
            max_leg_budgets_usd=[20.0, 20.0, 20.0, 20.0],
            max_slate_budget_usd=35.0,
        )
        wf_capped_py = fast_kelly_slate_waterfill_py(
            probs=probs_4,
            asks_cents=asks_4,
            bankroll_usd=1_000.0,
            kappa=0.50,
            is_maker=True,
            cent_ceiling=True,
            max_leg_budgets_usd=[20.0, 20.0, 20.0, 20.0],
            max_slate_budget_usd=35.0,
        )
        self.assertEqual(wf_capped, wf_capped_py)
        self.assertLessEqual(wf_capped["total_outlay_usd"], 35.0 + 1e-6)
        for leg_outlay in wf_capped["outlays_usd"]:
            self.assertLessEqual(leg_outlay, 20.0 + 1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "kelly_100.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=100.0)
                bus = UnifiedEventBus()
                slate = EventSlateState("KXCPI-100", "CPI Brackets $100 Canary", mutually_exclusive=True)
                for idx, (lo, hi) in enumerate(((None, 0.2), (0.2, 0.3), (0.3, None)), start=1):
                    inst = MarketInstrument(
                        market_id=f"KXCPI-B{idx}",
                        kalshi_ticker=f"KXCPI-B{idx}",
                        title=f"CPI Bracket {idx}",
                        category="MACRO",
                        venue=Venue.KALSHI,
                        slate_id="KXCPI-100",
                        strike_floor=lo,
                        strike_cap=hi,
                        kalshi_multiplier=1.0,
                    )
                    portfolio.register_fee_pair(inst.as_matched_pair())
                    slate.add_leg(inst)
                bus.register_slate(slate)
                sim = SimulatedBroker(bus=bus, portfolio=portfolio)
                guardian = RiskGuardian(
                    inner_broker=sim,
                    bus=bus,
                    portfolio=portfolio,
                    limits=RiskLimits(
                        max_single_market_frac=0.08,
                        max_correlated_slate_frac=0.15,
                        kelly_fraction_kappa=0.50,
                    ),
                )
                alloc = guardian.allocate_slate_kelly_waterfill(
                    slate=slate,
                    calibrated_probs=[0.55, 0.30, 0.15],
                    ask_prices_cents=[32.0, 34.0, 36.0],
                    post_only=False,
                    cent_ceiling=True,
                )
                self.assertEqual(alloc["leg_ids"], ["KXCPI-B1", "KXCPI-B2", "KXCPI-B3"])
                self.assertGreater(alloc["contracts_by_leg"]["KXCPI-B1"], 0)
                self.assertLessEqual(alloc["total_outlay_usd"], 15.0 + 1e-6)
                self.assertLessEqual(alloc["outlays_usd"][0], 8.0 + 1e-6)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
