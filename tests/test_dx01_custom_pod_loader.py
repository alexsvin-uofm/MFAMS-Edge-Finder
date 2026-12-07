# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // DX-01 CUSTOM POD AUTO-LOADER TESTS        ·░▒▓ ║
# ║ ──── Discovery · Traversal/Symlink Guard · Circuit Breaker · Risk   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Offline Unit Tests for `edge_finder/custom_pod_loader.py` (`DX-01`),
`strategies_custom/_template_custom_pod.py`, and CI export invariants.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import edge_finder
from edge_finder.bus import BookTopology, MarketEvent, UnifiedEventBus
from edge_finder.custom_pod_loader import (
    MAX_CUSTOM_POD_FILE_BYTES,
    CustomPodDiscoveryResult,
    SafeCustomPodAdapter,
    discover_and_instantiate_custom_pods,
    inspect_custom_pods_metadata,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import (
    L2SnapshotEvent,
    MarketInstrument,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    TimeInForce,
    Venue,
)
from edge_finder.orderbook import SingleMarketState
from edge_finder.pod_runners import Pod4WeatherAsosStrategy
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.storage import LedgerStore, PortfolioLedger

REPO_ROOT = Path(__file__).resolve().parent.parent


class CustomPodLoaderTests(unittest.TestCase):
    def _make_runtime(self, *, limits: RiskLimits | None = None):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp = tmp_dir.name
        store = LedgerStore(Path(tmp) / "custom_pods.db")
        self.addCleanup(store.close)
        portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
        bus = UnifiedEventBus()
        sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
        sim.attach_to_bus()
        guardian = RiskGuardian(
            inner_broker=sim,
            bus=bus,
            portfolio=portfolio,
            limits=limits or RiskLimits(),
        )
        guardian.attach_to_bus()
        return tmp, store, portfolio, bus, sim, guardian

    def _register_sample_market(self, bus: UnifiedEventBus, market_id: str = "KXHIGHCHI-DX01") -> None:
        inst = MarketInstrument(
            market_id=market_id,
            kalshi_ticker=market_id,
            title="Chicago High Temp >= 70F",
            category="WEATHER",
            venue=Venue.KALSHI,
            kalshi_multiplier=0.0,
        )
        bus.register_market(SingleMarketState(inst))

    @staticmethod
    def _sample_snap(market_id: str = "KXHIGHCHI-DX01", seq: int = 1, recv_ns: int = 1_000_000_000) -> L2SnapshotEvent:
        return L2SnapshotEvent(
            pair_id=market_id,
            venue=Venue.KALSHI,
            yes_bids=((44.0, 50.0),),
            yes_asks=((52.0, 50.0),),
            exchange_ts_ms=1_795_300_000_000 + seq,
            recv_ns=recv_ns,
            seq=seq,
        )

    def test_missing_directory_and_repo_template_skipped(self) -> None:
        tmp, _store, portfolio, _bus, _sim, guardian = self._make_runtime()
        missing_dir = Path(tmp) / "does_not_exist"
        res = discover_and_instantiate_custom_pods(guardian, portfolio, missing_dir)
        self.assertIsInstance(res, CustomPodDiscoveryResult)
        self.assertEqual(res.records, [])
        self.assertEqual(res.adapters, [])
        self.assertEqual(res.errors, [])

        # Repo's default strategies_custom/_template_custom_pod.py is _-prefixed and ignored cleanly
        repo_custom_dir = REPO_ROOT / "strategies_custom"
        self.assertTrue((repo_custom_dir / "_template_custom_pod.py").is_file())
        repo_res = discover_and_instantiate_custom_pods(guardian, portfolio, repo_custom_dir)
        self.assertEqual(repo_res.errors, [])
        self.assertEqual(repo_res.adapters, [])
        self.assertEqual(inspect_custom_pods_metadata(repo_custom_dir), [])

    def test_discovery_sync_async_kwonly_and_skip_underscore_and_disabled(self) -> None:
        tmp, _store, portfolio, bus, _sim, guardian = self._make_runtime()
        self._register_sample_market(bus)
        cdir = Path(tmp) / "strategies_custom"
        cdir.mkdir()

        # 1. Underscore-prefixed file MUST be skipped silently
        (cdir / "_helper_ignored.py").write_text(
            "raise RuntimeError('Underscore files must never be imported!')\n",
            encoding="utf-8",
        )

        # 2. ENABLED = False pod MUST be skipped cleanly without instantiation
        (cdir / "disabled_pod.py").write_text(
            "class DisabledPod:\n"
            "    STRATEGY_ID = 'CUSTOM_DISABLED_ALPHA'\n"
            "    ENABLED = False\n"
            "    def __init__(self, broker, portfolio):\n"
            "        raise RuntimeError('Disabled pod must not instantiate')\n"
            "    def on_event(self, event, state):\n"
            "        pass\n",
            encoding="utf-8",
        )

        # 3. Valid sync pod + helper dataclass
        (cdir / "alpha_sync_pod.py").write_text(
            "from dataclasses import dataclass\n"
            "@dataclass\n"
            "class HelperNote:\n"
            "    tag: str\n"
            "class SyncAlphaPod:\n"
            "    STRATEGY_ID = 'CUSTOM_SYNC_ALPHA'\n"
            "    ENABLED = True\n"
            "    def __init__(self, broker, portfolio):\n"
            "        self.broker = broker\n"
            "        self.portfolio = portfolio\n"
            "        self.seen = 0\n"
            "    def on_event(self, event, state):\n"
            "        self.seen += 1\n",
            encoding="utf-8",
        )

        # 4. Valid async pod with keyword-only (*, broker, portfolio)
        (cdir / "beta_async_pod.py").write_text(
            "class AsyncBetaPod:\n"
            "    STRATEGY_ID = 'CUSTOM_ASYNC_BETA'\n"
            "    def __init__(self, *, broker, portfolio):\n"
            "        self.broker = broker\n"
            "        self.portfolio = portfolio\n"
            "        self.seen = 0\n"
            "    async def on_event(self, event, state):\n"
            "        self.seen += 1\n",
            encoding="utf-8",
        )

        res = discover_and_instantiate_custom_pods(guardian, portfolio, cdir)
        self.assertEqual(res.errors, [])
        self.assertEqual(len(res.adapters), 2)
        by_sid = {r.strategy_id: r for r in res.records}
        self.assertEqual(by_sid["CUSTOM_DISABLED_ALPHA"].status, "SKIPPED_DISABLED")
        self.assertFalse(by_sid["CUSTOM_DISABLED_ALPHA"].enabled)
        self.assertEqual(by_sid["CUSTOM_SYNC_ALPHA"].status, "LOADED")
        self.assertEqual(by_sid["CUSTOM_ASYNC_BETA"].status, "LOADED")

        for adapter in res.adapters:
            bus.subscribe_universal(adapter.on_event)

        asyncio.run(bus.publish(self._sample_snap()))
        self.assertEqual(res.adapters[0].pod.seen, 1)
        self.assertEqual(res.adapters[1].pod.seen, 1)
        self.assertEqual(res.adapters[0].events_processed, 1)
        self.assertEqual(res.adapters[1].events_processed, 1)

    def test_symlink_traversal_oversized_and_import_error_rejected(self) -> None:
        tmp, _store, portfolio, _bus, _sim, guardian = self._make_runtime()
        cdir = Path(tmp) / "strategies_custom"
        cdir.mkdir()

        # Valid pod alongside bad ones must still load
        (cdir / "good_pod.py").write_text(
            "class GoodPod:\n"
            "    STRATEGY_ID = 'CUSTOM_GOOD_SURVIVOR'\n"
            "    def __init__(self, broker, portfolio):\n"
            "        self.broker = broker\n"
            "    def on_event(self, event, state):\n"
            "        pass\n",
            encoding="utf-8",
        )
        # Oversized (> 512 KiB)
        (cdir / "huge_pod.py").write_text("# " + ("x" * (MAX_CUSTOM_POD_FILE_BYTES + 64)), encoding="utf-8")
        # Broken syntax
        (cdir / "syntax_broken.py").write_text("def broken(:\n", encoding="utf-8")
        # Symlink / traversal targets simulated deterministically on Windows
        (cdir / "link_pod.py").write_text("class LinkPod:\n    STRATEGY_ID='LNK'\n", encoding="utf-8")
        (cdir / "escape_pod.py").write_text("class EscPod:\n    STRATEGY_ID='ESC'\n", encoding="utf-8")

        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve

        def fake_is_symlink(self_path: Path) -> bool:
            if self_path.name == "link_pod.py":
                return True
            return orig_is_symlink(self_path)

        def fake_resolve(self_path: Path, strict: bool = False) -> Path:
            if self_path.name == "escape_pod.py":
                return Path(tmp) / "outside_secret.py"
            return orig_resolve(self_path, strict=strict)

        with patch.object(Path, "is_symlink", fake_is_symlink), patch.object(
            Path, "resolve", fake_resolve
        ):
            res = discover_and_instantiate_custom_pods(guardian, portfolio, cdir)

        self.assertEqual([a.strategy_id for a in res.adapters], ["CUSTOM_GOOD_SURVIVOR"])
        self.assertEqual(len(res.errors), 4)
        err_joined = "\n".join(res.errors).lower()
        self.assertIn("symlink", err_joined)
        self.assertIn("traversal", err_joined)
        self.assertIn("exceeds", err_joined)
        self.assertIn("syntaxerror", err_joined)

    def test_collision_and_bad_signature_rejection(self) -> None:
        tmp, _store, portfolio, _bus, _sim, guardian = self._make_runtime()
        cdir = Path(tmp) / "strategies_custom"
        cdir.mkdir()

        (cdir / "a_core_collisions.py").write_text(
            "class C1:\n"
            "    STRATEGY_ID = 'POD1_COUNTER_SLATE'\n"
            "    def __init__(self, broker, portfolio): pass\n"
            "    def on_event(self, event, state): pass\n"
            "class C2:\n"
            "    STRATEGY_ID = 'AL08_S_NEW_99_HIJACK'\n"
            "    def __init__(self, broker, portfolio): pass\n"
            "    def on_event(self, event, state): pass\n"
            "class C3:\n"
            "    STRATEGY_ID = 'POD6_ALTDATA_CLIFF_MAKER'\n"
            "    def __init__(self, broker, portfolio): pass\n"
            "    def on_event(self, event, state): pass\n"
            "class C4:\n"
            "    STRATEGY_ID = 'CUSTOM_EXTRA_RESERVED'\n"
            "    def __init__(self, broker, portfolio): pass\n"
            "    def on_event(self, event, state): pass\n",
            encoding="utf-8",
        )
        (cdir / "b_dup1.py").write_text(
            "class DupOne:\n"
            "    STRATEGY_ID = 'CUSTOM_DUP_ID'\n"
            "    def __init__(self, broker, portfolio): pass\n"
            "    def on_event(self, event, state): pass\n",
            encoding="utf-8",
        )
        (cdir / "c_dup2.py").write_text(
            "class DupTwo:\n"
            "    STRATEGY_ID = 'CUSTOM_DUP_ID'\n"
            "    def __init__(self, broker, portfolio): pass\n"
            "    def on_event(self, event, state): pass\n",
            encoding="utf-8",
        )
        (cdir / "d_bad_sig.py").write_text(
            "class BadSig:\n"
            "    STRATEGY_ID = 'CUSTOM_BAD_SIG'\n"
            "    def __init__(self, only_one_arg): pass\n"
            "    def on_event(self, event, state): pass\n"
            "class BadId:\n"
            "    STRATEGY_ID = 'HAS SPACE'\n"
            "    def __init__(self, broker, portfolio): pass\n"
            "    def on_event(self, event, state): pass\n",
            encoding="utf-8",
        )

        res = discover_and_instantiate_custom_pods(
            guardian,
            portfolio,
            cdir,
            reserved_strategy_ids={"CUSTOM_EXTRA_RESERVED"},
        )
        self.assertEqual([a.strategy_id for a in res.adapters], ["CUSTOM_DUP_ID"])
        statuses = [(r.class_name, r.status) for r in res.records]
        self.assertIn(("C1", "REJECTED_COLLISION"), statuses)
        self.assertIn(("C2", "REJECTED_COLLISION"), statuses)
        self.assertIn(("C3", "REJECTED_COLLISION"), statuses)
        self.assertIn(("C4", "REJECTED_COLLISION"), statuses)
        self.assertIn(("DupOne", "LOADED"), statuses)
        self.assertIn(("DupTwo", "REJECTED_COLLISION"), statuses)
        self.assertIn(("BadSig", "ERROR"), statuses)
        self.assertIn(("BadId", "ERROR"), statuses)

    def test_exception_isolation_and_circuit_breaker(self) -> None:
        tmp, _store, portfolio, bus, _sim, guardian = self._make_runtime()
        self._register_sample_market(bus)
        cdir = Path(tmp) / "strategies_custom"
        cdir.mkdir()

        (cdir / "buggy_pod.py").write_text(
            "class BuggyPod:\n"
            "    STRATEGY_ID = 'CUSTOM_BUGGY_POD'\n"
            "    def __init__(self, broker, portfolio):\n"
            "        self.calls = 0\n"
            "        self.fail = True\n"
            "    def on_event(self, event, state):\n"
            "        self.calls += 1\n"
            "        if self.fail:\n"
            "            raise RuntimeError('custom pod exploded')\n",
            encoding="utf-8",
        )
        (cdir / "healthy_pod.py").write_text(
            "class HealthyPod:\n"
            "    STRATEGY_ID = 'CUSTOM_HEALTHY_POD'\n"
            "    def __init__(self, broker, portfolio):\n"
            "        self.calls = 0\n"
            "    def on_event(self, event, state):\n"
            "        self.calls += 1\n",
            encoding="utf-8",
        )

        core_pod4 = Pod4WeatherAsosStrategy(guardian, portfolio)
        bus.subscribe_universal(core_pod4.on_event)

        res = discover_and_instantiate_custom_pods(guardian, portfolio, cdir)
        self.assertEqual(len(res.adapters), 2)
        by_id = {a.strategy_id: a for a in res.adapters}
        buggy_adapter = by_id["CUSTOM_BUGGY_POD"]
        healthy_adapter = by_id["CUSTOM_HEALTHY_POD"]

        bus.subscribe_universal(buggy_adapter.on_event)
        bus.subscribe_universal(healthy_adapter.on_event)

        # 5 consecutive failures -> trips circuit breaker on buggy_adapter only
        for i in range(1, 6):
            asyncio.run(bus.publish(self._sample_snap(seq=i, recv_ns=i * 1_000_000_000)))

        self.assertEqual(buggy_adapter.error_count, 5)
        self.assertEqual(buggy_adapter.consecutive_errors, 5)
        self.assertTrue(buggy_adapter.circuit_open)
        self.assertEqual(buggy_adapter.pod.calls, 5)
        self.assertEqual(healthy_adapter.pod.calls, 5)
        self.assertEqual(healthy_adapter.error_count, 0)
        self.assertFalse(healthy_adapter.circuit_open)

        # Next 2 events MUST NOT invoke buggy pod at all, while healthy pod still receives them
        for i in range(6, 8):
            asyncio.run(bus.publish(self._sample_snap(seq=i, recv_ns=i * 1_000_000_000)))

        self.assertEqual(buggy_adapter.pod.calls, 5)
        self.assertEqual(buggy_adapter.error_count, 5)
        self.assertEqual(healthy_adapter.pod.calls, 7)

        # Also verify consecutive error reset on intermittent recovery before threshold
        class FlakyAsyncPod:
            def __init__(self) -> None:
                self.step = 0

            async def on_event(self, event: MarketEvent, state: BookTopology) -> None:
                self.step += 1
                if self.step <= 3:
                    raise ValueError("transient")

        flaky = SafeCustomPodAdapter(FlakyAsyncPod(), "CUSTOM_FLAKY_ASYNC", max_consecutive_errors=5)
        snap = self._sample_snap(seq=8, recv_ns=8_000_000_000)
        sm = bus.single_markets["KXHIGHCHI-DX01"]
        for _ in range(3):
            asyncio.run(flaky.on_event(snap, sm))
        self.assertEqual(flaky.consecutive_errors, 3)
        self.assertFalse(flaky.circuit_open)
        asyncio.run(flaky.on_event(snap, sm))
        self.assertEqual(flaky.consecutive_errors, 0)
        self.assertEqual(flaky.error_count, 3)
        self.assertEqual(flaky.events_processed, 1)
        self.assertFalse(flaky.circuit_open)

    def test_risk_guardian_routing_enforced(self) -> None:
        strict_limits = RiskLimits(max_single_order_usd=10.0)
        tmp, _store, portfolio, bus, sim, guardian = self._make_runtime(limits=strict_limits)
        self._register_sample_market(bus)
        cdir = Path(tmp) / "strategies_custom"
        cdir.mkdir()

        (cdir / "fat_finger_pod.py").write_text(
            "from edge_finder.models import OrderAction, OrderIntent, OrderSide, TimeInForce\n"
            "class FatFingerPod:\n"
            "    STRATEGY_ID = 'CUSTOM_FAT_FINGER'\n"
            "    def __init__(self, broker, portfolio):\n"
            "        self.broker = broker\n"
            "        self.portfolio = portfolio\n"
            "        self.last_record = None\n"
            "    def on_event(self, event, state):\n"
            "        self.last_record = self.broker.submit_order(\n"
            "            OrderIntent(\n"
            "                client_order_id='FF-1',\n"
            "                strategy_id=self.STRATEGY_ID,\n"
            "                pair_id=state.instrument.market_id,\n"
            "                kalshi_ticker=state.instrument.kalshi_ticker,\n"
            "                venue=state.instrument.venue,\n"
            "                action=OrderAction.BUY,\n"
            "                side=OrderSide.YES,\n"
            "                limit_price_cents=50.0,\n"
            "                contracts=100,\n"
            "                tif=TimeInForce.GTC,\n"
            "                post_only=True,\n"
            "                submitted_recv_ns=event.recv_ns,\n"
            "            ),\n"
            "            now_ns=event.recv_ns,\n"
            "        )\n",
            encoding="utf-8",
        )

        res = discover_and_instantiate_custom_pods(guardian, portfolio, cdir)
        self.assertEqual(len(res.adapters), 1)
        adapter = res.adapters[0]
        self.assertIs(adapter.pod.broker, guardian)
        bus.subscribe_universal(adapter.on_event)

        asyncio.run(bus.publish(self._sample_snap()))
        self.assertIsNotNone(adapter.pod.last_record)
        self.assertEqual(adapter.pod.last_record.status, OrderStatus.REJECTED)
        self.assertEqual(sim.active_orders(), [])
        self.assertTrue(sum(guardian.reject_counts.values()) >= 1)

    def test_inspect_custom_pods_metadata_ast_only_no_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "strategies_custom"
            cdir.mkdir()
            sentinel = Path(tmp) / "executed_sentinel.txt"

            (cdir / "_template_ignored.py").write_text(
                "class IgnoredTemplate:\n    STRATEGY_ID = 'IGNORED'\n",
                encoding="utf-8",
            )
            (cdir / "pod_a.py").write_text(
                f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('RAN')\n"
                "class PodAlpha:\n"
                "    '''Alpha docstring.'''\n"
                "    STRATEGY_ID = 'CUSTOM_META_ALPHA'\n"
                "    ENABLED = True\n"
                "    async def on_event(self, event, state):\n"
                "        pass\n",
                encoding="utf-8",
            )
            (cdir / "pod_b.py").write_text(
                "class PodBeta:\n"
                "    STRATEGY_ID = 'CUSTOM_META_BETA'\n"
                "    ENABLED = False\n"
                "    def on_event(self, event, state):\n"
                "        pass\n"
                "class PodCollide:\n"
                "    STRATEGY_ID = 'POD1_COUNTER_SLATE'\n"
                "    def on_event(self, event, state):\n"
                "        pass\n",
                encoding="utf-8",
            )
            (cdir / "pod_c_bad.py").write_text("def broken(:\n", encoding="utf-8")

            meta = inspect_custom_pods_metadata(cdir)
            self.assertFalse(sentinel.exists(), "AST metadata inspector must NEVER execute pod code")
            by_name = {m["class_name"] or m["file_name"]: m for m in meta}

            self.assertEqual(by_name["PodAlpha"]["strategy_id"], "CUSTOM_META_ALPHA")
            self.assertTrue(by_name["PodAlpha"]["is_async"])
            self.assertTrue(by_name["PodAlpha"]["has_on_event"])
            self.assertEqual(by_name["PodAlpha"]["status"], "READY")
            self.assertEqual(by_name["PodAlpha"]["docstring"], "Alpha docstring.")

            self.assertEqual(by_name["PodBeta"]["status"], "SKIPPED_DISABLED")
            self.assertFalse(by_name["PodBeta"]["enabled"])

            self.assertEqual(by_name["PodCollide"]["status"], "REJECTED_COLLISION")
            self.assertEqual(by_name["pod_c_bad.py"]["status"], "ERROR")

    def test_edge_finder_exports_count_invariant(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)


if __name__ == "__main__":
    unittest.main()
