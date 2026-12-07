from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import edge_finder
from edge_finder.bus import UnifiedEventBus
from edge_finder.cloud_daemon import CloudDaemonConfig, CloudDaemonMode, CloudTraderDaemon
from edge_finder.market_scanner import RuleHazardBreakdown, ScannedMarketOpportunity, StrategyFamily
from edge_finder.microstructure_toxicity import VpinEvaluation
from edge_finder.models import (
    L2SnapshotEvent,
    MarketInstrument,
    OrderAction,
    OrderSide,
    Venue,
)
from edge_finder.orderbook import SingleMarketState
from edge_finder.server import create_cockpit_app
from edge_finder.shadow_desk import (
    AutonomousShadowDesk,
    ShadowSessionConfig,
    build_default_shadow_snapshot,
)
from edge_finder.storage import LedgerStore


REPO_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = REPO_ROOT / "ui" / "index.html"


class R4R5IntegrationTests(unittest.TestCase):
    def test_favicon_204_and_auth_exemption(self) -> None:
        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            with patch.dict(os.environ, {"MFAMS_COCKPIT_API_TOKEN": "super_secret_cockpit_token_123456"}):
                app = create_cockpit_app(bus, store, UI_HTML_PATH)
                client = TestClient(app)

                fav = client.get("/favicon.ico")
                self.assertEqual(fav.status_code, 204)
                self.assertEqual(fav.content, b"")

                # /api/* still enforces token while /favicon.ico stays exempt
                unauth = client.get("/api/kalshi-alpha-parlays")
                self.assertEqual(unauth.status_code, 401)
        finally:
            store.close()

    def test_kalshi_alpha_parlays_live_scanners_cached_and_parameterized(self) -> None:
        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            app = create_cockpit_app(bus, store, UI_HTML_PATH)
            client = TestClient(app)

            # 1. Default cached fast-path includes live_scanners
            r_def = client.get("/api/kalshi-alpha-parlays")
            self.assertEqual(r_def.status_code, 200)
            d_def = r_def.json()
            self.assertIn("live_scanners", d_def)
            ls_def = d_def["live_scanners"]
            self.assertEqual(ls_def["bankroll_usd"], 1500.0)
            self.assertTrue(ls_def["michigan_resident"])
            self.assertGreaterEqual(ls_def["summary"]["s_new_1_count"], 1)
            self.assertGreaterEqual(ls_def["summary"]["s_new_2_count"], 1)
            self.assertGreaterEqual(ls_def["summary"]["s_new_3_count"], 1)
            self.assertGreaterEqual(ls_def["summary"]["s_new_6_count"], 1)

            # 2. Parameterized path injects fresh live_scanners without mutating cached default
            r_par = client.get(
                "/api/kalshi-alpha-parlays?bankroll_usd=25000&leg_prob=0.15&n_legs=3&rho=0.60"
                "&combo_ask_cents=2.30&k_cluster=5&michigan_resident=false"
            )
            self.assertEqual(r_par.status_code, 200)
            d_par = r_par.json()
            self.assertEqual(d_par["bankroll_usd"], 25000.0)
            self.assertFalse(d_par["michigan_resident"])
            self.assertIn("live_scanners", d_par)
            self.assertEqual(d_par["live_scanners"]["bankroll_usd"], 25000.0)
            self.assertFalse(d_par["live_scanners"]["michigan_resident"])
            self.assertEqual(d_par["live_scanners"]["summary"]["s_new_3_mi_blocked_count"], 0)

            # 3. Re-query default fast-path -> cache was never mutated
            r_def2 = client.get("/api/kalshi-alpha-parlays")
            self.assertEqual(r_def2.status_code, 200)
            d_def2 = r_def2.json()
            self.assertEqual(d_def2["bankroll_usd"], 1500.0)
            self.assertTrue(d_def2["michigan_resident"])
            self.assertEqual(d_def2["live_scanners"]["bankroll_usd"], 1500.0)
            self.assertTrue(d_def2["live_scanners"]["michigan_resident"])
            self.assertGreaterEqual(d_def2["live_scanners"]["summary"]["s_new_3_mi_blocked_count"], 1)

            # 4. Registering a live subpenny market on bus surfaces live_event_bus source
            inst = MarketInstrument(
                market_id="KXTAIL-LIVE-TEST",
                kalshi_ticker="KXTAIL-LIVE-TEST",
                title="Live Subpenny Tail",
                category="MACRO",
                tick_size_cents=0.1,
                event_ticker="KXTAIL-LIVE",
                series_ticker="KXTAIL",
                mutually_exclusive_slate=False,
            )
            sm = SingleMarketState(inst)
            sm.book.apply_snapshot(
                L2SnapshotEvent(
                    pair_id=inst.market_id,
                    venue=Venue.KALSHI,
                    yes_bids=((1.2, 100.0),),
                    yes_asks=((2.4, 100.0),),
                    exchange_ts_ms=1_700_000_000_000,
                    recv_ns=1_700_000_000_000_000_000,
                    seq=1,
                )
            )
            bus.register_market(sm)
            r_live = client.get("/api/kalshi-alpha-parlays")
            self.assertEqual(r_live.status_code, 200)
            ls_live = r_live.json()["live_scanners"]
            self.assertEqual(ls_live["source"], "live_event_bus")
            self.assertTrue(
                any(x["ticker"] == "KXTAIL-LIVE-TEST" for x in ls_live["s_new_2_subpenny_tails"])
            )
        finally:
            store.close()

    def test_shadow_snapshot_66_11_6_invariance_and_vpin_subpenny_widening(self) -> None:
        # 1. Exact default shadow snapshot 66/11/6 invariant
        snap = build_default_shadow_snapshot(10_000.0)
        rep = snap["report"]
        act = snap["pod_activity"]
        self.assertEqual(rep["events_processed"], 66)
        self.assertEqual(rep["orders_submitted"], 11)
        self.assertEqual(rep["fills_count"], 6)
        self.assertEqual(rep["completeness_signals_count"], 2)
        self.assertEqual(act["pod1_cluster_quotes_sent"], 1)
        self.assertEqual(act["vpin_widen_adjustments"], 1)
        self.assertEqual(len(rep["readiness"]["checks"]), 7)
        self.assertEqual(rep["al08_metrics"], {})
        self.assertFalse(rep["custom_pods"]["enabled"])

        # 2. _build_instrument propagation + _VpinSpreadWideningProxy 0.1c subpenny vs 1.0c standard
        cfg = ShadowSessionConfig(
            enable_al08_pods=True,
            enable_custom_pods=False,
        )
        with AutonomousShadowDesk(cfg) as desk:
            self.assertIsNotNone(desk.al08_suite)
            hz = RuleHazardBreakdown(
                hazard_score=0.0,
                timezone_mismatch_flag=False,
                strict_vs_inclusive_flag=False,
                oracle_twap_mismatch_flag=False,
                uma_dispute_exposure_flag=False,
                non_stemming_mention_flag=False,
                penalties={},
                warnings=(),
                recommended_action="ALLOW",
            )
            sub_opp = ScannedMarketOpportunity(
                market_id="KXSUB-26NOV29-01",
                venue="kalshi",
                title="Subpenny Test",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="MACRO",
                yes_bid_cents=0.5,
                yes_ask_cents=0.9,
                spread_cents=0.4,
                volume_contracts=100.0,
                open_interest=50.0,
                is_combo_or_negrisk=False,
                mutually_exclusive_slate=False,
                event_ticker="KXSUB-26NOV29",
                hazard=hz,
                gross_edge_bps=100.0,
                fee_bps=10.0,
                queue_decay_factor=0.9,
                adjusted_velocity_annual_pct=100.0,
                rank_score=80.0,
                notes="subpenny test",
                strike_floor=95000.0,
                strike_cap=96000.0,
                strike_type="between",
                tick_size_cents=0.1,
                series_ticker="KXSUB",
                close_ts_ms=1_795_989_600_000,
            )
            std_opp = ScannedMarketOpportunity(
                market_id="KXSTD-26NOV29-01",
                venue="kalshi",
                title="Standard 1c Test",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="MACRO",
                yes_bid_cents=48.0,
                yes_ask_cents=52.0,
                spread_cents=4.0,
                volume_contracts=100.0,
                open_interest=50.0,
                is_combo_or_negrisk=False,
                mutually_exclusive_slate=False,
                event_ticker="KXSTD-26NOV29",
                hazard=hz,
                gross_edge_bps=100.0,
                fee_bps=10.0,
                queue_decay_factor=0.9,
                adjusted_velocity_annual_pct=100.0,
                rank_score=80.0,
                notes="standard 1c test",
                tick_size_cents=1.0,
            )
            desk.provision_from_opportunities([sub_opp, std_opp])
            sub_sm = desk.bus.single_markets["KXSUB-26NOV29-01"]
            self.assertEqual(sub_sm.instrument.strike_floor, 95000.0)
            self.assertEqual(sub_sm.instrument.strike_cap, 96000.0)
            self.assertEqual(sub_sm.instrument.strike_type, "between")
            self.assertAlmostEqual(sub_sm.instrument.tick_size_cents, 0.1, places=6)
            self.assertEqual(sub_sm.instrument.event_ticker, "KXSUB-26NOV29")
            self.assertEqual(sub_sm.instrument.series_ticker, "KXSUB")
            self.assertEqual(sub_sm.instrument.close_ts_ms, 1_795_989_600_000)

            # Sync both books and activate VPIN WIDEN_SPREADS
            sub_sm.book.apply_snapshot(
                L2SnapshotEvent(
                    pair_id="KXSUB-26NOV29-01",
                    venue=Venue.KALSHI,
                    yes_bids=((0.5, 100.0),),
                    yes_asks=((0.9, 100.0),),
                    exchange_ts_ms=1000,
                    recv_ns=1_000_000_000,
                    seq=1,
                )
            )
            std_sm = desk.bus.single_markets["KXSTD-26NOV29-01"]
            std_sm.book.apply_snapshot(
                L2SnapshotEvent(
                    pair_id="KXSTD-26NOV29-01",
                    venue=Venue.KALSHI,
                    yes_bids=((48.0, 100.0),),
                    yes_asks=((52.0, 100.0),),
                    exchange_ts_ms=1000,
                    recv_ns=1_000_000_000,
                    seq=1,
                )
            )
            vpin_widen = VpinEvaluation(
                vpin=0.65,
                vpin_cdf=0.92,
                alert_level="WIDEN_SPREADS",
                spread_multiplier=2.1,
                should_pull_quotes=False,
                bucket_count=10,
                window_n=10,
                sigma_dp=0.5,
                classification_mode="bvc",
            )
            desk.route_vpin_update("KXSUB-26NOV29-01", vpin_widen, now_ns=1_100_000_000)
            desk.route_vpin_update("KXSTD-26NOV29-01", vpin_widen, now_ns=1_100_000_000)

            widened_sub_bid = desk.widen_proxy._widen_price(
                "KXSUB-26NOV29-01", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 0.5
            )
            # Subpenny bid @ 0.5c widens strictly below 0.5c and stays in [0.1, 0.9] on 0.1c grid!
            self.assertGreaterEqual(widened_sub_bid, 0.1)
            self.assertLess(widened_sub_bid, 0.5)
            self.assertAlmostEqual(round(widened_sub_bid * 10.0) / 10.0, widened_sub_bid, places=6)

            widened_std_bid = desk.widen_proxy._widen_price(
                "KXSTD-26NOV29-01", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0
            )
            self.assertGreaterEqual(widened_std_bid, 1.0)
            self.assertLess(widened_std_bid, 48.0)

    def test_shadow_and_cloud_daemon_custom_pods_and_cli_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pod_file = tmp_dir / "my_custom_alpha_pod.py"
            pod_file.write_text(
                "\n".join(
                    [
                        "from __future__ import annotations",
                        "class MyCustomAlphaPod:",
                        "    STRATEGY_ID = 'TEAMMATE_ALPHA_TEST_POD'",
                        "    ENABLED = True",
                        "    def __init__(self, broker, portfolio):",
                        "        self.broker = broker",
                        "        self.portfolio = portfolio",
                        "        self.seen = 0",
                        "    def on_event(self, event, state):",
                        "        self.seen += 1",
                        "",
                        "class BuggyCustomPod:",
                        "    STRATEGY_ID = 'TEAMMATE_BUGGY_POD'",
                        "    ENABLED = True",
                        "    def __init__(self, broker, portfolio):",
                        "        self.broker = broker",
                        "        self.portfolio = portfolio",
                        "    def on_event(self, event, state):",
                        "        raise RuntimeError('boom isolated')",
                    ]
                ),
                encoding="utf-8",
            )

            # 1. Shadow with AL-08 + custom pods enabled
            snap_custom = build_default_shadow_snapshot(
                10_000.0,
                enable_al08_pods=True,
                enable_custom_pods=True,
                custom_pods_dir=tmp_dir,
            )
            rep_c = snap_custom["report"]
            self.assertIn("s_new_1_baskets_submitted", rep_c["al08_metrics"])
            self.assertTrue(rep_c["custom_pods"]["enabled"])
            self.assertIn("TEAMMATE_ALPHA_TEST_POD", rep_c["custom_pods"]["loaded_custom_pods"])
            self.assertIn("TEAMMATE_BUGGY_POD", rep_c["custom_pods"]["loaded_custom_pods"])
            self.assertGreater(len(rep_c["custom_pods"]["custom_pod_errors"]), 0)

            # 2. CloudDaemonConfig.from_env() + CloudTraderDaemon custom pods wiring
            with patch.dict(
                os.environ,
                {
                    "MFAMS_CUSTOM_PODS": "true",
                    "MFAMS_CUSTOM_PODS_DIR": str(tmp_dir),
                },
            ):
                env_cfg = CloudDaemonConfig.from_env()
                self.assertTrue(env_cfg.enable_custom_pods)
                self.assertEqual(env_cfg.custom_pods_dir, tmp_dir)

            d_cfg = CloudDaemonConfig(
                mode=CloudDaemonMode.SHADOW_PAPER,
                db_path=tmp_dir / "daemon.db",
                ticks_dir=tmp_dir / "ticks",
                enable_custom_pods=True,
                custom_pods_dir=tmp_dir,
            )
            daemon = CloudTraderDaemon(d_cfg)
            try:
                st = daemon.status_snapshot()
                self.assertTrue(st["custom_pods_enabled"])
                self.assertEqual(st["custom_pods_loaded_count"], 2)
                self.assertIn("TEAMMATE_ALPHA_TEST_POD", st["custom_pods_loaded_ids"])
            finally:
                daemon.graceful_shutdown(reason="TEST_DONE")

            # 3. CLI run_cockpit.py subcommands invariant (23 exact subcommands) & flags
            import run_cockpit

            orig_add_subparsers = argparse.ArgumentParser.add_subparsers
            captured_parsers: list[argparse._SubParsersAction[argparse.ArgumentParser]] = []

            def _capture_subparsers(self_p: argparse.ArgumentParser, *a: object, **kw: object) -> argparse._SubParsersAction[argparse.ArgumentParser]:
                res = orig_add_subparsers(self_p, *a, **kw)
                captured_parsers.append(res)
                return res

            buf_list = io.StringIO()
            with patch.object(argparse.ArgumentParser, "add_subparsers", _capture_subparsers):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "run_cockpit.py",
                        "shadow",
                        "--list-custom-pods",
                        "--custom-pods-dir",
                        str(tmp_dir),
                        "--json",
                    ],
                ):
                    with redirect_stdout(buf_list):
                        run_cockpit.main()
            self.assertEqual(len(captured_parsers), 1)
            self.assertEqual(len(captured_parsers[0].choices), 33)
            listed = json.loads(buf_list.getvalue())
            self.assertEqual(listed["count"], 2)

            buf_shadow = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "run_cockpit.py",
                    "shadow",
                    "--al08-pods",
                    "--custom-pods",
                    "--custom-pods-dir",
                    str(tmp_dir),
                    "--json",
                ],
            ):
                with redirect_stdout(buf_shadow):
                    run_cockpit.main()
            shadow_out = json.loads(buf_shadow.getvalue())
            self.assertIn("TEAMMATE_ALPHA_TEST_POD", shadow_out["report"]["custom_pods"]["loaded_custom_pods"])
            self.assertIn("s_new_1_baskets_submitted", shadow_out["report"]["al08_metrics"])

            buf_cloud = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "run_cockpit.py",
                    "cloud-daemon",
                    "--check",
                    "--custom-pods",
                    "--custom-pods-dir",
                    str(tmp_dir),
                    "--json",
                ],
            ):
                with redirect_stdout(buf_cloud):
                    run_cockpit.main()
            cloud_out = json.loads(buf_cloud.getvalue())
            self.assertTrue(cloud_out["custom_pods_enabled"])
            self.assertEqual(cloud_out["custom_pods_loaded_count"], 2)

            buf_kp = io.StringIO()
            with patch.object(
                sys,
                "argv",
                ["run_cockpit.py", "kalshi-parlays", "--bankroll-usd", "1500", "--json"],
            ):
                with redirect_stdout(buf_kp):
                    run_cockpit.main()
            kp_out = json.loads(buf_kp.getvalue())
            self.assertIn("live_scanners", kp_out)
            self.assertGreaterEqual(kp_out["live_scanners"]["summary"]["total_al08_signals"], 4)

    def test_dx03_blueprints_and_to_be_implemented_checkmarks(self) -> None:
        bp1_dst = REPO_ROOT / "docs" / "fast_wealth_optimal_strategy_blueprint.md"
        bp2_dst = REPO_ROOT / "docs" / "mfams_dual_desk_strategy_catalog.md"
        self.assertTrue(bp1_dst.is_file())
        self.assertTrue(bp2_dst.is_file())
        self.assertIn("Fast-Track Quantitative Wealth Blueprint", bp1_dst.read_text(encoding="utf-8"))
        self.assertIn("MFAMS Dual-Desk Master Strategy Catalog", bp2_dst.read_text(encoding="utf-8"))

        bp1_src = Path(
            r"C:\Users\alexa\.gemini\antigravity\brain\f09c63fd-6a57-4c09-b04d-22a2ca0bbc02\fast_wealth_optimal_strategy_blueprint.md"
        )
        bp2_src = Path(
            r"C:\Users\alexa\.gemini\antigravity\brain\f09c63fd-6a57-4c09-b04d-22a2ca0bbc02\mfams_dual_desk_strategy_catalog.md"
        )
        if bp1_src.is_file():
            self.assertEqual(bp1_dst.read_bytes(), bp1_src.read_bytes())
        if bp2_src.is_file():
            self.assertEqual(bp2_dst.read_bytes(), bp2_src.read_bytes())

        backlog = (REPO_ROOT / "TO_BE_IMPLEMENTED.md").read_text(encoding="utf-8")
        for checked_id in (
            "FT-01",
            "FT-02",
            "FT-03",
            "OR-01",
            "OR-02",
            "OR-03",
            "OR-04",
            "OR-05",
            "DX-01",
            "DX-03",
            "AL-01",
            "AL-02",
            "AL-03",
            "AL-04",
            "AL-05",
            "AL-06",
            "AL-07",
            "AL-08",
            "EQ-01",
            "EQ-02",
            "EQ-03",
            "EQ-04",
            "EQ-05",
            "EQ-06",
        ):
            self.assertRegex(
                backlog,
                rf"(?m)^- \[x\] \*\*`{re.escape(checked_id)}`",
                f"{checked_id} should be checked [x] in TO_BE_IMPLEMENTED.md",
            )
        for unchecked_id in (
            "DX-02",
            "OP-01",
        ):
            self.assertRegex(
                backlog,
                rf"(?m)^- \[ \] \*\*`{re.escape(unchecked_id)}`",
                f"{unchecked_id} should remain unchecked [ ] in TO_BE_IMPLEMENTED.md",
            )
        self.assertIn("BartTorvik", backlog)

    def test_ci_pinned_invariants_exports_ui_and_docs(self) -> None:
        # 1. Package exports invariant
        self.assertEqual(len(edge_finder.__all__), 227)
        self.assertEqual(len(set(edge_finder.__all__)), 227)

        # 2. ui/index.html invariants
        ui_html = UI_HTML_PATH.read_text(encoding="utf-8")
        self.assertEqual(
            ui_html.splitlines()[873].strip(),
            '<span class="brand-title">Edge Finder <span style="font-size: 12px; font-weight: 600; color: var(--ink-3);">v4.0 · FastCore</span></span>',
        )
        self.assertIn("Live AL-08 Scanners Active (S-NEW-1/2/3/6 · 3s RFQ Gate)", ui_html)
        self.assertIn('data-kp-subview="AL08_LIVE"', ui_html)
        self.assertIn('id="kp-al08-wrap"', ui_html)
        self.assertIsNone(re.search(r"<(?:script|link)\b[^>]+https?://", ui_html, flags=re.I))

        all_ids = re.findall(r'\bid="([^"]+)"', ui_html)
        self.assertEqual(len(all_ids), len(set(all_ids)))

        html_only = re.sub(r"<script\b[^>]*>.*?</script>", "", ui_html, flags=re.S | re.I)
        html_only = re.sub(r"<style\b[^>]*>.*?</style>", "", html_only, flags=re.S | re.I)
        stripped_ids = re.findall(r'\bid="([^"]+)"', html_only)
        self.assertEqual(len(stripped_ids), len(set(stripped_ids)))

        scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", ui_html)
        self.assertEqual(len(scripts), 1)
        if shutil.which("node"):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
                tf.write(scripts[0])
                tf_path = tf.name
            try:
                res = subprocess.run(["node", "--check", tf_path], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
            finally:
                os.unlink(tf_path)

        # 3. README & docs pinned substrings
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(
            readme.splitlines()[0],
            "> **Where to Start (IC Voters · $100 Canary Operators · Student Analysts)**",
        )
        for tok in (
            "v4.5",
            "0.9.0",
            "v4.4",
            "0.8.0",
            "test_v44_platt_pava_murphy_hazard.py",
            "test_v45_queue_shield_shadow_calibration.py",
            "21 Suites",
        ):
            self.assertIn(tok, readme)

        cloud_doc = (REPO_ROOT / "docs" / "CLOUD_DEPLOYMENT_US_EAST_1.md").read_text(encoding="utf-8")
        for tok in (
            "v4.5",
            "0.9.0",
            "v4.1",
            "mfams-shared-net",
            "8001",
            "#topbar-reserve-chip",
            "#topbar-bss-chip",
            "#btn-topbar-kill-arm",
            "#floor-cushion-badge",
            "#recon-provenance-badge",
        ):
            self.assertIn(tok, cloud_doc)

        student_doc = (REPO_ROOT / "docs" / "STUDENT_QUANT_FIELD_GUIDE.md").read_text(encoding="utf-8")
        for tok in ("$100", "3.1b", "Example 14", "Example 15", "All 23", "#viz-niches"):
            self.assertIn(tok, student_doc)

        playbooks_doc = (REPO_ROOT / "docs" / "QUANT_FIRM_PLAYBOOKS_AND_EXECUTION_RUNBOOK.md").read_text(
            encoding="utf-8"
        )
        for tok in ("Section 9", "Platt–PAVA & Murphy Calibration", "evaluate_queue_hazard_ev"):
            self.assertIn(tok, playbooks_doc)

        lit_doc = (REPO_ROOT / "docs" / "QUANT_LITERATURE_AND_STRATEGY_DATABASE.md").read_text(
            encoding="utf-8"
        )
        for tok in (
            "74 Papers",
            "### 1H.",
            "Murphy",
            "Lin, Lin & Weng",
            "Ayer, Brunk",
            "Cody",
            "Engle & Granger",
            "Wald",
            "Mertens",
            "23 subcommands",
        ):
            self.assertIn(tok, lit_doc)


if __name__ == "__main__":
    unittest.main()
