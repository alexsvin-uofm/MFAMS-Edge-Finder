"""
Wave 3 Independent Opaque-Box End-to-End Test Suite (`Tiers 1–4`, 58 Tests).

Anchored strictly on `PROJECT.md § Interface Contracts` and verified Wave 1/2
public interfaces (`edge_finder`), organized by Tier:
  - Tier 1 (`TestTier1FeatureCoverage`): 24 tests (6 R2 + 6 R3 + 6 R4 + 6 Integration)
  - Tier 2 (`TestTier2BoundaryAndCornerCases`): 24 tests (6 R2 + 6 R3 + 6 R4 + 6 Integration)
  - Tier 3 (`TestTier3CrossFeatureCombinations`): 6 pairwise cross-module tests
  - Tier 4 (`TestTier4RealWorldScenarios`): 4 end-to-end real-world scenarios
"""

from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
from dataclasses import asdict, is_dataclass
import inspect
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import httpx

import edge_finder
from edge_finder.alpha_models import CrossAssetBasisEngine
from edge_finder.bus import UnifiedEventBus
from edge_finder.crypto_futures_equities import (
    BankrollTierComparisonEngine,
    BankrollTierSpec,
    _TIER_STRATEGY_TEMPLATES,
)
from edge_finder.live_ingestor import LiveIngestorSupervisor
from edge_finder.live_oracles import LiveOraclePoller, clamp_zero_lookahead
from edge_finder.market_scanner import (
    MarketAutoDiscoveryScanner,
    RuleHazardBreakdown,
    ScannedMarketOpportunity,
    StrategyFamily,
    build_default_scanner_snapshot,
)
from edge_finder.microstructure_toxicity import (
    SpilloverDispersionAndFomcEngine,
    VpinEvaluation,
)
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    PromotionStage,
    ResolutionEvent,
    TelemetryEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import SingleMarketState
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore, PortfolioLedger

from edge_finder.compounding_sim import (
    CompoundingConfig,
    ShortHorizonCompoundingOptimizer,
    build_default_compounding_snapshot,
)
from edge_finder.equities_spillover import (
    EquitiesAnd0dteSpilloverEngine,
    build_default_equities_snapshot,
)
from edge_finder.shadow_desk import (
    AutonomousShadowDesk,
    PromotionGateCheck,
    PromotionReadinessCard,
    ShadowSessionConfig,
    ShadowSessionReport,
    build_default_shadow_snapshot,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = REPO_ROOT / "ui" / "index.html"


# ══════════════════════════════════════════════════════════════════════════════
# OPAQUE-BOX FIXTURE & STRUCTURAL ACCESSOR HELPERS
# ══════════════════════════════════════════════════════════════════════════════


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return obj


def _get_field(obj: Any, *candidates: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        for name in candidates:
            if name in obj:
                return obj[name]
    else:
        for name in candidates:
            if hasattr(obj, name):
                return getattr(obj, name)
    return default


def _find_key_recursive(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            found = _find_key_recursive(v, key)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found = _find_key_recursive(item, key)
            if found is not None:
                return found
    elif is_dataclass(obj) and not isinstance(obj, type):
        return _find_key_recursive(asdict(obj), key)
    return None


def _make_opportunity(
    market_id: str,
    *,
    venue: str = "kalshi",
    title: str = "Test Market",
    strategy_family: str = StrategyFamily.KALSHI_NICHE_MAKER.value,
    category: str = "WEATHER",
    yes_bid_cents: float = 44.0,
    yes_ask_cents: float = 47.0,
    mutually_exclusive_slate: bool = False,
    event_ticker: str = "KXTEST-26NOV29",
    hazard_score: float = 0.0,
    recommended_action: str = "ALLOW",
    notes: str = "",
) -> ScannedMarketOpportunity:
    return ScannedMarketOpportunity(
        market_id=market_id,
        venue=venue,
        title=title,
        strategy_family=strategy_family,
        category=category,
        yes_bid_cents=yes_bid_cents,
        yes_ask_cents=yes_ask_cents,
        spread_cents=round(yes_ask_cents - yes_bid_cents, 4),
        volume_contracts=1200.0,
        open_interest=500.0,
        is_combo_or_negrisk=False,
        mutually_exclusive_slate=mutually_exclusive_slate,
        event_ticker=event_ticker,
        hazard=RuleHazardBreakdown(
            hazard_score=hazard_score,
            timezone_mismatch_flag=hazard_score >= 0.25,
            strict_vs_inclusive_flag=hazard_score >= 0.30,
            oracle_twap_mismatch_flag=hazard_score >= 0.50,
            uma_dispute_exposure_flag=hazard_score >= 0.70,
            non_stemming_mention_flag=False,
            penalties={"synthetic_hazard": hazard_score} if hazard_score > 0 else {},
            warnings=("Synthetic hazard",) if hazard_score > 0 else (),
            recommended_action=recommended_action,
        ),
        gross_edge_bps=480.0,
        fee_bps=45.0,
        queue_decay_factor=0.85,
        adjusted_velocity_annual_pct=140.0,
        rank_score=75.0,
        notes=notes,
    )


def _make_btc15m_profitable_stream(
    mkt_id: str = "KXBTC15M-26NOV29-95K",
    t0_ms: int = 1_764_000_000_000,
    *,
    profitable: bool = True,
) -> Tuple[List[ScannedMarketOpportunity], List[Any]]:
    opp = _make_opportunity(
        mkt_id,
        venue="kalshi",
        title="Bitcoin >= $95,000 at 15m close",
        strategy_family=StrategyFamily.CRYPTO_15M_MAKER_TWAP.value,
        category="CRYPTO_15M",
        yes_bid_cents=42.0,
        yes_ask_cents=45.0,
        event_ticker="KXBTC15M-26NOV29",
        hazard_score=0.0,
    )
    t0_ns = t0_ms * 1_000_000
    events: List[Any] = [
        L2SnapshotEvent(
            pair_id=mkt_id,
            venue=Venue.KALSHI,
            yes_bids=((42.0, 120.0),),
            yes_asks=((45.0, 120.0),),
            exchange_ts_ms=t0_ms,
            recv_ns=t0_ns,
            seq=1,
        )
    ]
    # 45 distinct 1-second CF BRTI ticks (>= 38 lock-in threshold for Pod5)
    for sec in range(45):
        ts_ms = t0_ms + 1_000 + sec * 1_000
        events.append(
            TelemetryEvent(
                pair_id=mkt_id,
                source="CF_BRTI_TICK",
                observed_ts_ms=ts_ms - 50,
                published_ts_ms=ts_ms,
                recv_ns=ts_ms * 1_000_000,
                payload={
                    "spot_price": 95_180.0,
                    "strike": 95_000.0,
                    "sigma_per_sqrt_sec": 22.0,
                },
            )
        )

    if profitable:
        mid_15s_bids, mid_15s_asks = ((80.0, 100.0),), ((84.0, 100.0),)
        mid_310s_bids, mid_310s_asks = ((90.0, 100.0),), ((93.0, 100.0),)
        outcome = 1
    else:
        mid_15s_bids, mid_15s_asks = ((15.0, 100.0),), ((18.0, 100.0),)
        mid_310s_bids, mid_310s_asks = ((10.0, 100.0),), ((12.0, 100.0),)
        outcome = 0

    events.extend(
        [
            L2SnapshotEvent(
                pair_id=mkt_id,
                venue=Venue.KALSHI,
                yes_bids=mid_15s_bids,
                yes_asks=mid_15s_asks,
                exchange_ts_ms=t0_ms + 65_000,
                recv_ns=(t0_ms + 65_000) * 1_000_000,
                seq=2,
            ),
            L2SnapshotEvent(
                pair_id=mkt_id,
                venue=Venue.KALSHI,
                yes_bids=mid_310s_bids,
                yes_asks=mid_310s_asks,
                exchange_ts_ms=t0_ms + 365_000,
                recv_ns=(t0_ms + 365_000) * 1_000_000,
                seq=3,
            ),
            ResolutionEvent(
                pair_id=mkt_id,
                venue=Venue.KALSHI,
                outcome_yes=outcome,
                close_ts_ms=t0_ms + 400_000,
                settlement_ts_ms=t0_ms + 401_000,
                recv_ns=(t0_ms + 401_000) * 1_000_000,
            ),
        ]
    )
    return [opp], events


def _waterfall_map(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        sid = _get_field(row, "strategy_id", "strategy", "code", "id")
        if sid is not None:
            out[str(sid)] = row
    return out


def _alloc_usd(row: Dict[str, Any]) -> float:
    val = _get_field(
        row,
        "allocated_usd",
        "allocation_usd",
        "deployable_usd",
        "capital_usd",
        "allocated_capital_usd",
        "target_capital_usd",
        default=0.0,
    )
    return float(val)


def _extract_horizon_map(sim_result: Any) -> Dict[int, Dict[str, Any]]:
    plain = _to_plain(sim_result)
    raw = _get_field(plain, "horizons", "horizon_results", "trajectories", "summary_by_horizon")
    out: Dict[int, Dict[str, Any]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            digits = "".join(ch for ch in str(k) if ch.isdigit())
            if digits:
                out[int(digits)] = _to_plain(v)
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            d_item = _to_plain(item)
            days = _get_field(d_item, "horizon_days", "days", "horizon")
            if days is not None:
                out[int(days)] = d_item
    return out


def _extract_quantile(h_row: Dict[str, Any], q_label: str) -> float:
    lower = q_label.lower()
    upper = q_label.upper()
    val = _get_field(
        h_row,
        lower,
        upper,
        f"{lower}_usd",
        f"{upper}_usd",
        f"{lower}_365d_usd",
        f"{upper}_365d_usd",
        f"wealth_{lower}",
        f"terminal_{lower}_usd",
    )
    if val is None and isinstance(h_row.get("percentiles"), dict):
        val = _get_field(h_row["percentiles"], lower, upper, q_label.lstrip("pP"))
    if val is None:
        raise AssertionError(f"Quantile {q_label!r} not found in {h_row}")
    return float(val)


def _extract_dd_breach_prob(row: Any) -> float:
    d = _to_plain(row)
    val = _get_field(
        d,
        "dd_breach_prob",
        "drawdown_breach_prob",
        "max_dd_breach_prob",
        "breach_prob",
        "p_dd_breach",
    )
    return float(val)


def _extract_milestone_days(sim_result: Any, target_usd: int) -> float:
    plain = _to_plain(sim_result)
    raw = _get_field(plain, "milestones", "milestone_stats", "wealth_milestones")
    candidates: List[Dict[str, Any]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            d = dict(_to_plain(v)) if isinstance(_to_plain(v), dict) else {"value": v}
            d.setdefault("_key", str(k))
            candidates.append(d)
    elif isinstance(raw, (list, tuple)):
        candidates = [_to_plain(x) for x in raw]

    for c in candidates:
        t_val = _get_field(c, "target_usd", "milestone_usd", "target", "threshold_usd")
        key_str = str(c.get("_key", ""))
        matched = False
        if t_val is not None and abs(float(t_val) - float(target_usd)) < 1.0:
            matched = True
        elif str(target_usd) in key_str or f"{target_usd // 1000}k" in key_str.lower():
            matched = True
        if matched:
            for field_name in (
                "expected_days_to_hit",
                "median_days_to_hit",
                "expected_days",
                "mean_days",
                "median_days",
                "p50_days",
                "days_to_hit",
                "closed_form_expected_days",
            ):
                if field_name in c and c[field_name] is not None:
                    return float(c[field_name])
    raise AssertionError(f"Milestone for ${target_usd} not found in {plain}")


def _extract_comparisons(sim_result: Any) -> Dict[str, Dict[str, Any]]:
    plain = _to_plain(sim_result)
    raw = _get_field(plain, "comparisons", "failure_modes", "failure_mode_comparisons", "benchmarks")
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            out[str(k)] = _to_plain(v)
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            d = _to_plain(item)
            name = _get_field(
                d,
                "strategy_name",
                "strategy_id",
                "name",
                "label",
                "strategy",
                "mode",
                "profile",
            )
            if name is not None:
                out[str(name)] = d
    return out


def _find_comparison(comp_map: Dict[str, Dict[str, Any]], needle: str) -> Dict[str, Any]:
    tokens = needle.lower().split()
    for k, v in comp_map.items():
        strategy_id = v.get("strategy_id", "") if isinstance(v, dict) else ""
        haystack = f"{k} {strategy_id}".lower()
        if tokens and all(tok in haystack for tok in tokens):
            return v
    raise AssertionError(f"Comparison entry matching {needle!r} not found in {list(comp_map.keys())}")


def _extract_js_function(html_text: str, fn_name: str) -> str:
    """Extracts a complete JS function body using comment- and quote-aware brace matching."""
    marker = f"function {fn_name}("
    start = html_text.index(marker)
    brace_start = html_text.index("{", start)
    depth = 0
    in_quote: Optional[str] = None
    in_line_comment = False
    in_block_comment = False
    escaped = False
    idx = brace_start
    n = len(html_text)
    while idx < n:
        ch = html_text[idx]
        nxt = html_text[idx + 1] if idx + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            idx += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                idx += 2
                continue
            idx += 1
            continue
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            idx += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            idx += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            idx += 2
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return html_text[start : idx + 1]
        idx += 1
    raise AssertionError(f"Unclosed JS function body for {fn_name}")


def _cli_help_text(cmd: str) -> str:
    import run_cockpit

    buf = io.StringIO()
    with patch.object(sys, "argv", ["run_cockpit.py", cmd, "--help"]):
        with redirect_stdout(buf):
            try:
                run_cockpit.main()
            except SystemExit:
                pass
    return buf.getvalue()


def _run_cli_json(argv: List[str]) -> Any:
    import run_cockpit

    buf = io.StringIO()
    with patch.object(sys, "argv", argv):
        with redirect_stdout(buf):
            run_cockpit.main()
    parsed = json.loads(buf.getvalue())
    json.dumps(parsed, allow_nan=False)
    return parsed


# ══════════════════════════════════════════════════════════════════════════════
# TIER 1 — FEATURE COVERAGE (24 TESTS)
# ══════════════════════════════════════════════════════════════════════════════


class TestTier1FeatureCoverage(unittest.TestCase):
    """Tier 1: Comprehensive positive/core coverage across R2, R3, R4, and Integration."""

    # ── Area 1A: R2 — Closed-Loop Autonomous Shadow Desk ──────────────────────

    def test_t1_r2_01_provision_from_opportunities_topologies(self) -> None:
        """T1-R2-01: Provision single, slate, and cross-venue pair topologies cleanly."""
        opps = [
            _make_opportunity(
                "KXHIGHCHI-26NOV29-T46",
                venue="kalshi",
                category="WEATHER",
                event_ticker="KXHIGHCHI-26NOV29",
                mutually_exclusive_slate=False,
                hazard_score=0.0,
            ),
            _make_opportunity(
                "KXTSA-26NOV29-2450",
                venue="kalshi",
                category="COUNTERS",
                event_ticker="KXTSA-26NOV29",
                mutually_exclusive_slate=True,
                hazard_score=0.10,
            ),
            _make_opportunity(
                "KXNCAAMBGAME-26NOV29-MICH",
                venue="kalshi",
                category="NCAAB",
                event_ticker="KXNCAAMBGAME-26NOV29",
                mutually_exclusive_slate=False,
                hazard_score=0.20,
                notes="cross_venue_pair",
            ),
        ]
        matched = [
            MatchedPair(
                pair_id="PAIR-NCAAB-MICH",
                title="Michigan vs Villanova",
                category="NCAAB",
                kalshi_ticker="KXNCAAMBGAME-26NOV29-MICH",
                poly_condition_id="0xcond_mich",
                poly_yes_token_id="tok_mich_y",
                poly_no_token_id="tok_mich_n",
            )
        ]
        cfg = ShadowSessionConfig(initial_cash_usd=10_000.0, max_hazard_score=0.25)
        desk = AutonomousShadowDesk(config=cfg)
        try:
            provisioned = desk.provision_from_opportunities(opps, matched_pairs=matched)
            self.assertIsInstance(provisioned, dict)
            self.assertIn("KXHIGHCHI-26NOV29-T46", provisioned["single_markets"])
            self.assertIn("KXTSA-26NOV29", provisioned["slates"])
            self.assertIn("PAIR-NCAAB-MICH", provisioned["cross_venue_pairs"])
            self.assertIn("KXTSA-26NOV29-2450", desk.bus.single_markets)
            self.assertIn("KXTSA-26NOV29-2450", desk.bus.slates["KXTSA-26NOV29"].legs)
        finally:
            desk.close()

    def test_t1_r2_02_run_recorded_session_live_shadow(self) -> None:
        """T1-R2-02: End-to-end LIVE_SHADOW recorded session produces clean fills & parity."""
        opps, events = _make_btc15m_profitable_stream()
        cfg = ShadowSessionConfig(
            mode=PromotionStage.LIVE_SHADOW,
            initial_cash_usd=10_000.0,
            vpin_guard_enabled=True,
        )
        desk = AutonomousShadowDesk(config=cfg)
        try:
            report = asyncio.run(desk.run_recorded_session(events=events, opportunities=opps))
            self.assertIsInstance(report, ShadowSessionReport)
            self.assertEqual(report.mode, PromotionStage.LIVE_SHADOW.value)
            self.assertGreater(report.events_processed, 0)
            self.assertEqual(report.sequence_gaps, 0)
            self.assertEqual(report.lookahead_violations, 0)
            self.assertGreaterEqual(report.orders_submitted, 1)
            self.assertGreaterEqual(report.fills_count, 1)
            self.assertTrue(report.double_entry_ok)
        finally:
            desk.close()

    def test_t1_r2_03_route_vpin_update_widen_and_pull(self) -> None:
        """T1-R2-03: route_vpin_update widens spreads at CDF=0.92 and pulls post_only at CDF=0.97."""
        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000
        mkt_id = "KXEARNINGS-26NOV29-INFL"
        opp = _make_opportunity(
            mkt_id,
            venue="kalshi",
            title="Will CEO say 'inflation' during Q3 earnings call?",
            strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
            category="EARNINGS",
            yes_bid_cents=44.0,
            yes_ask_cents=48.0,
            event_ticker="KXEARNINGS-26NOV29",
            hazard_score=0.0,
        )
        cfg = ShadowSessionConfig(initial_cash_usd=10_000.0, vpin_guard_enabled=True)
        desk = AutonomousShadowDesk(config=cfg)
        try:
            desk.provision_from_opportunities([opp])
            # Establish synced book + resting post_only order via public bus/guardian or Pod3
            snap_ev = L2SnapshotEvent(
                pair_id=mkt_id,
                venue=Venue.KALSHI,
                yes_bids=((44.0, 100.0),),
                yes_asks=((48.0, 100.0),),
                exchange_ts_ms=t0_ms,
                recv_ns=t0_ns,
                seq=1,
            )
            tel_ev = TelemetryEvent(
                pair_id=mkt_id,
                source="EARNINGS_TRANSCRIPT",
                observed_ts_ms=t0_ms + 500,
                published_ts_ms=t0_ms + 1_000,
                recv_ns=(t0_ms + 1_000) * 1_000_000,
                payload={
                    "snippet": "Revenue grew strongly this quarter.",
                    "prepared_fraction_elapsed": 0.2,
                },
            )
            vpin_widen = VpinEvaluation(
                vpin=0.45,
                vpin_cdf=0.92,
                alert_level="WIDEN_SPREADS",
                spread_multiplier=2.1,
                should_pull_quotes=False,
                bucket_count=10,
                window_n=5,
                sigma_dp=0.8,
                classification_mode="bvc",
            )
            mult = desk.route_vpin_update(mkt_id, vpin_widen, now_ns=t0_ns + 2_000_000_000)
            self.assertAlmostEqual(float(mult), 2.1, places=6)

            vpin_pull = VpinEvaluation(
                vpin=0.78,
                vpin_cdf=0.97,
                alert_level="PULL_QUOTES",
                spread_multiplier=2.35,
                should_pull_quotes=True,
                bucket_count=10,
                window_n=5,
                sigma_dp=0.8,
                classification_mode="bvc",
            )
            pull_tel = TelemetryEvent(
                pair_id=mkt_id,
                source="VPIN_TOXICITY",
                observed_ts_ms=t0_ms + 3_000,
                published_ts_ms=t0_ms + 3_000,
                recv_ns=(t0_ms + 3_000) * 1_000_000,
                payload=asdict(vpin_pull),
            )
            report = asyncio.run(
                desk.run_recorded_session(events=[snap_ev, tel_ev, pull_tel], opportunities=None)
            )
            self.assertGreaterEqual(report.vpin_pulls, 1)
        finally:
            desk.close()

    def test_t1_r2_04_slate_completeness_and_risk_caps(self) -> None:
        """T1-R2-04: Mutually-exclusive 3-leg Dutch-book slate triggers completeness scanner, Pod1 orders & RiskGuardian caps."""
        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000
        legs = [
            ("KXSLATE-26NOV29-L1", 22.0, 24.0, 0.0, 2400.0),
            ("KXSLATE-26NOV29-L2", 44.0, 46.0, 2401.0, 2450.0),
            ("KXSLATE-26NOV29-L3", 25.0, 27.0, 2451.0, None),
        ]
        opps = [
            _make_opportunity(
                mid,
                venue="kalshi",
                title=f"Slate Leg {idx}",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="COUNTERS",
                yes_bid_cents=bid,
                yes_ask_cents=ask,
                mutually_exclusive_slate=True,
                event_ticker="KXSLATE-26NOV29",
                hazard_score=0.0,
            )
            for idx, (mid, bid, ask, _lo, _hi) in enumerate(legs, 1)
        ]
        overrides = {
            mid: MarketInstrument(
                market_id=mid,
                kalshi_ticker=mid,
                title=f"Slate Leg {idx}",
                category="COUNTERS",
                slate_id="KXSLATE-26NOV29",
                strike_floor=lo,
                strike_cap=hi,
                venue=Venue.KALSHI,
                mutually_exclusive_slate=True,
            )
            for idx, (mid, _bid, _ask, lo, hi) in enumerate(legs, 1)
        }
        events = [
            L2SnapshotEvent(
                pair_id=mid,
                venue=Venue.KALSHI,
                yes_bids=((bid, 100.0),),
                yes_asks=((ask, 100.0),),
                exchange_ts_ms=t0_ms + idx * 100,
                recv_ns=t0_ns + idx * 100_000_000,
                seq=1,
            )
            for idx, (mid, bid, ask, _lo, _hi) in enumerate(legs, 1)
        ]
        events.append(
            TelemetryEvent(
                pair_id="KXSLATE-26NOV29",
                source="COUNTER_UPDATE",
                observed_ts_ms=t0_ms + 400,
                published_ts_ms=t0_ms + 500,
                recv_ns=t0_ns + 500_000_000,
                payload={
                    "current_count": 2420,
                    "baseline_remaining": 15.0,
                    "hours_remaining": 4.0,
                },
            )
        )
        desk = AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0))
        try:
            desk.provision_from_opportunities(opps, instrument_overrides=overrides)
            report = asyncio.run(desk.run_recorded_session(events=events, opportunities=None))
            self.assertGreaterEqual(report.completeness_signals_count, 1)
            self.assertGreaterEqual(report.orders_submitted, 1)
            self.assertTrue(report.double_entry_ok)
            self.assertEqual(report.sequence_gaps, 0)

            # Verify RiskGuardian exposure caps reject oversized single-market/single-order intent
            oversized = OrderIntent(
                client_order_id="CAP-TEST-OVERSIZED",
                strategy_id="POD1_COUNTER_SLATE",
                pair_id="KXSLATE-26NOV29-L1",
                kalshi_ticker="KXSLATE-26NOV29-L1",
                venue=Venue.KALSHI,
                action=OrderAction.BUY,
                side=OrderSide.NO,
                limit_price_cents=78.0,
                contracts=400,  # $312 notional > $250 fat-finger cap and > $200 2% single-market cap
                tif=TimeInForce.IOC,
                post_only=False,
                slate_id="KXSLATE-26NOV29",
                submitted_recv_ns=t0_ns + 600_000_000,
                rationale="Exposure cap verification",
            )
            rej = desk.guardian.submit_order(oversized, now_ns=t0_ns + 600_000_000)
            self.assertEqual(rej.status, OrderStatus.REJECTED)
            self.assertGreater(sum(desk.guardian.reject_counts.values()), 0)
        finally:
            desk.close()

    def test_t1_r2_05_promotion_readiness_card_passes(self) -> None:
        """T1-R2-05: Clean profitable shadow session with maker markouts & VPIN pull yields ready_for_canary=True."""
        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000
        make_id = "KXEARNINGS-26NOV29-MAKE"
        vpin_id = "KXEARNINGS-26NOV29-VPIN"
        opps = [
            _make_opportunity(
                make_id,
                venue="kalshi",
                title="Will CEO say 'guidance' during Q3 earnings call?",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="EARNINGS",
                yes_bid_cents=44.0,
                yes_ask_cents=48.0,
                event_ticker="KXEARNINGS-26NOV29-M",
                hazard_score=0.0,
            ),
            _make_opportunity(
                vpin_id,
                venue="kalshi",
                title="Will CEO say 'margin' during Q3 earnings call?",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="EARNINGS",
                yes_bid_cents=44.0,
                yes_ask_cents=48.0,
                event_ticker="KXEARNINGS-26NOV29-V",
                hazard_score=0.0,
            ),
        ]
        events = [
            # Resting Pod3 BUY NO @ 55c (YES 45c) on MAKE -> filled as MAKER at t0+200ms
            L2SnapshotEvent(
                pair_id=make_id,
                venue=Venue.KALSHI,
                yes_bids=((44.0, 100.0),),
                yes_asks=((48.0, 100.0),),
                exchange_ts_ms=t0_ms,
                recv_ns=t0_ns,
                seq=1,
            ),
            TradePrintEvent(
                pair_id=make_id,
                venue=Venue.KALSHI,
                side=OrderSide.YES,
                price_cents=46.0,
                size=30.0,
                exchange_ts_ms=t0_ms + 200,
                recv_ns=t0_ns + 200_000_000,
                trade_id="READY-MAKER-1",
            ),
            # Resting Pod3 BUY NO @ 55c on VPIN -> pulled by VPIN_TOXICITY at t0+3s
            L2SnapshotEvent(
                pair_id=vpin_id,
                venue=Venue.KALSHI,
                yes_bids=((44.0, 90.0),),
                yes_asks=((48.0, 90.0),),
                exchange_ts_ms=t0_ms + 500,
                recv_ns=t0_ns + 500_000_000,
                seq=1,
            ),
            TelemetryEvent(
                pair_id=vpin_id,
                source="VPIN_TOXICITY",
                observed_ts_ms=t0_ms + 3_000,
                published_ts_ms=t0_ms + 3_000,
                recv_ns=t0_ns + 3_000_000_000,
                payload=asdict(
                    VpinEvaluation(
                        vpin=0.79,
                        vpin_cdf=0.97,
                        alert_level="PULL_QUOTES",
                        spread_multiplier=2.35,
                        should_pull_quotes=True,
                        bucket_count=10,
                        window_n=5,
                        sigma_dp=0.6,
                        classification_mode="bvc",
                    )
                ),
            ),
            # Favorable +10s (mid 34c -> +11c) & +5m (mid 22c -> +23c) markout windows for short NO
            L2SnapshotEvent(
                pair_id=make_id,
                venue=Venue.KALSHI,
                yes_bids=((32.0, 100.0),),
                yes_asks=((36.0, 100.0),),
                exchange_ts_ms=t0_ms + 15_500,
                recv_ns=t0_ns + 15_500_000_000,
                seq=2,
            ),
            L2SnapshotEvent(
                pair_id=make_id,
                venue=Venue.KALSHI,
                yes_bids=((20.0, 100.0),),
                yes_asks=((24.0, 100.0),),
                exchange_ts_ms=t0_ms + 315_000,
                recv_ns=t0_ns + 315_000_000_000,
                seq=3,
            ),
            ResolutionEvent(
                pair_id=make_id,
                venue=Venue.KALSHI,
                outcome_yes=0,
                close_ts_ms=t0_ms + 319_000,
                settlement_ts_ms=t0_ms + 320_000,
                recv_ns=t0_ns + 320_000_000_000,
            ),
            ResolutionEvent(
                pair_id=vpin_id,
                venue=Venue.KALSHI,
                outcome_yes=0,
                close_ts_ms=t0_ms + 319_000,
                settlement_ts_ms=t0_ms + 320_000,
                recv_ns=t0_ns + 320_001_000_000,
            ),
        ]
        desk = AutonomousShadowDesk(
            ShadowSessionConfig(
                mode=PromotionStage.LIVE_SHADOW,
                initial_cash_usd=10_000.0,
                vpin_guard_enabled=True,
            )
        )
        try:
            report = asyncio.run(desk.run_recorded_session(events=events, opportunities=opps))
            self.assertGreater(report.net_pnl_usd, 0.0)
            self.assertEqual(report.sequence_gaps, 0)
            self.assertEqual(report.lookahead_violations, 0)
            self.assertTrue(report.double_entry_ok)
            self.assertGreater(report.markout_10s_avg_bps, 0.0)
            self.assertGreater(report.markout_5m_avg_bps, 0.0)
            self.assertGreaterEqual(report.vpin_pulls, 1)

            card = report.readiness
            self.assertIsInstance(card, PromotionReadinessCard)
            self.assertTrue(card.ready_for_canary)
            self.assertEqual(card.blocking_reasons, [])
            self.assertGreater(len(card.checks), 0)
            for chk in card.checks:
                self.assertIsInstance(chk, PromotionGateCheck)
                self.assertTrue(chk.name)
                self.assertTrue(chk.observed)
                self.assertTrue(chk.threshold)
                self.assertTrue(chk.passed)
        finally:
            desk.close()

    def test_t1_r2_06_build_default_shadow_snapshot(self) -> None:
        """T1-R2-06: build_default_shadow_snapshot returns strictly finite JSON-safe metrics scaled to bankroll."""
        snap_10k = build_default_shadow_snapshot(bankroll_usd=10_000.0)
        snap_25k = build_default_shadow_snapshot(bankroll_usd=25_000.0)
        self.assertIsInstance(snap_10k, dict)
        self.assertIsInstance(snap_25k, dict)
        json.dumps(snap_10k, allow_nan=False)
        json.dumps(snap_25k, allow_nan=False)

        self.assertAlmostEqual(float(snap_10k["bankroll_usd"]), 10_000.0, places=2)
        self.assertAlmostEqual(float(snap_25k["bankroll_usd"]), 25_000.0, places=2)
        eq_10k = float(_find_key_recursive(snap_10k, "total_equity_usd"))
        eq_25k = float(_find_key_recursive(snap_25k, "total_equity_usd"))
        self.assertGreater(eq_25k, eq_10k)
        self.assertGreater(int(_find_key_recursive(snap_10k, "events_processed")), 0)
        self.assertEqual(int(_find_key_recursive(snap_10k, "sequence_gaps")), 0)
        self.assertEqual(int(_find_key_recursive(snap_10k, "lookahead_violations")), 0)
        self.assertIs(_find_key_recursive(snap_10k, "double_entry_ok"), True)
        ready = _find_key_recursive(snap_10k, "ready_for_canary")
        self.assertIsInstance(ready, bool)

    # ── Area 1B: R3 — Short-Horizon Compounding Optimizer ─────────────────────

    def test_t1_r3_01_grossman_zhou_effective_fraction(self) -> None:
        """T1-R3-01: Grossman–Zhou drawdown-controlled fractional Kelly exact parity."""
        f0 = ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(
            f_kelly=0.20, current_dd=0.0, kappa=0.25, max_allowed_dd=0.20
        )
        f1 = ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(
            f_kelly=0.20, current_dd=0.10, kappa=0.25, max_allowed_dd=0.20
        )
        f2 = ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(
            f_kelly=0.20, current_dd=0.15, kappa=0.25, max_allowed_dd=0.20
        )
        self.assertAlmostEqual(f0, 0.05, places=9)
        self.assertAlmostEqual(f1, 0.025, places=9)
        self.assertAlmostEqual(f2, 0.0125, places=9)
        self.assertGreater(f0, f1)
        self.assertGreater(f1, f2)

    def test_t1_r3_02_maclean_first_passage_prob(self) -> None:
        """T1-R3-02: MacLean–Ziemba–Blazenko Optional Stopping first-passage probability."""
        p1 = ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(
            growth_rate=0.125, vol=0.50, target_multiple=2.0, floor_ratio=0.50
        )
        p2 = ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(
            growth_rate=0.25, vol=0.50, target_multiple=2.0, floor_ratio=0.50
        )
        self.assertAlmostEqual(p1, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(p2, 0.80, places=6)
        self.assertGreater(p2, p1)
        self.assertTrue(0.0 < p1 < 1.0)
        self.assertTrue(0.0 < p2 < 1.0)

    def test_t1_r3_03_waterfall_allocate_tiers(self) -> None:
        """T1-R3-03: Daily waterfall respects $5k futures, $25k PDT gate, Kyle ceilings, overflow, and HFT exclusion."""
        cfg = CompoundingConfig(enforce_pdt_gate=True)
        w_2500 = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(2_500.0, 0.0, cfg))
        w_15k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(15_000.0, 0.0, cfg))
        w_100k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(100_000.0, 0.0, cfg))
        w_250k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(250_000.0, 0.0, cfg))

        # $2.5k: Kalshi niche active, futures & PDT-gated equities ineligible and $0
        self.assertGreater(_alloc_usd(w_2500["KALSHI_NICHE_MAKER"]), 0.0)
        self.assertLessEqual(_alloc_usd(w_2500["KALSHI_NICHE_MAKER"]), 28_000.0)
        self.assertFalse(bool(w_2500["CME_MICRO_FUTURES_OFI"]["eligible"]))
        self.assertAlmostEqual(_alloc_usd(w_2500["CME_MICRO_FUTURES_OFI"]), 0.0, places=6)
        self.assertFalse(bool(w_2500["EQUITY_EARNINGS_VRP_PEAD"]["eligible"]))
        self.assertAlmostEqual(_alloc_usd(w_2500["EQUITY_EARNINGS_VRP_PEAD"]), 0.0, places=6)

        # $15k: CME Micros unlocked (eligible=True), Equities still PDT-blocked (eligible=False, $0)
        self.assertTrue(bool(w_15k["CME_MICRO_FUTURES_OFI"]["eligible"]))
        self.assertFalse(bool(w_15k["EQUITY_EARNINGS_VRP_PEAD"]["eligible"]))
        self.assertAlmostEqual(_alloc_usd(w_15k["EQUITY_EARNINGS_VRP_PEAD"]), 0.0, places=6)

        # $100k: niche pods strictly <= Kyle caps, PDT-gated equities active, HFT trap always $0
        self.assertLessEqual(_alloc_usd(w_100k["KALSHI_NICHE_MAKER"]), 28_000.0 + 1e-6)
        self.assertLessEqual(_alloc_usd(w_100k["WEATHER_ASOS_EMOS"]), 22_000.0 + 1e-6)
        self.assertLessEqual(_alloc_usd(w_100k["CRYPTO_15M_MAKER_TWAP"]), 45_000.0 + 1e-6)
        self.assertLessEqual(_alloc_usd(w_100k["PARLAY_COMBO_NEGRISK"]), 35_000.0 + 1e-6)
        self.assertGreater(_alloc_usd(w_100k["EQUITY_EARNINGS_VRP_PEAD"]), 0.0)
        # $250k: deployable ($162.5k) overflows niche caps into deep CME futures / cash-and-carry pods
        self.assertGreater(_alloc_usd(w_250k["CME_MICRO_FUTURES_OFI"]), 0.0)
        for m_map in (w_2500, w_15k, w_100k, w_250k):
            if "MACRO_MAINLINE_TAKER_VS_SIG" in m_map:
                self.assertAlmostEqual(_alloc_usd(m_map["MACRO_MAINLINE_TAKER_VS_SIG"]), 0.0, places=6)

    def test_t1_r3_04_simulate_horizons_and_percentiles(self) -> None:
        """T1-R3-04: Multi-horizon simulation produces ordered P5..P95 quantiles and valid breach probs."""
        cfg = CompoundingConfig(
            starting_bankroll_usd=2_500.0,
            horizons_days=(30, 90, 180, 365),
            num_paths=500,
            seed=42,
        )
        res = ShortHorizonCompoundingOptimizer.simulate(cfg)
        hmap = _extract_horizon_map(res)
        for h in (30, 90, 180, 365):
            self.assertIn(h, hmap)
            row = hmap[h]
            p5 = _extract_quantile(row, "p5")
            p25 = _extract_quantile(row, "p25")
            p50 = _extract_quantile(row, "p50")
            p75 = _extract_quantile(row, "p75")
            p95 = _extract_quantile(row, "p95")
            self.assertLessEqual(p5, p25)
            self.assertLessEqual(p25, p50)
            self.assertLessEqual(p50, p75)
            self.assertLessEqual(p75, p95)
            breach = _extract_dd_breach_prob(row)
            self.assertTrue(0.0 <= breach <= 1.0)

        p50_30 = _extract_quantile(hmap[30], "p50")
        p50_90 = _extract_quantile(hmap[90], "p50")
        p50_180 = _extract_quantile(hmap[180], "p50")
        p50_365 = _extract_quantile(hmap[365], "p50")
        self.assertGreater(p50_30, 2_500.0)
        self.assertGreater(p50_90, p50_30)
        self.assertGreater(p50_180, p50_90)
        self.assertGreater(p50_365, p50_180)

    def test_t1_r3_05_simulate_milestones_and_failure_modes(self) -> None:
        """T1-R3-05: Milestones ($10k/$25k/$100k) ordered; GZ Quarter-Kelly beats failure modes."""
        cfg = CompoundingConfig(
            starting_bankroll_usd=2_500.0,
            horizons_days=(30, 90, 180, 365),
            num_paths=500,
            seed=42,
        )
        res = ShortHorizonCompoundingOptimizer.simulate(cfg)
        d10 = _extract_milestone_days(res, 10_000)
        d25 = _extract_milestone_days(res, 25_000)
        d100 = _extract_milestone_days(res, 100_000)
        self.assertLessEqual(d10, d25)
        self.assertLessEqual(d25, d100)

        h365 = _extract_horizon_map(res)[365]
        gz_p50 = _extract_quantile(h365, "p50")
        gz_dd = _extract_dd_breach_prob(h365)

        comps = _extract_comparisons(res)
        full_kelly = _find_comparison(comps, "Full Kelly")
        naive_15m = _find_comparison(comps, "Naive 15m")
        uncapped_0dte = _find_comparison(comps, "Uncapped Retail 0DTE")

        self.assertLess(gz_dd, _extract_dd_breach_prob(full_kelly))
        self.assertGreater(gz_p50, _extract_quantile(naive_15m, "p50"))
        self.assertGreater(gz_p50, _extract_quantile(uncapped_0dte, "p50"))

    def test_t1_r3_06_build_default_compounding_snapshot_deterministic(self) -> None:
        """T1-R3-06: build_default_compounding_snapshot is bit-identical and strictly JSON-finite."""
        s1 = build_default_compounding_snapshot(starting_bankroll_usd=2_500.0)
        s2 = build_default_compounding_snapshot(starting_bankroll_usd=2_500.0)
        self.assertEqual(s1, s2)
        json.dumps(s1, allow_nan=False)
        self.assertIsNotNone(_extract_horizon_map(s1).get(365))
        self.assertGreater(len(_extract_comparisons(s1)), 0)

    # ── Area 1C: R4 — Equities, 0DTE Gamma & Intraday Futures Spillover ───────

    def test_t1_r4_01_kxinx_vs_spxw_digital_wedge_positive_gex(self) -> None:
        """T1-R4-01: Breeden–Litzenberger finite-diff sign is +0.50, skew matches CrossAssetBasisEngine, GEX pins."""
        t_yr = 1.0 / (252.0 * 6.5)
        sig = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.0005,
            kalshi_yes_bid_cents=47.0,
            kalshi_yes_ask_cents=49.0,
            dealer_net_gex_usd_per_1pct=1_200_000_000.0,
            time_years=t_yr,
            risk_free_rate=0.0,
        )
        p_spread_raw = _get_field(
            sig,
            "p_spread",
            "finite_diff_prob",
            "digital_spread_prob",
            "bl_spread_prob",
            "spread_digital_prob",
        )
        self.assertIsNotNone(p_spread_raw)
        p_spread = float(p_spread_raw)
        self.assertAlmostEqual(p_spread, 0.50, places=9)

        p_skew_raw = _get_field(
            sig,
            "p_black76_skew",
            "p_skew_adjusted",
            "skew_adjusted_prob",
            "black76_skew_prob",
            "model_prob",
            "p_model",
        )
        self.assertIsNotNone(p_skew_raw)
        p_skew = float(p_skew_raw)
        ref_skew = CrossAssetBasisEngine.breeden_litzenberger_digital_call(
            6000.0, 6000.0, t_yr, 0.16, -0.0005, risk_free_rate=0.0
        )
        self.assertAlmostEqual(p_skew, ref_skew, places=6)
        self.assertGreater(p_skew, 0.50)

        regime = str(_get_field(sig, "gex_regime", "regime"))
        self.assertEqual(regime, "POSITIVE_GEX_PIN")

        edge_raw = _get_field(
            sig,
            "best_net_edge_cents",
            "edge_cents",
            "net_edge_cents",
            "wedge_cents",
            "edge_vs_ask_cents",
            "kalshi_edge_cents",
        )
        self.assertIsNotNone(edge_raw)
        self.assertGreater(float(edge_raw), 0.0)

    def test_t1_r4_02_kxinx_vs_spxw_negative_gex_cascade(self) -> None:
        """T1-R4-02: Negative dealer net GEX classifies as NEGATIVE_GEX_CASCADE."""
        sig = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.0005,
            kalshi_yes_bid_cents=47.0,
            kalshi_yes_ask_cents=49.0,
            dealer_net_gex_usd_per_1pct=-950_000_000.0,
            dealer_charm_usd_per_hr=-150_000_000.0,
        )
        regime = str(_get_field(sig, "gex_regime", "regime"))
        self.assertEqual(regime, "NEGATIVE_GEX_CASCADE")

    def test_t1_r4_03_decompose_overnight_vs_intraday(self) -> None:
        """T1-R4-03: Lou–Polk–Skouras overnight/intraday decomposition & tug-of-war reversal flag."""
        case_a = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
            prev_close=598.0,
            open_price=603.0,
            current_or_close=600.0,
            auction_imbalance_shares=-2_000_000.0,
            avg_daily_volume_shares=60_000_000.0,
            trailing_20d_overnight_bps=18.0,
        )
        r_on_a = float(_get_field(case_a, "r_on", "overnight_return", "overnight_ret"))
        r_id_a = float(_get_field(case_a, "r_id", "intraday_return", "intraday_ret"))
        flag_a_raw = _get_field(
            case_a,
            "is_tug_of_war_reversal",
            "tug_of_war_reversal",
            "is_tug_of_war",
            "reversal_flag",
            "tug_of_war",
        )
        self.assertIsNotNone(flag_a_raw)
        self.assertGreater(r_on_a, 0.0)
        self.assertLess(r_id_a, 0.0)
        self.assertTrue(bool(flag_a_raw))

        case_b = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
            prev_close=598.0,
            open_price=600.0,
            current_or_close=603.0,
        )
        r_on_b = float(_get_field(case_b, "r_on", "overnight_return", "overnight_ret"))
        r_id_b = float(_get_field(case_b, "r_id", "intraday_return", "intraday_ret"))
        flag_b_raw = _get_field(
            case_b,
            "is_tug_of_war_reversal",
            "tug_of_war_reversal",
            "is_tug_of_war",
            "reversal_flag",
            "tug_of_war",
        )
        self.assertIsNotNone(flag_b_raw)
        self.assertGreater(r_on_b, 0.0)
        self.assertGreater(r_id_b, 0.0)
        self.assertFalse(bool(flag_b_raw))

    def test_t1_r4_04_evaluate_micro_futures_orb_mes_mnq_mbt(self) -> None:
        """T1-R4-04: Micro-futures ORB sizes MES, MNQ, MBT with 0.10*ATR stop & CME fees."""
        cases = [
            ("MES", 6010.0, 6000.0, 6011.0, 40.0, 5.0, 0.52),
            ("MNQ", 21020.0, 21000.0, 21025.0, 180.0, 2.0, 0.52),
            ("MBT", 95200.0, 95000.0, 95250.0, 2500.0, 0.10, 1.32),
        ]
        for sym, hi, lo, px, atr, mult, exp_fee in cases:
            sig = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
                symbol=sym,
                or_high=hi,
                or_low=lo,
                current_price=px,
                atr_14d=atr,
                rvol_pct=145.0,
                account_equity_usd=15_000.0,
                risk_frac=0.01,
                slippage_ticks=1.0,
            )
            contracts = int(_get_field(sig, "contracts", "qty", "position_contracts"))
            direction = str(_get_field(sig, "direction", "side", "signal", "action")).upper()
            fee_raw = _get_field(sig, "fee_per_side_usd", "commission_per_side_usd")
            self.assertIsNotNone(fee_raw)
            fee = float(fee_raw)
            self.assertGreaterEqual(contracts, 1)
            self.assertIn("LONG", direction)
            self.assertAlmostEqual(fee, exp_fee, places=2)
            self.assertLessEqual(contracts * (0.10 * atr * mult), 150.0 + 1e-6)

    def test_t1_r4_05_map_kalshi_macro_to_etf_betas(self) -> None:
        """T1-R4-05: Macro probability shock maps to TLT/KRE/IWM/SMH with hawkish/dovish sign flip."""
        hawkish = EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
            event_ticker="KXFED-26DEC-T425", delta_prob=0.25, baseline_prob=0.55
        )
        dovish = EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
            event_ticker="KXFED-26DEC-T425", delta_prob=-0.25, baseline_prob=0.55
        )
        hawk_map = {str(_get_field(x, "etf_ticker", "etf", "symbol", "ticker")): x for x in hawkish}
        dov_map = {str(_get_field(x, "etf_ticker", "etf", "symbol", "ticker")): x for x in dovish}
        for etf in ("TLT", "KRE", "IWM", "SMH"):
            self.assertIn(etf, hawk_map)
            self.assertIn(etf, dov_map)
            h_raw = _get_field(
                hawk_map[etf],
                "expected_etf_move_bps",
                "projected_return_bps",
                "expected_move_bps",
                "projected_impact_bps",
                "impact_bps",
                "expected_return_pct",
            )
            d_raw = _get_field(
                dov_map[etf],
                "expected_etf_move_bps",
                "projected_return_bps",
                "expected_move_bps",
                "projected_impact_bps",
                "impact_bps",
                "expected_return_pct",
            )
            self.assertIsNotNone(h_raw)
            self.assertIsNotNone(d_raw)
            h_imp = float(h_raw)
            d_imp = float(d_raw)
            self.assertAlmostEqual(h_imp, -d_imp, places=6)
            self.assertLess(h_imp, 0.0)
            self.assertGreater(d_imp, 0.0)

    def test_t1_r4_06_build_default_equities_snapshot(self) -> None:
        """T1-R4-06: build_default_equities_snapshot exposes all 4 R4 pillars in strict finite JSON."""
        snap = build_default_equities_snapshot(starting_equity_usd=15_000.0)
        self.assertIsInstance(snap, dict)
        json.dumps(snap, allow_nan=False)
        serialized = json.dumps(snap, allow_nan=False)
        for token in ("TLT", "KRE", "IWM", "SMH", "MES", "MNQ", "MBT"):
            self.assertIn(token, serialized)

    # ── Area 1D: Integration — Server, CLI, Package Exports & UI Parity ──────

    def test_t1_int_01_fastapi_get_shadow(self) -> None:
        """T1-INT-01: GET /api/shadow returns 200 finite JSON and preserves /api/state."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t1_int_01.db")
            try:
                bus = UnifiedEventBus()
                client = TestClient(create_cockpit_app(bus, ledger, UI_HTML_PATH))
                resp = client.get("/api/shadow")
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                json.dumps(data, allow_nan=False)
                ref = build_default_shadow_snapshot()
                self.assertEqual(set(data.keys()), set(ref.keys()))

                state_resp = client.get("/api/state")
                self.assertEqual(state_resp.status_code, 200)
                json.dumps(state_resp.json(), allow_nan=False)
            finally:
                ledger.close()

    def test_t1_int_02_fastapi_get_compound(self) -> None:
        """T1-INT-02: GET /api/compound honors bankroll_usd, max_dd, kappa, and enforce_pdt."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t1_int_02.db")
            try:
                client = TestClient(create_cockpit_app(UnifiedEventBus(), ledger, UI_HTML_PATH))
                r_off = client.get(
                    "/api/compound?bankroll_usd=15000&max_dd=0.20&kappa=0.25&enforce_pdt=false"
                )
                r_on = client.get(
                    "/api/compound?bankroll_usd=15000&max_dd=0.20&kappa=0.25&enforce_pdt=true"
                )
                self.assertEqual(r_off.status_code, 200)
                self.assertEqual(r_on.status_code, 200)
                d_off = r_off.json()
                d_on = r_on.json()
                json.dumps(d_off, allow_nan=False)
                json.dumps(d_on, allow_nan=False)
                self.assertAlmostEqual(
                    float(_find_key_recursive(d_off, "starting_bankroll_usd")), 15_000.0, places=2
                )
                self.assertIs(_find_key_recursive(d_off, "enforce_pdt_gate"), False)
                self.assertIs(_find_key_recursive(d_on, "enforce_pdt_gate"), True)
            finally:
                ledger.close()

    def test_t1_int_03_fastapi_get_equities(self) -> None:
        """T1-INT-03: GET /api/equities returns 200 finite JSON matching $25k equity sizing."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t1_int_03.db")
            try:
                client = TestClient(create_cockpit_app(UnifiedEventBus(), ledger, UI_HTML_PATH))
                resp = client.get("/api/equities?equity_usd=25000")
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                json.dumps(data, allow_nan=False)
                ref = build_default_equities_snapshot(25_000.0)
                self.assertEqual(set(data.keys()), set(ref.keys()))
                self.assertAlmostEqual(float(data["starting_equity_usd"]), 25_000.0, places=2)
                self.assertIs(data["pdt_eligible"], True)
                self.assertAlmostEqual(
                    float(data["micro_futures_orb"]["risk_budget_usd"]), 250.0, places=2
                )
            finally:
                ledger.close()

    def test_t1_int_04_cli_shadow_compound_equities(self) -> None:
        """T1-INT-04: run_cockpit.py shadow/compound/equities work in --json and text modes."""
        import run_cockpit

        for cmd in ("shadow", "compound", "equities"):
            payload = _run_cli_json(["run_cockpit.py", cmd, "--json"])
            self.assertIsInstance(payload, dict)

            buf = io.StringIO()
            with patch.object(sys, "argv", ["run_cockpit.py", cmd]):
                with redirect_stdout(buf):
                    run_cockpit.main()
            self.assertGreater(len(buf.getvalue().strip()), 20)

    def test_t1_int_05_package_exports_preserve_and_extend(self) -> None:
        """T1-INT-05: edge_finder.__all__ preserves all 159 Wave 1/2 exports + adds Wave 3."""
        self.assertEqual(len(edge_finder.__all__), len(set(edge_finder.__all__)))
        self.assertGreater(len(edge_finder.__all__), 159)
        for name in edge_finder.__all__:
            self.assertTrue(hasattr(edge_finder, name), f"Missing export: {name}")

        required_wave3 = (
            "AutonomousShadowDesk",
            "ShadowSessionConfig",
            "ShadowSessionReport",
            "PromotionReadinessCard",
            "PromotionGateCheck",
            "build_default_shadow_snapshot",
            "ShortHorizonCompoundingOptimizer",
            "CompoundingConfig",
            "build_default_compounding_snapshot",
            "EquitiesAnd0dteSpilloverEngine",
            "build_default_equities_snapshot",
        )
        for sym in required_wave3:
            self.assertIn(sym, edge_finder.__all__)
            self.assertTrue(hasattr(edge_finder, sym))

    def test_t1_int_06_ui_wave3_dom_and_js_parity_markers(self) -> None:
        """T1-INT-06: ui/index.html exposes all 5 Wave 3 offline JS calculators & preserves Wave 1/2."""
        html_text = UI_HTML_PATH.read_text(encoding="utf-8")
        for marker in (
            "grossmanZhouFractionOffline",
            "simulateCompoundingOffline",
            "evaluateKxinxSpxwWedgeOffline",
            "evaluateMicroOrbOffline",
            "buildDefaultShadowOffline",
            "/api/shadow",
            "/api/compound",
            "/api/equities",
            "walkAskLadder",
            "compareKalshiVsPolymarket15mOffline",
            "scoreRuleHazardOffline",
            "evaluateVpinOffline",
            "Paper Trade (50 contracts)",
        ):
            self.assertIn(marker, html_text)
        all_ids = re.findall(r'\bid="([^"]+)"', html_text)
        self.assertEqual(len(all_ids), len(set(all_ids)))


# ══════════════════════════════════════════════════════════════════════════════
# TIER 2 — BOUNDARY & CORNER CASES (24 TESTS)
# ══════════════════════════════════════════════════════════════════════════════


class TestTier2BoundaryAndCornerCases(unittest.TestCase):
    """Tier 2: Boundary conditions, error handling, and math/regulatory edge cases."""

    # ── Area 2A: R2 — shadow_desk.py Boundaries ───────────────────────────────

    def test_t2_r2_01_hazard_score_exact_boundary(self) -> None:
        """T2-R2-01: max_hazard_score=0.25 admits h=0.25 and rejects h=0.2501."""
        opps = [
            _make_opportunity("KXMKT-ALLOW-25", hazard_score=0.25, recommended_action="CAUTION_WIDEN"),
            _make_opportunity("KXMKT-REJECT-2501", hazard_score=0.2501, recommended_action="CAUTION_WIDEN"),
        ]
        desk = AutonomousShadowDesk(ShadowSessionConfig(max_hazard_score=0.25))
        try:
            provisioned = desk.provision_from_opportunities(opps)
            flat_ids = {mid for ids in provisioned.values() for mid in ids}
            self.assertIn("KXMKT-ALLOW-25", flat_ids)
            self.assertNotIn("KXMKT-REJECT-2501", flat_ids)
        finally:
            desk.close()

    def test_t2_r2_02_sequence_gap_blocks_canary(self) -> None:
        """T2-R2-02: Kalshi seq jump (1 -> 3) triggers sequence_gaps >= 1 and ready_for_canary=False."""
        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000
        mkt_id = "KXMKT-SEQGAP"
        opp = _make_opportunity(mkt_id, hazard_score=0.0)
        events = [
            L2SnapshotEvent(
                pair_id=mkt_id,
                venue=Venue.KALSHI,
                yes_bids=((45.0, 100.0),),
                yes_asks=((48.0, 100.0),),
                exchange_ts_ms=t0_ms,
                recv_ns=t0_ns,
                seq=1,
            ),
            L2DeltaEvent(
                pair_id=mkt_id,
                venue=Venue.KALSHI,
                side=BookSide.BID,
                price_cents=46.0,
                new_size=50.0,
                is_absolute_size=True,
                exchange_ts_ms=t0_ms + 1_000,
                recv_ns=t0_ns + 1_000_000_000,
                seq=3,
            ),
        ]
        desk = AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0))
        try:
            report = asyncio.run(desk.run_recorded_session(events=events, opportunities=[opp]))
            self.assertGreaterEqual(report.sequence_gaps, 1)
            self.assertFalse(report.readiness.ready_for_canary)
            self.assertGreater(len(report.readiness.blocking_reasons), 0)
        finally:
            desk.close()

    def test_t2_r2_03_zero_lookahead_violation_rejected(self) -> None:
        """T2-R2-03: TelemetryEvent and clamp_zero_lookahead enforce published_ts_ms >= observed_ts_ms."""
        with self.assertRaises(ValueError):
            TelemetryEvent(
                pair_id="KXMKT-LOOKAHEAD",
                source="COUNTER_UPDATE",
                observed_ts_ms=2_000,
                published_ts_ms=1_000,
                recv_ns=2_000_000_000,
                payload={"current_count": 100},
            )
        with self.assertRaises(ValueError):
            clamp_zero_lookahead(observed_ts_ms=2_000, published_ts_ms=1_000, strict=True)

    def test_t2_r2_04_negative_pnl_or_markout_fails_readiness(self) -> None:
        """T2-R2-04: Negative PnL / negative markout session fails PromotionReadinessCard."""
        opps, events = _make_btc15m_profitable_stream(profitable=False)
        desk = AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0))
        try:
            report = asyncio.run(desk.run_recorded_session(events=events, opportunities=opps))
            self.assertTrue(report.double_entry_ok)
            self.assertEqual(report.sequence_gaps, 0)
            self.assertLess(report.net_pnl_usd, 0.0)
            self.assertFalse(report.readiness.ready_for_canary)
            self.assertGreater(len(report.readiness.blocking_reasons), 0)
            self.assertTrue(any(not chk.passed for chk in report.readiness.checks))
        finally:
            desk.close()

    def test_t2_r2_05_empty_events_and_opportunities_safe(self) -> None:
        """T2-R2-05: Empty event stream and empty opportunity list complete without crashing."""
        desk = AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0))
        try:
            report = asyncio.run(desk.run_recorded_session(events=[], opportunities=[]))
            self.assertEqual(report.events_processed, 0)
            self.assertEqual(report.orders_submitted, 0)
            self.assertEqual(report.fills_count, 0)
            self.assertTrue(report.double_entry_ok)
            self.assertFalse(report.readiness.ready_for_canary)
        finally:
            desk.close()

    def test_t2_r2_06_windows_sqlite_wal_close_cleanup(self) -> None:
        """T2-R2-06: Disk db_path closes SQLite WAL handles cleanly and close() is idempotent."""
        opps, events = _make_btc15m_profitable_stream(profitable=True)
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "win_shadow.db"
            desk = AutonomousShadowDesk(ShadowSessionConfig(db_path=db_file))
            try:
                report = asyncio.run(desk.run_recorded_session(events=events, opportunities=opps))
                self.assertTrue(report.double_entry_ok)
                self.assertTrue(db_file.exists())
            finally:
                desk.close()
                desk.close()

    # ── Area 2B: R3 — compounding_sim.py Boundaries ───────────────────────────

    def test_t2_r3_01_grossman_zhou_drawdown_clamp_and_zeros(self) -> None:
        """T2-R3-01: Grossman–Zhou fraction clamps strictly at 0.0 when dd >= max_dd or f_kelly <= 0."""
        self.assertEqual(
            ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(
                0.20, 0.20, kappa=0.25, max_allowed_dd=0.20
            ),
            0.0,
        )
        self.assertEqual(
            ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(
                0.20, 0.45, kappa=0.25, max_allowed_dd=0.20
            ),
            0.0,
        )
        self.assertEqual(
            ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(0.0, 0.05),
            0.0,
        )
        self.assertEqual(
            ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(-0.10, 0.0),
            0.0,
        )
        try:
            edge = ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(
                0.20, 0.05, kappa=0.25, max_allowed_dd=0.0
            )
            self.assertTrue(math.isfinite(edge) and edge == 0.0)
        except ValueError:
            pass

    def test_t2_r3_02_maclean_lhopital_negative_drift_zero_vol(self) -> None:
        """T2-R3-02: MacLean first-passage handles g=0 L'Hopital limit, g<0, and vol=0 safely."""
        p_a = ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(0.0, 0.40, 2.0, 0.50)
        self.assertAlmostEqual(p_a, 0.50, places=6)

        p_b = ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(0.0, 0.40, 4.0, 0.80)
        expected_b = -math.log(0.80) / (math.log(4.0) - math.log(0.80))
        self.assertAlmostEqual(p_b, expected_b, places=6)

        p_c = ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(-0.10, 0.40, 2.0, 0.50)
        self.assertTrue(0.0 <= p_c < 0.50)

        p_d = ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(0.10, 0.0, 2.0, 0.50)
        self.assertTrue(math.isfinite(p_d) and 0.0 <= p_d <= 1.0)

    def test_t2_r3_03_finra_pdt_boundary_and_2026_toggle(self) -> None:
        """T2-R3-03: EQUITY_EARNINGS_VRP_PEAD respects $24,999.99 vs $25,000.00 and enforce_pdt_gate=False."""
        cfg_on = CompoundingConfig(enforce_pdt_gate=True)
        cfg_off = CompoundingConfig(enforce_pdt_gate=False)

        below_on = _waterfall_map(
            ShortHorizonCompoundingOptimizer.waterfall_allocate(24_999.99, 0.0, cfg_on)
        )
        at_on = _waterfall_map(
            ShortHorizonCompoundingOptimizer.waterfall_allocate(25_000.00, 0.0, cfg_on)
        )
        below_off = _waterfall_map(
            ShortHorizonCompoundingOptimizer.waterfall_allocate(24_999.99, 0.0, cfg_off)
        )
        at_100k_on = _waterfall_map(
            ShortHorizonCompoundingOptimizer.waterfall_allocate(100_000.00, 0.0, cfg_on)
        )

        # Under enforce_pdt_gate=True, $24,999.99 is strictly blocked while $25,000.00 unlocks eligibility
        self.assertFalse(bool(below_on["EQUITY_EARNINGS_VRP_PEAD"]["eligible"]))
        self.assertAlmostEqual(_alloc_usd(below_on["EQUITY_EARNINGS_VRP_PEAD"]), 0.0, places=6)
        self.assertTrue(bool(at_on["EQUITY_EARNINGS_VRP_PEAD"]["eligible"]))
        self.assertGreater(_alloc_usd(at_100k_on["EQUITY_EARNINGS_VRP_PEAD"]), 0.0)

        # When 2026 Reg Notice 26-10 toggle disables PDT gate, $24,999.99 is eligible with $5,000 pool floor
        eq_off = below_off["EQUITY_EARNINGS_VRP_PEAD"]
        self.assertTrue(bool(eq_off["eligible"]))
        self.assertAlmostEqual(float(eq_off["required_pool_usd"]), 5_000.0, places=2)
        below_5k_off = _waterfall_map(
            ShortHorizonCompoundingOptimizer.waterfall_allocate(4_999.99, 0.0, cfg_off)
        )
        self.assertFalse(bool(below_5k_off["EQUITY_EARNINGS_VRP_PEAD"]["eligible"]))

    def test_t2_r3_04_kyle_cap_saturation_ceilings(self) -> None:
        """T2-R3-04: Niche templates saturate strictly at $28k/$22k/$45k/$35k Kyle ceilings."""
        cfg = CompoundingConfig(enforce_pdt_gate=True)
        w_500k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(500_000.0, 0.0, cfg))
        caps = {
            "KALSHI_NICHE_MAKER": 28_000.0,
            "WEATHER_ASOS_EMOS": 22_000.0,
            "CRYPTO_15M_MAKER_TWAP": 45_000.0,
            "PARLAY_COMBO_NEGRISK": 35_000.0,
        }
        niche_sum = 0.0
        for sid, cap in caps.items():
            alloc = _alloc_usd(w_500k[sid])
            self.assertLessEqual(alloc, cap + 1e-6)
            niche_sum += alloc
        self.assertLessEqual(niche_sum, 130_000.0 + 1e-6)
        total_alloc = sum(_alloc_usd(r) for r in w_500k.values())
        self.assertLessEqual(total_alloc, 500_000.0 + 1e-6)

    def test_t2_r3_05_drawdown_floor_shutdown_and_tiny_bankroll(self) -> None:
        """T2-R3-05: Drawdown floor halts waterfall allocation; $100 bankroll simulates cleanly."""
        cfg = CompoundingConfig(max_allowed_dd=0.20)
        halted = ShortHorizonCompoundingOptimizer.waterfall_allocate(50_000.0, 0.20, cfg)
        self.assertAlmostEqual(sum(_alloc_usd(r) for r in halted), 0.0, places=9)

        tiny_res = ShortHorizonCompoundingOptimizer.simulate(
            CompoundingConfig(starting_bankroll_usd=100.0, num_paths=50, seed=42)
        )
        h30 = _extract_horizon_map(tiny_res)[30]
        self.assertTrue(math.isfinite(_extract_quantile(h30, "p50")))

    def test_t2_r3_06_maclean_first_passage_monotonicity(self) -> None:
        """T2-R3-06: First-passage probability is monotonic in growth_rate, target_multiple, floor_ratio."""
        g_vals = [
            ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(g, 0.45, 2.0, 0.60)
            for g in (0.05, 0.15, 0.30)
        ]
        self.assertTrue(g_vals[0] < g_vals[1] < g_vals[2])

        h_vals = [
            ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(0.15, 0.45, h, 0.60)
            for h in (1.5, 2.0, 4.0)
        ]
        self.assertTrue(h_vals[0] > h_vals[1] > h_vals[2])

        l_vals = [
            ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(0.15, 0.45, 2.0, lam)
            for lam in (0.5, 0.7, 0.9)
        ]
        self.assertTrue(l_vals[0] > l_vals[1] > l_vals[2])

    # ── Area 2C: R4 — equities_spillover.py Boundaries ────────────────────────

    def test_t2_r4_01_breeden_litzenberger_sign_and_bounds(self) -> None:
        """T2-R4-01: Breeden–Litzenberger finite diff preserves + sign and clamps to [0, 1]."""
        sig_norm = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.16,
            d_iv_d_strike=0.0,
            kalshi_yes_bid_cents=48.0,
            kalshi_yes_ask_cents=50.0,
            dealer_net_gex_usd_per_1pct=1e8,
            risk_free_rate=0.0,
        )
        p_norm = float(
            _get_field(sig_norm, "p_spread", "finite_diff_prob", "digital_spread_prob", "bl_spread_prob")
        )
        self.assertAlmostEqual(p_norm, 0.50, places=9)

        sig_inv = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=14.0,
            call_upper=16.0,
            iv_at_strike=0.16,
            d_iv_d_strike=0.0,
            kalshi_yes_bid_cents=48.0,
            kalshi_yes_ask_cents=50.0,
            dealer_net_gex_usd_per_1pct=1e8,
            risk_free_rate=0.0,
        )
        p_inv = float(
            _get_field(sig_inv, "p_spread", "finite_diff_prob", "digital_spread_prob", "bl_spread_prob")
        )
        self.assertTrue(0.0 <= p_inv <= 1.0)

        sig_steep = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=30.0,
            call_upper=5.0,
            iv_at_strike=0.16,
            d_iv_d_strike=0.0,
            kalshi_yes_bid_cents=48.0,
            kalshi_yes_ask_cents=50.0,
            dealer_net_gex_usd_per_1pct=1e8,
            risk_free_rate=0.0,
        )
        p_steep = float(
            _get_field(sig_steep, "p_spread", "finite_diff_prob", "digital_spread_prob", "bl_spread_prob")
        )
        self.assertTrue(0.0 <= p_steep <= 1.0)

        try:
            sig_bad = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
                spot_spx=6000.0,
                strike=6000.0,
                dk=0.0,
                call_lower=25.0,
                call_upper=15.0,
                iv_at_strike=0.16,
                d_iv_d_strike=0.0,
                kalshi_yes_bid_cents=48.0,
                kalshi_yes_ask_cents=50.0,
                dealer_net_gex_usd_per_1pct=1e8,
                risk_free_rate=0.0,
            )
            p_bad = float(
                _get_field(sig_bad, "p_spread", "finite_diff_prob", "digital_spread_prob", "bl_spread_prob")
            )
            self.assertTrue(math.isfinite(p_bad) and 0.0 <= p_bad <= 1.0)
        except ValueError:
            pass

    def test_t2_r4_02_extreme_skew_and_zero_time_to_expiry(self) -> None:
        """T2-R4-02: Negative equity skew raises digital call; time_years=0.0 stays finite."""
        t_yr = 1.0 / (252.0 * 6.5)
        sig_neg = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.20,
            d_iv_d_strike=-0.0020,
            kalshi_yes_bid_cents=48.0,
            kalshi_yes_ask_cents=50.0,
            dealer_net_gex_usd_per_1pct=1e8,
            time_years=t_yr,
        )
        sig_zero = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.20,
            d_iv_d_strike=0.0,
            kalshi_yes_bid_cents=48.0,
            kalshi_yes_ask_cents=50.0,
            dealer_net_gex_usd_per_1pct=1e8,
            time_years=t_yr,
        )
        p_neg_raw = _get_field(
            sig_neg, "p_black76_skew", "p_skew_adjusted", "skew_adjusted_prob", "black76_skew_prob", "model_prob"
        )
        p_zero_raw = _get_field(
            sig_zero, "p_black76_skew", "p_skew_adjusted", "skew_adjusted_prob", "black76_skew_prob", "model_prob"
        )
        self.assertIsNotNone(p_neg_raw)
        self.assertIsNotNone(p_zero_raw)
        self.assertGreater(float(p_neg_raw), float(p_zero_raw))

        sig_t0 = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.20,
            d_iv_d_strike=-0.0005,
            kalshi_yes_bid_cents=48.0,
            kalshi_yes_ask_cents=50.0,
            dealer_net_gex_usd_per_1pct=1e8,
            time_years=0.0,
        )
        p_t0_raw = _get_field(
            sig_t0, "p_black76_skew", "p_skew_adjusted", "skew_adjusted_prob", "black76_skew_prob", "model_prob"
        )
        self.assertIsNotNone(p_t0_raw)
        p_t0 = float(p_t0_raw)
        self.assertTrue(math.isfinite(p_t0) and 0.0 <= p_t0 <= 1.0)

    def test_t2_r4_03_overnight_intraday_zero_move_and_zero_adv(self) -> None:
        """T2-R4-03: Zero price move & zero ADV return exact 0.0 without ZeroDivisionError."""
        sig = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
            prev_close=500.0,
            open_price=500.0,
            current_or_close=500.0,
            auction_imbalance_shares=0.0,
            avg_daily_volume_shares=0.0,
        )
        self.assertAlmostEqual(
            float(_get_field(sig, "r_on", "overnight_return", "overnight_ret")), 0.0, places=9
        )
        self.assertAlmostEqual(
            float(_get_field(sig, "r_id", "intraday_return", "intraday_ret")), 0.0, places=9
        )
        flag_raw = _get_field(
            sig,
            "is_tug_of_war_reversal",
            "tug_of_war_reversal",
            "is_tug_of_war",
            "reversal_flag",
            "tug_of_war",
        )
        self.assertIsNotNone(flag_raw)
        self.assertFalse(bool(flag_raw))

        try:
            sig_bad = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
                prev_close=0.0, open_price=500.0, current_or_close=500.0
            )
            self.assertTrue(
                math.isfinite(float(_get_field(sig_bad, "r_on", "overnight_return", "overnight_ret")))
            )
        except ValueError:
            pass

    def test_t2_r4_04_micro_orb_rvol_and_inside_range_rejection(self) -> None:
        """T2-R4-04: Micro ORB rejects RVOL=99.9% and inside-range, accepts exact RVOL=100.0%."""
        low_rvol = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            symbol="MES",
            or_high=6010.0,
            or_low=6000.0,
            current_price=6015.0,
            atr_14d=40.0,
            rvol_pct=99.9,
        )
        self.assertEqual(int(_get_field(low_rvol, "contracts", "qty", "position_contracts")), 0)

        inside = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            symbol="MES",
            or_high=6010.0,
            or_low=6000.0,
            current_price=6005.0,
            atr_14d=40.0,
            rvol_pct=150.0,
        )
        self.assertEqual(int(_get_field(inside, "contracts", "qty", "position_contracts")), 0)

        exact_100 = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            symbol="MES",
            or_high=6010.0,
            or_low=6000.0,
            current_price=6015.0,
            atr_14d=40.0,
            rvol_pct=100.0,
        )
        self.assertGreaterEqual(
            int(_get_field(exact_100, "contracts", "qty", "position_contracts")), 1
        )

    def test_t2_r4_05_micro_orb_invalid_inputs_and_risk_budget_cap(self) -> None:
        """T2-R4-05: Invalid symbol / ATR<=0 / inverted OR handled cleanly; oversized ATR -> 0 contracts."""
        for kwargs in (
            dict(symbol="INVALID", or_high=6010.0, or_low=6000.0, current_price=6015.0, atr_14d=40.0, rvol_pct=150.0),
            dict(symbol="MES", or_high=6010.0, or_low=6000.0, current_price=6015.0, atr_14d=0.0, rvol_pct=150.0),
            dict(symbol="MES", or_high=5990.0, or_low=6000.0, current_price=6015.0, atr_14d=40.0, rvol_pct=150.0),
        ):
            try:
                res = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(**kwargs)
                self.assertEqual(int(_get_field(res, "contracts", "qty", "position_contracts")), 0)
            except ValueError:
                pass

        huge_atr = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            symbol="MES",
            or_high=6010.0,
            or_low=6000.0,
            current_price=6015.0,
            atr_14d=5000.0,
            rvol_pct=150.0,
            account_equity_usd=15_000.0,
            risk_frac=0.01,
        )
        self.assertEqual(int(_get_field(huge_atr, "contracts", "qty", "position_contracts")), 0)

    def test_t2_r4_06_macro_etf_zero_and_saturated_antisymmetry(self) -> None:
        """T2-R4-06: Zero shock yields 0.0 impacts; +-1.0 shocks are finite and antisymmetric across all 4 ETFs."""
        zero = EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas("KXFED", delta_prob=0.0)
        self.assertEqual(len(zero), 4)
        for item in zero:
            imp_raw = _get_field(
                item,
                "expected_etf_move_bps",
                "projected_return_bps",
                "expected_move_bps",
                "projected_impact_bps",
                "impact_bps",
                "expected_return_pct",
            )
            self.assertIsNotNone(imp_raw)
            self.assertAlmostEqual(float(imp_raw), 0.0, places=9)

        pos = {
            str(_get_field(x, "etf_ticker", "etf", "symbol", "ticker")): float(
                _get_field(
                    x,
                    "expected_etf_move_bps",
                    "projected_return_bps",
                    "expected_move_bps",
                    "projected_impact_bps",
                    "impact_bps",
                    "expected_return_pct",
                )
            )
            for x in EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas("KXFED", delta_prob=1.0)
        }
        neg = {
            str(_get_field(x, "etf_ticker", "etf", "symbol", "ticker")): float(
                _get_field(
                    x,
                    "expected_etf_move_bps",
                    "projected_return_bps",
                    "expected_move_bps",
                    "projected_impact_bps",
                    "impact_bps",
                    "expected_return_pct",
                )
            )
            for x in EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas("KXFED", delta_prob=-1.0)
        }
        self.assertEqual(set(pos.keys()), {"TLT", "KRE", "IWM", "SMH"})
        self.assertEqual(set(pos.keys()), set(neg.keys()))
        for etf in pos:
            self.assertTrue(math.isfinite(pos[etf]))
            self.assertAlmostEqual(pos[etf], -neg[etf], places=6)

    # ── Area 2D: Integration Boundaries ──────────────────────────────────────

    def test_t2_int_01_api_compound_nonfinite_and_422(self) -> None:
        """T2-INT-01: /api/compound clamps NaN/Inf/negatives to safe floors and returns 422 on 'invalid'."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t2_int_01.db")
            try:
                client = TestClient(create_cockpit_app(UnifiedEventBus(), ledger, UI_HTML_PATH))
                for q in (
                    "/api/compound?bankroll_usd=nan&max_dd=inf&kappa=-inf",
                    "/api/compound?bankroll_usd=-500&max_dd=0&kappa=0",
                ):
                    r = client.get(q)
                    self.assertEqual(r.status_code, 200)
                    payload = r.json()
                    json.dumps(payload, allow_nan=False)
                    self.assertGreater(float(_find_key_recursive(payload, "starting_bankroll_usd")), 0.0)

                r_bad = client.get("/api/compound?bankroll_usd=invalid")
                self.assertEqual(r_bad.status_code, 422)
            finally:
                ledger.close()

    def test_t2_int_02_api_equities_nonfinite_and_422(self) -> None:
        """T2-INT-02: /api/equities clamps NaN/Inf/negative equity_usd and returns 422 on 'bad'."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t2_int_02.db")
            try:
                client = TestClient(create_cockpit_app(UnifiedEventBus(), ledger, UI_HTML_PATH))
                for q in (
                    "/api/equities?equity_usd=nan",
                    "/api/equities?equity_usd=inf",
                    "/api/equities?equity_usd=-1000",
                ):
                    r = client.get(q)
                    self.assertEqual(r.status_code, 200)
                    json.dumps(r.json(), allow_nan=False)

                r_bad = client.get("/api/equities?equity_usd=bad")
                self.assertEqual(r_bad.status_code, 422)
            finally:
                ledger.close()

    def test_t2_int_03_api_shadow_empty_bus(self) -> None:
        """T2-INT-03: /api/shadow succeeds with empty UnifiedEventBus."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t2_int_03.db")
            try:
                client = TestClient(create_cockpit_app(UnifiedEventBus(), ledger, UI_HTML_PATH))
                r = client.get("/api/shadow")
                self.assertEqual(r.status_code, 200)
                data = r.json()
                json.dumps(data, allow_nan=False)
                self.assertGreater(int(_find_key_recursive(data, "events_processed")), 0)
            finally:
                ledger.close()

    def test_t2_int_04_cli_boundary_args_finite_json(self) -> None:
        """T2-INT-04: CLI compound/equities boundary numeric flags either reject cleanly or emit finite JSON."""
        comp_help = _cli_help_text("compound")
        eq_help = _cli_help_text("equities")
        bankroll_flag = "--bankroll-usd" if "--bankroll-usd" in comp_help else "--bankroll"
        equity_flag = "--equity-usd" if "--equity-usd" in eq_help else "--equity"

        for argv in (
            ["run_cockpit.py", "compound", bankroll_flag, "0", "--json"],
            ["run_cockpit.py", "equities", equity_flag, "-100", "--json"],
        ):
            try:
                out = _run_cli_json(argv)
                self.assertIsInstance(out, dict)
            except SystemExit as exc:
                self.assertNotEqual(exc.code, 0)

        comp_ok = _run_cli_json(["run_cockpit.py", "compound", bankroll_flag, "100", "--json"])
        self.assertIsInstance(comp_ok, dict)
        eq_ok = _run_cli_json(["run_cockpit.py", "equities", equity_flag, "100", "--json"])
        self.assertIsInstance(eq_ok, dict)

    def test_t2_int_05_ui_unique_ids_and_vizmode_guard(self) -> None:
        """T2-INT-05: Zero duplicate static IDs and Wave 3 vizMode included in mousemove early-return guard."""
        html_text = UI_HTML_PATH.read_text(encoding="utf-8")
        all_ids = re.findall(r'\bid="([^"]+)"', html_text)
        self.assertGreater(len(all_ids), 50)
        self.assertEqual(len(all_ids), len(set(all_ids)))

        mm_idx = html_text.index("mainCanvas.addEventListener('mousemove'")
        mm_block = html_text[mm_idx : mm_idx + 600]
        self.assertIn("state.vizMode === 'L2'", mm_block)
        self.assertIn("state.vizMode === 'SCANNER'", mm_block)
        self.assertTrue(
            any(tok in mm_block for tok in ("COMPOUND", "SHADOW", "EQUITIES", "WAVE3", "LAB", "SPILLOVER")),
            "Wave 3 vizMode key missing from mainCanvas mousemove guard",
        )

    def test_t2_int_06_ui_xss_safe_and_no_stale_regression(self) -> None:
        """T2-INT-06: Wave 3 UI code uses escapeHtml/safeCssColor and avoids stale 'Paper Trade (50c)'."""
        html_text = UI_HTML_PATH.read_text(encoding="utf-8")
        self.assertIn("escapeHtml", html_text)
        self.assertIn("safeCssColor", html_text)
        self.assertNotIn("Paper Trade (50c)", html_text)


# ══════════════════════════════════════════════════════════════════════════════
# TIER 3 — CROSS-FEATURE COMBINATIONS / PAIRWISE (6 TESTS)
# ══════════════════════════════════════════════════════════════════════════════


class TestTier3CrossFeatureCombinations(unittest.TestCase):
    """Tier 3: Pairwise cross-module integration and exact algebraic coherence."""

    def test_t3_01_scanner_to_shadow_desk_with_vpin_pull_and_settlement(self) -> None:
        """T3-01: Scanner catalog (ALLOW + REJECT_TRAP) -> ShadowDesk + VPIN pull + settlement."""
        scan_snap = build_default_scanner_snapshot(bankroll_usd=10_000.0)
        opps = MarketAutoDiscoveryScanner().scan_payloads(
            kalshi_markets_payload={
                "markets": [
                    {
                        "ticker": "KXBTC15M-26NOV29-T95000",
                        "event_ticker": "KXBTC15M-26NOV29",
                        "title": "Bitcoin >= $95,000 at 15m close",
                        "yes_bid_dollars": "0.4800",
                        "yes_ask_dollars": "0.5000",
                        "volume_fp": "4200.00",
                        "open_interest_fp": "1150.00",
                        "rules_primary": "Resolves YES if the 60 1-per-second CF Benchmarks BRTI TWAP is at or above $95,000.",
                    },
                    {
                        "ticker": "KXEARNINGS-26NOV29-INFLATION",
                        "event_ticker": "KXEARNINGS-26NOV29",
                        "title": "Will CEO say 'inflation' during Q3 earnings call?",
                        "yes_bid_dollars": "0.4400",
                        "yes_ask_dollars": "0.4800",
                        "volume_fp": "420.00",
                        "open_interest_fp": "190.00",
                        "rules_primary": "Non-stemming exact word match across prepared remarks and Q&A.",
                    },
                    {
                        "ticker": "KXBTC15M-26NOV29-TRAP",
                        "event_ticker": "KXBTC15M-26NOV29",
                        "title": "Bitcoin 15m Above $95,500 Trap",
                        "yes_bid_dollars": "0.4900",
                        "yes_ask_dollars": "0.5200",
                        "volume_fp": "900.00",
                        "open_interest_fp": "300.00",
                        "rules_primary": "Cutoff uses 11:59 PM EST vs midnight UTC; strict > $95,500 despite >= $95,500 summary; Binance 1m candle close vs CF Benchmarks BRTI 60s TWAP.",
                    },
                ]
            },
            kalshi_events_payload={
                "events": [
                    {"event_ticker": "KXBTC15M-26NOV29", "title": "BTC 15m", "category": "CRYPTO_15M", "mutually_exclusive": False},
                    {"event_ticker": "KXEARNINGS-26NOV29", "title": "Earnings", "category": "EARNINGS", "mutually_exclusive": False},
                ]
            },
            poly_payload=[
                {
                    "id": "ev_uma_disputed",
                    "title": "Disputed Weather Trap",
                    "negRisk": False,
                    "markets": [
                        {
                            "conditionId": "0xcond_disputed_trap",
                            "question": "Chicago High disputed",
                            "outcomes": '["Yes", "No"]',
                            "clobTokenIds": '["tok_dy", "tok_dn"]',
                            "outcomePrices": '["0.50", "0.50"]',
                            "bestBid": "0.48",
                            "bestAsk": "0.52",
                            "volumeNum": 2100.0,
                            "liquidityNum": 700.0,
                            "umaResolutionStatus": "disputed",
                            "description": "midnight UTC vs EST cutoff and TWC vs NWS KMDW",
                            "category": "WEATHER",
                        }
                    ],
                }
            ],
            bankroll_usd=10_000.0,
        )
        self.assertGreaterEqual(scan_snap["summary"]["by_recommended_action"]["REJECT_TRAP"], 2)

        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000
        desk = AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0, vpin_guard_enabled=True))
        try:
            desk.provision_from_opportunities(opps)
            events = [
                L2SnapshotEvent(
                    pair_id="KXEARNINGS-26NOV29-INFLATION",
                    venue=Venue.KALSHI,
                    yes_bids=((44.0, 100.0),),
                    yes_asks=((48.0, 100.0),),
                    exchange_ts_ms=t0_ms,
                    recv_ns=t0_ns,
                    seq=1,
                ),
                TelemetryEvent(
                    pair_id="KXEARNINGS-26NOV29-INFLATION",
                    source="EARNINGS_TRANSCRIPT",
                    observed_ts_ms=t0_ms + 500,
                    published_ts_ms=t0_ms + 1_000,
                    recv_ns=(t0_ms + 1_000) * 1_000_000,
                    payload={"snippet": "Inflationary pressures were modest.", "prepared_fraction_elapsed": 0.4},
                ),
                TelemetryEvent(
                    pair_id="KXEARNINGS-26NOV29-INFLATION",
                    source="VPIN_TOXICITY",
                    observed_ts_ms=t0_ms + 2_000,
                    published_ts_ms=t0_ms + 2_000,
                    recv_ns=(t0_ms + 2_000) * 1_000_000,
                    payload=asdict(
                        VpinEvaluation(
                            vpin=0.78,
                            vpin_cdf=0.97,
                            alert_level="PULL_QUOTES",
                            spread_multiplier=2.35,
                            should_pull_quotes=True,
                            bucket_count=10,
                            window_n=5,
                            sigma_dp=0.5,
                            classification_mode="bvc",
                        )
                    ),
                ),
                ResolutionEvent(
                    pair_id="KXEARNINGS-26NOV29-INFLATION",
                    venue=Venue.KALSHI,
                    outcome_yes=0,
                    close_ts_ms=t0_ms + 10_000,
                    settlement_ts_ms=t0_ms + 11_000,
                    recv_ns=(t0_ms + 11_000) * 1_000_000,
                ),
            ]
            report = asyncio.run(desk.run_recorded_session(events=events, opportunities=None))
            self.assertGreaterEqual(report.rejected_hazard_count, 2)
            self.assertGreaterEqual(report.admitted_count, 1)
            self.assertGreaterEqual(report.vpin_pulls, 1)
            self.assertTrue(report.double_entry_ok)
            self.assertIsInstance(report.readiness, PromotionReadinessCard)
        finally:
            desk.close()

    def test_t3_02_shadow_desk_live_ingestor_and_oracle_poller(self) -> None:
        """T3-02: AutonomousShadowDesk.run_live_session integrates LiveIngestorSupervisor + LiveOraclePoller."""
        t0_ms = 1_764_000_000_000
        mkt_id = "KXHIGHCHI-26NOV29-T46"
        inst = MarketInstrument(
            market_id=mkt_id,
            kalshi_ticker=mkt_id,
            title="Chicago High 46F or higher",
            category="WEATHER",
            strike_floor=46.0,
            venue=Venue.KALSHI,
        )

        async def _kalshi_frames() -> AsyncIterator[str]:
            yield json.dumps(
                {
                    "type": "orderbook_snapshot",
                    "sid": 1,
                    "seq": 1,
                    "msg": {
                        "market_ticker": mkt_id,
                        "yes": [[52, 100]],
                        "no": [[45, 100]],
                        "ts_ms": t0_ms,
                    },
                }
            )
            yield json.dumps(
                {
                    "type": "orderbook_delta",
                    "sid": 1,
                    "seq": 2,
                    "msg": {
                        "market_ticker": mkt_id,
                        "price": 53,
                        "delta": 25,
                        "side": "yes",
                        "ts_ms": t0_ms + 500,
                    },
                }
            )

        metar_payload = [
            {
                "icaoId": "KMDW",
                "obsTime": int(t0_ms // 1000) + 1,
                "rawOb": "METAR KMDW 291853Z 27008KT 10SM FEW050 09/01 A3005 RMK AO2 T00890011 10089=",
            }
        ]
        transport = httpx.MockTransport(
            lambda _req: httpx.Response(200, json=metar_payload)
        )

        desk = AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0, max_events=50))
        try:
            bus = getattr(desk, "bus", None) or UnifiedEventBus()
            if mkt_id not in bus.single_markets:
                bus.register_market(SingleMarketState(inst))
            supervisor = LiveIngestorSupervisor(pairs=[], bus=bus, single_markets=[inst])

            async def _run_live() -> ShadowSessionReport:
                async with httpx.AsyncClient(transport=transport) as http_client:
                    poller = LiveOraclePoller(bus=bus, http_client=http_client)
                    sig_params = inspect.signature(desk.run_live_session).parameters
                    kwargs: Dict[str, Any] = {}
                    if "kalshi_frames" in sig_params:
                        kwargs["kalshi_frames"] = _kalshi_frames()
                    if "station_to_pair" in sig_params:
                        kwargs["station_to_pair"] = {"KMDW": mkt_id}
                    if "max_events" in sig_params:
                        kwargs["max_events"] = 4
                    if "timeout_sec" in sig_params:
                        kwargs["timeout_sec"] = 1.0

                    async def _mock_ws(*_a: Any, **_kw: Any) -> None:
                        await supervisor.ingest_kalshi_stream(_kalshi_frames())

                    async def _mock_oracles(*_a: Any, **_kw: Any) -> None:
                        await poller.poll_metar_once({"KMDW": mkt_id}, now_ms=t0_ms + 2_000)

                    with patch.object(supervisor, "run_live_websockets", new=AsyncMock(side_effect=_mock_ws)):
                        with patch.object(poller, "run_live_oracles", new=AsyncMock(side_effect=_mock_oracles)):
                            return await desk.run_live_session(supervisor, poller=poller, **kwargs)

            report = asyncio.run(_run_live())
            self.assertIsInstance(report, ShadowSessionReport)
            self.assertEqual(report.sequence_gaps, 0)
            self.assertEqual(report.lookahead_violations, 0)
            self.assertTrue(report.double_entry_ok)
            self.assertGreaterEqual(bus.events_processed, 3)
            self.assertTrue(bus.single_markets[mkt_id].book.synced)
            self.assertIn("ASOS_METAR", bus.single_markets[mkt_id].latest_telemetry)
        finally:
            desk.close()

    def test_t3_03_equities_engine_cross_asset_basis_and_zq_fomc_coherence(self) -> None:
        """T3-03: Breeden–Litzenberger skew parity with CrossAssetBasisEngine + ZQ FOMC -> ETF betas."""
        t_yr = 1.0 / (252.0 * 6.5)
        p_bl = CrossAssetBasisEngine.breeden_litzenberger_digital_call(
            6000.0, 6000.0, t_yr, 0.16, -0.0005, risk_free_rate=0.0
        )
        wedge = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.0005,
            kalshi_yes_bid_cents=47.0,
            kalshi_yes_ask_cents=49.0,
            dealer_net_gex_usd_per_1pct=500_000_000.0,
            time_years=t_yr,
            risk_free_rate=0.0,
        )
        p_wedge_raw = _get_field(
            wedge,
            "p_black76_skew",
            "p_skew_adjusted",
            "skew_adjusted_prob",
            "black76_skew_prob",
            "model_prob",
        )
        self.assertIsNotNone(p_wedge_raw)
        self.assertAlmostEqual(float(p_wedge_raw), p_bl, places=6)

        zq_out = SpilloverDispersionAndFomcEngine.extract_cme_zq_fomc_jump(
            zq_price=95.54,
            effr_start_pct=4.50,
            total_days_in_month=30,
            days_before_effective=18,
            move_size_bps=25.0,
        )
        signed_prob_move = float(zq_out["prob_move"])
        self.assertAlmostEqual(signed_prob_move, -0.40, places=4)

        etf_impacts = EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
            event_ticker="KXFED", delta_prob=signed_prob_move, baseline_prob=0.50
        )
        imp_map: Dict[str, float] = {}
        for x in etf_impacts:
            etf_k = _get_field(x, "etf_ticker", "etf", "symbol", "ticker")
            imp_v = _get_field(
                x,
                "expected_etf_move_bps",
                "projected_return_bps",
                "expected_move_bps",
                "projected_impact_bps",
                "impact_bps",
                "expected_return_pct",
            )
            self.assertIsNotNone(etf_k)
            self.assertIsNotNone(imp_v)
            imp_map[str(etf_k)] = float(imp_v)
        for etf in ("TLT", "IWM", "KRE", "SMH"):
            self.assertGreater(imp_map[etf], 0.0)

    def test_t3_04_compounding_waterfall_vs_bankroll_tier_engine(self) -> None:
        """T3-04: waterfall_allocate matches BankrollTierComparisonEngine caps and gates."""
        cfg = CompoundingConfig(enforce_pdt_gate=True)
        ceilings = {t.strategy_id: t.capacity_ceiling_usd for t in _TIER_STRATEGY_TEMPLATES}

        for w in (2_500.0, 15_000.0, 100_000.0):
            tier_rows = {
                r.strategy_id: r
                for r in BankrollTierComparisonEngine._evaluate_tier(
                    BankrollTierSpec(
                        tier_name=f"${w:,.0f}",
                        bankroll_usd=w,
                        is_pdt_eligible=(w >= 25_000.0),
                        futures_margin_eligible=(w >= 5_000.0),
                        description="E2E check",
                    )
                )
            }
            wf = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(w, 0.0, cfg))
            self.assertAlmostEqual(_alloc_usd(wf.get("MACRO_MAINLINE_TAKER_VS_SIG", {})), 0.0, places=6)
            self.assertFalse(tier_rows["MACRO_MAINLINE_TAKER_VS_SIG"].eligible)

            if not tier_rows["CME_MICRO_FUTURES_OFI"].eligible:
                self.assertAlmostEqual(_alloc_usd(wf["CME_MICRO_FUTURES_OFI"]), 0.0, places=6)
            if not tier_rows["EQUITY_EARNINGS_VRP_PEAD"].eligible:
                self.assertAlmostEqual(_alloc_usd(wf["EQUITY_EARNINGS_VRP_PEAD"]), 0.0, places=6)
            for sid, row in wf.items():
                if sid in ceilings:
                    self.assertLessEqual(_alloc_usd(row), ceilings[sid] + 1e-6)

    def test_t3_05_server_all_wave1_wave2_wave3_endpoints_and_ws(self) -> None:
        """T3-05: All 8 REST endpoints + WS /ws work together with strict finite JSON."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t3_05.db")
            try:
                bus = UnifiedEventBus()
                client = TestClient(create_cockpit_app(bus, ledger, UI_HTML_PATH))
                for path in (
                    "/api/state",
                    "/api/pool?pool_usd=10000",
                    "/api/tiers?bankroll_usd=2500",
                    "/api/scanner?bankroll_usd=2500",
                    "/api/toxicity?vpin_cdf=0.92",
                    "/api/shadow",
                    "/api/compound?bankroll_usd=2500",
                    "/api/equities?equity_usd=15000",
                ):
                    r = client.get(path)
                    self.assertEqual(r.status_code, 200, f"Failed on {path}")
                    json.dumps(r.json(), allow_nan=False)

                with client.websocket_connect("/ws") as ws:
                    ws_snap = ws.receive_json()
                    json.dumps(ws_snap, allow_nan=False)
                    self.assertEqual(ws_snap["type"], "STATE_SNAPSHOT")
            finally:
                ledger.close()

    def test_t3_06_ui_offline_js_calculators_parity(self) -> None:
        """T3-06: Extracted offline JS functions preserve exact Wave 3 constants and sign formulas."""
        html_text = UI_HTML_PATH.read_text(encoding="utf-8")

        gz_js = _extract_js_function(html_text, "grossmanZhouFractionOffline")
        self.assertIn("0.25", gz_js)
        self.assertIn("Math.max(0", gz_js)

        sim_js = _extract_js_function(html_text, "simulateCompoundingOffline")
        self.assertIn("_W3_KERNELS", sim_js)
        self.assertTrue(
            "25000" in sim_js or "25_000" in sim_js,
            "Expected 25000 in simulateCompoundingOffline",
        )
        tpl_start = html_text.index("const _TIER_STRATEGY_TEMPLATES = [")
        tpl_end = html_text.index("];", tpl_start) + 2
        tpl_js = html_text[tpl_start:tpl_end]
        w3k_start = html_text.index("const _W3_KERNELS = _TIER_STRATEGY_TEMPLATES.map(")
        w3k_end = html_text.index("});", w3k_start) + 3
        w3k_js = html_text[w3k_start:w3k_end]
        self.assertIn("_TIER_STRATEGY_TEMPLATES", w3k_js)
        compounding_js_scope = "\n".join((tpl_js, w3k_js, sim_js))
        for cap_token in ("28000", "25000"):
            self.assertTrue(
                cap_token in compounding_js_scope
                or cap_token.replace("000", "_000") in compounding_js_scope,
                f"Expected {cap_token} in Wave 3 compounding JS scope",
            )

        wedge_js = _extract_js_function(html_text, "evaluateKxinxSpxwWedgeOffline")
        # Positive Breeden-Litzenberger vertical call spread: (callLower - callUpper) / (2 * dk)
        wedge_no_comments = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", wedge_js)
        wedge_compact = re.sub(r"\s+", "", wedge_no_comments)
        self.assertNotIn("-(call", wedge_compact)
        self.assertNotIn("-(cLo", wedge_compact)
        self.assertNotIn("callUpper-callLower", wedge_compact)
        self.assertNotIn("cHi-cLo", wedge_compact)
        self.assertTrue(
            bool(
                re.search(
                    r"(?:call_?[Ll]ower|c_?[Ll]o(?:wer)?)\s*-\s*(?:call_?[Uu]pper|c_?(?:[Uu]p(?:per)?|[Hh]i(?:gh)?))",
                    wedge_no_comments,
                )
            ),
            "Expected positive (callLower - callUpper) Breeden-Litzenberger sign in evaluateKxinxSpxwWedgeOffline",
        )
        self.assertIn("POSITIVE_GEX_PIN", wedge_js)
        self.assertIn("NEGATIVE_GEX_CASCADE", wedge_js)

        specs_start = html_text.index("const MICRO_FUTURES_SPECS = {")
        specs_end = html_text.index("};", specs_start) + 2
        micro_specs_js = html_text[specs_start:specs_end]
        orb_js = _extract_js_function(html_text, "evaluateMicroOrbOffline")
        self.assertIn("MICRO_FUTURES_SPECS", orb_js)
        self.assertIn("0.10", orb_js)
        orb_scope = f"{micro_specs_js}\n{orb_js}"
        for tok in ("MES", "MNQ", "MBT", "0.10", "0.52", "1.32", "100.0"):
            self.assertIn(tok, orb_scope)

        shadow_js = _extract_js_function(html_text, "buildDefaultShadowOffline")
        self.assertIn("ready_for_canary", shadow_js)


# ══════════════════════════════════════════════════════════════════════════════
# TIER 4 — REAL-WORLD APPLICATION SCENARIOS (4 TESTS)
# ══════════════════════════════════════════════════════════════════════════════


class TestTier4RealWorldScenarios(unittest.TestCase):
    """Tier 4: End-to-end multi-feature real-world quant trading workflows."""

    def test_t4_01_multipod_overnight_shadow_session_scenario(self) -> None:
        """T4-01: Multi-pod overnight shadow session with hazard rejection, Dutch book, maker markouts, VPIN pull & settlement."""
        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000

        opps = [
            _make_opportunity(
                "KXBTC15M-26NOV29-95K",
                strategy_family=StrategyFamily.CRYPTO_15M_MAKER_TWAP.value,
                category="CRYPTO_15M",
                yes_bid_cents=42.0,
                yes_ask_cents=45.0,
                event_ticker="KXBTC15M-26NOV29",
                hazard_score=0.0,
            ),
            _make_opportunity(
                "KXEARNINGS-26NOV29-MAKE",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="EARNINGS",
                title="Will CEO say 'guidance' during Q3 earnings call?",
                yes_bid_cents=44.0,
                yes_ask_cents=48.0,
                event_ticker="KXEARNINGS-26NOV29-M",
                hazard_score=0.0,
            ),
            _make_opportunity(
                "KXEARNINGS-26NOV29-INFL",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="EARNINGS",
                title="Will CEO say 'inflation' during Q3 earnings call?",
                yes_bid_cents=44.0,
                yes_ask_cents=48.0,
                event_ticker="KXEARNINGS-26NOV29",
                hazard_score=0.0,
            ),
            _make_opportunity(
                "KXSLATE-26NOV29-L1",
                category="COUNTERS",
                yes_bid_cents=22.0,
                yes_ask_cents=24.0,
                mutually_exclusive_slate=True,
                event_ticker="KXSLATE-26NOV29",
                hazard_score=0.0,
            ),
            _make_opportunity(
                "KXSLATE-26NOV29-L2",
                category="COUNTERS",
                yes_bid_cents=44.0,
                yes_ask_cents=46.0,
                mutually_exclusive_slate=True,
                event_ticker="KXSLATE-26NOV29",
                hazard_score=0.0,
            ),
            _make_opportunity(
                "KXSLATE-26NOV29-L3",
                category="COUNTERS",
                yes_bid_cents=25.0,
                yes_ask_cents=27.0,
                mutually_exclusive_slate=True,
                event_ticker="KXSLATE-26NOV29",
                hazard_score=0.0,
            ),
            _make_opportunity("KXBTC15M-TRAP", hazard_score=0.70, recommended_action="REJECT_TRAP"),
            _make_opportunity("0xcond_disputed_trap", venue="poly_global", hazard_score=0.95, recommended_action="REJECT_TRAP"),
        ]

        _, btc_events = _make_btc15m_profitable_stream("KXBTC15M-26NOV29-95K", t0_ms=t0_ms, profitable=True)
        extra_events = [
            # Pod3 resting BUY NO @ 55c (YES 45c) on MAKE -> filled as MAKER + positive +10s/+5m markouts
            L2SnapshotEvent(
                pair_id="KXEARNINGS-26NOV29-MAKE",
                venue=Venue.KALSHI,
                yes_bids=((44.0, 100.0),),
                yes_asks=((48.0, 100.0),),
                exchange_ts_ms=t0_ms + 50,
                recv_ns=t0_ns + 50_000_000,
                seq=1,
            ),
            TradePrintEvent(
                pair_id="KXEARNINGS-26NOV29-MAKE",
                venue=Venue.KALSHI,
                side=OrderSide.YES,
                price_cents=46.0,
                size=30.0,
                exchange_ts_ms=t0_ms + 250,
                recv_ns=t0_ns + 250_000_000,
                trade_id="T4-MAKER-FILL-1",
            ),
            L2SnapshotEvent(
                pair_id="KXEARNINGS-26NOV29-MAKE",
                venue=Venue.KALSHI,
                yes_bids=((32.0, 100.0),),
                yes_asks=((36.0, 100.0),),
                exchange_ts_ms=t0_ms + 15_500,
                recv_ns=t0_ns + 15_500_000_000,
                seq=2,
            ),
            L2SnapshotEvent(
                pair_id="KXEARNINGS-26NOV29-MAKE",
                venue=Venue.KALSHI,
                yes_bids=((20.0, 100.0),),
                yes_asks=((24.0, 100.0),),
                exchange_ts_ms=t0_ms + 315_000,
                recv_ns=t0_ns + 315_000_000_000,
                seq=3,
            ),
            ResolutionEvent(
                pair_id="KXEARNINGS-26NOV29-MAKE",
                venue=Venue.KALSHI,
                outcome_yes=0,
                close_ts_ms=t0_ms + 319_000,
                settlement_ts_ms=t0_ms + 320_000,
                recv_ns=t0_ns + 320_000_000_000,
            ),
            # Pod3 decoy transcript + VPIN toxic flow pull on INFL
            L2SnapshotEvent(
                pair_id="KXEARNINGS-26NOV29-INFL",
                venue=Venue.KALSHI,
                yes_bids=((44.0, 100.0),),
                yes_asks=((48.0, 100.0),),
                exchange_ts_ms=t0_ms + 100,
                recv_ns=t0_ns + 100_000_000,
                seq=1,
            ),
            L2SnapshotEvent(
                pair_id="KXSLATE-26NOV29-L1",
                venue=Venue.KALSHI,
                yes_bids=((22.0, 100.0),),
                yes_asks=((24.0, 100.0),),
                exchange_ts_ms=t0_ms + 200,
                recv_ns=t0_ns + 200_000_000,
                seq=1,
            ),
            L2SnapshotEvent(
                pair_id="KXSLATE-26NOV29-L2",
                venue=Venue.KALSHI,
                yes_bids=((44.0, 100.0),),
                yes_asks=((46.0, 100.0),),
                exchange_ts_ms=t0_ms + 300,
                recv_ns=t0_ns + 300_000_000,
                seq=1,
            ),
            L2SnapshotEvent(
                pair_id="KXSLATE-26NOV29-L3",
                venue=Venue.KALSHI,
                yes_bids=((25.0, 100.0),),
                yes_asks=((27.0, 100.0),),
                exchange_ts_ms=t0_ms + 400,
                recv_ns=t0_ns + 400_000_000,
                seq=1,
            ),
            TelemetryEvent(
                pair_id="KXEARNINGS-26NOV29-INFL",
                source="EARNINGS_TRANSCRIPT",
                observed_ts_ms=t0_ms + 1_500,
                published_ts_ms=t0_ms + 2_000,
                recv_ns=(t0_ms + 2_000) * 1_000_000,
                payload={"snippet": "Inflationary headwinds moderated.", "prepared_fraction_elapsed": 0.4},
            ),
            TelemetryEvent(
                pair_id="KXEARNINGS-26NOV29-INFL",
                source="VPIN_TOXICITY",
                observed_ts_ms=t0_ms + 3_000,
                published_ts_ms=t0_ms + 3_000,
                recv_ns=(t0_ms + 3_000) * 1_000_000,
                payload=asdict(
                    VpinEvaluation(
                        vpin=0.79,
                        vpin_cdf=0.97,
                        alert_level="PULL_QUOTES",
                        spread_multiplier=2.35,
                        should_pull_quotes=True,
                        bucket_count=12,
                        window_n=5,
                        sigma_dp=0.5,
                        classification_mode="bvc",
                    )
                ),
            ),
        ]
        all_events = sorted(btc_events + extra_events, key=lambda ev: ev.recv_ns)

        with tempfile.TemporaryDirectory() as tmp:
            desk = AutonomousShadowDesk(
                ShadowSessionConfig(
                    mode=PromotionStage.LIVE_SHADOW,
                    initial_cash_usd=10_000.0,
                    vpin_guard_enabled=True,
                    db_path=Path(tmp) / "t4_01.db",
                )
            )
            try:
                report = asyncio.run(desk.run_recorded_session(events=all_events, opportunities=opps))
                self.assertGreaterEqual(report.rejected_hazard_count, 2)
                self.assertGreater(report.events_processed, 50)
                self.assertEqual(report.sequence_gaps, 0)
                self.assertEqual(report.lookahead_violations, 0)
                self.assertGreaterEqual(report.vpin_pulls, 1)
                self.assertGreaterEqual(report.completeness_signals_count, 1)
                self.assertGreater(report.markout_10s_avg_bps, 0.0)
                self.assertGreater(report.markout_5m_avg_bps, 0.0)
                self.assertGreater(report.net_pnl_usd, 0.0)
                self.assertTrue(report.double_entry_ok)
                self.assertTrue(report.readiness.ready_for_canary)
                if hasattr(desk, "portfolio") and isinstance(desk.portfolio, PortfolioLedger):
                    desk.portfolio.assert_double_entry_invariant()
            finally:
                desk.close()

    def test_t4_02_180d_2500_to_25k_multipod_compounding_scenario(self) -> None:
        """T4-02: $2,500 -> $25k+ multi-pod compounding across PDT unlock & Kyle waterfall."""
        cfg_pdt = CompoundingConfig(
            starting_bankroll_usd=2_500.0,
            horizons_days=(30, 90, 180, 365),
            kappa=0.25,
            max_allowed_dd=0.20,
            enforce_pdt_gate=True,
            num_paths=500,
            seed=42,
        )
        cfg_nopdt = CompoundingConfig(
            starting_bankroll_usd=2_500.0,
            horizons_days=(30, 90, 180, 365),
            kappa=0.25,
            max_allowed_dd=0.20,
            enforce_pdt_gate=False,
            num_paths=500,
            seed=42,
        )
        res_pdt = ShortHorizonCompoundingOptimizer.simulate(cfg_pdt)
        res_nopdt = ShortHorizonCompoundingOptimizer.simulate(cfg_nopdt)

        w2500 = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(2_500.0, 0.0, cfg_pdt))
        w15k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(15_000.0, 0.0, cfg_pdt))
        w35k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(35_000.0, 0.0, cfg_pdt))
        w100k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(100_000.0, 0.0, cfg_pdt))
        w250k = _waterfall_map(ShortHorizonCompoundingOptimizer.waterfall_allocate(250_000.0, 0.0, cfg_pdt))

        self.assertGreater(_alloc_usd(w2500["KALSHI_NICHE_MAKER"]), 0.0)
        self.assertFalse(bool(w2500["CME_MICRO_FUTURES_OFI"]["eligible"]))
        self.assertTrue(bool(w15k["CME_MICRO_FUTURES_OFI"]["eligible"]))
        self.assertLessEqual(_alloc_usd(w35k["KALSHI_NICHE_MAKER"]), 28_000.0 + 1e-6)
        self.assertTrue(bool(w35k["EQUITY_EARNINGS_VRP_PEAD"]["eligible"]))
        self.assertGreater(_alloc_usd(w100k["EQUITY_EARNINGS_VRP_PEAD"]), 0.0)
        self.assertGreater(_alloc_usd(w250k["CME_MICRO_FUTURES_OFI"]), 0.0)

        h180 = _extract_horizon_map(res_pdt)[180]
        h365 = _extract_horizon_map(res_pdt)[365]
        self.assertGreater(_extract_quantile(h180, "p50"), 2_500.0)
        self.assertGreater(_extract_quantile(_extract_horizon_map(res_nopdt)[180], "p50"), 2_500.0)

        comps = _extract_comparisons(res_pdt)
        full_kelly = _find_comparison(comps, "Full Kelly")
        naive_15m = _find_comparison(comps, "Naive 15m")
        uncapped_0dte = _find_comparison(comps, "Uncapped Retail 0DTE")
        self.assertLess(_extract_dd_breach_prob(h365), _extract_dd_breach_prob(full_kelly))
        self.assertGreater(_extract_quantile(h365, "p50"), _extract_quantile(naive_15m, "p50"))
        self.assertGreater(_extract_quantile(h365, "p50"), _extract_quantile(uncapped_0dte, "p50"))

    def test_t4_03_0dte_negative_gex_fomc_macro_and_micro_orb_day(self) -> None:
        """T4-03: Negative-GEX 0DTE + KXFED dovish cut shock + overnight gap-fade + MES/MNQ ORB day."""
        wedge = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.18,
            d_iv_d_strike=-0.0006,
            kalshi_yes_bid_cents=47.0,
            kalshi_yes_ask_cents=49.0,
            dealer_net_gex_usd_per_1pct=-1_200_000_000.0,
        )
        p_spread = float(
            _get_field(wedge, "p_spread", "finite_diff_prob", "digital_spread_prob", "bl_spread_prob")
        )
        self.assertGreater(p_spread, 0.0)
        self.assertEqual(str(_get_field(wedge, "gex_regime", "regime")), "NEGATIVE_GEX_CASCADE")

        # Negative delta_prob = dovish rate-cut surprise -> positive TLT/IWM/KRE/SMH moves
        etfs: Dict[str, float] = {}
        for x in EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas("KXFED", delta_prob=-0.20):
            etf_k = _get_field(x, "etf_ticker", "etf", "symbol", "ticker")
            imp_v = _get_field(
                x,
                "expected_etf_move_bps",
                "projected_return_bps",
                "expected_move_bps",
                "projected_impact_bps",
                "impact_bps",
                "expected_return_pct",
            )
            self.assertIsNotNone(etf_k)
            self.assertIsNotNone(imp_v)
            etfs[str(etf_k)] = float(imp_v)
        self.assertGreater(etfs["TLT"], 0.0)
        self.assertGreater(etfs["IWM"], 0.0)

        gap_fade = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
            prev_close=595.0,
            open_price=602.0,
            current_or_close=597.0,
            auction_imbalance_shares=-1_500_000.0,
            avg_daily_volume_shares=50_000_000.0,
        )
        fade_raw = _get_field(
            gap_fade,
            "is_tug_of_war_reversal",
            "tug_of_war_reversal",
            "is_tug_of_war",
            "reversal_flag",
            "tug_of_war",
        )
        self.assertIsNotNone(fade_raw)
        self.assertTrue(bool(fade_raw))

        mes_go = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            symbol="MES",
            or_high=6010.0,
            or_low=6000.0,
            current_price=6012.0,
            atr_14d=40.0,
            rvol_pct=165.0,
            account_equity_usd=15_000.0,
            risk_frac=0.01,
            slippage_ticks=1.0,
        )
        mnq_go = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            symbol="MNQ",
            or_high=21020.0,
            or_low=21000.0,
            current_price=21030.0,
            atr_14d=180.0,
            rvol_pct=165.0,
            account_equity_usd=15_000.0,
            risk_frac=0.01,
            slippage_ticks=1.0,
        )
        mes_skip = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            symbol="MES",
            or_high=6010.0,
            or_low=6000.0,
            current_price=6012.0,
            atr_14d=40.0,
            rvol_pct=80.0,
            account_equity_usd=15_000.0,
            risk_frac=0.01,
        )
        mes_c = int(_get_field(mes_go, "contracts", "qty", "position_contracts"))
        mnq_c = int(_get_field(mnq_go, "contracts", "qty", "position_contracts"))
        self.assertGreaterEqual(mes_c, 1)
        self.assertGreaterEqual(mnq_c, 1)
        self.assertLessEqual(mes_c * (0.10 * 40.0 * 5.0), 150.0 + 1e-6)
        self.assertLessEqual(mnq_c * (0.10 * 180.0 * 2.0), 150.0 + 1e-6)
        self.assertEqual(int(_get_field(mes_skip, "contracts", "qty", "position_contracts")), 0)

    def test_t4_04_full_stack_server_cli_ui_parity_scenario(self) -> None:
        """T4-04: Full-stack server + CLI + ui/index.html parity interoperability."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t4_04.db")
            try:
                client = TestClient(create_cockpit_app(UnifiedEventBus(), ledger, UI_HTML_PATH))
                http_shadow = client.get("/api/shadow").json()
                http_comp = client.get("/api/compound?bankroll_usd=2500").json()
                http_eq = client.get("/api/equities?equity_usd=15000").json()

                cli_shadow = _run_cli_json(["run_cockpit.py", "shadow", "--json"])
                cli_comp = _run_cli_json(["run_cockpit.py", "compound", "--json"])
                cli_eq = _run_cli_json(["run_cockpit.py", "equities", "--json"])

                for obj in (http_shadow, http_comp, http_eq, cli_shadow, cli_comp, cli_eq):
                    json.dumps(obj, allow_nan=False)

                self.assertEqual(set(http_shadow.keys()), set(cli_shadow.keys()))
                self.assertEqual(set(http_comp.keys()), set(cli_comp.keys()))
                self.assertEqual(set(http_eq.keys()), set(cli_eq.keys()))

                html_text = client.get("/").text
                all_ids = re.findall(r'\bid="([^"]+)"', html_text)
                self.assertEqual(len(all_ids), len(set(all_ids)))
                for fn in (
                    "grossmanZhouFractionOffline",
                    "simulateCompoundingOffline",
                    "evaluateKxinxSpxwWedgeOffline",
                    "evaluateMicroOrbOffline",
                    "buildDefaultShadowOffline",
                ):
                    self.assertIn(f"function {fn}(", html_text)
            finally:
                ledger.close()


# ══════════════════════════════════════════════════════════════════════════════
# TIER 5 — WHITE-BOX ADVERSARIAL HARDENING & PARITY TESTS
# ══════════════════════════════════════════════════════════════════════════════


class TestTier5AdversarialHardening(unittest.TestCase):
    """Tier 5: Adversarial parity, partial-slate safety, bool guards, JSON finiteness & bounds."""

    def test_t5_01_ui_js_python_runtime_0bps_parity_and_defaults(self) -> None:
        """T5-01: Wave 3 JS offline calculators match Python defaults, (0, 100) bounds & 0.00 bps parity."""
        html_text = UI_HTML_PATH.read_text(encoding="utf-8")

        wedge_js = _extract_js_function(html_text, "evaluateKxinxSpxwWedgeOffline")
        decompose_js = _extract_js_function(html_text, "decomposeOvernightIntradayOffline")
        eq_default_js = _extract_js_function(html_text, "buildDefaultEquitiesOffline")

        # 1. Static default-arg & clamping parity checks (always run, zero skips)
        self.assertRegex(
            wedge_js,
            r"dealerCharmUsdPerHr\s*!=\s*null\s*\?\s*o\.dealerCharmUsdPerHr\s*:\s*o\.dealer_charm_usd_per_hr\s*,\s*0\.0",
        )
        self.assertNotIn("0.5, 98.5", wedge_js)
        self.assertNotIn("kBid, 99.5", wedge_js)
        self.assertIn("99.9999", wedge_js)
        self.assertIn("(cLo - cHi) / (2.0 * dkVal)", wedge_js)

        self.assertNotIn("450000", decompose_js)
        self.assertNotIn("50000000", decompose_js)
        self.assertNotIn("12.0", decompose_js)
        self.assertRegex(
            decompose_js,
            r"auctionImbalanceShares\s*!=\s*null\s*\?\s*o\.auctionImbalanceShares\s*:\s*o\.auction_imbalance_shares\s*,\s*0\.0",
        )
        self.assertRegex(
            decompose_js,
            r"avgDailyVolumeShares\s*!=\s*null\s*\?\s*o\.avgDailyVolumeShares\s*:\s*o\.avg_daily_volume_shares\s*,\s*1\.0",
        )
        self.assertRegex(
            decompose_js,
            r"trailing20dOvernightBps\s*!=\s*null\s*\?\s*o\.trailing20dOvernightBps\s*:\s*o\.trailing_20d_overnight_bps\s*,\s*0\.0",
        )

        for explicit_tok in (
            "dealerCharmUsdPerHr: 120000000.0",
            "dealerCharmUsdPerHr: -90000000.0",
            "auctionImbalanceShares: 450000.0",
            "avgDailyVolumeShares: 50000000.0",
            "trailing20dOvernightBps: 12.0",
            "typeof startingEquityUsd !== 'boolean'",
        ):
            self.assertIn(explicit_tok, eq_default_js)

        # 2. Python reference baselines for T5-01 assertions
        py_decomp = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(100.0, 99.5, 99.7)
        self.assertAlmostEqual(py_decomp.expected_intraday_reversal_bps, 17.50, places=6)

        py_wedge = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.0005,
            kalshi_yes_bid_cents=0.25,
            kalshi_yes_ask_cents=0.40,
            dealer_net_gex_usd_per_1pct=1e8,
        )
        self.assertEqual(py_wedge.charm_direction, "NONE")
        self.assertAlmostEqual(py_wedge.kalshi_yes_bid_cents, 0.25, places=6)
        self.assertAlmostEqual(py_wedge.kalshi_yes_ask_cents, 0.40, places=6)

        py_eq_snap = build_default_equities_snapshot(15_000.0)
        py_orb = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
            "MES", 6010.0, 6002.0, 6012.0, 60.0, 140.0, account_equity_usd=15_000.0
        )
        py_etfs = EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas("KXFED-26DEC-T425", 0.20, 0.50)

        # 3. Runtime Node.js parity check when `node` is installed (never skips if absent)
        node_bin = shutil.which("node")
        if node_bin is not None:
            tpl_start = html_text.index("const _TIER_STRATEGY_TEMPLATES = [")
            tpl_end = html_text.index("];", tpl_start) + 2
            tpl_js = html_text[tpl_start:tpl_end]

            w3_const_start = html_text.index("const _W3_DEPLOYABLE_FRAC = 0.65;")
            w3_const_end = html_text.index("});", html_text.index("const _W3_KERNELS = ", w3_const_start)) + 3
            w3_consts_js = html_text[w3_const_start:w3_const_end]

            specs_start = html_text.index("const MICRO_FUTURES_SPECS = {")
            specs_end = html_text.index("};", specs_start) + 2
            specs_js = html_text[specs_start:specs_end]

            etf_const_start = html_text.index("const _W3_ETF_ORDER = ")
            etf_const_end = html_text.index("};", html_text.index("const _W3_MACRO_ETF_BETAS = ", etf_const_start)) + 2
            etf_consts_js = html_text[etf_const_start:etf_const_end]

            js_chunks = [
                _extract_js_function(html_text, fn)
                for fn in (
                    "clamp",
                    "erfApprox",
                    "stdNormCdf",
                    "kalshiTakerFeePerContractCents",
                    "kalshiMakerFeePerContractCents",
                    "_w3CleanZero",
                    "_w3Round",
                    "_w3Percentile",
                    "grossmanZhouFractionOffline",
                    "macleanFirstPassageProbOffline",
                    "_sanitizeCompCfgOffline",
                    "_computeDailyPortfolioParamsOffline",
                    "waterfallAllocateOffline",
                    "evaluateKxinxSpxwWedgeOffline",
                    "decomposeOvernightIntradayOffline",
                    "evaluateMicroOrbOffline",
                    "mapKalshiMacroToEtfBetasOffline",
                    "buildDefaultEquitiesOffline",
                )
            ]
            driver_js = "\n".join(
                [
                    tpl_js,
                    w3_consts_js,
                    specs_js,
                    etf_consts_js,
                    *js_chunks,
                    """
                    const out = {
                      decomp: decomposeOvernightIntradayOffline({ prevClose: 100.0, openPrice: 99.5, currentOrClose: 99.7 }),
                      wedge: evaluateKxinxSpxwWedgeOffline({
                        spotSpx: 6000, strike: 6000, dk: 10, callLower: 25, callUpper: 15,
                        ivAtStrike: 0.16, dIvDStrike: -0.0005,
                        kalshiYesBidCents: 0.25, kalshiYesAskCents: 0.40,
                        dealerNetGexUsdPer1pct: 1e8
                      }),
                      eq_default: buildDefaultEquitiesOffline(15000.0),
                      eq_bool: buildDefaultEquitiesOffline(true),
                      gz: grossmanZhouFractionOffline(0.40, 0.05, 0.25, 0.20),
                      mac_deg: macleanFirstPassageProbOffline(0.15, 0.40, 0.9, 1.1),
                      wf_2500: waterfallAllocateOffline(2500.0, 0.0),
                      orb_mes: evaluateMicroOrbOffline({
                        symbol: 'MES', orHigh: 6010, orLow: 6002, currentPrice: 6012,
                        atr14d: 60, rvolPct: 140, accountEquityUsd: 15000
                      }),
                      etf_fed: mapKalshiMacroToEtfBetasOffline({ eventTicker: 'KXFED-26DEC-T425', deltaProb: 0.20, baselineProb: 0.50 })
                    };
                    process.stdout.write(JSON.stringify(out));
                    """,
                ]
            )
            proc = subprocess.run(
                [node_bin, "-"],
                input=driver_js,
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            js_res = json.loads(proc.stdout)

            self.assertAlmostEqual(
                float(js_res["decomp"]["expected_intraday_reversal_bps"]),
                py_decomp.expected_intraday_reversal_bps,
                places=9,
            )
            self.assertEqual(js_res["wedge"]["charm_direction"], "NONE")
            self.assertAlmostEqual(float(js_res["wedge"]["kalshi_yes_bid_cents"]), 0.25, places=9)
            self.assertAlmostEqual(float(js_res["wedge"]["kalshi_yes_ask_cents"]), 0.40, places=9)
            self.assertAlmostEqual(
                float(js_res["wedge"]["best_net_edge_cents"]),
                py_wedge.best_net_edge_cents,
                places=6,
            )
            self.assertAlmostEqual(
                float(js_res["eq_default"]["kxinx_spxw_wedge"]["best_net_edge_cents"]),
                float(py_eq_snap["kxinx_spxw_wedge"]["best_net_edge_cents"]),
                places=6,
            )
            self.assertAlmostEqual(
                float(js_res["eq_default"]["overnight_intraday"]["expected_intraday_reversal_bps"]),
                float(py_eq_snap["overnight_intraday"]["expected_intraday_reversal_bps"]),
                places=6,
            )
            self.assertEqual(js_res["eq_bool"]["starting_equity_usd"], 15000.0)
            self.assertAlmostEqual(
                float(js_res["gz"]),
                ShortHorizonCompoundingOptimizer.grossman_zhou_effective_fraction(0.40, 0.05, 0.25, 0.20),
                places=9,
            )
            self.assertEqual(float(js_res["mac_deg"]), 0.0)
            self.assertAlmostEqual(
                float(js_res["wf_2500"][0]["allocated_usd"]),
                float(ShortHorizonCompoundingOptimizer.waterfall_allocate(2500.0, 0.0)[0]["allocated_usd"]),
                places=2,
            )
            self.assertEqual(int(js_res["orb_mes"]["contracts"]), py_orb.contracts)
            self.assertAlmostEqual(
                float(js_res["etf_fed"][0]["expected_etf_move_bps"]),
                py_etfs[0].expected_etf_move_bps,
                places=6,
            )

    def test_t5_02_partial_slate_resolution_blocks_orders_on_resolved_leg(self) -> None:
        """T5-02: Partially resolved EventSlateState blocks new orders on resolved leg while open legs quote."""
        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000
        legs = [
            ("KXSLATE-26NOV29-L1", 18.0, 20.0, 0.0, 2400.0),
            ("KXSLATE-26NOV29-L2", 32.0, 34.0, 2401.0, 2450.0),
            ("KXSLATE-26NOV29-L3", 20.0, 22.0, 2451.0, None),
        ]
        opps = [
            _make_opportunity(
                mid,
                venue="kalshi",
                title=f"Partial Slate Leg {idx}",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="COUNTERS",
                yes_bid_cents=bid,
                yes_ask_cents=ask,
                mutually_exclusive_slate=True,
                event_ticker="KXSLATE-26NOV29",
                hazard_score=0.0,
            )
            for idx, (mid, bid, ask, _lo, _hi) in enumerate(legs, 1)
        ]
        overrides = {
            mid: MarketInstrument(
                market_id=mid,
                kalshi_ticker=mid,
                title=f"Partial Slate Leg {idx}",
                category="COUNTERS",
                slate_id="KXSLATE-26NOV29",
                strike_floor=lo,
                strike_cap=hi,
                venue=Venue.KALSHI,
                mutually_exclusive_slate=True,
            )
            for idx, (mid, _bid, _ask, lo, hi) in enumerate(legs, 1)
        }
        init_snaps = [
            L2SnapshotEvent(
                pair_id=mid,
                venue=Venue.KALSHI,
                yes_bids=((bid, 100.0),),
                yes_asks=((ask, 100.0),),
                exchange_ts_ms=t0_ms + idx * 100,
                recv_ns=t0_ns + idx * 100_000_000,
                seq=1,
            )
            for idx, (mid, bid, ask, _lo, _hi) in enumerate(legs, 1)
        ]
        desk = AutonomousShadowDesk(ShadowSessionConfig(initial_cash_usd=10_000.0))
        try:
            desk.provision_from_opportunities(opps, instrument_overrides=overrides)
            for snap in init_snaps:
                asyncio.run(desk.bus.publish(snap))

            # Settle ONLY Leg 1 (`KXSLATE-26NOV29-L1`) while Legs 2 & 3 remain open
            res_l1 = ResolutionEvent(
                pair_id="KXSLATE-26NOV29-L1",
                venue=Venue.KALSHI,
                outcome_yes=0,
                close_ts_ms=t0_ms + 1_000,
                settlement_ts_ms=t0_ms + 1_500,
                recv_ns=t0_ns + 1_500_000_000,
            )
            asyncio.run(desk.bus.publish(res_l1))
            orders_before = set(desk.portfolio.orders.keys())

            # Trigger Pod1 on the partial slate via COUNTER_UPDATE + L2 snapshot on open Leg 2
            post_res_events = [
                TelemetryEvent(
                    pair_id="KXSLATE-26NOV29",
                    source="COUNTER_UPDATE",
                    observed_ts_ms=t0_ms + 2_000,
                    published_ts_ms=t0_ms + 2_100,
                    recv_ns=t0_ns + 2_100_000_000,
                    payload={
                        "current_count": 2420,
                        "baseline_remaining": 15.0,
                        "hours_remaining": 4.0,
                    },
                ),
                L2SnapshotEvent(
                    pair_id="KXSLATE-26NOV29-L2",
                    venue=Venue.KALSHI,
                    yes_bids=((32.0, 100.0),),
                    yes_asks=((34.0, 100.0),),
                    exchange_ts_ms=t0_ms + 2_200,
                    recv_ns=t0_ns + 2_200_000_000,
                    seq=2,
                ),
            ]
            report = asyncio.run(desk.run_recorded_session(events=post_res_events, opportunities=None))
            orders_after = [
                o for oid, o in desk.portfolio.orders.items() if oid not in orders_before
            ]
            self.assertTrue(
                all(o.pair_id != "KXSLATE-26NOV29-L1" for o in orders_after),
                f"Resolved leg KXSLATE-26NOV29-L1 received post-resolution orders: {orders_after}",
            )
            self.assertTrue(
                any(o.pair_id in ("KXSLATE-26NOV29-L2", "KXSLATE-26NOV29-L3") for o in orders_after),
                "Open legs of the partially resolved slate must remain quotable.",
            )
            # Direct proxy submission onto resolved leg is blocked prior to RiskGuardian / BrokerPort
            blocked = desk.widen_proxy.submit_order(
                OrderIntent(
                    client_order_id="T5-RESOLVED-LEG-BLOCK",
                    strategy_id="POD1_COUNTER_SLATE",
                    pair_id="KXSLATE-26NOV29-L1",
                    kalshi_ticker="KXSLATE-26NOV29-L1",
                    venue=Venue.KALSHI,
                    action=OrderAction.BUY,
                    side=OrderSide.NO,
                    limit_price_cents=82.0,
                    contracts=5,
                    tif=TimeInForce.IOC,
                    post_only=False,
                    slate_id="KXSLATE-26NOV29",
                    submitted_recv_ns=t0_ns + 2_300_000_000,
                    rationale="Should be blocked on resolved leg",
                ),
                now_ns=t0_ns + 2_300_000_000,
            )
            self.assertEqual(blocked.status, OrderStatus.REJECTED)
            self.assertEqual(blocked.reject_reason, "PAIR_ALREADY_RESOLVED")
            self.assertNotIn(blocked.order_id, desk.portfolio.orders)
            self.assertTrue(report.double_entry_ok)
        finally:
            desk.close()

    def test_t5_03_bool_inputs_rejected_or_fallback_across_wave3(self) -> None:
        """T5-03: bool (True/False) numeric inputs are rejected or safely fallen back across Wave 3."""
        for bad_cfg in (
            {"initial_cash_usd": True},
            {"initial_cash_usd": False},
            {"max_hazard_score": True},
            {"max_hazard_score": False},
            {"max_events": True},
            {"max_events": False},
        ):
            with self.assertRaises(ValueError):
                ShadowSessionConfig(**bad_cfg)  # type: ignore[arg-type]

        sh_true = build_default_shadow_snapshot(bankroll_usd=True)  # type: ignore[arg-type]
        self.assertEqual(sh_true["bankroll_usd"], 10_000.0)
        json.dumps(sh_true, allow_nan=False)

        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
                spot_spx=True,  # type: ignore[arg-type]
                strike=6000.0,
                dk=5.0,
                call_lower=12.10,
                call_upper=6.90,
                iv_at_strike=0.16,
                d_iv_d_strike=-0.00025,
                kalshi_yes_bid_cents=46.0,
                kalshi_yes_ask_cents=48.0,
                dealer_net_gex_usd_per_1pct=1e8,
            )
        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
                prev_close=True,  # type: ignore[arg-type]
                open_price=504.0,
                current_or_close=501.48,
            )
        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
                symbol="MES",
                or_high=6010.0,
                or_low=6002.0,
                current_price=6012.0,
                atr_14d=True,  # type: ignore[arg-type]
                rvol_pct=140.0,
            )
        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
                symbol="MES",
                or_high=6010.0,
                or_low=6002.0,
                current_price=6012.0,
                atr_14d=60.0,
                rvol_pct=140.0,
                fee_per_side_usd=True,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
                "KXFED",
                delta_prob=True,  # type: ignore[arg-type]
            )

        eq_true = build_default_equities_snapshot(starting_equity_usd=True)  # type: ignore[arg-type]
        self.assertEqual(eq_true["starting_equity_usd"], 15_000.0)
        json.dumps(eq_true, allow_nan=False)

    def test_t5_06_server_api_state_nonfinite_telemetry_json_safety(self) -> None:
        """T5-06: GET /api/state and WS /ws sanitize non-finite floats and reject bool query args."""
        from edge_finder.server import _sanitize_optional_unit, _sanitize_zq_price

        self.assertIsNone(_sanitize_optional_unit(True))  # type: ignore[arg-type]
        self.assertIsNone(_sanitize_optional_unit(False))  # type: ignore[arg-type]
        self.assertEqual(_sanitize_zq_price(True), 95.54)  # type: ignore[arg-type]
        self.assertEqual(_sanitize_zq_price(False), 95.54)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "t5_06.db")
            try:
                bus = UnifiedEventBus()
                inst = MarketInstrument(
                    market_id="KXMKT-NAN-TEST",
                    kalshi_ticker="KXMKT-NAN-TEST",
                    title="Non-finite float guard test",
                    venue=Venue.KALSHI,
                )
                sm = SingleMarketState(inst)
                sm.book.yes_bids = {48.0: float("nan")}
                sm.book.yes_asks = {52.0: 100.0}
                sm.book.synced = True
                sm.latest_telemetry["CUSTOM"] = TelemetryEvent(
                    pair_id=inst.market_id,
                    source="CUSTOM",
                    observed_ts_ms=1_000,
                    published_ts_ms=1_000,
                    recv_ns=1_000_000_000,
                    payload={"metric": float("nan")},
                )
                bus.register_market(sm)

                client = TestClient(create_cockpit_app(bus, ledger, UI_HTML_PATH))
                resp = client.get("/api/state")
                self.assertEqual(resp.status_code, 200)
                json.dumps(resp.json(), allow_nan=False)

                with client.websocket_connect("/ws") as ws:
                    ws_snap = ws.receive_json()
                    json.dumps(ws_snap, allow_nan=False)
                    self.assertEqual(ws_snap["type"], "STATE_SNAPSHOT")
            finally:
                ledger.close()

    def test_t5_07_compounding_maclean_and_spxw_extreme_boundaries(self) -> None:
        """T5-07: MacLean negative vol / floor>=1 priority and SPXW extreme boundaries."""
        with self.assertRaises(ValueError):
            ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(0.15, -0.40, 2.0, 0.50)

        # Degenerate floor_ratio >= 1.0 must evaluate before target_multiple <= 1.0
        self.assertEqual(
            ShortHorizonCompoundingOptimizer.maclean_first_passage_prob(0.15, 0.40, 0.9, 1.1),
            0.0,
        )

        # iv_at_strike == 0.0 raises ValueError
        with self.assertRaises(ValueError):
            EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
                spot_spx=6000.0,
                strike=6000.0,
                dk=10.0,
                call_lower=25.0,
                call_upper=15.0,
                iv_at_strike=0.0,
                d_iv_d_strike=-0.00025,
                kalshi_yes_bid_cents=0.25,
                kalshi_yes_ask_cents=0.40,
                dealer_net_gex_usd_per_1pct=0.0,
                time_years=0.0,
            )

        # Valid extreme sub-half-cent bid/ask, time_years=0.0, dealer_net_gex=0.0
        extreme_sig = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
            spot_spx=6000.0,
            strike=6000.0,
            dk=10.0,
            call_lower=25.0,
            call_upper=15.0,
            iv_at_strike=0.16,
            d_iv_d_strike=-0.0005,
            kalshi_yes_bid_cents=0.25,
            kalshi_yes_ask_cents=0.40,
            dealer_net_gex_usd_per_1pct=0.0,
            time_years=0.0,
        )
        self.assertEqual(extreme_sig.gex_regime, "NEGATIVE_GEX_CASCADE")
        self.assertAlmostEqual(extreme_sig.kalshi_yes_bid_cents, 0.25, places=6)
        self.assertAlmostEqual(extreme_sig.kalshi_yes_ask_cents, 0.40, places=6)
        json.dumps(asdict(extreme_sig), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
