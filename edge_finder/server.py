# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // FASTAPI LOCAL UI & WEBSOCKET BRIDGE v4.5  ·░▒▓ ║
# ║ ──── Serves Cockpit UI v4.5 · OMS/Queue · Sister Bridge · FastCore  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Local & SSH-Tunnelled FastAPI HTTP + WebSocket Push Server (`http://127.0.0.1:8000`, `v4.5`).

Architecture & Security Highlights (`v4.5` / `mfams_fastcore v0.9.0`):
  1. Streams paired cross-venue books (`markets`) AND single-venue / slate Kalshi
     books (`single_markets`) over `WS /ws` (`50ms` coalesced, `CSWSH`-hardened),
     including live `kalshi_ticker`, `yes_ask` / `yes_ask_usd`, and `prob_change_24h`.
  2. Exposes live OMS state (`oms` + `murphy_decomposition`), Port-8001 `cross_desk_hedge_quotes`
     (including `KXNFP` + live L2 ask overlays), and `< 16 KiB` `GET /api/sister-bridge`
     (`EVENT_CLUSTER_REPLAY_V1`) for Port 8001.
  3. Exposes `RiskGuardian` circuit-breaker telemetry, `$100`–`$250k` Liquidity Pool &
     Niche Alpha / `mfams_fastcore v0.9.0` benchmarks (`/api/fastcore-bench`), zombie-daemon
     `GET /api/healthz` (`HTTP 503` on unexpected daemon exit), `/api/security-status`,
     and `POST /api/kill-switch` emergency order-group brake + immediate `P0_CRITICAL` Discord alert.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, is_dataclass
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Set

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from .al08_pods import build_al08_live_scanner_snapshot

from .bus import BookTopology, MarketEvent, UnifiedEventBus
from .catalyst_sniper import build_default_catalyst_sniper_snapshot
from .causal_telemetry_and_cascades import build_default_telemetry_and_cascade_snapshot
from .cboe_cme_feeds import build_default_cboe_cme_feeds_snapshot
from .cloud_daemon import CloudTraderDaemon, build_default_cloud_status_snapshot
from .compounding_sim import build_default_compounding_snapshot
from .crypto_futures_equities import BankrollTierComparisonEngine, Btc15mExactKernelPricer
from .discord_notifier import AlertSeverity, DiscordAlertNotifier
from .equities_spillover import CrossDeskTailHedgeSolver, build_default_equities_snapshot
from .fastcore_bridge import benchmark_fastcore
from .fast_track_wealth import build_default_fast_track_snapshot
from .kalshi_executor import PromotionStageController
from .kalshi_macro_sports_niches import build_default_kalshi_niches_snapshot
from .kalshi_new_alpha_parlays import build_default_kalshi_alpha_parlay_snapshot
from .kalshi_zero_fee_altdata import build_default_altdata_niches_snapshot
from .lip_rebate_maker import build_default_lip_maker_snapshot
from .liquidity_pool import LiquidityPoolArchitect
from .market_scanner import build_default_scanner_snapshot
from .mgcb_ev_session_scanner import build_default_mgcb_scanner_snapshot
from .microstructure_toxicity import build_default_toxicity_snapshot
from .ml_alpha_models import build_default_ml_alpha_snapshot
from .models import FeeEngine, LiquidityRole, PromotionStage, Venue, monotonic_epoch_ns
from .ncaab_and_transcript_feeds import build_default_ncaab_and_transcript_snapshot
from .orderbook import CrossVenueBookPair
from .parlay_pricer import ParlayCorrelationPricer, ParlayLeg
from .polymarket_whale_crossfire import build_default_whale_crossfire_snapshot
from .prop_orb_copy_router import build_default_prop_orb_snapshot
from .risk_guardian import RiskGuardian
from .security_guard import (
    SECURITY_RESPONSE_HEADERS,
    redact_mapping,
    run_security_posture_audit,
    sanitize_cloud_region,
    verify_http_request_security,
    verify_ws_handshake_security,
)
from .shadow_desk import build_default_shadow_snapshot
from .storage import LedgerStore, PortfolioLedger
from .validator import BacktestValidator, EventClusterPnl, PromotionValidationReport


def _to_json_safe(obj: Any) -> Any:
    """Recursively converts dataclasses, Enums, Paths, sets, and non-finite floats into JSON-serializable primitives."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {str(k): _to_json_safe(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    return obj


def _clamp_finite(raw: Optional[float], fallback: float, floor: float) -> float:
    """Safely clamps an optional query float, rejecting NaN/Inf and enforcing `floor`."""
    if raw is None or isinstance(raw, bool):
        return max(floor, float(fallback))
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return max(floor, float(fallback))
    if not math.isfinite(val):
        return max(floor, float(fallback))
    return max(floor, val)


def _clamp_range(raw: Optional[float], fallback: float, low: float, high: float) -> float:
    """Safely clamps an optional query float into `[low, high]`, rejecting bool/NaN/Inf."""
    fb_clamped = max(low, min(high, float(fallback)))
    if raw is None or isinstance(raw, bool):
        return fb_clamped
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return fb_clamped
    if not math.isfinite(val):
        return fb_clamped
    return max(low, min(high, val))


def _sanitize_optional_unit(raw: Optional[float]) -> Optional[float]:
    """Sanitizes an optional unit probability/CDF parameter to `[0.0, 1.0]`, returning `None` if absent/bool/non-finite."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return max(0.0, min(1.0, val))


def _sanitize_zq_price(raw: Optional[float], fallback: float = 95.54) -> float:
    """Sanitizes CME Fed Funds `ZQ` futures price into `(0.0, 100.0]`, falling back to `95.54`."""
    if raw is None or isinstance(raw, bool):
        return fallback
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(val) or val <= 0.0 or val > 100.0:
        return fallback
    return val


def _resolve_pair_poly_fee_rate(bp: CrossVenueBookPair) -> float:
    """Matches `FeeEngine.taker_fee_usd` effective Polymarket rate for a paired book."""
    if bp.poly_venue == Venue.POLY_US:
        return round(FeeEngine.POLY_US_BASE_COEFF * (1.0 - FeeEngine.POLY_US_API_REBATE), 5)
    cat_up = bp.pair.category.strip().upper()
    if (
        cat_up in ("CRYPTO_15M", "CRYPTO_5M", "CRYPTO_15M_BINARIES")
        and abs(bp.pair.poly_fee_rate - 0.03) < 1e-12
    ):
        return float(FeeEngine.POLY_CRYPTO_15M_FEE_RATE)
    return float(bp.pair.poly_fee_rate)


def create_cockpit_app(
    bus: UnifiedEventBus,
    ledger: LedgerStore,
    ui_html_path: Path,
    default_clip: int = 50,
    portfolio: Optional[PortfolioLedger] = None,
    risk_guardian: Optional[RiskGuardian] = None,
    promotion: Optional[PromotionStageController] = None,
    default_pool_usd: float = 10_000.0,
    validation_report: Optional[PromotionValidationReport] = None,
    pool_usd: Optional[float] = None,
    tier_engine: Optional[Any] = None,
    validator: Optional[BacktestValidator] = None,
) -> FastAPI:
    """
    Builds the local FastAPI application serving:
      - `GET  /`                -> Progressive-disclosure Cockpit UI (`ui/index.html`)
      - `GET  /api/state`       -> Full L2, OMS, double-entry portfolio, risk, pool, tiers, 15m & parlay JSON snapshot
      - `GET  /api/pool`        -> Dynamic 3-tranche Liquidity Pool & Quarter-Kelly blueprint + starting recommendation
      - `GET  /api/tiers`       -> Bankroll-tier edge decomposition & optimal starting strategy recommendation
      - `GET  /api/scanner`     -> Multi-venue market/combo discovery, rule-hazard audit & velocity rankings
      - `GET  /api/toxicity`    -> VPIN flow-toxicity, EventSlateState completeness/butterfly, dispersion & CME ZQ metrics
      - `GET  /api/shadow`      -> Closed-loop `AutonomousShadowDesk` session report & canary readiness gates
      - `GET  /api/compound`    -> Grossman-Zhou fractional Kelly multi-pod compounding & milestone trajectories
      - `GET  /api/equities`    -> `KXINX`/`SPXW` 0DTE digital wedge, GEX, overnight/intraday, micro-ORB & ETF betas
      - `POST /api/kill-switch` -> Atomic operator emergency stop (`cancel_all` / `order_groups/trigger`)
      - `WS   /ws`              -> Live push stream triggered on every `UnifiedEventBus` event
    """
    app = FastAPI(title="MFAMS Edge Finder Local Bridge", version="4.5.0")
    clients: Set[WebSocket] = set()
    compute_sem = asyncio.Semaphore(2)
    parlay_compute_sem = asyncio.Semaphore(2)
    ws_broadcast_state: Dict[str, Any] = {"last_sec": 0.0, "pending": False}
    baseline_mid_by_key: Dict[str, float] = {}

    def _seed_baseline_mid(key: str, mid_val: Optional[float]) -> None:
        if mid_val is None or not math.isfinite(float(mid_val)) or key in baseline_mid_by_key:
            return
        while len(baseline_mid_by_key) >= 8_192:
            baseline_mid_by_key.pop(next(iter(baseline_mid_by_key)), None)
        baseline_mid_by_key[key] = float(mid_val)

    for _pid, _bp in bus.books.items():
        _seed_baseline_mid(f"pair:{_pid}", _bp.kalshi_book.mid_yes_cents)
    for _mid, _sm in bus.single_markets.items():
        _seed_baseline_mid(f"single:{_mid}", _sm.book.mid_yes_cents)

    def _on_bus_seed_baseline(_ev: MarketEvent, st: BookTopology) -> None:
        from .orderbook import CrossVenueBookPair, EventSlateState, SingleMarketState

        if isinstance(st, CrossVenueBookPair):
            _seed_baseline_mid(f"pair:{st.pair.pair_id}", st.kalshi_book.mid_yes_cents)
        elif isinstance(st, SingleMarketState):
            _seed_baseline_mid(f"single:{st.instrument.market_id}", st.book.mid_yes_cents)
        elif isinstance(st, EventSlateState):
            for lg_id, lg_sm in st.legs.items():
                _seed_baseline_mid(f"single:{lg_id}", lg_sm.book.mid_yes_cents)

    bus.subscribe_universal(_on_bus_seed_baseline)
    app.state.baseline_mid_by_key = baseline_mid_by_key

    @app.middleware("http")
    async def _cockpit_security_middleware(request: Request, call_next: Callable[..., Any]) -> Any:
        block = verify_http_request_security(
            method=request.method,
            path=request.url.path,
            headers=dict(request.headers),
        )
        if block is not None:
            status_code, err_msg = block
            err_resp = JSONResponse({"ok": False, "error": err_msg}, status_code=status_code)
            for hk, hv in SECURITY_RESPONSE_HEADERS.items():
                err_resp.headers[hk] = hv
            err_resp.headers["Cache-Control"] = "no-store"
            return err_resp

        response = await call_next(request)
        for hk, hv in SECURITY_RESPONSE_HEADERS.items():
            response.headers[hk] = hv
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    effective_tier_engine = tier_engine if tier_engine is not None else BankrollTierComparisonEngine
    active_validation_report: Optional[PromotionValidationReport] = (
        validation_report
        if validation_report is not None
        else (promotion.last_validation_report if promotion is not None else None)
    )
    _ = validator  # Accepted for caller compatibility; `active_validation_report` carries evaluated gates.

    def _effective_pool_usd() -> float:
        if pool_usd is not None:
            return _clamp_finite(pool_usd, default_pool_usd, 100.0)
        if portfolio is not None:
            return _clamp_finite(portfolio.initial_cash_usd, default_pool_usd, 100.0)
        return _clamp_finite(default_pool_usd, 10_000.0, 100.0)

    # Pre-compute static quant diagnostics once at app creation (avoids 20k-sample MC per WS tick)
    cached_tier_comparison: List[Dict[str, Any]] = _to_json_safe(
        list(effective_tier_engine.compare_all_tiers())
    )
    sgp_diag = ParlayCorrelationPricer.evaluate_parlay(
        legs=[
            ParlayLeg("QB Over Pass Yds", fair_prob=0.55, market_yes_price=0.52, venue=Venue.KALSHI),
            ParlayLeg("WR Over Rec Yds", fair_prob=0.55, market_yes_price=0.52, venue=Venue.KALSHI),
        ],
        corr_matrix=[[1.0, 0.65], [0.65, 1.0]],
        exec_mode=LiquidityRole.MAKER,
        contracts=100,
    )
    xgp_diag = ParlayCorrelationPricer.evaluate_parlay(
        legs=[
            ParlayLeg("Game A ML", fair_prob=0.50, market_yes_price=0.50, venue=Venue.KALSHI),
            ParlayLeg("Game B ML", fair_prob=0.50, market_yes_price=0.50, venue=Venue.KALSHI),
        ],
        corr_matrix=[[1.0, 0.0], [0.0, 1.0]],
        exec_mode=LiquidityRole.TAKER,
        contracts=100,
    )
    cached_parlay_diagnostics: Dict[str, Any] = {
        "correlated_sgp_maker": {
            "label": "Correlated SGP Maker (rho=0.65, CLIFF)",
            "rho": 0.65,
            "exec_mode": LiquidityRole.MAKER.value,
            "contracts": 100,
            **_to_json_safe(sgp_diag),
        },
        "cross_game_parlay_taker": {
            "label": "Cross-Game Parlay Taker (rho=0.0, Moshrefi)",
            "rho": 0.0,
            "exec_mode": LiquidityRole.TAKER.value,
            "contracts": 100,
            **_to_json_safe(xgp_diag),
        },
    }
    cached_btc_15m_comparison: Dict[str, Any] = _to_json_safe(
        Btc15mExactKernelPricer.compare_kalshi_vs_polymarket_15m()
    )
    cached_default_shadow: Dict[str, Any] = _to_json_safe(
        build_default_shadow_snapshot(10_000.0)
    )
    cached_default_compound: Dict[str, Any] = _to_json_safe(
        build_default_compounding_snapshot(2_500.0, 0.20, 0.25, True)
    )
    cached_default_equities: Dict[str, Any] = _to_json_safe(
        build_default_equities_snapshot(15_000.0)
    )
    cached_default_lip_maker: Dict[str, Any] = _to_json_safe(
        build_default_lip_maker_snapshot(10_000.0, 1_000.0, 180.0, "KALSHI_CLIFF_COMBO_LEG")
    )
    cached_default_cloud_status: Dict[str, Any] = _to_json_safe(
        build_default_cloud_status_snapshot(2_500.0, "us-east-1", "SHADOW_PAPER")
    )
    cached_default_kalshi_niches: Dict[str, Any] = _to_json_safe(
        build_default_kalshi_niches_snapshot(100.0)
    )
    cached_default_altdata_niches: Dict[str, Any] = _to_json_safe(
        build_default_altdata_niches_snapshot(100.0)
    )
    cached_default_fast_track: Dict[str, Any] = _to_json_safe(
        build_default_fast_track_snapshot(1_500.0, 20.0, True, True, False)
    )
    cached_default_alpha_parlays: Dict[str, Any] = _to_json_safe(
        build_default_kalshi_alpha_parlay_snapshot(
            1_500.0,
            leg_prob=0.15,
            n_legs=2,
            rho=0.60,
            combo_ask_cents=2.30,
            k_cluster=5,
            michigan_resident=True,
        )
    )
    ui_discord_notifier = DiscordAlertNotifier()
    app.state.ui_discord_notifier = ui_discord_notifier

    def _serialize_pool(target_pool_usd: float) -> Dict[str, object]:
        bp = LiquidityPoolArchitect.build_blueprint(
            total_pool_usd=target_pool_usd,
            validation_report=active_validation_report,
            order_group_bound=bool(risk_guardian and risk_guardian.order_group_id),
        )
        return {
            "tranches": asdict(bp.tranches),
            "float_comparison": asdict(bp.float_comparison),
            "presets": [asdict(p) for p in bp.presets],
            "readiness_checklist": [asdict(item) for item in bp.readiness_checklist],
            "expected_annual_profit_usd": bp.allocator_plan.expected_annual_profit_usd,
            "expected_risk_adj_cagr_pct": bp.allocator_plan.expected_risk_adj_cagr_pct,
            "starting_recommendation": _to_json_safe(
                effective_tier_engine.recommend_starting_strategy(target_pool_usd)
            ),
        }

    def _build_validation_gates(
        bss: Optional[float], eq_dict: Optional[Dict[str, object]]
    ) -> List[Dict[str, object]]:
        seq_gaps = len(bus.sequence_gaps)
        ks_latched = bool(risk_guardian.kill_switch_latched) if risk_guardian else False
        if risk_guardian is None:
            risk_gate: Dict[str, object] = {
                "name": "Risk Firewall",
                "passed": False,
                "detail": f"Not attached (demo/replay mode; {seq_gaps} seq gap(s))",
            }
        elif ks_latched:
            risk_gate = {
                "name": "Risk Firewall",
                "passed": False,
                "detail": f"HALTED: {risk_guardian.kill_switch_reason or 'KILL_SWITCH_LATCHED'}",
            }
        elif seq_gaps > 0:
            risk_gate = {
                "name": "Risk Firewall",
                "passed": False,
                "detail": f"BLOCKED: {seq_gaps} sequence gap(s) detected",
            }
        else:
            risk_gate = {
                "name": "Risk Firewall",
                "passed": True,
                "detail": "Armed · 2%/6%/3% caps · 0 seq gaps",
            }

        if active_validation_report is not None:
            rep = active_validation_report
            return [
                {
                    "name": "Min Clusters (>=30)",
                    "passed": bool(rep.gate_min_clusters),
                    "detail": f"{rep.n_clusters} resolved event clusters",
                },
                {
                    "name": "95% CI PnL > $0",
                    "passed": bool(rep.gate_positive_ci95),
                    "detail": (
                        f"Bootstrap 95% lower CI ${rep.pnl_ci_lower_95_usd:+.2f} "
                        f"(MDD_99 {rep.mdd_99_bankroll_frac * 100:.1f}%)"
                    ),
                },
                {
                    "name": "Brier Skill > 0",
                    "passed": bool(rep.gate_brier_skill),
                    "detail": (
                        f"BSS = {rep.brier_skill_score:+.3f}"
                        if rep.brier_skill_score is not None
                        else "BSS not scored"
                    ),
                },
                {
                    "name": "2x Latency Survival",
                    "passed": bool(rep.gate_2x_latency_survival),
                    "detail": (
                        f"{rep.latency_2x_retention_ratio * 100:.1f}% retention "
                        f"(${rep.stressed_2x_latency_pnl_usd:+.2f} vs ${rep.baseline_latency_pnl_usd:+.2f})"
                    ),
                },
                {
                    "name": "Deflated Sharpe (DSR >= 0.90)",
                    "passed": bool(rep.gate_deflated_sharpe),
                    "detail": f"DSR = {rep.deflated_sharpe_prob:.3f} (M={rep.num_trials_deflated} trials)",
                },
                risk_gate,
            ]

        return [
            {
                "name": "Double-Entry WAL",
                "passed": portfolio is not None,
                "detail": (
                    f"Active (equity ${float(eq_dict['total_equity_usd']):,.2f})"
                    if (portfolio is not None and eq_dict is not None)
                    else "Not attached (read-only bus mode)"
                ),
            },
            {
                "name": "Brier Skill > 0",
                "passed": bool(bss is not None and bss > 0.0),
                "detail": (
                    f"BSS = {bss:+.3f}"
                    if bss is not None
                    else "Not scored (no resolved pod_forecasts)"
                ),
            },
            {
                "name": "5-Gate Cluster Validation",
                "passed": False,
                "detail": "Not run (run `python run_cockpit.py validate`)",
            },
            {
                "name": "2x Latency Stress",
                "passed": False,
                "detail": "Not run (requires 1x vs 2x latency replay)",
            },
            risk_gate,
        ]

    def _book_wire_overlay(
        base_key: str, book: Any
    ) -> Tuple[Optional[float], Optional[float], float]:
        best_ask = book.best_yes_ask
        yes_ask_c = round(float(best_ask[0]), 2) if best_ask is not None else None
        yes_ask_usd = round(float(best_ask[0]) / 100.0, 4) if best_ask is not None else None
        cur_mid = book.mid_yes_cents
        if cur_mid is not None and math.isfinite(float(cur_mid)):
            _seed_baseline_mid(base_key, float(cur_mid))
            base_mid = baseline_mid_by_key.get(base_key, float(cur_mid))
            prob_change_24h = round((float(cur_mid) - base_mid) / 100.0, 4)
        else:
            prob_change_24h = 0.0
        return yes_ask_c, yes_ask_usd, prob_change_24h

    def _serialize_hedge_quote(q: Any) -> Dict[str, object]:
        d = asdict(q)
        d["equities_proxy_symbol"] = q.equity_symbol
        d["kalshi_yes_ask_cents"] = q.kalshi_ask_cents
        return d

    def build_state_snapshot() -> Dict[str, object]:
        """Serializes L2 ladders, paper trades, OMS orders/fills/positions, risk, pool, and tiers."""
        markets_out: List[Dict[str, object]] = []
        live_asks_by_ticker: Dict[str, float] = {}
        for pid, bp in bus.books.items():
            quote = bp.best_arbitrage_quote(default_clip, bp.kalshi_book.last_recv_ns)
            yes_ask_c, yes_ask_usd, prob_chg = _book_wire_overlay(f"pair:{pid}", bp.kalshi_book)
            if yes_ask_c is not None and bp.pair.kalshi_ticker:
                live_asks_by_ticker[bp.pair.kalshi_ticker] = yes_ask_c
            markets_out.append(
                {
                    "pair_id": pid,
                    "kalshi_ticker": bp.pair.kalshi_ticker,
                    "title": bp.pair.title,
                    "category": bp.pair.category,
                    "rule_verified": bp.pair.rule_verified,
                    "kalshi_mid": bp.kalshi_book.mid_yes_cents,
                    "poly_mid": bp.poly_book.mid_yes_cents,
                    "yes_ask": yes_ask_c,
                    "yes_ask_usd": yes_ask_usd,
                    "prob_change_24h": prob_chg,
                    "kalshi_asks": bp.kalshi_book.top_yes_asks(5),
                    "kalshi_no_asks": bp.kalshi_book.top_no_asks(5),
                    "poly_yes_asks": bp.poly_book.top_yes_asks(5),
                    "poly_no_asks": bp.poly_book.top_no_asks(5),
                    "poly_fee_rate": _resolve_pair_poly_fee_rate(bp),
                    "net_edge_cents": round(quote.net_edge_cents, 2) if quote else None,
                    "total_fee_cents": round(quote.total_fee_cents, 2) if quote else None,
                }
            )

        single_out: List[Dict[str, object]] = []
        for mid, sm in bus.single_markets.items():
            yes_ask_c, yes_ask_usd, prob_chg = _book_wire_overlay(f"single:{mid}", sm.book)
            if yes_ask_c is not None and sm.instrument.kalshi_ticker:
                live_asks_by_ticker[sm.instrument.kalshi_ticker] = yes_ask_c
            single_out.append(
                {
                    "market_id": mid,
                    "kalshi_ticker": sm.instrument.kalshi_ticker,
                    "title": sm.instrument.title,
                    "category": sm.instrument.category,
                    "slate_id": sm.instrument.slate_id,
                    "mid_yes_cents": sm.book.mid_yes_cents,
                    "spread_cents": sm.book.spread_cents,
                    "yes_ask": yes_ask_c,
                    "yes_ask_usd": yes_ask_usd,
                    "prob_change_24h": prob_chg,
                    "yes_bids": sm.book.top_yes_bids(5),
                    "yes_asks": sm.book.top_yes_asks(5),
                }
            )

        eq_dict: Optional[Dict[str, object]] = None
        if portfolio is not None:
            eq_snap = portfolio.snapshot_equity(monotonic_epoch_ns(), bus=bus, persist=False)
            eq_dict = asdict(eq_snap)

        stage_str = (
            promotion.stage.value if promotion is not None else PromotionStage.BACKTEST.value
        )
        active_daemon: Optional[CloudTraderDaemon] = getattr(app.state, "cloud_daemon", None)
        daemon_rg = active_daemon.risk_guardian if active_daemon is not None else None
        ks_latched = bool(
            (risk_guardian is not None and risk_guardian.kill_switch_latched)
            or (daemon_rg is not None and daemon_rg.kill_switch_latched)
        )
        ks_reason = (
            (risk_guardian.kill_switch_reason if risk_guardian and risk_guardian.kill_switch_reason else "")
            or (daemon_rg.kill_switch_reason if daemon_rg and daemon_rg.kill_switch_reason else "")
        )
        exec_status: Dict[str, object] = {
            "promotion_stage": stage_str,
            "kill_switch_latched": ks_latched,
            "kill_switch_reason": ks_reason,
            "sequence_gaps": len(bus.sequence_gaps),
            "pin_risk_pulls": risk_guardian.pin_risk_pulls if risk_guardian else 0,
            "recycle_orders_staged": risk_guardian.recycle_orders_staged if risk_guardian else 0,
            "reject_counts": dict(risk_guardian.reject_counts) if risk_guardian else {},
        }

        bss = ledger.compute_brier_skill_score()
        murphy_decomp = ledger.compute_murphy_brier_decomposition()
        cur_pool_usd = _effective_pool_usd()
        has_live_kxnfp = any(t.upper().startswith("KXNFP") for t in live_asks_by_ticker)
        hedge_quotes_live, quant_slack_live = CrossDeskTailHedgeSolver.build_port8001_hedge_book(
            total_desk_bankroll_usd=cur_pool_usd,
            include_kxnfp=has_live_kxnfp,
            live_ask_overrides_cents=live_asks_by_ticker,
        )

        return {
            "type": "STATE_SNAPSHOT",
            "events_processed": bus.events_processed,
            "markets": markets_out,
            "single_markets": single_out,
            "trades": ledger.list_trades(limit=50),
            "oms": {
                "active_orders": ledger.list_orders(active_only=True, limit=40),
                "recent_fills": ledger.list_fills(limit=40),
                "open_positions": ledger.list_positions(open_only=True),
                "brier_skill_score": bss,
                "murphy_decomposition": murphy_decomp,
            },
            "portfolio_equity": eq_dict,
            "execution_status": exec_status,
            "liquidity_pool": _serialize_pool(cur_pool_usd),
            "validation_gates": _build_validation_gates(bss, eq_dict),
            "tier_comparison": cached_tier_comparison,
            "starting_recommendation": _to_json_safe(
                effective_tier_engine.recommend_starting_strategy(cur_pool_usd)
            ),
            "parlay_diagnostics": cached_parlay_diagnostics,
            "btc_15m_comparison": cached_btc_15m_comparison,
            "cross_desk_hedge_quotes": [_serialize_hedge_quote(q) for q in hedge_quotes_live],
            "quantization_slack_usd": quant_slack_live,
        }

    async def _broadcast_snapshot() -> None:
        if not clients:
            return
        ws_broadcast_state["last_sec"] = time.monotonic()
        payload = json.dumps(_to_json_safe(build_state_snapshot()), allow_nan=False)
        stale: List[WebSocket] = []
        for ws in list(clients):
            try:
                await asyncio.wait_for(ws.send_text(payload), timeout=1.0)
            except Exception:
                stale.append(ws)
        for s in stale:
            clients.discard(s)

    async def _deferred_broadcast() -> None:
        await asyncio.sleep(0.05)
        ws_broadcast_state["pending"] = False
        await _broadcast_snapshot()

    async def _broadcast_on_bus(_event: MarketEvent, _state: BookTopology) -> None:
        if not clients:
            return
        if (time.monotonic() - float(ws_broadcast_state["last_sec"])) >= 0.05:
            await _broadcast_snapshot()
        elif not ws_broadcast_state["pending"]:
            ws_broadcast_state["pending"] = True
            asyncio.create_task(_deferred_broadcast())

    bus.subscribe_universal(_broadcast_on_bus)

    @app.get("/")
    async def serve_ui() -> FileResponse:
        """Serves the Cloud-Light / Slate-Dark Cockpit UI (`ui/index.html`)."""
        return FileResponse(str(ui_html_path))

    @app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon() -> Response:
        """Silences browser `/favicon.ico` 404 noise with an empty 204 response."""
        return Response(status_code=204)

    @app.get("/api/state")
    async def get_state() -> JSONResponse:
        """REST snapshot of L2 books, OMS, double-entry equity, risk firewall, pool, and tiers."""
        return JSONResponse(_to_json_safe(build_state_snapshot()))

    @app.get("/api/sister-bridge")
    async def get_sister_bridge() -> JSONResponse:
        """Compact (< 16 KiB) cross-desk wire snapshot for sister container `MFAMS-Equities-Desk` (Port 8001)."""
        live_asks_by_ticker: Dict[str, float] = {}
        compact_markets: List[Dict[str, object]] = []
        for pid, bp in bus.books.items():
            yes_ask_c, yes_ask_usd, prob_chg = _book_wire_overlay(f"pair:{pid}", bp.kalshi_book)
            if yes_ask_c is not None and bp.pair.kalshi_ticker:
                live_asks_by_ticker[bp.pair.kalshi_ticker] = yes_ask_c
            compact_markets.append(
                {
                    "pair_id": pid,
                    "kalshi_ticker": bp.pair.kalshi_ticker,
                    "category": bp.pair.category,
                    "kalshi_mid": bp.kalshi_book.mid_yes_cents,
                    "yes_ask": yes_ask_c,
                    "yes_ask_usd": yes_ask_usd,
                    "prob_change_24h": prob_chg,
                }
            )
        compact_markets.sort(key=lambda m: abs(float(m.get("prob_change_24h") or 0.0)), reverse=True)
        compact_markets = compact_markets[:24]

        compact_singles: List[Dict[str, object]] = []
        for mid, sm in bus.single_markets.items():
            yes_ask_c, yes_ask_usd, prob_chg = _book_wire_overlay(f"single:{mid}", sm.book)
            if yes_ask_c is not None and sm.instrument.kalshi_ticker:
                live_asks_by_ticker[sm.instrument.kalshi_ticker] = yes_ask_c
            compact_singles.append(
                {
                    "market_id": mid,
                    "kalshi_ticker": sm.instrument.kalshi_ticker,
                    "category": sm.instrument.category,
                    "mid_yes_cents": sm.book.mid_yes_cents,
                    "yes_ask": yes_ask_c,
                    "yes_ask_usd": yes_ask_usd,
                    "prob_change_24h": prob_chg,
                }
            )
        compact_singles.sort(key=lambda m: abs(float(m.get("prob_change_24h") or 0.0)), reverse=True)
        compact_singles = compact_singles[:24]

        cur_pool_usd = _effective_pool_usd()
        hedge_quotes_live, quant_slack_live = CrossDeskTailHedgeSolver.build_port8001_hedge_book(
            total_desk_bankroll_usd=cur_pool_usd,
            include_kxnfp=True,
            live_ask_overrides_cents=live_asks_by_ticker,
        )
        active_daemon: Optional[CloudTraderDaemon] = getattr(app.state, "cloud_daemon", None)
        latched = bool(risk_guardian.kill_switch_latched) if risk_guardian is not None else False
        if not latched and active_daemon is not None:
            latched = bool(active_daemon.risk_guardian.kill_switch_latched)

        settled_rows = ledger.list_settled_event_cluster_rows(limit=16)
        for r in settled_rows:
            reg = str(r.get("event_regime") or "STANDARD")
            if reg in ("STANDARD", "REALIZED_FILL"):
                cid = str(r["cluster_id"])
                if cid in bus.books and bus.books[cid].pair.category:
                    r["event_regime"] = str(bus.books[cid].pair.category)[:32]
                elif cid in bus.single_markets and bus.single_markets[cid].instrument.category:
                    r["event_regime"] = str(bus.single_markets[cid].instrument.category)[:32]

        settled_clusters = [
            EventClusterPnl(
                cluster_id=str(r["cluster_id"]),
                settled_ts_ms=int(r["settled_ts_ms"]),
                net_pnl_usd=float(r["net_pnl_usd"]),
                capital_deployed_usd=float(r["capital_deployed_usd"]),
            )
            for r in settled_rows
        ]
        regime_tags = {str(r["cluster_id"]): str(r["event_regime"]) for r in settled_rows}
        cluster_envelope = BacktestValidator.export_event_cluster_envelope(
            settled_clusters,
            reference_bankroll_usd=max(100.0, cur_pool_usd),
            strategy_id="DESK_LIVE",
            regime_tags=regime_tags,
        )
        replay_items = list(cluster_envelope["event_clusters"])

        payload_dict: Dict[str, Any] = _to_json_safe(
            {
                "ok": True,
                "desk": "MFAMS-Edge-Finder",
                "version": "4.5",
                "events_processed": bus.events_processed,
                "kill_switch_latched": latched,
                "reference_bankroll_usd": cluster_envelope["reference_bankroll_usd"],
                "markets": compact_markets,
                "single_markets": compact_singles,
                "cross_desk_hedge_quotes": [_serialize_hedge_quote(q) for q in hedge_quotes_live],
                "quantization_slack_usd": quant_slack_live,
                "event_cluster_schema": cluster_envelope["schema_version"],
                "event_cluster_replay": replay_items,
            }
        )
        # Strict `< 16 KiB` (`16,384` bytes) cross-desk wire budget guard (two-stage trim)
        while len(json.dumps(payload_dict, allow_nan=False).encode("utf-8")) >= 15_872 and (
            len(payload_dict["event_cluster_replay"]) > 4
            or len(payload_dict["single_markets"]) > 8
            or len(payload_dict["markets"]) > 8
        ):
            if len(payload_dict["single_markets"]) > 8:
                payload_dict["single_markets"] = payload_dict["single_markets"][:-4]
            elif len(payload_dict["markets"]) > 8:
                payload_dict["markets"] = payload_dict["markets"][:-4]
            elif len(payload_dict["event_cluster_replay"]) > 4:
                payload_dict["event_cluster_replay"] = payload_dict["event_cluster_replay"][1:]

        while len(json.dumps(payload_dict, allow_nan=False).encode("utf-8")) >= 15_872 and (
            payload_dict["single_markets"]
            or payload_dict["markets"]
            or payload_dict["event_cluster_replay"]
        ):
            if payload_dict["single_markets"]:
                payload_dict["single_markets"].pop()
            elif payload_dict["markets"]:
                payload_dict["markets"].pop()
            elif payload_dict["event_cluster_replay"]:
                payload_dict["event_cluster_replay"].pop(0)

        return JSONResponse(payload_dict)

    @app.get("/api/pool")
    async def get_pool(pool_usd: Optional[float] = None) -> JSONResponse:
        """Dynamically computes the 3-tranche Liquidity Pool blueprint & starting strategy for any USD bankroll."""
        safe_pool = _clamp_finite(pool_usd, _effective_pool_usd(), 100.0)
        return JSONResponse(_serialize_pool(safe_pool))

    @app.get("/api/tiers")
    async def get_tiers(bankroll_usd: Optional[float] = None) -> JSONResponse:
        """Computes bankroll-tier starting strategy recommendation & full adverse-selection comparison."""
        safe_bankroll = _clamp_finite(bankroll_usd, _effective_pool_usd(), 100.0)
        return JSONResponse(
            {
                "bankroll_usd": round(safe_bankroll, 2),
                "starting_recommendation": _to_json_safe(
                    effective_tier_engine.recommend_starting_strategy(safe_bankroll)
                ),
                "tier_comparison": cached_tier_comparison,
            }
        )

    @app.get("/api/scanner")
    async def get_scanner(bankroll_usd: Optional[float] = None) -> JSONResponse:
        """Returns deterministic multi-venue market/combo discovery & rule-hazard rankings."""
        safe_bankroll = _clamp_finite(bankroll_usd, 2500.0, 100.0)
        payload = _to_json_safe(build_default_scanner_snapshot(bankroll_usd=safe_bankroll))
        return JSONResponse(payload)

    @app.get("/api/toxicity")
    async def get_toxicity(
        vpin_cdf: Optional[float] = None,
        bucket_volume: Optional[float] = None,
        zq_price: Optional[float] = None,
    ) -> JSONResponse:
        """Returns VPIN flow-toxicity, EventSlateState completeness, dispersion & CME ZQ jump metrics."""
        safe_cdf = _sanitize_optional_unit(vpin_cdf)
        safe_bucket = _clamp_finite(bucket_volume, 500.0, 10.0)
        safe_zq = _sanitize_zq_price(zq_price, 95.54)
        payload = _to_json_safe(
            build_default_toxicity_snapshot(
                vpin_cdf=safe_cdf,
                bucket_volume=safe_bucket,
                zq_price=safe_zq,
            )
        )
        return JSONResponse(payload)

    @app.get("/api/shadow")
    async def get_shadow(bankroll_usd: Optional[float] = None) -> JSONResponse:
        """Runs or returns the cached closed-loop `AutonomousShadowDesk` session & canary readiness snapshot."""
        safe_bankroll = _clamp_finite(bankroll_usd, 10_000.0, 100.0)
        if safe_bankroll == 10_000.0:
            return JSONResponse(cached_default_shadow)
        async with compute_sem:
            raw_shadow = await asyncio.to_thread(build_default_shadow_snapshot, bankroll_usd=safe_bankroll)
        return JSONResponse(_to_json_safe(raw_shadow))

    @app.get("/api/compound")
    async def get_compound(
        bankroll_usd: Optional[float] = None,
        max_dd: Optional[float] = None,
        kappa: Optional[float] = None,
        enforce_pdt: bool = True,
    ) -> JSONResponse:
        """Computes Grossman-Zhou drawdown-controlled multi-pod compounding & milestone trajectories."""
        safe_bankroll = _clamp_finite(bankroll_usd, 2_500.0, 100.0)
        safe_max_dd = _clamp_range(max_dd, 0.20, 0.0, 0.99)
        safe_kappa = _clamp_range(kappa, 0.25, 0.0, 2.0)
        safe_pdt = bool(enforce_pdt)
        if (safe_bankroll, safe_max_dd, safe_kappa, safe_pdt) == (2_500.0, 0.20, 0.25, True):
            return JSONResponse(cached_default_compound)
        async with compute_sem:
            raw_comp = await asyncio.to_thread(
                build_default_compounding_snapshot,
                starting_bankroll_usd=safe_bankroll,
                max_allowed_dd=safe_max_dd,
                kappa=safe_kappa,
                enforce_pdt_gate=safe_pdt,
            )
        return JSONResponse(_to_json_safe(raw_comp))

    @app.get("/api/equities")
    async def get_equities(equity_usd: Optional[float] = None) -> JSONResponse:
        """Computes KXINX/SPXW 0DTE wedge, GEX, overnight/intraday, micro-ORB & ETF macro spillover."""
        safe_equity = _clamp_finite(equity_usd, 15_000.0, 100.0)
        if safe_equity == 15_000.0:
            return JSONResponse(cached_default_equities)
        async with compute_sem:
            raw_eq = await asyncio.to_thread(build_default_equities_snapshot, starting_equity_usd=safe_equity)
        return JSONResponse(_to_json_safe(raw_eq))

    @app.get("/api/lip-maker")
    async def get_lip_maker(
        bankroll_usd: Optional[float] = None,
        target_size: Optional[float] = None,
        daily_pool_usd: Optional[float] = None,
        regime: str = "KALSHI_CLIFF_COMBO_LEG",
    ) -> JSONResponse:
        """Evaluates Kalshi LIP 1/5th queue-shielded Reference Prices, dual-bid rebates & DMM scorecard."""
        safe_bankroll = _clamp_finite(bankroll_usd, 10_000.0, 50.0)
        safe_target = _clamp_range(target_size, 1_000.0, 100.0, 20_000.0)
        safe_pool = _clamp_range(daily_pool_usd, 180.0, 0.0, 50_000.0)
        clean_regime = str(regime or "KALSHI_CLIFF_COMBO_LEG").strip().upper()
        if (safe_bankroll, safe_target, safe_pool, clean_regime) == (
            10_000.0,
            1_000.0,
            180.0,
            "KALSHI_CLIFF_COMBO_LEG",
        ):
            return JSONResponse(cached_default_lip_maker)
        payload = _to_json_safe(
            build_default_lip_maker_snapshot(
                bankroll_usd=safe_bankroll,
                target_size_contracts=safe_target,
                daily_pool_usd=safe_pool,
                regime=clean_regime,
            )
        )
        return JSONResponse(payload)

    @app.get("/api/kalshi-niches")
    async def get_kalshi_niches(bankroll_usd: Optional[float] = None) -> JSONResponse:
        """Evaluates P1-14..P1-17 Kalshi niches (KXCPI cliff, calendar arb, PGA cut, Senate/SCOTUS) + $100 fee guard."""
        safe_bankroll = _clamp_finite(bankroll_usd, 100.0, 25.0)
        if safe_bankroll == 100.0:
            return JSONResponse(cached_default_kalshi_niches)
        return JSONResponse(_to_json_safe(build_default_kalshi_niches_snapshot(bankroll_usd=safe_bankroll)))

    @app.get("/api/altdata-niches")
    async def get_altdata_niches(bankroll_usd: Optional[float] = None) -> JSONResponse:
        """Evaluates P1-18..P1-24 $0-maker-fee Kalshi alt-data engines + LIP $1.00 truncation optimizer."""
        safe_bankroll = _clamp_finite(bankroll_usd, 100.0, 25.0)
        if safe_bankroll == 100.0:
            return JSONResponse(cached_default_altdata_niches)
        return JSONResponse(_to_json_safe(build_default_altdata_niches_snapshot(bankroll_usd=safe_bankroll)))

    @app.get("/api/fast-track")
    async def get_fast_track(
        bankroll_usd: Optional[float] = None,
        hours_per_week: Optional[float] = None,
        michigan_resident: bool = True,
        include_prop_evals: bool = True,
        kiddie_tax: bool = False,
    ) -> JSONResponse:
        """Evaluates 4-stage Fast-Track Multi-Stage Wealth blueprint, 2026 OBBBA/Kiddie tax & Sim-Prop HJB."""
        safe_bankroll = _clamp_range(bankroll_usd, 1_500.0, 50.0, 1_000_000.0)
        safe_hours = _clamp_range(hours_per_week, 20.0, 2.0, 100.0)
        safe_mi = bool(michigan_resident)
        safe_prop = bool(include_prop_evals)
        safe_kiddie = bool(kiddie_tax)
        if (safe_bankroll, safe_hours, safe_mi, safe_prop, safe_kiddie) == (
            1_500.0,
            20.0,
            True,
            True,
            False,
        ):
            return JSONResponse(cached_default_fast_track)
        async with compute_sem:
            raw_ft = await asyncio.to_thread(
                build_default_fast_track_snapshot,
                starting_bankroll_usd=safe_bankroll,
                hours_per_week=safe_hours,
                michigan_resident=safe_mi,
                include_prop_evals=safe_prop,
                is_under_24_dependent_student=safe_kiddie,
            )
        return JSONResponse(_to_json_safe(raw_ft))

    @app.get("/api/kalshi-alpha-parlays")
    async def get_kalshi_alpha_parlays(
        bankroll_usd: Optional[float] = None,
        leg_prob: Optional[float] = None,
        n_legs: Optional[float] = None,
        rho: Optional[float] = None,
        combo_ask_cents: Optional[float] = None,
        k_cluster: Optional[float] = None,
        michigan_resident: bool = True,
        is_combo_maker: bool = False,
        is_sports_parlay: bool = False,
    ) -> JSONResponse:
        """Evaluates S-NEW-1..7 net-new Kalshi strategies, R2 Winner's Curse, and R3/R4 Student-t_5 tail parlays."""
        safe_w = _clamp_range(bankroll_usd, 1_500.0, 50.0, 10_000_000.0)
        safe_lp = _clamp_range(leg_prob, 0.15, 0.01, 0.95)
        safe_nl = int(round(_clamp_range(n_legs, 2.0, 2.0, 6.0)))
        safe_rho = _clamp_range(rho, 0.60, 0.0, 0.95)
        safe_ask = _clamp_range(combo_ask_cents, 2.30, 0.1, 95.0)
        safe_k = int(round(_clamp_range(k_cluster, 5.0, 1.0, 50.0)))
        safe_mi = bool(michigan_resident)
        safe_cm = bool(is_combo_maker)
        safe_sp = bool(is_sports_parlay)
        if (safe_w, safe_lp, safe_nl, safe_rho, safe_ask, safe_k, safe_mi, safe_cm, safe_sp) == (
            1_500.0,
            0.15,
            2,
            0.60,
            2.30,
            5,
            True,
            False,
            False,
        ):
            payload = dict(cached_default_alpha_parlays)
            payload["live_scanners"] = _to_json_safe(
                build_al08_live_scanner_snapshot(
                    bus=bus,
                    bankroll_usd=safe_w,
                    michigan_resident=safe_mi,
                )
            )
            return JSONResponse(payload)
        try:
            await asyncio.wait_for(parlay_compute_sem.acquire(), timeout=2.0)
        except asyncio.TimeoutError:
            return JSONResponse({"error": "parlay compute busy; retry shortly"}, status_code=503)
        try:
            raw_ap = await asyncio.to_thread(
                build_default_kalshi_alpha_parlay_snapshot,
                safe_w,
                leg_prob=safe_lp,
                n_legs=safe_nl,
                rho=safe_rho,
                combo_ask_cents=safe_ask,
                k_cluster=safe_k,
                michigan_resident=safe_mi,
                is_combo_maker=safe_cm,
                is_sports_parlay=safe_sp,
            )
        finally:
            parlay_compute_sem.release()
        payload = dict(_to_json_safe(raw_ap))
        payload["live_scanners"] = _to_json_safe(
            build_al08_live_scanner_snapshot(
                bus=bus,
                bankroll_usd=safe_w,
                michigan_resident=safe_mi,
            )
        )
        return JSONResponse(payload)

    @app.get("/api/telemetry-radar")
    async def get_telemetry_radar() -> JSONResponse:
        """Evaluates AL-07 (FAA ATCSCC, GOES-East, crt.sh, CFTC 40.2) and AL-02 (Binance/Hyperliquid cascade) feeds."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_telemetry_and_cascade_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/mgcb-scanner")
    async def get_mgcb_scanner() -> JSONResponse:
        """Evaluates FT-01 MI MGCB 12-book Stage 0 promo hedges, OBBBA §70114 +EV steam, and RAB 2022-22 escrow."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_mgcb_scanner_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/catalyst-sniper")
    async def get_catalyst_sniper() -> JSONResponse:
        """Evaluates FT-03 SEC EDGAR / SCOTUS / EIA catalyst parsers and Kalshi IOC <= 60c sniper plans."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_catalyst_sniper_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/whale-crossfire")
    async def get_whale_crossfire() -> JSONResponse:
        """Evaluates AL-01 Polygon/Polymarket fresh-wallet sweep radar and Kalshi cross-fire alerts."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_whale_crossfire_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/ncaab-transcripts")
    async def get_ncaab_transcripts() -> JSONResponse:
        """Evaluates OR-02 keyless ESPN/NCAA clock feed and OR-03 12-quarter earnings base-rate store."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_ncaab_and_transcript_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/ml-alpha")
    async def get_ml_alpha() -> JSONResponse:
        """Evaluates AL-03..AL-06 statistical/ML alpha models (Weather EMOS, CEO Habit/Contagion, Poll/IRT, GP/RAPM)."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_ml_alpha_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/prop-orb")
    async def get_prop_orb() -> JSONResponse:
        """Evaluates FT-02 local-PC MNQ/MES 15m ORB + 8-account TopstepX/CrossTrade EOD copy-router guardrails."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_prop_orb_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/cboe-cme")
    async def get_cboe_cme() -> JSONResponse:
        """Evaluates OR-05 Cboe SPXW 0DTE digital wedge (KXINX) and CME ZQ Fed Funds FOMC jump (KXFED) feeds."""
        async with compute_sem:
            snap = await asyncio.to_thread(build_default_cboe_cme_feeds_snapshot)
        return JSONResponse(_to_json_safe(snap))

    @app.get("/api/fastcore-bench")
    async def get_fastcore_bench(iterations: Optional[float] = None) -> JSONResponse:
        """Runs live latency benchmark of `FastDeciCentBook` + `Xoshiro256++` cluster bootstrap."""
        safe_iters = int(_clamp_range(iterations, 2_000.0, 200.0, 25_000.0))
        async with compute_sem:
            bench_res = await asyncio.to_thread(benchmark_fastcore, iterations=safe_iters)
        return JSONResponse(_to_json_safe(bench_res))

    @app.get("/api/healthz")
    async def get_healthz() -> JSONResponse:
        """Zero-secret container liveness probe (200 when active/halted_safe; 503 if background daemon task crashed)."""
        active_daemon: Optional[CloudTraderDaemon] = getattr(app.state, "cloud_daemon", None)
        latched = bool(risk_guardian.kill_switch_latched) if risk_guardian is not None else False
        if not latched and active_daemon is not None:
            latched = bool(active_daemon.risk_guardian.kill_switch_latched)
        bg_task = getattr(app.state, "cloud_daemon_task", None)
        if bg_task is None and active_daemon is not None:
            bg_task = getattr(active_daemon, "background_task", None)
        if bg_task is not None and callable(getattr(bg_task, "done", None)) and bg_task.done():
            is_cancelled = (
                bool(bg_task.cancelled()) if callable(getattr(bg_task, "cancelled", None)) else False
            )
            has_exc = False
            if not is_cancelled and callable(getattr(bg_task, "exception", None)):
                try:
                    has_exc = bg_task.exception() is not None
                except Exception:
                    has_exc = True
            is_clean_shutdown = (
                bool(getattr(active_daemon, "stop_requested", False)) and not has_exc
            )
            unrequested_cancel = (
                is_cancelled
                and active_daemon is not None
                and not bool(getattr(active_daemon, "stop_requested", False))
            )
            if has_exc or unrequested_cancel or (not is_cancelled and not latched and not is_clean_shutdown):
                return JSONResponse(
                    {"ok": False, "status": "degraded_daemon_crashed"},
                    status_code=503,
                )
        return JSONResponse({"ok": True, "status": "halted_safe" if latched else "active"})

    @app.get("/api/security-status")
    async def get_security_status() -> JSONResponse:
        """Returns defense-in-depth cybersecurity posture scorecard."""
        return JSONResponse(_to_json_safe(run_security_posture_audit()))

    @app.get("/api/cloud-status")
    async def get_cloud_status(
        bankroll_usd: Optional[float] = None,
        region: str = "us-east-1",
    ) -> JSONResponse:
        """Returns 24/7 `us-east-1` CloudTraderDaemon health, SSH tunnel command & DMM scorecard."""
        active_daemon: Optional[CloudTraderDaemon] = getattr(app.state, "cloud_daemon", None)
        if active_daemon is not None:
            return JSONResponse(redact_mapping(_to_json_safe(active_daemon.status_snapshot())))
        safe_bankroll = _clamp_finite(bankroll_usd, 2_500.0, 50.0)
        clean_region = sanitize_cloud_region(region)
        if (safe_bankroll, clean_region) == (2_500.0, "us-east-1"):
            return JSONResponse(cached_default_cloud_status)
        async with compute_sem:
            raw_cld = await asyncio.to_thread(
                build_default_cloud_status_snapshot,
                bankroll_usd=safe_bankroll,
                cloud_region=clean_region,
            )
        return JSONResponse(redact_mapping(_to_json_safe(raw_cld)))

    @app.post("/api/discord-test")
    async def post_discord_test() -> JSONResponse:
        """Dispatches a test Discord alert embed (or captures in dry-run outbox if webhook unset)."""
        payload = ui_discord_notifier.build_embed_payload(
            severity=AlertSeverity.P2_INFO,
            title="🔔 MFAMS Cockpit UI Test Ping",
            description="Verified Discord webhook alert pipeline from Cockpit UI (`us-east-1` ready).",
            fields=[
                {"name": "Mode", "value": "`DRY_RUN`" if ui_discord_notifier.dry_run else "`LIVE_WEBHOOK`", "inline": True},
                {"name": "Delivered Count", "value": f"`{ui_discord_notifier.delivered_count + 1}`", "inline": True},
            ],
        )
        res = await ui_discord_notifier.send_payload_async(payload, severity=AlertSeverity.P2_INFO)
        return JSONResponse(redact_mapping(_to_json_safe(res)))

    @app.post("/api/kill-switch")
    async def post_kill_switch() -> JSONResponse:
        """Operator emergency brake canceling all active orders, latching `RiskGuardian`, & firing `P0_CRITICAL` Discord alert."""
        now_ns = monotonic_epoch_ns()
        canceled = 0
        if risk_guardian is not None:
            canceled = risk_guardian.trigger_kill_switch("UI_OPERATOR_EMERGENCY_STOP", now_ns)
        active_daemon: Optional[CloudTraderDaemon] = getattr(app.state, "cloud_daemon", None)
        if active_daemon is not None and active_daemon.risk_guardian is not risk_guardian:
            canceled += active_daemon.risk_guardian.trigger_kill_switch("UI_OPERATOR_EMERGENCY_STOP", now_ns)

        alert_dispatched = False
        try:
            eq_usd = (
                portfolio.snapshot_equity(now_ns, bus=bus, persist=False).total_equity_usd
                if portfolio is not None
                else _effective_pool_usd()
            )
            notifier = active_daemon.notifier if active_daemon is not None else ui_discord_notifier
            if notifier.dry_run or not notifier.webhook_url:
                res_alert = notifier.send_kill_switch_alert(
                    reason="UI_OPERATOR_EMERGENCY_STOP",
                    equity_usd=eq_usd,
                    cancelled_orders=canceled,
                )
            else:
                res_alert = await asyncio.to_thread(
                    notifier.send_kill_switch_alert,
                    "UI_OPERATOR_EMERGENCY_STOP",
                    eq_usd,
                    canceled,
                )
            alert_dispatched = bool(res_alert.delivered)
        except Exception:
            alert_dispatched = False

        await _broadcast_snapshot()
        return JSONResponse(
            {
                "ok": True,
                "canceled_orders": canceled,
                "kill_switch_latched": bool(risk_guardian.kill_switch_latched)
                if risk_guardian
                else True,
                "discord_alert_dispatched": alert_dispatched,
            }
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        """Hydrates newly connected browser tabs immediately after CSWSH/Host/Token validation."""
        ws_err = verify_ws_handshake_security(
            headers=dict(ws.headers),
            query_token=str(ws.query_params.get("token") or ""),
        )
        if ws_err is not None or len(clients) >= 16:
            await ws.close(code=1008)
            return
        await ws.accept()
        clients.add(ws)
        try:
            await asyncio.wait_for(
                ws.send_text(json.dumps(_to_json_safe(build_state_snapshot()), allow_nan=False)),
                timeout=1.0,
            )
            while True:
                msg = await ws.receive_text()
                if len(msg) > 256:
                    await ws.close(code=1009)
                    break
        except (WebSocketDisconnect, RuntimeError, Exception):
            pass
        finally:
            clients.discard(ws)

    return app
