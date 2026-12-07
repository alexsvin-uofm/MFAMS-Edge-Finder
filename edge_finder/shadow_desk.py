# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // AUTONOMOUS CLOSED-LOOP SHADOW DESK        ·░▒▓ ║
# ║ ──── Discovery -> EventBus -> VPIN -> Pod1..5 -> RiskGuardian -> OMS ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Closed-Loop Autonomous Shadow Desk (`Wave 3 Milestone M1`).

Unifies Wave 1 & Wave 2 engines into a single deterministic orchestrator supporting
both recorded/synthetic sessions (`LIVE_SHADOW`) and Kalshi sandbox execution
(`KALSHI_DEMO`), while strictly forbidding real-money `MICRO_LIVE_CANARY` routing:
  1. **Hazard-Filtered Discovery Provisioning** (`provision_from_opportunities`):
     Filters `ScannedMarketOpportunity` candidates via `hazard_score <= max_hazard_score`,
     normalizes venue identifiers, and provisions `CrossVenueBookPair`,
     `EventSlateState` (adding all legs prior to `bus.register_slate`), and
     `SingleMarketState` topologies onto `UnifiedEventBus` & `PortfolioLedger`.
  2. **Bus-Ordered Execution & Microstructure Pipeline**:
     Registers subscribers in deterministic order:
       (1) Inner `SimulatedBroker.attach_to_bus()` (fills, activations, markouts, settlements)
       (2) `RiskGuardian.attach_to_bus()` (drawdown, seq-gap, NTM pin-risk, VPIN pulls)
       (3) Desk observer (`VpinToxicityEngine` per market on `TradePrintEvent` +
           `MultiStrikeCompletenessScanner` on synced `EventSlateState`s)
       (4) `Pod1`–`Pod5` via `bus.subscribe_universal`, routing passive maker pods
           through a lightweight `_VpinSpreadWideningProxy` so `WIDEN_SPREADS`
           regimes automatically widen `post_only` quotes in logit space.
  3. **Zero-Lookahead & Live-Shadow Promotion Readiness**:
     Audits `TelemetryEvent` (`published_ts_ms >= observed_ts_ms`) and
     `ResolutionEvent` (`settlement_ts_ms >= close_ts_ms`) invariants before bus
     publication, verifies double-entry ledger parity, computes `+10s`/`+5m`
     maker markouts in bps (`1c = 100 bps`), and emits `PromotionReadinessCard`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
from typing import Any, AsyncIterator, Awaitable, Dict, Generic, List, Optional, Sequence, Set, Tuple, TypeVar
import urllib.parse

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from .alpha_models import BinaryMakerQuote, ForecastAndKellyEngine, clamp_prob, logit, sigmoid
from .al08_pods import Al08PodSuite
from .bus import BookTopology, MarketEvent, UnifiedEventBus
from .custom_pod_loader import (
    CustomPodDiscoveryResult,
    SafeCustomPodAdapter,
    discover_and_instantiate_custom_pods,
)
from .fastcore_bridge import fast_platt_pava_calibrate_and_murphy
from .kalshi_executor import (
    KalshiEnvironment,
    KalshiExecutionClient,
    KalshiOrderManager,
    PromotionStageController,
    ReconciliationReport,
)
from .live_ingestor import LiveIngestorSupervisor
from .live_oracles import LiveOraclePoller
from .maker_sim import BrokerPort, SimulatedBroker
from .market_scanner import (
    RuleHazardBreakdown,
    ScannedMarketOpportunity,
    StrategyFamily,
    build_default_scanner_snapshot,
)
from .microstructure_toxicity import (
    MultiStrikeCompletenessScanner,
    VpinEvaluation,
    VpinToxicityEngine,
)
from .models import (
    EquitySnapshot,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    PromotionStage,
    ResolutionEvent,
    TelemetryEvent,
    TradePrintEvent,
    Venue,
)
from .orderbook import CrossVenueBookPair, EventSlateState, SingleMarketState
from .pod_runners import (
    Pod1CounterSlateStrategy,
    Pod2NcaabPortalMakerStrategy,
    Pod3EarningsMentionStrategy,
    Pod4WeatherAsosStrategy,
    Pod5TwapAndLadderLagStrategy,
    Pod6AltDataAndCliffMaker,
)
from .risk_guardian import RiskGuardian, RiskLimits
from .storage import LedgerStore, PortfolioLedger


_T = TypeVar("_T")

_VALID_SHADOW_MODES = (PromotionStage.LIVE_SHADOW, PromotionStage.KALSHI_DEMO)
_MENTION_WORD_RE = re.compile(r"'([^']{2,40})'|\"([^\"]{2,40})\"")


def _finite(raw: Any, fallback: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return float(fallback)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(fallback)
    return val if math.isfinite(val) else float(fallback)


def _to_json_safe(obj: Any) -> Any:
    """Recursively converts dataclasses, Enums, Paths, and non-finite floats into JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, Enum):
        return _to_json_safe(obj.value)
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    return str(obj)


def _run_coro_sync(coro: Awaitable[_T]) -> _T:
    """Executes an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _extract_mention_word(title: str) -> Optional[str]:
    match = _MENTION_WORD_RE.search(title or "")
    if not match:
        return None
    word = (match.group(1) or match.group(2) or "").strip()
    return word or None


def _normalize_venue(raw_venue: str) -> Venue:
    token = str(raw_venue).strip().upper()
    return Venue(token)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION, GATE & SESSION REPORT DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ShadowSessionConfig:
    """Runtime configuration for `AutonomousShadowDesk` (`LIVE_SHADOW` or `KALSHI_DEMO` only)."""

    mode: PromotionStage = PromotionStage.LIVE_SHADOW
    initial_cash_usd: float = 10_000.0
    max_hazard_score: float = 0.25
    vpin_guard_enabled: bool = True
    max_events: int = 200
    db_path: Optional[Path] = None
    order_group_id: Optional[str] = None
    enforce_stale_telemetry: bool = False
    target_words: Optional[Dict[str, str]] = None
    vpin_bucket_volume: float = 250.0
    vpin_window_n: int = 10
    vpin_classification_mode: str = "bvc"
    enable_online_pod_calibration: bool = True
    calibration_min_resolved_samples: int = 8
    enforce_murphy_promotion_gate: bool = False
    max_murphy_reliability: float = 0.040
    min_murphy_brier_skill_score: float = 0.0
    murphy_gate_min_samples: int = 6
    pod6_queue_hazard_shield: bool = False
    michigan_resident: bool = True
    enable_al08_pods: bool = False
    al08_rfq_confirm_delay_ns: int = 3_000_000_000
    enable_custom_pods: bool = False
    custom_pods_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        try:
            stage = (
                self.mode
                if isinstance(self.mode, PromotionStage)
                else PromotionStage(str(self.mode).strip().upper())
            )
        except ValueError as exc:
            raise ValueError(f"Unsupported shadow desk mode: {self.mode!r}") from exc
        if stage not in _VALID_SHADOW_MODES:
            raise ValueError(
                f"AutonomousShadowDesk only permits LIVE_SHADOW or KALSHI_DEMO, got {stage.value!r}"
            )
        self.mode = stage

        if isinstance(self.initial_cash_usd, bool):
            raise ValueError(f"initial_cash_usd must not be a bool, got {self.initial_cash_usd!r}")
        cash = float(self.initial_cash_usd)
        if not math.isfinite(cash) or cash <= 0.0:
            raise ValueError(f"initial_cash_usd must be finite and > 0.0, got {self.initial_cash_usd!r}")
        self.initial_cash_usd = cash

        if isinstance(self.max_hazard_score, bool):
            raise ValueError(f"max_hazard_score must not be a bool, got {self.max_hazard_score!r}")
        haz = float(self.max_hazard_score)
        if not math.isfinite(haz) or not (0.0 <= haz <= 1.0):
            raise ValueError(f"max_hazard_score must be finite in [0.0, 1.0], got {self.max_hazard_score!r}")
        self.max_hazard_score = haz

        if isinstance(self.max_events, bool) or not isinstance(self.max_events, int) or self.max_events <= 0:
            raise ValueError(f"max_events must be an int > 0, got {self.max_events!r}")
        self.max_events = int(self.max_events)

        if isinstance(self.vpin_bucket_volume, bool):
            raise ValueError(f"vpin_bucket_volume must not be a bool, got {self.vpin_bucket_volume!r}")
        vpin_bv = float(self.vpin_bucket_volume)
        if not math.isfinite(vpin_bv) or vpin_bv <= 0.0:
            raise ValueError(f"vpin_bucket_volume must be finite and > 0.0, got {self.vpin_bucket_volume!r}")
        self.vpin_bucket_volume = vpin_bv

        if isinstance(self.vpin_window_n, bool) or not isinstance(self.vpin_window_n, int) or self.vpin_window_n < 1:
            raise ValueError(f"vpin_window_n must be an int >= 1, got {self.vpin_window_n!r}")
        self.vpin_window_n = int(self.vpin_window_n)

        vpin_mode = str(self.vpin_classification_mode).strip().lower()
        if vpin_mode not in VpinToxicityEngine.VALID_MODES:
            raise ValueError(
                f"vpin_classification_mode must be one of {VpinToxicityEngine.VALID_MODES}, "
                f"got {self.vpin_classification_mode!r}"
            )
        self.vpin_classification_mode = vpin_mode

        if self.db_path is not None and not isinstance(self.db_path, Path):
            self.db_path = Path(self.db_path)

        self.enable_online_pod_calibration = bool(self.enable_online_pod_calibration)
        if (
            isinstance(self.calibration_min_resolved_samples, bool)
            or not isinstance(self.calibration_min_resolved_samples, int)
            or self.calibration_min_resolved_samples < 2
        ):
            raise ValueError(
                "calibration_min_resolved_samples must be an int >= 2, "
                f"got {self.calibration_min_resolved_samples!r}"
            )
        self.calibration_min_resolved_samples = int(self.calibration_min_resolved_samples)

        self.enforce_murphy_promotion_gate = bool(self.enforce_murphy_promotion_gate)
        if isinstance(self.max_murphy_reliability, bool):
            raise ValueError("max_murphy_reliability must not be a bool")
        max_rel = float(self.max_murphy_reliability)
        if not math.isfinite(max_rel) or not (0.0 <= max_rel <= 1.0):
            raise ValueError(
                f"max_murphy_reliability must be finite in [0.0, 1.0], got {self.max_murphy_reliability!r}"
            )
        self.max_murphy_reliability = max_rel

        if isinstance(self.min_murphy_brier_skill_score, bool):
            raise ValueError("min_murphy_brier_skill_score must not be a bool")
        min_bss = float(self.min_murphy_brier_skill_score)
        if not math.isfinite(min_bss) or not (-10.0 <= min_bss <= 1.0):
            raise ValueError(
                "min_murphy_brier_skill_score must be finite in [-10.0, 1.0], "
                f"got {self.min_murphy_brier_skill_score!r}"
            )
        self.min_murphy_brier_skill_score = min_bss

        if (
            isinstance(self.murphy_gate_min_samples, bool)
            or not isinstance(self.murphy_gate_min_samples, int)
            or self.murphy_gate_min_samples < 2
        ):
            raise ValueError(
                f"murphy_gate_min_samples must be an int >= 2, got {self.murphy_gate_min_samples!r}"
            )
        self.murphy_gate_min_samples = int(self.murphy_gate_min_samples)
        self.pod6_queue_hazard_shield = bool(self.pod6_queue_hazard_shield)
        self.michigan_resident = bool(self.michigan_resident)
        self.enable_al08_pods = bool(self.enable_al08_pods)
        if (
            isinstance(self.al08_rfq_confirm_delay_ns, bool)
            or not isinstance(self.al08_rfq_confirm_delay_ns, int)
            or self.al08_rfq_confirm_delay_ns < 0
        ):
            raise ValueError(
                "al08_rfq_confirm_delay_ns must be an int >= 0, "
                f"got {self.al08_rfq_confirm_delay_ns!r}"
            )
        self.al08_rfq_confirm_delay_ns = int(self.al08_rfq_confirm_delay_ns)
        self.enable_custom_pods = bool(self.enable_custom_pods)
        if self.custom_pods_dir is not None and not isinstance(self.custom_pods_dir, Path):
            self.custom_pods_dir = Path(self.custom_pods_dir)


@dataclass
class PromotionGateCheck:
    """Single quantitative live-shadow promotion gate outcome."""

    name: str
    passed: bool
    observed: str
    threshold: str


@dataclass
class PromotionReadinessCard:
    """Summary scorecard determining whether the shadow desk is cleared for canary promotion."""

    ready_for_canary: bool
    mode: str
    checks: List[PromotionGateCheck]
    blocking_reasons: List[str]


@dataclass
class ShadowSessionReport:
    """Complete execution, safety, markout, and ledger parity report for a shadow session."""

    mode: str
    discovered_count: int
    admitted_count: int
    rejected_hazard_count: int
    provisioned_books: Dict[str, List[str]]
    events_processed: int
    sequence_gaps: int
    lookahead_violations: int
    orders_submitted: int
    fills_count: int
    vpin_pulls: int
    pin_risk_pulls: int
    recycle_orders_staged: int
    gross_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    markout_10s_avg_bps: float
    markout_5m_avg_bps: float
    double_entry_ok: bool
    completeness_signals_count: int
    readiness: PromotionReadinessCard
    murphy_calibration: Optional[Dict[str, Any]] = None
    pod_murphy_by_strategy: Optional[Dict[str, Dict[str, Any]]] = None
    online_calibrations_applied: int = 0
    al08_metrics: Dict[str, Any] = field(default_factory=dict)
    custom_pods: Dict[str, Any] = field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════════════
# 2. OFFLINE DEMO TRANSPORT & VPIN LOGIT-WIDENING BROKER PROXY
# ══════════════════════════════════════════════════════════════════════════════


class _OfflineKalshiDemoTransport:
    """
    Deterministic in-memory `HttpTransport` mirroring Kalshi Trade API v2 endpoints
    for `PromotionStage.KALSHI_DEMO` when demo credentials are not configured.
    """

    def __init__(self, portfolio: PortfolioLedger) -> None:
        self.portfolio = portfolio
        self._seq = 0
        self._orders: Dict[str, Dict[str, Any]] = {}

    def __call__(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        body: Optional[bytes],
    ) -> Tuple[int, Dict[str, Any]]:
        _ = headers  # Verified signed upstream by KalshiExecutionClient
        parsed = urllib.parse.urlparse(url)
        path = parsed.path
        payload = json_loads_bytes(body)
        m = method.upper()

        if m == "POST" and path.endswith("/portfolio/events/orders"):
            self._seq += 1
            oid = f"DEMO-ORD-{self._seq:06d}"
            count = int(payload.get("count", 1))
            ord_obj = {
                "order_id": oid,
                "client_order_id": str(payload.get("client_order_id") or ""),
                "ticker": str(payload.get("ticker") or ""),
                "action": str(payload.get("action") or "buy"),
                "side": str(payload.get("side") or "yes"),
                "yes_price": payload.get("yes_price"),
                "no_price": payload.get("no_price"),
                "count": count,
                "remaining_count": count,
                "fill_count": 0,
                "status": "resting",
                "order_group_id": payload.get("order_group_id"),
            }
            self._orders[oid] = ord_obj
            return 201, {"order": dict(ord_obj)}

        if m == "POST" and path.endswith("/amend"):
            parts = path.strip("/").split("/")
            oid = parts[-2] if len(parts) >= 2 else ""
            ord_obj = self._orders.get(oid)
            if ord_obj is None:
                return 404, {"error": "order_not_found"}
            if "yes_price" in payload:
                ord_obj["yes_price"] = payload["yes_price"]
            if "no_price" in payload:
                ord_obj["no_price"] = payload["no_price"]
            if "count" in payload:
                new_total = int(payload["count"])
                fill_cnt = int(ord_obj.get("fill_count", 0))
                ord_obj["count"] = new_total
                ord_obj["remaining_count"] = max(0, new_total - fill_cnt)
            if "updated_client_order_id" in payload:
                ord_obj["client_order_id"] = payload["updated_client_order_id"]
            return 200, {"order": dict(ord_obj)}

        if m == "DELETE" and path.endswith("/portfolio/events/orders/batched"):
            canceled: List[Dict[str, Any]] = []
            for oid in payload.get("ids", []):
                ord_obj = self._orders.get(str(oid))
                if ord_obj is not None:
                    ord_obj["status"] = "canceled"
                    ord_obj["remaining_count"] = 0
                    canceled.append(dict(ord_obj))
            return 200, {"orders": canceled}

        if m == "DELETE" and "/portfolio/events/orders/" in path:
            oid = path.rstrip("/").split("/")[-1]
            ord_obj = self._orders.get(oid)
            if ord_obj is None:
                return 404, {"error": "order_not_found"}
            ord_obj["status"] = "canceled"
            ord_obj["remaining_count"] = 0
            return 200, {"order": dict(ord_obj)}

        if m == "POST" and path.endswith("/portfolio/order_groups/create"):
            return 201, {"order_group_id": "DEMO-GRP-DEFAULT"}

        if m == "PUT" and "/portfolio/order_groups/" in path and path.endswith("/trigger"):
            parts = path.strip("/").split("/")
            gid = parts[-2] if len(parts) >= 2 else ""
            for ord_obj in self._orders.values():
                if not gid or ord_obj.get("order_group_id") == gid:
                    ord_obj["status"] = "canceled"
                    ord_obj["remaining_count"] = 0
            return 200, {"status": "triggered"}

        if m == "GET" and path.endswith("/portfolio/balance"):
            avail = round(self.portfolio.available_cash_usd, 4)
            return 200, {"balance": int(round(avail * 100.0)), "balance_dollars": avail}

        if m == "GET" and path.endswith("/portfolio/positions"):
            mkt_pos: List[Dict[str, Any]] = []
            by_pair: Dict[str, List[Any]] = {}
            for (venue, pair_id, side), pos in self.portfolio.positions.items():
                if venue != Venue.KALSHI or pos.open_contracts <= 0:
                    continue
                fp = self.portfolio.fee_pairs.get(pair_id)
                ticker = fp.kalshi_ticker if (fp is not None and fp.kalshi_ticker) else pair_id
                entry = by_pair.setdefault(pair_id, [ticker, 0, 0])
                if side == OrderSide.YES:
                    entry[1] += int(pos.open_contracts)
                else:
                    entry[2] += int(pos.open_contracts)
            for ticker, yes_cnt, no_cnt in by_pair.values():
                if yes_cnt > 0 or no_cnt > 0:
                    mkt_pos.append(
                        {
                            "ticker": ticker,
                            "position": yes_cnt - no_cnt,
                            "yes_contracts": yes_cnt,
                            "no_contracts": no_cnt,
                        }
                    )
            return 200, {"market_positions": mkt_pos}

        if m == "GET" and path.endswith("/portfolio/events/orders"):
            resting = [dict(o) for o in self._orders.values() if o.get("status") == "resting"]
            return 200, {"orders": resting}

        return 200, {}


def json_loads_bytes(raw: Optional[bytes]) -> Dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw.decode("utf-8"))
    return parsed if isinstance(parsed, dict) else {}


class _OfflineDemoKalshiOrderManager(KalshiOrderManager):
    """
    `KalshiOrderManager` subclass for offline `KALSHI_DEMO` mode that synchronizes
    `ingest_private_ws_frame(...)` fills and cancellations onto `_OfflineKalshiDemoTransport._orders`,
    preserving genuine orphan detection for unrecorded exchange orders while keeping
    WS-fill + `reconcile_from_rest()` clean.
    """

    def __init__(
        self,
        client: KalshiExecutionClient,
        portfolio: PortfolioLedger,
        offline_transport: _OfflineKalshiDemoTransport,
        **kwargs: Any,
    ) -> None:
        super().__init__(client=client, portfolio=portfolio, **kwargs)
        self._offline_transport = offline_transport

    def _sync_offline_order(self, order: OrderRecord) -> None:
        exch_ord = self._offline_transport._orders.get(order.order_id)
        if exch_ord is None:
            return
        exch_ord["fill_count"] = int(order.filled_contracts)
        exch_ord["remaining_count"] = int(order.remaining_contracts)
        if order.status == OrderStatus.FILLED:
            exch_ord["status"] = "executed"
            exch_ord["remaining_count"] = 0
        elif order.status in (OrderStatus.CANCELED, OrderStatus.REJECTED):
            exch_ord["status"] = "canceled"
            exch_ord["remaining_count"] = 0
        else:
            exch_ord["status"] = "resting"

    def ingest_private_ws_frame(
        self, raw_json: str, now_ns: Optional[int] = None
    ) -> None:
        before: Dict[str, Tuple[OrderStatus, int, int]] = {
            oid: (o.status, o.filled_contracts, o.remaining_contracts)
            for oid, o in self.portfolio.orders.items()
        }
        super().ingest_private_ws_frame(raw_json, now_ns=now_ns)
        for oid, order in self.portfolio.orders.items():
            prev = before.get(oid)
            cur = (order.status, order.filled_contracts, order.remaining_contracts)
            if prev != cur:
                self._sync_offline_order(order)

    def reconcile_from_rest(self, cash_tolerance_usd: float = 0.05) -> ReconciliationReport:
        """
        Mirrors `KalshiOrderManager.reconcile_from_rest()` while preserving separate
        `yes_contracts` and `no_contracts` counts emitted by `_OfflineKalshiDemoTransport`
        when both YES and NO legs are held on the same `pair_id` (including `YES == NO`).
        """
        bal = self.client.get_balance()
        if "balance_dollars" in bal:
            exch_cash = float(bal["balance_dollars"])
        else:
            exch_cash = float(bal.get("balance", 0.0)) / 100.0

        local_avail = self.portfolio.available_cash_usd
        cash_drift = round(exch_cash - local_avail, 4)

        pos_resp = self.client.get_positions()
        mkt_positions = pos_resp.get("market_positions") or pos_resp.get("positions") or []
        mismatches: List[str] = []
        seen_pair_ids: Set[str] = set()
        for mp in mkt_positions:
            ticker = str(mp.get("ticker") or "")
            pair_id = self.ticker_to_pair.get(ticker, ticker)
            seen_pair_ids.add(pair_id)
            if "yes_contracts" in mp or "no_contracts" in mp:
                exch_yes = max(0, int(mp.get("yes_contracts", 0)))
                exch_no = max(0, int(mp.get("no_contracts", 0)))
            else:
                pos_raw = mp.get("position_fp") if "position_fp" in mp else mp.get("position", 0)
                signed_qty = int(round(float(pos_raw)))
                exch_yes = max(0, signed_qty)
                exch_no = max(0, -signed_qty)

            loc_yes_rec = self.portfolio.positions.get((Venue.KALSHI, pair_id, OrderSide.YES))
            loc_no_rec = self.portfolio.positions.get((Venue.KALSHI, pair_id, OrderSide.NO))
            loc_yes = loc_yes_rec.open_contracts if loc_yes_rec else 0
            loc_no = loc_no_rec.open_contracts if loc_no_rec else 0
            if exch_yes != loc_yes or exch_no != loc_no:
                mismatches.append(
                    f"{ticker}: exch(YES={exch_yes},NO={exch_no}) != local(YES={loc_yes},NO={loc_no})"
                )

        for (venue, pair_id, side), lpos in self.portfolio.positions.items():
            if venue == Venue.KALSHI and lpos.open_contracts > 0 and pair_id not in seen_pair_ids:
                mismatches.append(
                    f"{pair_id}: exch(0) != local({side.value}={lpos.open_contracts})"
                )

        ord_resp = self.client.get_resting_orders()
        exch_orders = ord_resp.get("orders") or []
        local_active_ids = {o.order_id for o in self.active_orders()}
        orphans = tuple(
            str(eo.get("order_id"))
            for eo in exch_orders
            if str(eo.get("order_id")) not in local_active_ids
        )

        clean = (abs(cash_drift) <= cash_tolerance_usd) and not mismatches and not orphans
        return ReconciliationReport(
            exchange_cash_usd=round(exch_cash, 4),
            local_available_cash_usd=round(local_avail, 4),
            cash_drift_usd=cash_drift,
            position_mismatches=tuple(mismatches),
            orphan_exchange_order_ids=orphans,
            is_clean=clean,
        )


class _BoundedAsyncFrames(Generic[_T]):
    """
    Async iterator wrapper bounding `run_live_session` frame consumption.

    Stops before reading or yielding the next frame once `stop_event.is_set()` or
    `bus.events_processed >= target_events`, and yields control (`await asyncio.sleep(0)`)
    between frames so tight synchronous async generators cannot overshoot `max_events`.
    """

    def __init__(
        self,
        source: AsyncIterator[_T],
        bus: UnifiedEventBus,
        target_events: int,
        stop_event: asyncio.Event,
    ) -> None:
        self._iterator = source.__aiter__()
        self._bus = bus
        self._target_events = target_events
        self._stop_event = stop_event
        self._yielded_any = False

    def __aiter__(self) -> "_BoundedAsyncFrames[_T]":
        return self

    async def __anext__(self) -> _T:
        if self._yielded_any:
            await asyncio.sleep(0)
        if self._stop_event.is_set() or self._bus.events_processed >= self._target_events:
            raise StopAsyncIteration
        item = await self._iterator.__anext__()
        if self._stop_event.is_set() or self._bus.events_processed >= self._target_events:
            raise StopAsyncIteration
        self._yielded_any = True
        return item


class _VpinSpreadWideningProxy:
    """
    `BrokerPort` proxy wrapping `RiskGuardian` for maker pods (`Pod1..Pod5`).

    When `RiskGuardian.active_spread_multiplier(pair_id) > 1.0` and `post_only=True`,
    automatically widens passive quotes symmetrically in logit space around the current
    L2 book mid via `VpinToxicityEngine.widen_logit_quotes` without altering `pod_runners.py`.
    """

    def __init__(
        self,
        guardian: RiskGuardian,
        bus: UnifiedEventBus,
        portfolio: PortfolioLedger,
    ) -> None:
        self.guardian = guardian
        self.bus = bus
        self.portfolio = portfolio
        self.widen_adjustments: int = 0

    def _resolve_tick_size_cents(self, pair_id: str) -> float:
        sm = self.bus.single_markets.get(pair_id)
        if sm is not None:
            return max(0.05, _finite(getattr(sm.instrument, "tick_size_cents", 1.0), 1.0))
        sl = self.bus._leg_to_slate.get(pair_id)
        if sl is not None:
            leg = sl.legs.get(pair_id)
            if leg is not None:
                return max(0.05, _finite(getattr(leg.instrument, "tick_size_cents", 1.0), 1.0))
        return 1.0

    def _widen_price(
        self,
        pair_id: str,
        venue: Venue,
        action: OrderAction,
        side: OrderSide,
        limit_price_cents: float,
    ) -> float:
        mult = self.guardian.active_spread_multiplier(pair_id)
        if mult <= 1.0 + 1e-12:
            return limit_price_cents

        book = self.bus.resolve_book(pair_id, venue)
        if book is None or not book.synced or book.mid_yes_cents is None:
            return limit_price_cents

        mid_c = float(book.mid_yes_cents)
        tick_c = self._resolve_tick_size_cents(pair_id)
        yes_px = (
            float(limit_price_cents)
            if side == OrderSide.YES
            else round(100.0 - float(limit_price_cents), 2)
        )

        if tick_c < 1.0:
            if not (0.1 <= mid_c <= 99.9):
                return limit_price_cents
            step = max(0.05, float(tick_c))
            half_c = max(step, abs(mid_c - yes_px))
            base_bid = max(0.1, min(99.9 - step, mid_c - half_c))
            base_ask = min(99.9, max(0.1 + step, mid_c + half_c))
            if base_bid >= base_ask:
                base_bid = max(0.1, mid_c - step)
                base_ask = min(99.9, mid_c + step)

            r_x = logit(clamp_prob(mid_c / 100.0, 0.0005))
            half_bid_x = max(1e-4, r_x - logit(clamp_prob(base_bid / 100.0, 0.0005))) * mult
            half_ask_x = max(1e-4, logit(clamp_prob(base_ask / 100.0, 0.0005)) - r_x) * mult

            new_bid = max(0.1, min(99.9 - step, sigmoid(r_x - half_bid_x) * 100.0))
            new_ask = min(99.9, max(0.1 + step, sigmoid(r_x + half_ask_x) * 100.0))
            if new_bid >= new_ask:
                new_bid = max(0.1, mid_c - step)
                new_ask = min(99.9, mid_c + step)
            new_bid_no = 100.0 - new_ask

            if action == OrderAction.BUY and side == OrderSide.YES:
                target = min(float(limit_price_cents), new_bid)
            elif action == OrderAction.BUY and side == OrderSide.NO:
                target = min(float(limit_price_cents), new_bid_no)
            elif action == OrderAction.SELL and side == OrderSide.YES:
                target = max(float(limit_price_cents), new_ask)
            else:
                target = max(float(limit_price_cents), 100.0 - new_bid)

            snapped = round(round(target / step) * step, 2)
            return round(max(0.1, min(99.9, snapped)), 2)

        if not (1.0 <= mid_c <= 99.0):
            return limit_price_cents

        half_c = max(1.0, abs(mid_c - yes_px))
        base_bid = max(1.0, min(98.0, mid_c - half_c))
        base_ask = min(99.0, max(2.0, mid_c + half_c))
        if base_bid >= base_ask:
            base_bid = max(1.0, mid_c - 1.0)
            base_ask = min(99.0, mid_c + 1.0)

        base_quote = BinaryMakerQuote(
            reservation_yes_cents=mid_c,
            bid_yes_cents=base_bid,
            ask_yes_cents=base_ask,
            bid_no_cents=round(100.0 - base_ask, 2),
            spread_cents=round(base_ask - base_bid, 2),
            complete_set_merge_edge_cents=0.0,
            dr_as_logit_var=0.0,
        )
        widened = VpinToxicityEngine.widen_logit_quotes(base_quote, mult)

        if action == OrderAction.BUY and side == OrderSide.YES:
            target = min(float(limit_price_cents), widened.bid_yes_cents)
        elif action == OrderAction.BUY and side == OrderSide.NO:
            target = min(float(limit_price_cents), widened.bid_no_cents)
        elif action == OrderAction.SELL and side == OrderSide.YES:
            target = max(float(limit_price_cents), widened.ask_yes_cents)
        else:  # SELL NO -> equivalent to passive YES bid at 100 - no_px
            target = max(float(limit_price_cents), round(100.0 - widened.bid_yes_cents, 2))

        return round(max(1.0, min(99.0, target)), 2)

    def _is_pair_resolved(self, pair_id: str, slate_id: Optional[str] = None) -> bool:
        bp = self.bus.books.get(pair_id)
        if bp is not None and bp.resolution is not None:
            return True
        sm = self.bus.single_markets.get(pair_id)
        if sm is not None and sm.resolution is not None:
            return True
        sl = self.bus._leg_to_slate.get(pair_id)
        if sl is not None:
            leg = sl.legs.get(pair_id)
            if leg is not None and leg.resolution is not None:
                return True
        if slate_id:
            sl_by_id = self.bus.slates.get(slate_id)
            if sl_by_id is not None:
                leg = sl_by_id.legs.get(pair_id)
                if leg is not None and leg.resolution is not None:
                    return True
        return False

    def submit_order(self, intent: OrderIntent, now_ns: int) -> OrderRecord:
        if self._is_pair_resolved(intent.pair_id, intent.slate_id):
            return OrderRecord(
                order_id=f"BLOCKED-RESOLVED-{intent.client_order_id}",
                client_order_id=intent.client_order_id,
                strategy_id=intent.strategy_id,
                pair_id=intent.pair_id,
                kalshi_ticker=intent.kalshi_ticker,
                venue=intent.venue,
                action=intent.action,
                side=intent.side,
                limit_price_cents=float(intent.limit_price_cents),
                requested_contracts=int(intent.contracts),
                filled_contracts=0,
                remaining_contracts=0,
                tif=intent.tif,
                post_only=bool(intent.post_only),
                status=OrderStatus.REJECTED,
                reserved_cash_usd=0.0,
                order_group_id=intent.order_group_id,
                slate_id=intent.slate_id,
                submitted_recv_ns=int(intent.submitted_recv_ns),
                updated_recv_ns=int(now_ns),
                reject_reason="PAIR_ALREADY_RESOLVED",
                rationale=intent.rationale,
            )
        if intent.post_only:
            widened_px = self._widen_price(
                pair_id=intent.pair_id,
                venue=intent.venue,
                action=intent.action,
                side=intent.side,
                limit_price_cents=intent.limit_price_cents,
            )
            if abs(widened_px - intent.limit_price_cents) > 1e-6:
                self.widen_adjustments += 1
                intent = OrderIntent(
                    client_order_id=intent.client_order_id,
                    strategy_id=intent.strategy_id,
                    pair_id=intent.pair_id,
                    kalshi_ticker=intent.kalshi_ticker,
                    venue=intent.venue,
                    action=intent.action,
                    side=intent.side,
                    limit_price_cents=widened_px,
                    contracts=intent.contracts,
                    tif=intent.tif,
                    post_only=intent.post_only,
                    order_group_id=intent.order_group_id,
                    slate_id=intent.slate_id,
                    submitted_recv_ns=intent.submitted_recv_ns,
                    rationale=intent.rationale,
                )
        return self.guardian.submit_order(intent, now_ns)

    def cancel_order(
        self, order_id: str, now_ns: int, reason: str = "USER_CANCEL"
    ) -> Optional[OrderRecord]:
        return self.guardian.cancel_order(order_id, now_ns, reason=reason)

    def amend_order(
        self,
        order_id: str,
        new_limit_price_cents: float,
        new_total_contracts: int,
        now_ns: int,
    ) -> Optional[OrderRecord]:
        existing = self.guardian.portfolio.orders.get(order_id)
        if existing is not None and self._is_pair_resolved(existing.pair_id, existing.slate_id):
            return None
        eff_px = float(new_limit_price_cents)
        if existing is not None and existing.post_only:
            eff_px = self._widen_price(
                pair_id=existing.pair_id,
                venue=existing.venue,
                action=existing.action,
                side=existing.side,
                limit_price_cents=new_limit_price_cents,
            )
        if existing is not None and abs(eff_px - existing.limit_price_cents) < 1e-6:
            if new_total_contracts is None:
                return existing
            new_total_int = int(new_total_contracts)
            new_rem = new_total_int - existing.filled_contracts
            if (
                new_rem == existing.remaining_contracts
                or new_total_int == existing.requested_contracts
            ):
                return existing
        if (
            existing is not None
            and existing.post_only
            and abs(eff_px - float(new_limit_price_cents)) > 1e-6
        ):
            self.widen_adjustments += 1
        return self.guardian.amend_order(order_id, eff_px, new_total_contracts, now_ns)

    def cancel_all(
        self,
        pair_id: Optional[str] = None,
        now_ns: int = 0,
        reason: str = "CANCEL_ALL",
    ) -> int:
        return self.guardian.cancel_all(pair_id=pair_id, now_ns=now_ns, reason=reason)

    def active_orders(
        self,
        pair_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> List[OrderRecord]:
        return self.guardian.active_orders(pair_id=pair_id, strategy_id=strategy_id)


# ══════════════════════════════════════════════════════════════════════════════
# 3. AUTONOMOUS SHADOW DESK ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════


class AutonomousShadowDesk:
    """
    Closed-loop shadow & demo trading orchestrator uniting discovery hazard filtering,
    L2 event bus topology provisioning, VPIN flow-toxicity protection, multi-strike
    completeness scanning, `Pod1..Pod5` execution, `RiskGuardian`, and `PortfolioLedger`.
    """

    def __init__(
        self,
        config: Optional[ShadowSessionConfig] = None,
        broker: Optional[BrokerPort] = None,
        limits: Optional[RiskLimits] = None,
        matched_pairs: Optional[Sequence[MatchedPair]] = None,
    ) -> None:
        self.config = config or ShadowSessionConfig()
        self._closed = False

        db_target = self.config.db_path if self.config.db_path is not None else Path(":memory:")
        self.store = LedgerStore(db_target)
        try:
            self.portfolio = PortfolioLedger(
                self.store, initial_cash_usd=self.config.initial_cash_usd
            )
            self.bus = UnifiedEventBus()

            self._matched_pairs: Dict[str, MatchedPair] = {}
            self._ticker_to_pair: Dict[str, MatchedPair] = {}
            self._poly_cond_to_pair: Dict[str, MatchedPair] = {}
            self._venue_event_to_slate_id: Dict[Tuple[Venue, str], str] = {}
            self._slate_id_to_venue: Dict[str, Venue] = {}
            self._standalone_by_venue_event: Dict[Tuple[Venue, str], List[str]] = {}
            if matched_pairs:
                self._register_matched_pairs(matched_pairs)

            self.promotion: Optional[PromotionStageController] = None
            self.sim_broker: Optional[SimulatedBroker] = None
            self.kalshi_client: Optional[KalshiExecutionClient] = None
            self.kalshi_manager: Optional[KalshiOrderManager] = None
            self._offline_transport: Optional[_OfflineKalshiDemoTransport] = None

            if broker is not None:
                self.inner_broker: BrokerPort = broker
                if isinstance(broker, SimulatedBroker):
                    self.sim_broker = broker
                elif isinstance(broker, KalshiOrderManager):
                    self.kalshi_manager = broker
                if self.config.mode == PromotionStage.KALSHI_DEMO:
                    self.promotion = PromotionStageController(
                        initial_stage=PromotionStage.KALSHI_DEMO
                    )
            elif self.config.mode == PromotionStage.LIVE_SHADOW:
                self.sim_broker = SimulatedBroker(
                    bus=self.bus,
                    portfolio=self.portfolio,
                    submit_latency_ns=0,
                    cancel_latency_ns=0,
                )
                # Subscriber 1: SimulatedBroker BEFORE RiskGuardian & Pods
                self.sim_broker.attach_to_bus()
                self.inner_broker = self.sim_broker
            else:
                # PromotionStage.KALSHI_DEMO
                self.promotion = PromotionStageController(
                    initial_stage=PromotionStage.KALSHI_DEMO
                )
                env_key_id = os.environ.get("KALSHI_DEMO_KEY_ID", "").strip()
                env_key_path = os.environ.get("KALSHI_DEMO_PRIVATE_KEY_PATH", "").strip()
                if env_key_id and env_key_path and Path(env_key_path).exists():
                    pem_bytes = Path(env_key_path).read_bytes()
                    self.kalshi_client = KalshiExecutionClient(
                        api_key_id=env_key_id,
                        private_key_pem=pem_bytes,
                        env=KalshiEnvironment.DEMO,
                    )
                else:
                    priv_key = ed25519.Ed25519PrivateKey.generate()
                    pem_bytes = priv_key.private_bytes(
                        encoding=serialization.Encoding.PEM,
                        format=serialization.PrivateFormat.PKCS8,
                        encryption_algorithm=serialization.NoEncryption(),
                    )
                    demo_transport = _OfflineKalshiDemoTransport(self.portfolio)
                    self._offline_transport = demo_transport
                    self.kalshi_client = KalshiExecutionClient(
                        api_key_id="OFFLINE-KALSHI-DEMO-KEY",
                        private_key_pem=pem_bytes,
                        env=KalshiEnvironment.DEMO,
                        transport=demo_transport,
                    )
                if self._offline_transport is not None:
                    self.kalshi_manager = _OfflineDemoKalshiOrderManager(
                        client=self.kalshi_client,
                        portfolio=self.portfolio,
                        offline_transport=self._offline_transport,
                        promotion=self.promotion,
                        default_order_group_id=self.config.order_group_id,
                    )
                else:
                    self.kalshi_manager = KalshiOrderManager(
                        client=self.kalshi_client,
                        portfolio=self.portfolio,
                        promotion=self.promotion,
                        default_order_group_id=self.config.order_group_id,
                    )
                self.inner_broker = self.kalshi_manager

            eff_limits = (
                limits
                if limits is not None
                else RiskLimits(vpin_guard_enabled=self.config.vpin_guard_enabled)
            )
            self.guardian = RiskGuardian(
                inner_broker=self.inner_broker,
                bus=self.bus,
                portfolio=self.portfolio,
                limits=eff_limits,
                order_group_id=self.config.order_group_id,
                enforce_stale_telemetry=self.config.enforce_stale_telemetry,
            )
            # Subscriber 2: RiskGuardian BEFORE VPIN observer & Pods
            self.guardian.attach_to_bus()

            # Runtime monitoring & accounting state
            self.discovered_count: int = 0
            self.admitted_count: int = 0
            self.rejected_hazard_count: int = 0
            self._lookahead_violations: int = 0
            self._last_event_ns: int = 0
            self._vpin_engines: Dict[str, VpinToxicityEngine] = {}
            self.latest_vpin_evals: Dict[str, VpinEvaluation] = {}
            self.latest_completeness_scans: Dict[str, Dict[str, Any]] = {}
            self._pod_cal_models: Dict[str, Dict[str, Any]] = {}
            self._pod_cal_sample_counts: Dict[str, Tuple[int, int]] = {}
            self.online_calibrations_applied: int = 0
            self._live_stop_event: Optional[asyncio.Event] = None
            self._live_event_target: Optional[int] = None

            # Subscriber 3: Desk VPIN + Completeness observer BEFORE Pods
            self.bus.subscribe_universal(self._on_bus_event)

            # Subscriber 4: Pod1..Pod6 routed through RiskGuardian + VPIN spread-widening proxy
            self.widen_proxy = _VpinSpreadWideningProxy(self.guardian, self.bus, self.portfolio)
            self.pod1 = Pod1CounterSlateStrategy(self.widen_proxy, self.portfolio)
            self.pod2 = Pod2NcaabPortalMakerStrategy(self.widen_proxy, self.portfolio)
            self.pod3 = Pod3EarningsMentionStrategy(
                self.widen_proxy,
                self.portfolio,
                target_words=dict(self.config.target_words or {}),
            )
            self.pod4 = Pod4WeatherAsosStrategy(self.widen_proxy, self.portfolio)
            self.pod5 = Pod5TwapAndLadderLagStrategy(self.widen_proxy, self.portfolio)
            self.pod6 = Pod6AltDataAndCliffMaker(
                self.widen_proxy,
                self.portfolio,
                enable_queue_hazard_shield=self.config.pod6_queue_hazard_shield,
                calibrator=self.calibrate_pod_forecast,
            )

            self.bus.subscribe_universal(self._dispatch_pod1)
            self.bus.subscribe_universal(self._dispatch_pod2)
            self.bus.subscribe_universal(self._dispatch_pod3)
            self.bus.subscribe_universal(self._dispatch_pod4)
            self.bus.subscribe_universal(self._dispatch_pod5)
            self.bus.subscribe_universal(self._dispatch_pod6)

            self.al08_suite: Optional[Al08PodSuite] = None
            if self.config.enable_al08_pods:
                self.al08_suite = Al08PodSuite(
                    self.widen_proxy,
                    self.portfolio,
                    confirm_delay_ns=self.config.al08_rfq_confirm_delay_ns,
                    michigan_resident=self.config.michigan_resident,
                )
                self.bus.subscribe_universal(self._dispatch_al08)

            self.custom_pod_discovery: Optional[CustomPodDiscoveryResult] = None
            self.custom_pods: List[SafeCustomPodAdapter] = []
            if self.config.enable_custom_pods:
                self.custom_pod_discovery = discover_and_instantiate_custom_pods(
                    self.widen_proxy,
                    self.portfolio,
                    custom_pods_dir=self.config.custom_pods_dir,
                )
                self.custom_pods = list(self.custom_pod_discovery.adapters)
                for adapter in self.custom_pods:
                    self.bus.subscribe_universal(adapter.on_event)
        except Exception:
            self.close()
            raise

    def _register_matched_pairs(self, pairs: Sequence[MatchedPair]) -> None:
        for mp in pairs:
            self._matched_pairs[mp.pair_id] = mp
            if mp.kalshi_ticker:
                self._ticker_to_pair[mp.kalshi_ticker] = mp
            if mp.poly_condition_id:
                self._poly_cond_to_pair[mp.poly_condition_id] = mp
            self.portfolio.register_fee_pair(mp)
            self.store.upsert_pair(mp)

    @staticmethod
    def _is_resolved_topology(event: MarketEvent, state: BookTopology) -> bool:
        if isinstance(event, ResolutionEvent):
            return True
        if isinstance(state, (CrossVenueBookPair, SingleMarketState)):
            return state.resolution is not None
        if isinstance(state, EventSlateState):
            if state.legs and all(leg.resolution is not None for leg in state.legs.values()):
                return True
            ev_pair = str(getattr(event, "pair_id", "") or "")
            leg = state.legs.get(ev_pair)
            if leg is not None and leg.resolution is not None:
                return True
        return False

    def _dispatch_kalshi_pod(
        self,
        pod: Any,
        event: MarketEvent,
        state: BookTopology,
        *,
        allow_slate: bool = False,
    ) -> None:
        if self._is_resolved_topology(event, state):
            return
        if isinstance(state, SingleMarketState) and state.instrument.venue != Venue.KALSHI:
            return
        if isinstance(state, CrossVenueBookPair) and not str(state.pair.kalshi_ticker or "").strip():
            return
        if isinstance(state, EventSlateState) and not allow_slate:
            return
        pod.on_event(event, state)

    def _dispatch_pod1(self, event: MarketEvent, state: BookTopology) -> None:
        if self._is_resolved_topology(event, state):
            return
        self.pod1.on_event(event, state)

    def _dispatch_pod2(self, event: MarketEvent, state: BookTopology) -> None:
        self._dispatch_kalshi_pod(self.pod2, event, state, allow_slate=False)

    def _dispatch_pod3(self, event: MarketEvent, state: BookTopology) -> None:
        self._dispatch_kalshi_pod(self.pod3, event, state, allow_slate=False)

    def _dispatch_pod4(self, event: MarketEvent, state: BookTopology) -> None:
        if self._is_resolved_topology(event, state):
            return
        self.pod4.on_event(event, state)

    def _dispatch_pod5(self, event: MarketEvent, state: BookTopology) -> None:
        self._dispatch_kalshi_pod(self.pod5, event, state, allow_slate=True)

    def _dispatch_pod6(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, ResolutionEvent):
            self.pod6.on_event(event, state)
            return
        self._dispatch_kalshi_pod(self.pod6, event, state, allow_slate=False)

    def _dispatch_al08(self, event: MarketEvent, state: BookTopology) -> None:
        if self.al08_suite is not None:
            self.al08_suite.on_event(event, state)

    def calibrate_pod_forecast(
        self,
        strategy_id: str,
        raw_prob: float,
        raw_se: float,
    ) -> Tuple[float, float]:
        """
        Evaluates the online Platt-PAVA model for `strategy_id` once `>= calibration_min_resolved_samples`
        distinct settled markets with both outcome classes (`min(n_pos, n_neg) >= 2`) have resolved,
        returning `(p_cal, sigma_eff)` with nonlinear sigmoid Hessian `H^{-1}` epistemic confidence
        half-width `0.5 * |sigmoid(z + s_z) - sigmoid(z - s_z)|` and residual Murphy reliability floor
        `sqrt(max(0.0, REL - 0.02))`.
        """
        if isinstance(raw_prob, bool):
            safe_p = 0.5
        else:
            try:
                rp_f = float(raw_prob)
                safe_p = max(1e-4, min(1.0 - 1e-4, rp_f)) if math.isfinite(rp_f) else 0.5
            except (TypeError, ValueError, OverflowError):
                safe_p = 0.5

        if isinstance(raw_se, bool):
            safe_se = 0.025
        else:
            try:
                rs_f = float(raw_se)
                safe_se = max(0.0, rs_f) if math.isfinite(rs_f) else 0.025
            except (TypeError, ValueError, OverflowError):
                safe_se = 0.025

        if not self.config.enable_online_pod_calibration:
            return (safe_p, safe_se)
        model = self._pod_cal_models.get(strategy_id)
        if model is None:
            return (safe_p, safe_se)

        p_cal = ForecastAndKellyEngine.extremize_platt(safe_p, calibrator=model)
        xj = math.log(safe_p / (1.0 - safe_p))
        a = float(model.get("platt_slope_a", 1.0))
        b = float(model.get("platt_intercept_b", 0.0))
        z = a * xj + b
        inv_aa = float(model.get("hess_inv_aa", 0.0))
        inv_ab = float(model.get("hess_inv_ab", 0.0))
        inv_bb = float(model.get("hess_inv_bb", 0.0))
        s_z = math.sqrt(max(0.0, inv_aa * xj * xj + 2.0 * inv_ab * xj + inv_bb))

        def _sig(val: float) -> float:
            if val >= 0.0:
                ez = math.exp(-min(500.0, val))
                return 1.0 / (1.0 + ez)
            ez = math.exp(max(-500.0, val))
            return ez / (1.0 + ez)

        se_hess = 0.5 * abs(_sig(z + s_z) - _sig(z - s_z))
        rel_excess_var = max(0.0, float(model.get("reliability", 0.0)) - 0.02)
        sigma_eff = round(math.sqrt(safe_se * safe_se + se_hess * se_hess + rel_excess_var), 6)
        self.online_calibrations_applied += 1
        return (p_cal, sigma_eff)

    def _maybe_refit_pod_calibrators(self, resolved_event_or_pair: Any) -> None:
        if not self.config.enable_online_pod_calibration:
            return
        if isinstance(resolved_event_or_pair, ResolutionEvent):
            resolved_pair_id = resolved_event_or_pair.pair_id
            max_ts_ms: Optional[int] = int(resolved_event_or_pair.settlement_ts_ms)
            max_recv_ns: Optional[int] = int(resolved_event_or_pair.recv_ns)
        else:
            resolved_pair_id = str(resolved_event_or_pair)
            max_ts_ms = None
            max_recv_ns = None

        min_n = self.config.calibration_min_resolved_samples
        for sid in self.store.list_resolved_forecast_strategies(pair_id=resolved_pair_id, limit=64):
            stamp = self.store._pod_forecast_cache_stamp(sid)
            if stamp[0] < min_n or self._pod_cal_sample_counts.get(sid) == stamp:
                continue
            while len(self._pod_cal_sample_counts) >= 64 and sid not in self._pod_cal_sample_counts:
                self._pod_cal_sample_counts.pop(next(iter(self._pod_cal_sample_counts)), None)
            self._pod_cal_sample_counts[sid] = stamp

            rows = self.store.list_resolved_pod_forecasts(
                strategy_id=sid,
                limit=4_096,
                deduplicate_by_pair=True,
                most_recent=True,
                max_settled_ts_ms=max_ts_ms,
                max_settled_recv_ns=max_recv_ns,
            )
            if len(rows) < min_n:
                self._pod_cal_models.pop(sid, None)
                continue

            probs = [float(r["prob_yes"]) for r in rows]
            mids = [float(r["market_mid_prob"]) for r in rows]
            outcomes = [int(r["outcome_yes"]) for r in rows]
            n_pos = sum(1 for y in outcomes if y == 1)
            n_neg = len(outcomes) - n_pos
            logits = [
                math.log(max(1e-4, min(1.0 - 1e-4, pr)) / (1.0 - max(1e-4, min(1.0 - 1e-4, pr))))
                for pr in probs
            ]
            mean_x = sum(logits) / float(len(logits))
            var_x = sum((lx - mean_x) ** 2 for lx in logits) / float(len(logits))
            if min(n_pos, n_neg) < 2 or var_x <= 1e-9:
                self._pod_cal_models.pop(sid, None)
                continue

            lam2 = 0.05
            iso_blend = 0.0 if len(rows) < 25 else 0.35
            fit = dict(
                fast_platt_pava_calibrate_and_murphy(
                    train_probs=probs,
                    train_outcomes=outcomes,
                    eval_market_mids=mids,
                    l2_reg=lam2,
                    isotonic_blend=iso_blend,
                )
            )
            a = float(fit["platt_slope_a"])
            if a <= 0.0:
                self._pod_cal_models.pop(sid, None)
                continue
            b = float(fit["platt_intercept_b"])
            h_aa, h_ab, h_bb = lam2, 0.0, lam2
            for xi in logits:
                zi = a * xi + b
                qi = (
                    1.0 / (1.0 + math.exp(-min(500.0, zi)))
                    if zi >= 0.0
                    else math.exp(max(-500.0, zi)) / (1.0 + math.exp(max(-500.0, zi)))
                )
                wq = max(1e-12, qi * (1.0 - qi))
                h_aa += wq * xi * xi
                h_ab += wq * xi
                h_bb += wq
            det = max(1e-18, h_aa * h_bb - h_ab * h_ab)
            fit["hess_inv_aa"] = h_bb / det
            fit["hess_inv_ab"] = -h_ab / det
            fit["hess_inv_bb"] = h_aa / det
            while len(self._pod_cal_models) >= 64 and sid not in self._pod_cal_models:
                self._pod_cal_models.pop(next(iter(self._pod_cal_models)), None)
            self._pod_cal_models[sid] = fit

    def _on_bus_event(self, event: MarketEvent, state: BookTopology) -> None:
        ev_ns = int(getattr(event, "recv_ns", 0) or 0)
        if ev_ns > self._last_event_ns:
            self._last_event_ns = ev_ns

        if isinstance(event, TradePrintEvent):
            engine = self._vpin_engines.get(event.pair_id)
            if engine is None:
                engine = VpinToxicityEngine(
                    bucket_volume=self.config.vpin_bucket_volume,
                    window_n=self.config.vpin_window_n,
                    classification_mode=self.config.vpin_classification_mode,
                )
                self._vpin_engines[event.pair_id] = engine
            closed = engine.ingest_trade_event(event)
            if closed:
                vpin_eval = engine.evaluate()
                self.route_vpin_update(event.pair_id, vpin_eval, now_ns=ev_ns)
        elif isinstance(event, (L2SnapshotEvent, L2DeltaEvent)):
            if isinstance(state, EventSlateState) and state.all_synced():
                self.latest_completeness_scans[state.slate_id] = (
                    MultiStrikeCompletenessScanner.scan_event_slate(state)
                )
        elif isinstance(event, ResolutionEvent):
            if self.sim_broker is None:
                for o in list(self.guardian.active_orders(pair_id=event.pair_id)):
                    if o.venue == event.venue:
                        self.guardian.cancel_order(o.order_id, ev_ns, reason="MARKET_RESOLVED")
                self.portfolio.apply_resolution(event)
            elif (event.venue, event.pair_id) not in self.portfolio._resolved_markets:
                self.portfolio.apply_resolution(event)
            self._maybe_refit_pod_calibrators(event)

        if (
            self._live_stop_event is not None
            and self._live_event_target is not None
            and self.bus.events_processed >= self._live_event_target
        ):
            self._live_stop_event.set()

    def route_vpin_update(
        self, pair_id: str, vpin_eval: VpinEvaluation, now_ns: int = 0
    ) -> float:
        """
        Routes a `VpinEvaluation` into `RiskGuardian.update_vpin_state`, attaches
        a zero-lookahead `TelemetryEvent(source="VPIN_TOXICITY")` on matching registered
        topologies without double-counting pulls, and returns the active spread multiplier.
        """
        self.latest_vpin_evals[pair_id] = vpin_eval
        self.guardian.update_vpin_state(pair_id, vpin_eval, now_ns=now_ns)

        ts_ms = max(0, int(now_ns) // 1_000_000)
        tel = TelemetryEvent(
            pair_id=pair_id,
            source="VPIN_TOXICITY",
            observed_ts_ms=ts_ms,
            published_ts_ms=ts_ms,
            recv_ns=int(now_ns),
            payload=asdict(vpin_eval),
        )
        if pair_id == "*":
            for bp in self.bus.books.values():
                bp.latest_telemetry["VPIN_TOXICITY"] = tel
            for sl in self.bus.slates.values():
                sl.latest_telemetry["VPIN_TOXICITY"] = tel
                for leg in sl.legs.values():
                    leg.latest_telemetry["VPIN_TOXICITY"] = tel
            for sm in self.bus.single_markets.values():
                sm.latest_telemetry["VPIN_TOXICITY"] = tel
        else:
            if pair_id in self.bus.books:
                self.bus.books[pair_id].latest_telemetry["VPIN_TOXICITY"] = tel
            if pair_id in self.bus.slates:
                sl = self.bus.slates[pair_id]
                sl.latest_telemetry["VPIN_TOXICITY"] = tel
                for leg in sl.legs.values():
                    leg.latest_telemetry["VPIN_TOXICITY"] = tel
            if pair_id in self.bus._leg_to_slate:
                self.bus._leg_to_slate[pair_id].latest_telemetry["VPIN_TOXICITY"] = tel
            if pair_id in self.bus.single_markets:
                self.bus.single_markets[pair_id].latest_telemetry["VPIN_TOXICITY"] = tel

        return self.guardian.active_spread_multiplier(pair_id)

    def _resolve_slate_id(self, venue_enum: Venue, ev_tkr: str) -> Tuple[str, bool]:
        """
        Returns `(slate_id, already_registered_on_bus)` for `(venue_enum, ev_tkr)`,
        disambiguating cross-venue `event_ticker` collisions cleanly.
        """
        existing_sid = self._venue_event_to_slate_id.get((venue_enum, ev_tkr))
        if existing_sid is not None:
            return existing_sid, existing_sid in self.bus.slates

        claimed_venue = self._slate_id_to_venue.get(ev_tkr)
        if claimed_venue is None and ev_tkr in self.bus.slates:
            existing_slate = self.bus.slates[ev_tkr]
            leg_venues = {lg.instrument.venue for lg in existing_slate.legs.values()}
            if leg_venues and leg_venues == {venue_enum}:
                claimed_venue = venue_enum
            elif leg_venues:
                claimed_venue = next(iter(leg_venues))
            else:
                claimed_venue = venue_enum

        if claimed_venue is None or claimed_venue == venue_enum:
            sid = ev_tkr
        else:
            sid = f"{venue_enum.value}:{ev_tkr}"

        self._venue_event_to_slate_id[(venue_enum, ev_tkr)] = sid
        self._slate_id_to_venue[sid] = venue_enum
        return sid, sid in self.bus.slates

    def _promote_existing_market_to_slate(
        self,
        market_id: str,
        slate: EventSlateState,
        already_registered: bool,
    ) -> bool:
        """
        Moves an existing standalone `SingleMarketState` directly into `slate.legs`
        without overwriting its synced `L2OrderBook`, telemetry, or resolution state.
        """
        if market_id in slate.legs:
            return True
        if market_id in self.bus._leg_to_slate:
            return False
        existing_sm = self.bus.single_markets.get(market_id)
        if existing_sm is None:
            return False
        if existing_sm.instrument.slate_id is None:
            existing_sm.instrument = replace(existing_sm.instrument, slate_id=slate.slate_id)
        slate.legs[market_id] = existing_sm
        if already_registered:
            self.bus._leg_to_slate[market_id] = slate
        return True

    def provision_from_opportunities(
        self,
        opportunities: Sequence[ScannedMarketOpportunity],
        matched_pairs: Optional[Sequence[MatchedPair]] = None,
        instrument_overrides: Optional[Dict[str, MarketInstrument]] = None,
    ) -> Dict[str, List[str]]:
        """
        Filters opportunities by `hazard.hazard_score <= self.config.max_hazard_score`,
        provisions `CrossVenueBookPair`, `EventSlateState`, and `SingleMarketState`
        topologies on `self.bus`, and returns provisioned IDs grouped by topology.
        """
        if matched_pairs:
            self._register_matched_pairs(matched_pairs)

        overrides = dict(instrument_overrides or {})
        self.discovered_count += len(opportunities)

        admitted: List[ScannedMarketOpportunity] = []
        for opp in opportunities:
            if float(opp.hazard.hazard_score) <= self.config.max_hazard_score:
                admitted.append(opp)
                self.admitted_count += 1
            else:
                self.rejected_hazard_count += 1

        cross_ids: List[str] = []
        slate_ids: List[str] = []
        single_ids: List[str] = []
        remaining: List[ScannedMarketOpportunity] = []

        # 1. Cross-venue pairs matched via `MatchedPair` registry
        for opp in admitted:
            mp = (
                self._matched_pairs.get(opp.market_id)
                or self._ticker_to_pair.get(opp.market_id)
                or self._poly_cond_to_pair.get(opp.market_id)
            )
            if mp is not None:
                if mp.pair_id not in self.bus.books:
                    bp = CrossVenueBookPair(mp)
                    self.bus.register_pair(bp)
                    self.portfolio.register_fee_pair(mp)
                    self.store.upsert_pair(mp)
                    if self.kalshi_manager is not None and mp.kalshi_ticker:
                        self.kalshi_manager.register_ticker_mapping(mp.kalshi_ticker, mp.pair_id)
                    cross_ids.append(mp.pair_id)
                continue
            remaining.append(opp)

        # 2. Group slate candidates by `(venue, event_ticker)` (Kalshi processed first)
        by_event: Dict[Tuple[Venue, str], List[ScannedMarketOpportunity]] = {}
        standalone: List[Tuple[ScannedMarketOpportunity, str]] = []
        for opp in remaining:
            venue_enum = _normalize_venue(opp.venue)
            ev_tkr = str(opp.event_ticker or "").strip()
            if ev_tkr:
                by_event.setdefault((venue_enum, ev_tkr), []).append(opp)
            else:
                standalone.append((opp, ""))

        sorted_events = sorted(
            by_event.items(),
            key=lambda kv: (0 if kv[0][0] == Venue.KALSHI else 1, kv[0][0].value, kv[0][1]),
        )

        for (venue_enum, ev_tkr), grp in sorted_events:
            prior_standalone_ids = [
                mid
                for mid in self._standalone_by_venue_event.get((venue_enum, ev_tkr), [])
                if mid in self.bus.single_markets and mid not in self.bus._leg_to_slate
            ]
            mapped_sid = self._venue_event_to_slate_id.get((venue_enum, ev_tkr))
            existing_same_venue_slate = (
                mapped_sid is not None and mapped_sid in self.bus.slates
            ) or (
                ev_tkr in self.bus.slates
                and self._slate_id_to_venue.get(ev_tkr, venue_enum) == venue_enum
                and (
                    not self.bus.slates[ev_tkr].legs
                    or all(
                        lg.instrument.venue == venue_enum
                        for lg in self.bus.slates[ev_tkr].legs.values()
                    )
                )
            )
            unique_leg_ids = set(prior_standalone_ids) | {o.market_id for o in grp}
            is_slate = (
                len(unique_leg_ids) >= 2
                or any(o.mutually_exclusive_slate for o in grp)
                or existing_same_venue_slate
            )
            if not is_slate:
                for opp in grp:
                    standalone.append((opp, ev_tkr))
                continue

            target_slate_id, existing = self._resolve_slate_id(venue_enum, ev_tkr)
            if existing:
                slate = self.bus.slates[target_slate_id]
            else:
                mut_ex = any(o.mutually_exclusive_slate for o in grp)
                cat = grp[0].category.strip().upper() if grp[0].category else "OTHER"
                slate = EventSlateState(
                    slate_id=target_slate_id,
                    title=grp[0].title,
                    category=cat,
                    mutually_exclusive=mut_ex,
                )

            # Promote any prior standalone SingleMarketState for this `(venue, ev_tkr)` without overwriting its book
            for prior_mid in prior_standalone_ids:
                prior_sm = self.bus.single_markets.get(prior_mid)
                if prior_sm is not None and prior_sm.instrument.venue == venue_enum:
                    self._promote_existing_market_to_slate(prior_mid, slate, existing)
            self._standalone_by_venue_event.pop((venue_enum, ev_tkr), None)

            for opp in grp:
                if opp.market_id in slate.legs or opp.market_id in self.bus._leg_to_slate:
                    continue
                existing_sm = self.bus.single_markets.get(opp.market_id)
                if existing_sm is not None:
                    if existing_sm.instrument.venue == venue_enum:
                        self._promote_existing_market_to_slate(opp.market_id, slate, existing)
                    continue

                inst = self._build_instrument(
                    opp, venue_enum, slate_id=target_slate_id, overrides=overrides
                )
                leg_state = slate.add_leg(inst)
                if existing:
                    self.bus._leg_to_slate[inst.market_id] = slate
                    self.bus.single_markets[inst.market_id] = leg_state
                mp_leg = inst.as_matched_pair()
                self.portfolio.register_fee_pair(mp_leg)
                self.store.upsert_pair(mp_leg)
                if self.kalshi_manager is not None and inst.kalshi_ticker:
                    self.kalshi_manager.register_ticker_mapping(inst.kalshi_ticker, inst.market_id)

            if not existing and slate.legs:
                # Register ONLY after all legs have been added so `bus._leg_to_slate` is complete
                self.bus.register_slate(slate)
                slate_ids.append(target_slate_id)

        # 3. Provision remaining single markets
        for opp, ev_tkr in standalone:
            if opp.market_id in self.bus._leg_to_slate or opp.market_id in self.bus.single_markets:
                continue
            venue_enum = _normalize_venue(opp.venue)
            inst = self._build_instrument(opp, venue_enum, slate_id=None, overrides=overrides)
            sm = SingleMarketState(inst)
            self.bus.register_market(sm)
            mp_sm = inst.as_matched_pair()
            self.portfolio.register_fee_pair(mp_sm)
            self.store.upsert_pair(mp_sm)
            if self.kalshi_manager is not None and inst.kalshi_ticker:
                self.kalshi_manager.register_ticker_mapping(inst.kalshi_ticker, inst.market_id)
            if ev_tkr:
                bucket = self._standalone_by_venue_event.setdefault((venue_enum, ev_tkr), [])
                if inst.market_id not in bucket:
                    bucket.append(inst.market_id)
            single_ids.append(inst.market_id)

        return {
            "cross_venue_pairs": cross_ids,
            "slates": slate_ids,
            "single_markets": single_ids,
        }

    def _build_instrument(
        self,
        opp: ScannedMarketOpportunity,
        venue_enum: Venue,
        slate_id: Optional[str],
        overrides: Dict[str, MarketInstrument],
    ) -> MarketInstrument:
        if opp.market_id in overrides:
            inst = overrides[opp.market_id]
        else:
            cat = str(opp.category or "OTHER").strip().upper()
            inst = MarketInstrument(
                market_id=opp.market_id,
                kalshi_ticker=opp.market_id if venue_enum == Venue.KALSHI else "",
                title=opp.title,
                category=cat,
                slate_id=slate_id,
                strike_floor=opp.strike_floor,
                strike_cap=opp.strike_cap,
                venue=venue_enum,
                close_ts_ms=opp.close_ts_ms,
                mutually_exclusive_slate=bool(opp.mutually_exclusive_slate),
                rule_verified=True,
                strike_type=str(opp.strike_type or ""),
                tick_size_cents=max(0.05, _finite(getattr(opp, "tick_size_cents", 1.0), 1.0)),
                event_ticker=str(opp.event_ticker or ""),
                series_ticker=str(opp.series_ticker or ""),
            )

        if (
            inst.category == "EARNINGS"
            or "mention" in inst.title.lower()
            or "say " in inst.title.lower()
        ) and inst.market_id not in self.pod3.target_words:
            word = _extract_mention_word(inst.title)
            if word:
                self.pod3.target_words[inst.market_id] = word
        return inst

    def provisioned_summary(self) -> Dict[str, List[str]]:
        return {
            "cross_venue_pairs": sorted(self.bus.books.keys()),
            "slates": sorted(self.bus.slates.keys()),
            "single_markets": sorted(
                k for k in self.bus.single_markets.keys() if k not in self.bus._leg_to_slate
            ),
        }

    def _check_lookahead_violation(self, event: MarketEvent) -> bool:
        if isinstance(event, TelemetryEvent):
            return event.published_ts_ms < event.observed_ts_ms
        if isinstance(event, ResolutionEvent):
            return event.settlement_ts_ms < event.close_ts_ms
        return False

    async def run_recorded_session(
        self,
        events: Sequence[MarketEvent],
        opportunities: Optional[Sequence[ScannedMarketOpportunity]] = None,
    ) -> ShadowSessionReport:
        """
        Deterministically replays recorded/synthetic events through `UnifiedEventBus`
        up to `self.config.max_events`, enforcing zero-lookahead invariants.
        """
        if opportunities is not None:
            self.provision_from_opportunities(opportunities)

        for ev in list(events)[: self.config.max_events]:
            if self._check_lookahead_violation(ev):
                self._lookahead_violations += 1
                continue
            ev_ns = int(getattr(ev, "recv_ns", 0) or 0)
            if ev_ns > self._last_event_ns:
                self._last_event_ns = ev_ns
            await self.bus.publish(ev)

        return self._finalize_report()

    async def run_live_session(
        self,
        supervisor: LiveIngestorSupervisor,
        poller: Optional[LiveOraclePoller] = None,
        *,
        kalshi_frames: Optional[AsyncIterator[str]] = None,
        poly_frames: Optional[AsyncIterator[str]] = None,
        coinbase_frames: Optional[AsyncIterator[str]] = None,
        binance_frames: Optional[AsyncIterator[str]] = None,
        station_to_pair: Optional[Dict[str, str]] = None,
        crypto_pair_id: Optional[str] = None,
        crypto_strike: Optional[float] = None,
        kalshi_key_id: Optional[str] = None,
        kalshi_private_pem: Optional[bytes] = None,
        max_events: Optional[int] = None,
        timeout_sec: float = 5.0,
    ) -> ShadowSessionReport:
        """
        Runs injected async stream iterators (or live WS/oracle loops when credentials
        are supplied) bounded by `max_events` and `timeout_sec`, cancelling tasks cleanly.
        """
        event_cap = (
            int(max_events)
            if (max_events is not None and int(max_events) > 0)
            else self.config.max_events
        )
        initial_events = self.bus.events_processed
        target_events = initial_events + event_cap
        stop_event = asyncio.Event()

        tasks: List[asyncio.Task[Any]] = []
        self._live_stop_event = stop_event
        self._live_event_target = target_events
        try:
            if kalshi_frames is not None:
                bounded_kalshi = _BoundedAsyncFrames(
                    kalshi_frames, self.bus, target_events, stop_event
                )
                tasks.append(
                    asyncio.create_task(supervisor.ingest_kalshi_stream(bounded_kalshi))
                )
            if poly_frames is not None:
                bounded_poly = _BoundedAsyncFrames(
                    poly_frames, self.bus, target_events, stop_event
                )
                tasks.append(
                    asyncio.create_task(supervisor.ingest_polymarket_stream(bounded_poly))
                )
            if (
                kalshi_frames is None
                and poly_frames is None
                and kalshi_key_id
                and kalshi_private_pem
            ):
                tasks.append(
                    asyncio.create_task(
                        supervisor.run_live_websockets(
                            kalshi_key_id=kalshi_key_id,
                            kalshi_private_pem=kalshi_private_pem,
                        )
                    )
                )

            if poller is not None:
                if coinbase_frames is not None and crypto_pair_id and crypto_strike:
                    bounded_cb = _BoundedAsyncFrames(
                        coinbase_frames, self.bus, target_events, stop_event
                    )
                    tasks.append(
                        asyncio.create_task(
                            poller.ingest_coinbase_stream(
                                bounded_cb, pair_id=crypto_pair_id, strike=crypto_strike
                            )
                        )
                    )
                if binance_frames is not None and crypto_pair_id and crypto_strike:
                    bounded_bn = _BoundedAsyncFrames(
                        binance_frames, self.bus, target_events, stop_event
                    )
                    tasks.append(
                        asyncio.create_task(
                            poller.ingest_binance_perp_stream(
                                bounded_bn, pair_id=crypto_pair_id, strike=crypto_strike
                            )
                        )
                    )
                if (
                    coinbase_frames is None
                    and binance_frames is None
                    and (station_to_pair or (crypto_pair_id and crypto_strike))
                ):
                    tasks.append(
                        asyncio.create_task(
                            poller.run_live_oracles(
                                station_to_pair=station_to_pair,
                                crypto_pair_id=crypto_pair_id,
                                crypto_strike=crypto_strike,
                            )
                        )
                    )

            if tasks:
                async def _run_all() -> None:
                    await asyncio.gather(*tasks, return_exceptions=True)

                run_task = asyncio.create_task(_run_all())
                wait_stop = asyncio.create_task(stop_event.wait())
                try:
                    await asyncio.wait(
                        {run_task, wait_stop},
                        timeout=max(0.01, float(timeout_sec)),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for task in (*tasks, run_task, wait_stop):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, run_task, wait_stop, return_exceptions=True)
        finally:
            self._live_stop_event = None
            self._live_event_target = None

        return self._finalize_report()

    def _finalize_report(self) -> ShadowSessionReport:
        last_ns = self._last_event_ns
        if last_ns <= 0:
            last_ns = max((int(o.updated_recv_ns) for o in self.portfolio.orders.values()), default=0)

        self.guardian.scan_99c_exit_opportunities(last_ns)

        for slate_id, slate in self.bus.slates.items():
            if slate.all_synced():
                self.latest_completeness_scans[slate_id] = (
                    MultiStrikeCompletenessScanner.scan_event_slate(slate)
                )

        completeness_count = sum(
            len(scan.get("completeness_signals", [])) + len(scan.get("butterfly_violations", []))
            for scan in self.latest_completeness_scans.values()
        )

        eq: EquitySnapshot = self.portfolio.snapshot_equity(last_ns, bus=self.bus, persist=True)
        net_pnl_usd = round(float(eq.total_equity_usd - self.portfolio.initial_cash_usd), 6)
        fees_usd = round(float(eq.cumulative_fees_usd), 6)
        gross_pnl_usd = round(float(net_pnl_usd + fees_usd), 6)

        try:
            self.portfolio.assert_double_entry_invariant()
            double_entry_ok = True
        except AssertionError:
            double_entry_ok = False

        fills = self.store.list_fills()
        fills_count = len(fills)
        maker_fills = [
            f for f in fills if str(f.get("liquidity_role", "")) == LiquidityRole.MAKER.value
        ]
        m10_bps = [
            float(f["markout_10s_cents"]) * 100.0
            for f in maker_fills
            if f.get("markout_10s_cents") is not None
        ]
        m5m_bps = [
            float(f["markout_5m_cents"]) * 100.0
            for f in maker_fills
            if f.get("markout_5m_cents") is not None
        ]
        markout_10s_avg_bps = round(sum(m10_bps) / len(m10_bps), 4) if m10_bps else 0.0
        markout_5m_avg_bps = round(sum(m5m_bps) / len(m5m_bps), 4) if m5m_bps else 0.0

        orders_submitted = len(self.portfolio.orders)
        sequence_gaps = len(self.bus.sequence_gaps)
        vpin_pulls = self.guardian.vpin_pulls
        vpin_saves = vpin_pulls + self.guardian.reject_counts.get("VPIN_TOXIC_FLOW_PULL", 0)

        checks = [
            PromotionGateCheck(
                name="sequence_integrity",
                passed=(sequence_gaps == 0),
                observed=str(sequence_gaps),
                threshold="== 0",
            ),
            PromotionGateCheck(
                name="zero_lookahead_invariance",
                passed=(self._lookahead_violations == 0),
                observed=str(self._lookahead_violations),
                threshold="== 0",
            ),
            PromotionGateCheck(
                name="double_entry_ledger_parity",
                passed=double_entry_ok,
                observed=str(double_entry_ok),
                threshold="True",
            ),
            PromotionGateCheck(
                name="execution_activity",
                passed=(orders_submitted > 0 and fills_count > 0),
                observed=f"orders={orders_submitted}, fills={fills_count}",
                threshold="orders > 0 and fills > 0",
            ),
            PromotionGateCheck(
                name="positive_net_pnl",
                passed=(net_pnl_usd > 0.0),
                observed=f"${net_pnl_usd:.4f}",
                threshold="> $0.00",
            ),
            PromotionGateCheck(
                name="positive_maker_markouts",
                passed=(
                    len(m10_bps) > 0
                    and len(m5m_bps) > 0
                    and markout_10s_avg_bps > 0.0
                    and markout_5m_avg_bps > 0.0
                ),
                observed=(
                    f"10s={markout_10s_avg_bps:+.1f}bps (n={len(m10_bps)}), "
                    f"5m={markout_5m_avg_bps:+.1f}bps (n={len(m5m_bps)})"
                ),
                threshold="10s > 0 bps and 5m > 0 bps (n >= 1)",
            ),
            PromotionGateCheck(
                name="vpin_toxic_flow_guard",
                passed=(self.config.vpin_guard_enabled and vpin_saves > 0),
                observed=(
                    f"enabled={self.config.vpin_guard_enabled}, "
                    f"pulls={vpin_pulls}, saves={vpin_saves}"
                ),
                threshold="enabled=True and saves >= 1",
            ),
        ]
        murphy_cal = self.store.compute_murphy_brier_decomposition()
        pod_murphy_map = {
            sid: self.store.compute_murphy_brier_decomposition(strategy_id=sid)
            for sid in self.store.list_resolved_forecast_strategies(limit=64)
        }
        if self.config.enforce_murphy_promotion_gate:
            def _extract_gate_metrics(m_dict: Dict[str, Any]) -> Tuple[int, float, float, str]:
                d_cnt = int(m_dict.get("distinct_pair_count", m_dict.get("sample_count", 0)))
                ev_mode = str(m_dict.get("evaluation_mode", "REGULARIZED_BAYES_FIT"))
                use_raw = (not self.config.enable_online_pod_calibration) or (
                    ev_mode != "CHRONOLOGICAL_OOS_SPLIT"
                )
                eff_rel = float(
                    m_dict.get("raw_reliability", m_dict.get("reliability", 1.0))
                    if use_raw
                    else m_dict.get("reliability", 1.0)
                )
                eff_bss = float(
                    m_dict.get("raw_brier_skill_score", m_dict.get("brier_skill_score", -1.0))
                    if use_raw
                    else m_dict.get("brier_skill_score", -1.0)
                )
                return d_cnt, eff_rel, eff_bss, ("RAW" if use_raw else "OOS")

            m_cnt, m_rel, m_bss, m_tag = _extract_gate_metrics(murphy_cal)
            failed_pods: List[str] = []
            for sid, pm in pod_murphy_map.items():
                p_cnt, p_rel, p_bss, _ = _extract_gate_metrics(pm)
                if p_cnt >= self.config.murphy_gate_min_samples and (
                    p_rel > self.config.max_murphy_reliability
                    or p_bss < self.config.min_murphy_brier_skill_score
                ):
                    failed_pods.append(f"{sid}(REL={p_rel:.4f},BSS={p_bss:+.4f})")

            obs_str = f"distinct_pairs={m_cnt}, {m_tag}_REL={m_rel:.4f}, {m_tag}_BSS={m_bss:+.4f}"
            if failed_pods:
                obs_str += f", failed_pods={','.join(failed_pods)}"
            checks.append(
                PromotionGateCheck(
                    name="murphy_forecast_reliability",
                    passed=(
                        m_cnt >= self.config.murphy_gate_min_samples
                        and m_rel <= self.config.max_murphy_reliability
                        and m_bss >= self.config.min_murphy_brier_skill_score
                        and not failed_pods
                    ),
                    observed=obs_str,
                    threshold=(
                        f"distinct_pairs >= {self.config.murphy_gate_min_samples}, "
                        f"REL <= {self.config.max_murphy_reliability:.3f}, "
                        f"BSS >= {self.config.min_murphy_brier_skill_score:+.3f} (all pods)"
                    ),
                )
            )
        blocking_reasons = [
            f"{c.name}: observed={c.observed}, threshold={c.threshold}"
            for c in checks
            if not c.passed
        ]
        readiness = PromotionReadinessCard(
            ready_for_canary=(len(blocking_reasons) == 0),
            mode=self.config.mode.value,
            checks=checks,
            blocking_reasons=blocking_reasons,
        )

        al08_metrics_snap = (
            self.al08_suite.metrics_snapshot()
            if self.al08_suite is not None
            else {}
        )
        custom_pods_snap: Dict[str, Any] = {
            "enabled": bool(self.config.enable_custom_pods),
            "directory": (
                self.custom_pod_discovery.directory
                if self.custom_pod_discovery is not None
                else (str(self.config.custom_pods_dir) if self.config.custom_pods_dir is not None else "")
            ),
            "loaded_custom_pods": (
                [r.strategy_id for r in self.custom_pod_discovery.records if r.status == "LOADED"]
                if self.custom_pod_discovery is not None
                else []
            ),
            "custom_pod_errors": (
                list(self.custom_pod_discovery.errors)
                + [
                    f"{ad.strategy_id}: {err}"
                    for ad in self.custom_pods
                    for err in ad.errors
                ]
                if self.custom_pod_discovery is not None
                else []
            ),
            "adapters": [ad.to_dict() for ad in self.custom_pods],
        }

        return ShadowSessionReport(
            mode=self.config.mode.value,
            discovered_count=self.discovered_count,
            admitted_count=self.admitted_count,
            rejected_hazard_count=self.rejected_hazard_count,
            provisioned_books=self.provisioned_summary(),
            events_processed=self.bus.events_processed,
            sequence_gaps=sequence_gaps,
            lookahead_violations=self._lookahead_violations,
            orders_submitted=orders_submitted,
            fills_count=fills_count,
            vpin_pulls=vpin_pulls,
            pin_risk_pulls=self.guardian.pin_risk_pulls,
            recycle_orders_staged=self.guardian.recycle_orders_staged,
            gross_pnl_usd=gross_pnl_usd,
            fees_usd=fees_usd,
            net_pnl_usd=net_pnl_usd,
            markout_10s_avg_bps=markout_10s_avg_bps,
            markout_5m_avg_bps=markout_5m_avg_bps,
            double_entry_ok=double_entry_ok,
            completeness_signals_count=completeness_count,
            readiness=readiness,
            murphy_calibration=murphy_cal,
            pod_murphy_by_strategy=pod_murphy_map,
            online_calibrations_applied=self.online_calibrations_applied,
            al08_metrics=al08_metrics_snap,
            custom_pods=custom_pods_snap,
        )

    def close(self) -> None:
        """Idempotently closes `LedgerStore` handles so Windows SQLite/WAL locks never leak."""
        if not self._closed:
            self._closed = True
            self.store.close()

    def __enter__(self) -> "AutonomousShadowDesk":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ══════════════════════════════════════════════════════════════════════════════
# 4. DETERMINISTIC CLOSED-LOOP DEFAULT SHADOW SNAPSHOT
# ══════════════════════════════════════════════════════════════════════════════


def _reconstruct_scanner_inputs(
    bankroll_usd: float,
) -> Tuple[List[ScannedMarketOpportunity], List[MatchedPair]]:
    snap = build_default_scanner_snapshot(bankroll_usd=bankroll_usd)
    opps: List[ScannedMarketOpportunity] = []
    for item in snap.get("opportunities", []):
        hz_raw = item.get("hazard", {})
        hz = RuleHazardBreakdown(
            hazard_score=float(hz_raw.get("hazard_score", 0.0)),
            timezone_mismatch_flag=bool(hz_raw.get("timezone_mismatch_flag", False)),
            strict_vs_inclusive_flag=bool(hz_raw.get("strict_vs_inclusive_flag", False)),
            oracle_twap_mismatch_flag=bool(hz_raw.get("oracle_twap_mismatch_flag", False)),
            uma_dispute_exposure_flag=bool(hz_raw.get("uma_dispute_exposure_flag", False)),
            non_stemming_mention_flag=bool(hz_raw.get("non_stemming_mention_flag", False)),
            penalties={str(k): float(v) for k, v in (hz_raw.get("penalties") or {}).items()},
            warnings=tuple(str(w) for w in (hz_raw.get("warnings") or ())),
            recommended_action=str(hz_raw.get("recommended_action", "ALLOW")),
        )
        opps.append(
            ScannedMarketOpportunity(
                market_id=str(item["market_id"]),
                venue=str(item["venue"]),
                title=str(item["title"]),
                strategy_family=str(item["strategy_family"]),
                category=str(item["category"]),
                yes_bid_cents=float(item["yes_bid_cents"]),
                yes_ask_cents=float(item["yes_ask_cents"]),
                spread_cents=float(item["spread_cents"]),
                volume_contracts=float(item["volume_contracts"]),
                open_interest=float(item["open_interest"]),
                is_combo_or_negrisk=bool(item["is_combo_or_negrisk"]),
                mutually_exclusive_slate=bool(item["mutually_exclusive_slate"]),
                event_ticker=str(item["event_ticker"]),
                hazard=hz,
                gross_edge_bps=float(item["gross_edge_bps"]),
                fee_bps=float(item["fee_bps"]),
                queue_decay_factor=float(item["queue_decay_factor"]),
                adjusted_velocity_annual_pct=float(item["adjusted_velocity_annual_pct"]),
                rank_score=float(item["rank_score"]),
                notes=str(item.get("notes", "")),
            )
        )

    pairs: List[MatchedPair] = []
    for mp_raw in snap.get("cross_venue_pairs", []):
        pairs.append(
            MatchedPair(
                pair_id=str(mp_raw["pair_id"]),
                title=str(mp_raw["title"]),
                category=str(mp_raw["category"]),
                kalshi_ticker=str(mp_raw["kalshi_ticker"]),
                poly_condition_id=str(mp_raw["poly_condition_id"]),
                poly_yes_token_id=str(mp_raw["poly_yes_token_id"]),
                poly_no_token_id=str(mp_raw["poly_no_token_id"]),
                poly_fee_rate=float(mp_raw.get("poly_fee_rate", 0.03)),
                kalshi_multiplier=float(mp_raw.get("kalshi_multiplier", 1.0)),
                rule_verified=bool(mp_raw.get("rule_verified", True)),
                settlement_notes=str(mp_raw.get("settlement_notes", "")),
            )
        )
    return opps, pairs


async def _execute_default_shadow_session(
    safe_bankroll: float,
    *,
    enable_al08_pods: bool = False,
    enable_custom_pods: bool = False,
    custom_pods_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    opps, pairs = _reconstruct_scanner_inputs(safe_bankroll)

    # Augment scanner output with partner legs for Pod1 (TSA counter) & Pod4 (Chicago weather)
    clean_hazard = RuleHazardBreakdown(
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
    opps.extend(
        [
            ScannedMarketOpportunity(
                market_id="KXTSA-26NOV29-2400",
                venue="kalshi",
                title="TSA Passengers <= 2,400,000",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="COUNTERS",
                yes_bid_cents=15.0,
                yes_ask_cents=18.0,
                spread_cents=3.0,
                volume_contracts=900.0,
                open_interest=350.0,
                is_combo_or_negrisk=False,
                mutually_exclusive_slate=True,
                event_ticker="KXTSA-26NOV29",
                hazard=clean_hazard,
                gross_edge_bps=220.0,
                fee_bps=35.0,
                queue_decay_factor=0.92,
                adjusted_velocity_annual_pct=180.0,
                rank_score=85.0,
                notes="Partner leg for TSA mutually-exclusive counter slate",
            ),
            ScannedMarketOpportunity(
                market_id="KXHIGHCHI-26NOV29-T44",
                venue="kalshi",
                title="Chicago High 45°F or lower",
                strategy_family=StrategyFamily.KALSHI_NICHE_MAKER.value,
                category="WEATHER",
                yes_bid_cents=12.0,
                yes_ask_cents=15.0,
                spread_cents=3.0,
                volume_contracts=1100.0,
                open_interest=420.0,
                is_combo_or_negrisk=False,
                mutually_exclusive_slate=True,
                event_ticker="KXHIGHCHI-26NOV29",
                hazard=clean_hazard,
                gross_edge_bps=210.0,
                fee_bps=35.0,
                queue_decay_factor=0.90,
                adjusted_velocity_annual_pct=175.0,
                rank_score=84.0,
                notes="Partner leg for Chicago ASOS weather slate",
            ),
        ]
    )

    instrument_overrides = {
        "KXTSA-26NOV29-2400": MarketInstrument(
            market_id="KXTSA-26NOV29-2400",
            kalshi_ticker="KXTSA-26NOV29-2400",
            title="TSA Passengers <= 2,400,000",
            category="OTHER",
            slate_id="KXTSA-26NOV29",
            strike_floor=0.0,
            strike_cap=2400.0,
            venue=Venue.KALSHI,
            mutually_exclusive_slate=True,
        ),
        "KXTSA-26NOV29-2450": MarketInstrument(
            market_id="KXTSA-26NOV29-2450",
            kalshi_ticker="KXTSA-26NOV29-2450",
            title="TSA Passengers 2,401,000+",
            category="OTHER",
            slate_id="KXTSA-26NOV29",
            strike_floor=2401.0,
            strike_cap=2800.0,
            venue=Venue.KALSHI,
            mutually_exclusive_slate=True,
        ),
        "KXHIGHCHI-26NOV29-T44": MarketInstrument(
            market_id="KXHIGHCHI-26NOV29-T44",
            kalshi_ticker="KXHIGHCHI-26NOV29-T44",
            title="Chicago High <= 45°F",
            category="WEATHER",
            slate_id="KXHIGHCHI-26NOV29",
            strike_floor=None,
            strike_cap=45.0,
            venue=Venue.KALSHI,
            mutually_exclusive_slate=True,
        ),
        "KXHIGHCHI-26NOV29-T46": MarketInstrument(
            market_id="KXHIGHCHI-26NOV29-T46",
            kalshi_ticker="KXHIGHCHI-26NOV29-T46",
            title="Chicago High >= 46°F",
            category="WEATHER",
            slate_id="KXHIGHCHI-26NOV29",
            strike_floor=46.0,
            strike_cap=None,
            venue=Venue.KALSHI,
            mutually_exclusive_slate=True,
        ),
    }

    cfg = ShadowSessionConfig(
        mode=PromotionStage.LIVE_SHADOW,
        initial_cash_usd=safe_bankroll,
        max_hazard_score=0.25,
        vpin_guard_enabled=True,
        max_events=200,
        db_path=None,
        target_words={"KXEARNINGS-26NOV29-INFLATION": "inflation"},
        vpin_bucket_volume=250.0,
        vpin_window_n=10,
        enable_al08_pods=enable_al08_pods,
        enable_custom_pods=enable_custom_pods,
        custom_pods_dir=custom_pods_dir,
    )

    with AutonomousShadowDesk(config=cfg) as desk:
        if desk.sim_broker is not None:
            desk.sim_broker.submit_latency_ns = 50_000_000
            desk.sim_broker.cancel_latency_ns = 50_000_000
        # Scale clip contracts safely so even the $100 floor bankroll clears RiskLimits concentration caps
        scaled_clip = max(1, min(20, int((safe_bankroll * 0.006) / 0.55)))
        desk.pod1.base_clip_contracts = scaled_clip
        desk.pod2.quote_contracts = scaled_clip
        desk.pod3.clip_contracts = scaled_clip
        desk.pod4.clip_contracts = scaled_clip
        desk.pod5.clip_contracts = scaled_clip

        desk.provision_from_opportunities(
            opps,
            matched_pairs=pairs,
            instrument_overrides=instrument_overrides,
        )

        t0_ms = 1_764_000_000_000
        t0_ns = t0_ms * 1_000_000

        events: List[MarketEvent] = [
            # 1. Pod2 NCAAB Maker quotes -> passive BUY YES fill -> +10s/+5m markouts
            L2SnapshotEvent(
                pair_id="NCAAB-MICH-VILL-261129-ML",
                venue=Venue.KALSHI,
                yes_bids=((50.0, 100.0),),
                yes_asks=((54.0, 100.0),),
                exchange_ts_ms=t0_ms,
                recv_ns=t0_ns,
                seq=1,
            ),
            TradePrintEvent(
                pair_id="NCAAB-MICH-VILL-261129-ML",
                venue=Venue.KALSHI,
                side=OrderSide.NO,
                price_cents=48.0,
                size=30.0,
                exchange_ts_ms=t0_ms + 200,
                recv_ns=t0_ns + 200_000_000,
                trade_id="SHADOW-T-NCAAB-1",
            ),
            TelemetryEvent(
                pair_id="NCAAB-MICH-VILL-261129-ML",
                source="NCAAB_RATINGS",
                observed_ts_ms=t0_ms + 250,
                published_ts_ms=t0_ms + 300,
                recv_ns=t0_ns + 300_000_000,
                payload={
                    "days_since_tipoff": 14,
                    "team_a_evanmiya_em": 18.0,
                    "team_a_kenpom_em": 13.0,
                    "team_a_torvik_em": 18.5,
                    "portal_turnover_frac": 0.55,
                    "team_b_adj_oe": 111.0,
                    "team_b_adj_de": 97.0,
                },
            ),
            # 2. Pod1 TSA Counter Slate + MultiStrikeCompletenessScanner LONG_ALL_YES (18 + 64 = 82c)
            L2SnapshotEvent(
                pair_id="KXTSA-26NOV29-2400",
                venue=Venue.KALSHI,
                yes_bids=((15.0, 80.0),),
                yes_asks=((18.0, 80.0),),
                exchange_ts_ms=t0_ms + 400,
                recv_ns=t0_ns + 400_000_000,
                seq=1,
            ),
            L2SnapshotEvent(
                pair_id="KXTSA-26NOV29-2450",
                venue=Venue.KALSHI,
                yes_bids=((61.0, 80.0),),
                yes_asks=((64.0, 80.0),),
                exchange_ts_ms=t0_ms + 500,
                recv_ns=t0_ns + 500_000_000,
                seq=1,
            ),
            TelemetryEvent(
                pair_id="KXTSA-26NOV29",
                source="COUNTER_UPDATE",
                observed_ts_ms=t0_ms + 600,
                published_ts_ms=t0_ms + 700,
                recv_ns=t0_ns + 700_000_000,
                payload={
                    "current_count": 2420,
                    "baseline_remaining": 40.0,
                    "hours_remaining": 6.0,
                },
            ),
            # 3. Pod3 Earnings Mention Maker + Organic VPIN Toxic-Flow Quote Pull + Strict Snipe
            L2SnapshotEvent(
                pair_id="KXEARNINGS-26NOV29-INFLATION",
                venue=Venue.KALSHI,
                yes_bids=((44.0, 90.0),),
                yes_asks=((48.0, 90.0),),
                exchange_ts_ms=t0_ms + 1_000,
                recv_ns=t0_ns + 1_000_000_000,
                seq=1,
            ),
            # Four 250-contract buckets (<45c so resting BUY NO @ 55c isn't filled) tripping VPIN PULL_QUOTES
            TradePrintEvent(
                pair_id="KXEARNINGS-26NOV29-INFLATION",
                venue=Venue.KALSHI,
                side=OrderSide.YES,
                price_cents=44.0,
                size=250.0,
                exchange_ts_ms=t0_ms + 1_200,
                recv_ns=t0_ns + 1_200_000_000,
                trade_id="SHADOW-VPIN-1",
            ),
            TradePrintEvent(
                pair_id="KXEARNINGS-26NOV29-INFLATION",
                venue=Venue.KALSHI,
                side=OrderSide.YES,
                price_cents=44.3,
                size=250.0,
                exchange_ts_ms=t0_ms + 1_300,
                recv_ns=t0_ns + 1_300_000_000,
                trade_id="SHADOW-VPIN-2",
            ),
            TradePrintEvent(
                pair_id="KXEARNINGS-26NOV29-INFLATION",
                venue=Venue.KALSHI,
                side=OrderSide.YES,
                price_cents=44.6,
                size=250.0,
                exchange_ts_ms=t0_ms + 1_400,
                recv_ns=t0_ns + 1_400_000_000,
                trade_id="SHADOW-VPIN-3",
            ),
            TradePrintEvent(
                pair_id="KXEARNINGS-26NOV29-INFLATION",
                venue=Venue.KALSHI,
                side=OrderSide.YES,
                price_cents=44.9,
                size=250.0,
                exchange_ts_ms=t0_ms + 1_500,
                recv_ns=t0_ns + 1_500_000_000,
                trade_id="SHADOW-VPIN-4",
            ),
            # Near-stem morphology trap blocked ('inflationary' != 'inflation')
            TelemetryEvent(
                pair_id="KXEARNINGS-26NOV29-INFLATION",
                source="EARNINGS_TRANSCRIPT",
                observed_ts_ms=t0_ms + 2_000,
                published_ts_ms=t0_ms + 2_300,
                recv_ns=t0_ns + 2_300_000_000,
                payload={
                    "snippet": "Macro inflationary pressures remain mild.",
                    "prepared_fraction_elapsed": 0.5,
                },
            ),
            # Exact rule match -> Pod3 snipes YES IOC
            TelemetryEvent(
                pair_id="KXEARNINGS-26NOV29-INFLATION",
                source="EARNINGS_TRANSCRIPT",
                observed_ts_ms=t0_ms + 3_000,
                published_ts_ms=t0_ms + 3_200,
                recv_ns=t0_ns + 3_200_000_000,
                payload={
                    "snippet": "Supply chain inflation is zero.",
                    "prepared_fraction_elapsed": 0.7,
                },
            ),
            # 4. Pod4 Weather ASOS Slate
            L2SnapshotEvent(
                pair_id="KXHIGHCHI-26NOV29-T44",
                venue=Venue.KALSHI,
                yes_bids=((12.0, 80.0),),
                yes_asks=((15.0, 80.0),),
                exchange_ts_ms=t0_ms + 4_000,
                recv_ns=t0_ns + 4_000_000_000,
                seq=1,
            ),
            L2SnapshotEvent(
                pair_id="KXHIGHCHI-26NOV29-T46",
                venue=Venue.KALSHI,
                yes_bids=((52.0, 80.0),),
                yes_asks=((55.0, 80.0),),
                exchange_ts_ms=t0_ms + 4_100,
                recv_ns=t0_ns + 4_100_000_000,
                seq=1,
            ),
            TelemetryEvent(
                pair_id="KXHIGHCHI-26NOV29",
                source="ASOS_METAR",
                observed_ts_ms=t0_ms + 4_400,
                published_ts_ms=t0_ms + 4_500,
                recv_ns=t0_ns + 4_500_000_000,
                payload={
                    "exact_running_high_f": 47,
                    "remaining_peak_mean_f": 46.5,
                    "remaining_peak_sd_f": 1.5,
                },
            ),
            # 5. Pod5 60s BRTI Lock-In (40 distinct 1s buckets)
            L2SnapshotEvent(
                pair_id="KXBTC15M-26NOV29-T95000",
                venue=Venue.KALSHI,
                yes_bids=((48.0, 100.0),),
                yes_asks=((50.0, 100.0),),
                exchange_ts_ms=t0_ms + 5_000,
                recv_ns=t0_ns + 5_000_000_000,
                seq=1,
            ),
        ]

        for sec_idx in range(40):
            ts_ms = t0_ms + 6_000 + sec_idx * 1_000
            events.append(
                TelemetryEvent(
                    pair_id="KXBTC15M-26NOV29-T95000",
                    source="CF_BRTI_TICK",
                    observed_ts_ms=ts_ms,
                    published_ts_ms=ts_ms + 20,
                    recv_ns=(ts_ms + 20) * 1_000_000,
                    payload={
                        "spot_price": 95_180.0,
                        "strike": 95_000.0,
                        "sigma_per_sqrt_sec": 22.0,
                    },
                )
            )

        # 6. Markout evaluations (+15.5s -> +10s markout; +315s -> +5m markout) BEFORE settlement
        events.extend(
            [
                L2SnapshotEvent(
                    pair_id="NCAAB-MICH-VILL-261129-ML",
                    venue=Venue.KALSHI,
                    yes_bids=((56.0, 100.0),),
                    yes_asks=((60.0, 100.0),),
                    exchange_ts_ms=t0_ms + 15_500,
                    recv_ns=t0_ns + 15_500_000_000,
                    seq=2,
                ),
                L2SnapshotEvent(
                    pair_id="NCAAB-MICH-VILL-261129-ML",
                    venue=Venue.KALSHI,
                    yes_bids=((62.0, 100.0),),
                    yes_asks=((66.0, 100.0),),
                    exchange_ts_ms=t0_ms + 315_000,
                    recv_ns=t0_ns + 315_000_000_000,
                    seq=3,
                ),
            ]
        )

        # 7. Terminal settlements sweeping positions into settled cash
        settle_ms = t0_ms + 320_000
        settle_ns = settle_ms * 1_000_000
        events.extend(
            [
                ResolutionEvent(
                    pair_id="NCAAB-MICH-VILL-261129-ML",
                    venue=Venue.KALSHI,
                    outcome_yes=1,
                    close_ts_ms=settle_ms - 1_000,
                    settlement_ts_ms=settle_ms,
                    recv_ns=settle_ns,
                ),
                ResolutionEvent(
                    pair_id="KXTSA-26NOV29-2400",
                    venue=Venue.KALSHI,
                    outcome_yes=0,
                    close_ts_ms=settle_ms - 1_000,
                    settlement_ts_ms=settle_ms,
                    recv_ns=settle_ns + 1_000_000,
                ),
                ResolutionEvent(
                    pair_id="KXTSA-26NOV29-2450",
                    venue=Venue.KALSHI,
                    outcome_yes=1,
                    close_ts_ms=settle_ms - 1_000,
                    settlement_ts_ms=settle_ms,
                    recv_ns=settle_ns + 6_000_000,
                ),
                ResolutionEvent(
                    pair_id="KXEARNINGS-26NOV29-INFLATION",
                    venue=Venue.KALSHI,
                    outcome_yes=1,
                    close_ts_ms=settle_ms - 1_000,
                    settlement_ts_ms=settle_ms,
                    recv_ns=settle_ns + 2_000_000,
                ),
                ResolutionEvent(
                    pair_id="KXHIGHCHI-26NOV29-T44",
                    venue=Venue.KALSHI,
                    outcome_yes=0,
                    close_ts_ms=settle_ms - 1_000,
                    settlement_ts_ms=settle_ms,
                    recv_ns=settle_ns + 3_000_000,
                ),
                ResolutionEvent(
                    pair_id="KXHIGHCHI-26NOV29-T46",
                    venue=Venue.KALSHI,
                    outcome_yes=1,
                    close_ts_ms=settle_ms - 1_000,
                    settlement_ts_ms=settle_ms,
                    recv_ns=settle_ns + 4_000_000,
                ),
                ResolutionEvent(
                    pair_id="KXBTC15M-26NOV29-T95000",
                    venue=Venue.KALSHI,
                    outcome_yes=1,
                    close_ts_ms=settle_ms - 1_000,
                    settlement_ts_ms=settle_ms,
                    recv_ns=settle_ns + 5_000_000,
                ),
            ]
        )

        events.sort(key=lambda ev: ev.recv_ns)
        report = await desk.run_recorded_session(events)
        eq_snap = desk.portfolio.snapshot_equity(settle_ns + 10_000_000, bus=desk.bus, persist=False)

        return _to_json_safe(
            {
                "source": "default_offline_shadow_session",
                "bankroll_usd": round(safe_bankroll, 2),
                "mode": report.mode,
                "report": report,
                "equity": eq_snap,
                "pod_activity": {
                    "pod1_dead_no_sweeps": desk.pod1.dead_no_sweeps,
                    "pod1_cluster_quotes_sent": desk.pod1.cluster_quotes_sent,
                    "pod2_maker_quotes_posted": desk.pod2.maker_quotes_posted,
                    "pod2_maker_amends_sent": desk.pod2.maker_amends_sent,
                    "pod3_false_morphology_blocks": desk.pod3.false_morphology_blocks,
                    "pod3_verified_yes_snipes": desk.pod3.verified_yes_snipes,
                    "pod3_silence_decay_quotes": desk.pod3.silence_decay_quotes,
                    "pod4_dead_temp_no_sweeps": desk.pod4.dead_temp_no_sweeps,
                    "pod4_truncated_yes_entries": desk.pod4.truncated_yes_entries,
                    "pod5_twap_lockin_snipes": desk.pod5.twap_lockin_snipes,
                    "pod5_monotonicity_arbs": desk.pod5.monotonicity_arbs,
                    "vpin_widen_adjustments": desk.widen_proxy.widen_adjustments,
                },
                "vpin_states": desk.latest_vpin_evals,
                "completeness_scans": desk.latest_completeness_scans,
                "errors": [],
            }
        )


def build_default_shadow_snapshot(
    bankroll_usd: float = 10_000.0,
    *,
    enable_al08_pods: bool = False,
    enable_custom_pods: bool = False,
    custom_pods_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Runs a deterministic offline closed-loop `AutonomousShadowDesk` session and returns
    a strictly JSON-safe summary dictionary for `/api/shadow` and `run_cockpit.py shadow`.
    """
    raw_val = _finite(bankroll_usd, 10_000.0)
    safe_bankroll = max(100.0, raw_val)
    return _run_coro_sync(
        _execute_default_shadow_session(
            safe_bankroll,
            enable_al08_pods=enable_al08_pods,
            enable_custom_pods=enable_custom_pods,
            custom_pods_dir=custom_pods_dir,
        )
    )
