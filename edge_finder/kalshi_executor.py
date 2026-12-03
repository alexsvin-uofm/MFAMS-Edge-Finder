# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // KALSHI V2 EXECUTION GATEWAY & OMS         ·░▒▓ ║
# ║ ──── Demo/Prod REST v2 · Write-Token Priority Bucket · WS Reconcile ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Authenticated Kalshi Trade API v2 Execution Gateway, Priority Rate-Limit Scheduler,
Private WebSocket OMS Reconciler, and 4-Stage Canary Promotion Controller (`Step 2`).

VERIFIED LATE-2026 KALSHI TRADE API V2 SPECIFICATIONS IMPLEMENTED HERE
----------------------------------------------------------------------
1. **Endpoints (`/portfolio/events/orders`, NOT retired `/portfolio/orders` 410 Gone)**:
   - Production REST: `https://external-api.kalshi.com/trade-api/v2`
   - Sandbox Demo:    `https://external-api.demo.kalshi.co/trade-api/v2`
   - Order entry:     `POST   /trade-api/v2/portfolio/events/orders`
   - Order amend:     `POST   /trade-api/v2/portfolio/events/orders/{order_id}/amend`
     (`count` = `filled_contracts + new_remaining_contracts`; identical params suppressed
     client-side to prevent HTTP 400 `AMEND_ORDER_NO_OP`!)
   - Batch cancel:    `DELETE /trade-api/v2/portfolio/events/orders/batched`
   - Server-side `order_groups` (`15s` rolling fill brake & 1-call kill switch):
     `POST /trade-api/v2/portfolio/order_groups/create`
     `PUT  /trade-api/v2/portfolio/order_groups/{order_group_id}/trigger`

2. **Basic-Tier Rate-Limit Token Bucket (`WriteTokenBucketScheduler`)**:
   - Kalshi Basic Tier refills `100.0` Write tokens/sec (`10.0` tokens per single order/amend,
     `2.0` tokens per batch cancel item).
   - Reserves `20.0` emergency tokens exclusively for `P0_EMERGENCY_KILL` (`order_groups/trigger`
     & panic cancels), ensuring passive maker quote churn (`P3`) can NEVER starve a kill switch!

3. **Idempotent Private WS + REST Reconciliation (`KalshiOrderManager`)**:
   - Parses private WS channels `"fill"`, `"user_orders"`, and `"order_group_updates"`.
   - Deduplicates fills by `trade_id` so out-of-order WS vs. REST acks never double-book PnL.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import uuid

from .live_ingestor import (
    KALSHI_DEMO_WS_URL,
    KALSHI_PROD_WS_URL,
    sign_kalshi_request_headers,
)
from .models import (
    LiquidityRole,
    OrderAction,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    PromotionStage,
    TimeInForce,
    Venue,
    monotonic_epoch_ns,
)
from .security_guard import (
    load_and_audit_private_key,
    open_hardened_https,
    redact_mapping,
    redact_secrets,
    validate_api_identifier,
    validate_kalshi_subpath,
)
from .storage import PortfolioLedger
from .validator import PromotionValidationReport


class KalshiEnvironment(str, Enum):
    DEMO = "DEMO"
    PROD = "PROD"

    @property
    def rest_host(self) -> str:
        if self == KalshiEnvironment.PROD:
            return "https://external-api.kalshi.com"
        return "https://external-api.demo.kalshi.co"

    @property
    def ws_url(self) -> str:
        if self == KalshiEnvironment.PROD:
            return KALSHI_PROD_WS_URL
        return KALSHI_DEMO_WS_URL


class WritePriority(IntEnum):
    """Priority classes for Kalshi Basic-Tier 100-token/sec Write budget."""
    P0_EMERGENCY_KILL = 0      # order_groups/trigger & cancel-all (uses full 100-token pool)
    P1_IOC_SNIPE = 1           # Time-critical IOC / FOK taker orders (reserves 20 tokens for P0)
    P2_QUOTE_AMEND = 2         # Resting order price/size amends (reserves 25 tokens for P0/P1)
    P3_NEW_MAKER_QUOTE = 3     # New passive post_only quotes (shed when tokens < 35)


class WriteTokenBucketScheduler:
    """
    Deterministic, priority-partitioned token bucket enforcing Kalshi's Basic Tier
    (`100` Write tokens/sec, `10` tokens per write call, `2` tokens per batch cancel).
    """

    COST_SINGLE_WRITE = 10.0
    COST_BATCH_CANCEL_ITEM = 2.0

    RESERVE_FLOOR_BY_PRIORITY = {
        WritePriority.P0_EMERGENCY_KILL: 0.0,
        WritePriority.P1_IOC_SNIPE: 20.0,
        WritePriority.P2_QUOTE_AMEND: 25.0,
        WritePriority.P3_NEW_MAKER_QUOTE: 35.0,
    }

    def __init__(
        self,
        capacity_tokens: float = 100.0,
        refill_tokens_per_sec: float = 100.0,
        amend_hysteresis_cents: float = 0.75,
        initial_ns: int = 0,
    ) -> None:
        self.capacity_tokens = float(capacity_tokens)
        self.refill_tokens_per_sec = float(refill_tokens_per_sec)
        self.amend_hysteresis_cents = float(amend_hysteresis_cents)
        self.tokens = float(capacity_tokens)
        self._last_refill_ns = int(initial_ns)
        self.throttled_counts: Dict[WritePriority, int] = {p: 0 for p in WritePriority}
        self.hysteresis_suppressed_amends: int = 0

    def refill(self, now_ns: int) -> float:
        if self._last_refill_ns == 0:
            self._last_refill_ns = now_ns
            return self.tokens
        dt_sec = max(0.0, (now_ns - self._last_refill_ns) / 1_000_000_000.0)
        if dt_sec > 0.0:
            self.tokens = min(
                self.capacity_tokens, self.tokens + dt_sec * self.refill_tokens_per_sec
            )
            self._last_refill_ns = now_ns
        return self.tokens

    def try_acquire(
        self,
        priority: WritePriority,
        now_ns: int,
        cost_tokens: float = COST_SINGLE_WRITE,
    ) -> bool:
        """
        Attempts to spend `cost_tokens` at `priority` while preserving emergency headroom
        for higher-priority operations (`P0_EMERGENCY_KILL` always has access down to `0.0`).
        """
        self.refill(now_ns)
        floor = self.RESERVE_FLOOR_BY_PRIORITY[priority]
        if self.tokens - cost_tokens < floor - 1e-9:
            self.throttled_counts[priority] += 1
            return False
        self.tokens = max(0.0, self.tokens - cost_tokens)
        return True

    def should_amend_quote(
        self,
        old_price_cents: float,
        new_price_cents: float,
        old_remaining_contracts: int,
        new_remaining_contracts: int,
    ) -> bool:
        """
        Blocks Kalshi `AMEND_ORDER_NO_OP` errors AND suppresses sub-`0.75c` quote micro-jitter
        that wastes Basic-Tier Write tokens and forfeits FIFO queue priority.
        """
        dp = abs(round(new_price_cents, 2) - round(old_price_cents, 2))
        dq = abs(int(new_remaining_contracts) - int(old_remaining_contracts))
        if dp < 1e-6 and dq == 0:
            self.hysteresis_suppressed_amends += 1
            return False
        if dp > 0.0 and dp < self.amend_hysteresis_cents and dq == 0:
            self.hysteresis_suppressed_amends += 1
            return False
        return True


HttpTransport = Callable[[str, str, Dict[str, str], Optional[bytes]], Tuple[int, Dict[str, Any]]]


_ALLOWED_KALSHI_REST_HOSTS = frozenset(
    {
        "external-api.kalshi.com",
        "external-api.demo.kalshi.co",
        "demo.kalshi.co",
        "api.elections.kalshi.com",
    }
)


def _default_https_transport(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: Optional[bytes],
) -> Tuple[int, Dict[str, Any]]:
    """Hardened TLS 1.2+ zero-redirect HTTPS JSON transport returning `(status_code, parsed_json)`."""
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method.upper())
    try:
        status_code, raw_bytes = open_hardened_https(
            req,
            timeout_sec=10.0,
            max_bytes=4_194_304,
            allowed_hosts=_ALLOWED_KALSHI_REST_HOSTS,
        )
        raw = raw_bytes.decode("utf-8")
        return status_code, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        err_body = exc.read(65_536).decode("utf-8", errors="replace") if exc.fp else str(exc)
        try:
            parsed = json.loads(err_body)
        except Exception:
            parsed = {"error": redact_secrets(err_body[:512])}
        return int(exc.code), parsed
    except PermissionError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 599, {"error": redact_secrets(str(exc)[:256])}


class KalshiApiError(RuntimeError):
    """Raised when Kalshi Trade API v2 returns a non-2xx HTTP status (secrets redacted)."""

    def __init__(self, status_code: int, path: str, payload: Dict[str, Any]) -> None:
        self.status_code = status_code
        self.path = path
        safe_payload = redact_mapping(payload) if isinstance(payload, dict) else {"error": "redacted"}
        self.payload = safe_payload
        msg_preview = json.dumps(safe_payload)[:512]
        super().__init__(f"Kalshi HTTP {status_code} on {path}: {msg_preview}")


class KalshiExecutionClient:
    """
    Signed Kalshi Trade API v2 REST client supporting both `DEMO` (`demo.kalshi.co`)
    and `PROD` (`external-api.kalshi.com`) with strict anti-withdrawal scope enforcement.
    """

    API_PREFIX = "/trade-api/v2"

    def __init__(
        self,
        api_key_id: str,
        private_key_pem: Any,
        env: KalshiEnvironment = KalshiEnvironment.DEMO,
        transport: HttpTransport = _default_https_transport,
        clock_ms_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self.api_key_id = api_key_id
        self._private_key = load_and_audit_private_key(private_key_pem)
        self.env = env
        self.transport = transport
        self._clock_ms_fn = clock_ms_fn or (lambda: int(time.time() * 1000))

    def __repr__(self) -> str:
        masked_id = f"{self.api_key_id[:4]}***" if len(self.api_key_id) > 4 else "***"
        return f"<KalshiExecutionClient env={self.env.value} key_id={masked_id} key=[REDACTED]>"

    def _request(
        self,
        method: str,
        subpath: str,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        validate_kalshi_subpath(method, subpath)
        full_path = f"{self.API_PREFIX}{subpath}"
        ts_ms = self._clock_ms_fn()
        headers = sign_kalshi_request_headers(
            api_key_id=self.api_key_id,
            private_key_pem=self._private_key,
            method=method,
            path=full_path,
            timestamp_ms=ts_ms,
        )
        headers["Accept"] = "application/json"
        body_bytes: Optional[bytes] = None
        if json_body is not None:
            headers["Content-Type"] = "application/json"
            body_bytes = json.dumps(json_body).encode("utf-8")

        url = f"{self.env.rest_host}{full_path}"
        try:
            status, data = self.transport(method.upper(), url, headers, body_bytes)
        except PermissionError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise KalshiApiError(
                599, full_path, {"error": redact_secrets(str(exc)[:256])}
            ) from None
        if not (200 <= status < 300):
            raise KalshiApiError(status, full_path, data)
        return data

    # ── PORTFOLIO ORDERS (`/portfolio/events/orders`) ──

    @staticmethod
    def build_v2_order_payload(intent: OrderIntent) -> Dict[str, Any]:
        tif_map = {
            TimeInForce.GTC: "good_till_canceled",
            TimeInForce.IOC: "immediate_or_cancel",
            TimeInForce.FOK: "fill_or_kill",
        }
        px_cents = round(max(0.1, min(99.9, float(intent.limit_price_cents))), 2)
        px_dollars_str = f"{px_cents / 100.0:.4f}"
        is_whole_cent = abs(px_cents - round(px_cents)) <= 1e-6 and 1.0 <= px_cents <= 99.0
        payload: Dict[str, Any] = {
            "ticker": intent.kalshi_ticker,
            "client_order_id": intent.client_order_id,
            "action": intent.action.value.lower(),
            "side": intent.side.value.lower(),
            "type": "limit",
            "count": int(intent.contracts),
            "time_in_force": tif_map[intent.tif],
            "post_only": bool(intent.post_only),
            "cancel_order_on_pause": True,
        }
        if intent.side == OrderSide.YES:
            payload["yes_price_dollars"] = px_dollars_str
            if is_whole_cent:
                payload["yes_price"] = int(round(px_cents))
        else:
            payload["no_price_dollars"] = px_dollars_str
            if is_whole_cent:
                payload["no_price"] = int(round(px_cents))
        if intent.order_group_id:
            payload["order_group_id"] = intent.order_group_id
        return payload

    def create_order(self, intent: OrderIntent) -> Dict[str, Any]:
        return self._request("POST", "/portfolio/events/orders", self.build_v2_order_payload(intent))

    def create_orders_batched(self, intents: List[OrderIntent]) -> Dict[str, Any]:
        if len(intents) > 20:
            raise ValueError(f"Kalshi batch order limit is 20, got {len(intents)}")
        return self._request(
            "POST",
            "/portfolio/events/orders/batched",
            {"orders": [self.build_v2_order_payload(i) for i in intents]},
        )

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        safe_oid = urllib.parse.quote(validate_api_identifier(order_id, "order_id"), safe="")
        return self._request("DELETE", f"/portfolio/events/orders/{safe_oid}")

    def cancel_orders_batched(self, order_ids: List[str]) -> Dict[str, Any]:
        if len(order_ids) > 20:
            raise ValueError(f"Kalshi batch cancel limit is 20, got {len(order_ids)}")
        clean_ids = [validate_api_identifier(oid, "order_id") for oid in order_ids]
        return self._request(
            "DELETE",
            "/portfolio/events/orders/batched",
            {"ids": clean_ids},
        )

    def amend_order(
        self,
        order_id: str,
        ticker: str,
        action: OrderAction,
        side: OrderSide,
        client_order_id: str,
        updated_client_order_id: str,
        new_price_cents: float,
        new_total_count: int,
    ) -> Dict[str, Any]:
        safe_oid = urllib.parse.quote(validate_api_identifier(order_id, "order_id"), safe="")
        safe_ticker = validate_api_identifier(ticker, "ticker")
        px_cents = round(max(0.1, min(99.9, float(new_price_cents))), 2)
        px_dollars_str = f"{px_cents / 100.0:.4f}"
        is_whole_cent = abs(px_cents - round(px_cents)) <= 1e-6 and 1.0 <= px_cents <= 99.0
        body: Dict[str, Any] = {
            "ticker": safe_ticker,
            "action": action.value.lower(),
            "side": side.value.lower(),
            "client_order_id": client_order_id,
            "updated_client_order_id": updated_client_order_id,
            "count": int(new_total_count),
        }
        if side == OrderSide.YES:
            body["yes_price_dollars"] = px_dollars_str
            if is_whole_cent:
                body["yes_price"] = int(round(px_cents))
        else:
            body["no_price_dollars"] = px_dollars_str
            if is_whole_cent:
                body["no_price"] = int(round(px_cents))
        return self._request("POST", f"/portfolio/events/orders/{safe_oid}/amend", body)

    # ── SERVER-SIDE ORDER GROUPS (`15s` ROLLING BRAKE & ATOMIC KILL SWITCH) ──

    def create_order_group(self, contracts_limit_15s: int) -> str:
        resp = self._request(
            "POST",
            "/portfolio/order_groups/create",
            {
                "contracts_limit": int(contracts_limit_15s),
                "contracts_limit_fp": f"{int(contracts_limit_15s):.2f}",
            },
        )
        grp = resp.get("order_group", resp)
        return str(grp.get("order_group_id") or resp.get("order_group_id") or "")

    def trigger_order_group_kill_switch(self, order_group_id: str) -> Dict[str, Any]:
        """Atomically cancels ALL resting orders in `order_group_id` and blocks new placements."""
        safe_gid = urllib.parse.quote(validate_api_identifier(order_group_id, "order_group_id"), safe="")
        return self._request("PUT", f"/portfolio/order_groups/{safe_gid}/trigger", {})

    def reset_order_group(self, order_group_id: str) -> Dict[str, Any]:
        safe_gid = urllib.parse.quote(validate_api_identifier(order_group_id, "order_group_id"), safe="")
        return self._request("PUT", f"/portfolio/order_groups/{safe_gid}/reset", {})

    def update_order_group_limit(self, order_group_id: str, contracts_limit_15s: int) -> Dict[str, Any]:
        safe_gid = urllib.parse.quote(validate_api_identifier(order_group_id, "order_group_id"), safe="")
        return self._request(
            "PUT",
            f"/portfolio/order_groups/{safe_gid}/limit",
            {
                "contracts_limit": int(contracts_limit_15s),
                "contracts_limit_fp": f"{int(contracts_limit_15s):.2f}",
            },
        )

    # ── ACCOUNT RECONCILIATION READS ──

    def get_balance(self) -> Dict[str, Any]:
        return self._request("GET", "/portfolio/balance")

    def get_positions(self) -> Dict[str, Any]:
        return self._request("GET", "/portfolio/positions")

    def get_resting_orders(self, ticker: Optional[str] = None) -> Dict[str, Any]:
        clean_t = validate_api_identifier(ticker, "ticker") if ticker else None
        qs = "?status=resting" + (f"&ticker={urllib.parse.quote(clean_t, safe='')}" if clean_t else "")
        return self._request("GET", f"/portfolio/events/orders{qs}")

    def get_market_orderbook(self, ticker: str, depth: int = 50) -> Dict[str, Any]:
        """Fetches authoritative REST L2 snapshot `/markets/{ticker}/orderbook` for seq-gap resync."""
        safe_ticker = urllib.parse.quote(validate_api_identifier(ticker, "ticker"), safe="")
        return self._request("GET", f"/markets/{safe_ticker}/orderbook?depth={max(1, int(depth))}")


@dataclass(frozen=True)
class ReconciliationReport:
    """Comparison between local `PortfolioLedger` state and Kalshi REST `/portfolio/*`."""
    exchange_cash_usd: float
    local_available_cash_usd: float
    cash_drift_usd: float
    position_mismatches: Tuple[str, ...]
    orphan_exchange_order_ids: Tuple[str, ...]
    is_clean: bool


class PromotionStageController:
    """
    Enforces the 4-stage capital safety gate (`Step 2.4`):
      `BACKTEST` -> `LIVE_SHADOW` -> `KALSHI_DEMO` -> `MICRO_LIVE_CANARY`
    """

    STAGE_ORDER = (
        PromotionStage.BACKTEST,
        PromotionStage.LIVE_SHADOW,
        PromotionStage.KALSHI_DEMO,
        PromotionStage.MICRO_LIVE_CANARY,
    )

    def __init__(self, initial_stage: PromotionStage = PromotionStage.BACKTEST) -> None:
        self.stage = initial_stage
        self.last_validation_report: Optional[PromotionValidationReport] = None
        self.shadow_events_observed: int = 0
        self.demo_fills_reconciled: int = 0
        self.last_reconciliation: Optional[ReconciliationReport] = None

    def promote_to_shadow(self, report: PromotionValidationReport) -> PromotionStage:
        if self.stage != PromotionStage.BACKTEST:
            raise RuntimeError(f"Expected BACKTEST stage, currently in {self.stage.value}")
        if not report.passed_all_gates:
            raise ValueError(
                f"Cannot promote {report.strategy_id} to LIVE_SHADOW; failed gates: {report.rejection_reasons}"
            )
        self.last_validation_report = report
        self.stage = PromotionStage.LIVE_SHADOW
        return self.stage

    def promote_to_demo(
        self,
        shadow_events_observed: int,
        sequence_gaps_count: int,
        min_shadow_events: int = 100,
    ) -> PromotionStage:
        if self.stage != PromotionStage.LIVE_SHADOW:
            raise RuntimeError(f"Expected LIVE_SHADOW stage, currently in {self.stage.value}")
        if sequence_gaps_count > 0:
            raise ValueError(f"Cannot promote to KALSHI_DEMO with {sequence_gaps_count} sequence gaps")
        if shadow_events_observed < min_shadow_events:
            raise ValueError(
                f"Insufficient shadow soak ({shadow_events_observed} < {min_shadow_events} events)"
            )
        self.shadow_events_observed = shadow_events_observed
        self.stage = PromotionStage.KALSHI_DEMO
        return self.stage

    def promote_to_canary(
        self,
        reconciliation: ReconciliationReport,
        demo_fills_count: int,
        human_signoff_token: str,
        min_demo_fills: int = 5,
    ) -> PromotionStage:
        if self.stage != PromotionStage.KALSHI_DEMO:
            raise RuntimeError(f"Expected KALSHI_DEMO stage, currently in {self.stage.value}")
        if not reconciliation.is_clean:
            raise ValueError(
                f"Demo reconciliation drift detected: cash_drift=${reconciliation.cash_drift_usd:.2f}, "
                f"mismatches={reconciliation.position_mismatches}"
            )
        if demo_fills_count < min_demo_fills:
            raise ValueError(f"Need >= {min_demo_fills} reconciled Demo fills, got {demo_fills_count}")
        if len(human_signoff_token.strip()) < 6:
            raise ValueError("Explicit human sign-off token (>= 6 chars) required for MICRO_LIVE_CANARY")
        self.last_reconciliation = reconciliation
        self.demo_fills_reconciled = demo_fills_count
        self.stage = PromotionStage.MICRO_LIVE_CANARY
        return self.stage

    def assert_execution_permitted(self, env: KalshiEnvironment) -> None:
        if env == KalshiEnvironment.PROD and self.stage != PromotionStage.MICRO_LIVE_CANARY:
            raise RuntimeError(
                f"Kalshi PROD order routing blocked in stage {self.stage.value}; "
                f"complete promotion to MICRO_LIVE_CANARY first."
            )
        if env == KalshiEnvironment.DEMO and self.stage not in (
            PromotionStage.KALSHI_DEMO,
            PromotionStage.MICRO_LIVE_CANARY,
        ):
            raise RuntimeError(
                f"Kalshi DEMO order routing blocked in stage {self.stage.value}; "
                f"advance past LIVE_SHADOW first."
            )


class KalshiOrderManager:
    """
    Production & Demo `BrokerPort` implementation coupling `KalshiExecutionClient`,
    `WriteTokenBucketScheduler`, `PortfolioLedger`, and private WS / REST reconciliation.
    """

    def __init__(
        self,
        client: KalshiExecutionClient,
        portfolio: PortfolioLedger,
        scheduler: Optional[WriteTokenBucketScheduler] = None,
        promotion: Optional[PromotionStageController] = None,
        ticker_to_pair: Optional[Dict[str, str]] = None,
        default_order_group_id: Optional[str] = None,
    ) -> None:
        self.client = client
        self.portfolio = portfolio
        self.scheduler = scheduler or WriteTokenBucketScheduler()
        self.promotion = promotion
        self.ticker_to_pair: Dict[str, str] = {}
        for k_tkr, p_id in (ticker_to_pair or {}).items():
            self.register_ticker_mapping(k_tkr, p_id)
        self.default_order_group_id = default_order_group_id

        self._client_oid_to_oid: Dict[str, str] = {}
        self._replaced_oid_to_oid: Dict[str, str] = {}
        self._replaced_oid_filled: Dict[str, int] = {}
        self._sync_prefilled_credit: Dict[str, int] = {}
        self._sync_fill_cost_usd: Dict[str, float] = {}
        self._processed_fill_ids: Dict[str, None] = {}
        self.order_group_triggered: bool = False
        self.stp_rejects: int = 0
        self.rate_limit_rejects: int = 0

    def register_ticker_mapping(self, kalshi_ticker: str, pair_id: str) -> None:
        if kalshi_ticker not in self.ticker_to_pair:
            while len(self.ticker_to_pair) >= 16_384:
                self.ticker_to_pair.pop(next(iter(self.ticker_to_pair)), None)
        self.ticker_to_pair[kalshi_ticker] = pair_id

    def reset_order_group_brake(self, reset_remote: bool = False) -> None:
        """Clears latched `order_group_triggered` state after operator review / server reset."""
        if reset_remote and self.default_order_group_id:
            self.client.reset_order_group(self.default_order_group_id)
        self.order_group_triggered = False

    def _resolve_current_oid(self, oid: str) -> str:
        """Follows `_replaced_oid_to_oid` transitively up to 16 hops with cycle protection."""
        if not oid:
            return ""
        cur = oid
        seen: Set[str] = {cur}
        for _ in range(16):
            nxt = self._replaced_oid_to_oid.get(cur)
            if not nxt or nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        return cur

    def _transfer_order_tracking(self, old_oid: str, new_oid: str) -> None:
        if old_oid == new_oid:
            return
        self._replaced_oid_to_oid[old_oid] = new_oid
        while len(self._replaced_oid_to_oid) > 4096:
            evicted = next(iter(self._replaced_oid_to_oid))
            self._replaced_oid_to_oid.pop(evicted, None)
            self._replaced_oid_filled.pop(evicted, None)
        while len(self._replaced_oid_filled) > 4096:
            self._replaced_oid_filled.pop(next(iter(self._replaced_oid_filled)), None)
        if old_oid in self._sync_prefilled_credit:
            cred = self._sync_prefilled_credit.pop(old_oid)
            self._sync_prefilled_credit[new_oid] = self._sync_prefilled_credit.get(new_oid, 0) + cred
        if old_oid in self._sync_fill_cost_usd:
            cost = self._sync_fill_cost_usd.pop(old_oid)
            self._sync_fill_cost_usd[new_oid] = max(self._sync_fill_cost_usd.get(new_oid, 0.0), cost)

    def _prune_order_tracking(self, max_entries: int = 4096) -> None:
        """Caps per-order prefill/cost tracking maps without evicting active orders via terminal churn."""
        active_statuses = (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL)
        for tbl in (self._sync_prefilled_credit, self._sync_fill_cost_usd):
            if len(tbl) <= max_entries:
                continue
            # Pass 1: Evict IDs already dropped from portfolio.orders LRU
            for oid in list(tbl.keys()):
                if self.portfolio.orders.get(oid) is None:
                    tbl.pop(oid, None)
                    if len(tbl) <= max_entries:
                        break
            if len(tbl) <= max_entries:
                continue
            # Pass 2: Evict terminal orders in FIFO order, preserving active RESTING/PARTIAL orders
            for oid in list(tbl.keys()):
                rec = self.portfolio.orders.get(oid)
                if rec is None or rec.status not in active_statuses:
                    tbl.pop(oid, None)
                    if len(tbl) <= max_entries:
                        break
            # Pass 3: Hard ceiling if > max_entries active orders exist simultaneously
            while len(tbl) > max_entries:
                tbl.pop(next(iter(tbl)), None)

    @staticmethod
    def _extract_cum_fill_cost_usd(ord_obj: Dict[str, Any]) -> Tuple[float, float, float]:
        """Extracts `(total_cost_usd, taker_cost_usd, maker_cost_usd)` across cent/dollar v2 fields."""
        if "taker_fill_cost_dollars" in ord_obj and ord_obj["taker_fill_cost_dollars"] is not None:
            t_usd = max(0.0, float(ord_obj["taker_fill_cost_dollars"]))
        elif "taker_fill_cost" in ord_obj and ord_obj["taker_fill_cost"] is not None:
            t_usd = max(0.0, float(ord_obj["taker_fill_cost"]) / 100.0)
        else:
            t_usd = 0.0

        if "maker_fill_cost_dollars" in ord_obj and ord_obj["maker_fill_cost_dollars"] is not None:
            m_usd = max(0.0, float(ord_obj["maker_fill_cost_dollars"]))
        elif "maker_fill_cost" in ord_obj and ord_obj["maker_fill_cost"] is not None:
            m_usd = max(0.0, float(ord_obj["maker_fill_cost"]) / 100.0)
        else:
            m_usd = 0.0

        return t_usd + m_usd, t_usd, m_usd

    def _prune_client_oid(self, client_order_id: str = "") -> None:
        """Removes terminal `client_order_id` mappings and caps `_client_oid_to_oid` at `4,096`."""
        if client_order_id:
            self._client_oid_to_oid.pop(client_order_id, None)
        if len(self._client_oid_to_oid) <= 4096:
            return
        for coid, oid in list(self._client_oid_to_oid.items()):
            rec = self.portfolio.orders.get(oid)
            if rec is None or rec.status not in (
                OrderStatus.PENDING_NEW,
                OrderStatus.RESTING,
                OrderStatus.PARTIAL,
            ):
                self._client_oid_to_oid.pop(coid, None)
            if len(self._client_oid_to_oid) <= 4096:
                return
        while len(self._client_oid_to_oid) > 4096:
            self._client_oid_to_oid.pop(next(iter(self._client_oid_to_oid)), None)

    # ── BROKERPORT IMPLEMENTATION ──

    def active_orders(
        self,
        pair_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> List[OrderRecord]:
        out: List[OrderRecord] = []
        active_idx = getattr(self.portfolio, "_active_orders_by_pair", None)
        if active_idx is not None and (active_idx or len(self.portfolio.orders) > 64):
            buckets = (
                (active_idx.get(pair_id, {}),)
                if pair_id is not None
                else tuple(active_idx.values())
            )
            for bucket in buckets:
                for o in bucket.values():
                    if o.status not in (
                        OrderStatus.PENDING_NEW,
                        OrderStatus.RESTING,
                        OrderStatus.PARTIAL,
                    ):
                        continue
                    if strategy_id is not None and o.strategy_id != strategy_id:
                        continue
                    out.append(o)
            return out
        for o in self.portfolio.orders.values():
            if o.status not in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
                continue
            if pair_id is not None and o.pair_id != pair_id:
                continue
            if strategy_id is not None and o.strategy_id != strategy_id:
                continue
            out.append(o)
        return out

    def _would_self_trade(
        self,
        intent: OrderIntent,
        *,
        exclude_order_id: Optional[str] = None,
    ) -> bool:
        b_side, yes_px = intent.to_yes_book_level()
        for ex in self.active_orders(pair_id=intent.pair_id):
            if ex.venue != Venue.KALSHI or (
                exclude_order_id is not None and ex.order_id == exclude_order_id
            ):
                continue
            ex_intent_px = (
                ex.limit_price_cents
                if (ex.action == OrderAction.BUY and ex.side == OrderSide.YES)
                or (ex.action == OrderAction.SELL and ex.side == OrderSide.YES)
                else round(100.0 - ex.limit_price_cents, 2)
            )
            ex_is_bid = (ex.action == OrderAction.BUY and ex.side == OrderSide.YES) or (
                ex.action == OrderAction.SELL and ex.side == OrderSide.NO
            )
            if b_side.value == "BID" and not ex_is_bid and yes_px >= ex_intent_px - 1e-9:
                return True
            if b_side.value == "ASK" and ex_is_bid and yes_px <= ex_intent_px + 1e-9:
                return True
        return False

    def submit_order(self, intent: OrderIntent, now_ns: int) -> OrderRecord:
        if self.promotion is not None:
            self.promotion.assert_execution_permitted(self.client.env)

        if intent.kalshi_ticker not in self.ticker_to_pair:
            self.register_ticker_mapping(intent.kalshi_ticker, intent.pair_id)
        if intent.order_group_id is None and self.default_order_group_id is not None:
            intent = OrderIntent(
                client_order_id=intent.client_order_id,
                strategy_id=intent.strategy_id,
                pair_id=intent.pair_id,
                kalshi_ticker=intent.kalshi_ticker,
                venue=Venue.KALSHI,
                action=intent.action,
                side=intent.side,
                limit_price_cents=intent.limit_price_cents,
                contracts=intent.contracts,
                tif=intent.tif,
                post_only=intent.post_only,
                order_group_id=self.default_order_group_id,
                slate_id=intent.slate_id,
                submitted_recv_ns=now_ns,
                rationale=intent.rationale,
            )

        # 0. Server-side Order-Group Brake check
        if self.order_group_triggered:
            rec = self.portfolio.create_and_reserve_order(intent, active_recv_ns=now_ns)
            if rec.status != OrderStatus.REJECTED:
                self.portfolio.release_order(
                    rec.order_id, OrderStatus.REJECTED, now_ns, reason="ORDER_GROUP_TRIGGERED"
                )
            else:
                rec.reject_reason = "ORDER_GROUP_TRIGGERED"
                self.portfolio.store.upsert_order(rec)
            return rec

        # 1. Pre-trade Self-Trade Prevention (STP) check
        if self._would_self_trade(intent):
            self.stp_rejects += 1
            rec = self.portfolio.create_and_reserve_order(intent, active_recv_ns=now_ns)
            if rec.status != OrderStatus.REJECTED:
                self.portfolio.release_order(
                    rec.order_id, OrderStatus.REJECTED, now_ns, reason="SELF_TRADE_PREVENTION"
                )
            return rec

        # 2. Priority rate-limit check
        prio = (
            WritePriority.P1_IOC_SNIPE
            if not intent.post_only or intent.tif in (TimeInForce.IOC, TimeInForce.FOK)
            else WritePriority.P3_NEW_MAKER_QUOTE
        )
        if not self.scheduler.try_acquire(prio, now_ns, WriteTokenBucketScheduler.COST_SINGLE_WRITE):
            self.rate_limit_rejects += 1
            rec = self.portfolio.create_and_reserve_order(intent, active_recv_ns=now_ns)
            if rec.status != OrderStatus.REJECTED:
                self.portfolio.release_order(
                    rec.order_id, OrderStatus.REJECTED, now_ns, reason="WRITE_TOKEN_THROTTLED"
                )
            return rec

        # 3. Reserve collateral in local double-entry ledger BEFORE wire send
        rec = self.portfolio.create_and_reserve_order(
            intent, status=OrderStatus.PENDING_NEW, active_recv_ns=now_ns
        )
        if rec.status == OrderStatus.REJECTED:
            return rec

        try:
            resp = self.client.create_order(intent)
        except KalshiApiError as exc:
            self.portfolio.release_order(
                rec.order_id, OrderStatus.REJECTED, now_ns, reason=f"HTTP_{exc.status_code}"
            )
            return rec

        ord_obj = resp.get("order", resp)
        exch_oid = str(ord_obj.get("order_id") or rec.order_id)
        if exch_oid != rec.order_id:
            # Re-key both in-memory OMS and SQLite `orders` PK cleanly without violating UNIQUE(client_order_id)
            old_oid = rec.order_id
            self.portfolio.store.rekey_order_id(old_oid, exch_oid)
            self.portfolio.rekey_order_in_memory(old_oid, exch_oid, rec)
            self._transfer_order_tracking(old_oid, exch_oid)

        self._client_oid_to_oid[rec.client_order_id] = exch_oid
        self._prune_client_oid()
        self._sync_order_from_exchange_dict(rec, ord_obj, now_ns)
        return rec

    def cancel_order(
        self, order_id: str, now_ns: int, reason: str = "USER_CANCEL"
    ) -> Optional[OrderRecord]:
        order = self.portfolio.orders.get(order_id)
        if order is None or order.status not in (
            OrderStatus.PENDING_NEW,
            OrderStatus.RESTING,
            OrderStatus.PARTIAL,
        ):
            return order

        if not self.scheduler.try_acquire(
            WritePriority.P0_EMERGENCY_KILL, now_ns, WriteTokenBucketScheduler.COST_SINGLE_WRITE
        ):
            self.rate_limit_rejects += 1
            return order

        try:
            self.client.cancel_order(order_id)
        except KalshiApiError as exc:
            # 404 means order already filled or canceled on Kalshi
            if exc.status_code != 404:
                return order

        self._prune_client_oid(order.client_order_id)
        return self.portfolio.release_order(order_id, OrderStatus.CANCELED, now_ns, reason=reason)

    def cancel_all(
        self,
        pair_id: Optional[str] = None,
        now_ns: int = 0,
        reason: str = "CANCEL_ALL",
    ) -> int:
        targets = self.active_orders(pair_id=pair_id)
        if not targets:
            return 0

        # Use server-side 1-call `order_groups/trigger` when canceling all orders globally!
        if pair_id is None and self.default_order_group_id:
            if self.scheduler.try_acquire(
                WritePriority.P0_EMERGENCY_KILL, now_ns, WriteTokenBucketScheduler.COST_SINGLE_WRITE
            ):
                try:
                    self.client.trigger_order_group_kill_switch(self.default_order_group_id)
                    self.order_group_triggered = True
                    for o in targets:
                        self._prune_client_oid(o.client_order_id)
                        self.portfolio.release_order(o.order_id, OrderStatus.CANCELED, now_ns, reason=reason)
                    return len(targets)
                except KalshiApiError:
                    pass

        # Fallback: chunk into `<= 20` batched DELETE calls (`2` tokens/order)
        canceled = 0
        for idx in range(0, len(targets), 20):
            chunk = targets[idx : idx + 20]
            cost = WriteTokenBucketScheduler.COST_BATCH_CANCEL_ITEM * len(chunk)
            if not self.scheduler.try_acquire(WritePriority.P0_EMERGENCY_KILL, now_ns, cost):
                break
            failed_ids: Set[str] = set()
            try:
                resp = self.client.cancel_orders_batched([o.order_id for o in chunk])
                if isinstance(resp, dict) and isinstance(resp.get("orders"), list):
                    for entry in resp["orders"]:
                        if isinstance(entry, dict) and entry.get("error"):
                            err_obj = entry["error"]
                            err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
                            if str(err_code or "").lower() not in ("not_found", "404"):
                                bad_oid = str(entry.get("order_id") or "")
                                if bad_oid:
                                    failed_ids.add(bad_oid)
            except KalshiApiError as exc:
                if exc.status_code != 404:
                    # Leave unconfirmed orders in RESTING/PARTIAL so reserved_cash_usd is NOT unlocked!
                    continue
            for o in chunk:
                if o.order_id not in failed_ids:
                    self._prune_client_oid(o.client_order_id)
                    self.portfolio.release_order(o.order_id, OrderStatus.CANCELED, now_ns, reason=reason)
                    canceled += 1
        return canceled

    def amend_order(
        self,
        order_id: str,
        new_limit_price_cents: float,
        new_total_contracts: int,
        now_ns: int,
    ) -> Optional[OrderRecord]:
        order = self.portfolio.orders.get(order_id)
        if order is None or order.status not in (OrderStatus.RESTING, OrderStatus.PARTIAL):
            return order
        if self.order_group_triggered:
            return order

        new_rem = int(new_total_contracts) - order.filled_contracts
        if new_rem <= 0:
            return self.cancel_order(order_id, now_ns, reason="AMEND_TO_ZERO")

        if not self.scheduler.should_amend_quote(
            old_price_cents=order.limit_price_cents,
            new_price_cents=new_limit_price_cents,
            old_remaining_contracts=order.remaining_contracts,
            new_remaining_contracts=new_rem,
        ):
            return order

        clean_new_px = round(max(0.1, min(99.9, float(new_limit_price_cents))), 2)
        updated_coid = f"{order.client_order_id[:18]}-a{uuid.uuid4().hex[:8]}"
        temp_intent = OrderIntent(
            client_order_id=updated_coid,
            strategy_id=order.strategy_id,
            pair_id=order.pair_id,
            kalshi_ticker=order.kalshi_ticker,
            venue=order.venue,
            action=order.action,
            side=order.side,
            limit_price_cents=clean_new_px,
            contracts=new_rem,
            tif=order.tif,
            post_only=order.post_only,
            order_group_id=order.order_group_id,
            slate_id=order.slate_id,
            submitted_recv_ns=now_ns,
            rationale=order.rationale,
        )
        if self._would_self_trade(temp_intent, exclude_order_id=order.order_id):
            self.stp_rejects += 1
            return order

        new_res = self.portfolio.estimate_order_cash_reservation(temp_intent)
        delta_res = max(0.0, new_res - order.reserved_cash_usd)
        if delta_res > self.portfolio.available_cash_usd + 1e-9:
            return order

        if not self.scheduler.try_acquire(
            WritePriority.P2_QUOTE_AMEND, now_ns, WriteTokenBucketScheduler.COST_SINGLE_WRITE
        ):
            self.rate_limit_rejects += 1
            return order

        pre_amend_px = order.limit_price_cents
        try:
            resp = self.client.amend_order(
                order_id=order.order_id,
                ticker=order.kalshi_ticker,
                action=order.action,
                side=order.side,
                client_order_id=order.client_order_id,
                updated_client_order_id=updated_coid,
                new_price_cents=clean_new_px,
                new_total_count=int(new_total_contracts),
            )
        except KalshiApiError:
            return order

        ord_obj = resp.get("order", resp)
        new_oid = str(ord_obj.get("order_id") or order.order_id) if isinstance(ord_obj, dict) else order.order_id
        old_coid = order.client_order_id
        resp_fill_raw = (
            ord_obj.get("fill_count_fp")
            if isinstance(ord_obj, dict) and "fill_count_fp" in ord_obj
            else (ord_obj.get("fill_count") if isinstance(ord_obj, dict) else None)
        )
        resp_rem_raw = (
            ord_obj.get("remaining_count_fp")
            if isinstance(ord_obj, dict) and "remaining_count_fp" in ord_obj
            else (ord_obj.get("remaining_count") if isinstance(ord_obj, dict) else None)
        )

        # Book any incremental partial fills that executed in flight BEFORE the amend took effect!
        if isinstance(ord_obj, dict) and resp_fill_raw is not None and int(float(resp_fill_raw)) > order.filled_contracts:
            self._sync_order_from_exchange_dict(
                order,
                ord_obj,
                now_ns,
                fallback_fill_price_cents=pre_amend_px,
                prefer_fallback_over_limit_field=True,
                update_terminal_status=False,
            )

        resp_fill_zero = resp_fill_raw is None or int(float(resp_fill_raw)) == 0
        if resp_rem_raw is not None:
            eff_new_rem = max(0, int(round(float(resp_rem_raw))))
        else:
            eff_new_rem = max(0, int(new_total_contracts) - order.filled_contracts)

        # When Kalshi issues a replacement order_id with fill_count=0 ("0.00") and reduced
        # remaining_count, infer and book the in-flight partial fills on old_oid @ pre_amend_px!
        if (
            isinstance(ord_obj, dict)
            and new_oid != order.order_id
            and resp_fill_zero
            and resp_rem_raw is not None
        ):
            inferred_delta = min(
                order.remaining_contracts,
                (int(new_total_contracts) - order.filled_contracts) - eff_new_rem,
            )
            if inferred_delta > 0:
                inferred_obj = dict(ord_obj)
                inferred_obj.pop("fill_count_fp", None)
                inferred_obj["fill_count"] = order.filled_contracts + inferred_delta
                self._sync_order_from_exchange_dict(
                    order,
                    inferred_obj,
                    now_ns,
                    fallback_fill_price_cents=pre_amend_px,
                    prefer_fallback_over_limit_field=True,
                    update_terminal_status=False,
                )

        if eff_new_rem <= 0:
            if new_oid != order.order_id:
                self._replaced_oid_filled[order.order_id] = order.filled_contracts
                self._replaced_oid_to_oid[new_oid] = order.order_id
            if order.reserved_cash_usd > 0.0:
                self.portfolio.reserved_cash_usd = max(0.0, self.portfolio.reserved_cash_usd - order.reserved_cash_usd)
                order.reserved_cash_usd = 0.0
            order.remaining_contracts = 0
            order.status = OrderStatus.FILLED if order.filled_contracts > 0 else OrderStatus.CANCELED
            order.updated_recv_ns = now_ns
            self._prune_client_oid(old_coid)
            self.portfolio._sync_order_index(order)
            self.portfolio.store.upsert_order(order)
            return order

        eff_intent = OrderIntent(
            client_order_id=updated_coid,
            strategy_id=order.strategy_id,
            pair_id=order.pair_id,
            kalshi_ticker=order.kalshi_ticker,
            venue=order.venue,
            action=order.action,
            side=order.side,
            limit_price_cents=clean_new_px,
            contracts=eff_new_rem,
            tif=order.tif,
            post_only=order.post_only,
            order_group_id=order.order_group_id,
            slate_id=order.slate_id,
            submitted_recv_ns=now_ns,
            rationale=order.rationale,
        )
        eff_res = self.portfolio.estimate_order_cash_reservation(eff_intent)
        old_res = order.reserved_cash_usd
        self.portfolio.reserved_cash_usd = max(0.0, self.portfolio.reserved_cash_usd - old_res) + eff_res
        order.reserved_cash_usd = eff_res

        with self.portfolio.store.transaction():
            if new_oid != order.order_id:
                old_oid = order.order_id
                self._replaced_oid_filled[old_oid] = order.filled_contracts
                if order.filled_contracts == 0:
                    self.portfolio.store.rekey_order_id(old_oid, new_oid)
                    new_req_total = eff_new_rem
                else:
                    # Preserve old PK row for historical fill FK integrity, marking it replaced
                    replaced_stub = OrderRecord(
                        order_id=old_oid,
                        client_order_id=order.client_order_id,
                        strategy_id=order.strategy_id,
                        pair_id=order.pair_id,
                        kalshi_ticker=order.kalshi_ticker,
                        venue=order.venue,
                        action=order.action,
                        side=order.side,
                        limit_price_cents=pre_amend_px,
                        requested_contracts=order.filled_contracts,
                        filled_contracts=order.filled_contracts,
                        remaining_contracts=0,
                        tif=order.tif,
                        post_only=order.post_only,
                        status=OrderStatus.CANCELED,
                        reserved_cash_usd=0.0,
                        order_group_id=order.order_group_id,
                        slate_id=order.slate_id,
                        submitted_recv_ns=order.submitted_recv_ns,
                        active_recv_ns=order.active_recv_ns,
                        updated_recv_ns=now_ns,
                        reject_reason=f"AMENDED_TO_{new_oid}",
                        rationale=order.rationale,
                        exact_fee_accrued_usd=order.exact_fee_accrued_usd,
                        billed_fee_accrued_usd=order.billed_fee_accrued_usd,
                    )
                    self.portfolio.store.upsert_order(replaced_stub)
                    if resp_fill_zero:
                        order.filled_contracts = 0
                        order.status = OrderStatus.RESTING
                        order.exact_fee_accrued_usd = 0.0
                        order.billed_fee_accrued_usd = 0.0
                        new_req_total = eff_new_rem
                        self._sync_fill_cost_usd.pop(old_oid, None)
                    else:
                        new_req_total = order.filled_contracts + eff_new_rem
                self.portfolio.rekey_order_in_memory(old_oid, new_oid, order)
                self._transfer_order_tracking(old_oid, new_oid)
            else:
                new_req_total = order.filled_contracts + eff_new_rem

            self._prune_client_oid(old_coid)
            order.client_order_id = updated_coid
            self._client_oid_to_oid[updated_coid] = order.order_id
            self._prune_client_oid()
            order.limit_price_cents = clean_new_px
            order.requested_contracts = new_req_total
            order.remaining_contracts = eff_new_rem
            order.status = OrderStatus.PARTIAL if order.filled_contracts > 0 else OrderStatus.RESTING
            order.updated_recv_ns = now_ns
            self.portfolio._sync_order_index(order)
            self.portfolio.store.upsert_order(order)
        return order

    # ── PRIVATE WEBSOCKET & REST RECONCILIATION ──

    def _sync_order_from_exchange_dict(
        self,
        order: OrderRecord,
        ord_obj: Dict[str, Any],
        now_ns: int,
        *,
        fallback_fill_price_cents: Optional[float] = None,
        prefer_fallback_over_limit_field: bool = False,
        update_terminal_status: bool = True,
        baseline_filled_override: Optional[int] = None,
        source_oid_override: Optional[str] = None,
    ) -> None:
        raw_status = str(ord_obj.get("status") or "resting").lower()
        rem = ord_obj.get("remaining_count_fp") if "remaining_count_fp" in ord_obj else ord_obj.get("remaining_count")
        filled = ord_obj.get("fill_count_fp") if "fill_count_fp" in ord_obj else ord_obj.get("fill_count")
        base_filled = (
            order.filled_contracts
            if baseline_filled_override is None
            else int(baseline_filled_override)
        )

        if filled is not None and int(float(filled)) > base_filled:
            delta_fill = min(order.remaining_contracts, int(float(filled)) - base_filled)
            if delta_fill > 0:
                base_limit_px = (
                    float(fallback_fill_price_cents)
                    if fallback_fill_price_cents is not None
                    else order.limit_price_cents
                )
                if prefer_fallback_over_limit_field and fallback_fill_price_cents is not None:
                    fill_px = round(base_limit_px, 2)
                else:
                    if order.side == OrderSide.YES:
                        has_d = "yes_price_dollars" in ord_obj and ord_obj["yes_price_dollars"] is not None
                        p_raw = ord_obj["yes_price_dollars"] if has_d else ord_obj.get("yes_price", base_limit_px)
                    else:
                        has_d = "no_price_dollars" in ord_obj and ord_obj["no_price_dollars"] is not None
                        p_raw = ord_obj["no_price_dollars"] if has_d else ord_obj.get("no_price", base_limit_px)
                    p_val = float(p_raw if p_raw is not None else base_limit_px)
                    if has_d:
                        fill_px = round(p_val * 100.0, 2)
                    elif isinstance(p_raw, str) and "." in p_raw and len(p_raw.split(".")[-1]) >= 2 and 0.0 <= p_val <= 1.0:
                        fill_px = round(p_val * 100.0, 2)
                    else:
                        fill_px = round(p_val, 2) if p_val > 0.0 else base_limit_px

                cost_key = source_oid_override or order.order_id
                total_cost_usd, taker_cost_usd, maker_cost_usd = self._extract_cum_fill_cost_usd(ord_obj)
                prev_cost_usd = self._sync_fill_cost_usd.get(cost_key, 0.0)
                if total_cost_usd > prev_cost_usd + 1e-9:
                    delta_cost_usd = total_cost_usd - prev_cost_usd
                    vwap_cents = (delta_cost_usd / float(delta_fill)) * 100.0
                    if order.action == OrderAction.SELL:
                        vwap_cents = 100.0 - vwap_cents
                    if 0.01 <= vwap_cents <= 99.99:
                        fill_px = round(vwap_cents, 4)
                    self._sync_fill_cost_usd[cost_key] = total_cost_usd
                else:
                    eff_outlay_cents = (100.0 - fill_px) if order.action == OrderAction.SELL else fill_px
                    self._sync_fill_cost_usd[cost_key] = prev_cost_usd + (
                        float(delta_fill) * eff_outlay_cents / 100.0
                    )

                is_passive_fill = order.post_only or (maker_cost_usd > 0.0 and taker_cost_usd <= 0.0)
                role = LiquidityRole.MAKER if is_passive_fill else LiquidityRole.TAKER
                fid_scope = source_oid_override or order.order_id
                synth_fid = f"SYNC-{fid_scope}-{base_filled + delta_fill}"
                if synth_fid not in self._processed_fill_ids:
                    if len(self._processed_fill_ids) >= 50_000:
                        self._processed_fill_ids.pop(next(iter(self._processed_fill_ids)))
                    self._processed_fill_ids[synth_fid] = None
                    self._sync_prefilled_credit[order.order_id] = (
                        self._sync_prefilled_credit.get(order.order_id, 0) + delta_fill
                    )
                    self._prune_order_tracking()
                    self.portfolio.record_fill(
                        order_id=order.order_id,
                        contracts=delta_fill,
                        fill_price_cents=fill_px,
                        liquidity_role=role,
                        fill_recv_ns=now_ns,
                        fill_id=synth_fid,
                    )

        if not update_terminal_status:
            return

        if raw_status in ("canceled", "cancelled"):
            self._prune_client_oid(order.client_order_id)
            if order.status in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
                self.portfolio.release_order(order.order_id, OrderStatus.CANCELED, now_ns, reason="EXCHANGE_CANCELED")
        elif raw_status == "executed" or (rem is not None and int(float(rem)) == 0 and order.filled_contracts > 0):
            order.status = OrderStatus.FILLED
            order.updated_recv_ns = now_ns
            self._prune_client_oid(order.client_order_id)
            self.portfolio._sync_order_index(order)
            self.portfolio.store.upsert_order(order)
        else:
            order.status = OrderStatus.PARTIAL if order.filled_contracts > 0 else OrderStatus.RESTING
            order.updated_recv_ns = now_ns
            self.portfolio._sync_order_index(order)
            self.portfolio.store.upsert_order(order)

    def ingest_private_ws_frame(self, raw_json: str, now_ns: Optional[int] = None) -> None:
        """
        Processes authenticated Kalshi WebSocket v2 frames across `"fill"`, `"user_orders"`,
        and `"order_group_updates"` with strict `trade_id` & cross-channel fill deduplication.
        """
        ts_ns = now_ns if now_ns is not None else monotonic_epoch_ns()
        frame = json.loads(raw_json)
        mtype = str(frame.get("type") or "")
        msg = frame.get("msg") or {}

        if mtype == "fill":
            fid = str(msg.get("trade_id") or msg.get("fill_id") or "")
            if not fid or fid in self._processed_fill_ids:
                return
            oid = str(msg.get("order_id") or "")
            coid = str(msg.get("client_order_id") or "")
            resolved_oid = self._resolve_current_oid(oid)
            order = (
                self.portfolio.orders.get(resolved_oid)
                or self.portfolio.orders.get(oid)
                or self.portfolio.orders.get(self._client_oid_to_oid.get(coid, ""))
            )
            if order is None:
                return
            cnt_raw = msg.get("count_fp") if "count_fp" in msg else msg.get("count", 0)
            qty = int(round(float(cnt_raw)))
            credit = self._sync_prefilled_credit.get(order.order_id, 0)
            if qty <= 0 or qty > order.remaining_contracts + credit:
                return

            if order.side == OrderSide.YES:
                has_dollars = "yes_price_dollars" in msg and msg["yes_price_dollars"] is not None
                p_raw = msg["yes_price_dollars"] if has_dollars else msg.get("yes_price", order.limit_price_cents)
            else:
                has_dollars = "no_price_dollars" in msg and msg["no_price_dollars"] is not None
                p_raw = msg["no_price_dollars"] if has_dollars else msg.get("no_price", order.limit_price_cents)
            p_val = float(p_raw)
            if has_dollars:
                fill_cents = round(p_val * 100.0, 2)
            elif isinstance(p_raw, str) and "." in p_raw and len(p_raw.split(".")[-1]) >= 2 and 0.0 <= p_val <= 1.0:
                fill_cents = round(p_val * 100.0, 2)
            else:
                fill_cents = round(p_val, 2)
            role = LiquidityRole.TAKER if bool(msg.get("is_taker", False)) else LiquidityRole.MAKER

            if len(self._processed_fill_ids) >= 50_000:
                self._processed_fill_ids.pop(next(iter(self._processed_fill_ids)))
            self._processed_fill_ids[fid] = None

            absorbed = min(qty, credit)
            if absorbed > 0:
                rem_credit = credit - absorbed
                if rem_credit > 0:
                    self._sync_prefilled_credit[order.order_id] = rem_credit
                else:
                    self._sync_prefilled_credit.pop(order.order_id, None)
            net_qty = qty - absorbed
            if net_qty <= 0:
                return

            eff_outlay_cents = (100.0 - fill_cents) if order.action == OrderAction.SELL else fill_cents
            self._sync_fill_cost_usd[order.order_id] = self._sync_fill_cost_usd.get(order.order_id, 0.0) + (
                float(net_qty) * eff_outlay_cents / 100.0
            )
            self._prune_order_tracking()
            self.portfolio.record_fill(
                order_id=order.order_id,
                contracts=net_qty,
                fill_price_cents=fill_cents,
                liquidity_role=role,
                fill_recv_ns=ts_ns,
                fill_id=fid,
            )
            if order.status == OrderStatus.FILLED:
                self._prune_client_oid(order.client_order_id)
            return

        if mtype in ("user_order", "user_orders"):
            orders_list = msg if isinstance(msg, list) else [msg]
            for item in orders_list:
                oid = str(item.get("order_id") or "")
                coid = str(item.get("client_order_id") or "")
                resolved_oid = self._resolve_current_oid(oid)
                order = (
                    self.portfolio.orders.get(resolved_oid)
                    or self.portfolio.orders.get(oid)
                    or self.portfolio.orders.get(self._client_oid_to_oid.get(coid, ""))
                )
                if order is not None:
                    if oid and resolved_oid and oid != resolved_oid:
                        prev_old_filled = self._replaced_oid_filled.get(oid, order.filled_contracts)
                        raw_f = (
                            item.get("fill_count_fp")
                            if "fill_count_fp" in item
                            else item.get("fill_count")
                        )
                        new_f_int = int(float(raw_f)) if raw_f is not None else 0
                        if new_f_int > prev_old_filled:
                            self._replaced_oid_filled[oid] = new_f_int
                            self._sync_order_from_exchange_dict(
                                order,
                                item,
                                ts_ns,
                                baseline_filled_override=prev_old_filled,
                                source_oid_override=oid,
                                update_terminal_status=False,
                            )
                        # Ignore terminal "canceled" / stale remaining_count on old replaced oid
                        # so A's cancel notification NEVER cancels active replacement order B/C!
                        continue
                    self._sync_order_from_exchange_dict(order, item, ts_ns)
            return

        if mtype in ("order_group_updates", "order_group_update"):
            status_str = str(msg.get("status") or "").lower()
            if bool(msg.get("is_triggered")) or status_str == "triggered":
                self.order_group_triggered = True
                grp_id = str(msg.get("order_group_id") or "")
                for o in list(self.active_orders()):
                    if not grp_id or o.order_group_id == grp_id:
                        self._prune_client_oid(o.client_order_id)
                        self.portfolio.release_order(
                            o.order_id, OrderStatus.CANCELED, ts_ns, reason="ORDER_GROUP_TRIGGERED"
                        )

    def reconcile_from_rest(self, cash_tolerance_usd: float = 0.05) -> ReconciliationReport:
        """
        Polls `/portfolio/balance`, `/portfolio/positions`, and `/portfolio/events/orders?status=resting`
        to verify zero state drift between local SQLite OMS and Kalshi's clearinghouse.
        """
        bal = self.client.get_balance()
        # Kalshi `/portfolio/balance` reports `balance` in integer cents (`100000` == `$1,000.00`)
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
            # Kalshi signed position: `> 0` = net YES contracts, `< 0` = net NO contracts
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

        # Two-way check: catch local non-zero Kalshi positions absent from exchange `/positions`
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
