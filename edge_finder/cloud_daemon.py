# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // 24/7 US-EAST-1 HYBRID CLOUD TRADER DAEMON ·░▒▓ ║
# ║ ──── Crash-Safe SQLite Recovery · LIP Maker · Discord · SSH Cockpit ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unattended 24/7 Hybrid Cloud Trader & Recorder Daemon (`us-east-1` Ashburn, VA).

ARCHITECTURAL DESIGN
--------------------
1. **Why Deploy in `us-east-1` (Ashburn, VA) While Viewing UI Locally**:
   - Kalshi's matching engine (`external-api.kalshi.com`), Coinbase Spot WebSockets,
     and NOAA/NWS/SEC EDGAR CDNs sit in Northern Virginia (`us-east-1`).
   - Running `CloudTraderDaemon` inside Docker in `us-east-1` cuts wire RTT from
     `35-80ms` campus Wi-Fi to **`1-3ms` datacenter fiber**, prevents resting `post_only`
     quotes from going stale when a laptop lid closes, and archives uninterrupted
     24/7 Zstd Parquet L2 ticks (`data/ticks/`).
   - Meanwhile, the operator runs `ssh -L 8000:127.0.0.1:8000 ubuntu@<vps-ip>` on
     their laptop to view Cockpit UI (`http://127.0.0.1:8000`) securely without
     exposing `/api/kill-switch` to the public internet!

2. **Three Strict Runtime Modes (`CloudDaemonMode`)**:
   - `SHADOW_PAPER`: Streams live (or synthetic) Kalshi + Polymarket + Oracle feeds
     into `SimulatedBroker` + `ParquetTickRecorder` ($0 real capital at risk).
   - `KALSHI_DEMO`: Connects signed `KalshiExecutionClient` to `demo.kalshi.co` with
     server-side `order_groups` 15s fill brakes and REST reconciliation.
   - `KALSHI_LIVE_CANARY`: Connects to `external-api.kalshi.com` PROD — **hard-blocked**
     unless `KALSHI_ALLOW_LIVE_MONEY=true` AND an `order_group_id` brake is bound!

3. **Graceful `SIGTERM` Quote Drain (`graceful_shutdown`)**:
   - On container stop or rolling redeploy, cancels all resting maker quotes FIRST
     before closing sockets and flushing Parquet/SQLite WAL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from .bus import BookTopology, MarketEvent, UnifiedEventBus
from .custom_pod_loader import (
    CustomPodDiscoveryResult,
    SafeCustomPodAdapter,
    discover_and_instantiate_custom_pods,
)
from .discord_notifier import DiscordAlertNotifier
from .kalshi_executor import (
    KalshiEnvironment,
    KalshiExecutionClient,
    KalshiOrderManager,
    PromotionStageController,
)
from .lip_rebate_maker import (
    LipProgramParams,
    LipQueueShieldedMakerStrategy,
    MakerRebateRegime,
)
from .live_ingestor import LiveIngestorSupervisor
from .maker_sim import BrokerPort, SimulatedBroker
from .models import (
    FillRecord,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderRecord,
    OrderSide,
    OrderStatus,
    PositionRecord,
    PromotionStage,
    TimeInForce,
    Venue,
    monotonic_epoch_ns,
)
from .orderbook import SingleMarketState
from .risk_guardian import RiskGuardian, RiskLimits
from .storage import LedgerStore, ParquetTickRecorder, PortfolioLedger


class CloudDaemonMode(str, Enum):
    """Execution mode for the 24/7 `us-east-1` trader daemon."""
    SHADOW_PAPER = "SHADOW_PAPER"
    KALSHI_DEMO = "KALSHI_DEMO"
    KALSHI_LIVE_CANARY = "KALSHI_LIVE_CANARY"


@dataclass(frozen=True)
class CloudDaemonConfig:
    """Configuration loaded from CLI flags or `.env` container environment variables."""
    mode: CloudDaemonMode = CloudDaemonMode.SHADOW_PAPER
    cloud_region: str = "us-east-1"
    bankroll_usd: float = 2_500.0
    db_path: Path = field(default_factory=lambda: Path("data/ledger.db"))
    ticks_dir: Path = field(default_factory=lambda: Path("data/ticks"))
    bind_host: str = "127.0.0.1"
    bind_port: int = 8000
    serve_cockpit: bool = True
    lip_target_size_contracts: float = 1_000.0
    lip_daily_pool_usd: float = 180.0
    rebate_regime: MakerRebateRegime = MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG
    clip_contracts: int = 25
    order_group_limit_15s: int = 150
    maintenance_interval_sec: float = 30.0
    digest_interval_sec: float = 3_600.0
    allow_live_money: bool = False
    discord_webhook_url: str = field(default="", repr=False)
    enable_custom_pods: bool = False
    custom_pods_dir: Optional[Path] = None

    @classmethod
    def from_env(cls) -> CloudDaemonConfig:
        raw_mode = os.environ.get("MFAMS_DAEMON_MODE", "SHADOW_PAPER").strip().upper()
        try:
            mode = CloudDaemonMode(raw_mode)
        except ValueError:
            mode = CloudDaemonMode.SHADOW_PAPER

        raw_regime = os.environ.get("MFAMS_REBATE_REGIME", "KALSHI_CLIFF_COMBO_LEG").strip().upper()
        try:
            regime = MakerRebateRegime(raw_regime)
        except ValueError:
            regime = MakerRebateRegime.KALSHI_CLIFF_COMBO_LEG

        allow_live = os.environ.get("KALSHI_ALLOW_LIVE_MONEY", "false").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        enable_custom = os.environ.get("MFAMS_CUSTOM_PODS", "false").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        raw_custom_dir = os.environ.get("MFAMS_CUSTOM_PODS_DIR", "").strip()
        custom_dir = Path(raw_custom_dir) if raw_custom_dir else None
        return cls(
            mode=mode,
            cloud_region=os.environ.get("CLOUD_REGION", "us-east-1").strip() or "us-east-1",
            bankroll_usd=max(50.0, float(os.environ.get("MFAMS_BANKROLL_USD", "2500"))),
            db_path=Path(os.environ.get("MFAMS_DB_PATH", "data/ledger.db")),
            ticks_dir=Path(os.environ.get("MFAMS_TICKS_DIR", "data/ticks")),
            bind_host=os.environ.get("MFAMS_BIND_HOST", "127.0.0.1").strip() or "127.0.0.1",
            bind_port=int(os.environ.get("MFAMS_BIND_PORT", "8000")),
            serve_cockpit=os.environ.get("MFAMS_SERVE_COCKPIT", "true").strip().lower() != "false",
            lip_target_size_contracts=float(os.environ.get("MFAMS_LIP_TARGET_SIZE", "1000")),
            lip_daily_pool_usd=float(os.environ.get("MFAMS_LIP_DAILY_POOL_USD", "180")),
            rebate_regime=regime,
            clip_contracts=max(1, int(os.environ.get("MFAMS_CLIP_CONTRACTS", "25"))),
            order_group_limit_15s=max(10, int(os.environ.get("MFAMS_ORDER_GROUP_15S", "150"))),
            allow_live_money=allow_live,
            discord_webhook_url=os.environ.get("DISCORD_WEBHOOK_URL", "").strip(),
            enable_custom_pods=enable_custom,
            custom_pods_dir=custom_dir,
        )


class CloudTraderDaemon:
    """
    Production-grade lifecycle orchestrator binding SQLite crash recovery, `RiskGuardian`,
    `LipQueueShieldedMakerStrategy`, `ParquetTickRecorder`, and `DiscordAlertNotifier`.
    """

    def __init__(
        self,
        config: CloudDaemonConfig,
        *,
        instruments: Optional[List[MarketInstrument]] = None,
        pairs: Optional[List[MatchedPair]] = None,
        kalshi_client: Optional[KalshiExecutionClient] = None,
        notifier: Optional[DiscordAlertNotifier] = None,
    ) -> None:
        if config.mode == CloudDaemonMode.KALSHI_LIVE_CANARY and not config.allow_live_money:
            raise PermissionError(
                "Refusing to start KALSHI_LIVE_CANARY without KALSHI_ALLOW_LIVE_MONEY=true safety unlock."
            )

        self.config = config
        self.started_epoch_sec: float = time.time()
        self.config.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.ticks_dir.mkdir(parents=True, exist_ok=True)

        self.store = LedgerStore(self.config.db_path)
        self.portfolio = PortfolioLedger(self.store, initial_cash_usd=self.config.bankroll_usd)
        self.recovered_positions_count, self.recovered_orders_count = self._recover_sqlite_state()

        self.bus = UnifiedEventBus()
        self.recorder = ParquetTickRecorder(self.config.ticks_dir, flush_every=2_500)
        self.notifier = notifier or DiscordAlertNotifier(
            webhook_url=self.config.discord_webhook_url,
            username=f"MFAMS Edge Finder // {self.config.cloud_region}",
        )

        if pairs is not None:
            self.pairs = list(pairs)
        else:
            stored_rows = self.store.list_pairs(only_verified=True)
            self.pairs = [
                MatchedPair(
                    pair_id=str(r["pair_id"]),
                    title=str(r["title"]),
                    category=str(r["category"]),
                    kalshi_ticker=str(r["kalshi_ticker"]),
                    poly_condition_id=str(r["poly_condition_id"]),
                    poly_yes_token_id=str(r["poly_yes_token_id"]),
                    poly_no_token_id=str(r["poly_no_token_id"]),
                    poly_fee_rate=float(r["poly_fee_rate"]),  # type: ignore[arg-type]
                    kalshi_multiplier=float(r["kalshi_multiplier"]),  # type: ignore[arg-type]
                    rule_verified=bool(r["rule_verified"]),
                    settlement_notes=str(r.get("settlement_notes") or ""),
                )
                for r in stored_rows
            ]
        for p_item in self.pairs:
            self.portfolio.register_fee_pair(p_item)
            from .orderbook import CrossVenueBookPair

            self.bus.register_pair(CrossVenueBookPair(p_item))

        if instruments is not None:
            self.instruments = list(instruments)
        else:
            env_tickers = [
                t.strip() for t in os.environ.get("MFAMS_KALSHI_TICKERS", "").split(",") if t.strip()
            ]
            if env_tickers:
                self.instruments = [
                    MarketInstrument(
                        market_id=tok.split(":", 1)[0].strip(),
                        kalshi_ticker=tok.split(":", 1)[0].strip(),
                        title=f"Configured Kalshi Market ({tok})",
                        category=(tok.split(":", 1)[1].strip().upper() if ":" in tok else "MACRO"),
                        venue=Venue.KALSHI,
                        kalshi_multiplier=0.0 if (":" in tok and tok.split(":", 1)[1].strip().upper() in ("WEATHER", "MACRO")) else 1.0,
                    )
                    for tok in env_tickers
                ]
            elif self.pairs:
                self.instruments = []
            elif self.config.mode == CloudDaemonMode.SHADOW_PAPER:
                self.instruments = [
                    MarketInstrument(
                        market_id="KXHIGHCHI-DAEMON-70T74",
                        kalshi_ticker="KXHIGHCHI-DAEMON-70T74",
                        title="Chicago Midway High Temp 70F-74F (LIP + Standard $0 Maker)",
                        category="WEATHER",
                        venue=Venue.KALSHI,
                        kalshi_multiplier=0.0,
                    ),
                    MarketInstrument(
                        market_id="KXBTC15M-DAEMON-95000",
                        kalshi_ticker="KXBTC15M-DAEMON-95000",
                        title="Bitcoin 15m BRTI >= $95,000 (Min 8-15 Shielded Maker)",
                        category="CRYPTO_15M",
                        venue=Venue.KALSHI,
                        kalshi_multiplier=1.0,
                    ),
                ]
            else:
                raise ValueError(
                    f"{self.config.mode.value} requires real Kalshi tickers via MFAMS_KALSHI_TICKERS "
                    "in .env (e.g. KXHIGHCHI-26NOV30-T45:WEATHER) or verified pairs in SQLite."
                )
        for inst in self.instruments:
            self.portfolio.register_fee_pair(inst.as_matched_pair())
            self.bus.register_market(SingleMarketState(inst))

        self.order_group_id: Optional[str] = None
        self.inner_broker: BrokerPort = self._build_execution_broker(kalshi_client)

        self.risk_guardian = RiskGuardian(
            inner_broker=self.inner_broker,
            bus=self.bus,
            portfolio=self.portfolio,
            limits=RiskLimits.for_bankroll(
                self.config.bankroll_usd,
                vpin_guard_enabled=True,
                order_group_contracts_limit_15s=self.config.order_group_limit_15s,
            ),
            order_group_id=self.order_group_id,
        )
        self.risk_guardian.attach_to_bus()

        self.lip_strategy = LipQueueShieldedMakerStrategy(
            broker=self.risk_guardian,
            portfolio=self.portfolio,
            lip_params=LipProgramParams(
                target_size_contracts=self.config.lip_target_size_contracts,
                daily_pool_usd=self.config.lip_daily_pool_usd,
            ),
            regime=self.config.rebate_regime,
            clip_contracts=self.config.clip_contracts,
            risk_guardian=self.risk_guardian,
            enforce_mod4_congruence=True,
        )
        self.vpin_engines: Dict[str, Any] = {}
        from .microstructure_toxicity import VpinToxicityEngine

        for inst in self.instruments:
            self.vpin_engines[inst.market_id] = VpinToxicityEngine(
                bucket_volume=max(50.0, float(self.config.clip_contracts * 4)),
                window_n=10,
            )

        self.bus.subscribe_universal(self._vpin_trade_bridge)
        self.bus.subscribe_universal(self.lip_strategy.on_event)
        self.bus.subscribe_universal(self._telemetry_alert_bridge)

        self.custom_pod_discovery: Optional[CustomPodDiscoveryResult] = None
        self.custom_pods: List[SafeCustomPodAdapter] = []
        if self.config.enable_custom_pods:
            self.custom_pod_discovery = discover_and_instantiate_custom_pods(
                broker=self.risk_guardian,
                portfolio=self.portfolio,
                custom_pods_dir=self.config.custom_pods_dir,
                reserved_strategy_ids={"LIP_QUEUE_SHIELDED_MAKER"},
            )
            self.custom_pods = list(self.custom_pod_discovery.adapters)
            for adapter in self.custom_pods:
                self.bus.subscribe_universal(adapter.on_event)

        self._known_fill_ids: set[str] = {
            str(r["fill_id"]) for r in self.store.list_fills() if r.get("fill_id")
        }
        self.portfolio.register_fill_listener(self._on_portfolio_fill)
        self._last_vpin_eval: Dict[str, Any] = {}
        self._kill_alert_sent: bool = False
        self._vpin_pull_count_seen: int = 0
        self.maintenance_cycles: int = 0
        self.last_reconciliation_clean: bool = True
        self.is_shutdown: bool = False
        self.stop_requested: bool = False
        self._store_closed: bool = False
        self.background_task: Optional[Any] = None

    def _on_portfolio_fill(self, fill_obj: FillRecord) -> None:
        """`O(1)` in-memory fill listener forwarding newly recorded fills to Discord with 0 SQL scans."""
        if not fill_obj.fill_id or fill_obj.fill_id in self._known_fill_ids:
            return
        self._known_fill_ids.add(fill_obj.fill_id)
        lip_eval = self.lip_strategy.last_evaluations.get(fill_obj.pair_id)
        lip_hr = lip_eval.est_lip_credit_per_hour_usd if lip_eval is not None else 0.0
        self.notifier.send_fill_alert(fill_obj, lip_hourly_usd=lip_hr)

    def _vpin_trade_bridge(self, event: MarketEvent, _state: BookTopology) -> None:
        """Ingests live `TradePrintEvent`s into per-market `VpinToxicityEngine`s."""
        from .models import TelemetryEvent, TradePrintEvent

        if not isinstance(event, TradePrintEvent):
            return
        eng = self.vpin_engines.get(event.pair_id)
        if eng is None:
            from .microstructure_toxicity import VpinToxicityEngine

            eng = VpinToxicityEngine(bucket_volume=max(50.0, float(self.config.clip_contracts * 4)))
            self.vpin_engines[event.pair_id] = eng
        completed = eng.ingest_trade_event(event)
        if completed:
            ev_vpin = eng.evaluate()
            self._last_vpin_eval[event.pair_id] = ev_vpin
            self.risk_guardian.update_vpin_state(event.pair_id, ev_vpin, now_ns=event.recv_ns)
            self.lip_strategy.on_event(
                TelemetryEvent(
                    pair_id=event.pair_id,
                    source="VPIN_TOXICITY",
                    observed_ts_ms=event.exchange_ts_ms,
                    published_ts_ms=event.exchange_ts_ms,
                    recv_ns=event.recv_ns,
                    payload={
                        "should_pull_quotes": ev_vpin.should_pull_quotes,
                        "vpin_spread_multiplier": ev_vpin.spread_multiplier,
                        "vpin": ev_vpin.vpin,
                        "vpin_cdf": ev_vpin.vpin_cdf,
                        "alert_level": ev_vpin.alert_level,
                    },
                ),
                _state,
            )

    def _recover_sqlite_state(self) -> tuple[int, int]:
        """Reloads persisted positions, exact realized PnL/fees, and active orders on restart."""
        pos_count = 0
        total_recovered_basis = 0.0
        total_realized_from_positions = 0.0
        total_fees_from_positions = 0.0
        for row in self.store.list_positions(open_only=False):
            venue = Venue(str(row["venue"]))
            side = OrderSide(str(row["side"]))
            pair_id = str(row["pair_id"])
            open_cts = int(row["open_contracts"])
            rec = PositionRecord(
                venue=venue,
                pair_id=pair_id,
                side=side,
                open_contracts=open_cts,
                avg_entry_cents=float(row["avg_entry_cents"]),
                cost_basis_usd=float(row["cost_basis_usd"]),
                realized_pnl_usd=float(row["realized_pnl_usd"]),
                fees_paid_usd=float(row["fees_paid_usd"]),
                updated_recv_ns=int(row["updated_recv_ns"]),
            )
            self.portfolio.positions[(venue, pair_id, side)] = rec
            total_realized_from_positions += rec.realized_pnl_usd
            total_fees_from_positions += rec.fees_paid_usd
            if open_cts > 0:
                total_recovered_basis += rec.cost_basis_usd
                pos_count += 1

        # Exact double-entry recovery from persisted positions (survives crash before first snapshot!)
        self.portfolio.gross_realized_pnl_usd = total_realized_from_positions
        self.portfolio.cumulative_fees_usd = total_fees_from_positions
        self.portfolio.cash_usd = (
            self.portfolio.initial_cash_usd
            + self.portfolio.net_realized_pnl_usd
            - total_recovered_basis
        )

        ord_count = 0
        for row in self.store.list_orders(active_only=True):
            oid = str(row["order_id"])
            rec_ord = OrderRecord(
                order_id=oid,
                client_order_id=str(row["client_order_id"]),
                strategy_id=str(row["strategy_id"]),
                pair_id=str(row["pair_id"]),
                kalshi_ticker=str(row["kalshi_ticker"]),
                venue=Venue(str(row["venue"])),
                action=OrderAction(str(row["action"])),
                side=OrderSide(str(row["side"])),
                limit_price_cents=float(row["limit_price_cents"]),
                requested_contracts=int(row["requested_contracts"]),
                filled_contracts=int(row["filled_contracts"]),
                remaining_contracts=int(row["remaining_contracts"]),
                tif=TimeInForce(str(row["tif"])),
                post_only=bool(row["post_only"]),
                status=OrderStatus(str(row["status"])),
                reserved_cash_usd=float(row["reserved_cash_usd"]),
                queue_ahead_contracts=float(row.get("queue_ahead_contracts") or 0.0),
                order_group_id=str(row["order_group_id"]) if row.get("order_group_id") else None,
                slate_id=str(row["slate_id"]) if row.get("slate_id") else None,
                submitted_recv_ns=int(row.get("submitted_recv_ns") or 0),
                active_recv_ns=int(row.get("active_recv_ns") or 0),
                updated_recv_ns=int(row.get("updated_recv_ns") or 0),
                reject_reason=str(row.get("reject_reason") or ""),
                rationale=str(row.get("rationale") or ""),
                exact_fee_accrued_usd=float(row.get("exact_fee_accrued_usd") or 0.0),
                billed_fee_accrued_usd=float(row.get("billed_fee_accrued_usd") or 0.0),
            )
            if hasattr(self.portfolio, "_sync_order_index"):
                self.portfolio._sync_order_index(rec_ord)
            else:
                self.portfolio.orders[oid] = rec_ord
            self.portfolio.reserved_cash_usd += rec_ord.reserved_cash_usd
            ord_count += 1

        return pos_count, ord_count

    def _build_execution_broker(
        self, injected_client: Optional[KalshiExecutionClient]
    ) -> BrokerPort:
        if self.config.mode == CloudDaemonMode.SHADOW_PAPER:
            sim = SimulatedBroker(
                bus=self.bus,
                portfolio=self.portfolio,
                submit_latency_ns=2_500_000,   # 2.5ms us-east-1 fiber RTT
                cancel_latency_ns=2_500_000,
            )
            sim.attach_to_bus()
            return sim

        env = (
            KalshiEnvironment.PROD
            if self.config.mode == CloudDaemonMode.KALSHI_LIVE_CANARY
            else KalshiEnvironment.DEMO
        )
        client = injected_client
        if client is None:
            key_var = "KALSHI_API_KEY_ID" if env == KalshiEnvironment.PROD else "KALSHI_DEMO_KEY_ID"
            pem_var = (
                "KALSHI_PRIVATE_KEY_PATH"
                if env == KalshiEnvironment.PROD
                else "KALSHI_DEMO_PRIVATE_KEY_PATH"
            )
            key_id = os.environ[key_var]
            pem_path = Path(os.environ[pem_var])
            client = KalshiExecutionClient(key_id, pem_path, env=env)

        self.order_group_id = client.create_order_group(
            contracts_limit_15s=self.config.order_group_limit_15s
        )
        stage = (
            PromotionStage.MICRO_LIVE_CANARY
            if env == KalshiEnvironment.PROD
            else PromotionStage.KALSHI_DEMO
        )
        promo = PromotionStageController(initial_stage=stage)
        return KalshiOrderManager(
            client=client,
            portfolio=self.portfolio,
            promotion=promo,
            default_order_group_id=self.order_group_id,
        )

    def _telemetry_alert_bridge(self, event: MarketEvent, _state: BookTopology) -> None:
        """Forwards newly recorded fills, VPIN pulls, and kill-switch latches to Discord."""
        now_ns = event.recv_ns

        # 1. Check for kill-switch latch
        if self.risk_guardian.kill_switch_latched and not self._kill_alert_sent:
            self._kill_alert_sent = True
            eq = self.portfolio.snapshot_equity(now_ns, bus=self.bus, persist=False)
            self.notifier.send_kill_switch_alert(
                reason=self.risk_guardian.kill_switch_reason,
                equity_usd=eq.total_equity_usd,
                cancelled_orders=len(self.portfolio.orders),
                region=self.config.cloud_region,
            )

        # 2. Check for new VPIN toxic quote pulls
        total_pulls = self.risk_guardian.vpin_pulls + self.lip_strategy.vpin_pulls_triggered
        if total_pulls > self._vpin_pull_count_seen:
            self._vpin_pull_count_seen = total_pulls
            last_vp = self._last_vpin_eval.get(event.pair_id)
            vpin_val = float(last_vp.vpin) if last_vp is not None else 0.72
            vpin_cdf = float(last_vp.vpin_cdf) if last_vp is not None else 0.96
            self.notifier.send_vpin_toxicity_alert(
                pair_id=event.pair_id,
                vpin=vpin_val,
                vpin_cdf=vpin_cdf,
                action="PULL_QUOTES",
            )

    def run_maintenance_tick(
        self, now_ns: Optional[int] = None, send_digest: bool = False
    ) -> Dict[str, Any]:
        """Runs periodic `99c` capital recycling, REST reconciliation, equity snapshotting & digest."""
        ts_ns = int(now_ns if now_ns is not None else monotonic_epoch_ns())
        recycled = self.risk_guardian.scan_99c_exit_opportunities(ts_ns)
        if isinstance(self.inner_broker, KalshiOrderManager):
            try:
                recon = self.inner_broker.reconcile_from_rest()
                self.last_reconciliation_clean = recon.is_clean
                if not recon.is_clean and not self.risk_guardian.kill_switch_latched:
                    self.risk_guardian.trigger_kill_switch("KALSHI_REST_RECONCILIATION_DRIFT", ts_ns)
                    self.notifier.send_kill_switch_alert(
                        reason=f"KALSHI_REST_RECONCILIATION_DRIFT (cash_drift=${recon.cash_drift_usd:.2f})",
                        equity_usd=self.portfolio.snapshot_equity(ts_ns, bus=self.bus, persist=False).total_equity_usd,
                        cancelled_orders=len(self.portfolio.orders),
                        region=self.config.cloud_region,
                    )
            except Exception as exc:
                from .security_guard import redact_secrets

                self.last_reconciliation_clean = False
                if not self.risk_guardian.kill_switch_latched:
                    self.risk_guardian.trigger_kill_switch("KALSHI_REST_RECONCILIATION_ERROR", ts_ns)
                    self.notifier.send_kill_switch_alert(
                        reason=f"KALSHI_REST_RECONCILIATION_ERROR: {redact_secrets(str(exc))[:120]}",
                        equity_usd=self.portfolio.snapshot_equity(ts_ns, bus=self.bus, persist=False).total_equity_usd,
                        cancelled_orders=len(self.portfolio.orders),
                        region=self.config.cloud_region,
                    )
        eq = self.portfolio.snapshot_equity(ts_ns, bus=self.bus, persist=True)
        scorecard = self.lip_strategy.build_dmm_scorecard(bus=self.bus)
        if send_digest:
            self.notifier.send_dmm_scorecard_digest(scorecard, region=self.config.cloud_region)
        self.maintenance_cycles += 1
        return {
            "maintenance_cycles": self.maintenance_cycles,
            "recycled_orders_staged": len(recycled),
            "total_equity_usd": eq.total_equity_usd,
            "dmm_ready": scorecard.dmm_application_ready,
        }

    def status_snapshot(self) -> Dict[str, Any]:
        """Health & telemetry payload served on `/api/cloud-status` and Docker `HEALTHCHECK`."""
        now_ns = monotonic_epoch_ns()
        eq = self.portfolio.snapshot_equity(now_ns, bus=self.bus, persist=False)
        scorecard = self.lip_strategy.build_dmm_scorecard(bus=self.bus)
        from .security_guard import sanitize_cloud_region

        clean_reg = sanitize_cloud_region(self.config.cloud_region)
        return {
            "healthy": (
                (not self.risk_guardian.kill_switch_latched)
                and (not self.is_shutdown)
                and self.last_reconciliation_clean
            ),
            "last_reconciliation_clean": self.last_reconciliation_clean,
            "mode": self.config.mode.value,
            "cloud_region": clean_reg,
            "uptime_sec": round(max(0.0, time.time() - self.started_epoch_sec), 2),
            "events_processed": self.bus.events_processed,
            "sequence_gaps": len(self.bus.sequence_gaps),
            "kill_switch_latched": self.risk_guardian.kill_switch_latched,
            "kill_switch_reason": self.risk_guardian.kill_switch_reason,
            "order_group_id": self.order_group_id,
            "recovered_positions_on_boot": self.recovered_positions_count,
            "recovered_orders_on_boot": self.recovered_orders_count,
            "active_resting_orders": len(self.risk_guardian.active_orders()),
            "equity_usd": round(eq.total_equity_usd, 4),
            "available_cash_usd": round(eq.available_cash_usd, 4),
            "discord_alerts_sent": self.notifier.delivered_count,
            "discord_dry_run": self.notifier.dry_run,
            "custom_pods_enabled": bool(self.config.enable_custom_pods),
            "custom_pods_loaded_count": len(self.custom_pods),
            "custom_pods_error_count": (
                len(self.custom_pod_discovery.errors) + sum(ad.error_count for ad in self.custom_pods)
                if self.custom_pod_discovery is not None
                else 0
            ),
            "custom_pods_loaded_ids": [ad.strategy_id for ad in self.custom_pods],
            "ssh_cockpit_tunnel_cmd": f"ssh -N -L {self.config.bind_port}:127.0.0.1:{self.config.bind_port} ubuntu@<us-east-1-ip>",
            "dmm_scorecard": {
                "two_sided_uptime_pct": scorecard.two_sided_uptime_pct,
                "queue_shielded_quote_pct": scorecard.queue_shielded_quote_pct,
                "total_maker_fills": scorecard.total_maker_fills,
                "est_cumulative_lip_usd": scorecard.est_cumulative_lip_usd,
                "est_cumulative_rebates_usd": scorecard.est_cumulative_rebates_usd,
                "dmm_application_ready": scorecard.dmm_application_ready,
            },
        }

    def graceful_shutdown(
        self,
        reason: str = "CONTAINER_SIGTERM_DRAIN",
        *,
        close_store: bool = True,
    ) -> Dict[str, Any]:
        """Cancels all resting maker quotes, flushes Parquet ticks, and closes SQLite WAL."""
        if self.is_shutdown:
            if close_store and not self._store_closed:
                self.store.close()
                self._store_closed = True
            return {"already_shutdown": True, "cancelled_orders": 0}
        now_ns = monotonic_epoch_ns()
        cancelled = self.risk_guardian.cancel_all(pair_id=None, now_ns=now_ns, reason=reason)
        flushed_path: Optional[Path] = None
        try:
            flushed_path = self.recorder.flush()
            scorecard = self.lip_strategy.build_dmm_scorecard(bus=self.bus)
            self.notifier.send_dmm_scorecard_digest(
                scorecard, region=f"{self.config.cloud_region} [SHUTDOWN]"
            )
        except Exception:
            pass
        finally:
            self.is_shutdown = True
            if close_store and not self._store_closed:
                self.store.close()
                self._store_closed = True
        return {
            "already_shutdown": False,
            "cancelled_orders": cancelled,
            "parquet_flushed": str(flushed_path) if flushed_path else None,
        }

    async def run_live_forever(
        self,
        kalshi_key_id: str,
        kalshi_private_pem: Any,
    ) -> None:
        """Runs 24/7 concurrent Kalshi/Polymarket WebSockets + periodic maintenance loop."""
        import asyncio
        from .live_oracles import LiveOraclePoller

        private_cb = (
            self.inner_broker.ingest_private_ws_frame
            if isinstance(self.inner_broker, KalshiOrderManager)
            else None
        )
        channels = (
            ("orderbook_delta", "trade", "fill", "user_orders", "order_group_updates")
            if private_cb is not None
            else ("orderbook_delta", "trade")
        )
        ingestor = LiveIngestorSupervisor(
            pairs=self.pairs,
            bus=self.bus,
            recorder=self.recorder,
            single_markets=self.instruments,
            kalshi_channels=channels,
            private_ws_callback=private_cb,
            kalshi_client=(
                self.inner_broker.client
                if isinstance(self.inner_broker, KalshiOrderManager)
                else None
            ),
        )
        oracle_poller = LiveOraclePoller(bus=self.bus, recorder=self.recorder)
        station_map = {
            "KMDW": inst.market_id
            for inst in self.instruments
            if "CHI" in inst.market_id.upper()
        }
        crypto_inst = next(
            (inst for inst in self.instruments if "BTC" in inst.market_id.upper()),
            None,
        )
        ws_url = (
            KalshiEnvironment.PROD.ws_url
            if self.config.mode == CloudDaemonMode.KALSHI_LIVE_CANARY
            else (
                KalshiEnvironment.DEMO.ws_url
                if self.config.mode == CloudDaemonMode.KALSHI_DEMO
                else KalshiEnvironment.PROD.ws_url
            )
        )

        async def _maintenance_loop() -> None:
            last_digest = time.monotonic()
            while not self.is_shutdown and not self.stop_requested:
                await asyncio.sleep(self.config.maintenance_interval_sec)
                now_mono = time.monotonic()
                due_digest = (now_mono - last_digest) >= self.config.digest_interval_sec
                if due_digest:
                    last_digest = now_mono
                self.run_maintenance_tick(send_digest=due_digest)

        tasks = [
            ingestor.run_live_websockets(
                kalshi_key_id=kalshi_key_id,
                kalshi_private_pem=kalshi_private_pem,
                kalshi_ws_url=ws_url,
            ),
            oracle_poller.run_live_oracles(
                station_to_pair=station_map or None,
                crypto_pair_id=crypto_inst.market_id if crypto_inst is not None else None,
                crypto_strike=95_000.0 if crypto_inst is not None else None,
            ),
            _maintenance_loop(),
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            self.graceful_shutdown(reason="LIVE_LOOP_EXIT", close_store=False)


def build_default_cloud_status_snapshot(
    bankroll_usd: float = 2_500.0,
    cloud_region: str = "us-east-1",
    mode: str = "SHADOW_PAPER",
    *,
    enable_custom_pods: bool = False,
    custom_pods_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Deterministic self-test snapshot for `/api/cloud-status` and `run_cockpit.py cloud-daemon --check`."""
    import tempfile

    try:
        parsed_mode = CloudDaemonMode(mode.strip().upper())
    except ValueError:
        parsed_mode = CloudDaemonMode.SHADOW_PAPER
    # Never trigger live network calls in default status preview
    if parsed_mode != CloudDaemonMode.SHADOW_PAPER:
        parsed_mode = CloudDaemonMode.SHADOW_PAPER

    with tempfile.TemporaryDirectory() as tmp:
        cfg = CloudDaemonConfig(
            mode=parsed_mode,
            cloud_region=cloud_region.strip() or "us-east-1",
            bankroll_usd=max(50.0, float(bankroll_usd)),
            db_path=Path(tmp) / "cloud_check.db",
            ticks_dir=Path(tmp) / "ticks",
            enable_custom_pods=bool(enable_custom_pods),
            custom_pods_dir=Path(custom_pods_dir) if custom_pods_dir is not None else None,
        )
        daemon = CloudTraderDaemon(cfg)
        try:
            daemon.run_maintenance_tick(send_digest=True)
            snap = daemon.status_snapshot()
            snap["recent_discord_embeds"] = list(daemon.notifier.outbox)
            return snap
        finally:
            daemon.graceful_shutdown(reason="SNAPSHOT_CHECK_DONE")
