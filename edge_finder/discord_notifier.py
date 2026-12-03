# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // DISCORD WEBHOOK TELEMETRY & P0 KILL ALERT ·░▒▓ ║
# ║ ──── Priority Token Bucket · Rich Embeds · Offline Outbox Capture    ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Priority-Partitioned Discord Webhook Alerting & Telemetry Digest Client.

WHY THIS MATTERS FOR UNATTENDED 24/7 CLOUD TRADING
--------------------------------------------------
When `CloudTraderDaemon` runs headless in `us-east-1` (`Ashburn, VA`) while the
team is in class or asleep:
  1. **Discord Rate-Limit Starvation Guard**: Discord enforces a strict `30 requests / 60s`
     per-webhook ceiling. A naive notifier sending 35 individual fill messages during an
     NCAAB game-end sweep gets HTTP 429 blocked right before `RiskGuardian` tries to send
     a `KILL_SWITCH` alert!
  2. **`P0_CRITICAL` Emergency Reserve**: `DiscordAlertNotifier` enforces a `25 tokens / 60s`
     rolling token bucket and reserves `5` emergency tokens strictly for `AlertSeverity.P0_CRITICAL`
     (kill switch, sequence gap, daily drawdown breach, daemon crash).
  3. **Zero-Network Dry-Run & Test Capture**: When `webhook_url` is empty or `dry_run=True`,
     formatted Discord JSON payloads are appended to `outbox` in memory so unit tests and
     Cockpit UI previews verify exact embed formatting without external HTTP calls.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Deque, Dict, List, Optional

from .lip_rebate_maker import MarketMakerApplicationScorecard
from .models import FillRecord


class AlertSeverity(IntEnum):
    """Priority tiers governing Discord token-bucket admission."""
    P0_CRITICAL = 0   # Kill switch, seq gap, drawdown halt (always uses full 25/60s pool + @here)
    P1_WARNING = 1    # VPIN toxic quote pull, stale oracle breaker (reserves 5 tokens for P0)
    P2_INFO = 2       # Maker/complete-set fills, daily DMM/LIP scorecard (reserves 8 tokens)


# Discord Embed decimal colors
COLOR_CRITICAL_RED = 0xEF4444
COLOR_WARNING_AMBER = 0xF59E0B
COLOR_FILL_EMERALD = 0x10B981
COLOR_DIGEST_INDIGO = 0x6366F1


@dataclass(frozen=True)
class DiscordAlertResult:
    """Delivery outcome for a single Discord webhook dispatch."""
    delivered: bool
    dry_run: bool
    throttled: bool
    status_code: int
    severity: AlertSeverity
    title: str
    payload: Dict[str, Any]
    error: str = ""


class DiscordAlertNotifier:
    """
    Rate-limit-safe Discord Webhook dispatcher supporting sync (`urllib`) and async (`httpx`)
    delivery plus deterministic in-memory `outbox` capture.
    """

    WINDOW_SEC = 60.0
    MAX_TOKENS_PER_MINUTE = 25
    RESERVE_BY_SEVERITY = {
        AlertSeverity.P0_CRITICAL: 0,
        AlertSeverity.P1_WARNING: 5,
        AlertSeverity.P2_INFO: 8,
    }

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        *,
        dry_run: Optional[bool] = None,
        username: str = "MFAMS Edge Finder // us-east-1",
        max_outbox: int = 100,
    ) -> None:
        resolved_url = (
            webhook_url
            if webhook_url is not None
            else os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
        )
        from .security_guard import validate_discord_webhook_url

        self.webhook_url: str = validate_discord_webhook_url(resolved_url)
        self.dry_run: bool = bool(dry_run) if dry_run is not None else (not bool(self.webhook_url))
        self.username: str = username
        self.outbox: Deque[Dict[str, Any]] = deque(maxlen=max(10, int(max_outbox)))
        self._sent_timestamps_sec: Deque[float] = deque()
        self.delivered_count: int = 0
        self.throttled_count: int = 0
        self.failed_count: int = 0

    def __repr__(self) -> str:
        return f"<DiscordAlertNotifier dry_run={self.dry_run} webhook=[REDACTED]>"

    def _prune_window(self, now_sec: float) -> None:
        cutoff = now_sec - self.WINDOW_SEC
        while self._sent_timestamps_sec and self._sent_timestamps_sec[0] < cutoff:
            self._sent_timestamps_sec.popleft()

    def can_send(self, severity: AlertSeverity, now_sec: Optional[float] = None) -> bool:
        t_now = float(now_sec if now_sec is not None else time.monotonic())
        self._prune_window(t_now)
        used = len(self._sent_timestamps_sec)
        remaining = self.MAX_TOKENS_PER_MINUTE - used
        reserve = self.RESERVE_BY_SEVERITY[severity]
        return remaining > reserve

    def build_embed_payload(
        self,
        *,
        severity: AlertSeverity,
        title: str,
        description: str,
        fields: Optional[List[Dict[str, Any]]] = None,
        footer_text: str = "MFAMS Edge Finder v3.1 · Kalshi CFTC DCM",
        timestamp_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        color_map = {
            AlertSeverity.P0_CRITICAL: COLOR_CRITICAL_RED,
            AlertSeverity.P1_WARNING: COLOR_WARNING_AMBER,
            AlertSeverity.P2_INFO: COLOR_FILL_EMERALD,
        }
        ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
        content_ping = "@here **CRITICAL DESK ALERT**" if severity == AlertSeverity.P0_CRITICAL else ""
        embed: Dict[str, Any] = {
            "title": title,
            "description": description,
            "color": color_map.get(severity, COLOR_DIGEST_INDIGO),
            "timestamp": ts,
            "footer": {"text": footer_text},
        }
        if fields:
            embed["fields"] = fields
        return {
            "username": self.username,
            "content": content_ping,
            "embeds": [embed],
        }

    def send_payload_sync(
        self,
        payload: Dict[str, Any],
        severity: AlertSeverity = AlertSeverity.P2_INFO,
        now_sec: Optional[float] = None,
        timeout_sec: float = 4.0,
    ) -> DiscordAlertResult:
        """Dispatches `payload` synchronously (or captures to `outbox` in `dry_run` mode)."""
        t_now = float(now_sec if now_sec is not None else time.monotonic())
        title = str((payload.get("embeds") or [{}])[0].get("title", "Alert"))

        if not self.can_send(severity, now_sec=t_now):
            self.throttled_count += 1
            return DiscordAlertResult(
                delivered=False,
                dry_run=self.dry_run,
                throttled=True,
                status_code=429,
                severity=severity,
                title=title,
                payload=payload,
                error="LOCAL_PRIORITY_BUCKET_THROTTLED",
            )

        self._sent_timestamps_sec.append(t_now)
        self.outbox.append(payload)

        if self.dry_run or not self.webhook_url:
            self.delivered_count += 1
            return DiscordAlertResult(
                delivered=True,
                dry_run=True,
                throttled=False,
                status_code=204,
                severity=severity,
                title=title,
                payload=payload,
            )

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.webhook_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "MFAMS-Edge-Finder/3.1",
            },
            method="POST",
        )
        from .security_guard import ALLOWED_DISCORD_HOSTS, open_hardened_https, redact_secrets

        try:
            code, _ = open_hardened_https(
                req,
                timeout_sec=timeout_sec,
                max_bytes=65_536,
                allowed_hosts=ALLOWED_DISCORD_HOSTS,
            )
            self.delivered_count += 1
            return DiscordAlertResult(
                delivered=200 <= code < 300,
                dry_run=False,
                throttled=False,
                status_code=code,
                severity=severity,
                title=title,
                payload=payload,
            )
        except urllib.error.HTTPError as exc:
            self.failed_count += 1
            return DiscordAlertResult(
                delivered=False,
                dry_run=False,
                throttled=(exc.code == 429),
                status_code=int(exc.code),
                severity=severity,
                title=title,
                payload=payload,
                error=f"HTTP_{exc.code}",
            )
        except Exception as exc:
            self.failed_count += 1
            return DiscordAlertResult(
                delivered=False,
                dry_run=False,
                throttled=False,
                status_code=0,
                severity=severity,
                title=title,
                payload=payload,
                error=redact_secrets(str(exc)),
            )

    async def send_payload_async(
        self,
        payload: Dict[str, Any],
        severity: AlertSeverity = AlertSeverity.P2_INFO,
        now_sec: Optional[float] = None,
        timeout_sec: float = 4.0,
    ) -> DiscordAlertResult:
        """Async non-blocking Discord webhook dispatch via `httpx.AsyncClient`."""
        t_now = float(now_sec if now_sec is not None else time.monotonic())
        title = str((payload.get("embeds") or [{}])[0].get("title", "Alert"))

        if not self.can_send(severity, now_sec=t_now):
            self.throttled_count += 1
            return DiscordAlertResult(
                delivered=False,
                dry_run=self.dry_run,
                throttled=True,
                status_code=429,
                severity=severity,
                title=title,
                payload=payload,
                error="LOCAL_PRIORITY_BUCKET_THROTTLED",
            )

        self._sent_timestamps_sec.append(t_now)
        self.outbox.append(payload)

        if self.dry_run or not self.webhook_url:
            self.delivered_count += 1
            return DiscordAlertResult(
                delivered=True,
                dry_run=True,
                throttled=False,
                status_code=204,
                severity=severity,
                title=title,
                payload=payload,
            )

        import httpx
        from .security_guard import build_hardened_ssl_context, redact_secrets

        try:
            async with httpx.AsyncClient(
                timeout=timeout_sec,
                follow_redirects=False,
                verify=build_hardened_ssl_context(),
            ) as client:
                resp = await client.post(self.webhook_url, json=payload)
            ok = 200 <= resp.status_code < 300
            if ok:
                self.delivered_count += 1
            else:
                self.failed_count += 1
            return DiscordAlertResult(
                delivered=ok,
                dry_run=False,
                throttled=(resp.status_code == 429),
                status_code=int(resp.status_code),
                severity=severity,
                title=title,
                payload=payload,
                error="" if ok else f"HTTP_{resp.status_code}",
            )
        except Exception as exc:
            self.failed_count += 1
            return DiscordAlertResult(
                delivered=False,
                dry_run=False,
                throttled=False,
                status_code=0,
                severity=severity,
                title=title,
                payload=payload,
                error=redact_secrets(str(exc)),
            )

    # ── HIGH-LEVEL TYPED DESK ALERTS ──

    def send_kill_switch_alert(
        self,
        reason: str,
        equity_usd: float,
        cancelled_orders: int,
        region: str = "us-east-1",
        now_sec: Optional[float] = None,
    ) -> DiscordAlertResult:
        payload = self.build_embed_payload(
            severity=AlertSeverity.P0_CRITICAL,
            title="🚨 KILL SWITCH LATCHED — ALL QUOTES PULLED",
            description=f"`RiskGuardian` halted active quoting in `{region}` due to **`{reason}`**.",
            fields=[
                {"name": "Portfolio Equity", "value": f"`${equity_usd:,.2f}`", "inline": True},
                {"name": "Orders Cancelled", "value": f"`{cancelled_orders}`", "inline": True},
                {"name": "Region", "value": f"`{region}`", "inline": True},
            ],
        )
        return self.send_payload_sync(payload, severity=AlertSeverity.P0_CRITICAL, now_sec=now_sec)

    def send_vpin_toxicity_alert(
        self,
        pair_id: str,
        vpin: float,
        vpin_cdf: float,
        action: str,
        now_sec: Optional[float] = None,
    ) -> DiscordAlertResult:
        payload = self.build_embed_payload(
            severity=AlertSeverity.P1_WARNING,
            title=f"⚠️ VPIN Toxic Flow Shield — {pair_id}",
            description=f"Flow toxicity crossed threshold -> action **`{action}`**.",
            fields=[
                {"name": "Raw VPIN", "value": f"`{vpin:.4f}`", "inline": True},
                {"name": "VPIN CDF", "value": f"`{vpin_cdf:.2%}`", "inline": True},
                {"name": "Action", "value": f"`{action}`", "inline": True},
            ],
        )
        return self.send_payload_sync(payload, severity=AlertSeverity.P1_WARNING, now_sec=now_sec)

    def send_fill_alert(
        self,
        fill: FillRecord,
        lip_hourly_usd: float = 0.0,
        now_sec: Optional[float] = None,
    ) -> DiscordAlertResult:
        payload = self.build_embed_payload(
            severity=AlertSeverity.P2_INFO,
            title=f"✅ {fill.liquidity_role.value} FILL — {fill.pair_id}",
            description=(
                f"`{fill.action.value} {fill.contracts}x {fill.side.value} @ {fill.fill_price_cents:.1f}c` "
                f"(`{fill.strategy_id}`)"
            ),
            fields=[
                {"name": "Realized PnL Delta", "value": f"`{fill.realized_pnl_delta_usd:+.4f} USD`", "inline": True},
                {"name": "Exchange Fee", "value": f"`${fill.fee_usd:.4f}`", "inline": True},
                {"name": "Est. LIP Run-Rate", "value": f"`${lip_hourly_usd:.2f}/hr`", "inline": True},
            ],
        )
        return self.send_payload_sync(payload, severity=AlertSeverity.P2_INFO, now_sec=now_sec)

    def send_dmm_scorecard_digest(
        self,
        scorecard: MarketMakerApplicationScorecard,
        region: str = "us-east-1",
        now_sec: Optional[float] = None,
    ) -> DiscordAlertResult:
        payload = self.build_embed_payload(
            severity=AlertSeverity.P2_INFO,
            title=f"📊 Kalshi LIP & DMM Scorecard Digest ({region})",
            description=scorecard.readiness_notes,
            fields=[
                {"name": "2-Sided Uptime", "value": f"`{scorecard.two_sided_uptime_pct:.1f}%`", "inline": True},
                {"name": "Queue-Shielded", "value": f"`{scorecard.queue_shielded_quote_pct:.1f}%`", "inline": True},
                {"name": "Maker Fills", "value": f"`{scorecard.total_maker_fills} ({scorecard.total_contracts_filled}c)`", "inline": True},
                {"name": "+10s / +5m Markout", "value": f"`{scorecard.mean_markout_10s_cents:+.2f}c / {scorecard.mean_markout_5m_cents:+.2f}c`", "inline": True},
                {"name": "LIP + CLIFF Credits", "value": f"`${scorecard.est_cumulative_lip_usd + scorecard.est_cumulative_rebates_usd:+.4f}`", "inline": True},
                {"name": "Total Net PnL", "value": f"`${scorecard.net_realized_plus_mtm_pnl_usd:+.4f}`", "inline": True},
            ],
        )
        payload["embeds"][0]["color"] = COLOR_DIGEST_INDIGO
        return self.send_payload_sync(payload, severity=AlertSeverity.P2_INFO, now_sec=now_sec)
