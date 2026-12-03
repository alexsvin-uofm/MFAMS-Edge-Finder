# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // ADVERSARIAL CYBERSECURITY TEST SUITE       ·░▒▓ ║
# ║ ──── Host/CSRF/CSWSH · Anti-Withdrawal · RSA/PEM · SSRF · FastCore   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Adversarial Application Security & Real-Money Protection Tests (`Port 8000`):
  1. DNS Rebinding (`Host`), Browser `CSRF` (`Origin` / `Sec-Fetch-Site`), and Cross-Site
     WebSocket Hijacking (`CSWSH`) rejection before `ws.accept()`.
  2. Constant-time `hmac.compare_digest` `MFAMS_COCKPIT_API_TOKEN` (`X-MFAMS-Token` & `Bearer`)
     enforcement across REST & WebSocket while keeping `/api/healthz` probe unauthenticated.
  3. Hard `PermissionError` refusal to bind `0.0.0.0` on bare metal without a `>= 24`-char token.
  4. Transport-layer Kalshi anti-withdrawal allowlist (`validate_kalshi_subpath` blocking
     `/withdraw`, `/transfer`, `/ach`, `/api_keys`, and `..` path traversal BEFORE key signing),
     `RSA >= 2048`-bit enforcement, secret redaction (`__repr__`, `KalshiApiError`, `redact_secrets`),
     and `TLSv1.2+` `CERT_REQUIRED` no-redirect `open_hardened_https`.
  5. Discord webhook & outbound SSRF blocks (`169.254.169.254`, `http://`, untrusted hosts),
     zero external CDN leaks / CSV formula-injection defense in `ui/index.html`, `FastDeciCentBook`
     `NaN`/`Inf`/`i64::MAX` guards, and `run_cockpit.py security-audit --json`.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import ssl
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple
import unittest
from unittest.mock import patch
import urllib.request

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import edge_finder
from edge_finder.bus import UnifiedEventBus
from edge_finder.discord_notifier import DiscordAlertNotifier
from edge_finder.fastcore_bridge import FastDeciCentBook
from edge_finder.kalshi_executor import (
    KalshiApiError,
    KalshiEnvironment,
    KalshiExecutionClient,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.risk_guardian import RiskGuardian
from edge_finder.security_guard import (
    assert_safe_bind_host,
    build_hardened_ssl_context,
    load_and_audit_private_key,
    open_hardened_https,
    redact_mapping,
    redact_secrets,
    run_security_posture_audit,
    validate_api_identifier,
    validate_discord_webhook_url,
    validate_kalshi_subpath,
)
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore, PortfolioLedger
import run_cockpit


def _generate_ed25519_pem() -> bytes:
    priv = ed25519.Ed25519PrivateKey.generate()
    return priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


class TestCockpitHttpAndWebSocketSecurity(unittest.TestCase):
    """Tests DNS rebinding, CSRF, CSWSH, constant-time API token auth, and CSP headers."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "sec_test.db"
        self.ledger = LedgerStore(self.db_path)
        self.bus = UnifiedEventBus()
        self.portfolio = PortfolioLedger(self.ledger, initial_cash_usd=2_500.0)
        self.sim_broker = SimulatedBroker(bus=self.bus, portfolio=self.portfolio)
        self.guardian = RiskGuardian(
            inner_broker=self.sim_broker,
            bus=self.bus,
            portfolio=self.portfolio,
        )
        self.repo_root = Path(__file__).resolve().parent.parent
        self.ui_html = self.repo_root / "ui" / "index.html"
        self.app = create_cockpit_app(
            bus=self.bus,
            ledger=self.ledger,
            ui_html_path=self.ui_html,
            portfolio=self.portfolio,
            risk_guardian=self.guardian,
        )

    def tearDown(self) -> None:
        self.ledger.close()
        self._tmp.cleanup()

    def test_dns_rebinding_host_header_blocked_on_http_and_ws(self) -> None:
        client = TestClient(self.app)
        for route in ("/api/state", "/api/security-status", "/api/healthz"):
            r = client.get(route, headers={"Host": "evil.rebind.attacker:8000"})
            self.assertEqual(r.status_code, 403)
            self.assertIn("DNS rebinding", r.json()["error"])

        r_post = client.post("/api/kill-switch", headers={"Host": "attacker.local"})
        self.assertEqual(r_post.status_code, 403)

        with self.assertRaises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"Host": "evil.rebind.attacker"}):
                pass

    def test_csrf_and_cswsh_origin_and_sec_fetch_site_shields(self) -> None:
        client = TestClient(self.app)

        # Cross-origin POST from malicious webpage -> 403 BEFORE reaching kill-switch handler!
        r_evil_orig = client.post(
            "/api/kill-switch",
            headers={"Origin": "https://evil-phishing.example"},
        )
        self.assertEqual(r_evil_orig.status_code, 403)
        self.assertFalse(self.guardian.kill_switch_latched)

        # Sandboxed iframe `Origin: null` -> 403
        r_null_orig = client.post("/api/discord-test", headers={"Origin": "null"})
        self.assertEqual(r_null_orig.status_code, 403)

        # Browser `Sec-Fetch-Site: cross-site` simple POST -> 403
        r_sec_site = client.post(
            "/api/kill-switch",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(r_sec_site.status_code, 403)
        self.assertFalse(self.guardian.kill_switch_latched)

        # Cross-Site WebSocket Hijacking (`CSWSH`) -> rejected with 1008 policy violation
        with self.assertRaises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"Origin": "https://evil.example"}):
                pass

        with self.assertRaises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"Sec-Fetch-Site": "cross-site"}):
                pass

        # Legitimate same-origin browser request succeeds
        r_legit = client.post(
            "/api/discord-test",
            headers={
                "Origin": "http://127.0.0.1:8000",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        self.assertEqual(r_legit.status_code, 200)

    def test_constant_time_api_token_auth_and_healthz_exemption(self) -> None:
        strong_tok = "mfams_live_canary_secret_token_2026_abcd"
        with patch.dict(os.environ, {"MFAMS_COCKPIT_API_TOKEN": strong_tok}, clear=False):
            client = TestClient(self.app)

            # Liveness probe stays 200 without credentials so Docker never restart-loops
            r_hz = client.get("/api/healthz")
            self.assertEqual(r_hz.status_code, 200)
            self.assertTrue(r_hz.json()["ok"])

            # Unauthenticated or wrong-token API calls return 401
            self.assertEqual(client.get("/api/state").status_code, 401)
            self.assertEqual(
                client.get("/api/state", headers={"X-MFAMS-Token": "wrong_token"}).status_code,
                401,
            )
            self.assertEqual(client.post("/api/kill-switch").status_code, 401)

            # Valid X-MFAMS-Token and Bearer token both succeed
            self.assertEqual(
                client.get("/api/state", headers={"X-MFAMS-Token": strong_tok}).status_code,
                200,
            )
            self.assertEqual(
                client.get(
                    "/api/security-status",
                    headers={"Authorization": f"Bearer {strong_tok}"},
                ).status_code,
                200,
            )

            # WebSocket requires token when configured
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/ws"):
                    pass
            with client.websocket_connect(f"/ws?token={strong_tok}") as ws:
                first_msg = json.loads(ws.receive_text())
                self.assertEqual(first_msg["type"], "STATE_SNAPSHOT")
                self.assertIn("markets", first_msg)

    def test_security_headers_no_cdn_leak_and_ui_csv_formula_guard(self) -> None:
        client = TestClient(self.app)
        r = client.get("/api/state")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertIn("frame-ancestors 'none'", r.headers.get("Content-Security-Policy", ""))
        self.assertIn("no-store", r.headers.get("Cache-Control", ""))

        html = self.ui_html.read_text(encoding="utf-8")
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertIn("function safeCsvField(", html)
        self.assertIn("function cockpitFetch(", html)
        all_ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(all_ids), len(set(all_ids)))


class TestKalshiAntiWithdrawalKeyHygieneAndSsrf(unittest.TestCase):
    """Tests anti-withdrawal Kalshi subpath allowlist, RSA/PEM checks, SSRF, and FastCore bounds."""

    def test_kalshi_anti_withdrawal_and_path_traversal_blocked_before_signing(self) -> None:
        pem = _generate_ed25519_pem()
        transport_calls = []

        def _fake_transport(
            method: str, url: str, headers: Dict[str, str], body: Optional[bytes]
        ) -> Tuple[int, Dict[str, Any]]:
            transport_calls.append((method, url))
            return 200, {"balance": 250000}

        client = KalshiExecutionClient(
            api_key_id="kalshi-prod-key-987654",
            private_key_pem=pem,
            env=KalshiEnvironment.DEMO,
            transport=_fake_transport,
        )

        # Verify __repr__ redacts key material and truncates key ID
        rep = repr(client)
        self.assertIn("[REDACTED]", rep)
        self.assertNotIn("987654", rep)

        # Every non-trading / withdrawal / transfer / key-management / traversal path MUST fail!
        forbidden_calls = [
            ("POST", "/portfolio/withdrawals"),
            ("POST", "/portfolio/transfers"),
            ("POST", "/portfolio/ach_transfers"),
            ("POST", "/portfolio/crypto/withdraw"),
            ("GET", "/account/api_keys"),
            ("DELETE", "/portfolio/events/orders/../../withdrawals"),
            ("GET", "/markets/KXBTC..%2Fwithdraw/orderbook"),
        ]
        for method, bad_subpath in forbidden_calls:
            with self.assertRaises((PermissionError, ValueError), msg=f"Failed to block {method} {bad_subpath}"):
                client._request(method, bad_subpath)

        # Zero network calls were ever made during blocked attempts!
        self.assertEqual(len(transport_calls), 0)

        with self.assertRaises(ValueError):
            client.cancel_order("../portfolio/withdrawals")
        with self.assertRaises(ValueError):
            validate_api_identifier("ord/../../evil", "order_id")

        # Allowed trading read (`GET /portfolio/balance`) succeeds cleanly
        bal = client._request("GET", "/portfolio/balance")
        self.assertEqual(bal["balance"], 250000)
        self.assertEqual(len(transport_calls), 1)

        # Verify KalshiApiError scrubs sensitive fields
        err = KalshiApiError(
            401,
            "/trade-api/v2/portfolio/balance",
            {
                "kalshi-access-signature": "super_secret_sig_value",
                "detail": "Webhook https://discord.com/api/webhooks/123456/secretTokenXYZ987 failed",
            },
        )
        self.assertNotIn("super_secret_sig_value", str(err))
        self.assertNotIn("secretTokenXYZ987", str(err))

    def test_weak_rsa_key_and_oversized_pem_rejected(self) -> None:
        weak_rsa = rsa.generate_private_key(public_exponent=65537, key_size=1024)
        weak_pem = weak_rsa.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        with self.assertRaises(ValueError):
            load_and_audit_private_key(weak_pem)

        with self.assertRaises(ValueError):
            load_and_audit_private_key(b"A" * 20_000)

    def test_ssrf_tls_context_and_secret_redaction_guards(self) -> None:
        # AWS IMDSv1/v2 & untrusted webhook SSRF blocked
        for bad_url in (
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            "https://169.254.169.254/api/webhooks/123/abc",
            "http://discord.com/api/webhooks/123/abc",
            "https://evil.example/api/webhooks/123/abc",
            "https://discord.com/api/webhooks/123/abc?redirect=http://127.0.0.1",
        ):
            with self.assertRaises(ValueError, msg=f"Webhook SSRF not blocked: {bad_url}"):
                validate_discord_webhook_url(bad_url)
            with self.assertRaises(ValueError):
                DiscordAlertNotifier(webhook_url=bad_url)

        # Valid Discord webhook accepted & redacted in repr/redact_secrets
        valid_wh = "https://discord.com/api/webhooks/1234567890/AbCdEfGhIjKlMnOpQrStUvWxYz_123"
        dn = DiscordAlertNotifier(webhook_url=valid_wh, dry_run=True)
        self.assertNotIn("AbCdEfGhIjKlMnOpQrStUvWxYz_123", repr(dn))
        scrubbed = redact_secrets(
            f"Err on {valid_wh} with Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 "
            "and -----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBgkqhkiG\n-----END PRIVATE KEY-----"
        )
        self.assertNotIn("AbCdEfGhIjKlMnOpQrStUvWxYz_123", scrubbed)
        self.assertNotIn("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", scrubbed)
        self.assertNotIn("MIIEvAIBADANBgkqhkiG", scrubbed)
        self.assertEqual(redact_mapping({"api_secret": "topsecret"})["api_secret"], "[REDACTED]")

        # Hardened HTTPS blocks plaintext HTTP, IMDS IPs, and unpinned hosts before opening socket
        ctx = build_hardened_ssl_context()
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertGreaterEqual(ctx.minimum_version, ssl.TLSVersion.TLSv1_2)

        with self.assertRaises(PermissionError):
            open_hardened_https(urllib.request.Request("http://external-api.kalshi.com/trade-api/v2"))
        with self.assertRaises(PermissionError):
            open_hardened_https(urllib.request.Request("https://169.254.169.254/latest/meta-data"))
        with self.assertRaises(PermissionError):
            open_hardened_https(
                urllib.request.Request("https://evil.example/steal"),
                allowed_hosts={"external-api.kalshi.com"},
            )

    def test_bind_host_lock_fastcore_bounds_and_security_audit_cli(self) -> None:
        with patch.dict(
            os.environ,
            {"MFAMS_COCKPIT_API_TOKEN": "", "MFAMS_UI_API_TOKEN": "", "MFAMS_API_TOKEN": "", "MFAMS_IN_DOCKER": "0"},
            clear=False,
        ):
            assert_safe_bind_host("127.0.0.1")
            assert_safe_bind_host("localhost")
            if not Path("/.dockerenv").exists():
                with self.assertRaises(PermissionError):
                    assert_safe_bind_host("0.0.0.0")

        with patch.dict(os.environ, {"MFAMS_COCKPIT_API_TOKEN": "token_with_more_than_twenty_four_chars_ok"}, clear=False):
            assert_safe_bind_host("0.0.0.0", live_money_enabled=True)

        # FastDeciCentBook rejects NaN/Inf sizes, sequence-overflow freeze, and invalid snapshot seq without KeyError
        book = FastDeciCentBook("PAIR-SEC", "KALSHI")
        book.apply_snapshot([(48.0, 100.0)], [(52.0, 100.0)], seq=10, exchange_ts_ms=1000, recv_ns=1000)
        with self.assertRaises(ValueError):
            book.apply_delta(True, 48.0, float("nan"), False, 11, 1001, 1001)
        with self.assertRaises(ValueError):
            book.apply_delta(True, 48.0, float("inf"), False, 11, 1001, 1001)
        with self.assertRaises(RuntimeError):
            book.apply_delta(True, 48.0, 10.0, False, (1 << 63) - 1, 1001, 1001)

        book.apply_snapshot([(49.0, 50.0)], [(51.0, 50.0)], seq=-1, exchange_ts_ms=1002, recv_ns=1002)
        self.assertFalse(book.synced)
        self.assertIsNone(book.best_yes_bid())
        self.assertIsNone(book.best_yes_ask())

        # Preserve exact 227-symbol public export invariant AND verify `security-audit --json` CLI
        self.assertEqual(len(edge_finder.__all__), 227)
        with patch.dict(os.environ, {"KALSHI_ALLOW_LIVE_MONEY": "false", "DISCORD_WEBHOOK_URL": ""}, clear=False):
            audit = run_security_posture_audit()
            self.assertTrue(audit["overall_secure"])
            self.assertTrue(audit["anti_withdrawal_allowlist_active"])
            self.assertTrue(audit["dockerignore_present"])
            self.assertTrue(audit["gitignore_env_wildcards_covered"])

            buf = io.StringIO()
            with patch.object(sys, "argv", ["run_cockpit.py", "security-audit", "--json"]):
                with redirect_stdout(buf):
                    run_cockpit.main()
            parsed_cli = json.loads(buf.getvalue())
            json.dumps(parsed_cli, allow_nan=False)
            self.assertTrue(parsed_cli["overall_secure"])


if __name__ == "__main__":
    unittest.main()
