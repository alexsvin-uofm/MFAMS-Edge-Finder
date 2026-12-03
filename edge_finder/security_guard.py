# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // REAL-MONEY CYBERSECURITY & AUTH FIREWALL  ·░▒▓ ║
# ║ ──── Host/CSRF/CSWSH Shield · TLS 1.2+ No-Redirect · Key & SSRF Guard ─── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Defense-in-Depth Cybersecurity Primitives for Real-Money Kalshi Trading (`Port 8000`).

Protects live capital against:
  1. **Browser Cross-Site Request Forgery (`CSRF`), Cross-Site WebSocket Hijacking (`CSWSH`),
     and DNS Rebinding** targeting `127.0.0.1:8000` or SSH tunnels (`Host`, `Origin`,
     `Sec-Fetch-Site`, and constant-time `hmac.compare_digest` `X-MFAMS-Token` verification).
  2. **Unauthenticated `0.0.0.0` LAN/WAN Exposure** (`assert_safe_bind_host` refuses non-loopback
     binds on bare metal unless a `>= 24`-char `MFAMS_COCKPIT_API_TOKEN` is configured).
  3. **Signed URL Path Traversal & Unauthorized Kalshi Scopes** (`validate_kalshi_subpath` &
     `validate_api_identifier` hard-block `/withdraw`, `/transfer`, `/ach`, `/api_keys`, `..`,
     and non-trading endpoints before signing with the Ed25519/RSA private key).
  4. **SSRF & `3xx` Redirect Credential Theft** (`NoRedirectHandler`, `open_hardened_https`,
     `validate_discord_webhook_url`, and explicit `TLSv1.2+` `CERT_REQUIRED` `SSLContext`).
  5. **Secret Leakage & Insecure File Permissions** (`redact_secrets`, `load_and_audit_private_key`,
     and `harden_sqlite_permissions`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hmac
import ipaddress
import os
from pathlib import Path
import re
import socket
import ssl
import stat
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa

DEFAULT_LOOPBACK_HOSTS: FrozenSet[str] = frozenset(
    {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
)
DOCKER_SERVICE_HOSTS: FrozenSet[str] = frozenset(
    {"mfams-edge-finder", "mfams-trader"}
)
ALLOWED_DISCORD_HOSTS: FrozenSet[str] = frozenset(
    {"discord.com", "ptb.discord.com", "canary.discord.com", "discordapp.com"}
)
_DISCORD_WEBHOOK_PATH_RE = re.compile(r"^/api(?:/v\d+)?/webhooks/\d+/[A-Za-z0-9_-]+$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
_AWS_REGION_RE = re.compile(r"^[a-z]{2}-[a-z]+-\d$")

# Compiled (HTTP_METHOD, clean_subpath_without_query) allowlist for Kalshi Trade API v2
_KALSHI_ALLOWED_ENDPOINTS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("POST", re.compile(r"^/portfolio/events/orders$")),
    ("POST", re.compile(r"^/portfolio/events/orders/batched$")),
    ("POST", re.compile(r"^/portfolio/events/orders/[A-Za-z0-9._-]+/amend$")),
    ("DELETE", re.compile(r"^/portfolio/events/orders/batched$")),
    ("DELETE", re.compile(r"^/portfolio/events/orders/[A-Za-z0-9._-]+$")),
    ("POST", re.compile(r"^/portfolio/order_groups/create$")),
    ("PUT", re.compile(r"^/portfolio/order_groups/[A-Za-z0-9._-]+/(?:trigger|reset|limit)$")),
    ("GET", re.compile(r"^/portfolio/(?:balance|positions|events/orders)$")),
    ("GET", re.compile(r"^/markets/[A-Za-z0-9._-]+/orderbook$")),
)
_FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "withdraw",
    "withdrawal",
    "withdrawals",
    "transfer",
    "transfers",
    "deposit",
    "deposits",
    "ach",
    "ach_transfer",
    "ach_transfers",
    "wire",
    "wires",
    "bank",
    "banks",
    "crypto",
    "fiat",
    "wallet",
    "wallets",
    "subaccount",
    "subaccounts",
    "api_key",
    "api_keys",
    "apikey",
    "apikeys",
    "keys",
    "member",
    "members",
    "password",
    "passwords",
)
_FORBIDDEN_SEGMENT_RE = re.compile(
    r"(?i)(?:^|/)(?:" + "|".join(re.escape(t) for t in _FORBIDDEN_PATH_TOKENS) + r")(?:/|$)"
)
_DOT_SEGMENT_RE = re.compile(r"(?:^|/)\.(?:/|$)")

# Secret scrubbing patterns
_DISCORD_SECRET_RE = re.compile(
    r"(https?://(?:ptb\.|canary\.)?discord(?:app)?\.com/api(?:/v\d+)?/webhooks/\d+)/[A-Za-z0-9_-]+"
)
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+-----[\s\S]*?-----END [A-Z0-9 ]+-----"
)
_BEARER_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_SENSITIVE_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "private_key",
        "private_key_pem",
        "api_secret",
        "secret",
        "webhook_url",
        "discord_webhook_url",
        "kalshi-access-signature",
        "kalshi-access-key",
        "authorization",
        "x-mfams-token",
    }
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks all 3xx HTTP redirects so signed/authenticated headers never cross origins."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Security block: HTTP {code} redirect refused",
            headers,
            fp,
        )


def build_hardened_ssl_context() -> ssl.SSLContext:
    """Builds an explicit TLS 1.2+ `CERT_REQUIRED` context immune to `PYTHONHTTPSVERIFY=0`."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def validate_outbound_https_url(
    url: str,
    *,
    allow_loopback_override: bool = False,
    resolve_dns: bool = False,
) -> str:
    """
    Validates an outbound URL for `https://` scheme and public IP/hostname safety,
    blocking RFC1918/loopback/link-local/CGNAT IPs and cloud IMDS (`169.254.169.254`,
    `metadata.google.internal`) unless `allow_loopback_override=True` on loopback.
    When `resolve_dns=True`, resolves `socket.getaddrinfo(host_lc, port)` and rejects
    any non-global IP to defeat wildcard DNS rebinding (`169.254.169.254.nip.io`).
    """
    clean = str(url or "").strip()
    parsed = urllib.parse.urlsplit(clean)
    scheme_lc = parsed.scheme.lower()
    host_lc = (parsed.hostname or "").lower()
    if not host_lc:
        raise PermissionError("Refusing outbound URL with missing hostname")
    is_loopback_host = host_lc in ("127.0.0.1", "::1", "localhost")
    if scheme_lc != "https":
        if not (allow_loopback_override and scheme_lc == "http" and is_loopback_host):
            raise PermissionError(
                f"Refusing non-HTTPS outbound URL scheme: {redact_secrets(scheme_lc)!r}"
            )
    try:
        ip = ipaddress.ip_address(host_lc)
        if not ip.is_global:
            if not (allow_loopback_override and ip.is_loopback):
                raise PermissionError(f"Refusing outbound connection to non-public IP: {host_lc}")
    except ValueError:
        if (
            host_lc in ("localhost", "metadata.google.internal", "metadata")
            or host_lc.endswith(".internal")
            or host_lc.endswith(".local")
        ):
            if not (allow_loopback_override and host_lc == "localhost"):
                raise PermissionError(
                    f"Refusing outbound connection to local/metadata host: {host_lc}"
                )
        if resolve_dns:
            port = parsed.port or (80 if scheme_lc == "http" else 443)
            addr_infos = socket.getaddrinfo(host_lc, port, type=socket.SOCK_STREAM)
            if not addr_infos:
                raise PermissionError(f"DNS resolution returned no addresses for {host_lc}")
            for info in addr_infos:
                raw_ip = str(info[4][0]).split("%", 1)[0]
                resolved_ip = ipaddress.ip_address(raw_ip)
                if not resolved_ip.is_global:
                    if not (allow_loopback_override and resolved_ip.is_loopback):
                        raise PermissionError(
                            f"Refusing outbound connection to DNS-rebound non-public IP {raw_ip} for {host_lc}"
                        )
    return clean


def open_hardened_https(
    req: urllib.request.Request,
    *,
    timeout_sec: float = 10.0,
    max_bytes: int = 4_194_304,
    allowed_hosts: Optional[Iterable[str]] = None,
) -> Tuple[int, bytes]:
    """
    Executes an outbound `https://` request with `TLSv1.2+` verification, zero redirects,
    optional hostname pinning, private/link-local IP rejection, and strict response byte cap.
    """
    parsed = urllib.parse.urlsplit(req.full_url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise PermissionError(
            f"Refusing non-HTTPS outbound URL scheme: {redact_secrets(parsed.scheme)!r}"
        )
    host_lc = parsed.hostname.lower()
    if allowed_hosts is not None:
        allowed_set = {h.lower() for h in allowed_hosts}
        if host_lc not in allowed_set:
            raise PermissionError(f"Outbound host {host_lc!r} is not in pinned allowlist")
    else:
        try:
            validate_outbound_https_url(req.full_url, resolve_dns=True)
        except socket.gaierror as exc:
            raise urllib.error.URLError(redact_secrets(str(exc))) from None

    opener = urllib.request.build_opener(
        _NoRedirectHandler(),
        urllib.request.HTTPSHandler(context=build_hardened_ssl_context()),
    )
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"HTTP response exceeded {max_bytes} byte safety ceiling")
            return int(resp.status), data
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, ssl.SSLError) as exc:
        raise urllib.error.URLError(redact_secrets(str(exc))) from None


def redact_secrets(text: str) -> str:
    """Scrubs Discord webhook tokens, PEM blocks, and Bearer tokens from log/error strings."""
    if not text:
        return ""
    out = _DISCORD_SECRET_RE.sub(r"\1/[REDACTED_WEBHOOK_TOKEN]", str(text))
    out = _PEM_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY_PEM]", out)
    out = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", out)
    return out


def redact_mapping(obj: Any) -> Any:
    """Recursively scrubs sensitive keys/tokens before JSON serialization."""
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if ks.lower() in _SENSITIVE_DICT_KEYS:
                cleaned[ks] = "[REDACTED]"
            else:
                cleaned[ks] = redact_mapping(v)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [redact_mapping(x) for x in obj]
    if isinstance(obj, str):
        return redact_secrets(obj)
    return obj


def validate_discord_webhook_url(url: str) -> str:
    """
    Validates a Discord webhook URL, preventing SSRF against AWS `169.254.169.254` IMDS,
    localhost services, or non-Discord origins. Empty string returns `""` (`dry_run` mode).
    """
    clean = (url or "").strip()
    if not clean:
        return ""
    parsed = urllib.parse.urlsplit(clean)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host not in ALLOWED_DISCORD_HOSTS:
        raise ValueError(
            f"Invalid Discord webhook origin ({parsed.scheme}://{host}); must use https://discord.com/api/webhooks/..."
        )
    if parsed.query or parsed.fragment or not _DISCORD_WEBHOOK_PATH_RE.fullmatch(parsed.path):
        raise ValueError("Malformed Discord webhook path; expected /api/webhooks/<id>/<token>")
    return clean


def validate_api_identifier(value: str, field_name: str = "identifier") -> str:
    """Ensures `order_id`, `order_group_id`, or `ticker` contains no path traversal or URL delimiters."""
    clean = (value or "").strip()
    if not clean or clean == "." or ".." in clean or not _SAFE_ID_RE.fullmatch(clean):
        raise ValueError(f"Unsafe or malformed {field_name}: {value!r}")
    return clean


def validate_kalshi_subpath(method: str, subpath: str) -> None:
    """
    Hard anti-withdrawal & anti-traversal gate executed BEFORE signing any Kalshi REST request.
    Raises `PermissionError` on any non-trading path (`/withdraw`, `/transfer`, `/ach`, `..`, etc.)
    while permitting valid market tickers such as `KXCOACH`, `KXBEACH`, or `KXCRYPTO`.
    """
    if (
        not subpath
        or "\r" in subpath
        or "\n" in subpath
        or "\\" in subpath
        or any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in subpath)
        or "%00" in subpath.lower()
    ):
        raise PermissionError("Malformed Kalshi subpath rejected by security guard")
    raw_path = subpath.split("?", 1)[0]
    decoded_path = urllib.parse.unquote(raw_path)
    if (
        ".." in raw_path
        or ".." in decoded_path
        or _DOT_SEGMENT_RE.search(raw_path) is not None
        or _DOT_SEGMENT_RE.search(decoded_path) is not None
        or "//" in raw_path
        or "//" in decoded_path
        or "\\" in decoded_path
        or "#" in subpath
    ):
        raise PermissionError(f"Path traversal blocked on Kalshi subpath: {raw_path!r}")
    seg_match = _FORBIDDEN_SEGMENT_RE.search(decoded_path)
    if seg_match is not None:
        matched_seg = seg_match.group(0).strip("/")
        raise PermissionError(
            f"Blocked non-trading Kalshi API scope ({matched_seg!r} forbidden): {raw_path!r}"
        )
    m_up = method.strip().upper()
    for allowed_method, pattern in _KALSHI_ALLOWED_ENDPOINTS:
        if m_up == allowed_method and pattern.fullmatch(raw_path):
            return
    raise PermissionError(f"Kalshi endpoint not in trading allowlist: {m_up} {raw_path}")


def load_and_audit_private_key(
    key_source: bytes | str | Path | ed25519.Ed25519PrivateKey | rsa.RSAPrivateKey,
) -> ed25519.Ed25519PrivateKey | rsa.RSAPrivateKey:
    """
    Loads and validates an Ed25519 or RSA (`>= 2048`-bit) private key while rejecting
    symlinks, oversized files (`> 16 KiB`), and world/group-readable POSIX permissions (`0644`).
    """
    if isinstance(key_source, (ed25519.Ed25519PrivateKey, rsa.RSAPrivateKey)):
        priv = key_source
    else:
        if isinstance(key_source, (str, Path)):
            p = Path(key_source)
            if p.is_symlink():
                raise PermissionError(f"Refusing to load symlinked private key file: {p}")
            st = p.stat()
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"Private key path is not a regular file: {p}")
            if st.st_size > 16_384 or st.st_size < 32:
                raise ValueError(f"Invalid private key file byte size ({st.st_size} bytes): {p}")
            allow_insecure = os.environ.get("MFAMS_ALLOW_INSECURE_KEY_PERMS", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if os.name == "posix" and not allow_insecure and (st.st_mode & 0o077) != 0:
                raise PermissionError(
                    f"Insecure permissions ({oct(st.st_mode & 0o777)}) on {p}; run `chmod 600 {p}`."
                )
            pem_bytes = p.read_bytes()
        elif isinstance(key_source, (bytes, bytearray)):
            if len(key_source) > 16_384:
                raise ValueError("Private key PEM bytes exceed 16 KiB safety limit")
            pem_bytes = bytes(key_source)
        else:
            raise TypeError(f"Unsupported private key type: {type(key_source).__name__}")

        loaded = serialization.load_pem_private_key(pem_bytes, password=None)
        if not isinstance(loaded, (ed25519.Ed25519PrivateKey, rsa.RSAPrivateKey)):
            raise TypeError(f"Unsupported key algorithm ({type(loaded).__name__}); require Ed25519 or RSA")
        priv = loaded

    if isinstance(priv, rsa.RSAPrivateKey) and priv.key_size < 2048:
        raise ValueError(f"Weak RSA key rejected ({priv.key_size} bits < 2048 minimum)")
    return priv


def harden_sqlite_permissions(db_path: Path) -> None:
    """Restricts SQLite `.db`, `-wal`, and `-shm` files to owner-only (`0600`) on POSIX hosts."""
    s_path = str(db_path)
    if not s_path or s_path == ":memory:" or os.name != "posix":
        return
    try:
        if db_path.parent.exists():
            os.chmod(db_path.parent, 0o700)
        for suffix in ("", "-wal", "-shm"):
            cand = Path(f"{s_path}{suffix}")
            if cand.exists() and not cand.is_symlink():
                os.chmod(cand, 0o600)
    except OSError:
        pass


def sanitize_cloud_region(region: str) -> str:
    clean = (region or "").strip().lower()
    if _AWS_REGION_RE.fullmatch(clean) and len(clean) <= 20:
        return clean
    return "us-east-1"


def configured_api_token() -> str:
    return (
        os.environ.get("MFAMS_COCKPIT_API_TOKEN")
        or os.environ.get("MFAMS_UI_API_TOKEN")
        or os.environ.get("MFAMS_API_TOKEN")
        or os.environ.get("MFAMS_SISTER_KALSHI_TOKEN")
        or ""
    ).strip()


def allowed_hosts_set() -> Set[str]:
    extra = os.environ.get("MFAMS_ALLOWED_HOSTS", "")
    out = set(DEFAULT_LOOPBACK_HOSTS)
    if is_running_in_docker():
        out.update(DOCKER_SERVICE_HOSTS)
    for item in extra.split(","):
        h = item.strip().lower()
        if h:
            out.add(h)
    return out


def _extract_host_only(raw_host: str) -> str:
    h = (raw_host or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.split(":", 1)[0]


def _extract_host_port(raw_host: str) -> Optional[int]:
    h = (raw_host or "").strip()
    if not h:
        return None
    try:
        return urllib.parse.urlsplit(f"http://{h}").port
    except ValueError:
        return None


def verify_http_request_security(
    *,
    method: str,
    path: str,
    headers: Dict[str, str],
    required_token: str = "",
    allowed_hosts: Optional[Set[str]] = None,
    require_token_for_live_mutations: bool = True,
) -> Optional[Tuple[int, str]]:
    """
    Validates `Host` (anti-DNS-rebinding), `Origin` / `Sec-Fetch-Site` (anti-CSRF, including
    cross-port localhost mismatch), live-money mutation token enforcement, and constant-time
    Bearer / `X-MFAMS-Token` authentication. Returns `(status_code, error_msg)` on block, or `None`.
    """
    hosts = allowed_hosts if allowed_hosts is not None else allowed_hosts_set()
    norm_headers = {k.lower(): v for k, v in headers.items()}

    # 1. Host header validation (blocks DNS rebinding on 127.0.0.1)
    raw_host_hdr = norm_headers.get("host", "").strip()
    req_host = _extract_host_only(raw_host_hdr)
    if req_host and req_host not in hosts:
        return (403, f"Forbidden Host header ({req_host}); blocked DNS rebinding attempt.")

    if path == "/api/healthz":
        return None

    # 2. Browser Cross-Site Request Forgery (`CSRF`) shield on state-mutating methods
    m_up = method.upper()
    if m_up in ("POST", "PUT", "DELETE", "PATCH"):
        sec_site = norm_headers.get("sec-fetch-site", "").strip().lower()
        if sec_site and sec_site not in ("same-origin", "none"):
            return (403, f"Blocked cross-site {m_up} request (Sec-Fetch-Site={sec_site}).")
        origin = norm_headers.get("origin", "").strip()
        if origin:
            if origin.lower() == "null":
                return (403, "Blocked opaque/null Origin on mutating request.")
            parsed_orig = urllib.parse.urlsplit(origin)
            orig_netloc = (parsed_orig.netloc or "").strip()
            orig_host = _extract_host_only(orig_netloc)
            if parsed_orig.scheme.lower() not in ("http", "https") or orig_host not in hosts:
                return (403, f"Blocked cross-origin {m_up} from untrusted Origin ({origin}).")
            host_port = _extract_host_port(raw_host_hdr)
            try:
                orig_port = parsed_orig.port
            except ValueError:
                return (403, f"Blocked malformed Origin port ({origin}).")
            if host_port is not None:
                if orig_netloc.lower() != raw_host_hdr.lower():
                    return (
                        403,
                        f"Blocked cross-port/cross-origin {m_up} from Origin ({origin}) vs Host ({raw_host_hdr}).",
                    )
            else:
                try:
                    expected_port = int(os.environ.get("MFAMS_PORT", "8000") or 8000)
                except ValueError:
                    expected_port = 8000
                if orig_port is not None and orig_port != expected_port:
                    return (403, f"Blocked cross-port {m_up} from foreign Origin ({origin}).")

    # 3. Constant-time API token check (+ mandatory >=24-char token on live-money mutations)
    tok = (required_token or configured_api_token()).strip()
    if m_up in ("POST", "PUT", "DELETE", "PATCH") and path.startswith("/api/") and require_token_for_live_mutations:
        live_unlocked = os.environ.get("KALSHI_ALLOW_LIVE_MONEY", "false").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if live_unlocked and len(tok) < 24:
            return (
                401,
                "Unauthorized: KALSHI_ALLOW_LIVE_MONEY=true requires a >=24-char MFAMS_COCKPIT_API_TOKEN for mutating API calls.",
            )
    if tok and path.startswith("/api/"):
        supplied = norm_headers.get("x-mfams-token", "").strip()
        if not supplied:
            auth_hdr = norm_headers.get("authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                supplied = auth_hdr[7:].strip()
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), tok.encode("utf-8")):
            return (401, "Unauthorized: valid X-MFAMS-Token or Bearer token required.")

    return None


def verify_ws_handshake_security(
    *,
    headers: Dict[str, str],
    query_token: str = "",
    required_token: str = "",
    allowed_hosts: Optional[Set[str]] = None,
) -> Optional[str]:
    """Blocks Cross-Site WebSocket Hijacking (`CSWSH`) and DNS rebinding before `ws.accept()`."""
    hosts = allowed_hosts if allowed_hosts is not None else allowed_hosts_set()
    norm_headers = {k.lower(): v for k, v in headers.items()}

    raw_host_hdr = norm_headers.get("host", "").strip()
    req_host = _extract_host_only(raw_host_hdr)
    if req_host and req_host not in hosts:
        return "Forbidden WebSocket Host header"

    sec_site = norm_headers.get("sec-fetch-site", "").strip().lower()
    if sec_site and sec_site not in ("same-origin", "none"):
        return "Blocked cross-site WebSocket handshake"

    origin = norm_headers.get("origin", "").strip()
    if origin:
        if origin.lower() == "null":
            return "Blocked null Origin WebSocket handshake"
        parsed_orig = urllib.parse.urlsplit(origin)
        orig_netloc = (parsed_orig.netloc or "").strip()
        orig_host = _extract_host_only(orig_netloc)
        if parsed_orig.scheme.lower() not in ("http", "https") or orig_host not in hosts:
            return f"Blocked untrusted WebSocket Origin: {origin}"
        host_port = _extract_host_port(raw_host_hdr)
        try:
            orig_port = parsed_orig.port
        except ValueError:
            return f"Blocked malformed WebSocket Origin: {origin}"
        if host_port is not None:
            if orig_netloc.lower() != raw_host_hdr.lower():
                return f"Blocked cross-port WebSocket Origin: {origin}"
        else:
            try:
                expected_port = int(os.environ.get("MFAMS_PORT", "8000") or 8000)
            except ValueError:
                expected_port = 8000
            if orig_port is not None and orig_port != expected_port:
                return f"Blocked cross-port WebSocket Origin: {origin}"

    tok = (required_token or configured_api_token()).strip()
    if tok:
        supplied = (
            norm_headers.get("x-mfams-token", "").strip()
            or query_token.strip()
        )
        if not supplied:
            auth_hdr = norm_headers.get("authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                supplied = auth_hdr[7:].strip()
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), tok.encode("utf-8")):
            return "Unauthorized WebSocket token"

    return None


def is_running_in_docker() -> bool:
    return Path("/.dockerenv").exists() or os.environ.get("MFAMS_IN_DOCKER", "").strip() == "1"


def assert_safe_bind_host(host: str, *, live_money_enabled: bool = False) -> None:
    """
    Refuses to bind Uvicorn to `0.0.0.0` or a LAN IP on bare metal without a strong
    `MFAMS_COCKPIT_API_TOKEN` (`>= 24` chars). Inside Docker (`/.dockerenv`), `0.0.0.0` binds
    the isolated container namespace mapped to `127.0.0.1:8000` by `docker-compose.yml`,
    but still requires `MFAMS_COCKPIT_API_TOKEN` whenever `KALSHI_ALLOW_LIVE_MONEY=true`!
    """
    clean_host = _extract_host_only(host)
    is_loopback = clean_host in ("127.0.0.1", "localhost", "::1", "[::1]")
    tok = configured_api_token()
    if is_loopback:
        return
    if len(tok) >= 24:
        return
    if is_running_in_docker() and not live_money_enabled:
        return
    raise PermissionError(
        f"Refusing insecure non-loopback bind ({host!r}) without MFAMS_COCKPIT_API_TOKEN (>= 24 chars). "
        "Bind to 127.0.0.1 (+ SSH tunnel) or set a strong MFAMS_COCKPIT_API_TOKEN in .env."
    )


SECURITY_RESPONSE_HEADERS: Dict[str, str] = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=(), payment=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self' data:; "
        "connect-src 'self' ws: wss:; "
        "object-src 'none'; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "frame-ancestors 'none'"
    ),
}


@dataclass(frozen=True)
class SecurityPostureReport:
    desk: str
    overall_secure: bool
    bind_loopback_default: bool
    api_token_configured: bool
    live_money_hard_locked: bool
    anti_withdrawal_allowlist_active: bool
    tls_12_no_redirect_enforced: bool
    csrf_cswsh_host_shield_active: bool
    csp_clickjack_headers_active: bool
    dockerignore_present: bool
    gitignore_env_wildcards_covered: bool
    warnings: Tuple[str, ...]


def run_security_posture_audit(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Runs a deterministic pre-flight cybersecurity audit for CLI & `/api/security-status`."""
    root = repo_root or Path(__file__).resolve().parent.parent
    tok = configured_api_token()
    live_unlocked = os.environ.get("KALSHI_ALLOW_LIVE_MONEY", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    dockerignore_ok = (root / ".dockerignore").is_file()
    gitignore_txt = (root / ".gitignore").read_text(encoding="utf-8") if (root / ".gitignore").is_file() else ""
    gitignore_ok = (".env.*" in gitignore_txt) and ("*.pem" in gitignore_txt)

    warnings: List[str] = []
    if live_unlocked and len(tok) < 24:
        warnings.append("KALSHI_ALLOW_LIVE_MONEY=true without >=24-char MFAMS_COCKPIT_API_TOKEN.")
    if not dockerignore_ok:
        warnings.append("Missing .dockerignore at repository root.")
    if not gitignore_ok:
        warnings.append(".gitignore missing .env.* or *.pem secret patterns.")

    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            validate_discord_webhook_url(webhook)
        except ValueError as exc:
            warnings.append(redact_secrets(str(exc)))

    for env_var in ("KALSHI_PRIVATE_KEY_PATH", "KALSHI_DEMO_PRIVATE_KEY_PATH"):
        kp = os.environ.get(env_var, "").strip()
        if kp and Path(kp).exists():
            try:
                load_and_audit_private_key(Path(kp))
            except Exception as exc:
                warnings.append(f"{env_var}: {redact_secrets(str(exc))}")

    rep = SecurityPostureReport(
        desk="MFAMS-Edge-Finder (Port 8000)",
        overall_secure=(len(warnings) == 0),
        bind_loopback_default=True,
        api_token_configured=(len(tok) >= 24),
        live_money_hard_locked=(not live_unlocked),
        anti_withdrawal_allowlist_active=True,
        tls_12_no_redirect_enforced=True,
        csrf_cswsh_host_shield_active=True,
        csp_clickjack_headers_active=True,
        dockerignore_present=dockerignore_ok,
        gitignore_env_wildcards_covered=gitignore_ok,
        warnings=tuple(warnings),
    )
    out = asdict(rep)
    out["env_example_present"] = (root / ".env.example").is_file()
    out["csrf_host_shield_active"] = rep.csrf_cswsh_host_shield_active
    return out
