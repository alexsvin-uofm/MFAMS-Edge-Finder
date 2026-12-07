# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // AL-07 CAUSAL TELEMETRY & AL-02 CASCADES  ·░▒▓ ║
# ║ ──── FAA ATCSCC · GOES-East · crt.sh · CFTC 40.2 · Liq Cascades    ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Keyless Causal Telemetry (`AL-07`) & Crypto Liquidation Cascade (`AL-02`) Engines.

Implements two zero-API-key institutional telemetry modules:

1. **`AL-07` Four "Weird Causal Telemetry" Undiscovered Niches**:
   - **FAA ATCSCC Hub Ground-Stop XML Parser** (`FaaAtcsccGroundStopParser`):
     Parses `nasstatus.faa.gov` airport status XML, computes hub-weighted ground-stop /
     GDP / closure severity, and emits an `18h`-lead `KXTSA` passenger drop adjustment.
   - **NOAA GOES-East 5-Min Cloud-Shadow / Irradiance Peak Detector**
     (`NoaaGoesIrradiancePeakDetector`):
     Monitors satellite cloud optical depth (`COD`) and clear-sky vs. observed solar
     irradiance over `KXHIGH*` runway GPS coordinates (`KMDW`, `KNYC`, `KMIA`, `KAUS`,
     `KLAX`) to detect `25m`-lead early daily high-temperature stalls.
   - **SSL Certificate Transparency (`crt.sh`) & Package Registry Launch Watcher**
     (`CertTransparencyLaunchWatcher`):
     Parses `crt.sh` JSON entries and optional PyPI/npm package metadata for target
     tech/AI domains, deduplicates wildcard and infrastructure noise, and emits
     launch-readiness signals.
   - **CFTC Self-Certification Filing Watcher (`cftc.gov`)**
     (`CftcSelfCertFilingWatcher`):
     Parses CFTC Rule 40.2 product self-certification RSS/Atom XML or HTML tables for
     new `KalshiEX` filings to trigger Day-1 new-category alerts.

2. **`AL-02` Crypto Liquidation Cascade Telemetry (`CryptoLiquidationCascadeEngine`)**:
   - Aggregates Binance Futures `@forceOrder` forced-liquidation prints and Hyperliquid
     on-chain liquidation clusters.
   - Tracks rolling `long_liq_usd`, `short_liq_usd`, cascade velocity (`USD/sec`), and
     distance (bps) to the nearest Hyperliquid liquidation band.
   - Emits both a `KXBTC15M` directional cascade signal and a pre-emptive
     `PULL_QUOTES` / `WIDEN_SPREAD` toxicity directive for passive market makers.

All network pollers reuse `edge_finder.security_guard` (`open_hardened_https` +
`validate_outbound_https_url`) with explicit TLS 1.2+ verification, zero redirects,
pinned hostname allowlists, and strict response byte caps.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
import json
import math
import re
from typing import (
    Any,
    Awaitable,
    Callable,
    Deque,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .security_guard import open_hardened_https, validate_outbound_https_url


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & ALLOWLISTED PUBLIC ENDPOINTS (KEYLESS)
# ══════════════════════════════════════════════════════════════════════════════

FAA_NASSTATUS_XML_URL = "https://nasstatus.faa.gov/api/airport-status-information"
NOAA_GOES_EAST_BASE_URL = "https://cdn.star.nesdis.noaa.gov/GOES16/ABI/CONUS"
CRT_SH_API_TEMPLATE = "https://crt.sh/?q=%25.{domain}&output=json"
CFTC_RULE402_FILINGS_URL = (
    "https://www.cftc.gov/IndustryOversight/IndustryFilings/TradingOrganizations"
)
BINANCE_FORCE_ORDER_WS_URL = "wss://fstream.binance.com/ws/!forceOrder@arr"
HYPERLIQUID_INFO_API_URL = "https://api.hyperliquid.xyz/info"

ALLOWED_FAA_HOSTS: FrozenSet[str] = frozenset({"nasstatus.faa.gov"})
ALLOWED_GOES_HOSTS: FrozenSet[str] = frozenset(
    {"cdn.star.nesdis.noaa.gov", "noaa-goes16.s3.amazonaws.com"}
)
ALLOWED_CRT_SH_HOSTS: FrozenSet[str] = frozenset({"crt.sh"})
ALLOWED_REGISTRY_HOSTS: FrozenSet[str] = frozenset({"pypi.org", "registry.npmjs.org"})
ALLOWED_CFTC_HOSTS: FrozenSet[str] = frozenset({"www.cftc.gov", "cftc.gov"})
ALLOWED_HYPERLIQUID_HOSTS: FrozenSet[str] = frozenset({"api.hyperliquid.xyz"})

# Approximate share of daily US TSA throughput per major hub airport.
HUB_TSA_SHARE_WEIGHTS: Dict[str, float] = {
    "ATL": 0.056,
    "DFW": 0.044,
    "DEN": 0.043,
    "ORD": 0.042,
    "LAX": 0.041,
    "JFK": 0.034,
    "LAS": 0.032,
    "MCO": 0.031,
    "MIA": 0.029,
    "CLT": 0.029,
    "SEA": 0.028,
    "PHX": 0.027,
    "EWR": 0.027,
    "SFO": 0.027,
    "IAH": 0.025,
    "BOS": 0.024,
    "FLL": 0.021,
    "MSP": 0.020,
    "LGA": 0.019,
    "DTW": 0.019,
    "PHL": 0.017,
    "SLC": 0.016,
    "DCA": 0.015,
    "SAN": 0.015,
    "BWI": 0.015,
    "TPA": 0.014,
    "AUS": 0.013,
    "MDW": 0.013,
    "IAD": 0.013,
    "BNA": 0.013,
}

# Airport climate-station / runway GPS coordinates for Kalshi `KXHIGH*` contracts.
AIRPORT_RUNWAY_GPS: Dict[str, Tuple[float, float]] = {
    "KMDW": (41.7868, -87.7522),
    "KNYC": (40.7789, -73.9692),
    "KMIA": (25.7959, -80.2870),
    "KAUS": (30.1945, -97.6699),
    "KLAX": (33.9416, -118.4085),
}

DEFAULT_CERT_TARGET_DOMAINS: Tuple[str, ...] = (
    "openai.com",
    "anthropic.com",
    "apple.com",
    "google.com",
    "meta.com",
    "x.ai",
)

LAUNCH_SIGNAL_KEYWORDS: Tuple[str, ...] = (
    "launch",
    "release",
    "preview",
    "beta",
    "alpha",
    "gpt",
    "claude",
    "opus",
    "sonnet",
    "haiku",
    "sora",
    "codex",
    "agent",
    "model",
    "studio",
    "vision",
    "intelligence",
    "keynote",
    "announce",
    "ultra",
    "pro",
    "next",
    "live",
    "v2",
    "v3",
    "v4",
    "v5",
)

CERT_NOISE_TOKENS: FrozenSet[str] = frozenset(
    {
        "mail",
        "smtp",
        "imap",
        "pop",
        "mx",
        "autodiscover",
        "cpanel",
        "webmail",
        "vpn",
        "sso",
        "okta",
        "internal",
        "corp",
        "intranet",
        "jenkins",
        "metrics",
        "prometheus",
        "grafana",
        "ns1",
        "ns2",
        "cdn-edge",
        "dev-local",
        "staging-test",
    }
)

CFTC_CATEGORY_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("CRYPTO", ("bitcoin", "btc", "ethereum", "eth", "solana", "sol", "crypto", "doge", "xrp")),
    ("WEATHER", ("temperature", "high temp", "rainfall", "snowfall", "hurricane", "wind", "weather")),
    ("ECONOMICS", ("cpi", "inflation", "gdp", "payroll", "nonfarm", "fomc", "fed funds", "recession", "tariff")),
    ("POLITICS", ("election", "senate", "house", "president", "approval", "nominee", "congress", "governor")),
    ("TECH_AI", ("ai ", "artificial intelligence", "openai", "anthropic", "gpt", "claude", "iphone", "spacex", "starship")),
    ("SPORTS", ("nfl", "nba", "mlb", "nhl", "ncaa", "pga", "ufc", "tennis", "soccer", "championship", "super bowl")),
    ("CULTURE", ("oscar", "grammy", "billboard", "rotten tomatoes", "box office", "spotify", "movie", "album")),
    ("CLIMATE", ("arctic", "sea ice", "carbon", "emissions", "el nino", "la nina")),
)

_DURATION_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hr|hrs|hour|hours)", re.IGNORECASE)
_DURATION_MINS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes)", re.IGNORECASE)
_WEATHER_SEVERE_RE = re.compile(
    r"(?:thunderstorm|tstm|snow|ice|blizzard|hurricane|tornado|fog|low\s+ceilings|wind|wx|weather)",
    re.IGNORECASE,
)
_XML_UNSAFE_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$")
_KALSHI_DCM_RE = re.compile(r"\bkalshi(?:ex)?\b", re.IGNORECASE)
_RULE_402_RE = re.compile(r"(?:40\.2|self[-\s]?cert|product\s+cert)", re.IGNORECASE)


# ══════════════════════════════════════════════════════════════════════════════
# STRICT INPUT VALIDATION & SAFE XML HELPERS
# ══════════════════════════════════════════════════════════════════════════════


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    """Validates `value` as a finite real float, rejecting `bool`, `NaN`, and `Inf`."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")
    return out


def _require_int(
    value: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    """Validates `value` as an integer, rejecting `bool`, floats with decimals, `NaN`, and `Inf`."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be an exact integer, got {value!r}")
        out = int(value)
    elif isinstance(value, int):
        out = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or not re.fullmatch(r"[+-]?\d+", stripped):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        out = int(stripped)
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")
    return out


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _safe_parse_xml(xml_text: str, *, max_bytes: int = 2_097_152) -> ET.Element:
    """Parses XML while rejecting XXE / DTD entity expansion and oversized payloads."""
    clean = _require_nonempty_str(xml_text, "xml_text")
    raw_len = len(clean.encode("utf-8"))
    if raw_len > max_bytes:
        raise ValueError(f"XML payload exceeds {max_bytes} byte safety ceiling ({raw_len} bytes)")
    if _XML_UNSAFE_DTD_RE.search(clean):
        raise ValueError("Refusing XML payload containing DOCTYPE or ENTITY declarations")
    try:
        return ET.fromstring(clean)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed XML payload: {exc}") from exc


def _local_tag(tag: str) -> str:
    """Strips XML namespace URI (`{ns}Tag` -> `Tag`)."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _child_text(elem: ET.Element, tag_name: str) -> str:
    """Case-insensitive direct child text lookup ignoring XML namespaces."""
    target = tag_name.lower()
    for child in elem:
        if _local_tag(child.tag).lower() == target:
            return (child.text or "").strip()
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# AL-07 (1): FAA ATCSCC HUB GROUND-STOP XML PARSER -> KXTSA 18h-LEAD SIGNAL
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class FaaHubDisruption:
    """Normalized FAA ATCSCC airport ground-stop, GDP, closure, or delay event."""

    airport: str
    program_type: str
    reason: str
    avg_delay_minutes: float
    max_delay_minutes: float
    hub_tsa_share: float
    severity_score: float
    trend: str = ""


@dataclass(frozen=True)
class FaaTsaDropSignal:
    """18h-lead `KXTSA` passenger-drop adjustment derived from FAA ATCSCC XML."""

    update_time: str
    total_disruptions: int
    ground_stop_airports: Tuple[str, ...]
    ground_delay_airports: Tuple[str, ...]
    closure_airports: Tuple[str, ...]
    hub_severity_score: float
    baseline_tsa_passengers: float
    predicted_passenger_drop_pct: float
    predicted_passenger_drop_count: int
    adjusted_tsa_passengers: int
    lead_time_hours: float
    severity_tier: str
    disruptions: Tuple[FaaHubDisruption, ...]
    rationale: str


class FaaAtcsccGroundStopParser:
    """
    Deterministic parser for `nasstatus.faa.gov` ATCSCC XML feeds.

    Translates active hub ground stops, ground delay programs (GDPs), closures, and
    arrival/departure delays into an `18h`-lead `KXTSA` passenger throughput adjustment.
    """

    DEFAULT_HUB_SHARE = 0.008
    RIPPLE_MULTIPLIER = 1.15

    @staticmethod
    def parse_duration_minutes(text: str) -> float:
        """Parses FAA delay strings like `'1 hour and 15 minutes'` or `'45 minutes'`."""
        clean = str(text or "").strip()
        if not clean:
            return 0.0
        hours_match = _DURATION_HOURS_RE.search(clean)
        mins_match = _DURATION_MINS_RE.search(clean)
        total = 0.0
        if hours_match:
            total += float(hours_match.group(1)) * 60.0
        if mins_match:
            total += float(mins_match.group(1))
        if total > 0.0:
            return round(total, 2)
        numeric_match = re.fullmatch(r"\d+(?:\.\d+)?", clean)
        if numeric_match:
            return round(float(clean), 2)
        return 0.0

    @classmethod
    def _airport_impact_fraction(
        cls,
        program_type: str,
        reason: str,
        avg_delay_minutes: float,
    ) -> float:
        severe_wx = 1.25 if _WEATHER_SEVERE_RE.search(reason or "") else 1.0
        if program_type == "CLOSURE":
            base = 0.75
        elif program_type == "GROUND_STOP":
            base = 0.45 * severe_wx
        elif program_type == "GROUND_DELAY":
            base = min(0.40, (0.08 + 0.003 * max(0.0, avg_delay_minutes)) * severe_wx)
        else:
            base = min(0.25, (0.04 + 0.002 * max(0.0, avg_delay_minutes)) * severe_wx)
        return min(0.95, max(0.0, base))

    @classmethod
    def parse_xml(
        cls,
        xml_text: str,
        *,
        baseline_tsa_passengers: float = 2_500_000.0,
        hub_weights: Optional[Mapping[str, float]] = None,
    ) -> FaaTsaDropSignal:
        """Parses `nasstatus.faa.gov` XML and emits a `FaaTsaDropSignal`."""
        baseline = _require_finite_float(
            baseline_tsa_passengers, "baseline_tsa_passengers", min_val=100_000.0, max_val=10_000_000.0
        )
        weights = dict(HUB_TSA_SHARE_WEIGHTS)
        if hub_weights is not None:
            for k, v in hub_weights.items():
                weights[str(k).strip().upper()] = _require_finite_float(
                    v, f"hub_weights[{k}]", min_val=0.0, max_val=1.0
                )

        root = _safe_parse_xml(xml_text)
        update_time = _child_text(root, "Update_Time") or "UNKNOWN"

        disruptions: List[FaaHubDisruption] = []
        ground_stops: Set[str] = set()
        ground_delays: Set[str] = set()
        closures: Set[str] = set()
        airport_max_impact: Dict[str, Tuple[float, float]] = {}

        def _record(
            arpt_raw: str,
            program_type: str,
            reason: str,
            avg_min: float,
            max_min: float,
            trend: str = "",
        ) -> None:
            arpt = arpt_raw.strip().upper()
            if not arpt or not re.fullmatch(r"[A-Z0-9]{3,4}", arpt):
                return
            # Normalize K-prefixed 4-letter US ICAO codes to 3-letter FAA LID when present
            lid = arpt[1:] if len(arpt) == 4 and arpt.startswith("K") and arpt[1:] in weights else arpt
            share = float(weights.get(lid, cls.DEFAULT_HUB_SHARE))
            impact = cls._airport_impact_fraction(program_type, reason, avg_min)
            sev = round(min(100.0, share * impact * 400.0 * cls.RIPPLE_MULTIPLIER), 2)
            disruptions.append(
                FaaHubDisruption(
                    airport=lid,
                    program_type=program_type,
                    reason=reason or "Unspecified",
                    avg_delay_minutes=round(avg_min, 2),
                    max_delay_minutes=round(max_min, 2),
                    hub_tsa_share=round(share, 4),
                    severity_score=sev,
                    trend=trend,
                )
            )
            if program_type == "GROUND_STOP":
                ground_stops.add(lid)
            elif program_type == "GROUND_DELAY":
                ground_delays.add(lid)
            elif program_type == "CLOSURE":
                closures.add(lid)
            prev_share, prev_impact = airport_max_impact.get(lid, (share, 0.0))
            if impact > prev_impact:
                airport_max_impact[lid] = (prev_share, impact)

        for elem in root.iter():
            tag = _local_tag(elem.tag).lower()
            if tag == "program":
                arpt = _child_text(elem, "ARPT")
                reason = _child_text(elem, "Reason")
                _record(arpt, "GROUND_STOP", reason, 90.0, 120.0)
            elif tag == "ground_delay":
                arpt = _child_text(elem, "ARPT")
                reason = _child_text(elem, "Reason")
                avg_min = cls.parse_duration_minutes(_child_text(elem, "Avg"))
                max_min = max(avg_min, cls.parse_duration_minutes(_child_text(elem, "Max")))
                _record(arpt, "GROUND_DELAY", reason, avg_min, max_min)
            elif tag == "airport":
                arpt = _child_text(elem, "ARPT")
                reason = _child_text(elem, "Reason")
                if arpt:
                    _record(arpt, "CLOSURE", reason, 180.0, 240.0)
            elif tag == "delay":
                arpt = _child_text(elem, "ARPT")
                reason = _child_text(elem, "Reason")
                min_d = 0.0
                max_d = 0.0
                trend = ""
                for sub in elem:
                    if _local_tag(sub.tag).lower() == "arrival_departure":
                        min_d = cls.parse_duration_minutes(_child_text(sub, "Min"))
                        max_d = cls.parse_duration_minutes(_child_text(sub, "Max"))
                        trend = _child_text(sub, "Trend")
                avg_d = (min_d + max_d) / 2.0 if (min_d > 0.0 and max_d > 0.0) else max(min_d, max_d)
                if arpt:
                    _record(arpt, "ARRIVAL_DEPARTURE_DELAY", reason, avg_d, max(avg_d, max_d), trend)

        raw_drop_pct = sum(
            share * impact * cls.RIPPLE_MULTIPLIER for share, impact in airport_max_impact.values()
        )
        drop_pct = round(min(0.35, max(0.0, raw_drop_pct)), 5)
        drop_count = int(round(baseline * drop_pct))
        adjusted = max(0, int(round(baseline - drop_count)))
        hub_severity = round(min(100.0, drop_pct * 400.0), 2)

        if hub_severity < 5.0:
            tier = "NONE"
        elif hub_severity < 15.0:
            tier = "LOW"
        elif hub_severity < 35.0:
            tier = "MODERATE"
        elif hub_severity < 65.0:
            tier = "HIGH"
        else:
            tier = "EXTREME"

        rationale = (
            f"FAA ATCSCC ({update_time}): {len(disruptions)} active disruption(s) "
            f"[GS={len(ground_stops)}, GDP={len(ground_delays)}, Closures={len(closures)}]; "
            f"severity={hub_severity:.1f}/100 ({tier}) -> 18h-lead KXTSA adjustment "
            f"-{drop_pct * 100.0:.2f}% (-{drop_count:,} pax, est {adjusted:,})."
        )
        return FaaTsaDropSignal(
            update_time=update_time,
            total_disruptions=len(disruptions),
            ground_stop_airports=tuple(sorted(ground_stops)),
            ground_delay_airports=tuple(sorted(ground_delays)),
            closure_airports=tuple(sorted(closures)),
            hub_severity_score=hub_severity,
            baseline_tsa_passengers=round(baseline, 2),
            predicted_passenger_drop_pct=drop_pct,
            predicted_passenger_drop_count=drop_count,
            adjusted_tsa_passengers=adjusted,
            lead_time_hours=18.0,
            severity_tier=tier,
            disruptions=tuple(disruptions),
            rationale=rationale,
        )


# ══════════════════════════════════════════════════════════════════════════════
# AL-07 (2): NOAA GOES-EAST 5-MIN CLOUD-SHADOW / IRRADIANCE PEAK DETECTOR
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class GoesIrradianceSample:
    """Single 5-minute GOES-East cloud optical depth & irradiance reading over a runway."""

    timestamp_iso: str
    cloud_optical_depth: float
    clear_sky_irradiance_wm2: float
    observed_irradiance_wm2: float
    surface_temp_f: Optional[float] = None


@dataclass(frozen=True)
class GoesPeakStallSignal:
    """25m-lead `KXHIGH*` early daily high-temperature stall signal from GOES-East."""

    station_icao: str
    latitude: float
    longitude: float
    sample_count: int
    latest_timestamp_iso: str
    latest_cod: float
    latest_transmittance: float
    irradiance_drop_pct: float
    clear_sky_deficit_wm2: float
    heating_slope_f_per_hr: Optional[float]
    stall_detected: bool
    stall_confidence: float
    early_peak_prob_shift: float
    lead_time_minutes: float
    recommended_kxhigh_bias: str
    rationale: str


class NoaaGoesIrradiancePeakDetector:
    """
    Detects incoming cloud-shadow decks over `KXHIGH*` airport runways (`KMDW`, `KNYC`,
    `KMIA`, `KAUS`, `KLAX`) using 5-minute GOES-East cloud optical depth (`COD`) and
    solar irradiance series to anticipate tarmac thermometer stalls `~25m` ahead.
    """

    @staticmethod
    def parse_samples(
        raw_samples: Sequence[Mapping[str, Any]],
    ) -> Tuple[GoesIrradianceSample, ...]:
        """Validates and normalizes a chronological sequence of 5-min GOES samples."""
        if not raw_samples:
            raise ValueError("raw_samples must contain at least one GOES irradiance observation")
        parsed: List[GoesIrradianceSample] = []
        for idx, item in enumerate(raw_samples):
            if not isinstance(item, Mapping):
                raise ValueError(f"raw_samples[{idx}] must be a mapping")
            ts = _require_nonempty_str(item.get("timestamp_iso"), f"raw_samples[{idx}].timestamp_iso")
            cod = _require_finite_float(
                item.get("cloud_optical_depth"),
                f"raw_samples[{idx}].cloud_optical_depth",
                min_val=0.0,
                max_val=200.0,
            )
            clear_sky = _require_finite_float(
                item.get("clear_sky_irradiance_wm2"),
                f"raw_samples[{idx}].clear_sky_irradiance_wm2",
                min_val=1.0,
                max_val=1500.0,
            )
            observed = _require_finite_float(
                item.get("observed_irradiance_wm2"),
                f"raw_samples[{idx}].observed_irradiance_wm2",
                min_val=0.0,
                max_val=clear_sky * 1.25,
            )
            temp_raw = item.get("surface_temp_f")
            temp_f: Optional[float] = None
            if temp_raw is not None:
                temp_f = _require_finite_float(
                    temp_raw,
                    f"raw_samples[{idx}].surface_temp_f",
                    min_val=-80.0,
                    max_val=145.0,
                )
            parsed.append(
                GoesIrradianceSample(
                    timestamp_iso=ts,
                    cloud_optical_depth=cod,
                    clear_sky_irradiance_wm2=clear_sky,
                    observed_irradiance_wm2=observed,
                    surface_temp_f=temp_f,
                )
            )
        return tuple(parsed)

    @classmethod
    def detect_early_peak_stall(
        cls,
        station_icao: str,
        samples: Sequence[GoesIrradianceSample | Mapping[str, Any]],
        *,
        custom_gps: Optional[Tuple[float, float]] = None,
        cod_stall_threshold: float = 8.0,
        irradiance_drop_threshold: float = 0.35,
        min_deficit_wm2: float = 180.0,
    ) -> GoesPeakStallSignal:
        """Evaluates 5-min GOES-East irradiance series for an early daily high stall."""
        icao = _require_nonempty_str(station_icao, "station_icao").upper()
        if custom_gps is not None:
            lat = _require_finite_float(custom_gps[0], "latitude", min_val=-90.0, max_val=90.0)
            lon = _require_finite_float(custom_gps[1], "longitude", min_val=-180.0, max_val=180.0)
        elif icao in AIRPORT_RUNWAY_GPS:
            lat, lon = AIRPORT_RUNWAY_GPS[icao]
        else:
            raise ValueError(
                f"Unknown station_icao {icao!r}; provide one of {sorted(AIRPORT_RUNWAY_GPS)} or custom_gps"
            )

        cod_thresh = _require_finite_float(cod_stall_threshold, "cod_stall_threshold", min_val=0.5, max_val=100.0)
        drop_thresh = _require_finite_float(
            irradiance_drop_threshold, "irradiance_drop_threshold", min_val=0.05, max_val=0.95
        )
        deficit_thresh = _require_finite_float(min_deficit_wm2, "min_deficit_wm2", min_val=10.0, max_val=1200.0)

        if not samples:
            raise ValueError("samples must contain at least 2 observations")
        normalized: List[GoesIrradianceSample] = []
        for idx, s in enumerate(samples):
            if isinstance(s, GoesIrradianceSample):
                _require_nonempty_str(s.timestamp_iso, f"samples[{idx}].timestamp_iso")
                _require_finite_float(s.cloud_optical_depth, f"samples[{idx}].cloud_optical_depth", min_val=0.0, max_val=200.0)
                clear = _require_finite_float(s.clear_sky_irradiance_wm2, f"samples[{idx}].clear_sky_irradiance_wm2", min_val=1.0, max_val=1500.0)
                _require_finite_float(s.observed_irradiance_wm2, f"samples[{idx}].observed_irradiance_wm2", min_val=0.0, max_val=clear * 1.25)
                if s.surface_temp_f is not None:
                    _require_finite_float(s.surface_temp_f, f"samples[{idx}].surface_temp_f", min_val=-80.0, max_val=145.0)
                normalized.append(s)
            elif isinstance(s, Mapping):
                normalized.extend(cls.parse_samples([s]))
            else:
                raise ValueError(f"samples[{idx}] must be GoesIrradianceSample or mapping")

        if len(normalized) < 2:
            raise ValueError("At least 2 chronological GOES samples are required to detect a stall")

        transmittances = [
            min(1.25, s.observed_irradiance_wm2 / s.clear_sky_irradiance_wm2) for s in normalized
        ]
        recent_n = min(2, len(normalized) - 1)
        baseline_slice = transmittances[:-recent_n]
        recent_slice = transmittances[-recent_n:]

        baseline_trans = sum(baseline_slice) / len(baseline_slice)
        recent_trans = sum(recent_slice) / len(recent_slice)
        latest = normalized[-1]
        latest_trans = transmittances[-1]

        irradiance_drop_pct = max(
            0.0, min(1.0, (baseline_trans - recent_trans) / max(0.05, baseline_trans))
        )
        clear_sky_deficit = max(0.0, latest.clear_sky_irradiance_wm2 - latest.observed_irradiance_wm2)

        # Estimate heating slope (deg F / hr) from 5-min spaced samples when temperatures exist.
        temp_points = [
            (i, s.surface_temp_f) for i, s in enumerate(normalized) if s.surface_temp_f is not None
        ]
        heating_slope: Optional[float] = None
        if len(temp_points) >= 2:
            i0, t0 = temp_points[-min(3, len(temp_points))]
            i1, t1 = temp_points[-1]
            dt_hours = max(1, i1 - i0) * (5.0 / 60.0)
            heating_slope = round((float(t1) - float(t0)) / dt_hours, 3)

        cod_component = 1.0 - math.exp(-latest.cloud_optical_depth / 12.0)
        drop_component = min(1.0, irradiance_drop_pct / max(0.10, drop_thresh))
        deficit_component = min(1.0, clear_sky_deficit / 550.0)
        stall_confidence = round(
            min(1.0, max(0.0, 0.40 * cod_component + 0.35 * drop_component + 0.25 * deficit_component)),
            4,
        )

        stall_detected = bool(
            clear_sky_deficit >= deficit_thresh
            and (latest.cloud_optical_depth >= cod_thresh or irradiance_drop_pct >= drop_thresh)
        )
        if stall_detected:
            prob_shift = round(-min(0.22, 0.06 + 0.16 * stall_confidence), 4)
            bias = "FADE_UPPER_STRIKES_EARLY_PEAK"
        elif stall_confidence >= 0.35:
            prob_shift = round(-0.03 * stall_confidence, 4)
            bias = "WATCH_CLOUD_BUILDUP"
        else:
            prob_shift = 0.0
            bias = "CLEAR_HEATING_INTACT"

        rationale = (
            f"GOES-East {icao} ({lat:.4f}, {lon:.4f}) @ {latest.timestamp_iso}: "
            f"COD={latest.cloud_optical_depth:.1f}, transmittance={latest_trans:.2f}, "
            f"drop={irradiance_drop_pct * 100.0:.1f}%, deficit={clear_sky_deficit:.0f} W/m2 -> "
            f"{bias} (conf={stall_confidence:.2f}, 25m lead)."
        )
        return GoesPeakStallSignal(
            station_icao=icao,
            latitude=round(lat, 4),
            longitude=round(lon, 4),
            sample_count=len(normalized),
            latest_timestamp_iso=latest.timestamp_iso,
            latest_cod=round(latest.cloud_optical_depth, 3),
            latest_transmittance=round(latest_trans, 4),
            irradiance_drop_pct=round(irradiance_drop_pct, 4),
            clear_sky_deficit_wm2=round(clear_sky_deficit, 2),
            heating_slope_f_per_hr=heating_slope,
            stall_detected=stall_detected,
            stall_confidence=stall_confidence,
            early_peak_prob_shift=prob_shift,
            lead_time_minutes=25.0,
            recommended_kxhigh_bias=bias,
            rationale=rationale,
        )


# ══════════════════════════════════════════════════════════════════════════════
# AL-07 (3): SSL CERT TRANSPARENCY (`crt.sh`) & PACKAGE REGISTRY LAUNCH WATCHER
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class CertLaunchCandidate:
    """Deduplicated non-wildcard CT log subdomain indicating a potential product launch."""

    domain: str
    subdomain: str
    issuer_name: str
    not_before: str
    not_after: str
    cert_ids: Tuple[int, ...]
    matched_keywords: Tuple[str, ...]
    readiness_score: float


@dataclass(frozen=True)
class PackageReleaseCandidate:
    """Normalized PyPI / npm package release signal."""

    registry: str
    package_name: str
    latest_version: str
    upload_time: str
    is_prerelease: bool
    matched_keywords: Tuple[str, ...]
    readiness_score: float


@dataclass(frozen=True)
class LaunchReadinessSignal:
    """Aggregated `crt.sh` + package registry launch-readiness alert."""

    target_domains: Tuple[str, ...]
    raw_cert_count: int
    deduplicated_subdomain_count: int
    filtered_wildcard_count: int
    filtered_noise_count: int
    cert_candidates: Tuple[CertLaunchCandidate, ...]
    package_candidates: Tuple[PackageReleaseCandidate, ...]
    overall_readiness_score: float
    alert_level: str
    rationale: str


class CertTransparencyLaunchWatcher:
    """
    Parses `crt.sh` Certificate Transparency JSON logs and optional PyPI/npm package
    releases to surface novel pre-launch subdomains (`*.openai.com`, `*.anthropic.com`,
    `*.apple.com`, etc.) while filtering wildcards and routine infrastructure certs.
    """

    @staticmethod
    def _normalize_domain(domain: str) -> str:
        clean = _require_nonempty_str(domain, "domain").lower().rstrip(".")
        if not _DOMAIN_LABEL_RE.fullmatch(clean):
            raise ValueError(f"Invalid target domain: {domain!r}")
        return clean

    @staticmethod
    def _match_keywords(text: str) -> Tuple[str, ...]:
        low = text.lower()
        return tuple(sorted({kw for kw in LAUNCH_SIGNAL_KEYWORDS if kw in low}))

    @staticmethod
    def _is_noise_subdomain(prefix: str) -> bool:
        labels = [lbl for lbl in prefix.split(".") if lbl]
        for lbl in labels:
            if lbl in CERT_NOISE_TOKENS:
                return True
            if any(lbl.startswith(tok + "-") or lbl.endswith("-" + tok) for tok in CERT_NOISE_TOKENS):
                return True
        return False

    @classmethod
    def parse_crt_sh_and_packages(
        cls,
        crt_entries: Sequence[Mapping[str, Any]],
        *,
        target_domains: Sequence[str] = DEFAULT_CERT_TARGET_DOMAINS,
        known_subdomains: Optional[Iterable[str]] = None,
        package_entries: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> LaunchReadinessSignal:
        """Deduplicates `crt.sh` JSON entries and fuses optional package registry signals."""
        if not target_domains:
            raise ValueError("target_domains must be non-empty")
        domains = tuple(sorted({cls._normalize_domain(d) for d in target_domains}))
        known = {str(s).strip().lower().rstrip(".") for s in (known_subdomains or ())}

        filtered_wildcards = 0
        filtered_noise = 0
        grouped: Dict[str, Dict[str, Any]] = {}

        for idx, entry in enumerate(crt_entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"crt_entries[{idx}] must be a mapping")
            raw_names: List[str] = []
            name_val = entry.get("name_value")
            if isinstance(name_val, str) and name_val.strip():
                raw_names.extend(line.strip() for line in name_val.splitlines() if line.strip())
            common_name = entry.get("common_name")
            if isinstance(common_name, str) and common_name.strip():
                raw_names.append(common_name.strip())

            cert_id_raw = entry.get("id", idx)
            cert_id = _require_int(cert_id_raw, f"crt_entries[{idx}].id", min_val=0)
            issuer = str(entry.get("issuer_name") or "UNKNOWN").strip()
            not_before = str(entry.get("not_before") or "").strip()
            not_after = str(entry.get("not_after") or "").strip()

            seen_in_entry: Set[str] = set()
            for raw_host in raw_names:
                host = raw_host.lower().rstrip(".")
                if not host or host in seen_in_entry:
                    continue
                seen_in_entry.add(host)

                if host.startswith("*."):
                    filtered_wildcards += 1
                    continue

                matched_domain: Optional[str] = None
                for dom in domains:
                    if host == dom:
                        filtered_noise += 1
                        matched_domain = None
                        break
                    if host.endswith("." + dom):
                        matched_domain = dom
                        break
                if matched_domain is None:
                    continue

                prefix = host[: -(len(matched_domain) + 1)]
                if host in known or cls._is_noise_subdomain(prefix):
                    filtered_noise += 1
                    continue

                bucket = grouped.get(host)
                if bucket is None:
                    grouped[host] = {
                        "domain": matched_domain,
                        "subdomain": host,
                        "issuer_name": issuer,
                        "not_before": not_before,
                        "not_after": not_after,
                        "cert_ids": {cert_id},
                    }
                else:
                    bucket["cert_ids"].add(cert_id)
                    if not_before and (not bucket["not_before"] or not_before < bucket["not_before"]):
                        bucket["not_before"] = not_before
                    if not_after and (not bucket["not_after"] or not_after > bucket["not_after"]):
                        bucket["not_after"] = not_after

        cert_candidates: List[CertLaunchCandidate] = []
        for host, rec in sorted(grouped.items()):
            prefix = host[: -(len(rec["domain"]) + 1)]
            kws = cls._match_keywords(prefix)
            # Score: novel subdomain base 0.35 + 0.20 per keyword (capped) + multi-cert confirmation bonus
            score = min(
                1.0,
                0.35 + 0.20 * min(3, len(kws)) + (0.05 if len(rec["cert_ids"]) >= 2 else 0.0),
            )
            cert_candidates.append(
                CertLaunchCandidate(
                    domain=rec["domain"],
                    subdomain=host,
                    issuer_name=rec["issuer_name"],
                    not_before=rec["not_before"],
                    not_after=rec["not_after"],
                    cert_ids=tuple(sorted(rec["cert_ids"])),
                    matched_keywords=kws,
                    readiness_score=round(score, 4),
                )
            )

        cert_candidates.sort(key=lambda c: (-c.readiness_score, c.subdomain))

        pkg_candidates: List[PackageReleaseCandidate] = []
        for idx, pkg in enumerate(package_entries or ()):
            if not isinstance(pkg, Mapping):
                raise ValueError(f"package_entries[{idx}] must be a mapping")
            reg = _require_nonempty_str(pkg.get("registry", "pypi"), f"package_entries[{idx}].registry").lower()
            name = _require_nonempty_str(pkg.get("package_name") or pkg.get("name"), f"package_entries[{idx}].package_name")
            ver = _require_nonempty_str(pkg.get("latest_version") or pkg.get("version"), f"package_entries[{idx}].version")
            upload_time = str(pkg.get("upload_time") or "").strip()
            is_pre = bool(re.search(r"(?:a|b|rc|alpha|beta|preview|dev)\d*", ver, re.IGNORECASE))
            kws = cls._match_keywords(f"{name} {ver}")
            score = min(1.0, 0.40 + (0.20 if is_pre else 0.10) + 0.15 * min(2, len(kws)))
            pkg_candidates.append(
                PackageReleaseCandidate(
                    registry=reg,
                    package_name=name,
                    latest_version=ver,
                    upload_time=upload_time,
                    is_prerelease=is_pre,
                    matched_keywords=kws,
                    readiness_score=round(score, 4),
                )
            )
        pkg_candidates.sort(key=lambda p: (-p.readiness_score, p.package_name))

        top_cert = cert_candidates[0].readiness_score if cert_candidates else 0.0
        top_pkg = pkg_candidates[0].readiness_score if pkg_candidates else 0.0
        corroboration_bonus = 0.15 if (cert_candidates and pkg_candidates) else 0.0
        overall = round(min(1.0, max(top_cert, top_pkg) + corroboration_bonus), 4)

        if overall >= 0.85:
            alert = "IMMINENT_LAUNCH"
        elif overall >= 0.65:
            alert = "HIGH_LAUNCH_READINESS"
        elif overall >= 0.35:
            alert = "WATCH"
        else:
            alert = "NONE"

        rationale = (
            f"CT/Registry watcher: {len(crt_entries)} raw certs -> "
            f"{len(cert_candidates)} novel subdomain(s) (filtered {filtered_wildcards} wildcards, "
            f"{filtered_noise} noise), {len(pkg_candidates)} package signal(s) -> "
            f"{alert} (score={overall:.2f})."
        )
        return LaunchReadinessSignal(
            target_domains=domains,
            raw_cert_count=len(crt_entries),
            deduplicated_subdomain_count=len(cert_candidates),
            filtered_wildcard_count=filtered_wildcards,
            filtered_noise_count=filtered_noise,
            cert_candidates=tuple(cert_candidates),
            package_candidates=tuple(pkg_candidates),
            overall_readiness_score=overall,
            alert_level=alert,
            rationale=rationale,
        )


# ══════════════════════════════════════════════════════════════════════════════
# AL-07 (4): CFTC RULE 40.2 SELF-CERTIFICATION FILING WATCHER (`cftc.gov`)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class CftcRule402Filing:
    """Normalized CFTC Rule 40.2 product self-certification filing."""

    filing_id: str
    dcm_name: str
    rule_citation: str
    contract_title: str
    filing_date: str
    effective_date: str
    category: str
    is_kalshi: bool
    is_new_category: bool
    is_novel_filing: bool
    link: str = ""


@dataclass(frozen=True)
class CftcDayOneAlertReport:
    """Day-1 new-category alert report for KalshiEX CFTC Rule 40.2 filings."""

    total_filings_parsed: int
    kalshi_filings_count: int
    novel_kalshi_filings_count: int
    new_category_alerts: Tuple[CftcRule402Filing, ...]
    filings: Tuple[CftcRule402Filing, ...]
    alert_level: str
    rationale: str


class _HtmlTableRowExtractor(HTMLParser):
    """Lightweight stdlib HTML table parser for CFTC product certification tables."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_tr = False
        self._in_cell = False
        self._current_row: List[str] = []
        self._current_cell: List[str] = []
        self._current_href: str = ""
        self.rows: List[Tuple[List[str], str]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._in_tr = True
            self._current_row = []
            self._current_href = ""
        elif t in ("td", "th") and self._in_tr:
            self._in_cell = True
            self._current_cell = []
        elif t == "a" and self._in_cell:
            for k, v in attrs:
                if k.lower() == "href" and v and not self._current_href:
                    self._current_href = v.strip()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            self._current_row.append(" ".join("".join(self._current_cell).split()))
            self._in_cell = False
        elif t == "tr" and self._in_tr:
            if any(cell for cell in self._current_row):
                self.rows.append((self._current_row, self._current_href))
            self._in_tr = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)


class CftcSelfCertFilingWatcher:
    """
    Parses CFTC Rule 40.2 product self-certification RSS/Atom XML feeds or HTML tables
    to detect brand-new `KalshiEX` contract categories on Day 1.
    """

    @staticmethod
    def classify_category(title: str) -> str:
        low = f" {title.lower()} "
        for category, keywords in CFTC_CATEGORY_KEYWORDS:
            if any(kw in low for kw in keywords):
                return category
        return "OTHER"

    @classmethod
    def _build_report(
        cls,
        raw_records: Sequence[Dict[str, str]],
        *,
        known_categories: Optional[Iterable[str]] = None,
        known_filing_ids: Optional[Iterable[str]] = None,
    ) -> CftcDayOneAlertReport:
        known_cats = {str(c).strip().upper() for c in (known_categories or ())}
        known_ids = {str(fid).strip() for fid in (known_filing_ids or ())}

        filings: List[CftcRule402Filing] = []
        new_cat_alerts: List[CftcRule402Filing] = []
        kalshi_count = 0
        novel_kalshi_count = 0

        for idx, rec in enumerate(raw_records):
            dcm = rec.get("dcm_name", "").strip()
            title = rec.get("contract_title", "").strip()
            rule = rec.get("rule_citation", "").strip() or "Rule 40.2"
            filing_id = rec.get("filing_id", "").strip() or f"CFTC-{idx + 1}"
            filing_date = rec.get("filing_date", "").strip()
            effective_date = rec.get("effective_date", "").strip()
            link = rec.get("link", "").strip()

            combined = f"{dcm} {title}"
            is_kalshi = bool(_KALSHI_DCM_RE.search(combined))
            category = cls.classify_category(title)
            is_novel = filing_id not in known_ids
            is_new_cat = bool(is_kalshi and is_novel and (category not in known_cats))

            filing = CftcRule402Filing(
                filing_id=filing_id,
                dcm_name=dcm or "UNKNOWN",
                rule_citation=rule,
                contract_title=title or "Untitled Filing",
                filing_date=filing_date,
                effective_date=effective_date,
                category=category,
                is_kalshi=is_kalshi,
                is_new_category=is_new_cat,
                is_novel_filing=is_novel,
                link=link,
            )
            filings.append(filing)
            if is_kalshi:
                kalshi_count += 1
                if is_novel:
                    novel_kalshi_count += 1
                if is_new_cat:
                    new_cat_alerts.append(filing)

        if new_cat_alerts:
            alert_level = "DAY_ONE_NEW_CATEGORY"
        elif novel_kalshi_count > 0:
            alert_level = "NEW_KALSHI_FILING"
        else:
            alert_level = "NONE"

        rationale = (
            f"CFTC Rule 40.2 watcher: parsed {len(filings)} filing(s), "
            f"{kalshi_count} KalshiEX ({novel_kalshi_count} novel, "
            f"{len(new_cat_alerts)} new-category Day-1 alert(s)) -> {alert_level}."
        )
        return CftcDayOneAlertReport(
            total_filings_parsed=len(filings),
            kalshi_filings_count=kalshi_count,
            novel_kalshi_filings_count=novel_kalshi_count,
            new_category_alerts=tuple(new_cat_alerts),
            filings=tuple(filings),
            alert_level=alert_level,
            rationale=rationale,
        )

    @classmethod
    def parse_rss_xml(
        cls,
        rss_xml: str,
        *,
        known_categories: Optional[Iterable[str]] = None,
        known_filing_ids: Optional[Iterable[str]] = None,
    ) -> CftcDayOneAlertReport:
        """Parses a CFTC RSS 2.0 or Atom XML feed of product self-certifications."""
        root = _safe_parse_xml(rss_xml)
        records: List[Dict[str, str]] = []
        for elem in root.iter():
            tag = _local_tag(elem.tag).lower()
            if tag not in ("item", "entry"):
                continue
            title = _child_text(elem, "title")
            desc = _child_text(elem, "description") or _child_text(elem, "summary")
            guid = _child_text(elem, "guid") or _child_text(elem, "id")
            pub_date = _child_text(elem, "pubDate") or _child_text(elem, "updated")
            link = _child_text(elem, "link")
            if not link:
                for sub in elem:
                    if _local_tag(sub.tag).lower() == "link" and sub.attrib.get("href"):
                        link = str(sub.attrib["href"]).strip()
                        break

            dcm = "KalshiEX LLC" if _KALSHI_DCM_RE.search(f"{title} {desc}") else "Other DCM"
            rule_match = _RULE_402_RE.search(f"{title} {desc}")
            rule_cit = rule_match.group(0) if rule_match else "Rule 40.2"
            records.append(
                {
                    "filing_id": guid or f"RSS-{len(records) + 1}",
                    "dcm_name": dcm,
                    "rule_citation": rule_cit,
                    "contract_title": title or desc,
                    "filing_date": pub_date,
                    "effective_date": "",
                    "link": link,
                }
            )
        return cls._build_report(
            records,
            known_categories=known_categories,
            known_filing_ids=known_filing_ids,
        )

    @classmethod
    def parse_html_table(
        cls,
        html_text: str,
        *,
        known_categories: Optional[Iterable[str]] = None,
        known_filing_ids: Optional[Iterable[str]] = None,
    ) -> CftcDayOneAlertReport:
        """Parses CFTC Industry Filings HTML tables (`Filing ID | DCM | Rule | Product | Date | Effective`)."""
        clean = _require_nonempty_str(html_text, "html_text")
        parser = _HtmlTableRowExtractor()
        parser.feed(clean)

        records: List[Dict[str, str]] = []
        for row, href in parser.rows:
            if len(row) < 3:
                continue
            first_low = row[0].lower()
            if first_low in ("filing id", "id", "organization", "exchange", "dcm"):
                continue
            if len(row) >= 6:
                filing_id, dcm, rule, title, filing_date, eff_date = row[:6]
            elif len(row) == 5:
                filing_id, dcm, rule, title, filing_date = row
                eff_date = ""
            elif len(row) == 4:
                dcm, rule, title, filing_date = row
                filing_id = f"TBL-{len(records) + 1}"
                eff_date = ""
            else:
                dcm, title, filing_date = row[:3]
                filing_id = f"TBL-{len(records) + 1}"
                rule = "Rule 40.2"
                eff_date = ""

            records.append(
                {
                    "filing_id": filing_id,
                    "dcm_name": dcm,
                    "rule_citation": rule,
                    "contract_title": title,
                    "filing_date": filing_date,
                    "effective_date": eff_date,
                    "link": href,
                }
            )
        return cls._build_report(
            records,
            known_categories=known_categories,
            known_filing_ids=known_filing_ids,
        )


# ══════════════════════════════════════════════════════════════════════════════
# AL-02: CRYPTO LIQUIDATION CASCADE TELEMETRY (BINANCE @forceOrder + HYPERLIQUID)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ForcedLiquidationPrint:
    """Normalized forced-liquidation execution print from Binance `@forceOrder`."""

    symbol: str
    timestamp_ms: int
    liquidated_side: str  # "LONG" (forced SELL) or "SHORT" (forced BUY)
    order_side: str       # "SELL" or "BUY"
    price: float
    quantity: float
    notional_usd: float
    source: str = "binance_forceOrder"


@dataclass(frozen=True)
class HyperliquidLiquidationBand:
    """On-chain Hyperliquid liquidation cluster level."""

    symbol: str
    price: float
    notional_usd: float
    side: str             # "LONG" (below spot) or "SHORT" (above spot)
    distance_bps: float = 0.0


@dataclass(frozen=True)
class LiquidationCascadeSignal:
    """Dual output: `KXBTC15M` directional cascade signal + maker `PULL_QUOTES` flag."""

    symbol: str
    window_sec: float
    spot_price: float
    event_count: int
    long_liq_usd: float
    short_liq_usd: float
    total_liq_usd: float
    net_imbalance_usd: float
    imbalance_ratio: float
    cascade_velocity_usd_per_sec: float
    nearest_long_band_price: Optional[float]
    nearest_long_band_bps: Optional[float]
    nearest_long_band_usd: Optional[float]
    nearest_short_band_price: Optional[float]
    nearest_short_band_bps: Optional[float]
    nearest_short_band_usd: Optional[float]
    nearest_cluster_bps: Optional[float]
    kxbtc15m_direction: str
    kxbtc15m_confidence: float
    kxbtc15m_prob_shift: float
    maker_action: str
    pull_quotes: bool
    spread_multiplier: float
    toxicity_score: float
    rationale: str


def parse_binance_force_order(payload: Mapping[str, Any]) -> ForcedLiquidationPrint:
    """
    Parses a Binance Futures `@forceOrder` WebSocket JSON message.

    Binance side semantics:
      - `o.S == "SELL"`: forced liquidation of a LONG position (`liquidated_side="LONG"`).
      - `o.S == "BUY"`:  forced liquidation of a SHORT position (`liquidated_side="SHORT"`).
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Binance forceOrder payload must be a mapping")
    data = payload.get("data") if isinstance(payload.get("data"), Mapping) else payload
    order = data.get("o") if isinstance(data.get("o"), Mapping) else data

    symbol = _require_nonempty_str(order.get("s"), "order.s").upper()
    order_side = _require_nonempty_str(order.get("S"), "order.S").upper()
    if order_side not in ("BUY", "SELL"):
        raise ValueError(f"order.S must be 'BUY' or 'SELL', got {order_side!r}")
    liquidated_side = "LONG" if order_side == "SELL" else "SHORT"

    price_raw = order.get("ap") if order.get("ap") not in (None, "", "0", 0) else order.get("p")
    price = _require_finite_float(price_raw, "order.price", min_val=1e-9, max_val=1e9)
    qty_raw = order.get("l") if order.get("l") not in (None, "", "0", 0) else order.get("q")
    quantity = _require_finite_float(qty_raw, "order.quantity", min_val=1e-9, max_val=1e12)

    ts_raw = order.get("T") if order.get("T") is not None else data.get("E")
    ts_ms = _require_int(ts_raw, "timestamp_ms", min_val=1)
    notional = round(price * quantity, 2)

    return ForcedLiquidationPrint(
        symbol=symbol,
        timestamp_ms=ts_ms,
        liquidated_side=liquidated_side,
        order_side=order_side,
        price=price,
        quantity=quantity,
        notional_usd=notional,
        source="binance_forceOrder",
    )


def parse_hyperliquid_liquidation_bands(
    payload: Any,
    *,
    symbol: str = "BTC",
) -> Tuple[HyperliquidLiquidationBand, ...]:
    """Parses Hyperliquid liquidation cluster snapshots into validated bands."""
    sym = _require_nonempty_str(symbol, "symbol").upper()
    if isinstance(payload, Mapping):
        raw_items = payload.get("bands") or payload.get("levels") or payload.get("clusters")
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            raise ValueError("Hyperliquid payload mapping must contain a sequence under 'bands'/'levels'/'clusters'")
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw_items = payload
    else:
        raise ValueError("Hyperliquid payload must be a sequence or mapping")

    bands: List[HyperliquidLiquidationBand] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise ValueError(f"bands[{idx}] must be a mapping")
        item_sym = str(item.get("symbol") or item.get("coin") or sym).strip().upper()
        if item_sym != sym and not item_sym.startswith(sym):
            continue
        price = _require_finite_float(item.get("price"), f"bands[{idx}].price", min_val=1e-9, max_val=1e9)
        notional = _require_finite_float(
            item.get("notional_usd") if item.get("notional_usd") is not None else item.get("notional"),
            f"bands[{idx}].notional_usd",
            min_val=0.0,
            max_val=1e13,
        )
        side = _require_nonempty_str(item.get("side"), f"bands[{idx}].side").upper()
        if side not in ("LONG", "SHORT"):
            raise ValueError(f"bands[{idx}].side must be 'LONG' or 'SHORT', got {side!r}")
        bands.append(
            HyperliquidLiquidationBand(
                symbol=sym,
                price=price,
                notional_usd=round(notional, 2),
                side=side,
                distance_bps=0.0,
            )
        )
    bands.sort(key=lambda b: b.price)
    return tuple(bands)


class CryptoLiquidationCascadeEngine:
    """
    Rolling Binance `@forceOrder` + Hyperliquid liquidation cluster aggregator.

    Produces:
      1. `KXBTC15M` directional cascade signal (`UP_SHORT_SQUEEZE` / `DOWN_LONG_CASCADE` / `NEUTRAL`).
      2. Passive-maker toxicity flag (`NORMAL_QUOTE` / `WIDEN_SPREAD` / `PULL_QUOTES`) and
         dynamic `spread_multiplier`.
    """

    def __init__(
        self,
        *,
        symbol: str = "BTCUSDT",
        window_sec: float = 60.0,
        burst_window_sec: float = 10.0,
        directional_notional_usd: float = 750_000.0,
        pull_notional_usd: float = 2_000_000.0,
        pull_velocity_usd_per_sec: float = 150_000.0,
        pull_cluster_bps: float = 25.0,
        widen_cluster_bps: float = 60.0,
        min_band_notional_usd: float = 500_000.0,
        cluster_danger_notional_usd: float = 5_000_000.0,
    ) -> None:
        self.symbol = _require_nonempty_str(symbol, "symbol").upper()
        self.window_sec = _require_finite_float(window_sec, "window_sec", min_val=5.0, max_val=3600.0)
        self.burst_window_sec = _require_finite_float(
            burst_window_sec, "burst_window_sec", min_val=1.0, max_val=self.window_sec
        )
        self.directional_notional_usd = _require_finite_float(
            directional_notional_usd, "directional_notional_usd", min_val=1_000.0, max_val=1e11
        )
        self.pull_notional_usd = _require_finite_float(
            pull_notional_usd, "pull_notional_usd", min_val=1_000.0, max_val=1e11
        )
        self.pull_velocity_usd_per_sec = _require_finite_float(
            pull_velocity_usd_per_sec, "pull_velocity_usd_per_sec", min_val=100.0, max_val=1e10
        )
        self.pull_cluster_bps = _require_finite_float(
            pull_cluster_bps, "pull_cluster_bps", min_val=1.0, max_val=500.0
        )
        self.widen_cluster_bps = _require_finite_float(
            widen_cluster_bps, "widen_cluster_bps", min_val=self.pull_cluster_bps, max_val=1000.0
        )
        self.min_band_notional_usd = _require_finite_float(
            min_band_notional_usd, "min_band_notional_usd", min_val=0.0, max_val=1e11
        )
        self.cluster_danger_notional_usd = _require_finite_float(
            cluster_danger_notional_usd, "cluster_danger_notional_usd", min_val=1_000.0, max_val=1e12
        )
        self._prints: Deque[ForcedLiquidationPrint] = deque()
        self._bands: Tuple[HyperliquidLiquidationBand, ...] = ()

    def ingest_force_order(self, event: ForcedLiquidationPrint | Mapping[str, Any]) -> ForcedLiquidationPrint:
        """Ingests a single Binance `@forceOrder` event into the rolling window."""
        if isinstance(event, ForcedLiquidationPrint):
            sym = _require_nonempty_str(event.symbol, "event.symbol").upper()
            ts_ms = _require_int(event.timestamp_ms, "event.timestamp_ms", min_val=1)
            price = _require_finite_float(event.price, "event.price", min_val=1e-9, max_val=1e9)
            qty = _require_finite_float(event.quantity, "event.quantity", min_val=1e-9, max_val=1e12)
            notional = _require_finite_float(event.notional_usd, "event.notional_usd", min_val=0.0, max_val=1e14)
            liq_side = _require_nonempty_str(event.liquidated_side, "event.liquidated_side").upper()
            if liq_side not in ("LONG", "SHORT"):
                raise ValueError(f"event.liquidated_side must be 'LONG' or 'SHORT', got {liq_side!r}")
            ord_side = _require_nonempty_str(event.order_side, "event.order_side").upper()
            if ord_side not in ("BUY", "SELL"):
                raise ValueError(f"event.order_side must be 'BUY' or 'SELL', got {ord_side!r}")
            parsed = ForcedLiquidationPrint(
                symbol=sym,
                timestamp_ms=ts_ms,
                liquidated_side=liq_side,
                order_side=ord_side,
                price=price,
                quantity=qty,
                notional_usd=notional,
                source=str(event.source or "binance_forceOrder"),
            )
        else:
            parsed = parse_binance_force_order(event)

        if parsed.symbol != self.symbol:
            return parsed

        self._prints.append(parsed)
        self._prune(parsed.timestamp_ms)
        return parsed

    def update_hyperliquid_bands(
        self,
        bands: Sequence[HyperliquidLiquidationBand] | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        base_symbol: Optional[str] = None,
    ) -> Tuple[HyperliquidLiquidationBand, ...]:
        """Replaces the active Hyperliquid liquidation cluster map."""
        if (
            isinstance(bands, Sequence)
            and not isinstance(bands, (str, bytes))
            and all(isinstance(b, HyperliquidLiquidationBand) for b in bands)
        ):
            self._bands = tuple(sorted(bands, key=lambda b: b.price))
        else:
            sym = base_symbol or self.symbol.replace("USDT", "").replace("USD", "")
            self._bands = parse_hyperliquid_liquidation_bands(bands, symbol=sym)
        return self._bands

    def _prune(self, now_ms: int) -> None:
        cutoff_ms = now_ms - int(round(self.window_sec * 1000.0))
        self._prints = deque(p for p in self._prints if p.timestamp_ms >= cutoff_ms)

    def evaluate(
        self,
        *,
        spot_price: float,
        now_ms: Optional[int] = None,
    ) -> LiquidationCascadeSignal:
        """Evaluates rolling liquidation imbalance, cluster proximity, and maker toxicity."""
        spot = _require_finite_float(spot_price, "spot_price", min_val=1e-9, max_val=1e9)
        if now_ms is not None:
            ref_ms = _require_int(now_ms, "now_ms", min_val=1)
        elif self._prints:
            ref_ms = max(p.timestamp_ms for p in self._prints)
        else:
            ref_ms = 1

        self._prune(ref_ms)

        long_liq = 0.0
        short_liq = 0.0
        burst_cutoff = ref_ms - int(round(self.burst_window_sec * 1000.0))
        burst_notional = 0.0

        for p in self._prints:
            if p.liquidated_side == "LONG":
                long_liq += p.notional_usd
            else:
                short_liq += p.notional_usd
            if p.timestamp_ms >= burst_cutoff:
                burst_notional += p.notional_usd

        total_liq = long_liq + short_liq
        net_imb = short_liq - long_liq
        imb_ratio = (net_imb / total_liq) if total_liq > 0.0 else 0.0
        velocity = burst_notional / self.burst_window_sec

        # Find nearest qualifying Hyperliquid LONG band (<= spot) and SHORT band (>= spot).
        nearest_long: Optional[Tuple[float, float, float]] = None  # (bps, price, usd)
        nearest_short: Optional[Tuple[float, float, float]] = None
        for b in self._bands:
            if b.notional_usd < self.min_band_notional_usd:
                continue
            if b.side == "LONG" and b.price <= spot:
                bps = ((spot - b.price) / spot) * 10_000.0
                if nearest_long is None or bps < nearest_long[0]:
                    nearest_long = (bps, b.price, b.notional_usd)
            elif b.side == "SHORT" and b.price >= spot:
                bps = ((b.price - spot) / spot) * 10_000.0
                if nearest_short is None or bps < nearest_short[0]:
                    nearest_short = (bps, b.price, b.notional_usd)

        nearest_cluster_bps: Optional[float] = None
        nearest_cluster_usd = 0.0
        candidates = [c for c in (nearest_long, nearest_short) if c is not None]
        if candidates:
            closest = min(candidates, key=lambda c: c[0])
            nearest_cluster_bps = round(closest[0], 2)
            nearest_cluster_usd = closest[2]

        # Directional KXBTC15M cascade signal.
        abs_net = abs(net_imb)
        if abs_net >= self.directional_notional_usd and abs(imb_ratio) >= 0.35:
            direction = "UP_SHORT_SQUEEZE" if net_imb > 0.0 else "DOWN_LONG_CASCADE"
            size_factor = min(1.0, abs_net / (self.directional_notional_usd * 3.0))
            vel_factor = min(1.0, velocity / self.pull_velocity_usd_per_sec)
            conf = round(min(1.0, 0.45 * abs(imb_ratio) + 0.35 * size_factor + 0.20 * vel_factor), 4)
            shift_mag = min(0.25, 0.04 + 0.21 * conf)
            prob_shift = round(shift_mag if net_imb > 0.0 else -shift_mag, 4)
        else:
            direction = "NEUTRAL"
            conf = 0.0
            prob_shift = 0.0

        # Pre-emptive passive-maker toxicity & PULL_QUOTES gate.
        notional_tox = min(1.0, total_liq / self.pull_notional_usd)
        velocity_tox = min(1.0, velocity / self.pull_velocity_usd_per_sec)
        cluster_tox = 0.0
        cluster_pull = False
        if nearest_cluster_bps is not None:
            if nearest_cluster_bps <= self.pull_cluster_bps and nearest_cluster_usd >= self.cluster_danger_notional_usd:
                cluster_tox = 1.0
                cluster_pull = True
            elif nearest_cluster_bps <= self.widen_cluster_bps:
                proximity = 1.0 - (
                    (nearest_cluster_bps - self.pull_cluster_bps)
                    / max(1.0, self.widen_cluster_bps - self.pull_cluster_bps)
                )
                size_scale = min(1.0, nearest_cluster_usd / self.cluster_danger_notional_usd)
                cluster_tox = max(0.0, min(1.0, proximity * size_scale))

        toxicity_score = round(min(1.0, max(notional_tox, velocity_tox, cluster_tox)), 4)
        pull_quotes = bool(
            total_liq >= self.pull_notional_usd
            or velocity >= self.pull_velocity_usd_per_sec
            or cluster_pull
        )
        if pull_quotes:
            maker_action = "PULL_QUOTES"
            spread_mult = 4.0
        elif toxicity_score >= 0.45:
            maker_action = "WIDEN_SPREAD"
            spread_mult = round(1.25 + 1.75 * toxicity_score, 3)
        else:
            maker_action = "NORMAL_QUOTE"
            spread_mult = 1.0

        rationale = (
            f"AL-02 {self.symbol} @ ${spot:,.2f}: long_liq=${long_liq:,.0f}, "
            f"short_liq=${short_liq:,.0f}, vel=${velocity:,.0f}/s, "
            f"nearest_cluster={nearest_cluster_bps if nearest_cluster_bps is not None else 'N/A'}bps -> "
            f"KXBTC15M={direction} (shift={prob_shift:+.3f}), maker={maker_action} "
            f"(spread x{spread_mult:.2f}, tox={toxicity_score:.2f})."
        )
        return LiquidationCascadeSignal(
            symbol=self.symbol,
            window_sec=self.window_sec,
            spot_price=round(spot, 4),
            event_count=len(self._prints),
            long_liq_usd=round(long_liq, 2),
            short_liq_usd=round(short_liq, 2),
            total_liq_usd=round(total_liq, 2),
            net_imbalance_usd=round(net_imb, 2),
            imbalance_ratio=round(imb_ratio, 4),
            cascade_velocity_usd_per_sec=round(velocity, 2),
            nearest_long_band_price=round(nearest_long[1], 2) if nearest_long else None,
            nearest_long_band_bps=round(nearest_long[0], 2) if nearest_long else None,
            nearest_long_band_usd=round(nearest_long[2], 2) if nearest_long else None,
            nearest_short_band_price=round(nearest_short[1], 2) if nearest_short else None,
            nearest_short_band_bps=round(nearest_short[0], 2) if nearest_short else None,
            nearest_short_band_usd=round(nearest_short[2], 2) if nearest_short else None,
            nearest_cluster_bps=nearest_cluster_bps,
            kxbtc15m_direction=direction,
            kxbtc15m_confidence=conf,
            kxbtc15m_prob_shift=prob_shift,
            maker_action=maker_action,
            pull_quotes=pull_quotes,
            spread_multiplier=spread_mult,
            toxicity_score=toxicity_score,
            rationale=rationale,
        )


# ══════════════════════════════════════════════════════════════════════════════
# SSRF / TLS-SAFE ASYNC POLLERS (REUSING edge_finder.security_guard)
# ══════════════════════════════════════════════════════════════════════════════

AsyncBytesFetcher = Callable[[str, FrozenSet[str], float, Optional[bytes]], Awaitable[bytes]]


async def _default_hardened_https_fetch(
    url: str,
    allowed_hosts: FrozenSet[str],
    timeout_sec: float = 8.0,
    body: Optional[bytes] = None,
) -> bytes:
    """Runs `security_guard.open_hardened_https` off the event loop with pinned hosts."""
    clean_url = validate_outbound_https_url(url, allow_loopback_override=False, resolve_dns=False)
    parsed = urllib.parse.urlsplit(clean_url)
    host_lc = (parsed.hostname or "").lower()
    if host_lc not in {h.lower() for h in allowed_hosts}:
        raise PermissionError(f"Outbound host {host_lc!r} is not in pinned allowlist")

    headers = {
        "User-Agent": "MFAMS-Edge-Finder/3.4",
        "Accept": "application/json, application/xml, text/xml, text/html;q=0.9",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(clean_url, data=body, headers=headers, method="POST" if body else "GET")
    _, raw_bytes = await asyncio.to_thread(
        open_hardened_https,
        req,
        timeout_sec=timeout_sec,
        max_bytes=4_194_304,
        allowed_hosts=allowed_hosts,
    )
    return raw_bytes


class CausalTelemetryAsyncPoller:
    """
    SSRF/TLS-hardened async poller for `AL-07` & `AL-02` public keyless endpoints.

    Accepts an optional dependency-injected `fetcher` for deterministic offline testing.
    """

    def __init__(
        self,
        *,
        timeout_sec: float = 8.0,
        fetcher: Optional[AsyncBytesFetcher] = None,
    ) -> None:
        self.timeout_sec = _require_finite_float(timeout_sec, "timeout_sec", min_val=0.5, max_val=60.0)
        self._fetcher: AsyncBytesFetcher = fetcher or _default_hardened_https_fetch

    async def poll_faa_ground_stops(
        self,
        *,
        url: str = FAA_NASSTATUS_XML_URL,
        baseline_tsa_passengers: float = 2_500_000.0,
    ) -> FaaTsaDropSignal:
        raw = await self._fetcher(url, ALLOWED_FAA_HOSTS, self.timeout_sec, None)
        return FaaAtcsccGroundStopParser.parse_xml(
            raw.decode("utf-8", errors="replace"),
            baseline_tsa_passengers=baseline_tsa_passengers,
        )

    async def poll_crt_sh_domain(
        self,
        domain: str,
        *,
        known_subdomains: Optional[Iterable[str]] = None,
    ) -> LaunchReadinessSignal:
        clean_dom = CertTransparencyLaunchWatcher._normalize_domain(domain)
        url = CRT_SH_API_TEMPLATE.format(domain=urllib.parse.quote(clean_dom, safe=""))
        raw = await self._fetcher(url, ALLOWED_CRT_SH_HOSTS, self.timeout_sec, None)
        entries = json.loads(raw.decode("utf-8"))
        if not isinstance(entries, list):
            raise ValueError("crt.sh response must be a JSON list")
        return CertTransparencyLaunchWatcher.parse_crt_sh_and_packages(
            entries,
            target_domains=(clean_dom,),
            known_subdomains=known_subdomains,
        )

    async def poll_cftc_filings(
        self,
        *,
        url: str = CFTC_RULE402_FILINGS_URL,
        is_rss: bool = False,
        known_categories: Optional[Iterable[str]] = None,
        known_filing_ids: Optional[Iterable[str]] = None,
    ) -> CftcDayOneAlertReport:
        raw = await self._fetcher(url, ALLOWED_CFTC_HOSTS, self.timeout_sec, None)
        text = raw.decode("utf-8", errors="replace")
        if is_rss:
            return CftcSelfCertFilingWatcher.parse_rss_xml(
                text,
                known_categories=known_categories,
                known_filing_ids=known_filing_ids,
            )
        return CftcSelfCertFilingWatcher.parse_html_table(
            text,
            known_categories=known_categories,
            known_filing_ids=known_filing_ids,
        )

    async def poll_hyperliquid_bands(
        self,
        *,
        symbol: str = "BTC",
        url: str = HYPERLIQUID_INFO_API_URL,
    ) -> Tuple[HyperliquidLiquidationBand, ...]:
        sym = _require_nonempty_str(symbol, "symbol").upper()
        body = json.dumps({"type": "liquidationBands", "coin": sym}).encode("utf-8")
        raw = await self._fetcher(url, ALLOWED_HYPERLIQUID_HOSTS, self.timeout_sec, body)
        payload = json.loads(raw.decode("utf-8"))
        return parse_hyperliquid_liquidation_bands(payload, symbol=sym)


# ══════════════════════════════════════════════════════════════════════════════
# TOP-LEVEL DETERMINISTIC SNAPSHOT HELPER (CLI / API CONSUMPTION)
# ══════════════════════════════════════════════════════════════════════════════


def build_default_telemetry_and_cascade_snapshot() -> Dict[str, Any]:
    """
    Builds a deterministic, offline-safe snapshot across all 4 `AL-07` causal telemetry
    niches and the `AL-02` crypto liquidation cascade engine for CLI/API consumption.
    """
    sample_faa_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <AIRPORT_STATUS_INFORMATION>
      <Update_Time>2026-12-07T18:00:00Z</Update_Time>
      <Delay_type>
        <Name>Ground Stop Programs</Name>
        <Ground_Stop_List>
          <Program><ARPT>EWR</ARPT><Reason>thunderstorms</Reason><End_Time>9:00 pm EST</End_Time></Program>
          <Program><ARPT>ORD</ARPT><Reason>snow and ice</Reason><End_Time>8:30 pm EST</End_Time></Program>
        </Ground_Stop_List>
      </Delay_type>
      <Delay_type>
        <Name>Ground Delay Programs</Name>
        <Ground_Delay_List>
          <Ground_Delay><ARPT>JFK</ARPT><Reason>wind</Reason><Avg>1 hour and 15 minutes</Avg><Max>2 hours</Max></Ground_Delay>
        </Ground_Delay_List>
      </Delay_type>
    </AIRPORT_STATUS_INFORMATION>
    """
    faa_signal = FaaAtcsccGroundStopParser.parse_xml(
        sample_faa_xml, baseline_tsa_passengers=2_600_000.0
    )

    goes_signal = NoaaGoesIrradiancePeakDetector.detect_early_peak_stall(
        "KMDW",
        [
            GoesIrradianceSample("2026-07-15T17:45:00Z", 1.2, 860.0, 825.0, 86.2),
            GoesIrradianceSample("2026-07-15T17:50:00Z", 1.5, 865.0, 820.0, 86.8),
            GoesIrradianceSample("2026-07-15T17:55:00Z", 11.4, 870.0, 410.0, 87.0),
            GoesIrradianceSample("2026-07-15T18:00:00Z", 14.8, 872.0, 310.0, 87.0),
        ],
    )

    crt_signal = CertTransparencyLaunchWatcher.parse_crt_sh_and_packages(
        [
            {
                "id": 900101,
                "name_value": "*.openai.com\nmail.openai.com",
                "issuer_name": "Let's Encrypt",
                "not_before": "2026-12-07T12:00:00",
                "not_after": "2027-03-07T12:00:00",
            },
            {
                "id": 900102,
                "name_value": "gpt5-preview.openai.com\napi-release.openai.com",
                "issuer_name": "Google Trust Services",
                "not_before": "2026-12-07T14:00:00",
                "not_after": "2027-03-07T14:00:00",
            },
        ],
        target_domains=("openai.com", "anthropic.com", "apple.com"),
        package_entries=[
            {
                "registry": "pypi",
                "package_name": "openai-agent-sdk",
                "version": "2.0.0rc1",
                "upload_time": "2026-12-07T15:00:00Z",
            }
        ],
    )

    cftc_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>CFTC Product Self-Certifications</title>
        <item>
          <title>KalshiEX LLC - Rule 40.2 Self-Certification: Autonomous AI Benchmark Launch Contract</title>
          <guid>CFTC-402-2026-991</guid>
          <pubDate>Mon, 07 Dec 2026 14:30:00 GMT</pubDate>
          <link>https://www.cftc.gov/filings/402-2026-991</link>
        </item>
      </channel>
    </rss>
    """
    cftc_signal = CftcSelfCertFilingWatcher.parse_rss_xml(
        cftc_rss,
        known_categories=("ECONOMICS", "WEATHER", "POLITICS"),
    )

    cascade_engine = CryptoLiquidationCascadeEngine(symbol="BTCUSDT")
    base_ms = 1_765_130_000_000
    for offset_ms, side, qty in (
        (0, "BUY", 8.5),
        (2_000, "BUY", 9.0),
        (4_500, "BUY", 7.2),
        (6_000, "SELL", 1.5),
    ):
        cascade_engine.ingest_force_order(
            {
                "e": "forceOrder",
                "E": base_ms + offset_ms,
                "o": {
                    "s": "BTCUSDT",
                    "S": side,
                    "q": str(qty),
                    "ap": "96500.0",
                    "p": "96480.0",
                    "T": base_ms + offset_ms,
                },
            }
        )
    cascade_engine.update_hyperliquid_bands(
        [
            {"symbol": "BTC", "price": 96_680.0, "notional_usd": 8_500_000.0, "side": "SHORT"},
            {"symbol": "BTC", "price": 95_200.0, "notional_usd": 4_200_000.0, "side": "LONG"},
        ]
    )
    cascade_signal = cascade_engine.evaluate(spot_price=96_500.0, now_ms=base_ms + 7_000)

    return {
        "schema_version": "1.0",
        "keyless": True,
        "al07_faa_atcscc_tsa_drop": asdict(faa_signal),
        "al07_noaa_goes_irradiance_stall": asdict(goes_signal),
        "al07_crt_sh_launch_readiness": asdict(crt_signal),
        "al07_cftc_rule402_day1_alerts": asdict(cftc_signal),
        "al02_crypto_liquidation_cascade": asdict(cascade_signal),
    }
