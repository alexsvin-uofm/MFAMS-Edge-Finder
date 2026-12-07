# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // OR-02 NCAAB CLOCK & OR-03 TRANSCRIPT DB   ·░▒▓ ║
# ║ ──── Keyless ESPN/NCAA Clock · 12Q Earnings Base-Rate SQLite + Chunker ── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
OR-02 (Keyless ESPN/NCAA Game-Clock Oracle) + OR-03 (12-Quarter Earnings-Call
Base-Rate SQLite Store & Streaming Transcript Chunker).

1. **OR-02 Keyless ESPN / NCAA Scoreboard Parser (`parse_espn_ncaab_scoreboard`)**:
   - Consumes keyless ESPN Site API v2 (`site.api.espn.com`) or NCAA Casablanca
     (`data.ncaa.com`) scoreboard JSON without any API key.
   - Emits normalized `NcaabGameClockState` records (score, lead, period, clock,
     minutes remaining, possession, bonus flags, and `KXNCAAMB*` ticker hint)
     plus zero-lookahead `NCAAB_CLOCK` `TelemetryEvent`s.
   - Strictly tags `read_only_oracle=True` when `michigan_resident=True`
     (*KalshiEX LLC v. Schuler* sports-contract injunction).

2. **OR-03 12-Quarter Earnings Base-Rate Store (`EarningsBaseRateStore`)**:
   - SQLite store (`:memory:` or file path) tracking historical executive word-
     mention frequencies per `(ticker, phrase, quarter)` over a rolling 12-quarter
     window.
   - Computes empirical base rates, Laplace-smoothed Beta priors
     `(k + alpha) / (n + alpha + beta)`, prepared-remarks vs. executive Q&A
     rates, and analyst-only false-positive counts.

3. **OR-03 Streaming Transcript Chunker (`EarningsTranscriptChunker`)**:
   - Normalizes streaming ASR / SIP earnings-call chunks into `PREPARED_REMARKS`
     vs. `QA` sections and `EXECUTIVE` vs. `ANALYST` vs. `OPERATOR` speakers so
     analyst Q&A mentions NEVER falsely trigger executive mention contracts.

NOTE: Do NOT re-export symbols in `edge_finder/__init__.py` (`len(__all__) == 227`
is a CI-pinned invariant). Import directly from
`edge_finder.ncaab_and_transcript_feeds`.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

from .live_oracles import (
    TranscriptAndNcaabNormalizer,
    _parse_oracle_ts_ms,
    build_telemetry_event,
    sanitize_json_payload,
)
from .models import TelemetryEvent
from .pair_matcher import CanonicalTeamRegistry
from .security_guard import (
    harden_sqlite_permissions,
    open_hardened_https,
    redact_secrets,
    validate_outbound_https_url,
)


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS & VALIDATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════

ESPN_NCAAB_SCOREBOARD_URL: str = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard"
)
NCAA_SCOREBOARD_URL: str = (
    "https://data.ncaa.com/casablanca/scoreboard/basketball-men/d1/scoreboard.json"
)
ALLOWED_NCAAB_ORACLE_HOSTS: FrozenSet[str] = frozenset(
    {"site.api.espn.com", "data.ncaa.com"}
)
EASTERN_TZ = ZoneInfo("America/New_York")
DEFAULT_BASE_RATE_WINDOW_QUARTERS: int = 12

HttpJsonFetcher = Callable[[str, Optional[Dict[str, str]]], Union[object, Awaitable[object]]]

_MONTH_ABBR = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_QUARTER_RE = re.compile(r"^\s*(\d{4})\s*[-]?\s*Q([1-4])\s*$", re.IGNORECASE)
_QUARTER_REV_RE = re.compile(r"^\s*Q([1-4])\s*[-]?\s*(\d{4})\s*$", re.IGNORECASE)

_QA_TRANSITION_RE = re.compile(
    r"(?i)\b(?:"
    r"question[- ]and[- ]answer"
    r"|q\s*&\s*a\s+session"
    r"|open\s+(?:the\s+)?(?:call|line|lines|floor)\s+(?:up\s+)?for\s+questions"
    r"|first\s+question\s+(?:comes|is)\s+from"
    r"|ready\s+to\s+take\s+(?:your\s+)?questions"
    r"|turn\s+(?:it|the\s+call)\s+over\s+to\s+the\s+operator\s+for\s+questions"
    r")\b"
)

_OPERATOR_RE = re.compile(r"(?i)\b(?:operator|moderator|conference\s+coordinator)\b")
_EXECUTIVE_TITLE_RE = re.compile(
    r"(?i)\b(?:ceo|cfo|coo|cto|cio|cmo|president|chief\s+[a-z]+\s+officer|"
    r"chairman|founder|co-founder|evp|svp|vp|vice\s+president|head\s+of|"
    r"investor\s+relations|general\s+counsel|treasurer)\b"
)
_ANALYST_HINT_RE = re.compile(
    r"(?i)\b(?:analyst|research|capital\s+markets|securities|goldman|morgan\s+stanley|"
    r"jp\s*morgan|barclays|bernstein|evercore|bofa|bank\s+of\s+america|citigroup|citi|"
    r"ubs|jefferies|wedbush|piper\s+sandler|stifel|oppenheimer|needham|cowen|baird|"
    r"wells\s+fargo|deutsche\s+bank|rbc|bmo|raymond\s+james|truist|mizuho|wolfe|"
    r"melius|rosenblatt|susquehanna|cantor|keybanc)\b"
)


def _require_finite_float(
    name: str,
    val: Any,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number (got {val!r})")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric (got {val!r})") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {val!r})")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {out})")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {out})")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {out})")
    return out


def _safe_finite_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        val = s
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) else default
    s = str(val).strip()
    if not s:
        return default
    try:
        f = float(s)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_clock_to_seconds(display_clock: Any, numeric_clock: Any = None) -> Tuple[str, float]:
    """Parses ESPN/NCAA clock representations (`'4:32'`, `'0:45.2'`, `272.0`) -> `(display, seconds)`."""
    num = _safe_finite_float(numeric_clock)
    if isinstance(display_clock, str) and display_clock.strip():
        raw = display_clock.strip()
        if ":" in raw:
            parts = raw.split(":", 1)
            mins = _safe_finite_float(parts[0])
            secs = _safe_finite_float(parts[1])
            if mins is not None and secs is not None and mins >= 0.0 and secs >= 0.0:
                total_sec = mins * 60.0 + secs
                return raw, round(total_sec, 3)
        else:
            secs_only = _safe_finite_float(raw)
            if secs_only is not None and secs_only >= 0.0:
                return raw, round(secs_only, 3)

    if num is not None and num >= 0.0:
        mins_i = int(num // 60)
        rem_s = num - mins_i * 60
        disp = f"{mins_i}:{rem_s:04.1f}" if (rem_s % 1.0) > 1e-6 else f"{mins_i}:{int(round(rem_s)):02d}"
        return disp, round(num, 3)

    return "0:00", 0.0


def _compute_ncaab_minutes_remaining(period: int, clock_seconds_in_period: float, status_state: str) -> float:
    """Computes total minutes remaining in an NCAA Men's Basketball game (two 20-min halves + 5-min OTs)."""
    state_lc = (status_state or "").strip().lower()
    if state_lc in ("post", "final", "finished"):
        return 0.0
    if state_lc in ("pre", "scheduled"):
        return 40.0
    rem_min = max(0.0, clock_seconds_in_period) / 60.0
    if period <= 1:
        return round(20.0 + rem_min, 4)
    return round(rem_min, 4)


def _format_kalshi_ncaab_hint(
    iso_date: str,
    home_code: str,
    away_code: str,
    fallback_ts_ms: int,
) -> str:
    """Builds a `KXNCAAMBGAME-YYMMMDD<AWAY><HOME>` ticker hint in `America/New_York` time."""
    ts_ms = _parse_oracle_ts_ms(iso_date, fallback_ms=fallback_ts_ms)
    dt_et = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).astimezone(EASTERN_TZ)
    yy = dt_et.year % 100
    mmm = _MONTH_ABBR[dt_et.month - 1]
    dd = f"{dt_et.day:02d}"
    away_clean = re.sub(r"[^A-Z0-9]", "", (away_code or "AWAY").upper())[:4] or "AWAY"
    home_clean = re.sub(r"[^A-Z0-9]", "", (home_code or "HOME").upper())[:4] or "HOME"
    return f"KXNCAAMBGAME-{yy:02d}{mmm}{dd}{away_clean}{home_clean}"


def _normalize_quarter_key(quarter: str) -> str:
    """Normalizes `'2026Q1'`, `'2026-Q1'`, or `'Q1 2026'` to sortable `'2026Q1'`."""
    s = str(quarter or "").strip()
    m1 = _QUARTER_RE.match(s)
    if m1:
        return f"{m1.group(1)}Q{m1.group(2)}"
    m2 = _QUARTER_REV_RE.match(s)
    if m2:
        return f"{m2.group(2)}Q{m2.group(1)}"
    raise ValueError(f"Invalid quarter format {quarter!r}; expected e.g. '2026Q1' or 'Q1 2026'")


def _normalize_phrase(phrase: str) -> str:
    clean = re.sub(r"\s+", " ", str(phrase or "").strip().lower())
    if not clean:
        raise ValueError("phrase must be a non-empty string")
    return clean


def _normalize_ticker(ticker: str) -> str:
    clean = re.sub(r"[^A-Z0-9._-]", "", str(ticker or "").strip().upper())
    if not clean:
        raise ValueError("ticker must be a non-empty string")
    return clean


# ═══════════════════════════════════════════════════════════════════════════
# OR-02: KEYLESS ESPN / NCAA LIVE SCOREBOARD & GAME-CLOCK FEED
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class NcaabGameClockState:
    """Normalized keyless ESPN/NCAA live clock, score, and possession state for `KXNCAAMB*`."""

    game_id: str
    pair_id: str
    kalshi_series_prefix: str
    kalshi_ticker_hint: str
    home_team_raw: str
    away_team_raw: str
    home_team_canonical: Optional[str]
    away_team_canonical: Optional[str]
    home_score: int
    away_score: int
    home_lead: int
    period: int
    display_clock: str
    clock_seconds_in_period: float
    minutes_remaining: float
    status_state: str  # pre | in | post
    status_detail: str
    possession_team: Optional[str]
    bonus_home: bool
    bonus_away: bool
    read_only_oracle: bool
    observed_ts_ms: int
    source_feed: str = "ESPN_KEYLESS"

    def to_telemetry_event(
        self,
        *,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
    ) -> TelemetryEvent:
        """Emits a zero-lookahead `NCAAB_CLOCK` `TelemetryEvent` compatible with `Pod2`."""
        return build_telemetry_event(
            pair_id=self.pair_id,
            source="NCAAB_CLOCK",
            observed_ts_ms=self.observed_ts_ms,
            published_ts_ms=published_ts_ms,
            recv_ns=recv_ns,
            payload={
                "game_id": self.game_id,
                "kalshi_series_prefix": self.kalshi_series_prefix,
                "kalshi_ticker_hint": self.kalshi_ticker_hint,
                "minutes_remaining": self.minutes_remaining,
                "lead_a": float(self.home_lead),
                "score_a": float(self.home_score),
                "score_b": float(self.away_score),
                "period": self.period,
                "clock_str": self.display_clock,
                "status_state": self.status_state,
                "possession_team": self.possession_team,
                "bonus_home": self.bonus_home,
                "bonus_away": self.bonus_away,
                "read_only_oracle": self.read_only_oracle,
                "source_feed": self.source_feed,
            },
        )


def parse_espn_ncaab_scoreboard(
    payload: Any,
    *,
    team_registry: Optional[CanonicalTeamRegistry] = None,
    observed_ts_ms: Optional[int] = None,
    michigan_resident: bool = True,
) -> List[NcaabGameClockState]:
    """
    Parses keyless ESPN Site API v2 (`events[]`) OR NCAA Casablanca (`games[]`)
    Men's College Basketball scoreboard JSON into normalized `NcaabGameClockState`
    records for `KXNCAAMB*`.

    When `michigan_resident=True` (default), every emitted state carries
    `read_only_oracle=True` so downstream consumers treat it strictly as a
    read-only oracle under the Michigan sports-contract injunction.
    """
    if not isinstance(payload, dict):
        return []

    registry = team_registry if team_registry is not None else CanonicalTeamRegistry()
    obs_ms = int(observed_ts_ms) if observed_ts_ms is not None else int(time.time() * 1000)
    ro_flag = bool(michigan_resident)
    results: List[NcaabGameClockState] = []

    # Format 1: ESPN Site API v2 (`{"events": [...]}`)
    events = payload.get("events")
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            game_id = str(ev.get("id") or "").strip()
            ev_date = str(ev.get("date") or "").strip()
            comps = ev.get("competitions")
            comp = comps[0] if isinstance(comps, list) and comps and isinstance(comps[0], dict) else ev

            competitors = comp.get("competitors")
            if not isinstance(competitors, list) or len(competitors) < 2:
                continue

            home_obj: Optional[Dict[str, Any]] = None
            away_obj: Optional[Dict[str, Any]] = None
            for c in competitors:
                if not isinstance(c, dict):
                    continue
                ha = str(c.get("homeAway") or "").strip().lower()
                if ha == "home":
                    home_obj = c
                elif ha == "away":
                    away_obj = c
            if home_obj is None or away_obj is None:
                home_obj, away_obj = competitors[0], competitors[1]

            def _team_fields(c_obj: Dict[str, Any]) -> Tuple[str, str, str]:
                t_obj = c_obj.get("team") if isinstance(c_obj.get("team"), dict) else {}
                tid = str(c_obj.get("id") or t_obj.get("id") or "").strip()
                name = str(
                    t_obj.get("displayName")
                    or t_obj.get("shortDisplayName")
                    or t_obj.get("location")
                    or t_obj.get("name")
                    or ""
                ).strip()
                abbr = str(t_obj.get("abbreviation") or name[:4]).strip().upper()
                return tid, name, abbr

            home_tid, home_raw, home_abbr = _team_fields(home_obj)
            away_tid, away_raw, away_abbr = _team_fields(away_obj)
            home_canon = registry.resolve(home_raw) or registry.resolve(home_abbr)
            away_canon = registry.resolve(away_raw) or registry.resolve(away_abbr)

            home_score = max(0, _safe_int(home_obj.get("score"), 0))
            away_score = max(0, _safe_int(away_obj.get("score"), 0))

            status = comp.get("status") if isinstance(comp.get("status"), dict) else {}
            if not status and isinstance(ev.get("status"), dict):
                status = ev["status"]
            st_type = status.get("type") if isinstance(status.get("type"), dict) else {}
            state_raw = str(st_type.get("state") or "in").strip().lower()
            if state_raw not in ("pre", "in", "post"):
                state_raw = "post" if bool(st_type.get("completed")) else "in"
            status_detail = str(
                st_type.get("shortDetail") or st_type.get("detail") or st_type.get("description") or state_raw
            ).strip()

            period = max(0, _safe_int(status.get("period"), 1 if state_raw == "in" else 0))
            disp_clock, clock_sec = _parse_clock_to_seconds(
                status.get("displayClock"), status.get("clock")
            )
            mins_rem = _compute_ncaab_minutes_remaining(period, clock_sec, state_raw)

            # Possession & bonus from `situation`
            situation = comp.get("situation") if isinstance(comp.get("situation"), dict) else {}
            poss_raw = situation.get("possession") or situation.get("possessionText")
            possession_team: Optional[str] = None
            if poss_raw is not None:
                p_str = str(poss_raw).strip()
                if p_str and p_str == home_tid:
                    possession_team = home_canon or home_raw
                elif p_str and p_str == away_tid:
                    possession_team = away_canon or away_raw
                elif p_str:
                    possession_team = registry.resolve(p_str) or p_str
            elif isinstance(situation.get("lastPlay"), dict):
                lp_team = situation["lastPlay"].get("team")
                if isinstance(lp_team, dict):
                    lp_id = str(lp_team.get("id") or "").strip()
                    if lp_id == home_tid:
                        possession_team = home_canon or home_raw
                    elif lp_id == away_tid:
                        possession_team = away_canon or away_raw

            bonus_home = bool(situation.get("homeBonus", False))
            bonus_away = bool(situation.get("awayBonus", False))

            hint = _format_kalshi_ncaab_hint(
                ev_date, home_canon or home_abbr, away_canon or away_abbr, obs_ms
            )
            pair_key_a = (away_canon or away_abbr)[:4]
            pair_key_b = (home_canon or home_abbr)[:4]
            pair_id = f"NCAAB-{pair_key_a}-{pair_key_b}-{game_id or 'LIVE'}"

            results.append(
                NcaabGameClockState(
                    game_id=game_id or pair_id,
                    pair_id=pair_id,
                    kalshi_series_prefix="KXNCAAMB",
                    kalshi_ticker_hint=hint,
                    home_team_raw=home_raw,
                    away_team_raw=away_raw,
                    home_team_canonical=home_canon,
                    away_team_canonical=away_canon,
                    home_score=home_score,
                    away_score=away_score,
                    home_lead=home_score - away_score,
                    period=period,
                    display_clock=disp_clock,
                    clock_seconds_in_period=clock_sec,
                    minutes_remaining=mins_rem,
                    status_state=state_raw,
                    status_detail=status_detail,
                    possession_team=possession_team,
                    bonus_home=bonus_home,
                    bonus_away=bonus_away,
                    read_only_oracle=ro_flag,
                    observed_ts_ms=obs_ms,
                    source_feed="ESPN_KEYLESS",
                )
            )
        return results

    # Format 2: NCAA Casablanca (`{"games": [{"game": {...}}]}`)
    games = payload.get("games")
    if isinstance(games, list):
        for wrapper in games:
            g = wrapper.get("game") if isinstance(wrapper, dict) and isinstance(wrapper.get("game"), dict) else wrapper
            if not isinstance(g, dict):
                continue
            game_id = str(g.get("gameID") or g.get("id") or "").strip()
            home_obj = g.get("home") if isinstance(g.get("home"), dict) else {}
            away_obj = g.get("away") if isinstance(g.get("away"), dict) else {}
            home_names = home_obj.get("names") if isinstance(home_obj.get("names"), dict) else {}
            away_names = away_obj.get("names") if isinstance(away_obj.get("names"), dict) else {}

            home_raw = str(home_names.get("full") or home_names.get("short") or "").strip()
            away_raw = str(away_names.get("full") or away_names.get("short") or "").strip()
            home_abbr = str(home_names.get("char6") or home_raw[:4]).strip().upper()
            away_abbr = str(away_names.get("char6") or away_raw[:4]).strip().upper()
            if not home_raw and not away_raw:
                continue

            home_canon = registry.resolve(home_raw) or registry.resolve(home_abbr)
            away_canon = registry.resolve(away_raw) or registry.resolve(away_abbr)
            home_score = max(0, _safe_int(home_obj.get("score"), 0))
            away_score = max(0, _safe_int(away_obj.get("score"), 0))

            raw_state = str(g.get("gameState") or "live").strip().lower()
            state_norm = "post" if raw_state == "final" else ("pre" if raw_state == "pre" else "in")
            raw_period = str(g.get("currentPeriod") or "1").strip().upper()
            if "OT" in raw_period:
                period = 3
            elif raw_period.startswith("2"):
                period = 2
            elif raw_period.startswith("1"):
                period = 1
            else:
                period = max(0, _safe_int(raw_period, 1))

            disp_clock, clock_sec = _parse_clock_to_seconds(g.get("contestClock"), None)
            mins_rem = _compute_ncaab_minutes_remaining(period, clock_sec, state_norm)
            hint = _format_kalshi_ncaab_hint(
                str(g.get("startTimeEpoch") or ""),
                home_canon or home_abbr,
                away_canon or away_abbr,
                obs_ms,
            )
            pair_id = f"NCAAB-{(away_canon or away_abbr)[:4]}-{(home_canon or home_abbr)[:4]}-{game_id or 'NCAA'}"
            results.append(
                NcaabGameClockState(
                    game_id=game_id or pair_id,
                    pair_id=pair_id,
                    kalshi_series_prefix="KXNCAAMB",
                    kalshi_ticker_hint=hint,
                    home_team_raw=home_raw,
                    away_team_raw=away_raw,
                    home_team_canonical=home_canon,
                    away_team_canonical=away_canon,
                    home_score=home_score,
                    away_score=away_score,
                    home_lead=home_score - away_score,
                    period=period,
                    display_clock=disp_clock,
                    clock_seconds_in_period=clock_sec,
                    minutes_remaining=mins_rem,
                    status_state=state_norm,
                    status_detail=raw_period or state_norm,
                    possession_team=None,
                    bonus_home=False,
                    bonus_away=False,
                    read_only_oracle=ro_flag,
                    observed_ts_ms=obs_ms,
                    source_feed="NCAA_CASABLANCA_KEYLESS",
                )
            )
    return results


class KeylessNcaabScoreboardPoller:
    """SSRF/TLS-hardened async poller for keyless ESPN / NCAA Men's Basketball scoreboards."""

    def __init__(
        self,
        *,
        scoreboard_url: str = ESPN_NCAAB_SCOREBOARD_URL,
        allowed_hosts: Iterable[str] = ALLOWED_NCAAB_ORACLE_HOSTS,
        timeout_sec: float = 10.0,
        max_bytes: int = 4_194_304,
        michigan_resident: bool = True,
        team_registry: Optional[CanonicalTeamRegistry] = None,
        http_fetcher: Optional[HttpJsonFetcher] = None,
    ) -> None:
        self.allowed_hosts: FrozenSet[str] = frozenset(h.strip().lower() for h in allowed_hosts if h.strip())
        self.timeout_sec = _require_finite_float("timeout_sec", timeout_sec, strictly_positive=True, max_val=120.0)
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError(f"max_bytes must be a positive int (got {max_bytes!r})")
        self.max_bytes = max_bytes
        self.michigan_resident = bool(michigan_resident)
        self.team_registry = team_registry if team_registry is not None else CanonicalTeamRegistry()
        self._http_fetcher = http_fetcher
        self.scoreboard_url = self._validate_url(scoreboard_url)

    def _validate_url(self, url: str) -> str:
        clean = validate_outbound_https_url(url, allow_loopback_override=False, resolve_dns=False)
        host = (urllib.parse.urlsplit(clean).hostname or "").lower()
        if host not in self.allowed_hosts:
            raise PermissionError(
                f"Outbound host {redact_secrets(host)!r} is not in pinned ESPN/NCAA allowlist"
            )
        return clean

    def _sync_fetch(self, url: str) -> object:
        clean = self._validate_url(url)
        req = urllib.request.Request(
            clean,
            headers={"User-Agent": "MFAMS-Edge-Finder/OR02", "Accept": "application/json"},
            method="GET",
        )
        _, raw_bytes = open_hardened_https(
            req,
            timeout_sec=self.timeout_sec,
            max_bytes=self.max_bytes,
            allowed_hosts=self.allowed_hosts,
        )
        return json.loads(raw_bytes.decode("utf-8"))

    async def poll_once(self, *, observed_ts_ms: Optional[int] = None) -> List[NcaabGameClockState]:
        clean = self._validate_url(self.scoreboard_url)
        if self._http_fetcher is not None:
            res = self._http_fetcher(clean, None)
            payload = await res if (asyncio.iscoroutine(res) or isinstance(res, Awaitable)) else res
        else:
            payload = await asyncio.to_thread(self._sync_fetch, clean)
        return parse_espn_ncaab_scoreboard(
            payload,
            team_registry=self.team_registry,
            observed_ts_ms=observed_ts_ms,
            michigan_resident=self.michigan_resident,
        )


# ═══════════════════════════════════════════════════════════════════════════
# OR-03: 12-QUARTER EARNINGS-CALL BASE-RATE SQLITE STORE
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class EarningsBaseRateEstimate:
    """12-quarter empirical base rate and Laplace-smoothed Beta prior for `(ticker, phrase)`."""

    ticker: str
    phrase: str
    window_quarters: int
    quarters_observed: int
    quarters_mentioned: int
    empirical_rate: float
    laplace_prior: float
    laplace_alpha: float
    laplace_beta: float
    prepared_remarks_rate: float
    exec_qa_only_rate: float
    analyst_only_false_positive_quarters: int
    total_exec_prepared_mentions: int
    total_exec_qa_mentions: int
    total_analyst_qa_mentions: int
    recent_quarters: Tuple[str, ...] = field(default_factory=tuple)


class EarningsBaseRateStore:
    """
    SQLite-backed 12-quarter historical executive word-mention database.
    Supports `":memory:"` for fast offline unit tests and hardened file paths
    for persistent production deployments.
    """

    _SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS earnings_phrase_observations (
        ticker TEXT NOT NULL,
        phrase TEXT NOT NULL,
        quarter TEXT NOT NULL,
        mentioned INTEGER NOT NULL CHECK(mentioned IN (0, 1)),
        exec_prepared_count INTEGER NOT NULL DEFAULT 0 CHECK(exec_prepared_count >= 0),
        exec_qa_count INTEGER NOT NULL DEFAULT 0 CHECK(exec_qa_count >= 0),
        analyst_qa_count INTEGER NOT NULL DEFAULT 0 CHECK(analyst_qa_count >= 0),
        call_date TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (ticker, phrase, quarter)
    );
    CREATE INDEX IF NOT EXISTS idx_earnings_ticker_phrase_qtr
        ON earnings_phrase_observations (ticker, phrase, quarter DESC);
    """

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(self._SCHEMA_SQL)
        self._conn.commit()
        if self.db_path != ":memory:":
            try:
                harden_sqlite_permissions(Path(self.db_path))
            except OSError:
                pass

    def __enter__(self) -> "EarningsBaseRateStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()

    def record_quarter(
        self,
        ticker: str,
        phrase: str,
        quarter: str,
        *,
        mentioned: Optional[bool] = None,
        exec_prepared_count: int = 0,
        exec_qa_count: int = 0,
        analyst_qa_count: int = 0,
        call_date: str = "",
    ) -> None:
        """
        Upserts a single quarter's executive & analyst phrase mention counts.
        If `mentioned` is omitted, infers `(exec_prepared_count + exec_qa_count) > 0`
        (analyst Q&A mentions do NOT count toward executive mention settlement).
        """
        t_clean = _normalize_ticker(ticker)
        p_clean = _normalize_phrase(phrase)
        q_clean = _normalize_quarter_key(quarter)

        for cname, cval in (
            ("exec_prepared_count", exec_prepared_count),
            ("exec_qa_count", exec_qa_count),
            ("analyst_qa_count", analyst_qa_count),
        ):
            if isinstance(cval, bool) or not isinstance(cval, int) or cval < 0:
                raise ValueError(f"{cname} must be a non-negative int (got {cval!r})")

        exec_mentioned = (
            bool(mentioned)
            if mentioned is not None
            else (exec_prepared_count + exec_qa_count) > 0
        )

        self._conn.execute(
            """
            INSERT OR REPLACE INTO earnings_phrase_observations
                (ticker, phrase, quarter, mentioned, exec_prepared_count, exec_qa_count, analyst_qa_count, call_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                t_clean,
                p_clean,
                q_clean,
                1 if exec_mentioned else 0,
                exec_prepared_count,
                exec_qa_count,
                analyst_qa_count,
                str(call_date or "").strip(),
            ),
        )
        self._conn.commit()

    def record_many(self, rows: Sequence[Dict[str, Any]]) -> int:
        """Bulk upserts historical quarter observation dicts."""
        count = 0
        for row in rows:
            raw_prep = row.get("exec_prepared_count", 0)
            raw_eqa = row.get("exec_qa_count", 0)
            raw_aqa = row.get("analyst_qa_count", 0)
            self.record_quarter(
                ticker=str(row["ticker"]),
                phrase=str(row["phrase"]),
                quarter=str(row["quarter"]),
                mentioned=row.get("mentioned"),
                exec_prepared_count=raw_prep if isinstance(raw_prep, bool) else int(raw_prep),
                exec_qa_count=raw_eqa if isinstance(raw_eqa, bool) else int(raw_eqa),
                analyst_qa_count=raw_aqa if isinstance(raw_aqa, bool) else int(raw_aqa),
                call_date=str(row.get("call_date", "")),
            )
            count += 1
        return count

    def get_base_rate(
        self,
        ticker: str,
        phrase: str,
        *,
        window_quarters: int = DEFAULT_BASE_RATE_WINDOW_QUARTERS,
        laplace_alpha: float = 1.0,
        laplace_beta: float = 1.0,
    ) -> EarningsBaseRateEstimate:
        """
        Computes the trailing `window_quarters` (default 12) empirical executive
        mention rate and Laplace-smoothed prior `(k + alpha) / (n + alpha + beta)`.
        """
        t_clean = _normalize_ticker(ticker)
        p_clean = _normalize_phrase(phrase)
        if isinstance(window_quarters, bool) or not isinstance(window_quarters, int) or window_quarters < 1:
            raise ValueError(f"window_quarters must be an int >= 1 (got {window_quarters!r})")
        alpha = _require_finite_float("laplace_alpha", laplace_alpha, strictly_positive=True)
        beta = _require_finite_float("laplace_beta", laplace_beta, strictly_positive=True)

        cur = self._conn.execute(
            """
            SELECT quarter, mentioned, exec_prepared_count, exec_qa_count, analyst_qa_count
            FROM earnings_phrase_observations
            WHERE ticker = ? AND phrase = ?
            ORDER BY quarter DESC
            LIMIT ?
            """,
            (t_clean, p_clean, window_quarters),
        )
        rows = cur.fetchall()
        n = len(rows)
        k = sum(int(r["mentioned"]) for r in rows)
        prep_quarters = sum(1 for r in rows if int(r["exec_prepared_count"]) > 0)
        qa_only_quarters = sum(
            1 for r in rows if int(r["exec_prepared_count"]) == 0 and int(r["exec_qa_count"]) > 0
        )
        analyst_only_fp = sum(
            1
            for r in rows
            if int(r["analyst_qa_count"]) > 0 and int(r["mentioned"]) == 0
        )
        tot_prep = sum(int(r["exec_prepared_count"]) for r in rows)
        tot_eqa = sum(int(r["exec_qa_count"]) for r in rows)
        tot_aqa = sum(int(r["analyst_qa_count"]) for r in rows)

        empirical = round(k / n, 6) if n > 0 else 0.0
        laplace = round((k + alpha) / (n + alpha + beta), 6)
        prep_rate = round(prep_quarters / n, 6) if n > 0 else 0.0
        qa_only_rate = round(qa_only_quarters / n, 6) if n > 0 else 0.0

        return EarningsBaseRateEstimate(
            ticker=t_clean,
            phrase=p_clean,
            window_quarters=window_quarters,
            quarters_observed=n,
            quarters_mentioned=k,
            empirical_rate=empirical,
            laplace_prior=laplace,
            laplace_alpha=alpha,
            laplace_beta=beta,
            prepared_remarks_rate=prep_rate,
            exec_qa_only_rate=qa_only_rate,
            analyst_only_false_positive_quarters=analyst_only_fp,
            total_exec_prepared_mentions=tot_prep,
            total_exec_qa_mentions=tot_eqa,
            total_analyst_qa_mentions=tot_aqa,
            recent_quarters=tuple(str(r["quarter"]) for r in rows),
        )

    def list_tracked_phrases(self, ticker: Optional[str] = None) -> List[Tuple[str, str]]:
        """Lists distinct `(ticker, phrase)` pairs stored in the database."""
        if ticker is not None:
            t_clean = _normalize_ticker(ticker)
            cur = self._conn.execute(
                "SELECT DISTINCT ticker, phrase FROM earnings_phrase_observations WHERE ticker = ? ORDER BY phrase",
                (t_clean,),
            )
        else:
            cur = self._conn.execute(
                "SELECT DISTINCT ticker, phrase FROM earnings_phrase_observations ORDER BY ticker, phrase"
            )
        return [(str(r["ticker"]), str(r["phrase"])) for r in cur.fetchall()]


# ═══════════════════════════════════════════════════════════════════════════
# OR-03: STREAMING TRANSCRIPT CHUNKER (EXEC PREPARED VS. ANALYST Q&A)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class TranscriptChunkResult:
    """Normalized streaming earnings-call chunk with executive vs. analyst attribution."""

    pair_id: str
    ticker: str
    chunk_index: int
    speaker: str
    speaker_role: str  # EXECUTIVE | ANALYST | OPERATOR | UNKNOWN
    section: str  # PREPARED_REMARKS | QA
    normalized_text: str
    observed_ts_ms: int
    matched_phrases: Tuple[str, ...]
    counts_as_executive_mention: bool
    mention_bucket: str  # EXEC_PREPARED | EXEC_QA | ANALYST_QA | OPERATOR_IGNORED | NONE
    qa_questions_elapsed: int
    telemetry_event: TelemetryEvent


class EarningsTranscriptChunker:
    """
    Stateful streaming earnings-call transcript chunk normalizer.

    Separates:
      * **Executive Prepared Remarks (`EXEC_PREPARED`)** -> counts toward Kalshi mention contracts.
      * **Executive Q&A Answers (`EXEC_QA`)** -> counts toward Kalshi mention contracts.
      * **Analyst Q&A Questions (`ANALYST_QA`)** -> tracked separately, NEVER counts as an
        executive mention (`counts_as_executive_mention=False`).
      * **Operator / Moderator Prompts (`OPERATOR_IGNORED`)** -> drives `PREPARED_REMARKS -> QA`
        state transitions without triggering false mention fills.
    """

    def __init__(
        self,
        *,
        pair_id: str,
        ticker: str,
        target_phrases: Sequence[str],
        executive_names: Iterable[str] = (),
        analyst_names: Iterable[str] = (),
        base_rate: Optional[EarningsBaseRateEstimate] = None,
        expected_prepared_chunks: int = 12,
        qa_expected_questions: float = 10.0,
    ) -> None:
        self.pair_id = str(pair_id).strip()
        if not self.pair_id:
            raise ValueError("pair_id must be non-empty")
        self.ticker = _normalize_ticker(ticker)
        self.target_phrases: Tuple[str, ...] = tuple(
            dict.fromkeys(_normalize_phrase(p) for p in target_phrases)
        )
        if not self.target_phrases:
            raise ValueError("target_phrases must contain at least one phrase")

        self._phrase_patterns: Dict[str, re.Pattern[str]] = {
            p: re.compile(r"(?i)(?<!\w)" + re.escape(p) + r"(?!\w)")
            for p in self.target_phrases
        }
        self._exec_names: FrozenSet[str] = frozenset(n.strip().lower() for n in executive_names if n.strip())
        self._analyst_names: FrozenSet[str] = frozenset(n.strip().lower() for n in analyst_names if n.strip())
        self.base_rate = base_rate
        self.expected_prepared_chunks = max(1, int(expected_prepared_chunks))
        self.qa_expected_questions = _require_finite_float(
            "qa_expected_questions", qa_expected_questions, min_val=0.0
        )

        self.current_section: str = "PREPARED_REMARKS"
        self.chunk_count: int = 0
        self.prepared_chunks_seen: int = 0
        self.qa_questions_elapsed: int = 0
        self.exec_prepared_counts: Dict[str, int] = {p: 0 for p in self.target_phrases}
        self.exec_qa_counts: Dict[str, int] = {p: 0 for p in self.target_phrases}
        self.analyst_qa_counts: Dict[str, int] = {p: 0 for p in self.target_phrases}

    def _classify_role(self, speaker: str, explicit_role: Optional[str]) -> str:
        if explicit_role:
            r_up = explicit_role.strip().upper()
            if r_up in ("EXECUTIVE", "EXEC", "MANAGEMENT", "CEO", "CFO", "COMPANY"):
                return "EXECUTIVE"
            if r_up in ("ANALYST", "QUESTIONER", "PARTICIPANT", "BUY_SIDE", "SELL_SIDE"):
                return "ANALYST"
            if r_up in ("OPERATOR", "MODERATOR"):
                return "OPERATOR"

        sp_low = speaker.strip().lower()
        if not sp_low:
            return "EXECUTIVE" if self.current_section == "PREPARED_REMARKS" else "UNKNOWN"
        if _OPERATOR_RE.search(sp_low):
            return "OPERATOR"
        if any(name in sp_low for name in self._exec_names):
            return "EXECUTIVE"
        if any(name in sp_low for name in self._analyst_names):
            return "ANALYST"
        if _EXECUTIVE_TITLE_RE.search(sp_low):
            return "EXECUTIVE"
        if _ANALYST_HINT_RE.search(sp_low):
            return "ANALYST"
        # During prepared remarks, unnamed/unaffiliated speakers are management
        if self.current_section == "PREPARED_REMARKS":
            return "EXECUTIVE"
        return "UNKNOWN"

    def process_chunk(
        self,
        text: str,
        *,
        speaker: str = "",
        role: Optional[str] = None,
        section_override: Optional[str] = None,
        observed_ts_ms: Optional[int] = None,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
    ) -> TranscriptChunkResult:
        """Normalizes one streaming transcript chunk and updates call section & phrase counts."""
        obs_ms = int(observed_ts_ms) if observed_ts_ms is not None else int(time.time() * 1000)
        norm_text = re.sub(r"\s+", " ", str(text or "").strip())

        # Determine section transition
        if section_override:
            sec_up = section_override.strip().upper()
            if sec_up in ("QA", "Q&A", "QUESTION_AND_ANSWER"):
                self.current_section = "QA"
            elif sec_up in ("PREPARED", "PREPARED_REMARKS"):
                self.current_section = "PREPARED_REMARKS"
        elif self.current_section == "PREPARED_REMARKS" and _QA_TRANSITION_RE.search(norm_text):
            self.current_section = "QA"

        speaker_role = self._classify_role(speaker, role)
        if speaker_role == "ANALYST" and self.current_section == "PREPARED_REMARKS":
            # An analyst speaking automatically signifies we are in Q&A
            self.current_section = "QA"

        if self.current_section == "PREPARED_REMARKS":
            self.prepared_chunks_seen += 1
        elif speaker_role == "ANALYST":
            self.qa_questions_elapsed += 1

        matched: List[str] = []
        for phrase, pat in self._phrase_patterns.items():
            hits = len(pat.findall(norm_text))
            if hits > 0:
                matched.append(phrase)
                if speaker_role == "EXECUTIVE":
                    if self.current_section == "PREPARED_REMARKS":
                        self.exec_prepared_counts[phrase] += hits
                    else:
                        self.exec_qa_counts[phrase] += hits
                elif speaker_role == "ANALYST":
                    self.analyst_qa_counts[phrase] += hits

        counts_exec = bool(speaker_role == "EXECUTIVE" and matched)
        if not matched:
            bucket = "NONE"
        elif speaker_role == "EXECUTIVE":
            bucket = "EXEC_PREPARED" if self.current_section == "PREPARED_REMARKS" else "EXEC_QA"
        elif speaker_role == "ANALYST":
            bucket = "ANALYST_QA"
        elif speaker_role == "OPERATOR":
            bucket = "OPERATOR_IGNORED"
        else:
            bucket = "NONE"

        prep_prob = self.base_rate.laplace_prior if self.base_rate is not None else 0.38
        prep_frac = (
            1.0
            if self.current_section == "QA"
            else min(1.0, self.prepared_chunks_seen / float(self.expected_prepared_chunks))
        )

        # Feed sanitized text into Pod3 `EARNINGS_TRANSCRIPT` ONLY if executive spoke (or pass empty snippet
        # for analyst/operator chunks so downstream keyword triggers cannot misfire on analyst questions!)
        pod3_snippet = norm_text if speaker_role == "EXECUTIVE" else ""
        tel = TranscriptAndNcaabNormalizer.normalize_earnings_transcript_chunk(
            pair_id=self.pair_id,
            observed_ts_ms=obs_ms,
            snippet=pod3_snippet,
            published_ts_ms=published_ts_ms,
            recv_ns=recv_ns,
            prepared_remarks_prob=prep_prob,
            prepared_fraction_elapsed=prep_frac,
            qa_expected_questions=self.qa_expected_questions,
            qa_questions_elapsed=float(self.qa_questions_elapsed),
            speaker=speaker or speaker_role,
            section=self.current_section,
        )

        idx = self.chunk_count
        self.chunk_count += 1
        return TranscriptChunkResult(
            pair_id=self.pair_id,
            ticker=self.ticker,
            chunk_index=idx,
            speaker=speaker,
            speaker_role=speaker_role,
            section=self.current_section,
            normalized_text=norm_text,
            observed_ts_ms=obs_ms,
            matched_phrases=tuple(matched),
            counts_as_executive_mention=counts_exec,
            mention_bucket=bucket,
            qa_questions_elapsed=self.qa_questions_elapsed,
            telemetry_event=tel,
        )

    def commit_to_store(
        self,
        store: EarningsBaseRateStore,
        quarter: str,
        *,
        call_date: str = "",
    ) -> Dict[str, Dict[str, int]]:
        """Persists accumulated call mention counts into `EarningsBaseRateStore`."""
        summary: Dict[str, Dict[str, int]] = {}
        for phrase in self.target_phrases:
            ep = self.exec_prepared_counts[phrase]
            eq = self.exec_qa_counts[phrase]
            aq = self.analyst_qa_counts[phrase]
            store.record_quarter(
                self.ticker,
                phrase,
                quarter,
                exec_prepared_count=ep,
                exec_qa_count=eq,
                analyst_qa_count=aq,
                call_date=call_date,
            )
            summary[phrase] = {
                "exec_prepared_count": ep,
                "exec_qa_count": eq,
                "analyst_qa_count": aq,
                "mentioned": 1 if (ep + eq) > 0 else 0,
            }
        return summary


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT SNAPSHOT BUILDER (OFFLINE DETERMINISTIC DEMO)
# ═══════════════════════════════════════════════════════════════════════════


def build_default_ncaab_and_transcript_snapshot(*, michigan_resident: bool = True) -> Dict[str, Any]:
    """
    Builds a deterministic offline snapshot combining:
      * OR-02: Keyless ESPN Men's Basketball live clock state (`KXNCAAMB*`,
        `read_only_oracle=True` inside Michigan).
      * OR-03: 12-quarter `EarningsBaseRateStore(':memory:')` empirical & Laplace
        priors + `EarningsTranscriptChunker` distinguishing executive prepared
        remarks / Q&A from analyst Q&A false positives.
    """
    obs_ms = 1_764_000_000_000

    # 1. OR-02 sample keyless ESPN scoreboard payload
    espn_payload = {
        "events": [
            {
                "id": "401700123",
                "date": "2026-11-22T01:00:00Z",
                "competitions": [
                    {
                        "competitors": [
                            {
                                "id": "130",
                                "homeAway": "home",
                                "score": "68",
                                "team": {"id": "130", "displayName": "Michigan Wolverines", "abbreviation": "MICH"},
                            },
                            {
                                "id": "222",
                                "homeAway": "away",
                                "score": "64",
                                "team": {"id": "222", "displayName": "Villanova Wildcats", "abbreviation": "VILL"},
                            },
                        ],
                        "status": {
                            "clock": 272.0,
                            "displayClock": "4:32",
                            "period": 2,
                            "type": {"state": "in", "shortDetail": "4:32 - 2nd"},
                        },
                        "situation": {
                            "possession": "130",
                            "homeBonus": True,
                            "awayBonus": False,
                        },
                    }
                ],
            }
        ]
    }
    ncaab_states = parse_espn_ncaab_scoreboard(
        espn_payload,
        observed_ts_ms=obs_ms,
        michigan_resident=michigan_resident,
    )

    # 2. OR-03 12-quarter SQLite base-rate store (`:memory:`)
    quarters_12 = [
        ("2023Q2", 1, 0, 1),
        ("2023Q3", 1, 1, 0),
        ("2023Q4", 0, 0, 2),  # Analyst-only false positive quarter
        ("2024Q1", 1, 0, 0),
        ("2024Q2", 1, 1, 1),
        ("2024Q3", 2, 0, 1),
        ("2024Q4", 0, 1, 1),  # Exec Q&A only
        ("2025Q1", 2, 1, 0),
        ("2025Q2", 1, 0, 0),
        ("2025Q3", 0, 0, 1),  # Analyst-only false positive quarter
        ("2025Q4", 3, 1, 1),
        ("2026Q1", 2, 0, 0),
    ]
    with EarningsBaseRateStore(":memory:") as store:
        for qtr, ep, eq, aq in quarters_12:
            store.record_quarter(
                "NVDA",
                "sovereign ai",
                qtr,
                exec_prepared_count=ep,
                exec_qa_count=eq,
                analyst_qa_count=aq,
            )
        nvda_base_rate = store.get_base_rate("NVDA", "sovereign ai", window_quarters=12)

        # 3. OR-03 streaming transcript chunker
        chunker = EarningsTranscriptChunker(
            pair_id="KXEARNINGSMENTIONNVDA-26Q2-SOVEREIGNAI",
            ticker="NVDA",
            target_phrases=("sovereign ai", "tariff"),
            executive_names=("Jensen Huang", "Colette Kress"),
            analyst_names=("Stacy Rasgon",),
            base_rate=nvda_base_rate,
        )
        chunks = [
            chunker.process_chunk(
                "Demand for sovereign AI infrastructure continues to accelerate across Europe and Asia.",
                speaker="Jensen Huang, CEO",
                observed_ts_ms=obs_ms + 1_000,
            ),
            chunker.process_chunk(
                "We will now begin the question-and-answer session. Our first question comes from Stacy Rasgon.",
                speaker="Operator",
                observed_ts_ms=obs_ms + 120_000,
            ),
            chunker.process_chunk(
                "Thanks Jensen. Could you quantify any tariff headwinds on data center gross margins?",
                speaker="Stacy Rasgon, Bernstein Research",
                observed_ts_ms=obs_ms + 135_000,
            ),
            chunker.process_chunk(
                "We are monitoring tariff policy closely, and sovereign AI bookings remain diversified.",
                speaker="Colette Kress, CFO",
                observed_ts_ms=obs_ms + 150_000,
            ),
        ]

    return sanitize_json_payload(
        {
            "module": "OR-02_OR-03_NCAAB_AND_TRANSCRIPT_FEEDS",
            "michigan_resident": bool(michigan_resident),
            "or02_ncaab_clock": {
                "games_parsed": len(ncaab_states),
                "all_read_only_oracle": all(g.read_only_oracle for g in ncaab_states),
                "games": [asdict(g) for g in ncaab_states],
            },
            "or03_earnings_base_rate": asdict(nvda_base_rate),
            "or03_transcript_stream": {
                "chunks_processed": len(chunks),
                "exec_prepared_counts": dict(chunker.exec_prepared_counts),
                "exec_qa_counts": dict(chunker.exec_qa_counts),
                "analyst_qa_counts": dict(chunker.analyst_qa_counts),
                "chunk_summaries": [
                    {
                        "chunk_index": c.chunk_index,
                        "speaker": c.speaker,
                        "speaker_role": c.speaker_role,
                        "section": c.section,
                        "matched_phrases": list(c.matched_phrases),
                        "counts_as_executive_mention": c.counts_as_executive_mention,
                        "mention_bucket": c.mention_bucket,
                    }
                    for c in chunks
                ],
            },
        }
    )
