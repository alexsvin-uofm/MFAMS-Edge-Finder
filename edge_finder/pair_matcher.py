# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // DETERMINISTIC INSTRUMENT PAIR MATCHER     ·░▒▓ ║
# ║ ──── Kalshi Events/Markets × Polymarket Gamma V1/V2 Catalog Aligner ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Deterministic Cross-Venue Instrument Discovery & Settlement-Parity Engine.

WHY THIS MODULE TREATS MATCHING AS AN INSTRUMENT-MASTER JOIN (NOT FUZZY NLP)
----------------------------------------------------------------------------
Prototype cross-exchange bots frequently match Kalshi and Polymarket contracts
by running Levenshtein / cosine similarity (`score >= 0.85`) over market titles.
In production prediction markets, naive string similarity causes four fatal errors:

  1. **Homograph Collision**:
     `"Michigan Wolverines"` vs. `"Michigan State Spartans"` or `"Miami (FL)"` vs.
     `"Miami (OH)"` playing on the same Saturday afternoon exceed fuzzy thresholds
     on shared tokens (`"Michigan Winner?"`), pairing two completely unrelated games.
  2. **Outcome Polarity Inversion (2x Directional Blowup)**:
     Kalshi lists *two* separate binary YES/NO child markets per game under one
     `event_ticker` (e.g., `...-MICH` where `YES == Michigan` and `...-VILL` where
     `YES == Villanova`), whereas Polymarket Gamma lists *one* market whose
     `outcomes` and `clobTokenIds` arrive as double-encoded JSON strings such as
     `"[\"Villanova\", \"Michigan\"]"`. Blindly mapping `clobTokenIds[0]` to `YES`
     pairs `Kalshi YES (Michigan)` with `Polymarket NO (not Villanova == Michigan)`
     — buying Michigan twice and losing 100% of both legs if Villanova wins!
  3. **UTC Midnight vs. Local Tip-Off Date Skew**:
     Polymarket `gameStartTime` is UTC ISO-8601 (`"2026-11-22T01:00:00Z"` for an
     8:00 PM ET tip-off on Nov 21), while Kalshi's `latest_expiration_time` is a
     settlement deadline days later and its true local game date is encoded in
     `event_ticker` (`26NOV21`). Comparing raw UTC dates misses every prime-time
     evening game in North America.
  4. **Hook & Settlement-Rule Basis Risk**:
     Matching a `-4.0` spread (push-eligible) with a `-4.5` spread (half-point hook),
     matching a 3-way regulation market (`Team A / Draw / Team B`) with a 2-way
     overtime market, or matching Kalshi's The Weather Company (`TWC`) city high
     with a Polymarket airport-specific `NWS KORD` station creates unhedged middle
     states where **both** legs can settle at `$0.00`.

FOUR-STAGE PIPELINE IMPLEMENTED HERE
------------------------------------
1. **Structured Catalog Ingestion**:
   Queries Kalshi (`GET /trade-api/v2/events?series_ticker=...&with_nested_markets=true`)
   and Polymarket Gamma (`GET https://gamma-api.polymarket.com/events`, scanning both
   default CTF `v1` `clobTokenIds` and Protocol `v2` `positionIds`).
2. **Canonical Entity, Date & Strike Keying**:
   Normalizes teams through `CanonicalTeamRegistry`, converts Polymarket `gameStartTime`
   to `America/New_York` calendar dates to match Kalshi's `YYMMMDD` ticker token, and
   aligns market subtype (`MONEYLINE`, `SPREAD`, `TOTAL`, `WEATHER_HIGH`) + exact
   half-point strike (`floor_strike` / `cap_strike` <-> `line`).
3. **Label-Indexed Token Polarity & Single-Subscription Deduplication**:
   Selects one canonical Kalshi child market per game/line and resolves Polymarket's
   `poly_yes_token_id` and `poly_no_token_id` strictly by matching outcome labels
   (never array index `0`), optionally cross-checking initial midpoint divergence.
4. **Settlement Rule Parity Gate (`rule_verified`)**:
   Verifies overtime inclusion on sports moneylines and oracle/ICAO station parity on
   weather/threshold contracts. Pairs with unverified or diverging settlement prose
   are still emitted with `rule_verified = False` and explicit `settlement_notes` so
   the Cockpit UI can display spreads while strategies refuse automated execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import json
import re
import urllib.parse
import urllib.request
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

from .models import MatchedPair
from .storage import LedgerStore


KALSHI_REST_V2_EVENTS = "https://external-api.kalshi.com/trade-api/v2/events"
POLY_GAMMA_EVENTS = "https://gamma-api.polymarket.com/events"

EASTERN_TZ = ZoneInfo("America/New_York")

# Injectable HTTP JSON client `(url, optional_headers) -> decoded_json` for offline unit tests
HttpGetJson = Callable[[str, Optional[Dict[str, str]]], object]

# Regex extracting Kalshi's embedded local date token, e.g. `26NOV21` inside `KXNCAAMBGAME-26NOV21MICHVILL`
_KALSHI_DATE_RE = re.compile(r"(?:^|-)(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d{2})")
_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Regex extracting ICAO airport weather station codes (e.g., KORD, KMDW, KNYC, KLGA, KJFK)
_ICAO_STATION_RE = re.compile(r"\b(K[A-Z]{3})\b")


def _default_http_get_json(url: str, headers: Optional[Dict[str, str]] = None) -> object:
    """Hardened TLS 1.2+ zero-redirect HTTPS JSON fetcher with 8 MiB response ceiling."""
    from .security_guard import open_hardened_https

    req_headers = {"User-Agent": "MFAMS-Edge-Finder/3.2", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    _, raw_bytes = open_hardened_https(req, timeout_sec=20.0, max_bytes=8_388_608)
    return json.loads(raw_bytes.decode("utf-8"))


def _clean_token_key(raw: str) -> str:
    """Normalizes punctuation, parentheticals, and whitespace into an uppercase lookup key."""
    s = raw.upper().strip()
    s = s.replace("&", " AND ").replace("'", "").replace(".", "")
    s = re.sub(r"[^A-Z0-9() ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class CanonicalTeamRegistry:
    """
    Deterministic alias-to-canonical-ID dictionary preventing fuzzy homograph collisions
    (such as `"Michigan"` vs. `"Michigan State"`, `"USC"` vs. `"South Carolina"`, or
    `"Miami (FL)"` vs. `"Miami (OH)"`).

    Every alias maps in O(1) time to an unambiguous canonical ID (e.g., `"MICHIGAN"`,
    `"MICHIGAN_STATE"`). Unknown strings are NEVER guessed via edit distance; callers must
    register explicit aliases or leave unmatched candidates quarantined.
    """

    DEFAULT_NCAAB_TEAMS: Dict[str, Tuple[str, ...]] = {
        "MICHIGAN": ("MICHIGAN", "MICHIGAN WOLVERINES", "UMICH", "U OF M", "MICH"),
        "MICHIGAN_STATE": ("MICHIGAN STATE", "MICHIGAN ST", "MICHIGAN STATE SPARTANS", "MSU"),
        "EASTERN_MICHIGAN": ("EASTERN MICHIGAN", "EASTERN MICHIGAN EAGLES", "EMU"),
        "WESTERN_MICHIGAN": ("WESTERN MICHIGAN", "WESTERN MICHIGAN BRONCOS", "WMU"),
        "CENTRAL_MICHIGAN": ("CENTRAL MICHIGAN", "CENTRAL MICHIGAN CHIPPEWAS", "CMU"),
        "VILLANOVA": ("VILLANOVA", "VILLANOVA WILDCATS", "NOVA", "VILL"),
        "CREIGHTON": ("CREIGHTON", "CREIGHTON BLUEJAYS", "CREI"),
        "UTAH": ("UTAH", "UTAH UTES"),
        "UTAH_STATE": ("UTAH STATE", "UTAH ST", "UTAH STATE AGGIES", "USU"),
        "MINNESOTA": ("MINNESOTA", "MINNESOTA GOLDEN GOPHERS", "MINN"),
        "BYU": ("BYU", "BRIGHAM YOUNG", "BYU COUGARS"),
        "WASHINGTON": ("WASHINGTON", "WASHINGTON HUSKIES", "UW", "WASH"),
        "WASHINGTON_STATE": ("WASHINGTON STATE", "WASHINGTON ST", "WASHINGTON STATE COUGARS", "WSU"),
        "ILLINOIS": ("ILLINOIS", "ILLINOIS FIGHTING ILLINI", "ILL", "UIUC"),
        "WINTHROP": ("WINTHROP", "WINTHROP EAGLES", "WIN"),
        "DUKE": ("DUKE", "DUKE BLUE DEVILS"),
        "NORTH_CAROLINA": ("NORTH CAROLINA", "NORTH CAROLINA TAR HEELS", "UNC"),
        "NORTHERN_COLORADO": ("NORTHERN COLORADO", "NORTHERN COLORADO BEARS", "UNCO"),
        "KANSAS": ("KANSAS", "KANSAS JAYHAWKS", "KU"),
        "KANSAS_STATE": ("KANSAS STATE", "KANSAS ST", "KANSAS STATE WILDCATS", "KSU"),
        "KENTUCKY": ("KENTUCKY", "KENTUCKY WILDCATS", "UK"),
        "PURDUE": ("PURDUE", "PURDUE BOILERMAKERS", "PUR"),
        "INDIANA": ("INDIANA", "INDIANA HOOSIERS", "IU", "IND"),
        "OHIO_STATE": ("OHIO STATE", "OHIO ST", "OHIO STATE BUCKEYES", "OSU"),
        "UCLA": ("UCLA", "UCLA BRUINS"),
        "USC": ("USC", "SOUTHERN CALIFORNIA", "USC TROJANS"),
        "SOUTH_CAROLINA": ("SOUTH CAROLINA", "SOUTH CAROLINA GAMECOCKS", "SCAR"),
        "MIAMI_FL": ("MIAMI FL", "MIAMI (FL)", "MIAMI HURRICANES", "MIA"),
        "MIAMI_OH": ("MIAMI OH", "MIAMI (OH)", "MIAMI REDHAWKS", "MIOH"),
        "UCONN": ("UCONN", "CONNECTICUT", "UCONN HUSKIES", "CONN"),
        "GONZAGA": ("GONZAGA", "GONZAGA BULLDOGS", "GONZ"),
        "ARIZONA": ("ARIZONA", "ARIZONA WILDCATS", "ARIZ"),
        "ARIZONA_STATE": ("ARIZONA STATE", "ARIZONA ST", "ARIZONA STATE SUN DEVILS", "ASU"),
        "HOUSTON": ("HOUSTON", "HOUSTON COUGARS", "HOU"),
        "ALABAMA": ("ALABAMA", "ALABAMA CRIMSON TIDE", "ALA", "BAMA"),
        "AUBURN": ("AUBURN", "AUBURN TIGERS", "AUB"),
        "TENNESSEE": ("TENNESSEE", "TENNESSEE VOLUNTEERS", "TENN", "VOLS"),
        "WISCONSIN": ("WISCONSIN", "WISCONSIN BADGERS", "WISC", "WIS"),
        "IOWA": ("IOWA", "IOWA HAWKEYES"),
        "IOWA_STATE": ("IOWA STATE", "IOWA ST", "IOWA STATE CYCLONES", "ISU"),
        "MARQUETTE": ("MARQUETTE", "MARQUETTE GOLDEN EAGLES", "MARQ"),
        "XAVIER": ("XAVIER", "XAVIER MUSKETEERS", "XAV"),
        "ST_JOHNS": ("ST JOHNS", "SAINT JOHNS", "ST JOHNS RED STORM", "SJU"),
        "BAYLOR": ("BAYLOR", "BAYLOR BEARS", "BAY"),
        "TEXAS": ("TEXAS", "TEXAS LONGHORNS", "TEX"),
        "TEXAS_TECH": ("TEXAS TECH", "TEXAS TECH RED RAIDERS", "TTU"),
        "FLORIDA": ("FLORIDA", "FLORIDA GATORS", "FLA", "UF"),
        "FLORIDA_STATE": ("FLORIDA STATE", "FLORIDA ST", "FLORIDA STATE SEMINOLES", "FSU"),
        "OREGON": ("OREGON", "OREGON DUCKS", "ORE"),
        "MARYLAND": ("MARYLAND", "MARYLAND TERRAPINS", "MD"),
        "RUTGERS": ("RUTGERS", "RUTGERS SCARLET KNIGHTS", "RUTG"),
        "PENN_STATE": ("PENN STATE", "PENN ST", "PENN STATE NITTANY LIONS", "PSU"),
        "NORTHWESTERN": ("NORTHWESTERN", "NORTHWESTERN WILDCATS", "NW"),
        "NEBRASKA": ("NEBRASKA", "NEBRASKA CORNHUSKERS", "NEB"),
    }

    def __init__(self, extra_aliases: Optional[Dict[str, Iterable[str]]] = None) -> None:
        self._alias_to_id: Dict[str, str] = {}
        self._sorted_phrases: List[Tuple[str, str]] = []
        for cid, aliases in self.DEFAULT_NCAAB_TEAMS.items():
            for alias in aliases:
                self.register_alias(cid, alias)
        if extra_aliases:
            for cid, aliases in extra_aliases.items():
                for alias in aliases:
                    self.register_alias(cid, alias)

    def register_alias(self, canonical_id: str, alias: str) -> None:
        """Registers an exact uppercase-normalized alias for `canonical_id`."""
        norm = _clean_token_key(alias)
        if not norm:
            return
        cid = canonical_id.upper().strip()
        self._alias_to_id[norm] = cid
        # Rebuild longest-phrase-first list so `"MICHIGAN STATE"` always matches BEFORE `"MICHIGAN"`
        # when scanning composite titles like `"Michigan State at Illinois Winner?"`.
        self._sorted_phrases = sorted(
            ((k, v) for k, v in self._alias_to_id.items() if len(k) >= 3),
            key=lambda kv: len(kv[0]),
            reverse=True,
        )

    def resolve(self, raw_label: str) -> Optional[str]:
        """
        Resolves a raw team label (e.g. `"Michigan"`, `"Villanova Wildcats"`, `"Wins by over 4.5: Michigan"`)
        to its canonical ID (`"MICHIGAN"`, `"VILLANOVA"`), or `None` if unknown.
        """
        cleaned = _clean_token_key(raw_label)
        if not cleaned:
            return None
        # 1. Exact whole-label lookup (fastest and safest path)
        if cleaned in self._alias_to_id:
            return self._alias_to_id[cleaned]
        # 2. Longest whole-word phrase scan (ensures `"MICHIGAN STATE"` consumes `"STATE"` first
        #    and never misfires as `"MICHIGAN"`).
        padded = f" {cleaned} "
        for phrase, cid in self._sorted_phrases:
            if len(phrase) < 4 and " " not in phrase:
                # Short 3-letter ticker codes (`"ILL"`, `"UNC"`) only match whole labels, not substrings
                continue
            if f" {phrase} " in padded:
                return cid
        return None

    def extract_two_teams_from_title(self, title: str) -> Optional[Tuple[str, str]]:
        """
        Parses head-to-head titles such as `"Michigan at Villanova Winner?"` or
        `"Villanova vs. Michigan"` by splitting on `at` / `vs` / `@` first so each half is
        resolved independently (eliminating substring shadowing).
        """
        norm = re.sub(r"\bWINNER\??$", "", title.strip(), flags=re.IGNORECASE).strip()
        parts = re.split(r"\s+(?:vs\.?|at|@|v\.?)\s+", norm, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            t1 = self.resolve(parts[0])
            t2 = self.resolve(parts[1])
            if t1 and t2 and t1 != t2:
                return (t1, t2)
        return None


# Map Kalshi weather series prefixes -> canonical city codes
WEATHER_SERIES_TO_CITY: Dict[str, str] = {
    "KXHIGHCHI": "CHICAGO",
    "KXHIGHNY": "NYC",
    "KXHIGHLAX": "LOS_ANGELES",
    "KXHIGHMIA": "MIAMI",
    "KXHIGHDEN": "DENVER",
    "KXHIGHAUS": "AUSTIN",
    "KXHIGHPHIL": "PHILADELPHIA",
}

CITY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "CHICAGO": ("CHICAGO",),
    "NYC": ("NEW YORK", "NYC", "CENTRAL PARK", "LAGUARDIA"),
    "LOS_ANGELES": ("LOS ANGELES", "LAX"),
    "MIAMI": ("MIAMI",),
    "DENVER": ("DENVER",),
    "AUSTIN": ("AUSTIN",),
    "PHILADELPHIA": ("PHILADELPHIA", "PHILLY"),
}


@dataclass(frozen=True)
class NormalizedKalshiLeg:
    """Structured representation of a single Kalshi binary market parsed from `/events` or `/markets`."""

    series_ticker: str
    event_ticker: str
    ticker: str
    title: str
    market_kind: str                  # 'MONEYLINE', 'SPREAD', 'TOTAL', or 'WEATHER_HIGH'
    game_date: str                    # Local 'YYYY-MM-DD' extracted from `event_ticker` (e.g. `26NOV21`)
    teams_sorted: Tuple[str, str]     # Sorted canonical IDs `(team_lo, team_hi)` or `("CITY", city)`
    yes_target: str                   # Canonical team ID for YES, `'OVER'` for totals, or `'ABOVE'` for weather
    strike_type: str                  # `'custom'`, `'greater'`, `'less'`, `'between'`
    strike_value: Optional[float]     # Half-point spread magnitude, game total, or temperature °F
    kalshi_mid_cents: Optional[float] # Optional initial mid-price for polarity sanity checks
    rules_text: str


@dataclass(frozen=True)
class NormalizedPolyMarket:
    """Structured representation of a single Polymarket Gamma market parsed from `/events`."""

    condition_id: str
    question: str
    market_kind: str                  # 'MONEYLINE', 'SPREAD', 'TOTAL', or 'WEATHER_HIGH'
    game_date: str                    # Eastern-Time 'YYYY-MM-DD' derived from `gameStartTime`
    teams_sorted: Tuple[str, str]
    outcomes: Tuple[str, ...]         # Decoded JSON list of outcome labels
    token_ids: Tuple[str, ...]        # Decoded JSON list of `clobTokenIds` (V1) or `positionIds` (V2)
    outcome_mids_cents: Tuple[float, ...]
    line: Optional[float]             # Gamma `line` (e.g. `-4.5` spread, `148.5` total, `45.0` °F)
    neg_risk: bool
    poly_fee_rate: float
    rules_text: str


@dataclass
class MatchDiagnostics:
    """Audit counters explaining every matched, deduplicated, quarantined, or rejected contract."""

    kalshi_markets_scanned: int = 0
    poly_markets_scanned: int = 0
    pairs_matched_verified: int = 0
    pairs_matched_quarantined: int = 0
    rejected_three_way_or_negrisk: int = 0
    rejected_hook_or_line_mismatch: int = 0
    rejected_polarity_price_divergence: int = 0
    deduplicated_sibling_tickers: int = 0
    rejection_log: List[str] = field(default_factory=list)


def extract_kalshi_ticker_date(ticker_or_event: str) -> Optional[str]:
    """
    Extracts local game date `'YYYY-MM-DD'` directly from Kalshi's ticker slug
    (e.g., `'KXNCAAMBGAME-26NOV21MICHVILL'` -> `'2026-11-21'`).

    Why this beats `latest_expiration_time`:
      Kalshi sets `latest_expiration_time` up to 7-14 days after tip-off to accommodate
      postponed games; matching `latest_expiration_time` against Polymarket's `gameStartTime`
      fails completely, whereas the `YYMMMDD` ticker token is exact.
    """
    m = _KALSHI_DATE_RE.search(ticker_or_event.upper())
    if not m:
        return None
    yy, mon_str, dd = int(m.group(1)), m.group(2), int(m.group(3))
    return f"{2000 + yy:04d}-{_MONTH_MAP[mon_str]:02d}-{dd:02d}"


def iso_utc_to_eastern_date(iso_str: str) -> Optional[str]:
    """
    Converts a Polymarket UTC ISO-8601 timestamp (`'2026-11-22T01:00:00Z'`) into its
    `America/New_York` calendar date (`'2026-11-21'`).

    Prevents the classic UTC-midnight bug where an 8:00 PM ET Saturday game rolls onto
    Sunday in UTC and fails to match Kalshi's `'26NOV21'` Saturday ticker.
    """
    if not iso_str:
        return None
    cleaned = iso_str.strip().replace("Z", "+00:00")
    try:
        parsed = dt.datetime.fromisoformat(cleaned)
    except ValueError:
        # Handle plain `'YYYY-MM-DD'` strings gracefully
        if re.match(r"^\d{4}-\d{2}-\d{2}$", cleaned[:10]):
            return cleaned[:10]
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(EASTERN_TZ).strftime("%Y-%m-%d")


def _parse_json_or_list(raw: object) -> List[str]:
    """
    Decodes Polymarket Gamma's notorious double-encoded JSON strings
    (`"[\"Villanova\", \"Michigan\"]"`) as well as already-decoded Python lists.
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    return []


def _extract_mid_cents_kalshi(m: Dict[str, object]) -> Optional[float]:
    """Extracts an approximate initial YES mid-price in cents from a Kalshi REST market dict."""
    yb = m.get("yes_bid_dollars") or m.get("yes_bid")
    ya = m.get("yes_ask_dollars") or m.get("yes_ask")
    if yb is not None and ya is not None:
        b_f, a_f = float(yb), float(ya)  # type: ignore[arg-type]
        if 0.0 < b_f < 1.0 or 0.0 < a_f < 1.0:
            b_f, a_f = b_f * 100.0, a_f * 100.0
        if b_f > 0 and a_f > 0:
            return round(0.5 * (b_f + a_f), 2)
    last = m.get("last_price_dollars") or m.get("last_price")
    if last is not None:
        l_f = float(last)  # type: ignore[arg-type]
        return round(l_f * 100.0 if 0.0 < l_f < 1.0 else l_f, 2)
    return None


class PairMatcher:
    """
    Deterministic cross-venue contract matcher aligning Kalshi `/events` & `/markets`
    with Polymarket Gamma `/events` (both V1 `clobTokenIds` and V2 `positionIds`).
    """

    def __init__(
        self,
        team_registry: Optional[CanonicalTeamRegistry] = None,
        http_get: HttpGetJson = _default_http_get_json,
        max_initial_divergence_cents: float = 25.0,
    ) -> None:
        self.teams = team_registry or CanonicalTeamRegistry()
        self.http_get = http_get
        self.max_initial_divergence_cents = max_initial_divergence_cents

    # ── Stage 1A: Normalize Kalshi Event / Market Objects ─────────────────────

    def normalize_kalshi_events(
        self, kalshi_events_payload: Sequence[Dict[str, object]]
    ) -> Tuple[List[NormalizedKalshiLeg], int]:
        """
        Flattens Kalshi `/events` (with nested `markets`) OR raw `/markets` objects into
        `NormalizedKalshiLeg` structs, deduplicating dual moneyline child tickers per game.

        Returns `(normalized_legs, deduplicated_sibling_count)`.
        """
        raw_markets: List[Tuple[Dict[str, object], Dict[str, object]]] = []
        for item in kalshi_events_payload:
            nested = item.get("markets")
            if isinstance(nested, list):
                for m in nested:
                    if isinstance(m, dict):
                        raw_markets.append((item, m))
            else:
                raw_markets.append(({}, item))

        legs: List[NormalizedKalshiLeg] = []
        seen_moneyline_keys: Set[Tuple[str, Tuple[str, str]]] = set()
        dedup_count = 0

        # Sort by ticker so dual moneyline child selection is 100% deterministic across runs
        raw_markets.sort(key=lambda pair: str(pair[1].get("ticker", "")))

        for ev_obj, m in raw_markets:
            series = str(m.get("series_ticker") or ev_obj.get("series_ticker") or "").upper()
            ev_ticker = str(m.get("event_ticker") or ev_obj.get("event_ticker") or "").upper()
            ticker = str(m.get("ticker") or "").upper()
            title = str(m.get("title") or ev_obj.get("title") or "")
            yes_sub = str(m.get("yes_sub_title") or "")
            no_sub = str(m.get("no_sub_title") or "")
            strike_type = str(m.get("strike_type") or "custom").lower()
            floor_strike = float(m["floor_strike"]) if m.get("floor_strike") is not None else None  # type: ignore[arg-type]
            cap_strike = float(m["cap_strike"]) if m.get("cap_strike") is not None else None  # type: ignore[arg-type]
            rules = f"{m.get('rules_primary', '')} {m.get('rules_secondary', '')}".strip()

            game_date = extract_kalshi_ticker_date(ev_ticker or ticker)
            if not game_date and m.get("latest_expiration_time"):
                game_date = iso_utc_to_eastern_date(str(m["latest_expiration_time"]))
            if not game_date:
                continue

            mid_c = _extract_mid_cents_kalshi(m)

            # Case 1: Daily High Temperature Weather Series (`KXHIGHCHI`, `KXHIGHNY`, ...)
            matched_wx_prefix = next((p for p in WEATHER_SERIES_TO_CITY if series.startswith(p)), None)
            if matched_wx_prefix and strike_type in ("greater", "less") and (floor_strike is not None or cap_strike is not None):
                city = WEATHER_SERIES_TO_CITY[matched_wx_prefix]
                thresh = floor_strike if strike_type == "greater" else cap_strike
                if thresh is None:
                    continue
                legs.append(
                    NormalizedKalshiLeg(
                        series_ticker=series,
                        event_ticker=ev_ticker,
                        ticker=ticker,
                        title=title,
                        market_kind="WEATHER_HIGH",
                        game_date=game_date,
                        teams_sorted=("WEATHER", city),
                        yes_target="ABOVE" if strike_type == "greater" else "BELOW",
                        strike_type=strike_type,
                        strike_value=float(thresh),
                        kalshi_mid_cents=mid_c,
                        rules_text=rules,
                    )
                )
                continue

            # Resolve the two participating teams from `(yes_sub_title, no_sub_title)` or event `title`
            pair_teams = self.teams.extract_two_teams_from_title(str(ev_obj.get("title") or title))
            if pair_teams is None:
                t_yes_tmp = self.teams.resolve(yes_sub)
                t_no_tmp = self.teams.resolve(no_sub)
                if t_yes_tmp and t_no_tmp and t_yes_tmp != t_no_tmp:
                    pair_teams = (t_yes_tmp, t_no_tmp)
            if pair_teams is None:
                continue

            teams_sorted: Tuple[str, str] = tuple(sorted(pair_teams))  # type: ignore[assignment]

            # Case 2: Game Total Over/Under (`KXNCAAMBTOTAL` or `over/under` with `floor_strike`)
            if "TOTAL" in series or ("OVER" in yes_sub.upper() and floor_strike is not None):
                if floor_strike is None:
                    continue
                legs.append(
                    NormalizedKalshiLeg(
                        series_ticker=series,
                        event_ticker=ev_ticker,
                        ticker=ticker,
                        title=title,
                        market_kind="TOTAL",
                        game_date=game_date,
                        teams_sorted=teams_sorted,
                        yes_target="OVER" if strike_type != "less" else "UNDER",
                        strike_type=strike_type,
                        strike_value=float(floor_strike),
                        kalshi_mid_cents=mid_c,
                        rules_text=rules,
                    )
                )
                continue

            # Case 3: Point Spread (`KXNCAAMBSPREAD` or `floor_strike` with team in `yes_sub_title`)
            if "SPREAD" in series or (floor_strike is not None and strike_type == "greater"):
                yes_team = self.teams.resolve(yes_sub) or self.teams.resolve(title)
                if not yes_team or yes_team not in teams_sorted or floor_strike is None:
                    continue
                # On Kalshi spreads, `"Michigan wins by over 4.5 points"` (`floor_strike = 4.5`)
                # is economically identical to `"Michigan -4.5"` (`strike_value = -4.5` on `yes_team`).
                legs.append(
                    NormalizedKalshiLeg(
                        series_ticker=series,
                        event_ticker=ev_ticker,
                        ticker=ticker,
                        title=title,
                        market_kind="SPREAD",
                        game_date=game_date,
                        teams_sorted=teams_sorted,
                        yes_target=yes_team,
                        strike_type=strike_type,
                        strike_value=-abs(float(floor_strike)),
                        kalshi_mid_cents=mid_c,
                        rules_text=rules,
                    )
                )
                continue

            # Case 4: 2-Way Game Moneyline (`KXNCAAMBGAME`)
            yes_team = self.teams.resolve(yes_sub)
            if not yes_team and "-" in ticker:
                yes_team = self.teams.resolve(ticker.rsplit("-", 1)[-1])
            if not yes_team or yes_team not in teams_sorted:
                continue

            # Deduplicate Kalshi's `-TEAM_A` and `-TEAM_B` sibling binary markets on the same game
            ml_key = (game_date, teams_sorted)
            if ml_key in seen_moneyline_keys:
                dedup_count += 1
                continue
            seen_moneyline_keys.add(ml_key)

            legs.append(
                NormalizedKalshiLeg(
                    series_ticker=series,
                    event_ticker=ev_ticker,
                    ticker=ticker,
                    title=title,
                    market_kind="MONEYLINE",
                    game_date=game_date,
                    teams_sorted=teams_sorted,
                    yes_target=yes_team,
                    strike_type=strike_type,
                    strike_value=None,
                    kalshi_mid_cents=mid_c,
                    rules_text=rules,
                )
            )

        return legs, dedup_count

    # ── Stage 1B: Normalize Polymarket Gamma Event / Market Objects ───────────

    def normalize_polymarket_events(
        self,
        gamma_events_payload: Sequence[Dict[str, object]],
        diagnostics: MatchDiagnostics,
    ) -> List[NormalizedPolyMarket]:
        """
        Flattens Polymarket Gamma `/events` (or standalone `/markets`) into
        `NormalizedPolyMarket` records while enforcing 2-outcome binary guards.
        """
        raw_markets: List[Tuple[Dict[str, object], Dict[str, object]]] = []
        for item in gamma_events_payload:
            nested = item.get("markets")
            if isinstance(nested, list):
                for m in nested:
                    if isinstance(m, dict):
                        raw_markets.append((item, m))
            else:
                raw_markets.append(({}, item))

        out: List[NormalizedPolyMarket] = []

        for ev_obj, m in raw_markets:
            diagnostics.poly_markets_scanned += 1
            cond_id = str(m.get("conditionId") or m.get("condition_id") or "")
            if not cond_id:
                continue

            outcomes = _parse_json_or_list(m.get("outcomes"))
            # Support both CTF V1 (`clobTokenIds`) and Polymarket Protocol V2 (`positionIds`)
            token_ids = _parse_json_or_list(m.get("positionIds")) or _parse_json_or_list(
                m.get("clobTokenIds")
            )
            raw_prices = _parse_json_or_list(m.get("outcomePrices"))
            mids = tuple(round(float(p) * 100.0, 2) for p in raw_prices) if len(raw_prices) == len(outcomes) else ()

            neg_risk = bool(m.get("negRisk") or ev_obj.get("negRisk") or False)
            upper_outcomes = [o.upper().strip() for o in outcomes]

            # Hard Guard: Reject 3-way markets (`Team A / Draw / Team B`) or multi-runner `negRisk`
            # pools unless strictly binary 2-outcome without a Draw/Tie state.
            if len(outcomes) != 2 or len(token_ids) != 2 or any(
                o in ("DRAW", "TIE") for o in upper_outcomes
            ):
                diagnostics.rejected_three_way_or_negrisk += 1
                diagnostics.rejection_log.append(
                    f"Rejected non-binary/draw market {cond_id}: outcomes={outcomes}"
                )
                continue

            question = str(m.get("question") or ev_obj.get("title") or "")
            desc = str(m.get("description") or ev_obj.get("description") or "")
            sports_type = str(m.get("sportsMarketType") or "").lower().strip()
            line_val = float(m["line"]) if m.get("line") is not None else None  # type: ignore[arg-type]

            start_iso = str(
                m.get("gameStartTime")
                or m.get("eventStartTime")
                or ev_obj.get("startDate")
                or m.get("endDate")
                or ""
            )
            game_date = iso_utc_to_eastern_date(start_iso)
            if not game_date:
                continue

            # Check if this is a daily high-temperature weather market (`> 45°F` / `above 45°F`)
            wx_city = next(
                (city for city, kws in CITY_KEYWORDS.items() if any(kw in question.upper() for kw in kws)),
                None,
            )
            temp_match = re.search(r"(?:>|ABOVE|OVER|HIGHER THAN)\s*(\d+(?:\.\d+)?)\s*°?\s*F", question.upper())
            if wx_city and (temp_match or line_val is not None) and ("TEMP" in question.upper() or "HIGH" in question.upper() or "°F" in question.upper()):
                thresh = float(temp_match.group(1)) if temp_match else float(line_val)  # type: ignore[arg-type]
                if neg_risk:
                    # Multi-bucket temperature ladders on Polymarket (`42-43°F`, `44-45°F`) are NOT
                    # equivalent to cumulative `> 45°F` thresholds unless explicitly standalone!
                    diagnostics.rejected_three_way_or_negrisk += 1
                    diagnostics.rejection_log.append(
                        f"Rejected NegRisk bucketed weather market {cond_id}: '{question}'"
                    )
                    continue
                out.append(
                    NormalizedPolyMarket(
                        condition_id=cond_id,
                        question=question,
                        market_kind="WEATHER_HIGH",
                        game_date=game_date,
                        teams_sorted=("WEATHER", wx_city),
                        outcomes=tuple(outcomes),
                        token_ids=tuple(token_ids),
                        outcome_mids_cents=mids,
                        line=thresh,
                        neg_risk=neg_risk,
                        poly_fee_rate=0.05,  # Polymarket V2 Weather fee rate = 5%
                        rules_text=desc,
                    )
                )
                continue

            if neg_risk:
                diagnostics.rejected_three_way_or_negrisk += 1
                continue

            # Resolve participating teams from outcomes first, falling back to `question` / event `title`
            t_out_0 = self.teams.resolve(outcomes[0])
            t_out_1 = self.teams.resolve(outcomes[1])
            if t_out_0 and t_out_1 and t_out_0 != t_out_1:
                teams_sorted: Tuple[str, str] = tuple(sorted((t_out_0, t_out_1)))  # type: ignore[assignment]
            else:
                extracted = self.teams.extract_two_teams_from_title(
                    str(ev_obj.get("title") or question)
                )
                if not extracted:
                    continue
                teams_sorted = tuple(sorted(extracted))  # type: ignore[assignment]

            # Classify `MONEYLINE` vs. `SPREAD` vs. `TOTAL` via Gamma `sportsMarketType` + `line`
            if sports_type in ("totals", "total") or (
                set(upper_outcomes) == {"OVER", "UNDER"} and line_val is not None
            ):
                mkind = "TOTAL"
            elif sports_type in ("spreads", "spread") or (
                line_val is not None and sports_type != "moneyline"
            ):
                mkind = "SPREAD"
            else:
                mkind = "MONEYLINE"

            out.append(
                NormalizedPolyMarket(
                    condition_id=cond_id,
                    question=question,
                    market_kind=mkind,
                    game_date=game_date,
                    teams_sorted=teams_sorted,
                    outcomes=tuple(outcomes),
                    token_ids=tuple(token_ids),
                    outcome_mids_cents=mids,
                    line=line_val,
                    neg_risk=neg_risk,
                    poly_fee_rate=0.03,  # Polymarket V2 Sports fee rate = 3%
                    rules_text=desc,
                )
            )

        return out

    # ── Stage 2, 3 & 4: Join, Align Token Polarity & Verify Rule Parity ──────

    def match_catalogs(
        self,
        kalshi_events_payload: Sequence[Dict[str, object]],
        gamma_events_payload: Sequence[Dict[str, object]],
    ) -> Tuple[List[MatchedPair], MatchDiagnostics]:
        """
        Matches normalized Kalshi legs against Polymarket Gamma markets using deterministic
        `(market_kind, game_date, teams_sorted)` hash buckets, aligns YES/NO token polarity
        by explicit label lookup, and evaluates settlement rule parity (`rule_verified`).
        """
        diag = MatchDiagnostics()
        k_legs, dedup = self.normalize_kalshi_events(kalshi_events_payload)
        diag.kalshi_markets_scanned = len(k_legs) + dedup
        diag.deduplicated_sibling_tickers = dedup

        p_markets = self.normalize_polymarket_events(gamma_events_payload, diag)

        # Index Polymarket markets by `(market_kind, game_date, teams_sorted)` for O(1) lookup
        p_index: Dict[Tuple[str, str, Tuple[str, str]], List[NormalizedPolyMarket]] = {}
        for pm in p_markets:
            key = (pm.market_kind, pm.game_date, pm.teams_sorted)
            p_index.setdefault(key, []).append(pm)

        matched: List[MatchedPair] = []

        for kl in k_legs:
            candidates = p_index.get((kl.market_kind, kl.game_date, kl.teams_sorted), [])
            if not candidates:
                continue

            for pm in candidates:
                aligned = self._align_pair(kl, pm, diag)
                if aligned is not None:
                    matched.append(aligned)
                    if aligned.rule_verified:
                        diag.pairs_matched_verified += 1
                    else:
                        diag.pairs_matched_quarantined += 1
                    break

        return matched, diag

    def _align_pair(
        self,
        kl: NormalizedKalshiLeg,
        pm: NormalizedPolyMarket,
        diag: MatchDiagnostics,
    ) -> Optional[MatchedPair]:
        """
        Resolves exact `(poly_yes_token_id, poly_no_token_id)` polarity, checks strike/line
        hooks to 0.01 precision, checks midpoint divergence, and audits settlement rules.
        """
        yes_idx: Optional[int] = None

        if kl.market_kind == "MONEYLINE":
            # Look up Kalshi's `yes_target` team inside Polymarket's `outcomes` array by label!
            for idx, label in enumerate(pm.outcomes):
                if self.teams.resolve(label) == kl.yes_target:
                    yes_idx = idx
                    break
            # Fallback for `"Will Michigan beat Villanova?"` style `["Yes", "No"]` markets
            if yes_idx is None and [o.upper() for o in pm.outcomes] == ["YES", "NO"]:
                q_team = self.teams.resolve(pm.question.split(" beat ")[0]) if " beat " in pm.question.lower() else None
                if q_team == kl.yes_target:
                    yes_idx = 0
                elif q_team in kl.teams_sorted:
                    yes_idx = 1

        elif kl.market_kind == "SPREAD":
            # Guard against push-hook basis traps (`-4.0` vs. `-4.5`)!
            if kl.strike_value is None or pm.line is None:
                diag.rejected_hook_or_line_mismatch += 1
                return None
            # Require exact half-point hook (`x.5`) AND identical magnitude
            if round(abs(kl.strike_value) % 1.0, 2) != 0.5 or abs(abs(kl.strike_value) - abs(pm.line)) > 1e-6:
                diag.rejected_hook_or_line_mismatch += 1
                diag.rejection_log.append(
                    f"Rejected spread hook mismatch on {kl.ticker}: Kalshi {kl.strike_value} vs Poly {pm.line}"
                )
                return None

            # Determine which Polymarket outcome represents `(kl.yes_target, kl.strike_value)`:
            # In Gamma spreads, `outcomes` lists `[Team0, Team1]` and `line` applies to `outcomes[0]`
            # (or outcome strings directly embed `"-4.5"` / `"+4.5"`).
            t0 = self.teams.resolve(pm.outcomes[0])
            t1 = self.teams.resolve(pm.outcomes[1])
            if t0 == kl.yes_target and abs(pm.line - kl.strike_value) < 1e-6:
                yes_idx = 0
            elif t1 == kl.yes_target and abs((-pm.line) - kl.strike_value) < 1e-6:
                yes_idx = 1
            else:
                diag.rejected_hook_or_line_mismatch += 1
                return None

        elif kl.market_kind == "TOTAL":
            if kl.strike_value is None or pm.line is None:
                diag.rejected_hook_or_line_mismatch += 1
                return None
            if round(abs(kl.strike_value) % 1.0, 2) != 0.5 or abs(kl.strike_value - pm.line) > 1e-6:
                diag.rejected_hook_or_line_mismatch += 1
                diag.rejection_log.append(
                    f"Rejected total hook mismatch on {kl.ticker}: Kalshi {kl.strike_value} vs Poly {pm.line}"
                )
                return None
            upper_out = [o.upper().strip() for o in pm.outcomes]
            target_word = "OVER" if kl.yes_target == "OVER" else "UNDER"
            if target_word in upper_out:
                yes_idx = upper_out.index(target_word)

        elif kl.market_kind == "WEATHER_HIGH":
            if kl.strike_value is None or pm.line is None or abs(kl.strike_value - pm.line) > 1e-6:
                diag.rejected_hook_or_line_mismatch += 1
                return None
            upper_out = [o.upper().strip() for o in pm.outcomes]
            if upper_out == ["YES", "NO"]:
                yes_idx = 0 if kl.yes_target == "ABOVE" else 1

        if yes_idx is None:
            return None

        no_idx = 1 - yes_idx
        poly_yes_tok = pm.token_ids[yes_idx]
        poly_no_tok = pm.token_ids[no_idx]

        # Midpoint Polarity Sanity Guard: if both REST catalogs carry live midpoints and they
        # diverge by > `max_initial_divergence_cents` (e.g., 72c vs. 28c), block the match!
        if kl.kalshi_mid_cents is not None and len(pm.outcome_mids_cents) == 2:
            poly_yes_mid = pm.outcome_mids_cents[yes_idx]
            if abs(kl.kalshi_mid_cents - poly_yes_mid) > self.max_initial_divergence_cents:
                diag.rejected_polarity_price_divergence += 1
                diag.rejection_log.append(
                    f"Blocked suspicious price divergence on {kl.ticker}: "
                    f"Kalshi {kl.kalshi_mid_cents:.1f}c vs Poly {poly_yes_mid:.1f}c"
                )
                return None

        # Stage 4: Settlement Rule Parity Evaluation (`rule_verified`)
        rule_verified, notes = self._verify_settlement_parity(kl, pm)

        date_compact = kl.game_date.replace("-", "")[2:]
        if kl.market_kind == "WEATHER_HIGH":
            category = "WEATHER"
            pair_id = f"WX-{kl.teams_sorted[1]}-{int(kl.strike_value or 0)}F-{date_compact}"
            title = f"{kl.teams_sorted[1].title()} High > {kl.strike_value:g}°F"
        else:
            category = "NCAAB"
            t_a, t_b = kl.teams_sorted[0][:4], kl.teams_sorted[1][:4]
            suffix = (
                "ML"
                if kl.market_kind == "MONEYLINE"
                else f"{kl.market_kind[:2]}{abs(kl.strike_value or 0):g}".replace(".", "P")
            )
            pair_id = f"NCAAB-{t_a}-{t_b}-{date_compact}-{suffix}"
            title = f"{pm.question} ({kl.market_kind.title()})"

        return MatchedPair(
            pair_id=pair_id,
            title=title,
            category=category,
            kalshi_ticker=kl.ticker,
            poly_condition_id=pm.condition_id,
            poly_yes_token_id=poly_yes_tok,
            poly_no_token_id=poly_no_tok,
            poly_fee_rate=pm.poly_fee_rate,
            rule_verified=rule_verified,
            settlement_notes=notes,
        )

    @staticmethod
    def _verify_settlement_parity(
        kl: NormalizedKalshiLeg, pm: NormalizedPolyMarket
    ) -> Tuple[bool, str]:
        """
        Audits unstructured rule strings (`rules_primary` vs. `description`) for known
        cross-exchange resolution traps:
          - Sports (`NCAAB`): Both venues must include overtime (`"overtime"` present and
            `"regulation only"` absent).
          - Weather (`WEATHER_HIGH`): Checks oracle (`The Weather Company` vs. `NWS`/`NOAA`)
            and ICAO station (`KORD` vs. `KMDW`). Any mismatch forces `rule_verified = False`.
        """
        k_rules = kl.rules_text.upper()
        p_rules = pm.rules_text.upper()

        if kl.market_kind in ("MONEYLINE", "SPREAD", "TOTAL"):
            if "REGULATION ONLY" in k_rules or "REGULATION ONLY" in p_rules:
                return (
                    False,
                    "QUARANTINED: One leg specifies regulation-only (excluding overtime).",
                )
            k_ot = "OVERTIME" in k_rules or kl.series_ticker.startswith("KXNCAAMB")
            p_ot = "OVERTIME" in p_rules or "NCAAB" in p_rules or bool(pm.line is not None or kl.market_kind == "MONEYLINE")
            if k_ot and p_ot and ("OVERTIME" in k_rules and "OVERTIME" in p_rules):
                return (
                    True,
                    f"Verified {kl.market_kind} parity (overtime included; YES={kl.yes_target}).",
                )
            if k_ot and p_ot and not k_rules and not p_rules:
                return (
                    False,
                    "QUARANTINED: Missing rules_primary/description prose; verify overtime rules manually.",
                )
            if "OVERTIME" in k_rules and "OVERTIME" in p_rules:
                return (
                    True,
                    f"Verified {kl.market_kind} parity (overtime included; YES={kl.yes_target}).",
                )
            return (
                False,
                "QUARANTINED: Overtime clause not explicitly confirmed in both rule descriptions.",
            )

        if kl.market_kind == "WEATHER_HIGH":
            k_twc = "WEATHER COMPANY" in k_rules or "TWC" in k_rules
            p_twc = "WEATHER COMPANY" in p_rules or "TWC" in p_rules
            k_nws = "NATIONAL WEATHER SERVICE" in k_rules or "NWS" in k_rules or "NOAA" in k_rules
            p_nws = "NATIONAL WEATHER SERVICE" in p_rules or "NWS" in p_rules or "NOAA" in p_rules

            k_stations = set(_ICAO_STATION_RE.findall(k_rules))
            p_stations = set(_ICAO_STATION_RE.findall(p_rules))

            if k_twc != p_twc or k_nws != p_nws:
                return (
                    False,
                    "QUARANTINED: Weather oracle mismatch (e.g. Kalshi TWC vs. Polymarket NWS/METAR).",
                )
            if k_stations and p_stations and k_stations == p_stations:
                stn = sorted(k_stations)[0]
                return (True, f"Verified identical weather oracle & station ({stn}).")
            return (
                False,
                f"QUARANTINED: Unverified weather station parity (Kalshi={sorted(k_stations)} vs Poly={sorted(p_stations)}).",
            )

        return (False, "QUARANTINED: Non-whitelisted category requires manual rule sign-off.")

    # ── Live Catalog Fetch + SQLite Sync Convenience Runner ──────────────────

    def sync_live_catalogs_to_ledger(
        self,
        ledger: LedgerStore,
        kalshi_series: Sequence[str] = ("KXNCAAMBGAME",),
        gamma_tag_slug: str = "ncaa-basketball",
        limit: int = 200,
    ) -> Tuple[List[MatchedPair], MatchDiagnostics]:
        """
        Pulls live open events from Kalshi (`/events?with_nested_markets=true`) and Polymarket
        Gamma (scanning both default V1 CTF events and `version=v2` Protocol V2 events), runs
        `match_catalogs`, and persists all matched pairs into SQLite `matched_pairs`.
        """
        kalshi_events: List[Dict[str, object]] = []
        for series in kalshi_series:
            qs = urllib.parse.urlencode(
                {
                    "series_ticker": series,
                    "status": "open",
                    "with_nested_markets": "true",
                    "limit": limit,
                }
            )
            resp = self.http_get(f"{KALSHI_REST_V2_EVENTS}?{qs}", None)
            if isinstance(resp, dict) and isinstance(resp.get("events"), list):
                kalshi_events.extend(resp["events"])  # type: ignore[arg-type]

        gamma_events: List[Dict[str, object]] = []
        # Scan both V1 (`clobTokenIds`) and Protocol V2 (`positionIds`) Gamma event listings
        for extra_params in ({}, {"version": "v2"}):
            params: Dict[str, object] = {
                "tag_slug": gamma_tag_slug,
                "active": "true",
                "closed": "false",
                "limit": limit,
                **extra_params,
            }
            qs = urllib.parse.urlencode(params)
            resp = self.http_get(f"{POLY_GAMMA_EVENTS}?{qs}", None)
            if isinstance(resp, list):
                gamma_events.extend(resp)  # type: ignore[arg-type]
            elif isinstance(resp, dict) and isinstance(resp.get("data"), list):
                gamma_events.extend(resp["data"])  # type: ignore[arg-type]

        pairs, diag = self.match_catalogs(kalshi_events, gamma_events)
        for p in pairs:
            ledger.upsert_pair(p)
        return pairs, diag
