# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // FT-03 NON-SPORTS CATALYST IOC SNIPER      ·░▒▓ ║
# ║ ──── SEC EDGAR 8-K/EFFECT · SCOTUS 10:00 ET · EIA 10:30 ET · <=60c  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
FT-03: Sub-Second Non-Sports Primary-Source Catalyst Pollers -> Kalshi `IOC <= 60c` Sniper.

Pure deterministic parsers, trigger evaluators, and Kalshi `IOC <= 60.0c` execution
+ `15-30s` resale ladder planners for three primary-source non-sports catalysts:
  1. **SEC EDGAR `8-K` / `EFFECT` Feed**: Detects `Item 1.01` (M&A / Material Definitive
     Agreement), `Item 5.02` (CEO departure / appointment), and `EFFECT` notices while
     **explicitly filtering out procedural `S-1/A` noise**.
  2. **SCOTUS `10:00 AM ET` Slip-Opinion Syllabus Parser**: Extracts docket number,
     case name, and holding direction (`AFFIRMED`, `REVERSED`, `VACATED`).
  3. **EIA `10:30 AM ET` Weekly Petroleum / Natural-Gas Release Parser**: Computes
     exact inventory surprise (`actual - consensus`) in barrels (`MMbbl`/`bbl`) or `Bcf`.
  4. **Kalshi `IOC <= 60.0c` Sniper & `15-30s` Resale Plan**: Emits deterministic `IOC`
     buy instructions strictly capped at `<= 60.0c` (rejecting asks `> 60.0c` and hard-
     blocking all sports tickers inside Michigan under *KalshiEX LLC v. Schuler*) with a
     paired `15-30s` take-profit exit ladder into `90c+` bids and exact Kalshi centicent
     fee deductions via `FeeEngine`.

NOTE: Do NOT re-export symbols in `edge_finder/__init__.py` (`len(__all__) == 227`
is a CI-pinned invariant). Import directly from `edge_finder.catalyst_sniper`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .fast_track_wealth import _require_finite_float, _require_int
from .models import FeeEngine, OrderAction, OrderSide, TimeInForce, Venue


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS & MICHIGAN SPORTS GEOFENCE
# ═══════════════════════════════════════════════════════════════════════════

MAX_SNIPER_IOC_PRICE_CENTS: float = 60.0
MIN_RESALE_BID_CENTS: float = 90.0
RESALE_WINDOW_MIN_SECONDS: int = 15
RESALE_WINDOW_MAX_SECONDS: int = 30

_SPORTS_TICKER_PREFIXES: Tuple[str, ...] = (
    "KXNBA",
    "KXWNBA",
    "KXNFL",
    "KXMLB",
    "KXNHL",
    "KXNCAA",
    "KXNCAAB",
    "KXNCAAH",
    "KXNCAAMB",
    "KXNCAAWB",
    "KXNCAAF",
    "KXCBB",
    "KXCFB",
    "KXSOCCER",
    "KXMLS",
    "KXEPL",
    "KXUCL",
    "KXFIFA",
    "KXPGA",
    "KXUFC",
    "KXBOXING",
    "KXTENNIS",
    "KXATP",
    "KXWTA",
    "KXF1",
    "KXNASCAR",
    "KXINDYCAR",
    "KXCRICKET",
    "KXRUGBY",
    "KXOLYMPIC",
    "KXSB",
    "KXMVE",
    "KXSPORTS",
)

_SPORTS_TITLE_RE = re.compile(
    r"\b(nba|wnba|nfl|mlb|nhl|ncaa|mls|epl|ucl|pga|ufc|atp|wta|f1|nascar|fifa|super bowl|world series|stanley cup|march madness)\b",
    re.IGNORECASE,
)

_SPORTS_CATEGORY_TOKENS: Tuple[str, ...] = (
    "sport",
    "nba",
    "nfl",
    "mlb",
    "nhl",
    "ncaa",
    "soccer",
    "golf",
    "pga",
    "ufc",
    "tennis",
    "boxing",
    "esports",
)

_PROCEDURAL_SEC_NOISE_FORMS: Tuple[str, ...] = (
    "S-1/A",
    "S-1",
    "S-3/A",
    "F-1/A",
    "F-1",
    "424B4",
    "424B5",
    "CORRESP",
    "RW",
)


def is_sports_kalshi_contract(
    ticker: str,
    *,
    category: str = "",
    title: str = "",
) -> bool:
    """
    Returns True if a Kalshi contract appears to be a sports contract (blocked for
    execution inside Michigan under *KalshiEX LLC v. Schuler*, 6th Cir.).
    """
    t_up = (ticker or "").strip().upper()
    if any(t_up.startswith(pref) for pref in _SPORTS_TICKER_PREFIXES):
        return True
    cat_low = (category or "").strip().lower()
    if any(tok in cat_low for tok in _SPORTS_CATEGORY_TOKENS):
        return True
    if _SPORTS_TITLE_RE.search(title or ""):
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
# UNIFIED CATALYST SIGNAL MODEL
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class CatalystSignal:
    """Normalized primary-source catalyst evaluation."""

    source: str  # SEC_EDGAR | SCOTUS_SYLLABUS | EIA_WEEKLY
    event_key: str
    catalyst_type: str
    triggered: bool
    direction: str  # YES | NO | NEUTRAL
    confidence: float
    summary: str
    rejection_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# 1. SEC EDGAR 8-K / EFFECT PARSER (FILTERS OUT PROCEDURAL S-1/A NOISE)
# ═══════════════════════════════════════════════════════════════════════════


_ITEM_101_RE = re.compile(r"\bitem\s*1\.01\b", re.IGNORECASE)
_ITEM_502_RE = re.compile(r"\bitem\s*5\.02\b", re.IGNORECASE)
_MA_KEYWORDS_RE = re.compile(
    r"\b(merger|acquisition|acquire|definitive agreement|tender offer|buyout|takeover)\b",
    re.IGNORECASE,
)
_CEO_KEYWORDS_RE = re.compile(
    r"\b(chief executive officer|ceo|principal executive officer|resign|resignation|depart|departure|appoint|appointed|step down|terminated)\b",
    re.IGNORECASE,
)


def parse_sec_edgar_filing(payload: Dict[str, Any]) -> CatalystSignal:
    """
    Pure parser and trigger evaluator for SEC EDGAR `8-K` and `EFFECT` filings.

    Triggers on:
      - `8-K` `Item 1.01` (M&A / Material Definitive Agreement)
      - `8-K` `Item 5.02` (CEO departure / appointment)
      - `EFFECT` (Notice of Effectiveness)

    Explicitly filters out procedural `S-1/A` (and related registration amendment) noise.
    """
    if not isinstance(payload, dict):
        raise ValueError("SEC EDGAR filing payload must be a dict.")

    form_raw = str(payload.get("form_type") or payload.get("form") or "").strip().upper()
    ticker = str(payload.get("ticker") or payload.get("symbol") or "").strip().upper()
    company = str(payload.get("company_name") or payload.get("entity") or "UNKNOWN").strip()
    accession = str(payload.get("accession_number") or payload.get("accession") or "NO_ACCESSION").strip()
    filed_at = str(payload.get("filed_at") or payload.get("filing_date") or "").strip()

    items_raw = payload.get("items") or []
    if isinstance(items_raw, str):
        items = [s.strip() for s in re.split(r"[,;\s]+", items_raw) if s.strip()]
    else:
        items = [str(x).strip() for x in items_raw if str(x).strip()]

    text = str(payload.get("text") or payload.get("summary") or payload.get("body") or "").strip()
    event_key = f"SEC:{form_raw or 'UNKNOWN'}:{ticker or company}:{accession}"

    # Explicitly reject procedural S-1/A noise first
    if form_raw == "S-1/A" or form_raw.startswith("S-1/A"):
        return CatalystSignal(
            source="SEC_EDGAR",
            event_key=event_key,
            catalyst_type="SEC_PROCEDURAL_S1A",
            triggered=False,
            direction="NEUTRAL",
            confidence=0.0,
            summary=f"Filtered procedural S-1/A amendment for {company} ({accession}).",
            rejection_reason="IGNORED_PROCEDURAL_S1A_NOISE",
            metadata={
                "form_type": form_raw,
                "ticker": ticker,
                "company_name": company,
                "accession_number": accession,
                "filed_at": filed_at,
            },
        )

    if form_raw in _PROCEDURAL_SEC_NOISE_FORMS:
        return CatalystSignal(
            source="SEC_EDGAR",
            event_key=event_key,
            catalyst_type="SEC_PROCEDURAL_NOISE",
            triggered=False,
            direction="NEUTRAL",
            confidence=0.0,
            summary=f"Filtered procedural {form_raw} filing for {company}.",
            rejection_reason=f"IGNORED_PROCEDURAL_{form_raw.replace('/', '_')}_NOISE",
            metadata={
                "form_type": form_raw,
                "ticker": ticker,
                "company_name": company,
                "accession_number": accession,
                "filed_at": filed_at,
            },
        )

    # EFFECT Notice of Effectiveness
    if form_raw == "EFFECT":
        return CatalystSignal(
            source="SEC_EDGAR",
            event_key=event_key,
            catalyst_type="SEC_EFFECT_NOTICE",
            triggered=True,
            direction="YES",
            confidence=0.95,
            summary=f"SEC EFFECT notice issued for {company} ({ticker or accession}).",
            rejection_reason=None,
            metadata={
                "form_type": form_raw,
                "ticker": ticker,
                "company_name": company,
                "accession_number": accession,
                "filed_at": filed_at,
            },
        )

    # 8-K / 8-K/A Item 1.01 (M&A) or Item 5.02 (CEO departure/appointment)
    if form_raw in ("8-K", "8-K/A"):
        normalized_items = {it.lower().replace("item", "").strip() for it in items}
        has_101 = "1.01" in normalized_items or bool(_ITEM_101_RE.search(text))
        has_502 = "5.02" in normalized_items or bool(_ITEM_502_RE.search(text))

        if has_101 and (bool(_MA_KEYWORDS_RE.search(text)) or not text):
            return CatalystSignal(
                source="SEC_EDGAR",
                event_key=event_key,
                catalyst_type="SEC_8K_ITEM_1_01_MA",
                triggered=True,
                direction="YES",
                confidence=0.94,
                summary=f"8-K Item 1.01 M&A / Material Definitive Agreement for {company} ({ticker}).",
                rejection_reason=None,
                metadata={
                    "form_type": form_raw,
                    "items": sorted(normalized_items | {"1.01"}),
                    "ticker": ticker,
                    "company_name": company,
                    "accession_number": accession,
                    "filed_at": filed_at,
                },
            )

        if has_502 and (bool(_CEO_KEYWORDS_RE.search(text)) or not text):
            return CatalystSignal(
                source="SEC_EDGAR",
                event_key=event_key,
                catalyst_type="SEC_8K_ITEM_5_02_CEO",
                triggered=True,
                direction="YES",
                confidence=0.93,
                summary=f"8-K Item 5.02 CEO departure/appointment for {company} ({ticker}).",
                rejection_reason=None,
                metadata={
                    "form_type": form_raw,
                    "items": sorted(normalized_items | {"5.02"}),
                    "ticker": ticker,
                    "company_name": company,
                    "accession_number": accession,
                    "filed_at": filed_at,
                },
            )

        return CatalystSignal(
            source="SEC_EDGAR",
            event_key=event_key,
            catalyst_type="SEC_8K_NON_CATALYST",
            triggered=False,
            direction="NEUTRAL",
            confidence=0.0,
            summary=f"8-K for {company} did not match actionable Item 1.01 M&A or Item 5.02 CEO.",
            rejection_reason="NON_ACTIONABLE_8K_ITEM",
            metadata={
                "form_type": form_raw,
                "items": sorted(normalized_items),
                "ticker": ticker,
                "company_name": company,
                "accession_number": accession,
                "filed_at": filed_at,
            },
        )

    return CatalystSignal(
        source="SEC_EDGAR",
        event_key=event_key,
        catalyst_type="SEC_UNSUPPORTED_FORM",
        triggered=False,
        direction="NEUTRAL",
        confidence=0.0,
        summary=f"Unsupported SEC form {form_raw or 'EMPTY'} ignored.",
        rejection_reason="UNSUPPORTED_SEC_FORM",
        metadata={
            "form_type": form_raw,
            "ticker": ticker,
            "company_name": company,
            "accession_number": accession,
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# 2. SCOTUS 10:00 AM ET SLIP-OPINION SYLLABUS PARSER
# ═══════════════════════════════════════════════════════════════════════════


_SCOTUS_DOCKET_RE = re.compile(r"\bNo\.?\s*(\d{2,4}-\d{1,5})\b", re.IGNORECASE)
_SCOTUS_CASE_RE = re.compile(
    r"([A-Z][A-Za-z0-9.,'&\-\s]{1,80}\s+v\.\s+[A-Z][A-Za-z0-9.,'&\-\s]{1,80})"
)
_SCOTUS_DECIDED_RE = re.compile(r"Decided\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})")
_SCOTUS_HOLDING_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("REVERSED", re.compile(r"\breversed\s+and\s+remanded\b|\breversed\b", re.IGNORECASE)),
    ("VACATED", re.compile(r"\bvacated\s+and\s+remanded\b|\bvacated\b", re.IGNORECASE)),
    ("AFFIRMED", re.compile(r"\baffirmed\b", re.IGNORECASE)),
)


def parse_scotus_syllabus(
    syllabus_text: str,
    *,
    expected_yes_holding: str = "REVERSED",
) -> CatalystSignal:
    """
    Pure parser for `10:00 AM ET` Supreme Court slip-opinion syllabus text.
    Extracts docket number, case name, and holding direction (`AFFIRMED`, `REVERSED`,
    `VACATED`), and maps to `YES`/`NO` relative to `expected_yes_holding`.
    """
    if not isinstance(syllabus_text, str) or not syllabus_text.strip():
        raise ValueError("syllabus_text must be a non-empty string.")

    text = " ".join(syllabus_text.strip().split())
    docket_m = _SCOTUS_DOCKET_RE.search(text)
    docket = docket_m.group(1) if docket_m else "UNKNOWN_DOCKET"

    case_m = _SCOTUS_CASE_RE.search(syllabus_text)
    if case_m:
        case_name = " ".join(case_m.group(1).strip().split()).rstrip(".,;:")
    else:
        case_name = "UNKNOWN_CASE"

    decided_m = _SCOTUS_DECIDED_RE.search(text)
    decided_date = decided_m.group(1) if decided_m else ""

    # Search preferentially in the trailing disposition / "Held:" section
    holding_direction = "UNKNOWN"
    disposition_phrase = ""
    # Collect ALL matches in tail_window (fallback to full text only if none) and pick terminal match
    tail_window = text[-350:]
    matches: List[Tuple[int, str, str]] = []
    for label, pat in _SCOTUS_HOLDING_PATTERNS:
        for m in pat.finditer(tail_window):
            matches.append((m.end(), label, m.group(0)))
    if not matches:
        for label, pat in _SCOTUS_HOLDING_PATTERNS:
            for m in pat.finditer(text):
                matches.append((m.end(), label, m.group(0)))
    if matches:
        _, holding_direction, disposition_phrase = max(matches, key=lambda item: item[0])

    expected_norm = (expected_yes_holding or "REVERSED").strip().upper()
    if holding_direction == "UNKNOWN":
        return CatalystSignal(
            source="SCOTUS_SYLLABUS",
            event_key=f"SCOTUS:{docket}",
            catalyst_type="SCOTUS_OPINION",
            triggered=False,
            direction="NEUTRAL",
            confidence=0.0,
            summary=f"SCOTUS syllabus {docket} ({case_name}) had no clear disposition.",
            rejection_reason="SCOTUS_HOLDING_UNPARSED",
            metadata={
                "docket": docket,
                "case_name": case_name,
                "decided_date": decided_date,
                "holding_direction": holding_direction,
            },
        )

    direction = "YES" if holding_direction == expected_norm else "NO"
    return CatalystSignal(
        source="SCOTUS_SYLLABUS",
        event_key=f"SCOTUS:{docket}",
        catalyst_type=f"SCOTUS_{holding_direction}",
        triggered=True,
        direction=direction,
        confidence=0.96,
        summary=f"SCOTUS No. {docket} ({case_name}): {disposition_phrase} -> {holding_direction}.",
        rejection_reason=None,
        metadata={
            "docket": docket,
            "case_name": case_name,
            "decided_date": decided_date,
            "holding_direction": holding_direction,
            "disposition_phrase": disposition_phrase,
            "expected_yes_holding": expected_norm,
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# 3. EIA 10:30 AM ET WEEKLY PETROLEUM / NATURAL-GAS RELEASE PARSER
# ═══════════════════════════════════════════════════════════════════════════


_EIA_TEXT_CHANGE_RE = re.compile(
    r"(increased|decreased|rose|fell|built|drew|build|draw)\s+(?:by\s+)?([+-]?\d+(?:\.\d+)?)\s*"
    r"(million\s+barrels|mmbbl|barrels|bbl|bcf|billion\s+cubic\s+feet)",
    re.IGNORECASE,
)


def parse_eia_weekly_release(
    payload: Dict[str, Any],
    *,
    min_abs_surprise: float = 1.0,
) -> CatalystSignal:
    """
    Pure parser for `10:30 AM ET` EIA Weekly Petroleum Status Report (`MMbbl`/`bbl`)
    and Weekly Natural Gas Storage Report (`Bcf`).

    Computes `surprise = actual - consensus`:
      - Negative surprise (`actual < consensus`): larger draw / smaller build -> `BULLISH_DRAW` (`YES`)
      - Positive surprise (`actual > consensus`): larger build / smaller draw -> `BEARISH_BUILD` (`NO`)
    """
    if not isinstance(payload, dict):
        raise ValueError("EIA weekly release payload must be a dict.")

    commodity = str(payload.get("commodity") or "CRUDE_OIL").strip().upper()
    release_ts = str(payload.get("release_ts_utc") or payload.get("period") or "LATEST").strip()
    unit = str(payload.get("unit") or ("Bcf" if "GAS" in commodity else "MMbbl")).strip()
    threshold = _require_finite_float("min_abs_surprise", min_abs_surprise, min_val=0.0)

    consensus = _require_finite_float("consensus", payload.get("consensus"))

    actual_raw = payload.get("actual")
    if actual_raw is None:
        raw_text = str(payload.get("text") or "").strip()
        m = _EIA_TEXT_CHANGE_RE.search(raw_text)
        if not m:
            raise ValueError("EIA payload must provide numeric `actual` or parseable `text`.")
        verb = m.group(1).lower()
        mag = float(m.group(2))
        actual = -abs(mag) if verb in ("decreased", "fell", "drew", "draw") else abs(mag)
        matched_unit = m.group(3).lower()
        if "bcf" in matched_unit or "cubic" in matched_unit:
            unit = "Bcf"
        elif "million" in matched_unit or "mmbbl" in matched_unit:
            unit = "MMbbl"
        else:
            unit = "bbl"
    else:
        actual = _require_finite_float("actual", actual_raw)

    surprise = round(actual - consensus, 4)
    abs_surprise = abs(surprise)
    triggered = abs_surprise >= threshold

    if not triggered:
        eia_dir = "INLINE"
        signal_dir = "NEUTRAL"
        rejection = "EIA_SURPRISE_BELOW_THRESHOLD"
        conf = 0.0
    elif surprise < 0.0:
        eia_dir = "BULLISH_DRAW"
        signal_dir = "YES"
        rejection = None
        conf = min(0.97, round(0.80 + 0.03 * min(5.0, abs_surprise / max(0.5, threshold)), 4))
    else:
        eia_dir = "BEARISH_BUILD"
        signal_dir = "NO"
        rejection = None
        conf = min(0.97, round(0.80 + 0.03 * min(5.0, abs_surprise / max(0.5, threshold)), 4))

    return CatalystSignal(
        source="EIA_WEEKLY",
        event_key=f"EIA:{commodity}:{release_ts}",
        catalyst_type=f"EIA_{commodity}_{eia_dir}",
        triggered=triggered,
        direction=signal_dir,
        confidence=conf,
        summary=(
            f"EIA {commodity}: actual={actual:+.2f} {unit} vs consensus={consensus:+.2f} {unit} "
            f"(surprise={surprise:+.2f} {unit}, {eia_dir})."
        ),
        rejection_reason=rejection,
        metadata={
            "commodity": commodity,
            "actual": actual,
            "consensus": consensus,
            "surprise": surprise,
            "unit": unit,
            "eia_direction": eia_dir,
            "release_ts_utc": release_ts,
            "min_abs_surprise": threshold,
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# 4. KALSHI IOC <= 60c SNIPER & 15-30s RESALE LADDER PLANNER
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ResaleTranche:
    """Single take-profit resale tranche inside the `15-30s` post-catalyst window."""

    delay_seconds: int
    target_bid_cents: float
    contracts: int
    exit_fee_usd: float
    gross_proceeds_usd: float
    net_proceeds_usd: float


@dataclass(frozen=True)
class KalshiIocSniperPlan:
    """Deterministic Kalshi `IOC <= 60.0c` entry + `15-30s` `90c+` resale plan."""

    approved: bool
    rejection_reason: Optional[str]
    idempotency_key: str
    ticker: str
    side: str
    action: str
    time_in_force: str
    limit_price_cents: float
    max_cap_cents: float
    contracts: int
    entry_notional_usd: float
    entry_taker_fee_usd: float
    resale_ladder: Tuple[ResaleTranche, ...]
    total_exit_fee_usd: float
    total_fees_usd: float
    expected_gross_profit_usd: float
    expected_net_profit_usd: float
    expected_net_roi_pct: float
    catalyst_source: str
    catalyst_event_key: str


def build_kalshi_ioc_sniper_plan(
    signal: CatalystSignal,
    *,
    ticker: str,
    best_ask_cents: float,
    ask_depth: int = 250,
    max_notional_usd: float = 500.0,
    max_ioc_cap_cents: float = MAX_SNIPER_IOC_PRICE_CENTS,
    resale_tranche_bids_cents: Sequence[Tuple[int, float, float]] = (
        (15, 90.0, 0.40),
        (22, 93.0, 0.35),
        (30, 96.0, 0.25),
    ),
    exit_is_taker: bool = False,
    category: str = "ECONOMICS",
    title: str = "",
    michigan_resident: bool = True,
) -> KalshiIocSniperPlan:
    """
    Constructs a deterministic Kalshi `IOC` sniper order strictly capped at `<= 60.0c`
    with a paired `15-30s` resale exit ladder into `90c+` bids and exact Kalshi centicent
    fee deductions (`FeeEngine`).

    Hard Guardrails:
      - Rejects untriggered/neutral signals.
      - Rejects any sports ticker/category when `michigan_resident=True` (*KalshiEX LLC v. Schuler*).
      - Strictly enforces `max_ioc_cap_cents <= 60.0` and rejects `best_ask_cents > max_ioc_cap_cents`.
      - Enforces every resale tranche sits in `[15s, 30s]` and `>= 90.0c`.
    """
    clean_ticker = (ticker or "").strip().upper()
    if not clean_ticker:
        raise ValueError("ticker must be a non-empty string.")

    ask_c = _require_finite_float("best_ask_cents", best_ask_cents, min_val=0.1, max_val=99.9)
    cap_c = _require_finite_float(
        "max_ioc_cap_cents", max_ioc_cap_cents, min_val=1.0, max_val=MAX_SNIPER_IOC_PRICE_CENTS
    )
    depth = _require_int("ask_depth", ask_depth, min_val=0)
    max_usd = _require_finite_float("max_notional_usd", max_notional_usd, strictly_positive=True)

    side = OrderSide.YES.value if signal.direction != "NO" else OrderSide.NO.value
    idemp_raw = f"FT03|{signal.source}|{signal.event_key}|{clean_ticker}|{side}|{ask_c:.2f}"
    idemp_key = f"ft03_{hashlib.sha256(idemp_raw.encode('utf-8')).hexdigest()[:16]}"

    def _reject(reason: str) -> KalshiIocSniperPlan:
        return KalshiIocSniperPlan(
            approved=False,
            rejection_reason=reason,
            idempotency_key=idemp_key,
            ticker=clean_ticker,
            side=side,
            action=OrderAction.BUY.value,
            time_in_force=TimeInForce.IOC.value,
            limit_price_cents=round(min(ask_c, cap_c), 2),
            max_cap_cents=round(cap_c, 2),
            contracts=0,
            entry_notional_usd=0.0,
            entry_taker_fee_usd=0.0,
            resale_ladder=(),
            total_exit_fee_usd=0.0,
            total_fees_usd=0.0,
            expected_gross_profit_usd=0.0,
            expected_net_profit_usd=0.0,
            expected_net_roi_pct=0.0,
            catalyst_source=signal.source,
            catalyst_event_key=signal.event_key,
        )

    # 1. Michigan sports geofence
    if michigan_resident and is_sports_kalshi_contract(clean_ticker, category=category, title=title):
        return _reject("REJECTED_MI_SPORTS_INJUNCTION")

    # 2. Signal must be triggered
    if not signal.triggered or signal.direction not in ("YES", "NO"):
        return _reject(signal.rejection_reason or "REJECTED_CATALYST_NOT_TRIGGERED")

    # 3. Hard <= 60.0c IOC cap
    if ask_c > cap_c:
        return _reject("REJECTED_ASK_ABOVE_60C_CAP")

    # 4. Size contracts within notional & L2 depth
    cost_per_contract = ask_c / 100.0
    max_by_notional = int(math.floor(max_usd / cost_per_contract))
    contracts = min(depth, max_by_notional)
    if contracts <= 0:
        return _reject("REJECTED_ZERO_AVAILABLE_CONTRACTS")

    # 5. Validate 15-30s / 90c+ resale ladder
    if not resale_tranche_bids_cents:
        raise ValueError("resale_tranche_bids_cents must not be empty.")
    weight_sum = 0.0
    for delay_s, bid_c, weight in resale_tranche_bids_cents:
        d_s = _require_int("delay_seconds", delay_s, min_val=RESALE_WINDOW_MIN_SECONDS, max_val=RESALE_WINDOW_MAX_SECONDS)
        _ = d_s
        _require_finite_float("target_bid_cents", bid_c, min_val=MIN_RESALE_BID_CENTS, max_val=99.9)
        w = _require_finite_float("tranche_weight", weight, strictly_positive=True, max_val=1.0)
        weight_sum += w
    if not math.isclose(weight_sum, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"resale_tranche_bids_cents weights must sum to 1.0 (got {weight_sum}).")

    # 6. Exact Kalshi centicent taker fee on IOC entry
    entry_notional = round(contracts * cost_per_contract, 4)
    entry_fee = FeeEngine.taker_fee_usd(Venue.KALSHI, ask_c, contracts)

    # Allocate integer contracts across tranches (residual goes to last tranche)
    tranches: List[ResaleTranche] = []
    allocated = 0
    for idx, (delay_s, bid_c, weight) in enumerate(resale_tranche_bids_cents):
        if idx == len(resale_tranche_bids_cents) - 1:
            tranche_qty = contracts - allocated
        else:
            tranche_qty = int(round(contracts * weight))
            tranche_qty = min(tranche_qty, contracts - allocated)
        allocated += tranche_qty
        if tranche_qty <= 0:
            continue
        exit_fee = (
            FeeEngine.taker_fee_usd(Venue.KALSHI, bid_c, tranche_qty)
            if exit_is_taker
            else FeeEngine.maker_fee_usd(Venue.KALSHI, bid_c, tranche_qty)
        )
        gross_proc = round(tranche_qty * (bid_c / 100.0), 4)
        net_proc = round(gross_proc - exit_fee, 4)
        tranches.append(
            ResaleTranche(
                delay_seconds=int(delay_s),
                target_bid_cents=round(float(bid_c), 2),
                contracts=tranche_qty,
                exit_fee_usd=exit_fee,
                gross_proceeds_usd=gross_proc,
                net_proceeds_usd=net_proc,
            )
        )

    total_exit_fee = round(sum(t.exit_fee_usd for t in tranches), 6)
    total_fees = round(entry_fee + total_exit_fee, 6)
    total_gross_proceeds = round(sum(t.gross_proceeds_usd for t in tranches), 4)
    gross_profit = round(total_gross_proceeds - entry_notional, 4)
    net_profit = round(gross_profit - total_fees, 4)
    net_roi_pct = round((net_profit / max(1e-9, entry_notional + entry_fee)) * 100.0, 2)

    return KalshiIocSniperPlan(
        approved=True,
        rejection_reason=None,
        idempotency_key=idemp_key,
        ticker=clean_ticker,
        side=side,
        action=OrderAction.BUY.value,
        time_in_force=TimeInForce.IOC.value,
        limit_price_cents=round(ask_c, 2),
        max_cap_cents=round(cap_c, 2),
        contracts=contracts,
        entry_notional_usd=entry_notional,
        entry_taker_fee_usd=entry_fee,
        resale_ladder=tuple(tranches),
        total_exit_fee_usd=total_exit_fee,
        total_fees_usd=total_fees,
        expected_gross_profit_usd=gross_profit,
        expected_net_profit_usd=net_profit,
        expected_net_roi_pct=net_roi_pct,
        catalyst_source=signal.source,
        catalyst_event_key=signal.event_key,
    )


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT SNAPSHOT FOR CLI / API CONSUMPTION
# ═══════════════════════════════════════════════════════════════════════════


def build_default_catalyst_sniper_snapshot(max_notional_usd: float = 500.0) -> Dict[str, Any]:
    """
    Builds a deterministic offline snapshot of `FT-03` for CLI/API diagnostics:
      - SEC EDGAR `8-K Item 1.01`, `8-K Item 5.02`, `EFFECT`, and filtered `S-1/A` noise
      - SCOTUS `10:00 AM ET` slip-opinion syllabus parse + Kalshi `IOC <= 60c` sniper plan
      - EIA `10:30 AM ET` crude & natural gas surprise parse + Kalshi `IOC <= 60c` sniper plan
      - Rejected `> 60c` ask and rejected MI sports ticker guardrail audits
    """
    sec_ma = parse_sec_edgar_filing(
        {
            "form_type": "8-K",
            "ticker": "ACME",
            "company_name": "Acme Robotics Corp",
            "accession_number": "0001193125-26-100101",
            "filed_at": "2026-12-07T14:01:02Z",
            "items": ["1.01"],
            "text": "Item 1.01 Entry into a Material Definitive Agreement for all-cash merger acquisition.",
        }
    )
    sec_ceo = parse_sec_edgar_filing(
        {
            "form_type": "8-K",
            "ticker": "GLOB",
            "company_name": "Globex Systems Inc",
            "accession_number": "0001193125-26-100502",
            "filed_at": "2026-12-07T14:05:11Z",
            "items": ["5.02"],
            "text": "Item 5.02 Departure of Chief Executive Officer effective immediately.",
        }
    )
    sec_effect = parse_sec_edgar_filing(
        {
            "form_type": "EFFECT",
            "ticker": "NOVA",
            "company_name": "Nova Quantum Holdings",
            "accession_number": "9999999995-26-004210",
            "filed_at": "2026-12-07T14:10:00Z",
        }
    )
    sec_s1a_noise = parse_sec_edgar_filing(
        {
            "form_type": "S-1/A",
            "ticker": "NOVA",
            "company_name": "Nova Quantum Holdings",
            "accession_number": "0001193125-26-099999",
            "filed_at": "2026-12-07T13:55:00Z",
            "text": "Amendment No. 3 to Form S-1 Registration Statement.",
        }
    )

    scotus_sig = parse_scotus_syllabus(
        "SUPREME COURT OF THE UNITED STATES\n"
        "Syllabus\n"
        "SMITH v. UNITED STATES\n"
        "No. 25-412. Argued October 14, 2026—Decided December 7, 2026\n"
        "Held: The statutory text does not authorize the agency rule. "
        "Reversed and remanded.",
        expected_yes_holding="REVERSED",
    )

    eia_crude = parse_eia_weekly_release(
        {
            "commodity": "CRUDE_OIL",
            "actual": -4.6,
            "consensus": -1.2,
            "unit": "MMbbl",
            "release_ts_utc": "2026-12-07T15:30:00Z",
        },
        min_abs_surprise=1.5,
    )
    eia_natgas = parse_eia_weekly_release(
        {
            "commodity": "NATURAL_GAS",
            "actual": -92.0,
            "consensus": -74.0,
            "unit": "Bcf",
            "release_ts_utc": "2026-12-07T15:30:00Z",
        },
        min_abs_surprise=5.0,
    )

    plan_sec_ma = build_kalshi_ioc_sniper_plan(
        sec_ma,
        ticker="KXMA-ACME-26DEC",
        best_ask_cents=54.0,
        ask_depth=400,
        max_notional_usd=max_notional_usd,
        category="CORPORATE",
    )
    plan_scotus = build_kalshi_ioc_sniper_plan(
        scotus_sig,
        ticker="KXSCOTUS-25-412",
        best_ask_cents=58.0,
        ask_depth=350,
        max_notional_usd=max_notional_usd,
        category="COURTS",
    )
    plan_eia = build_kalshi_ioc_sniper_plan(
        eia_crude,
        ticker="KXEIACRUDEW-26DEC07-DRAW",
        best_ask_cents=51.0,
        ask_depth=500,
        max_notional_usd=max_notional_usd,
        category="ENERGY",
    )
    rejected_over_cap = build_kalshi_ioc_sniper_plan(
        sec_ceo,
        ticker="KXCEO-GLOB-26DEC",
        best_ask_cents=64.0,
        ask_depth=200,
        max_notional_usd=max_notional_usd,
        category="CORPORATE",
    )
    rejected_mi_sports = build_kalshi_ioc_sniper_plan(
        sec_effect,
        ticker="KXNBA-DET-BOS-26DEC07",
        best_ask_cents=48.0,
        ask_depth=200,
        max_notional_usd=max_notional_usd,
        category="SPORTS",
        michigan_resident=True,
    )

    return {
        "module": "FT-03_CATALYST_SNIPER",
        "max_ioc_cap_cents": MAX_SNIPER_IOC_PRICE_CENTS,
        "resale_window_seconds": [RESALE_WINDOW_MIN_SECONDS, RESALE_WINDOW_MAX_SECONDS],
        "min_resale_bid_cents": MIN_RESALE_BID_CENTS,
        "signals": {
            "sec_8k_item_1_01": asdict(sec_ma),
            "sec_8k_item_5_02": asdict(sec_ceo),
            "sec_effect": asdict(sec_effect),
            "sec_s1a_filtered": asdict(sec_s1a_noise),
            "scotus_syllabus": asdict(scotus_sig),
            "eia_crude": asdict(eia_crude),
            "eia_natgas": asdict(eia_natgas),
        },
        "sniper_plans": [
            asdict(plan_sec_ma),
            asdict(plan_scotus),
            asdict(plan_eia),
        ],
        "guardrail_rejections": [
            asdict(rejected_over_cap),
            asdict(rejected_mi_sports),
        ],
    }
