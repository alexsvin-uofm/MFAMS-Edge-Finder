# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // MARKET SCANNER & RULE-TRAP AUDITOR        ·░▒▓ ║
# ║ ──── Kalshi V2 & Polymarket Gamma Discovery · Hazard · Velocity Rank ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Live Market & Combo Auto-Discovery, Settlement-Rule Hazard Auditor, and
Bankroll-Aware Velocity Ranker.

Responsibilities:
-----------------
1. Pure deterministic JSON payload normalizers for:
   - Kalshi REST v2 (`/trade-api/v2/events` and `/trade-api/v2/markets`),
     handling fixed-point `*_dollars` (including boundary `"1.0000"` = 100.0c
     and `"0.0000"` = 0.0c without falsy-zero bugs), `*_fp` quantities, NO-leg
     complement reconstruction, `mve_collection_ticker` / `mve_selected_legs`
     combos, and `event_ticker` joins (`mutually_exclusive`, `series_ticker`,
     `settlement_sources`).
   - Polymarket Gamma REST (`/events` and `/markets`), handling `list` /
     `{"events": ...}` / `{"markets": ...}` / `{"data": ...}` / single-dict
     shapes, doubly-encoded JSON string arrays (`clobTokenIds`, `positionIds`,
     `outcomes`, `outcomePrices`), label-indexed `YES` polarity, `negRisk` /
     `negRiskMarketID`, `umaResolutionStatus`, and `orderPriceMinTickSize`.
2. Asynchronous `httpx.AsyncClient` live discovery (`fetch_and_scan_live`)
   supporting injected `client` / `MockTransport` for offline testing and
   graceful per-endpoint error reporting.
3. Deterministic 4-family classification (`StrategyFamily`):
   `CROSS_VENUE_ARB` -> `PARLAY_COMBO_NEGRISK` -> `CRYPTO_15M_MAKER_TWAP`
   -> `KALSHI_NICHE_MAKER`.
4. Deterministic 5-dimension Settlement-Rule & Oracle Hazard Scorer
   (`RuleTrapAuditor.score_rules`), catching timezone cutoff mismatches,
   strict (`>`) vs inclusive (`>=`) tie traps, BRTI 60s TWAP vs 1m close /
   weather oracle divergence, mutually-exclusive UMA dispute tiers, and
   non-stemming mention-market rules with explicit false-positive guards.
5. `FeeEngine`-coupled queue-decay and bankroll-aware annual velocity ranking.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from .models import FeeEngine, MatchedPair, Venue
from .pair_matcher import PairMatcher


KALSHI_REST_V2_EVENTS_URL = "https://external-api.kalshi.com/trade-api/v2/events"
KALSHI_REST_V2_MARKETS_URL = "https://external-api.kalshi.com/trade-api/v2/markets"
POLY_GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
POLY_GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"


class StrategyFamily(str, Enum):
    """Canonical MFAMS Wave 2 strategy family classifications."""

    KALSHI_NICHE_MAKER = "KALSHI_NICHE_MAKER"
    CRYPTO_15M_MAKER_TWAP = "CRYPTO_15M_MAKER_TWAP"
    PARLAY_COMBO_NEGRISK = "PARLAY_COMBO_NEGRISK"
    CROSS_VENUE_ARB = "CROSS_VENUE_ARB"


@dataclass(frozen=True)
class RuleHazardBreakdown:
    """
    Deterministic settlement-rule and oracle hazard decomposition.

    `hazard_score` is clamped to `[0.0, 1.0]` and maps cleanly to:
      - `>= 0.55`: `"REJECT_TRAP"`
      - `>= 0.25`: `"CAUTION_WIDEN"`
      - `< 0.25`:  `"ALLOW"`
    """

    hazard_score: float
    timezone_mismatch_flag: bool
    strict_vs_inclusive_flag: bool
    oracle_twap_mismatch_flag: bool
    uma_dispute_exposure_flag: bool
    non_stemming_mention_flag: bool
    penalties: Dict[str, float]
    warnings: Tuple[str, ...]
    recommended_action: str


@dataclass(frozen=True)
class ScannedMarketOpportunity:
    """Ranked market/combo opportunity with rule hazard and bankroll-aware velocity metrics."""

    market_id: str
    venue: str
    title: str
    strategy_family: str
    category: str
    yes_bid_cents: float
    yes_ask_cents: float
    spread_cents: float
    volume_contracts: float
    open_interest: float
    is_combo_or_negrisk: bool
    mutually_exclusive_slate: bool
    event_ticker: str
    hazard: RuleHazardBreakdown
    gross_edge_bps: float
    fee_bps: float
    queue_decay_factor: float
    adjusted_velocity_annual_pct: float
    rank_score: float
    notes: str


# ── Shared JSON & Numeric Sanitization Helpers ───────────────────────────────


def _finite(raw: Any, fallback: float = 0.0) -> float:
    """Converts `raw` to a finite float, substituting `fallback` on None/NaN/Inf."""
    if raw is None or isinstance(raw, bool):
        return float(fallback)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(fallback)
    if not math.isfinite(val):
        return float(fallback)
    return val


def _sanitize_bankroll(bankroll_usd: Any, default: float = 100.0) -> float:
    """Normalizes bankroll to a strictly positive finite USD float."""
    val = _finite(bankroll_usd, fallback=default)
    if val <= 0.0:
        return float(default)
    return max(1.0, val)


def _to_json_safe(obj: Any) -> Any:
    """
    Recursively converts dataclasses, Enums, tuples, and floats into strictly
    JSON-serializable primitives compatible with `json.dumps(..., allow_nan=False)`.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {str(k): _to_json_safe(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    return obj


def _parse_nonneg_float(raw: Any, default: float = 0.0) -> float:
    """Parses a non-negative finite float from wire fields."""
    if raw is None or isinstance(raw, bool):
        return float(default)
    if isinstance(raw, str) and not raw.strip():
        return float(default)
    val = _finite(raw, fallback=default)
    return max(0.0, val)


def _parse_positive_float(raw: Any, default: float = 0.01) -> float:
    """Parses a strictly positive finite float from wire fields."""
    val = _parse_nonneg_float(raw, default=default)
    return val if val > 0.0 else float(default)


def _parse_kalshi_dollars_to_cents(raw: Any) -> Optional[float]:
    """
    Converts an explicit Kalshi `*_dollars` field unconditionally to cents (`[0.0, 100.0]`).
    Fixes the `(0.0, 1.0)` boundary bug so `"1.0000"` -> `100.0` and `"0.0000"` -> `0.0`.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return round(max(0.0, min(100.0, val * 100.0)), 4)


def _parse_kalshi_legacy_to_cents(raw: Any) -> Optional[float]:
    """
    Converts a legacy Kalshi price field (`yes_bid`, `yes_ask`, etc.) to cents.
    Only scales decimal strings containing `.` in `[0.0, 1.0]` or floats in `(0.0, 1.0)`;
    integer `1` remains `1.0` cent while `"1.0000"` becomes `100.0` cents.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            val = float(s)
        except ValueError:
            return None
        if not math.isfinite(val):
            return None
        if "." in s and 0.0 <= val <= 1.0:
            return round(val * 100.0, 4)
        return round(max(0.0, min(100.0, val)), 4)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    if isinstance(raw, float) and 0.0 < val < 1.0:
        return round(val * 100.0, 4)
    return round(max(0.0, min(100.0, val)), 4)


def _pick_kalshi_price(m: Dict[str, Any], dollars_key: str, legacy_key: str) -> Optional[float]:
    """Selects `*_dollars` when present (`is not None`), else legacy cents field."""
    if m.get(dollars_key) is not None:
        parsed = _parse_kalshi_dollars_to_cents(m.get(dollars_key))
        if parsed is not None:
            return parsed
    if m.get(legacy_key) is not None:
        return _parse_kalshi_legacy_to_cents(m.get(legacy_key))
    return None


def _parse_poly_price_to_cents(raw: Any) -> Optional[float]:
    """
    Converts a Polymarket Gamma decimal-dollar quote (`0.0`..`1.0`, e.g. `"1.0"` -> `100.0`,
    `"0.0"` -> `0.0`, `0.55` -> `55.0`) or cent quote (`> 1.0`) onto `[0.0, 100.0]`.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    if 0.0 <= val <= 1.0:
        return round(val * 100.0, 4)
    return round(max(0.0, min(100.0, val)), 4)


def _decode_gamma_array(raw: Any) -> List[str]:
    """
    Safely decodes Polymarket Gamma list fields (`clobTokenIds`, `positionIds`,
    `outcomes`, `outcomePrices`), supporting native lists, single-encoded JSON
    strings, and double-encoded JSON strings without raising `JSONDecodeError`.
    Preserves positional `""` placeholders for JSON `null` (`None`) entries so
    parallel outcome/price/token indices never shift.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x) if x is not None else "" for x in raw]
    if isinstance(raw, str):
        cur: Any = raw.strip()
        if not cur:
            return []
        for _ in range(2):
            if isinstance(cur, (list, tuple)):
                return [str(x) if x is not None else "" for x in cur]
            if not isinstance(cur, str):
                break
            s = cur.strip()
            if not s:
                return []
            try:
                cur = json.loads(s)
            except (json.JSONDecodeError, TypeError, ValueError):
                if "," in s and not s.startswith(("[", "{", '"')):
                    return [part.strip() for part in s.split(",") if part.strip()]
                return []
        if isinstance(cur, (list, tuple)):
            return [str(x) if x is not None else "" for x in cur]
    return []


def _infer_kalshi_category(raw_cat: str, series_ticker: str, ticker: str, title: str) -> str:
    """Normalizes Kalshi category metadata into canonical MFAMS category tags."""
    cat_up = raw_cat.strip().upper()
    s_up = series_ticker.strip().upper()
    t_up = ticker.strip().upper()
    combined = f"{s_up} {t_up} {title.upper()}"

    if cat_up in ("CRYPTO_15M", "CRYPTO_5M", "CRYPTO_15M_BINARIES", "WEATHER", "NCAAB", "MACRO", "EARNINGS", "COUNTERS"):
        return cat_up
    if any(k in combined for k in ("KXBTC15M", "KXETH15M", "KXSOL15M", "KXCRYPTO15M", "15-MIN", "15 MIN", "15M")):
        if any(c in combined for c in ("BTC", "BITCOIN", "ETH", "ETHEREUM", "SOL", "SOLANA", "CRYPTO")):
            return "CRYPTO_15M"
    if s_up.startswith("KXHIGH") or t_up.startswith("KXHIGH") or "HIGH TEMP" in combined or "°F" in title.upper():
        return "WEATHER"
    if s_up.startswith("KXNCAAMB") or t_up.startswith("KXNCAAMB") or "NCAAB" in combined:
        return "NCAAB"
    if s_up.startswith(("KXEARNINGS", "KXMENTION")) or t_up.startswith(("KXEARNINGS", "KXMENTION")):
        return "EARNINGS"
    if s_up.startswith(("KXTSA", "KXRT", "XTRACKER")) or t_up.startswith(("KXTSA", "KXRT")):
        return "COUNTERS"
    if s_up.startswith(("KXFED", "KXCPI", "KXGDP", "KXPAYROLL")) or "FOMC" in combined or "CPI" in combined:
        return "MACRO"
    if cat_up:
        return cat_up
    return "OTHER"


def _infer_poly_category(raw_cat: str, slug: str, title: str) -> str:
    """Normalizes Polymarket Gamma category/tags into canonical MFAMS category tags."""
    cat_up = raw_cat.strip().upper()
    combined = f"{cat_up} {slug.upper()} {title.upper()}"
    if any(k in combined for k in ("15M", "15-MIN", "15 MIN", "5M", "5-MIN")) and any(
        c in combined for c in ("BTC", "BITCOIN", "ETH", "ETHEREUM", "SOL", "SOLANA", "CRYPTO")
    ):
        return "CRYPTO_15M"
    if any(k in combined for k in ("HIGH TEMP", "TEMPERATURE", "°F", "WEATHER", "NWS", "METAR")):
        return "WEATHER"
    if any(k in combined for k in ("NCAA", "NCAAB", "COLLEGE BASKETBALL")):
        return "NCAAB"
    if any(k in combined for k in ("EARNINGS", "MENTION", "SAY THE WORD")):
        return "EARNINGS"
    if any(k in combined for k in ("FOMC", "FED ", "CPI", "INFLATION", "RATE CUT", "INTEREST RATE")):
        return "MACRO"
    if "SPORTS" in cat_up:
        return "SPORTS"
    if "CRYPTO" in cat_up:
        return "CRYPTO"
    if cat_up:
        return cat_up
    return "OTHER"


# ── Rule-Trap & Oracle Hazard Auditor ────────────────────────────────────────


class RuleTrapAuditor:
    """
    Deterministic 5-dimension settlement-rule and oracle hazard auditor.

    Penalty weights (exact parity with `PROJECT.md § Interface Contracts #1`):
      - `timezone_mismatch`:      +0.25
      - `strict_vs_inclusive`:    +0.20
      - `oracle_twap_mismatch`:   +0.25
      - `uma_dispute_exposure`:   +0.45 (active dispute) / +0.30 (pending or explicit UMA) / +0.18 (Polymarket Global baseline)
      - `non_stemming_mention`:   +0.15

    Total score is capped at `1.0` and mapped to:
      - `>= 0.55`: `"REJECT_TRAP"`
      - `>= 0.25`: `"CAUTION_WIDEN"`
      - `< 0.25`:  `"ALLOW"`
    """

    PENALTY_TIMEZONE_MISMATCH = 0.25
    PENALTY_STRICT_VS_INCLUSIVE = 0.20
    PENALTY_ORACLE_TWAP_MISMATCH = 0.25
    PENALTY_UMA_ACTIVE_DISPUTE = 0.45
    PENALTY_UMA_PENDING_OR_EXPLICIT = 0.30
    PENALTY_UMA_BASELINE_POLY = 0.18
    PENALTY_NON_STEMMING_MENTION = 0.15

    THRESHOLD_CAUTION_WIDEN = 0.25
    THRESHOLD_REJECT_TRAP = 0.55

    @staticmethod
    def score_rules(
        title: str,
        rules_primary: str = "",
        rules_secondary: str = "",
        resolution_source: str = "",
        venue: str = "kalshi",
        uma_resolution_status: str = "",
        category: str = "",
    ) -> RuleHazardBreakdown:
        """
        Scores contract settlement prose and metadata for structural resolution traps.
        Callable via both `RuleTrapAuditor.score_rules(...)` and `RuleTrapAuditor().score_rules(...)`.
        """
        title_s = str(title or "")
        rules_primary_s = str(rules_primary or "")
        rules_secondary_s = str(rules_secondary or "")
        resolution_source_s = str(resolution_source or "")
        venue_s = str(venue or "kalshi")
        uma_s = str(uma_resolution_status or "")
        category_s = str(category or "")

        combined = " ".join(
            part.strip()
            for part in (title_s, rules_primary_s, rules_secondary_s, resolution_source_s)
            if part and part.strip()
        )
        cat_up = category_s.strip().upper()
        uma_low = uma_s.strip().lower()
        venue_low = venue_s.strip().lower()

        warnings: List[str] = []

        # 1. Timezone cutoff / DST mismatch (+0.25)
        has_local_tz = bool(
            re.search(r"\b(?:EST|EDT|CST|CDT|PST|PDT|LST|ET)\b", combined)
            or re.search(
                r"\b(?:eastern\s+time|eastern\s+standard\s+time|eastern\s+daylight\s+time|local\s+standard\s+time|central\s+time|pacific\s+time)\b",
                combined,
                re.I,
            )
        )
        has_utc_tz = bool(
            re.search(r"\b(?:UTC|GMT)\b", combined)
            or re.search(r"\bcoordinated\s+universal\s+time\b", combined, re.I)
        )
        has_lst_marker = bool(re.search(r"\bLST\b", combined)) or bool(
            re.search(r"\blocal\s+standard\s+time\b", combined, re.I)
        )
        has_midnight_or_dst_trap = bool(
            re.search(
                r"\b(?:midnight\s+utc|00:00\s*utc|23:59\s*utc|12:00\s*am\s*utc|utc\s+midnight|calendar\s+day\s+(?:in\s+)?utc|timezone\s+mismatch)\b",
                combined,
                re.I,
            )
        ) or (
            has_lst_marker
            and bool(re.search(r"\b(?:midnight|11:59|dst|daylight|edt|cdt|cutoff|vs\.?)\b", combined, re.I))
        )
        timezone_mismatch_flag = bool((has_local_tz and has_utc_tz) or has_midnight_or_dst_trap)
        tz_penalty = RuleTrapAuditor.PENALTY_TIMEZONE_MISMATCH if timezone_mismatch_flag else 0.0
        if timezone_mismatch_flag:
            warnings.append("Timezone/midnight cutoff ambiguity (local ET/LST vs UTC or DST boundary).")

        # 2. Strict (>) vs inclusive (>=) boundary mismatch (+0.20)
        # Guard against `"at or above $95,000"` / `"at/or above"` matching bare `"above $95,000"`,
        # and against `"-> $95,000"` matching `"> $95,000"`.
        has_strict = bool(
            re.search(
                r"(?:(?<!/)(?<!/or\s)(?<!\sat\s)(?<!^at\s)(?<!\sor\s)(?<!^or\s)\babove\s+\$?\d+(?:,\d{3})*(?:\.\d+)?|\bexceed(?:s|ing)?\s+\$?\d+|\bstrictly\s+(?:greater|above|more)\b|\b(?:greater|more|higher)\s+than(?!\s+or\s+equal)\s+\$?\d+|(?<!-)(?<!>)>(?!=)\s*\$?\d+)",
                combined,
                re.I,
            )
        )
        has_inclusive_or_tie = bool(
            re.search(
                r"(?:(?<![\w.])\$?\d+(?:,\d{3})*(?:\.\d+)?\s*%?\+(?!\d)|(?<![<>])>=\s*\$?\d+|\bat\s+or\s+above\b|\bor\s+(?:above|more|higher|equal)\b|\binclusive\b|\btie\s+boundary\b|\bexact\s+tie\b|\bstrict\s+vs\.?\s+inclusive\b)",
                combined,
                re.I,
            )
        )
        has_explicit_tie_rule = bool(
            re.search(r"\b(?:ties?\s+resolve|if\s+equal|strictly\s+greater\s+than)\b", combined, re.I)
        )
        has_explicit_strict_phrase = bool(
            re.search(r"\b(?:tie\s+boundary|strict\s+vs\.?\s+inclusive)\b", combined, re.I)
        )
        strict_vs_inclusive_flag = bool(
            (has_strict and has_inclusive_or_tie)
            or (has_strict and not has_explicit_tie_rule)
            or has_explicit_strict_phrase
        )
        strict_penalty = RuleTrapAuditor.PENALTY_STRICT_VS_INCLUSIVE if strict_vs_inclusive_flag else 0.0
        if strict_vs_inclusive_flag:
            warnings.append("Strict '>' vs inclusive '>=' boundary / tie-resolution ambiguity.")

        # 3. Oracle / TWAP mismatch (+0.25)
        has_twap_idx = bool(
            re.search(
                r"\b(?:brti|cf\s*benchmarks?|twap|60[- ]?s(?:ec(?:ond)?)?\s+(?:arithmetic\s+)?(?:average|mean))\b",
                combined,
                re.I,
            )
        )
        has_alt_crypto_oracle = bool(
            re.search(
                r"\b(?:1[- ]?m(?:in(?:ute)?)?\s+(?:candle\s+)?close|single[- ]?exchange|binance|coinbase|kraken|bybit|chainlink|pyth|coingecko|last\s+trade\s+price|perp(?:etual)?\s+mark)\b",
                combined,
                re.I,
            )
        )
        has_twc = bool(
            re.search(r"\b(?:the\s+weather\s+company|twc|weather\.com|accuweather)\b", combined, re.I)
        )
        has_nws = bool(
            re.search(r"\b(?:national\s+weather\s+service|nws|noaa|metar|asos|dsm|cli)\b", combined, re.I)
        )
        _non_icao_words = frozenset({
            "KICK", "KENT", "KING", "KEEP", "KIDS", "KILL", "KIND", "KNOW",
            "KNOT", "KNEE", "KEPT", "KEYS", "KHAN", "KISS", "KNIT",
        })
        icao_codes = {
            c for c in re.findall(r"\bK[A-WYZ][A-Z]{2}\b", combined)
            if c not in _non_icao_words
        }
        has_fcf = bool(
            re.search(r"\b(?:5[- ]?min(?:ute)?\s+[^.]{0,60}round|f[- ]?c[- ]?f|double[- ]?rounding)\b", combined, re.I)
        )
        has_explicit_oracle_trap = bool(
            re.search(
                r"\b(?:oracle\s+(?:mismatch|divergence|discrepancy)|twap\s+(?:mismatch|divergence)|index\s+divergence)\b",
                combined,
                re.I,
            )
        )
        is_crypto_15m = cat_up in ("CRYPTO_15M", "CRYPTO_5M", "CRYPTO_15M_BINARIES") or bool(
            re.search(r"\b(?:15m|15-min|15-minute|kxbtc15m|kxeth15m|kxsol15m)\b", combined, re.I)
        )
        oracle_twap_mismatch_flag = bool(
            (has_twap_idx and has_alt_crypto_oracle)
            or (is_crypto_15m and has_alt_crypto_oracle and not has_twap_idx)
            or (has_twc and has_nws)
            or (len(icao_codes) >= 2)
            or has_fcf
            or has_explicit_oracle_trap
        )
        oracle_penalty = RuleTrapAuditor.PENALTY_ORACLE_TWAP_MISMATCH if oracle_twap_mismatch_flag else 0.0
        if oracle_twap_mismatch_flag:
            warnings.append("Oracle/TWAP divergence (e.g., BRTI 60s TWAP vs 1m close or TWC vs NWS/ICAO).")

        # 4. Mutually-exclusive UMA optimistic-oracle exposure tiers (+0.45 / +0.30 / +0.18)
        is_uma_resolved = uma_low in ("resolved", "final", "finalized", "settled")
        has_uma_active_dispute = bool(
            re.search(
                r"(?<!non-)(?<!non\s)(?<!not\s)\b(?:disput(?:e|ed|ing)|challeng(?:e|ed|ing)|dvm|escalat(?:ed|ing)|flagged|void(?:ed)?)\b",
                uma_low,
                re.I,
            )
        ) or bool(
            re.search(
                r"(?<!non-)(?<!non\s)(?<!not\s)\b(?:disputed|challenged|active\s+dispute|dvm\s+vote|escalated\s+to\s+dvm)\b",
                combined,
                re.I,
            )
        )
        if has_uma_active_dispute:
            uma_penalty = RuleTrapAuditor.PENALTY_UMA_ACTIVE_DISPUTE
            warnings.append("Active UMA/DVM dispute or challenge exposure (+0.45).")
        elif is_uma_resolved:
            uma_penalty = 0.0
        elif any(k in uma_low for k in ("propos", "pend", "liven", "non_final", "non-final", "tentative", "review")) or bool(
            re.search(
                r"\b(?:uma|optimistic\s+oracle|ancillarydata|liveness\s+window|2[- ]?hour\s+challenge|dispute\s+bond)\b",
                combined,
                re.I,
            )
        ):
            uma_penalty = RuleTrapAuditor.PENALTY_UMA_PENDING_OR_EXPLICIT
            warnings.append("Pending UMA liveness window or explicit optimistic-oracle bond risk (+0.30).")
        elif "poly" in venue_low and "poly_us" not in venue_low:
            uma_penalty = RuleTrapAuditor.PENALTY_UMA_BASELINE_POLY
            warnings.append("Polymarket Global baseline UMA optimistic-oracle exposure (+0.18).")
        else:
            uma_penalty = 0.0
        uma_dispute_exposure_flag = uma_penalty > 0.0

        # 5. Non-stemming mention rules (+0.15)
        non_stemming_mention_flag = bool(
            cat_up in ("MENTIONS", "MENTIONS_CORP", "MENTIONS_AUDIO", "EARNINGS", "EARNINGS_MENTION")
            or re.search(r"\b(?:kxearnings|kxmention)\b", combined, re.I)
            or re.search(
                r"\b(?:non[- ]?stemming|no\s+stemming|stemming\s+excluded|exact\s+(?:literal\s+)?(?:word|phrase|literal)\s+match|plurals?\s+(?:only|(?:and|or)\s+possessives?)|prepared\s+remarks\s+vs\.?\s+q&a|q&a\s+vs\.?\s+prepared\s+remarks|q&a\s+included|say\s+the\s+word|will\s+[a-z0-9 .&-]{2,35}\s+say\s+[\"\']|mentions?\s+(?:on|during|in)\s+(?:the\s+)?(?:earnings\s+call|press\s+conference|remarks)|warner\s+bros|homonym)\b",
                combined,
                re.I,
            )
        )
        mention_penalty = RuleTrapAuditor.PENALTY_NON_STEMMING_MENTION if non_stemming_mention_flag else 0.0
        if non_stemming_mention_flag:
            warnings.append("Non-stemming mention rule hazard (exact word, plural/possessive, Q&A vs remarks).")

        penalties: Dict[str, float] = {
            "timezone_mismatch": round(tz_penalty, 4),
            "strict_vs_inclusive": round(strict_penalty, 4),
            "oracle_twap_mismatch": round(oracle_penalty, 4),
            "uma_dispute_exposure": round(uma_penalty, 4),
            "non_stemming_mention": round(mention_penalty, 4),
        }
        hazard_score = round(min(1.0, max(0.0, sum(penalties.values()))), 4)

        if hazard_score >= RuleTrapAuditor.THRESHOLD_REJECT_TRAP:
            recommended_action = "REJECT_TRAP"
        elif hazard_score >= RuleTrapAuditor.THRESHOLD_CAUTION_WIDEN:
            recommended_action = "CAUTION_WIDEN"
        else:
            recommended_action = "ALLOW"

        return RuleHazardBreakdown(
            hazard_score=hazard_score,
            timezone_mismatch_flag=timezone_mismatch_flag,
            strict_vs_inclusive_flag=strict_vs_inclusive_flag,
            oracle_twap_mismatch_flag=oracle_twap_mismatch_flag,
            uma_dispute_exposure_flag=uma_dispute_exposure_flag,
            non_stemming_mention_flag=non_stemming_mention_flag,
            penalties=penalties,
            warnings=tuple(warnings),
            recommended_action=recommended_action,
        )


# ── Market & Combo Auto-Discovery Scanner ────────────────────────────────────


class MarketAutoDiscoveryScanner:
    """
    Discovers, normalizes, classifies, rule-audits, and velocity-ranks markets
    from Kalshi REST v2 (`/events`, `/markets`) and Polymarket Gamma (`/events`, `/markets`).
    """

    _FAMILY_BASE_ALPHA_BPS: Dict[StrategyFamily, float] = {
        StrategyFamily.KALSHI_NICHE_MAKER: 220.0,
        StrategyFamily.CRYPTO_15M_MAKER_TWAP: 200.0,
        StrategyFamily.PARLAY_COMBO_NEGRISK: 240.0,
        StrategyFamily.CROSS_VENUE_ARB: 180.0,
    }

    _FAMILY_TURNS_PER_YEAR: Dict[StrategyFamily, float] = {
        StrategyFamily.CRYPTO_15M_MAKER_TWAP: 320.0,
        StrategyFamily.CROSS_VENUE_ARB: 200.0,
        StrategyFamily.KALSHI_NICHE_MAKER: 180.0,
        StrategyFamily.PARLAY_COMBO_NEGRISK: 140.0,
    }

    def __init__(
        self,
        pair_matcher: Optional[PairMatcher] = None,
        auditor: Optional[RuleTrapAuditor] = None,
    ) -> None:
        self.pair_matcher = pair_matcher if pair_matcher is not None else PairMatcher()
        self.auditor = auditor if auditor is not None else RuleTrapAuditor()
        self.last_cross_venue_pairs: List[MatchedPair] = []

    @staticmethod
    def _unwrap_kalshi_events(events_payload: Any) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
        """Builds `events_by_ticker` index and extracts any nested `ev['markets']`."""
        events_list: List[Dict[str, Any]] = []
        if isinstance(events_payload, dict):
            raw_ev = events_payload.get("events")
            if not isinstance(raw_ev, list):
                raw_ev = events_payload.get("data")
            if isinstance(raw_ev, list):
                events_list = [x for x in raw_ev if isinstance(x, dict)]
            elif "event_ticker" in events_payload:
                events_list = [events_payload]
        elif isinstance(events_payload, (list, tuple)):
            events_list = [x for x in events_payload if isinstance(x, dict)]

        events_by_ticker: Dict[str, Dict[str, Any]] = {}
        nested_markets: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for ev in events_list:
            ev_t = str(ev.get("event_ticker") or "").strip().upper()
            if ev_t:
                events_by_ticker[ev_t] = ev
            nested = ev.get("markets")
            if isinstance(nested, list):
                for m in nested:
                    if isinstance(m, dict):
                        nested_markets.append((ev, m))
        return events_by_ticker, nested_markets

    @staticmethod
    def parse_kalshi_markets_payload(
        markets_payload: Any,
        events_payload: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Normalizes Kalshi REST v2 `/markets` and/or `/events` payloads into canonical
        scanner dicts. Handles `*_dollars` (including `"1.0000"` and `"0.0000"`),
        `*_fp` quantities, NO-leg complement reconstruction, `mve_*` combo fields,
        and `event_ticker` joins (`mutually_exclusive`, `series_ticker`, `settlement_sources`).
        """
        events_by_ticker, nested_from_events = MarketAutoDiscoveryScanner._unwrap_kalshi_events(events_payload)

        raw_market_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        if isinstance(markets_payload, dict):
            if isinstance(markets_payload.get("markets"), list):
                for m in markets_payload["markets"]:
                    if isinstance(m, dict):
                        raw_market_pairs.append(({}, m))
            elif isinstance(markets_payload.get("events"), list):
                ev_map_m, nested_m = MarketAutoDiscoveryScanner._unwrap_kalshi_events(markets_payload)
                events_by_ticker.update(ev_map_m)
                raw_market_pairs.extend(nested_m)
            elif isinstance(markets_payload.get("data"), list):
                for item in markets_payload["data"]:
                    if isinstance(item, dict):
                        if isinstance(item.get("markets"), list):
                            ev_t = str(item.get("event_ticker") or "").strip().upper()
                            if ev_t:
                                events_by_ticker[ev_t] = item
                            for m in item["markets"]:
                                if isinstance(m, dict):
                                    raw_market_pairs.append((item, m))
                        else:
                            raw_market_pairs.append(({}, item))
            elif "ticker" in markets_payload:
                raw_market_pairs.append(({}, markets_payload))
        elif isinstance(markets_payload, (list, tuple)):
            for item in markets_payload:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("markets"), list):
                    ev_t = str(item.get("event_ticker") or "").strip().upper()
                    if ev_t:
                        events_by_ticker[ev_t] = item
                    for m in item["markets"]:
                        if isinstance(m, dict):
                            raw_market_pairs.append((item, m))
                else:
                    raw_market_pairs.append(({}, item))

        # Append any nested markets from `events_payload` not already covered by `markets_payload`
        if not raw_market_pairs and nested_from_events:
            raw_market_pairs.extend(nested_from_events)
        elif nested_from_events:
            seen_t = {str(m.get("ticker") or "").strip().upper() for _, m in raw_market_pairs if m.get("ticker")}
            for ev, m in nested_from_events:
                t_up = str(m.get("ticker") or "").strip().upper()
                if t_up and t_up not in seen_t:
                    raw_market_pairs.append((ev, m))
                    seen_t.add(t_up)

        normalized: List[Dict[str, Any]] = []
        seen_tickers: set[str] = set()

        for inline_ev, m in raw_market_pairs:
            ticker = str(m.get("ticker") or "").strip().upper()
            if not ticker or ticker in seen_tickers:
                continue
            seen_tickers.add(ticker)

            event_ticker = str(m.get("event_ticker") or inline_ev.get("event_ticker") or "").strip().upper()
            ev = events_by_ticker.get(event_ticker, inline_ev)

            series_ticker = str(
                m.get("series_ticker")
                or ev.get("series_ticker")
                or (ticker.split("-", 1)[0] if "-" in ticker else "")
            ).strip().upper()

            title = str(m.get("title") or ev.get("title") or ticker).strip()
            subtitle = str(m.get("subtitle") or m.get("yes_sub_title") or "").strip()
            raw_cat = str(m.get("category") or ev.get("category") or "").strip()
            category = _infer_kalshi_category(raw_cat, series_ticker, ticker, title)
            status = str(m.get("status") or "open").strip().lower()

            if ev.get("mutually_exclusive") is not None:
                mutually_exclusive = bool(ev.get("mutually_exclusive"))
            elif m.get("mutually_exclusive") is not None:
                mutually_exclusive = bool(m.get("mutually_exclusive"))
            else:
                mutually_exclusive = False

            # Settlement sources extraction
            raw_sources = ev.get("settlement_sources") or m.get("settlement_sources") or []
            source_parts: List[str] = []
            if isinstance(raw_sources, list):
                for src in raw_sources:
                    if isinstance(src, dict):
                        name = str(src.get("name") or "").strip()
                        url = str(src.get("url") or "").strip()
                        if name:
                            source_parts.append(name)
                        elif url:
                            source_parts.append(url)
                    elif src is not None:
                        s_val = str(src).strip()
                        if s_val:
                            source_parts.append(s_val)
            elif isinstance(raw_sources, str) and raw_sources.strip():
                source_parts.append(raw_sources.strip())
            resolution_source = "; ".join(source_parts)

            # Price normalization + NO-leg complement reconstruction (avoiding falsy-0.0 `or` bugs)
            raw_yes_bid = _pick_kalshi_price(m, "yes_bid_dollars", "yes_bid")
            raw_yes_ask = _pick_kalshi_price(m, "yes_ask_dollars", "yes_ask")
            raw_no_bid = _pick_kalshi_price(m, "no_bid_dollars", "no_bid")
            raw_no_ask = _pick_kalshi_price(m, "no_ask_dollars", "no_ask")
            last_price = _pick_kalshi_price(m, "last_price_dollars", "last_price")

            yb = raw_yes_bid if raw_yes_bid is not None else (
                round(100.0 - raw_no_ask, 4) if raw_no_ask is not None else None
            )
            ya = raw_yes_ask if raw_yes_ask is not None else (
                round(100.0 - raw_no_bid, 4) if raw_no_bid is not None else None
            )
            if yb is None and ya is None:
                if last_price is not None:
                    yb = max(0.0, round(last_price - 1.0, 4))
                    ya = min(100.0, round(last_price + 1.0, 4))
                else:
                    yb = 0.0
                    ya = 100.0
            elif yb is None:
                yb = 0.0
            elif ya is None:
                ya = 100.0

            yes_bid_cents = round(max(0.0, min(100.0, yb)), 4)
            yes_ask_cents = round(max(yes_bid_cents, min(100.0, ya)), 4)
            spread_cents = round(max(0.0, yes_ask_cents - yes_bid_cents), 4)
            mid_cents = round(0.5 * (yes_bid_cents + yes_ask_cents), 4)

            # Fixed-point quantity normalization (`*_fp` preferred over legacy)
            vol_raw = m.get("volume_fp") if m.get("volume_fp") is not None else m.get("volume")
            oi_raw = m.get("open_interest_fp") if m.get("open_interest_fp") is not None else m.get("open_interest")
            ybs_raw = m.get("yes_bid_size_fp") if m.get("yes_bid_size_fp") is not None else m.get("yes_bid_size")
            yas_raw = m.get("yes_ask_size_fp") if m.get("yes_ask_size_fp") is not None else m.get("yes_ask_size")

            volume_contracts = round(_parse_nonneg_float(vol_raw, 0.0), 4)
            open_interest = round(_parse_nonneg_float(oi_raw, 0.0), 4)
            yes_bid_size = round(_parse_nonneg_float(ybs_raw, 0.0), 4)
            yes_ask_size = round(_parse_nonneg_float(yas_raw, 0.0), 4)

            # Combo / Multi-Variate Event (MVE) flags
            mve_collection_ticker = str(m.get("mve_collection_ticker") or "").strip().upper()
            mve_legs = m.get("mve_selected_legs") if isinstance(m.get("mve_selected_legs"), list) else []
            is_combo_or_negrisk = bool(
                mve_collection_ticker
                or len(mve_legs) > 0
                or "MVE" in ticker
                or "COMBO" in series_ticker
                or "PARLAY" in series_ticker
            )

            rules_primary = str(m.get("rules_primary") or ev.get("rules_primary") or "").strip()
            rules_secondary = str(m.get("rules_secondary") or ev.get("rules_secondary") or "").strip()
            close_time = str(m.get("close_time") or m.get("expiration_time") or ev.get("strike_date") or "").strip()

            normalized.append(
                {
                    "market_id": ticker,
                    "ticker": ticker,
                    "venue": "kalshi",
                    "title": title,
                    "subtitle": subtitle,
                    "slug": ticker.lower(),
                    "event_ticker": event_ticker,
                    "series_ticker": series_ticker,
                    "category": category,
                    "status": status,
                    "yes_bid_cents": yes_bid_cents,
                    "yes_ask_cents": yes_ask_cents,
                    "spread_cents": spread_cents,
                    "mid_cents": mid_cents,
                    "volume_contracts": volume_contracts,
                    "open_interest": open_interest,
                    "yes_bid_size": yes_bid_size,
                    "yes_ask_size": yes_ask_size,
                    "is_combo_or_negrisk": is_combo_or_negrisk,
                    "mutually_exclusive_slate": mutually_exclusive,
                    "mve_collection_ticker": mve_collection_ticker,
                    "mve_leg_count": len(mve_legs),
                    "neg_risk": False,
                    "neg_risk_market_id": "",
                    "rules_primary": rules_primary,
                    "rules_secondary": rules_secondary,
                    "resolution_source": resolution_source,
                    "uma_resolution_status": "",
                    "tick_size_cents": 1.0,
                    "close_time": close_time,
                    "outcomes": ["YES", "NO"],
                    "token_ids": [],
                    "raw_market": m,
                    "raw_event": ev,
                }
            )

        return normalized

    @staticmethod
    def parse_polymarket_gamma_payload(markets_or_events_payload: Any) -> List[Dict[str, Any]]:
        """
        Normalizes Polymarket Gamma `/events` or `/markets` payloads (list, dict with
        `"events"`/`"markets"`/`"data"`, or single-market dict). Safely decodes doubly-encoded
        JSON arrays (`clobTokenIds`, `positionIds`, `outcomes`, `outcomePrices`), aligns
        `YES` outcome polarity by label, and retains `negRisk` / `umaResolutionStatus`.
        """
        if markets_or_events_payload is None:
            return []

        raw_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

        def _collect_from_seq(seq: Sequence[Any]) -> None:
            for item in seq:
                if not isinstance(item, dict):
                    continue
                nested = item.get("markets")
                if isinstance(nested, list):
                    for sub in nested:
                        if isinstance(sub, dict):
                            raw_pairs.append((item, sub))
                else:
                    raw_pairs.append(({}, item))

        if isinstance(markets_or_events_payload, (list, tuple)):
            _collect_from_seq(markets_or_events_payload)
        elif isinstance(markets_or_events_payload, dict):
            if isinstance(markets_or_events_payload.get("events"), list):
                _collect_from_seq(markets_or_events_payload["events"])
            elif isinstance(markets_or_events_payload.get("markets"), list):
                _event_meta_keys = (
                    "id", "title", "slug", "ticker", "negRisk", "negRiskMarketID",
                    "mutuallyExclusive", "startDate", "endDate", "resolutionSource",
                    "umaResolutionStatus", "description", "category",
                )
                if any(k in markets_or_events_payload for k in _event_meta_keys):
                    _collect_from_seq([markets_or_events_payload])
                else:
                    _collect_from_seq(markets_or_events_payload["markets"])
            elif isinstance(markets_or_events_payload.get("data"), list):
                _collect_from_seq(markets_or_events_payload["data"])
            elif any(
                k in markets_or_events_payload
                for k in ("conditionId", "condition_id", "question", "id", "slug")
            ):
                raw_pairs.append(({}, markets_or_events_payload))
        else:
            return []

        normalized: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        for ev, m in raw_pairs:
            market_id = str(
                m.get("conditionId")
                or m.get("condition_id")
                or m.get("id")
                or m.get("slug")
                or ""
            ).strip()
            title = str(m.get("question") or m.get("title") or ev.get("title") or "").strip()
            if not market_id and not title:
                continue
            if not market_id:
                market_id = title
            if market_id in seen_ids:
                continue
            seen_ids.add(market_id)

            outcomes = _decode_gamma_array(m.get("outcomes"))
            pos_ids = _decode_gamma_array(m.get("positionIds"))
            clob_ids = _decode_gamma_array(m.get("clobTokenIds"))
            token_ids = pos_ids if any(t.strip() for t in pos_ids) else clob_ids
            raw_prices = _decode_gamma_array(m.get("outcomePrices"))

            upper_outcomes = [o.strip().upper() for o in outcomes]
            if "YES" in upper_outcomes:
                yes_idx = upper_outcomes.index("YES")
            else:
                yes_idx = 0

            # Mid-price from outcomePrices[yes_idx]
            mid_cents = 50.0
            if 0 <= yes_idx < len(raw_prices):
                parsed_mid = _parse_poly_price_to_cents(raw_prices[yes_idx])
                if parsed_mid is not None:
                    mid_cents = parsed_mid

            # BBO from bestBid / bestAsk with explicit None checks (never falsy-0 `or`)
            raw_bid = _parse_poly_price_to_cents(m.get("bestBid"))
            raw_ask = _parse_poly_price_to_cents(m.get("bestAsk"))

            tick_raw = m.get("orderPriceMinTickSize") if m.get("orderPriceMinTickSize") is not None else m.get("minimum_tick_size")
            tick_f = _parse_positive_float(tick_raw, 0.01)
            tick_size_cents = round(tick_f * 100.0 if tick_f <= 1.0 else tick_f, 4)

            if raw_bid is not None and raw_ask is not None:
                yb = raw_bid
                ya = raw_ask
                mid_cents = round(0.5 * (yb + ya), 4)
            elif raw_bid is not None:
                yb = raw_bid
                ya = min(100.0, round(max(yb + tick_size_cents, mid_cents + 1.0), 4))
            elif raw_ask is not None:
                ya = raw_ask
                yb = max(0.0, round(min(ya - tick_size_cents, mid_cents - 1.0), 4))
            else:
                yb = max(0.0, round(mid_cents - 1.0, 4))
                ya = min(100.0, round(mid_cents + 1.0, 4))

            yes_bid_cents = round(max(0.0, min(100.0, yb)), 4)
            yes_ask_cents = round(max(yes_bid_cents, min(100.0, ya)), 4)
            spread_cents = round(max(0.0, yes_ask_cents - yes_bid_cents), 4)

            neg_risk = bool(m.get("negRisk") or ev.get("negRisk") or m.get("enableNegRisk") or False)
            neg_risk_market_id = str(m.get("negRiskMarketID") or ev.get("negRiskMarketID") or "").strip()
            mutually_exclusive = bool(
                ev.get("negRisk") or m.get("negRisk") or ev.get("mutuallyExclusive") or False
            )
            uma_status = str(
                m.get("umaResolutionStatus")
                or m.get("resolutionStatus")
                or ev.get("umaResolutionStatus")
                or ""
            ).strip()
            resolution_source = str(m.get("resolutionSource") or ev.get("resolutionSource") or "").strip()
            description = str(m.get("description") or ev.get("description") or "").strip()
            end_date = str(
                m.get("endDate") or ev.get("endDate") or m.get("end_date_iso") or m.get("gameStartTime") or ""
            ).strip()
            slug = str(m.get("slug") or ev.get("slug") or "").strip()
            event_ticker = str(ev.get("ticker") or ev.get("slug") or neg_risk_market_id or "").strip()

            raw_cat = str(m.get("category") or ev.get("category") or m.get("sportsMarketType") or "").strip()
            category = _infer_poly_category(raw_cat, slug, title)

            vol_raw = m.get("volumeNum") if m.get("volumeNum") is not None else (
                m.get("volume") if m.get("volume") is not None else ev.get("volume")
            )
            liq_raw = m.get("liquidityNum") if m.get("liquidityNum") is not None else (
                m.get("liquidity") if m.get("liquidity") is not None else ev.get("liquidity")
            )
            volume_usd = _parse_nonneg_float(vol_raw, 0.0)
            liquidity_usd = _parse_nonneg_float(liq_raw, 0.0)
            price_dollars = max(0.05, min(0.95, mid_cents / 100.0))
            volume_contracts = round(volume_usd / price_dollars, 2)
            open_interest = round(liquidity_usd / price_dollars, 2)

            is_combo_or_negrisk = bool(neg_risk or neg_risk_market_id or len(outcomes) > 2)

            normalized.append(
                {
                    "market_id": market_id,
                    "ticker": market_id,
                    "venue": "poly_global",
                    "title": title,
                    "subtitle": "",
                    "slug": slug,
                    "event_ticker": event_ticker,
                    "series_ticker": "",
                    "category": category,
                    "status": "closed" if m.get("closed") else "open",
                    "yes_bid_cents": yes_bid_cents,
                    "yes_ask_cents": yes_ask_cents,
                    "spread_cents": spread_cents,
                    "mid_cents": round(mid_cents, 4),
                    "volume_contracts": volume_contracts,
                    "open_interest": open_interest,
                    "yes_bid_size": 0.0,
                    "yes_ask_size": 0.0,
                    "is_combo_or_negrisk": is_combo_or_negrisk,
                    "mutually_exclusive_slate": mutually_exclusive,
                    "mve_collection_ticker": "",
                    "mve_leg_count": len(outcomes) if len(outcomes) > 2 else 0,
                    "neg_risk": neg_risk,
                    "neg_risk_market_id": neg_risk_market_id,
                    "rules_primary": description,
                    "rules_secondary": "",
                    "resolution_source": resolution_source,
                    "uma_resolution_status": uma_status,
                    "tick_size_cents": tick_size_cents,
                    "close_time": end_date,
                    "outcomes": outcomes,
                    "token_ids": token_ids,
                    "raw_market": m,
                    "raw_event": ev,
                }
            )

        return normalized

    @staticmethod
    def classify_strategy_family(
        normalized_market: Dict[str, Any],
        cross_venue_matches: Optional[List[MatchedPair]] = None,
    ) -> StrategyFamily:
        """
        Deterministically classifies a normalized market into one of the four MFAMS
        Wave 2 `StrategyFamily` regimes with priority:
          1. `CROSS_VENUE_ARB`
          2. `PARLAY_COMBO_NEGRISK`
          3. `CRYPTO_15M_MAKER_TWAP`
          4. `KALSHI_NICHE_MAKER`
        """
        market_id = str(normalized_market.get("market_id") or "").strip()
        ticker = str(normalized_market.get("ticker") or market_id).strip()
        ticker_up = ticker.upper()
        market_id_low = market_id.lower()

        if cross_venue_matches:
            for pair in cross_venue_matches:
                if pair.kalshi_ticker and pair.kalshi_ticker.strip().upper() == ticker_up:
                    return StrategyFamily.CROSS_VENUE_ARB
                if pair.poly_condition_id and pair.poly_condition_id.strip().lower() == market_id_low:
                    return StrategyFamily.CROSS_VENUE_ARB

        if bool(normalized_market.get("is_cross_venue_candidate")):
            return StrategyFamily.CROSS_VENUE_ARB

        series_up = str(normalized_market.get("series_ticker") or "").strip().upper()
        title_s = str(normalized_market.get("title") or "")
        slug_s = str(normalized_market.get("slug") or "")
        combo_blob = f"{series_up} {ticker_up} {title_s} {slug_s}"

        if (
            bool(normalized_market.get("is_combo_or_negrisk"))
            or bool(str(normalized_market.get("mve_collection_ticker") or "").strip())
            or bool(normalized_market.get("neg_risk"))
            or bool(str(normalized_market.get("neg_risk_market_id") or "").strip())
            or bool(re.search(r"\b(?:PARLAY|COMBO|MVE|MULTILEG|SAME[- ]GAME|SGP|NEGRISK)\b", combo_blob, re.I))
        ):
            return StrategyFamily.PARLAY_COMBO_NEGRISK

        cat_up = str(normalized_market.get("category") or "").strip().upper()
        if (
            cat_up in ("CRYPTO_15M", "CRYPTO_5M", "CRYPTO_15M_BINARIES")
            or series_up.startswith(("KXBTC15M", "KXETH15M", "KXSOL15M", "KXCRYPTO15M"))
            or ticker_up.startswith(("KXBTC15M", "KXETH15M", "KXSOL15M", "KXCRYPTO15M"))
            or (
                bool(re.search(r"\b(?:15[- ]?m(?:in(?:ute)?)?|5[- ]?m(?:in(?:ute)?)?|brti|60s\s+twap)\b", combo_blob, re.I))
                and bool(re.search(r"\b(?:btc|bitcoin|eth|ethereum|sol|solana|crypto|chainlink)\b", combo_blob, re.I))
            )
        ):
            return StrategyFamily.CRYPTO_15M_MAKER_TWAP

        return StrategyFamily.KALSHI_NICHE_MAKER

    def _safe_match_cross_venue(
        self,
        kalshi_norm: List[Dict[str, Any]],
        poly_norm: List[Dict[str, Any]],
    ) -> List[MatchedPair]:
        """
        Safely invokes `PairMatcher.match_catalogs` using enriched Kalshi dicts
        (guaranteed `series_ticker`) and pre-validated Polymarket dicts (filtering
        any entries with malformed `outcomePrices`/`line` that would otherwise raise
        inside `PairMatcher`). Never mutates or crashes on dirty live payloads.
        """
        if not kalshi_norm or not poly_norm:
            return []

        kalshi_inputs: List[Dict[str, Any]] = []
        for kn in kalshi_norm:
            raw_m = kn.get("raw_market")
            m_copy = dict(raw_m) if isinstance(raw_m, dict) else {}
            raw_ev = kn.get("raw_event")
            ev_dict = raw_ev if isinstance(raw_ev, dict) else {}
            if not m_copy.get("ticker"):
                m_copy["ticker"] = kn["ticker"]
            if not m_copy.get("series_ticker") and kn.get("series_ticker"):
                m_copy["series_ticker"] = kn["series_ticker"]
            if not m_copy.get("event_ticker") and kn.get("event_ticker"):
                m_copy["event_ticker"] = kn["event_ticker"]

            cur_title = str(m_copy.get("title") or kn.get("title") or "").strip()
            ev_title = str(ev_dict.get("title") or "").strip()
            if ev_title and not re.search(r"\b(?:vs\.?|v\.|at)\b|@", cur_title, re.I):
                m_copy["title"] = ev_title
            elif not m_copy.get("title") and cur_title:
                m_copy["title"] = cur_title

            # Sanitize numeric Kalshi fields so one malformed string/non-finite value
            # cannot raise `ValueError` inside `PairMatcher.normalize_kalshi_events`.
            for num_key in (
                "floor_strike",
                "cap_strike",
                "yes_bid_dollars",
                "yes_ask_dollars",
                "last_price_dollars",
                "yes_bid",
                "yes_ask",
                "last_price",
            ):
                if num_key in m_copy and m_copy[num_key] is not None:
                    val = _finite(m_copy[num_key], fallback=float("nan"))
                    m_copy[num_key] = val if math.isfinite(val) else None

            if m_copy.get("yes_bid_dollars") is None and m_copy.get("yes_bid") is None:
                m_copy["yes_bid_dollars"] = f"{kn['yes_bid_cents'] / 100.0:.4f}"
            if m_copy.get("yes_ask_dollars") is None and m_copy.get("yes_ask") is None:
                m_copy["yes_ask_dollars"] = f"{kn['yes_ask_cents'] / 100.0:.4f}"
            kalshi_inputs.append(m_copy)

        poly_inputs: List[Dict[str, Any]] = []
        for pn in poly_norm:
            raw_pm = pn.get("raw_market")
            pm_copy = dict(raw_pm) if isinstance(raw_pm, dict) else {}
            raw_ev = pn.get("raw_event")
            ev_dict = raw_ev if isinstance(raw_ev, dict) else {}

            if not pm_copy.get("conditionId") and not pm_copy.get("condition_id"):
                pm_copy["conditionId"] = pn["market_id"]
            if not pm_copy.get("question"):
                pm_copy["question"] = pn["title"]
            if not pm_copy.get("description") and pn.get("rules_primary"):
                pm_copy["description"] = pn["rules_primary"]
            if not pm_copy.get("gameStartTime") and not pm_copy.get("eventStartTime") and ev_dict.get("startDate"):
                pm_copy["gameStartTime"] = ev_dict["startDate"]
            elif not pm_copy.get("gameStartTime") and not pm_copy.get("endDate") and pn.get("close_time"):
                pm_copy["endDate"] = pn["close_time"]

            # Ensure `outcomes`, `clobTokenIds`/`positionIds`, and `outcomePrices` are clean JSON
            outcomes = pn.get("outcomes") or []
            token_ids = pn.get("token_ids") or []
            if (
                not isinstance(outcomes, list)
                or len(outcomes) != 2
                or len(token_ids) != 2
                or any(not str(o).strip() for o in outcomes)
                or any(not str(t).strip() for t in token_ids)
            ):
                continue
            pm_copy["outcomes"] = list(outcomes)
            if pm_copy.get("positionIds") is not None:
                pm_copy["positionIds"] = list(token_ids)
            else:
                pm_copy["clobTokenIds"] = list(token_ids)

            raw_prices = _decode_gamma_array(pm_copy.get("outcomePrices"))
            if len(raw_prices) == len(outcomes):
                valid_prices = True
                for rp in raw_prices:
                    if not math.isfinite(_finite(rp, fallback=float("nan"))):
                        valid_prices = False
                        break
                pm_copy["outcomePrices"] = raw_prices if valid_prices else []
            else:
                pm_copy["outcomePrices"] = []

            if pm_copy.get("line") is not None:
                lv = _finite(pm_copy.get("line"), fallback=float("nan"))
                if not math.isfinite(lv):
                    pm_copy["line"] = None
                else:
                    pm_copy["line"] = lv

            poly_inputs.append(pm_copy)

        if not kalshi_inputs or not poly_inputs:
            return []

        try:
            pairs, _ = self.pair_matcher.match_catalogs(kalshi_inputs, poly_inputs)
            return list(pairs)
        except Exception:
            clean_kalshi: List[Dict[str, Any]] = []
            for ki in kalshi_inputs:
                try:
                    self.pair_matcher.match_catalogs([ki], [])
                    clean_kalshi.append(ki)
                except Exception:
                    continue
            clean_poly: List[Dict[str, Any]] = []
            for pi in poly_inputs:
                try:
                    self.pair_matcher.match_catalogs([], [pi])
                    clean_poly.append(pi)
                except Exception:
                    continue
            if not clean_kalshi or not clean_poly:
                return []
            try:
                pairs, _ = self.pair_matcher.match_catalogs(clean_kalshi, clean_poly)
                return list(pairs)
            except Exception:
                return []

    def _score_and_rank_market(
        self,
        nm: Dict[str, Any],
        family: StrategyFamily,
        hazard: RuleHazardBreakdown,
        bankroll_usd: float,
    ) -> ScannedMarketOpportunity:
        """Computes fee-, spread-, queue-, and hazard-adjusted velocity metrics."""
        venue_str = str(nm.get("venue") or "kalshi").lower()
        category = str(nm.get("category") or "OTHER")

        yb = max(0.0, min(100.0, _finite(nm.get("yes_bid_cents"), 0.0)))
        ya = max(yb, min(100.0, _finite(nm.get("yes_ask_cents"), 100.0)))
        spread_cents = round(max(0.0, ya - yb), 4)
        mid_cents = max(1.0, min(99.0, 0.5 * (yb + ya)))
        p_mid = mid_cents / 100.0

        volume_contracts = _parse_nonneg_float(nm.get("volume_contracts"), 0.0)
        open_interest = _parse_nonneg_float(nm.get("open_interest"), 0.0)

        # 1. Gross Edge (bps)
        base_alpha_bps = self._FAMILY_BASE_ALPHA_BPS[family]
        if nm.get("model_edge_bps") is not None:
            cand_edge = _finite(nm.get("model_edge_bps"), fallback=base_alpha_bps)
            base_alpha_bps = max(0.0, min(2000.0, cand_edge))
        spread_capture_bps = min(spread_cents, 8.0) * 0.5 * 100.0
        gross_edge_bps = round(base_alpha_bps + spread_capture_bps, 2)

        # 2. Exact FeeEngine coupling evaluated on 100-contract batch (no single-contract $0.0001 rounding noise)
        if family == StrategyFamily.PARLAY_COMBO_NEGRISK and venue_str == "kalshi":
            fee_usd = FeeEngine.kalshi_combo_maker_fee_usd(
                contracts=100,
                price=mid_cents / 100.0,
                cliff_rebate_share=0.25,
            )
        elif family == StrategyFamily.CROSS_VENUE_ARB:
            fee_usd = FeeEngine.maker_fee_usd(Venue.KALSHI, mid_cents, 100) + FeeEngine.taker_fee_usd(
                Venue.POLY_GLOBAL,
                mid_cents,
                100,
                category=category or "OTHER",
            )
        elif venue_str == "kalshi":
            fee_usd = FeeEngine.maker_fee_usd(Venue.KALSHI, mid_cents, 100)
        else:
            fee_usd = FeeEngine.maker_fee_usd(Venue.POLY_GLOBAL, mid_cents, 100)
        fee_bps = round((fee_usd / 100.0) * 10_000.0, 2)

        # 3. Spread adverse-selection drag & net edge
        spread_drag_bps = min(250.0, 0.25 * spread_cents * 100.0)
        net_edge_bps = max(-500.0, gross_edge_bps - fee_bps - spread_drag_bps)

        # 4. Queue decay factor in [0.05, 1.0] capturing book depth, bankroll saturation & spread quality
        liq_score = max(0.10, min(1.0, (volume_contracts + 2.0 * open_interest) / 500.0))
        book_capacity_usd = max(50.0, (0.25 * volume_contracts + 0.50 * open_interest) * p_mid)
        cap_decay = 1.0 / (1.0 + (0.05 * bankroll_usd) / book_capacity_usd)
        if spread_cents <= 10.0:
            spread_factor = max(0.15, 1.0 - 0.03 * spread_cents)
        else:
            spread_factor = max(0.15, 0.70 * math.exp(-0.08 * (spread_cents - 10.0)))
        queue_decay_factor = round(max(0.05, min(1.0, liq_score * cap_decay * spread_factor)), 4)

        # 5. Annual velocity & rank score
        turns_per_year = self._FAMILY_TURNS_PER_YEAR[family]
        deploy_frac = max(0.005, min(0.25, book_capacity_usd / bankroll_usd))
        raw_annual_pct = (net_edge_bps / 10_000.0) * turns_per_year * deploy_frac * 100.0

        if hazard.recommended_action == "REJECT_TRAP":
            adjusted_velocity_annual_pct = 0.0
            rank_score = round(-100.0 * hazard.hazard_score, 4)
        else:
            hazard_mult = max(0.10, 1.0 - 0.65 * hazard.hazard_score)
            adjusted_velocity_annual_pct = round(
                max(-500.0, min(5000.0, raw_annual_pct * queue_decay_factor * hazard_mult)),
                2,
            )
            rank_score = round(adjusted_velocity_annual_pct * (1.0 - 0.5 * hazard.hazard_score), 4)

        note_parts = [
            f"action={hazard.recommended_action}",
            f"net_edge={net_edge_bps:.1f}bps",
            f"cap=${book_capacity_usd:.0f}",
        ]
        if hazard.warnings:
            note_parts.append(hazard.warnings[0])

        return ScannedMarketOpportunity(
            market_id=str(nm.get("market_id") or ""),
            venue=venue_str,
            title=str(nm.get("title") or ""),
            strategy_family=family.value,
            category=category,
            yes_bid_cents=round(yb, 4),
            yes_ask_cents=round(ya, 4),
            spread_cents=spread_cents,
            volume_contracts=round(volume_contracts, 4),
            open_interest=round(open_interest, 4),
            is_combo_or_negrisk=bool(nm.get("is_combo_or_negrisk")),
            mutually_exclusive_slate=bool(nm.get("mutually_exclusive_slate")),
            event_ticker=str(nm.get("event_ticker") or ""),
            hazard=hazard,
            gross_edge_bps=_finite(gross_edge_bps, 0.0),
            fee_bps=_finite(fee_bps, 0.0),
            queue_decay_factor=_finite(queue_decay_factor, 0.05),
            adjusted_velocity_annual_pct=_finite(adjusted_velocity_annual_pct, 0.0),
            rank_score=_finite(rank_score, 0.0),
            notes="; ".join(note_parts),
        )

    def scan_payloads(
        self,
        kalshi_markets_payload: Optional[Any] = None,
        kalshi_events_payload: Optional[Any] = None,
        poly_payload: Optional[Any] = None,
        bankroll_usd: float = 2500.0,
        min_hazard_filter: float = 1.0,
    ) -> List[ScannedMarketOpportunity]:
        """
        Parses Kalshi and Polymarket payloads, matches cross-venue pairs via `PairMatcher`,
        scores settlement hazards, computes bankroll-aware velocity rankings, filters by
        `hazard.hazard_score <= min_hazard_filter`, and returns descending-ranked results.
        """
        safe_bankroll = _sanitize_bankroll(bankroll_usd, default=100.0)
        hazard_ceiling = max(0.0, min(1.0, _finite(min_hazard_filter, fallback=1.0)))

        kalshi_norm = (
            self.parse_kalshi_markets_payload(kalshi_markets_payload, kalshi_events_payload)
            if (kalshi_markets_payload is not None or kalshi_events_payload is not None)
            else []
        )
        poly_norm = (
            self.parse_polymarket_gamma_payload(poly_payload)
            if poly_payload is not None
            else []
        )

        cross_venue_matches = self._safe_match_cross_venue(kalshi_norm, poly_norm)
        self.last_cross_venue_pairs = cross_venue_matches

        opportunities: List[ScannedMarketOpportunity] = []
        for nm in kalshi_norm + poly_norm:
            family = self.classify_strategy_family(nm, cross_venue_matches=cross_venue_matches)
            hazard = self.auditor.score_rules(
                title=str(nm.get("title") or ""),
                rules_primary=str(nm.get("rules_primary") or ""),
                rules_secondary=str(nm.get("rules_secondary") or ""),
                resolution_source=str(nm.get("resolution_source") or ""),
                venue=str(nm.get("venue") or "kalshi"),
                uma_resolution_status=str(nm.get("uma_resolution_status") or ""),
                category=str(nm.get("category") or ""),
            )
            if hazard.hazard_score > hazard_ceiling:
                continue
            opp = self._score_and_rank_market(nm, family, hazard, safe_bankroll)
            opportunities.append(opp)

        opportunities.sort(
            key=lambda o: (
                o.rank_score,
                o.adjusted_velocity_annual_pct,
                -o.hazard.hazard_score,
                o.market_id,
            ),
            reverse=True,
        )
        return opportunities

    async def fetch_and_scan_live(
        self,
        bankroll_usd: float = 2500.0,
        limit: int = 50,
        client: Optional[httpx.AsyncClient] = None,
    ) -> Dict[str, Any]:
        """
        Concurrently fetches live open markets/events from Kalshi V2 REST and
        Polymarket Gamma, deduplicates records, and returns a JSON-safe scan payload.
        Supports an injected `httpx.AsyncClient` (e.g. `MockTransport`) without closing it.
        """
        safe_bankroll = _sanitize_bankroll(bankroll_usd, default=100.0)
        safe_limit = max(1, min(500, int(_finite(limit, fallback=50.0))))
        page_limit = min(safe_limit, 200)
        errors: List[str] = []

        async def _get_json(
            active_client: httpx.AsyncClient,
            label: str,
            url: str,
            params: Dict[str, Any],
        ) -> Any:
            try:
                if not str(url).lower().startswith("https://"):
                    raise ValueError(f"Non-HTTPS scanner URL blocked: {url!r}")
                resp = await active_client.get(url, params=params)
                resp.raise_for_status()
                if len(resp.content) > 4_194_304:
                    raise ValueError(f"{label} response exceeded 4 MiB safety limit")
                return resp.json()
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
                return None

        async def _fetch_all(active_client: httpx.AsyncClient) -> Tuple[Any, Any, Any, Any]:
            return await asyncio.gather(
                _get_json(
                    active_client,
                    "kalshi_events",
                    KALSHI_REST_V2_EVENTS_URL,
                    {"status": "open", "limit": page_limit},
                ),
                _get_json(
                    active_client,
                    "kalshi_markets",
                    KALSHI_REST_V2_MARKETS_URL,
                    {"status": "open", "limit": page_limit},
                ),
                _get_json(
                    active_client,
                    "poly_events",
                    POLY_GAMMA_EVENTS_URL,
                    {"active": "true", "closed": "false", "limit": page_limit},
                ),
                _get_json(
                    active_client,
                    "poly_markets",
                    POLY_GAMMA_MARKETS_URL,
                    {"active": "true", "closed": "false", "limit": page_limit},
                ),
            )

        if client is not None:
            k_events_raw, k_markets_raw, p_events_raw, p_markets_raw = await _fetch_all(client)
        else:
            async with httpx.AsyncClient(
                timeout=10.0,
                headers={"User-Agent": "MFAMS-Edge-Finder/2.0", "Accept": "application/json"},
            ) as owned_client:
                k_events_raw, k_markets_raw, p_events_raw, p_markets_raw = await _fetch_all(owned_client)

        # Combine and deduplicate Polymarket /events and /markets payloads (preferring /events)
        combined_poly: List[Dict[str, Any]] = []
        seen_poly_ids: set[str] = set()

        def _extract_poly_items(payload: Any) -> List[Dict[str, Any]]:
            if isinstance(payload, list):
                return [x for x in payload if isinstance(x, dict)]
            if isinstance(payload, dict):
                for key in ("events", "markets", "data"):
                    if isinstance(payload.get(key), list):
                        return [x for x in payload[key] if isinstance(x, dict)]
                return [payload]
            return []

        for ev_item in _extract_poly_items(p_events_raw):
            combined_poly.append(ev_item)
            nested = ev_item.get("markets")
            if isinstance(nested, list):
                for sub in nested:
                    if isinstance(sub, dict):
                        cid = str(sub.get("conditionId") or sub.get("condition_id") or sub.get("id") or "").strip()
                        if cid:
                            seen_poly_ids.add(cid)
            else:
                cid = str(ev_item.get("conditionId") or ev_item.get("condition_id") or ev_item.get("id") or "").strip()
                if cid:
                    seen_poly_ids.add(cid)

        for m_item in _extract_poly_items(p_markets_raw):
            cid = str(m_item.get("conditionId") or m_item.get("condition_id") or m_item.get("id") or "").strip()
            if cid and cid in seen_poly_ids:
                continue
            if cid:
                seen_poly_ids.add(cid)
            combined_poly.append(m_item)

        opportunities = self.scan_payloads(
            kalshi_markets_payload=k_markets_raw,
            kalshi_events_payload=k_events_raw,
            poly_payload=combined_poly if combined_poly else None,
            bankroll_usd=safe_bankroll,
            min_hazard_filter=1.0,
        )

        return _build_snapshot_dict(
            source="live_rest",
            bankroll_usd=safe_bankroll,
            opportunities=opportunities,
            cross_venue_pairs=self.last_cross_venue_pairs,
            errors=errors,
        )


def _build_snapshot_dict(
    source: str,
    bankroll_usd: float,
    opportunities: List[ScannedMarketOpportunity],
    cross_venue_pairs: Sequence[MatchedPair],
    errors: List[str],
) -> Dict[str, Any]:
    """Assembles a strictly JSON-safe scanner summary dictionary."""
    by_family = {fam.value: 0 for fam in StrategyFamily}
    by_action = {"ALLOW": 0, "CAUTION_WIDEN": 0, "REJECT_TRAP": 0}
    for opp in opportunities:
        by_family[opp.strategy_family] = by_family.get(opp.strategy_family, 0) + 1
        by_action[opp.hazard.recommended_action] = by_action.get(opp.hazard.recommended_action, 0) + 1

    summary = {
        "total_markets": len(opportunities),
        "cross_venue_pairs": len(cross_venue_pairs),
        "by_strategy_family": by_family,
        "by_recommended_action": by_action,
        "top_market_id": opportunities[0].market_id if opportunities else None,
        "top_rank_score": _finite(opportunities[0].rank_score, 0.0) if opportunities else 0.0,
    }

    return _to_json_safe(
        {
            "source": source,
            "bankroll_usd": round(bankroll_usd, 2),
            "opportunities": opportunities,
            "cross_venue_pairs": list(cross_venue_pairs),
            "summary": summary,
            "errors": errors,
        }
    )


def build_default_scanner_snapshot(bankroll_usd: float = 2500.0) -> Dict[str, Any]:
    """
    Produces a deterministic offline multi-venue scanner snapshot covering all 4
    `StrategyFamily` regimes and all 5 `RuleTrapAuditor` hazard dimensions (including
    `"1.0000"`/`"0.0000"` dollar strings, `negRisk`, `mve_collection_ticker`, a live
    `PairMatcher`-aligned `CROSS_VENUE_ARB` pair, and `ALLOW` / `CAUTION_WIDEN` /
    `REJECT_TRAP` verdicts).
    """
    safe_bankroll = _sanitize_bankroll(bankroll_usd, default=100.0)

    kalshi_events_payload = {
        "events": [
            {
                "event_ticker": "KXHIGHCHI-26NOV29",
                "series_ticker": "KXHIGHCHI",
                "title": "Chicago High Temperature Nov 29",
                "category": "WEATHER",
                "mutually_exclusive": True,
                "settlement_sources": [{"name": "NWS Daily Climate Report (CLI) at KMDW"}],
            },
            {
                "event_ticker": "KXTSA-26NOV29",
                "series_ticker": "KXTSA",
                "title": "TSA Daily Screened Passengers Nov 29",
                "category": "COUNTERS",
                "mutually_exclusive": True,
                "settlement_sources": [{"name": "TSA Checkpoint Travel Numbers"}],
            },
            {
                "event_ticker": "KXBTC15M-26NOV29",
                "series_ticker": "KXBTC15M",
                "title": "Bitcoin 15-Minute Interval Price",
                "category": "CRYPTO_15M",
                "mutually_exclusive": False,
                "settlement_sources": [{"name": "CF Benchmarks BRTI 60s TWAP"}],
            },
            {
                "event_ticker": "KXMVECOMB-26NOV29",
                "series_ticker": "KXMVECOMB",
                "title": "Duke Win + Over 148.5 Combo",
                "category": "SPORTS",
                "mutually_exclusive": False,
                "settlement_sources": [{"name": "NCAA Official Box Score"}],
            },
            {
                "event_ticker": "KXNCAAMBGAME-26NOV29MICHVILL",
                "series_ticker": "KXNCAAMBGAME",
                "title": "Michigan at Villanova Winner?",
                "category": "NCAAB",
                "mutually_exclusive": True,
                "settlement_sources": [{"name": "NCAA Official Box Score"}],
            },
            {
                "event_ticker": "KXRT-26NOV29",
                "series_ticker": "KXRT",
                "title": "Rotten Tomatoes Score Threshold",
                "category": "COUNTERS",
                "mutually_exclusive": False,
                "settlement_sources": [{"name": "Rotten Tomatoes Tomatometer"}],
            },
            {
                "event_ticker": "KXEARNINGS-26NOV29",
                "series_ticker": "KXEARNINGS",
                "title": "Corporate Earnings Call Mention",
                "category": "EARNINGS",
                "mutually_exclusive": False,
                "settlement_sources": [{"name": "Official Earnings Transcript"}],
            },
        ]
    }

    kalshi_markets_payload = {
        "markets": [
            {
                "ticker": "KXHIGHCHI-26NOV29-T46",
                "event_ticker": "KXHIGHCHI-26NOV29",
                "title": "Chicago High 46°F or higher",
                "yes_bid_dollars": "0.5200",
                "yes_ask_dollars": "0.5500",
                "volume_fp": "1450.00",
                "open_interest_fp": "620.00",
                "rules_primary": "Resolves YES if the NWS Daily Climate Report (CLI) at KMDW records a daily high of 46°F or higher.",
            },
            {
                "ticker": "KXTSA-26NOV29-2450",
                "event_ticker": "KXTSA-26NOV29",
                "title": "TSA Passengers 2,450,000 or more",
                "yes_bid_dollars": "0.6100",
                "yes_ask_dollars": "0.6400",
                "volume_fp": "980.00",
                "open_interest_fp": "410.00",
                "rules_primary": "Resolves YES if TSA reports 2,450,000 or more screened travelers for the calendar day at 9:00 AM ET.",
            },
            {
                "ticker": "KXBTC15M-26NOV29-T95000",
                "event_ticker": "KXBTC15M-26NOV29",
                "title": "Bitcoin >= $95,000 at 15m close",
                "yes_bid_dollars": "0.4800",
                "yes_ask_dollars": "0.5000",
                "volume_fp": "4200.00",
                "open_interest_fp": "1150.00",
                "rules_primary": "Resolves YES if the 60 1-per-second CF Benchmarks BRTI TWAP is at or above $95,000.",
            },
            {
                "ticker": "KXMVECOMB-26NOV29-DUKE-OVR",
                "event_ticker": "KXMVECOMB-26NOV29",
                "title": "Duke ML + Over 148.5 MVE Combo",
                "yes_bid_dollars": "0.3700",
                "yes_ask_dollars": "0.4100",
                "volume_fp": "760.00",
                "open_interest_fp": "310.00",
                "mve_collection_ticker": "KXMVECOMB-COLL-26NOV29",
                "mve_selected_legs": [
                    {"event_ticker": "KXNCAAMBGAME-26NOV29DUKE", "side": "yes"},
                    {"event_ticker": "KXNCAAMBTOTAL-26NOV29DUKE", "side": "yes"},
                ],
                "rules_primary": "Includes overtime; settles on official NCAA box score.",
            },
            {
                "ticker": "KXNCAAMBGAME-26NOV29MICHVILL-MICH",
                "event_ticker": "KXNCAAMBGAME-26NOV29MICHVILL",
                "title": "Michigan at Villanova Winner?",
                "yes_sub_title": "Michigan",
                "no_sub_title": "Villanova",
                "yes_bid_dollars": "0.5400",
                "yes_ask_dollars": "0.5600",
                "volume_fp": "1850.00",
                "open_interest_fp": "740.00",
                "rules_primary": "Game tips off at 8:00 PM ET; overtime counts toward final winner.",
            },
            {
                "ticker": "KXRT-26NOV29-ABOVE75",
                "event_ticker": "KXRT-26NOV29",
                "title": "Tomatometer Above 75%",
                "yes_bid_dollars": "0.9900",
                "yes_ask_dollars": "1.0000",
                "no_bid_dollars": "0.0000",
                "volume_fp": "520.00",
                "open_interest_fp": "240.00",
                "rules_primary": "Resolves YES strictly if the Tomatometer score is above 75 at cutoff.",
            },
            {
                "ticker": "KXEARNINGS-26NOV29-INFLATION",
                "event_ticker": "KXEARNINGS-26NOV29",
                "title": "Will CEO say 'inflation' during Q3 earnings call?",
                "yes_bid_dollars": "0.4400",
                "yes_ask_dollars": "0.4800",
                "volume_fp": "420.00",
                "open_interest_fp": "190.00",
                "rules_primary": "Non-stemming exact word match across prepared remarks and Q&A; plurals and possessives excluded unless listed.",
            },
            {
                "ticker": "KXBTC15M-26NOV29-TRAP",
                "event_ticker": "KXBTC15M-26NOV29",
                "title": "Bitcoin 15m Above $95,500 Trap",
                "yes_bid_dollars": "0.4900",
                "yes_ask_dollars": "0.5200",
                "volume_fp": "900.00",
                "open_interest_fp": "300.00",
                "rules_primary": "Cutoff uses 11:59 PM EST vs midnight UTC; strict > $95,500 despite >= $95,500 summary; Binance 1m candle close vs CF Benchmarks BRTI 60s TWAP.",
            },
        ]
    }

    poly_payload = [
        {
            "id": "ev_mich_vill",
            "title": "Michigan vs. Villanova",
            "negRisk": False,
            "startDate": "2026-11-30T01:00:00Z",
            "markets": [
                {
                    "conditionId": "0xcond_mich_vill_26nov29",
                    "question": "Michigan vs. Villanova",
                    "outcomes": '["Villanova", "Michigan"]',
                    "clobTokenIds": '["tok_vill_no", "tok_mich_yes"]',
                    "outcomePrices": '["0.44", "0.56"]',
                    "bestBid": "0.43",
                    "bestAsk": "0.45",
                    "orderPriceMinTickSize": 0.01,
                    "volumeNum": 32000.0,
                    "liquidityNum": 8500.0,
                    "negRisk": False,
                    "umaResolutionStatus": "resolved",
                    "description": "NCAAB game tip-off 8:00 PM ET; overtime is included in final result.",
                    "gameStartTime": "2026-11-30T01:00:00Z",
                    "category": "NCAAB",
                }
            ],
        },
        {
            "id": "ev_fomc_negrisk",
            "title": "December FOMC Rate Decision",
            "negRisk": True,
            "negRiskMarketID": "0xnegrisk_fomc_dec",
            "mutuallyExclusive": True,
            "markets": [
                {
                    "conditionId": "0xcond_fomc_cut25",
                    "question": "Fed cuts 25 bps at December FOMC?",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["tok_fomc_yes", "tok_fomc_no"]',
                    "outcomePrices": '["0.68", "0.32"]',
                    "bestBid": "0.67",
                    "bestAsk": "0.69",
                    "orderPriceMinTickSize": 0.005,
                    "volumeNum": 125000.0,
                    "liquidityNum": 24000.0,
                    "negRisk": True,
                    "negRiskMarketID": "0xnegrisk_fomc_dec",
                    "umaResolutionStatus": "final",
                    "description": "Resolves YES if the FOMC target range is lowered by 25 bps.",
                    "category": "MACRO",
                }
            ],
        },
        {
            "id": "ev_uma_pending",
            "title": "NYC High Temperature Proposed UMA",
            "negRisk": False,
            "markets": [
                {
                    "conditionId": "0xcond_nyc_pending",
                    "question": "NYC High 50°F or higher",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["tok_nyc_yes", "tok_nyc_no"]',
                    "outcomePrices": '["0.42", "0.58"]',
                    "bestBid": "0.40",
                    "bestAsk": "0.43",
                    "orderPriceMinTickSize": 0.01,
                    "volumeNum": 5400.0,
                    "liquidityNum": 1800.0,
                    "umaResolutionStatus": "proposed",
                    "resolutionSource": "UMA Optimistic Oracle",
                    "description": "Pending 2-hour challenge liveness window on NWS KNYC daily high.",
                    "category": "WEATHER",
                }
            ],
        },
        {
            "id": "ev_uma_disputed",
            "title": "Disputed Weather & Cutoff Trap",
            "negRisk": False,
            "markets": [
                {
                    "conditionId": "0xcond_disputed_trap",
                    "question": "Chicago High temperature disputed market",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["tok_disp_yes", "tok_disp_no"]',
                    "outcomePrices": '["0.50", "0.50"]',
                    "bestBid": "0.48",
                    "bestAsk": "0.52",
                    "orderPriceMinTickSize": 0.01,
                    "volumeNum": 2100.0,
                    "liquidityNum": 700.0,
                    "umaResolutionStatus": "disputed",
                    "resolutionSource": "UMA Optimistic Oracle",
                    "description": "Active dispute escalated to DVM vote: midnight UTC vs EST cutoff and TWC vs NWS KMDW discrepancy.",
                    "category": "WEATHER",
                }
            ],
        },
    ]

    scanner = MarketAutoDiscoveryScanner()
    opportunities = scanner.scan_payloads(
        kalshi_markets_payload=kalshi_markets_payload,
        kalshi_events_payload=kalshi_events_payload,
        poly_payload=poly_payload,
        bankroll_usd=safe_bankroll,
        min_hazard_filter=1.0,
    )

    return _build_snapshot_dict(
        source="default_offline_snapshot",
        bankroll_usd=safe_bankroll,
        opportunities=opportunities,
        cross_venue_pairs=scanner.last_cross_venue_pairs,
        errors=[],
    )
