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
from datetime import datetime
from enum import Enum
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from .kalshi_new_alpha_parlays import (
    KalshiExactFeeCalculator,
    KalshiNetNewStrategiesEngine,
    exact_equicorrelated_student_t5_copula_prob,
)
from .models import FeeEngine, MatchedPair, Venue
from .pair_matcher import PairMatcher
from .security_guard import build_hardened_ssl_context, validate_outbound_https_url


KALSHI_REST_V2_EVENTS_URL = "https://external-api.kalshi.com/trade-api/v2/events"
KALSHI_REST_V2_MARKETS_URL = "https://external-api.kalshi.com/trade-api/v2/markets"
KALSHI_REST_V2_MULTIVARIATE_EVENTS_URL = "https://api.elections.kalshi.com/trade-api/v2/events/multivariate"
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
    tick_size_cents: float = 1.0
    strike_type: str = ""
    strike_floor: Optional[float] = None
    strike_cap: Optional[float] = None
    series_ticker: str = ""
    close_ts_ms: Optional[int] = None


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


# ── AL-08 Helpers (Timestamps, Subpenny Ranges, Sports Geofence, Parity Keys) ──


_SPORTS_MVE_PREFIXES: Tuple[str, ...] = (
    "SPORTS",
    "NFL",
    "NBA",
    "MLB",
    "NHL",
    "NCAAB",
    "NCAAF",
    "NCAAMB",
    "NCAAFB",
    "PGA",
    "SOCCER",
    "TENNIS",
    "MMA",
    "UFC",
    "WNBA",
    "EPL",
    "MLS",
    "NASCAR",
    "KXNCAA",
    "KXNCAAMB",
    "KXNCAAFB",
    "KXNFL",
    "KXNBA",
    "KXMLB",
    "KXNHL",
    "KXPGA",
    "KXSOCCER",
    "KXTENNIS",
    "KXMMA",
    "KXUFC",
    "KXWNBA",
    "KXSPORTS",
    "KXMVESPORTS",
)

_UNDERLYING_D_BASES = frozenset({"BTC", "ETH", "INX", "NDX", "SOL", "FED", "CPI", "GDP"})


def _parse_optional_float(raw: Any) -> Optional[float]:
    """Parses an optional finite float, returning `None` on missing/bool/NaN/Inf."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _parse_ts_ms(raw: Any) -> Optional[int]:
    """Parses epoch sec/ms or ISO-8601 timestamps into epoch ms, or `None`."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            return None
        return int(round(val * 1000.0)) if val < 1_000_000_000_000.0 else int(round(val))
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = float(s)
        if not math.isfinite(val) or val <= 0.0:
            return None
        return int(round(val * 1000.0)) if val < 1_000_000_000_000.0 else int(round(val))
    except ValueError:
        pass
    iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        dt_obj = datetime.fromisoformat(iso)
        return int(round(dt_obj.timestamp() * 1000.0))
    except ValueError:
        return None


def is_sports_mve_market(
    *,
    category: str = "",
    series_ticker: str = "",
    collection_ticker: str = "",
    event_ticker: str = "",
    title: str = "",
    legs: Sequence[Dict[str, Any]] = (),
) -> bool:
    """Classifies sports MVE contracts using category/series/collection/leg prefixes."""
    tokens = [
        str(category or "").strip().upper(),
        str(series_ticker or "").strip().upper(),
        str(collection_ticker or "").strip().upper(),
        str(event_ticker or "").strip().upper(),
    ]
    for leg in legs:
        if isinstance(leg, dict):
            tokens.append(str(leg.get("category") or "").strip().upper())
            tokens.append(str(leg.get("series_ticker") or "").strip().upper())
            tokens.append(str(leg.get("event_ticker") or "").strip().upper())
            tokens.append(str(leg.get("market_ticker") or leg.get("ticker") or "").strip().upper())
    for tok in tokens:
        if not tok:
            continue
        if tok in _SPORTS_MVE_PREFIXES:
            return True
        if any(tok.startswith(pfx) for pfx in _SPORTS_MVE_PREFIXES):
            return True
        if "SPORTS" in tok:
            return True
    title_up = str(title or "").upper()
    if any(
        re.search(rf"\b{kw}\b", title_up)
        for kw in ("NFL", "NBA", "MLB", "NHL", "NCAAB", "NCAAF", "PGA", "SOCCER", "TENNIS", "MMA", "UFC")
    ):
        return True
    return False


def canonical_underlying_key(
    series_ticker: str = "",
    event_ticker: str = "",
    title: str = "",
) -> str:
    """
    Canonicalizes Kalshi sibling series/event prefixes onto one shared underlying key
    for cross-event `S-NEW-6` matching (e.g., `KXBTC`/`KXBTCD` -> `BTC`, `KXETH`/`KXETHD` -> `ETH`,
    `KXINX`/`KXINXD` -> `INX`, `KXCPI` -> `CPI`, `KXFED` -> `FED`).
    """
    raw = str(series_ticker or "").strip().upper()
    if not raw and event_ticker:
        raw = str(event_ticker).strip().upper().split("-", 1)[0]
    if raw:
        tok = raw[2:] if raw.startswith("KX") and len(raw) > 2 else raw
        for suf in ("RANGE", "RNG"):
            if tok.endswith(suf) and len(tok) > len(suf):
                tok = tok[: -len(suf)]
                break
        if len(tok) >= 4 and tok.endswith(("D", "U", "R")) and tok[:-1] in _UNDERLYING_D_BASES:
            tok = tok[:-1]
        elif tok.startswith("HIGH") and len(tok) > 5 and tok.endswith(("D", "R")):
            tok = tok[:-1]
        if tok:
            return tok
    title_up = str(title or "").upper()
    for base in ("BTC", "ETH", "INX", "NDX", "SOL", "CPI", "FED"):
        if re.search(rf"\b{base}\b", title_up):
            return base
    return ""


def extract_settlement_horizon_token(event_ticker: str = "", close_time: str = "") -> str:
    """Extracts a canonical horizon token (e.g. `26NOV29` or `2026-11-29T21:00`)."""
    ev = str(event_ticker or "").strip().upper()
    if "-" in ev:
        parts = [p for p in ev.split("-") if p]
        if len(parts) >= 2:
            # Prefer date-like token such as 26NOV29 or 26NOV2917
            for part in parts[1:]:
                if re.match(r"^\d{2}[A-Z]{3}\d{2}", part):
                    return part
            return parts[1]
    ct = str(close_time or "").strip()
    if ct:
        return ct[:16]
    return ""


def horizons_match(
    close_ts_a: Optional[int],
    token_a: str,
    close_ts_b: Optional[int],
    token_b: str,
    tol_ms: int = 300_000,
) -> bool:
    """Matches two contracts' settlement horizons via `close_ts_ms` tolerance or date token."""
    if close_ts_a is not None and close_ts_b is not None:
        return abs(int(close_ts_a) - int(close_ts_b)) <= int(tol_ms)
    ta = str(token_a or "").strip().upper()
    tb = str(token_b or "").strip().upper()
    if ta and tb:
        if ta == tb:
            return True
        if len(ta) >= 7 and len(tb) >= 7 and ta[:7] == tb[:7]:
            # Only allow prefix match when neither side has conflicting hour suffix
            if len(ta) == 7 or len(tb) == 7:
                return True
    return False


def _derive_kalshi_tick_info(
    m: Dict[str, Any],
    ev: Dict[str, Any],
) -> Tuple[float, bool, List[Dict[str, float]], str]:
    """Derives `(tick_size_cents, is_tapered_deci_cent, price_ranges, price_level_structure)`."""
    pls = str(m.get("price_level_structure") or ev.get("price_level_structure") or "").strip()
    raw_ranges = m.get("price_ranges") if isinstance(m.get("price_ranges"), list) else ev.get("price_ranges")
    cleaned_ranges: List[Dict[str, float]] = []
    min_subpenny_step: Optional[float] = None

    if isinstance(raw_ranges, list):
        for r in raw_ranges:
            if not isinstance(r, dict):
                continue
            st = _parse_optional_float(r.get("start"))
            en = _parse_optional_float(r.get("end"))
            sp = _parse_optional_float(r.get("step"))
            if sp is not None and sp > 0.0:
                cleaned_ranges.append(
                    {
                        "start": st if st is not None else 0.0,
                        "end": en if en is not None else 1.0,
                        "step": sp,
                    }
                )
                if sp < 0.01 - 1e-12:
                    if min_subpenny_step is None or sp < min_subpenny_step:
                        min_subpenny_step = sp

    explicit_tick = _parse_optional_float(m.get("tick_size_cents"))
    if "tapered_deci_cent" in pls.lower():
        tick_c = 0.1 if min_subpenny_step is None else round(min_subpenny_step * 100.0, 4)
        return (tick_c if 0.0 < tick_c < 1.0 else 0.1), True, cleaned_ranges, pls
    if min_subpenny_step is not None:
        tick_c = round(min_subpenny_step * 100.0, 4)
        return (tick_c if 0.0 < tick_c < 1.0 else 0.1), True, cleaned_ranges, pls
    if explicit_tick is not None and 0.0 < explicit_tick < 1.0:
        return round(explicit_tick, 4), True, cleaned_ranges, pls
    if bool(m.get("is_tapered_deci_cent")):
        return 0.1, True, cleaned_ranges, pls
    return 1.0, False, cleaned_ranges, pls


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
        self.last_multivariate_events: List[Dict[str, Any]] = []
        self.last_al08_opportunities: Dict[str, Any] = {}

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
            elif m.get("mutually_exclusive_slate") is not None:
                mutually_exclusive = bool(m.get("mutually_exclusive_slate"))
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
            close_ts_ms = _parse_ts_ms(
                m.get("close_ts_ms")
                or m.get("close_time")
                or m.get("expiration_time")
                or ev.get("strike_date")
            )

            tick_size_cents, is_tapered_deci_cent, price_ranges, price_level_structure = _derive_kalshi_tick_info(
                m, ev
            )
            strike_type = str(m.get("strike_type") or ev.get("strike_type") or "").strip().lower()
            floor_strike = _parse_optional_float(
                m.get("floor_strike") if m.get("floor_strike") is not None else m.get("strike_floor")
            )
            cap_strike = _parse_optional_float(
                m.get("cap_strike") if m.get("cap_strike") is not None else m.get("strike_cap")
            )
            k_mult_raw = _parse_optional_float(
                m.get("kalshi_multiplier") if m.get("kalshi_multiplier") is not None else ev.get("fee_multiplier")
            )
            kalshi_multiplier = max(0.0, k_mult_raw) if k_mult_raw is not None else 1.0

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
                    "mve_selected_legs": list(mve_legs),
                    "neg_risk": False,
                    "neg_risk_market_id": "",
                    "rules_primary": rules_primary,
                    "rules_secondary": rules_secondary,
                    "resolution_source": resolution_source,
                    "uma_resolution_status": "",
                    "tick_size_cents": tick_size_cents,
                    "is_tapered_deci_cent": is_tapered_deci_cent,
                    "price_ranges": price_ranges,
                    "price_level_structure": price_level_structure,
                    "strike_type": strike_type,
                    "floor_strike": floor_strike,
                    "cap_strike": cap_strike,
                    "strike_floor": floor_strike,
                    "strike_cap": cap_strike,
                    "kalshi_multiplier": kalshi_multiplier,
                    "close_time": close_time,
                    "close_ts_ms": close_ts_ms,
                    "outcomes": ["YES", "NO"],
                    "token_ids": [],
                    "raw_market": m,
                    "raw_event": ev,
                }
            )

        return normalized

    @staticmethod
    def parse_kalshi_multivariate_events_payload(payload: Any) -> List[Dict[str, Any]]:
        """
        Normalizes Kalshi REST v2 `/events/multivariate` (or `events` / `collections` /
        `multivariate_event_collections`) payloads into canonical dicts with finite bounds
        and sports classification.
        """
        if payload is None:
            return []

        items: List[Dict[str, Any]] = []
        if isinstance(payload, (list, tuple)):
            items = [x for x in payload if isinstance(x, dict)]
        elif isinstance(payload, dict):
            for key in ("multivariate_event_collections", "collections", "events", "data"):
                raw_seq = payload.get(key)
                if isinstance(raw_seq, list):
                    items = [x for x in raw_seq if isinstance(x, dict)]
                    break
            if not items and any(
                k in payload for k in ("collection_ticker", "mve_collection_ticker", "event_ticker", "associated_events")
            ):
                items = [payload]

        out: List[Dict[str, Any]] = []
        seen_keys: set[str] = set()
        for idx, item in enumerate(items):
            collection_ticker = str(
                item.get("collection_ticker")
                or item.get("mve_collection_ticker")
                or item.get("ticker")
                or ""
            ).strip().upper()
            event_ticker = str(item.get("event_ticker") or "").strip().upper()
            series_ticker = str(
                item.get("series_ticker")
                or (collection_ticker.split("-", 1)[0] if "-" in collection_ticker else "")
                or (event_ticker.split("-", 1)[0] if "-" in event_ticker else "")
            ).strip().upper()
            title = str(item.get("title") or item.get("description") or collection_ticker or event_ticker).strip()
            raw_cat = str(item.get("category") or "").strip()
            category = _infer_kalshi_category(raw_cat, series_ticker, collection_ticker or event_ticker, title)
            ev_status = str(item.get("status") or "open").strip().lower()

            dedup_key = f"{collection_ticker}|{event_ticker}|{idx if not (collection_ticker or event_ticker) else ''}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            raw_markets = item.get("markets") if isinstance(item.get("markets"), list) else []
            norm_markets = (
                MarketAutoDiscoveryScanner.parse_kalshi_markets_payload({"markets": raw_markets}, {"events": [item]})
                if raw_markets
                else []
            )

            raw_legs: List[Any] = []
            for lk in ("legs", "mve_selected_legs", "associated_events", "selected_legs"):
                cand = item.get(lk)
                if isinstance(cand, list) and cand:
                    raw_legs = cand
                    break
            if not raw_legs and norm_markets:
                for nm in norm_markets:
                    m_legs = nm.get("mve_selected_legs")
                    if isinstance(m_legs, list) and m_legs:
                        raw_legs = m_legs
                        break

            clean_legs: List[Dict[str, Any]] = []
            for leg in raw_legs:
                if not isinstance(leg, dict):
                    continue
                l_mkt = str(leg.get("market_ticker") or leg.get("ticker") or "").strip().upper()
                l_ev = str(leg.get("event_ticker") or "").strip().upper()
                l_ser = str(
                    leg.get("series_ticker")
                    or (l_ev.split("-", 1)[0] if "-" in l_ev else (l_mkt.split("-", 1)[0] if "-" in l_mkt else ""))
                ).strip().upper()
                l_cat = str(leg.get("category") or "").strip().upper()
                l_side = str(leg.get("side") or "yes").strip().lower()
                raw_prob = _parse_optional_float(leg.get("yes_prob"))
                if raw_prob is None:
                    raw_prob = _parse_optional_float(leg.get("prob"))
                if raw_prob is None:
                    raw_prob = _parse_optional_float(leg.get("yes_settlement_value_dollars"))
                if raw_prob is None:
                    ya_c = _pick_kalshi_price(leg, "yes_ask_dollars", "yes_ask")
                    yb_c = _pick_kalshi_price(leg, "yes_bid_dollars", "yes_bid")
                    if ya_c is not None and yb_c is not None:
                        raw_prob = 0.5 * (ya_c + yb_c) / 100.0
                    elif ya_c is not None:
                        raw_prob = ya_c / 100.0
                if raw_prob is not None:
                    if raw_prob > 1.0:
                        raw_prob = raw_prob / 100.0
                    raw_prob = round(max(0.01, min(0.99, raw_prob)), 6)
                clean_legs.append(
                    {
                        "market_ticker": l_mkt,
                        "event_ticker": l_ev,
                        "series_ticker": l_ser,
                        "category": l_cat,
                        "side": l_side if l_side in ("yes", "no") else "yes",
                        "yes_prob": raw_prob,
                    }
                )

            explicit_sports = item.get("is_sports")
            is_sports = (
                bool(explicit_sports)
                if isinstance(explicit_sports, bool)
                else is_sports_mve_market(
                    category=category,
                    series_ticker=series_ticker,
                    collection_ticker=collection_ticker,
                    event_ticker=event_ticker,
                    title=title,
                    legs=clean_legs,
                )
            )
            out.append(
                {
                    "collection_ticker": collection_ticker,
                    "event_ticker": event_ticker,
                    "series_ticker": series_ticker,
                    "title": title,
                    "category": category,
                    "status": ev_status,
                    "is_sports": is_sports,
                    "legs": clean_legs,
                    "markets": norm_markets,
                }
            )
        return out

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
            tick_size_cents=_finite(nm.get("tick_size_cents"), 1.0),
            strike_type=str(nm.get("strike_type") or ""),
            strike_floor=_parse_optional_float(
                nm.get("strike_floor") if nm.get("strike_floor") is not None else nm.get("floor_strike")
            ),
            strike_cap=_parse_optional_float(
                nm.get("strike_cap") if nm.get("strike_cap") is not None else nm.get("cap_strike")
            ),
            series_ticker=str(nm.get("series_ticker") or ""),
            close_ts_ms=(
                int(nm["close_ts_ms"])
                if isinstance(nm.get("close_ts_ms"), int) and not isinstance(nm.get("close_ts_ms"), bool)
                else _parse_ts_ms(nm.get("close_time"))
            ),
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
            *,
            resolve_dns: bool,
        ) -> Any:
            try:
                clean_url = validate_outbound_https_url(url, resolve_dns=resolve_dns)
                resp = await active_client.get(clean_url, params=params)
                resp.raise_for_status()
                if len(resp.content) > 4_194_304:
                    raise ValueError(f"{label} response exceeded 4 MiB safety limit")
                return resp.json()
            except (httpx.HTTPError, ValueError, TypeError, PermissionError, OSError) as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
                return None

        async def _fetch_all(
            active_client: httpx.AsyncClient, *, resolve_dns: bool
        ) -> Tuple[Any, Any, Any, Any, Any]:
            return await asyncio.gather(
                _get_json(
                    active_client,
                    "kalshi_events",
                    KALSHI_REST_V2_EVENTS_URL,
                    {"status": "open", "limit": page_limit},
                    resolve_dns=resolve_dns,
                ),
                _get_json(
                    active_client,
                    "kalshi_markets",
                    KALSHI_REST_V2_MARKETS_URL,
                    {"status": "open", "limit": page_limit},
                    resolve_dns=resolve_dns,
                ),
                _get_json(
                    active_client,
                    "kalshi_multivariate_events",
                    KALSHI_REST_V2_MULTIVARIATE_EVENTS_URL,
                    {"limit": page_limit},
                    resolve_dns=resolve_dns,
                ),
                _get_json(
                    active_client,
                    "poly_events",
                    POLY_GAMMA_EVENTS_URL,
                    {"active": "true", "closed": "false", "limit": page_limit},
                    resolve_dns=resolve_dns,
                ),
                _get_json(
                    active_client,
                    "poly_markets",
                    POLY_GAMMA_MARKETS_URL,
                    {"active": "true", "closed": "false", "limit": page_limit},
                    resolve_dns=resolve_dns,
                ),
            )

        if client is not None:
            k_events_raw, k_markets_raw, k_mve_raw, p_events_raw, p_markets_raw = await _fetch_all(
                client, resolve_dns=False
            )
        else:
            async with httpx.AsyncClient(
                timeout=10.0,
                follow_redirects=False,
                verify=build_hardened_ssl_context(),
                headers={"User-Agent": "MFAMS-Edge-Finder/2.0", "Accept": "application/json"},
            ) as owned_client:
                k_events_raw, k_markets_raw, k_mve_raw, p_events_raw, p_markets_raw = await _fetch_all(
                    owned_client, resolve_dns=True
                )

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

        try:
            self.last_multivariate_events = (
                self.parse_kalshi_multivariate_events_payload(k_mve_raw)
                if k_mve_raw is not None
                else []
            )
        except Exception as exc:
            errors.append(f"parse_multivariate_events: {type(exc).__name__}: {exc}")
            self.last_multivariate_events = []

        try:
            self.last_al08_opportunities = self.scan_al08_opportunities(
                kalshi_markets_payload=k_markets_raw,
                kalshi_events_payload=k_events_raw,
                multivariate_events_payload=k_mve_raw,
                bankroll_usd=safe_bankroll,
                michigan_resident=True,
            )
        except Exception as exc:
            errors.append(f"scan_al08_opportunities: {type(exc).__name__}: {exc}")
            self.last_al08_opportunities = {}

        snapshot = _build_snapshot_dict(
            source="live_rest",
            bankroll_usd=safe_bankroll,
            opportunities=opportunities,
            cross_venue_pairs=self.last_cross_venue_pairs,
            errors=errors,
        )
        snapshot["multivariate_events"] = _to_json_safe(self.last_multivariate_events)
        snapshot["al08_opportunities"] = _to_json_safe(self.last_al08_opportunities)
        return snapshot

    def scan_al08_opportunities(
        self,
        kalshi_markets_payload: Any,
        kalshi_events_payload: Any = None,
        multivariate_events_payload: Any = None,
        bankroll_usd: float = 1_500.0,
        *,
        michigan_resident: bool = True,
    ) -> Dict[str, Any]:
        """
        Deterministic AL-08 scanner over Kalshi markets, events, and `/events/multivariate`:
          - `S-NEW-1`: Mutually-exclusive NO-basket collateral return (`sum(yes_probs) < 1.0`)
          - `S-NEW-2`: `tapered_deci_cent` (`tick_size_cents <= 0.1`) & extreme tail spreads
          - `S-NEW-3`: Non-sports MVE Fréchet + Student-t5 RFQ opportunities (`3.0s` confirm gate)
                       with hard Michigan sports geofence
          - `S-NEW-6`: Cross-event (and same-event) Range vs. Above-K 3-leg exact parity with
                       canonical underlying + settlement horizon matching and centicent taker fees
        """
        safe_bankroll = _sanitize_bankroll(bankroll_usd, default=1_500.0)
        safe_mi = bool(michigan_resident)

        kalshi_norm = (
            self.parse_kalshi_markets_payload(kalshi_markets_payload, kalshi_events_payload)
            if (kalshi_markets_payload is not None or kalshi_events_payload is not None)
            else []
        )
        mve_events = (
            self.parse_kalshi_multivariate_events_payload(multivariate_events_payload)
            if multivariate_events_payload is not None
            else []
        )

        # Index Kalshi normalized markets by ticker for MVE leg probability lookups
        by_ticker: Dict[str, Dict[str, Any]] = {
            str(m["ticker"]).upper(): m for m in kalshi_norm if m.get("ticker")
        }
        # Also include any nested markets carried inside multivariate_events_payload
        for mev in mve_events:
            for nm in mev.get("markets") or []:
                t_up = str(nm.get("ticker") or "").upper()
                if t_up and t_up not in by_ticker:
                    by_ticker[t_up] = nm
                    kalshi_norm.append(nm)

        _active_statuses = frozenset({"", "open", "active", "initialized"})

        def _is_active_market(mkt: Dict[str, Any]) -> bool:
            st = str(mkt.get("status") or "open").strip().lower()
            if st not in _active_statuses:
                return False
            raw_m = mkt.get("raw_market")
            if isinstance(raw_m, dict):
                if raw_m.get("finalized") is True or raw_m.get("settled") is True:
                    return False
                res_val = str(raw_m.get("result") or "").strip().lower()
                if res_val in ("yes", "no", "void", "scalar"):
                    return False
            return True

        active_kalshi_norm = [m for m in kalshi_norm if _is_active_market(m)]
        inactive_events = {
            str(m.get("event_ticker") or "").strip().upper()
            for m in kalshi_norm
            if not _is_active_market(m) and str(m.get("event_ticker") or "").strip()
        }

        # ── 1. S-NEW-1: Mutually-Exclusive NO-Basket Collateral Return ──────────
        s_new_1_baskets: List[Dict[str, Any]] = []
        by_event: Dict[str, List[Dict[str, Any]]] = {}
        for m in active_kalshi_norm:
            ev_t = str(m.get("event_ticker") or "").strip().upper()
            if not ev_t or ev_t in inactive_events or not bool(m.get("mutually_exclusive_slate")):
                continue
            by_event.setdefault(ev_t, []).append(m)

        for ev_t, legs in sorted(by_event.items()):
            if len(legs) < 2:
                continue
            yes_probs: List[float] = []
            leg_alloc: List[Dict[str, Any]] = []
            for lg in legs:
                ya = _finite(lg.get("yes_ask_cents"), 100.0)
                mid = _finite(lg.get("mid_cents"), 50.0)
                raw_p = (ya / 100.0) if (0.0 < ya < 100.0) else (mid / 100.0)
                yp = round(max(0.001, min(0.999, raw_p)), 6)
                yes_probs.append(yp)
                no_limit = round(max(0.1, min(99.9, (1.0 - yp) * 100.0)), 2)
                leg_alloc.append(
                    {
                        "ticker": lg["ticker"],
                        "side": "NO",
                        "yes_prob": yp,
                        "no_limit_cents": no_limit,
                    }
                )
            if sum(yes_probs) >= 1.0 - 1e-9:
                continue
            ev_res = KalshiNetNewStrategiesEngine.evaluate_s_new_1_collateral_return(
                yes_probs=yes_probs,
                bankroll_usd=max(50.0, safe_bankroll),
            )
            s_new_1_baskets.append(
                {
                    "event_ticker": ev_t,
                    "title": str(legs[0].get("title") or ev_t),
                    "category": str(legs[0].get("category") or "OTHER"),
                    "leg_count": len(legs),
                    "leg_tickers": [lg["ticker"] for lg in legs],
                    "yes_probs": yes_probs,
                    "gross_outlay": ev_res["gross_no_outlay_usd"],
                    "net_locked": ev_res["net_locked_usd"],
                    "collateral_returned": ev_res["collateral_returned_usd"],
                    "velocity_multiplier": ev_res["velocity_multiplier_x"],
                    "redeploy_wedge_usd": ev_res["redeploy_wedge_usd"],
                    "redeploy_wedge_pct_of_locked": ev_res["redeploy_wedge_pct_of_locked"],
                    "recommended_sets": ev_res["recommended_sets"],
                    "recommended_max_gross_outlay_usd": ev_res["recommended_max_gross_outlay_usd"],
                    "leg_allocation": leg_alloc,
                    "action": "STAGE_BASKET",
                }
            )

        # ── 2. S-NEW-2: Subpenny Tapered Deci-Cent & Extreme Tails ──────────────
        s_new_2_subpenny_tails: List[Dict[str, Any]] = []
        for m in active_kalshi_norm:
            tick_c = _finite(m.get("tick_size_cents"), 1.0)
            is_tapered = bool(m.get("is_tapered_deci_cent")) or tick_c <= 0.1 + 1e-9
            yb = _finite(m.get("yes_bid_cents"), 0.0)
            ya = _finite(m.get("yes_ask_cents"), 100.0)
            is_tail = (0.0 < ya <= 5.0 + 1e-9) or (95.0 - 1e-9 <= yb < 100.0)
            if not (is_tapered or is_tail):
                continue
            if ya <= yb:
                continue
            bid_c = max(0.1, min(99.8, yb))
            ask_c = max(bid_c + (0.1 if is_tapered else 1.0), min(99.9, ya))
            if ask_c <= bid_c or ask_c > 99.9:
                continue
            eval_s2 = KalshiNetNewStrategiesEngine.evaluate_s_new_2_subpenny_tails(
                bid_cents=bid_c,
                ask_cents=ask_c,
                contracts=100,
                designated_maker_series=True,
            )
            net_maker_edge_c = round(float(eval_s2["net_spread_per_contract_usd"]) * 100.0, 4)
            fee_cents_per_ct = round(float(eval_s2["round_trip_maker_fee_usd"]), 4)
            mid_p = max(0.0001, min(0.9999, 0.5 * (bid_c + ask_c) / 100.0))
            taker_fee_cents_per_ct = round(
                KalshiExactFeeCalculator.fee_usd(mid_p, 100, coeff=0.07), 4
            )
            s_new_2_subpenny_tails.append(
                {
                    "market_id": m["market_id"],
                    "ticker": m["ticker"],
                    "event_ticker": m.get("event_ticker", ""),
                    "title": m.get("title", ""),
                    "category": m.get("category", "OTHER"),
                    "yes_bid_cents": round(yb, 4),
                    "yes_ask_cents": round(ya, 4),
                    "spread_cents": round(max(0.0, ya - yb), 4),
                    "tick_size_cents": round(tick_c, 4),
                    "is_tapered_deci_cent": bool(is_tapered),
                    "net_maker_edge_cents": net_maker_edge_c,
                    "fee_cents_per_contract": fee_cents_per_ct,
                    "taker_fee_cents_per_contract": taker_fee_cents_per_ct,
                    "max_tolerable_jump_prob_pct": eval_s2["max_tolerable_jump_prob_pct"],
                    "return_on_bid_pct": eval_s2["return_on_bid_pct"],
                    "action": (
                        "QUOTE_SUBPENNY"
                        if (is_tapered and net_maker_edge_c > 0.0)
                        else ("QUOTE_TAIL" if net_maker_edge_c > 0.0 else "SKIP")
                    ),
                }
            )

        # ── 3. S-NEW-3: Non-Sports MVE Fréchet + Student-t5 RFQ Scanner ─────────
        s_new_3_mve_rfqs: List[Dict[str, Any]] = []
        seen_mve_keys: set[str] = set()

        def _resolve_leg_probs(legs_seq: Sequence[Dict[str, Any]]) -> List[float]:
            probs: List[float] = []
            for leg in legs_seq:
                if not isinstance(leg, dict):
                    continue
                lp = _parse_optional_float(leg.get("yes_prob"))
                if lp is None:
                    lp = _parse_optional_float(leg.get("prob"))
                if lp is None:
                    lp = _parse_optional_float(leg.get("yes_settlement_value_dollars"))
                if lp is None:
                    lt = str(leg.get("market_ticker") or leg.get("ticker") or "").strip().upper()
                    if lt and lt in by_ticker:
                        lp = _finite(by_ticker[lt].get("mid_cents"), 50.0) / 100.0
                if lp is None:
                    lp = 0.50
                elif lp > 1.0:
                    lp = lp / 100.0
                if str(leg.get("side") or "yes").strip().lower() == "no":
                    lp = 1.0 - lp
                probs.append(round(max(0.01, min(0.99, lp)), 6))
            return probs

        def _append_mve_candidate(
            *,
            key_id: str,
            collection_ticker: str,
            event_ticker: str,
            series_ticker: str,
            title: str,
            category: str,
            is_sports: bool,
            legs_seq: Sequence[Dict[str, Any]],
            yes_bid_c: float,
            yes_ask_c: float,
        ) -> None:
            if key_id in seen_mve_keys:
                return
            seen_mve_keys.add(key_id)

            if is_sports and safe_mi:
                s_new_3_mve_rfqs.append(
                    {
                        "market_id": key_id,
                        "collection_ticker": collection_ticker,
                        "event_ticker": event_ticker,
                        "title": title,
                        "category": category,
                        "is_sports": True,
                        "michigan_executable": False,
                        "leg_count": len(legs_seq),
                        "status": "MI_BLOCKED_SPORTS_MVE",
                        "action": "SKIP",
                        "rfq_confirm_delay_sec": 3.0,
                        "net_combo_maker_edge_cents": 0.0,
                        "net_taker_edge_cents": 0.0,
                    }
                )
                return

            leg_probs = _resolve_leg_probs(legs_seq)
            if not (2 <= len(leg_probs) <= 6):
                return
            frechet_lo = max(0.0, sum(leg_probs) - float(len(leg_probs) - 1))
            frechet_hi = min(leg_probs)
            ask_c = max(0.1, min(99.0, yes_ask_c if 0.0 < yes_ask_c < 100.0 else 50.0))
            bid_c = max(0.1, min(ask_c, yes_bid_c if 0.0 < yes_bid_c < 100.0 else max(0.1, ask_c - 2.0)))
            rho = 0.60

            if len(leg_probs) == 2:
                mve_eval = KalshiNetNewStrategiesEngine.evaluate_s_new_3_nonsports_mve_rfq(
                    p1=leg_probs[0],
                    p2=leg_probs[1],
                    rho=rho,
                    mve_yes_ask_cents=ask_c,
                    contracts=100,
                )
                t5_prob = float(mve_eval["student_t5_copula_prob"])
                super_rep_arb_usd = float(mve_eval["min_locked_arb_per_ct_usd"])
            else:
                t5_prob = exact_equicorrelated_student_t5_copula_prob(leg_probs, rho)
                mve_fee_ct = KalshiExactFeeCalculator.fee_usd(ask_c / 100.0, 100, coeff=0.07) / 100.0
                super_rep_arb_usd = 1.0 - (
                    (ask_c / 100.0) + sum(1.0 - p for p in leg_probs) + mve_fee_ct
                )

            p_ask = max(0.0001, min(0.9999, ask_c / 100.0))
            p_bid = max(0.0001, min(0.9999, bid_c / 100.0))
            combo_maker_fee_ct = KalshiExactFeeCalculator.fee_usd(p_bid, 100, coeff=0.035) / 100.0
            taker_fee_ct = KalshiExactFeeCalculator.fee_usd(p_ask, 100, coeff=0.07) / 100.0

            net_combo_maker_edge_c = round((t5_prob - p_bid - combo_maker_fee_ct) * 100.0, 4)
            net_taker_edge_c = round((t5_prob - p_ask - taker_fee_ct) * 100.0, 4)
            best_edge_c = max(net_combo_maker_edge_c, net_taker_edge_c)

            s_new_3_mve_rfqs.append(
                {
                    "market_id": key_id,
                    "collection_ticker": collection_ticker,
                    "event_ticker": event_ticker,
                    "title": title,
                    "category": category,
                    "is_sports": bool(is_sports),
                    "michigan_executable": not (bool(is_sports) and safe_mi),
                    "leg_count": len(leg_probs),
                    "leg_probs": leg_probs,
                    "frechet_bounds": [round(frechet_lo, 4), round(frechet_hi, 4)],
                    "student_t5_prob": round(t5_prob, 6),
                    "yes_bid_cents": round(bid_c, 4),
                    "yes_ask_cents": round(ask_c, 4),
                    "combo_maker_fee_cents": round(combo_maker_fee_ct * 100.0, 4),
                    "taker_fee_cents": round(taker_fee_ct * 100.0, 4),
                    "net_combo_maker_edge_cents": net_combo_maker_edge_c,
                    "net_taker_edge_cents": net_taker_edge_c,
                    "super_replication_arb_cents": round(super_rep_arb_usd * 100.0, 4),
                    "rfq_confirm_delay_sec": 3.0,
                    "status": "ELIGIBLE_NONSPORTS_MVE",
                    "action": "STAGE_RFQ_3S_CONFIRM" if best_edge_c > 0.0 else "MONITOR",
                }
            )

        for mev in mve_events:
            if str(mev.get("status") or "open").strip().lower() not in _active_statuses:
                continue
            legs_seq = mev.get("legs") or []
            col_tkr = str(mev.get("collection_ticker") or "").upper()
            ev_tkr = str(mev.get("event_ticker") or "").upper()
            mkts = mev.get("markets") or []
            if len(legs_seq) < 2 and not col_tkr and not any(m.get("mve_collection_ticker") for m in mkts):
                continue
            active_mkts = [m for m in mkts if _is_active_market(m)]
            if mkts and not active_mkts:
                continue
            ref_m = active_mkts[0] if active_mkts else by_ticker.get(ev_tkr, {})
            if ref_m and not _is_active_market(ref_m):
                continue
            key_id = str(ref_m.get("ticker") or col_tkr or ev_tkr)
            if not key_id:
                continue
            _append_mve_candidate(
                key_id=key_id,
                collection_ticker=col_tkr,
                event_ticker=ev_tkr or str(ref_m.get("event_ticker") or ""),
                series_ticker=str(mev.get("series_ticker") or ref_m.get("series_ticker") or ""),
                title=str(mev.get("title") or ref_m.get("title") or key_id),
                category=str(mev.get("category") or ref_m.get("category") or "OTHER"),
                is_sports=bool(mev.get("is_sports")),
                legs_seq=legs_seq,
                yes_bid_c=_finite(ref_m.get("yes_bid_cents"), 20.0),
                yes_ask_c=_finite(ref_m.get("yes_ask_cents"), 25.0),
            )

        for m in active_kalshi_norm:
            col_tkr = str(m.get("mve_collection_ticker") or "").strip().upper()
            mve_legs = m.get("mve_selected_legs") or []
            if not col_tkr and len(mve_legs) < 2:
                continue
            is_sp = is_sports_mve_market(
                category=str(m.get("category") or ""),
                series_ticker=str(m.get("series_ticker") or ""),
                collection_ticker=col_tkr,
                event_ticker=str(m.get("event_ticker") or ""),
                title=str(m.get("title") or ""),
                legs=mve_legs,
            )
            _append_mve_candidate(
                key_id=str(m["ticker"]),
                collection_ticker=col_tkr,
                event_ticker=str(m.get("event_ticker") or ""),
                series_ticker=str(m.get("series_ticker") or ""),
                title=str(m.get("title") or ""),
                category=str(m.get("category") or "OTHER"),
                is_sports=is_sp,
                legs_seq=mve_legs,
                yes_bid_c=_finite(m.get("yes_bid_cents"), 20.0),
                yes_ask_c=_finite(m.get("yes_ask_cents"), 25.0),
            )

        # ── 4. S-NEW-6: Cross-Event Range vs Above-K 3-Leg Parity ───────────────
        s_new_6_range_parity: List[Dict[str, Any]] = []
        by_underlying: Dict[str, List[Dict[str, Any]]] = {}
        for m in active_kalshi_norm:
            st_type = str(m.get("strike_type") or "").strip().lower()
            if st_type not in ("between", "greater"):
                continue
            fl = _parse_optional_float(m.get("floor_strike"))
            if fl is None:
                continue
            u_key = canonical_underlying_key(
                str(m.get("series_ticker") or ""),
                str(m.get("event_ticker") or ""),
                str(m.get("title") or ""),
            )
            if not u_key:
                continue
            by_underlying.setdefault(u_key, []).append(m)

        seen_triples: set[Tuple[str, str, str, str]] = set()
        for u_key, group in sorted(by_underlying.items()):
            between_list = [
                m
                for m in group
                if str(m.get("strike_type") or "").lower() == "between"
                and _parse_optional_float(m.get("floor_strike")) is not None
                and _parse_optional_float(m.get("cap_strike")) is not None
                and float(m["floor_strike"]) < float(m["cap_strike"])
            ]
            greater_list = [
                m
                for m in group
                if str(m.get("strike_type") or "").lower() == "greater"
                and _parse_optional_float(m.get("floor_strike")) is not None
            ]
            for rng in between_list:
                k1 = float(rng["floor_strike"])
                k2 = float(rng["cap_strike"])
                rng_ts = rng.get("close_ts_ms")
                rng_tok = extract_settlement_horizon_token(
                    str(rng.get("event_ticker") or ""), str(rng.get("close_time") or "")
                )

                k1_matches = [
                    g
                    for g in greater_list
                    if g["ticker"] != rng["ticker"]
                    and abs(float(g["floor_strike"]) - k1) <= 1e-6
                    and horizons_match(
                        rng_ts,
                        rng_tok,
                        g.get("close_ts_ms"),
                        extract_settlement_horizon_token(
                            str(g.get("event_ticker") or ""), str(g.get("close_time") or "")
                        ),
                    )
                ]
                k2_matches = [
                    g
                    for g in greater_list
                    if g["ticker"] != rng["ticker"]
                    and abs(float(g["floor_strike"]) - k2) <= 1e-6
                    and horizons_match(
                        rng_ts,
                        rng_tok,
                        g.get("close_ts_ms"),
                        extract_settlement_horizon_token(
                            str(g.get("event_ticker") or ""), str(g.get("close_time") or "")
                        ),
                    )
                ]
                for g1 in k1_matches:
                    for g2 in k2_matches:
                        if g1["ticker"] == g2["ticker"]:
                            continue
                        # Ensure g1 and g2 also agree on horizon when comparing directly
                        if not horizons_match(
                            g1.get("close_ts_ms"),
                            extract_settlement_horizon_token(
                                str(g1.get("event_ticker") or ""), str(g1.get("close_time") or "")
                            ),
                            g2.get("close_ts_ms"),
                            extract_settlement_horizon_token(
                                str(g2.get("event_ticker") or ""), str(g2.get("close_time") or "")
                            ),
                        ):
                            continue

                        yb_r = _finite(rng.get("yes_bid_cents"), 0.0)
                        ya_r = _finite(rng.get("yes_ask_cents"), 100.0)
                        yb_1 = _finite(g1.get("yes_bid_cents"), 0.0)
                        ya_1 = _finite(g1.get("yes_ask_cents"), 100.0)
                        yb_2 = _finite(g2.get("yes_bid_cents"), 0.0)
                        ya_2 = _finite(g2.get("yes_ask_cents"), 100.0)

                        m_r = max(0.0, _finite(rng.get("kalshi_multiplier"), 1.0))
                        m_1 = max(0.0, _finite(g1.get("kalshi_multiplier"), 1.0))
                        m_2 = max(0.0, _finite(g2.get("kalshi_multiplier"), 1.0))

                        # Arb A: Buy YES Range[K1,K2] + Buy YES (>K2) + Buy NO (>K1)
                        no_ask_1 = round(100.0 - yb_1, 4)
                        if 0.0 < ya_r < 100.0 and 0.0 < ya_2 < 100.0 and 0.0 < no_ask_1 < 100.0:
                            fees_a_c = round(
                                KalshiExactFeeCalculator.fee_usd(
                                    max(0.0001, min(0.9999, ya_r / 100.0)), 100, coeff=0.07, series_multiplier=m_r
                                )
                                + KalshiExactFeeCalculator.fee_usd(
                                    max(0.0001, min(0.9999, ya_2 / 100.0)), 100, coeff=0.07, series_multiplier=m_2
                                )
                                + KalshiExactFeeCalculator.fee_usd(
                                    max(0.0001, min(0.9999, no_ask_1 / 100.0)), 100, coeff=0.07, series_multiplier=m_1
                                ),
                                4,
                            )
                            cost_a_c = ya_r + ya_2 + no_ask_1 + fees_a_c
                            edge_a_c = round(100.0 - cost_a_c, 4)
                            if edge_a_c >= 0.5:
                                t_key = (rng["ticker"], g1["ticker"], g2["ticker"], "ARB_A_LOWER_BOUND")
                                if t_key not in seen_triples:
                                    seen_triples.add(t_key)
                                    evs = sorted({
                                        str(rng.get("event_ticker") or ""),
                                        str(g1.get("event_ticker") or ""),
                                        str(g2.get("event_ticker") or ""),
                                    })
                                    s_new_6_range_parity.append(
                                        {
                                            "arb_type": "ARB_A_LOWER_BOUND",
                                            "underlying_key": u_key,
                                            "horizon_key": rng_tok or str(rng_ts or ""),
                                            "cross_event": len([e for e in evs if e]) > 1,
                                            "event_tickers": evs,
                                            "range_ticker": rng["ticker"],
                                            "gt_k1_ticker": g1["ticker"],
                                            "gt_k2_ticker": g2["ticker"],
                                            "k1": k1,
                                            "k2": k2,
                                            "gross_cost_cents": round(ya_r + ya_2 + no_ask_1, 4),
                                            "total_fees_cents": fees_a_c,
                                            "net_edge_cents": edge_a_c,
                                            "legs": [
                                                {
                                                    "ticker": rng["ticker"],
                                                    "event_ticker": rng.get("event_ticker", ""),
                                                    "action": "BUY",
                                                    "side": "YES",
                                                    "limit_price_cents": ya_r,
                                                },
                                                {
                                                    "ticker": g2["ticker"],
                                                    "event_ticker": g2.get("event_ticker", ""),
                                                    "action": "BUY",
                                                    "side": "YES",
                                                    "limit_price_cents": ya_2,
                                                },
                                                {
                                                    "ticker": g1["ticker"],
                                                    "event_ticker": g1.get("event_ticker", ""),
                                                    "action": "BUY",
                                                    "side": "NO",
                                                    "limit_price_cents": no_ask_1,
                                                },
                                            ],
                                        }
                                    )

                        # Arb B: Buy NO Range[K1,K2] + Buy NO (>K2) + Buy YES (>K1)
                        no_ask_r = round(100.0 - yb_r, 4)
                        no_ask_2 = round(100.0 - yb_2, 4)
                        if 0.0 < no_ask_r < 100.0 and 0.0 < no_ask_2 < 100.0 and 0.0 < ya_1 < 100.0:
                            fees_b_c = round(
                                KalshiExactFeeCalculator.fee_usd(
                                    max(0.0001, min(0.9999, no_ask_r / 100.0)), 100, coeff=0.07, series_multiplier=m_r
                                )
                                + KalshiExactFeeCalculator.fee_usd(
                                    max(0.0001, min(0.9999, no_ask_2 / 100.0)), 100, coeff=0.07, series_multiplier=m_2
                                )
                                + KalshiExactFeeCalculator.fee_usd(
                                    max(0.0001, min(0.9999, ya_1 / 100.0)), 100, coeff=0.07, series_multiplier=m_1
                                ),
                                4,
                            )
                            edge_b_c = round((yb_r + yb_2) - ya_1 - fees_b_c, 4)
                            if edge_b_c >= 0.5:
                                t_key = (rng["ticker"], g1["ticker"], g2["ticker"], "ARB_B_REVERSE_PARITY")
                                if t_key not in seen_triples:
                                    seen_triples.add(t_key)
                                    evs = sorted({
                                        str(rng.get("event_ticker") or ""),
                                        str(g1.get("event_ticker") or ""),
                                        str(g2.get("event_ticker") or ""),
                                    })
                                    s_new_6_range_parity.append(
                                        {
                                            "arb_type": "ARB_B_REVERSE_PARITY",
                                            "underlying_key": u_key,
                                            "horizon_key": rng_tok or str(rng_ts or ""),
                                            "cross_event": len([e for e in evs if e]) > 1,
                                            "event_tickers": evs,
                                            "range_ticker": rng["ticker"],
                                            "gt_k1_ticker": g1["ticker"],
                                            "gt_k2_ticker": g2["ticker"],
                                            "k1": k1,
                                            "k2": k2,
                                            "gross_cost_cents": round(no_ask_r + no_ask_2 + ya_1, 4),
                                            "total_fees_cents": fees_b_c,
                                            "net_edge_cents": edge_b_c,
                                            "legs": [
                                                {
                                                    "ticker": rng["ticker"],
                                                    "event_ticker": rng.get("event_ticker", ""),
                                                    "action": "BUY",
                                                    "side": "NO",
                                                    "limit_price_cents": no_ask_r,
                                                },
                                                {
                                                    "ticker": g2["ticker"],
                                                    "event_ticker": g2.get("event_ticker", ""),
                                                    "action": "BUY",
                                                    "side": "NO",
                                                    "limit_price_cents": no_ask_2,
                                                },
                                                {
                                                    "ticker": g1["ticker"],
                                                    "event_ticker": g1.get("event_ticker", ""),
                                                    "action": "BUY",
                                                    "side": "YES",
                                                    "limit_price_cents": ya_1,
                                                },
                                            ],
                                        }
                                    )

        return _to_json_safe(
            {
                "bankroll_usd": round(safe_bankroll, 2),
                "michigan_resident": safe_mi,
                "s_new_1_baskets": s_new_1_baskets,
                "s_new_2_subpenny_tails": s_new_2_subpenny_tails,
                "s_new_3_mve_rfqs": s_new_3_mve_rfqs,
                "s_new_6_range_parity": s_new_6_range_parity,
                "summary": {
                    "s_new_1_count": len(s_new_1_baskets),
                    "s_new_2_count": len(s_new_2_subpenny_tails),
                    "s_new_3_count": len(s_new_3_mve_rfqs),
                    "s_new_3_mi_blocked_count": sum(
                        1 for r in s_new_3_mve_rfqs if r.get("status") == "MI_BLOCKED_SPORTS_MVE"
                    ),
                    "s_new_6_count": len(s_new_6_range_parity),
                    "total_al08_signals": (
                        len(s_new_1_baskets)
                        + len(s_new_2_subpenny_tails)
                        + len(s_new_3_mve_rfqs)
                        + len(s_new_6_range_parity)
                    ),
                },
            }
        )


def parse_kalshi_multivariate_events_payload(payload: Any) -> List[Dict[str, Any]]:
    """Module-level alias for `MarketAutoDiscoveryScanner.parse_kalshi_multivariate_events_payload`."""
    return MarketAutoDiscoveryScanner.parse_kalshi_multivariate_events_payload(payload)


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
