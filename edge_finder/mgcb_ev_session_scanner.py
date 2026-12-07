# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // FT-01 MICHIGAN MGCB 12-BOOK +EV SCANNER   ·░▒▓ ║
# ║ ──── Stage 0 Promo Hedge · OBBBA §70114 +EV · RAB 2022-22 SQLite    ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
FT-01: Michigan MGCB 12-Book Promo Hedge & Live `+EV` Steam Scanner + IRS Session Logger.

Enforces all 2026 Michigan legal, tax, and execution invariants:
  1. **12 Active MGCB Sportsbooks Only**: DraftKings, FanDuel, bet365, Fanatics,
     Four Winds, Caesars, BetMGM, theScore Bet, Hard Rock, BetRivers, FireKeepers,
     and Eagle.
  2. **Hard Michigan Sports Injunction Guardrail (*KalshiEX LLC v. Schuler*, 6th Cir.)**:
     Pinnacle and read-only Kalshi / Polymarket L2 feeds are used strictly as
     de-vigged fair-probability oracles. Placing any sports order on Kalshi or
     Polymarket inside Michigan (`michigan_resident=True`) is hard-rejected (`0` orders).
  3. **Stage 0 Welcome-Bonus Hedge Solver**: Computes exact cross-book SNR bonus-bet
     hedge stakes across two distinct MGCB books targeting `>= 72%` locked cash
     conversion.
  4. **Stage 1 Single-Sided `+EV` Steam Filter**: Applies `2026 OBBBA §70114` (`90%`
     gambling-loss deduction cap) after-tax EV hurdle (`pre_tax_edge >= +4.8%` and
     positive post-tax EV), quarter-Kelly sizing rounded to stealth `$10`/`$25`
     increments, and rejects negative-EV plays and two-sided cash arbitrage traps.
  5. **Michigan RAB 2022-22 SQLite Session Logger & `32%` Tax Escrow**: Persists
     per-operator login/logout timestamps, start/end wallet balances, net session PnL,
     and `32%` quarterly tax escrow (`1040-ES` + `MI-1040ES`) in SQLite.

NOTE: Do NOT re-export symbols in `edge_finder/__init__.py` (`len(__all__) == 227`
is a CI-pinned invariant). Import directly from `edge_finder.mgcb_ev_session_scanner`.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.parse
import urllib.request

from .fast_track_wealth import (
    MICHIGAN_MGCB_BOOKS_2026,
    Obbba2026MichiganSportsBootstrapEngine,
    _require_finite_float,
)
from .security_guard import harden_sqlite_permissions, open_hardened_https, redact_secrets


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS & CANONICAL MICHIGAN MGCB BOOK REGISTRY
# ═══════════════════════════════════════════════════════════════════════════

MGCB_CANONICAL_BOOKS: Tuple[str, ...] = (
    "DraftKings",
    "FanDuel",
    "bet365",
    "Fanatics",
    "Four Winds",
    "Caesars",
    "BetMGM",
    "theScore Bet",
    "Hard Rock",
    "BetRivers",
    "FireKeepers",
    "Eagle",
)

# Maps lowercase aliases & the-odds-api.com bookmaker keys -> canonical MGCB name.
_MGCB_ALIAS_MAP: Dict[str, str] = {
    "draftkings": "DraftKings",
    "dk": "DraftKings",
    "fanduel": "FanDuel",
    "fd": "FanDuel",
    "bet365": "bet365",
    "bet365_us": "bet365",
    "fanatics": "Fanatics",
    "fanatics sportsbook": "Fanatics",
    "fourwinds": "Four Winds",
    "four winds": "Four Winds",
    "four_winds": "Four Winds",
    "caesars": "Caesars",
    "williamhill_us": "Caesars",
    "caesars sportsbook": "Caesars",
    "betmgm": "BetMGM",
    "mgm": "BetMGM",
    "thescore bet": "theScore Bet",
    "thescorebet": "theScore Bet",
    "thescore_bet": "theScore Bet",
    "espnbet": "theScore Bet",
    "espn bet": "theScore Bet",
    "hard rock": "Hard Rock",
    "hard rock bet": "Hard Rock",
    "hardrock": "Hard Rock",
    "hardrockbet": "Hard Rock",
    "betrivers": "BetRivers",
    "bet rivers": "BetRivers",
    "firekeepers": "FireKeepers",
    "firekeepersicasino": "FireKeepers",
    "eagle": "Eagle",
    "eagle casino": "Eagle",
    "eagle casino & sports": "Eagle",
    "eaglecasino": "Eagle",
}

# Read-only probability oracle venues: NEVER allowed as MI sports execution venues.
_READ_ONLY_ORACLE_VENUES: Dict[str, str] = {
    "pinnacle": "Pinnacle",
    "kalshi": "Kalshi",
    "kalshi_l2": "Kalshi",
    "polymarket": "Polymarket",
    "polymarket_l2": "Polymarket",
    "poly_global": "Polymarket",
    "poly_us": "Polymarket",
    "qcx": "Polymarket",
}

_PROHIBITED_MI_SPORTS_VENUES: Tuple[str, ...] = (
    "kalshi",
    "kalshi_l2",
    "polymarket",
    "polymarket_l2",
    "poly_global",
    "poly_us",
    "qcx",
    "robinhood",
    "coinbase",
)

DEFAULT_MIN_PROMO_CONVERSION_RATE: float = 0.72
DEFAULT_OBBBA_MIN_PRETAX_EDGE: float = 0.048
DEFAULT_QUARTER_KELLY_FRACTION: float = 0.25
DEFAULT_TAX_ESCROW_RATE: float = 0.32
DEFAULT_MI_TAX_RATE: float = 0.0425


def normalize_mgcb_book(name: str) -> Optional[str]:
    """Normalizes a sportsbook name or `the-odds-api.com` key to one of the 12 MGCB books."""
    if not isinstance(name, str):
        return None
    cleaned = " ".join(name.strip().lower().split())
    if not cleaned:
        return None
    return _MGCB_ALIAS_MAP.get(cleaned)


def is_prohibited_mi_sports_venue(venue: str) -> bool:
    """Returns True if `venue` is enjoined from sports order execution inside Michigan."""
    if not isinstance(venue, str):
        return False
    low = venue.strip().lower()
    if not low:
        return False
    return any(tok in low for tok in _PROHIBITED_MI_SPORTS_VENUES)


def assert_mgcb_execution_venue(venue: str, *, michigan_resident: bool = True) -> str:
    """
    Validates that `venue` is an authorized Michigan MGCB sportsbook.
    Hard-rejects Kalshi/Polymarket under *KalshiEX LLC v. Schuler* (6th Cir.).
    """
    if michigan_resident and is_prohibited_mi_sports_venue(venue):
        raise PermissionError(
            f"MI_SPORTS_INJUNCTION_BLOCK: Sports order placement on {venue!r} is "
            f"strictly prohibited inside Michigan under KalshiEX LLC v. Schuler (0 orders allowed)."
        )
    canonical = normalize_mgcb_book(venue)
    if canonical is None:
        raise ValueError(
            f"Unsupported or non-MGCB sportsbook {venue!r}. "
            f"Allowed MGCB books: {', '.join(MGCB_CANONICAL_BOOKS)}."
        )
    return canonical


# ═══════════════════════════════════════════════════════════════════════════
# ODDS CONVERSION & DE-VIGGING PRIMITIVES
# ═══════════════════════════════════════════════════════════════════════════


def american_to_decimal(american_odds: float) -> float:
    """Converts American odds (e.g. -110, +250) to European decimal odds."""
    odds = _require_finite_float("american_odds", american_odds)
    if -100.0 < odds < 100.0:
        raise ValueError(f"Invalid American odds {odds}: must be <= -100 or >= +100.")
    if odds > 0.0:
        return 1.0 + (odds / 100.0)
    return 1.0 + (100.0 / abs(odds))


def decimal_to_american(decimal_odds: float) -> int:
    """Converts European decimal odds (> 1.0) to nearest integer American odds."""
    dec = _require_finite_float("decimal_odds", decimal_odds, min_val=1.0001)
    if dec >= 2.0:
        return int(round((dec - 1.0) * 100.0))
    return int(round(-100.0 / (dec - 1.0)))


def parse_price_to_decimal(price: float) -> float:
    """
    Normalizes either American odds (`<= -100` or `>= +100`) or Decimal odds (`> 1.0` and `< 100.0`)
    into decimal odds.
    """
    val = _require_finite_float("price", price)
    if val <= -100.0 or val >= 100.0:
        return american_to_decimal(val)
    if 1.0 < val < 100.0:
        return val
    raise ValueError(f"Ambiguous or invalid odds price: {val}")


def decimal_to_implied_prob(decimal_odds: float) -> float:
    """Converts decimal odds to raw implied probability (including vig)."""
    dec = _require_finite_float("decimal_odds", decimal_odds, min_val=1.0001)
    return 1.0 / dec


def devig_multiplicative(decimal_odds_map: Dict[str, float]) -> Tuple[Dict[str, float], float]:
    """
    Proportional multiplicative de-vigging across 2+ mutually exclusive outcomes.
    Returns `(fair_probs_by_outcome, overround_hold_frac)`.
    """
    if len(decimal_odds_map) < 2:
        raise ValueError("devig_multiplicative requires at least 2 outcomes.")
    raw_probs: Dict[str, float] = {}
    for outcome, dec in decimal_odds_map.items():
        raw_probs[outcome] = decimal_to_implied_prob(dec)
    total_implied = sum(raw_probs.values())
    if total_implied <= 0.0 or not math.isfinite(total_implied):
        raise ValueError("Total implied probability must be positive and finite.")
    fair = {k: v / total_implied for k, v in raw_probs.items()}
    return fair, max(0.0, total_implied - 1.0)


def blend_fair_probabilities(
    pinnacle_probs: Optional[Dict[str, float]] = None,
    kalshi_l2_probs: Optional[Dict[str, float]] = None,
    polymarket_l2_probs: Optional[Dict[str, float]] = None,
    *,
    weights: Tuple[float, float, float] = (0.55, 0.25, 0.20),
) -> Tuple[Dict[str, float], List[str]]:
    """
    Blends de-vigged Pinnacle fair probabilities with read-only Kalshi & Polymarket L2
    mid-probabilities into a normalized consensus fair probability map.
    """
    sources: List[Tuple[str, Dict[str, float], float]] = []
    if pinnacle_probs:
        sources.append(("Pinnacle", pinnacle_probs, weights[0]))
    if kalshi_l2_probs:
        sources.append(("Kalshi_L2_ReadOnly", kalshi_l2_probs, weights[1]))
    if polymarket_l2_probs:
        sources.append(("Polymarket_L2_ReadOnly", polymarket_l2_probs, weights[2]))

    if not sources:
        return {}, []

    outcomes = sorted({k for _, probs, _ in sources for k in probs.keys()})
    blended: Dict[str, float] = {}
    for outcome in outcomes:
        num = 0.0
        den = 0.0
        for _, probs, w in sources:
            if outcome in probs:
                p = _require_finite_float(f"prob[{outcome}]", probs[outcome], min_val=0.001, max_val=0.999)
                num += w * p
                den += w
        if den > 0.0:
            blended[outcome] = num / den

    total = sum(blended.values())
    if total > 0.0:
        blended = {k: v / total for k, v in blended.items()}
    return blended, [name for name, _, _ in sources]


def round_to_stealth_increment(stake_usd: float, *, threshold_usd: float = 100.0) -> float:
    """
    Rounds a Kelly wager to stealth `$10` increments (for stakes `< $100`) or `$25`
    increments (for stakes `>= $100`) to reduce sportsbook gubbing/profiling velocity.
    Returns `0.0` if stake is below `$5.0`.
    """
    stake = _require_finite_float("stake_usd", stake_usd, min_val=0.0)
    if stake < 5.0:
        return 0.0
    step = 25.0 if stake >= threshold_usd else 10.0
    rounded = round(stake / step) * step
    if rounded < step:
        rounded = step
    return float(rounded)


# ═══════════════════════════════════════════════════════════════════════════
# THE-ODDS-API.COM PURE PARSER & OPTIONAL ASYNC POLLER
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class SportsbookQuote:
    """Normalized sportsbook outcome quote."""

    event_id: str
    sport_key: str
    market_key: str
    book: str
    outcome: str
    decimal_odds: float
    american_odds: int
    point: Optional[float] = None
    last_update: str = ""
    is_mgcb_licensed: bool = True


@dataclass(frozen=True)
class ParsedEventOdds:
    """Normalized multi-book event odds + de-vigged consensus fair probabilities."""

    event_id: str
    sport_key: str
    home_team: str
    away_team: str
    commence_time: str
    market_key: str
    mgcb_quotes: List[SportsbookQuote]
    fair_probabilities: Dict[str, float]
    oracle_sources: List[str]
    pinnacle_overround_pct: Optional[float] = None


def parse_odds_api_payload(
    payload: Any,
    *,
    market_key: str = "h2h",
    read_only_l2_probs: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> List[ParsedEventOdds]:
    """
    Pure parser for `the-odds-api.com` v4 `/v4/sports/{sport}/odds` JSON payloads.

    Parameters
    ----------
    payload:
        List of event dicts from `the-odds-api.com` (or a single event dict).
    market_key:
        Target market key to extract (`h2h`, `spreads`, `totals`).
    read_only_l2_probs:
        Optional mapping `{event_id: {"kalshi": {outcome: prob}, "polymarket": {outcome: prob}}}`
        supplying read-only prediction-market L2 fair probabilities (NEVER executed on in MI).
    """
    if payload is None:
        return []
    events_raw = [payload] if isinstance(payload, dict) else list(payload)
    parsed: List[ParsedEventOdds] = []

    for ev in events_raw:
        if not isinstance(ev, dict):
            continue
        event_id = str(ev.get("id") or "").strip()
        if not event_id:
            continue
        sport_key = str(ev.get("sport_key") or "unknown").strip()
        home_team = str(ev.get("home_team") or "").strip()
        away_team = str(ev.get("away_team") or "").strip()
        commence_time = str(ev.get("commence_time") or "").strip()

        mgcb_quotes: List[SportsbookQuote] = []
        pinnacle_odds: Dict[str, float] = {}
        kalshi_probs: Dict[str, float] = {}
        poly_probs: Dict[str, float] = {}

        for bm in ev.get("bookmakers") or []:
            if not isinstance(bm, dict):
                continue
            raw_key = str(bm.get("key") or bm.get("title") or "").strip()
            raw_title = str(bm.get("title") or raw_key).strip()
            last_update = str(bm.get("last_update") or "").strip()

            canonical_mgcb = normalize_mgcb_book(raw_key) or normalize_mgcb_book(raw_title)
            oracle_name = _READ_ONLY_ORACLE_VENUES.get(raw_key.lower()) or _READ_ONLY_ORACLE_VENUES.get(
                raw_title.lower()
            )

            for mkt in bm.get("markets") or []:
                if not isinstance(mkt, dict):
                    continue
                if str(mkt.get("key") or "").strip().lower() != market_key.lower():
                    continue
                outcomes = mkt.get("outcomes") or []
                for oc in outcomes:
                    if not isinstance(oc, dict):
                        continue
                    outcome_name = str(oc.get("name") or "").strip()
                    if not outcome_name or oc.get("price") is None:
                        continue
                    try:
                        dec = parse_price_to_decimal(oc["price"])
                    except ValueError:
                        continue
                    point_raw = oc.get("point")
                    if point_raw is not None:
                        try:
                            point: Optional[float] = _require_finite_float("point", point_raw)
                        except ValueError:
                            continue
                    else:
                        point = None

                    outcome_key = f"{outcome_name}@{point:g}" if point is not None else outcome_name

                    if canonical_mgcb is not None:
                        mgcb_quotes.append(
                            SportsbookQuote(
                                event_id=event_id,
                                sport_key=sport_key,
                                market_key=market_key,
                                book=canonical_mgcb,
                                outcome=outcome_name,
                                decimal_odds=round(dec, 6),
                                american_odds=decimal_to_american(dec),
                                point=point,
                                last_update=last_update,
                                is_mgcb_licensed=True,
                            )
                        )
                    elif oracle_name == "Pinnacle":
                        pinnacle_odds[outcome_key] = dec
                    elif oracle_name == "Kalshi":
                        kalshi_probs[outcome_key] = decimal_to_implied_prob(dec)
                    elif oracle_name == "Polymarket":
                        poly_probs[outcome_key] = decimal_to_implied_prob(dec)

        # Merge externally supplied read-only Kalshi/Polymarket L2 probabilities
        if read_only_l2_probs and event_id in read_only_l2_probs:
            ext = read_only_l2_probs[event_id] or {}
            if isinstance(ext.get("kalshi"), dict):
                kalshi_probs.update({str(k): float(v) for k, v in ext["kalshi"].items()})
            if isinstance(ext.get("polymarket"), dict):
                poly_probs.update({str(k): float(v) for k, v in ext["polymarket"].items()})

        pinnacle_fair: Optional[Dict[str, float]] = None
        pinnacle_overround_pct: Optional[float] = None
        if len(pinnacle_odds) >= 2:
            pinnacle_fair, overround = devig_multiplicative(pinnacle_odds)
            pinnacle_overround_pct = round(overround * 100.0, 3)

        fair_probs, oracle_sources = blend_fair_probabilities(
            pinnacle_probs=pinnacle_fair,
            kalshi_l2_probs=kalshi_probs or None,
            polymarket_l2_probs=poly_probs or None,
        )

        parsed.append(
            ParsedEventOdds(
                event_id=event_id,
                sport_key=sport_key,
                home_team=home_team,
                away_team=away_team,
                commence_time=commence_time,
                market_key=market_key,
                mgcb_quotes=mgcb_quotes,
                fair_probabilities={k: round(v, 6) for k, v in fair_probs.items()},
                oracle_sources=oracle_sources,
                pinnacle_overround_pct=pinnacle_overround_pct,
            )
        )

    return parsed


async def poll_odds_api_once(
    *,
    sport: str = "basketball_nba",
    regions: str = "us,eu",
    markets: str = "h2h",
    odds_format: str = "american",
    api_key: Optional[str] = None,
    read_only_l2_probs: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    http_client: Any = None,
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    """
    Optional async poller for `the-odds-api.com`.
    Reads `api_key` or `ODDS_API_KEY` env var if present; never fails offline when
    no key is configured (returns `status="OFFLINE_NO_API_KEY"` with empty events).
    """
    if not isinstance(sport, str) or not re.fullmatch(r"[a-z0-9_]+", sport):
        raise ValueError(f"Invalid sport key {sport!r}: must match ^[a-z0-9_]+$.")

    resolved_key = (api_key if api_key is not None else os.environ.get("ODDS_API_KEY", "")).strip()
    if not resolved_key:
        return {
            "status": "OFFLINE_NO_API_KEY",
            "sport": sport,
            "events_count": 0,
            "events": [],
        }

    url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
    params = {
        "apiKey": resolved_key,
        "regions": regions,
        "markets": markets,
        "oddsFormat": odds_format,
    }

    try:
        if http_client is not None:
            resp = await http_client.get(url, params=params, timeout=timeout_seconds)
            resp.raise_for_status()
            raw_payload = resp.json()
        else:
            full_url = f"{url}?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(
                full_url,
                headers={"User-Agent": "MFAMS-Edge-Finder/FT01", "Accept": "application/json"},
                method="GET",
            )
            _status, raw_bytes = await asyncio.to_thread(
                open_hardened_https,
                req,
                timeout_sec=timeout_seconds,
                max_bytes=4_194_304,
                allowed_hosts=frozenset({"api.the-odds-api.com"}),
            )
            raw_payload = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        safe_err = re.sub(r"apiKey=[^&\s]+", "apiKey=[REDACTED]", str(exc), flags=re.IGNORECASE)
        safe_err = redact_secrets(safe_err)
        return {
            "status": "OFFLINE_FETCH_ERROR",
            "sport": sport,
            "error": safe_err,
            "events_count": 0,
            "events": [],
        }

    events = parse_odds_api_payload(
        raw_payload,
        market_key=markets.split(",")[0].strip() or "h2h",
        read_only_l2_probs=read_only_l2_probs,
    )
    return {
        "status": "OK",
        "sport": sport,
        "events_count": len(events),
        "events": [asdict(e) for e in events],
    }


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 0: WELCOME-BONUS CROSS-BOOK HEDGE SOLVER (>= 72% GATE)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class PromoHedgeSolution:
    """Exact cross-book MGCB Stake-Not-Returned (`SNR`) welcome-bonus hedge plan."""

    bonus_book: str
    hedge_book: str
    bonus_outcome: str
    hedge_outcome: str
    bonus_face_usd: float
    bonus_decimal_odds: float
    bonus_american_odds: int
    hedge_decimal_odds: float
    hedge_american_odds: int
    optimal_hedge_stake_usd: float
    guaranteed_cash_profit_usd: float
    conversion_rate_pct: float
    passes_target_gate: bool
    target_conversion_pct: float
    verdict: str


def solve_snr_bonus_hedge(
    *,
    bonus_book: str,
    hedge_book: str,
    bonus_outcome: str,
    hedge_outcome: str,
    bonus_face_usd: float,
    bonus_odds: float,
    hedge_odds: float,
    target_conversion_rate: float = DEFAULT_MIN_PROMO_CONVERSION_RATE,
    michigan_resident: bool = True,
) -> PromoHedgeSolution:
    """
    Solves the exact optimal cash hedge stake for a Stake-Not-Returned (`SNR`) bonus bet:
        H* = F * (d1 - 1) / d2
        Locked Cash = F * (d1 - 1) * (d2 - 1) / d2
        Conversion Rate = (d1 - 1) * (d2 - 1) / d2
    Enforces MGCB-licensed books only (hard-blocking Kalshi/Polymarket in MI) and
    requires two distinct books (`bonus_book != hedge_book`) to prevent same-book arb flags.
    """
    b_book = assert_mgcb_execution_venue(bonus_book, michigan_resident=michigan_resident)
    h_book = assert_mgcb_execution_venue(hedge_book, michigan_resident=michigan_resident)
    if b_book == h_book:
        raise ValueError(
            f"bonus_book and hedge_book must be distinct MGCB operators (got {b_book!r} for both)."
        )

    face = _require_finite_float("bonus_face_usd", bonus_face_usd, strictly_positive=True)
    d1 = parse_price_to_decimal(bonus_odds)
    d2 = parse_price_to_decimal(hedge_odds)
    target = _require_finite_float(
        "target_conversion_rate", target_conversion_rate, min_val=0.01, max_val=0.99
    )

    hedge_stake = face * (d1 - 1.0) / d2
    locked_cash = hedge_stake * (d2 - 1.0)
    conv_rate = locked_cash / face
    passes = conv_rate >= target

    return PromoHedgeSolution(
        bonus_book=b_book,
        hedge_book=h_book,
        bonus_outcome=str(bonus_outcome).strip(),
        hedge_outcome=str(hedge_outcome).strip(),
        bonus_face_usd=round(face, 2),
        bonus_decimal_odds=round(d1, 6),
        bonus_american_odds=decimal_to_american(d1),
        hedge_decimal_odds=round(d2, 6),
        hedge_american_odds=decimal_to_american(d2),
        optimal_hedge_stake_usd=round(hedge_stake, 2),
        guaranteed_cash_profit_usd=round(locked_cash, 2),
        conversion_rate_pct=round(conv_rate * 100.0, 3),
        passes_target_gate=passes,
        target_conversion_pct=round(target * 100.0, 2),
        verdict="APPROVED_STAGE0_PROMO_HEDGE" if passes else "BELOW_72PCT_CONVERSION_GATE",
    )


def find_stage0_promo_hedges(
    events: Sequence[ParsedEventOdds],
    *,
    bonus_book: str,
    bonus_face_usd: float = 200.0,
    target_conversion_rate: float = DEFAULT_MIN_PROMO_CONVERSION_RATE,
    michigan_resident: bool = True,
) -> List[PromoHedgeSolution]:
    """
    Scans parsed MGCB 2-way events to find the highest-conversion cross-book SNR bonus hedges
    for `bonus_book`, ranked descending by conversion rate.
    """
    b_book = assert_mgcb_execution_venue(bonus_book, michigan_resident=michigan_resident)
    solutions: List[PromoHedgeSolution] = []

    for ev in events:
        outcomes = sorted({q.outcome for q in ev.mgcb_quotes})
        if len(outcomes) != 2:
            continue
        o_a, o_b = outcomes[0], outcomes[1]

        bonus_quotes_a = [q for q in ev.mgcb_quotes if q.book == b_book and q.outcome == o_a]
        bonus_quotes_b = [q for q in ev.mgcb_quotes if q.book == b_book and q.outcome == o_b]
        other_quotes_a = [q for q in ev.mgcb_quotes if q.book != b_book and q.outcome == o_a]
        other_quotes_b = [q for q in ev.mgcb_quotes if q.book != b_book and q.outcome == o_b]

        for bq, opp_list in ((bonus_quotes_a, other_quotes_b), (bonus_quotes_b, other_quotes_a)):
            if not bq or not opp_list:
                continue
            best_b = max(bq, key=lambda q: q.decimal_odds)
            best_h = max(opp_list, key=lambda q: q.decimal_odds)
            sol = solve_snr_bonus_hedge(
                bonus_book=best_b.book,
                hedge_book=best_h.book,
                bonus_outcome=best_b.outcome,
                hedge_outcome=best_h.outcome,
                bonus_face_usd=bonus_face_usd,
                bonus_odds=best_b.decimal_odds,
                hedge_odds=best_h.decimal_odds,
                target_conversion_rate=target_conversion_rate,
                michigan_resident=michigan_resident,
            )
            solutions.append(sol)

    solutions.sort(key=lambda s: s.conversion_rate_pct, reverse=True)
    return solutions


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 1: SINGLE-SIDED +EV STEAM FILTER (2026 OBBBA §70114)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class EvSteamCandidate:
    """Single-sided `+EV` steam wager evaluation under `2026 OBBBA §70114`."""

    event_id: str
    book: str
    outcome: str
    decimal_odds: float
    american_odds: int
    fair_prob: float
    pre_tax_edge_pct: float
    after_tax_ev_pct: float
    breakeven_edge_pct: float
    full_kelly_frac: float
    quarter_kelly_usd: float
    stealth_stake_usd: float
    approved: bool
    rejection_reason: Optional[str] = None
    oracle_sources: Tuple[str, ...] = field(default_factory=tuple)


def evaluate_single_sided_ev_wager(
    *,
    event_id: str,
    book: str,
    outcome: str,
    odds: float,
    fair_prob: float,
    bankroll_usd: float,
    min_pre_tax_edge: float = DEFAULT_OBBBA_MIN_PRETAX_EDGE,
    kelly_fraction: float = DEFAULT_QUARTER_KELLY_FRACTION,
    fed_marginal_rate: float = 0.24,
    mi_flat_rate: float = DEFAULT_MI_TAX_RATE,
    is_under_24_dependent_student: bool = False,
    parent_marginal_fed_rate: float = 0.35,
    is_two_sided_arb: bool = False,
    michigan_resident: bool = True,
    oracle_sources: Sequence[str] = (),
) -> EvSteamCandidate:
    """
    Evaluates a single-sided sportsbook wager against the 2026 `OBBBA §70114` (`90%` loss cap)
    after-tax hurdle (`pre_tax_edge >= +4.8%` and `after_tax_ev > 0`) and sizes via
    quarter-Kelly rounded to stealth `$10`/`$25` increments.
    Hard-blocks MI Kalshi/Polymarket sports orders and rejects 2-sided arb traps.
    """
    # Hard MI injunction check first
    if michigan_resident and is_prohibited_mi_sports_venue(book):
        return EvSteamCandidate(
            event_id=event_id,
            book=str(book),
            outcome=str(outcome),
            decimal_odds=0.0,
            american_odds=0,
            fair_prob=0.0,
            pre_tax_edge_pct=0.0,
            after_tax_ev_pct=0.0,
            breakeven_edge_pct=0.0,
            full_kelly_frac=0.0,
            quarter_kelly_usd=0.0,
            stealth_stake_usd=0.0,
            approved=False,
            rejection_reason="MI_SPORTS_INJUNCTION_BLOCK",
            oracle_sources=tuple(oracle_sources),
        )

    canonical_book = assert_mgcb_execution_venue(book, michigan_resident=michigan_resident)
    dec = parse_price_to_decimal(odds)
    p = _require_finite_float("fair_prob", fair_prob, min_val=0.01, max_val=0.99)
    bankroll = _require_finite_float("bankroll_usd", bankroll_usd, strictly_positive=True)
    min_edge = _require_finite_float("min_pre_tax_edge", min_pre_tax_edge, min_val=0.0, max_val=1.0)
    k_frac = _require_finite_float("kelly_fraction", kelly_fraction, min_val=0.01, max_val=1.0)

    b = dec - 1.0
    pre_tax_edge = (p * dec) - 1.0
    tax_eval = Obbba2026MichiganSportsBootstrapEngine.evaluate_obbba_after_tax_edge(
        pre_tax_edge_frac=pre_tax_edge,
        win_prob=p,
        fed_marginal_rate=fed_marginal_rate,
        mi_flat_rate=mi_flat_rate,
        is_under_24_dependent_student=is_under_24_dependent_student,
        parent_marginal_fed_rate=parent_marginal_fed_rate,
    )

    full_kelly = max(0.0, (p * b - (1.0 - p)) / max(1e-9, b))
    q_kelly_usd = bankroll * k_frac * full_kelly
    stealth_usd = round_to_stealth_increment(q_kelly_usd)

    rejection: Optional[str] = None
    if is_two_sided_arb:
        rejection = "REJECTED_TWO_SIDED_ARB_TAX_TRAP"
    elif pre_tax_edge <= 0.0:
        rejection = "REJECTED_NEGATIVE_PRETAX_EV"
    elif tax_eval.after_tax_ev_per_dollar_pct <= 0.0:
        rejection = "REJECTED_OBBBA_TAX_DESTROYED_EV"
    elif pre_tax_edge < min_edge:
        rejection = "REJECTED_BELOW_4_8PCT_OBBBA_HURDLE"
    elif stealth_usd <= 0.0:
        rejection = "REJECTED_BELOW_MIN_STEALTH_STAKE"

    approved = rejection is None
    return EvSteamCandidate(
        event_id=event_id,
        book=canonical_book,
        outcome=str(outcome).strip(),
        decimal_odds=round(dec, 6),
        american_odds=decimal_to_american(dec),
        fair_prob=round(p, 6),
        pre_tax_edge_pct=round(pre_tax_edge * 100.0, 3),
        after_tax_ev_pct=tax_eval.after_tax_ev_per_dollar_pct,
        breakeven_edge_pct=tax_eval.breakeven_pre_tax_edge_pct,
        full_kelly_frac=round(full_kelly, 6),
        quarter_kelly_usd=round(q_kelly_usd, 2),
        stealth_stake_usd=stealth_usd if approved else 0.0,
        approved=approved,
        rejection_reason=rejection,
        oracle_sources=tuple(oracle_sources),
    )


def scan_stage1_ev_steam(
    events: Sequence[ParsedEventOdds],
    *,
    bankroll_usd: float,
    min_pre_tax_edge: float = DEFAULT_OBBBA_MIN_PRETAX_EDGE,
    kelly_fraction: float = DEFAULT_QUARTER_KELLY_FRACTION,
    fed_marginal_rate: float = 0.24,
    mi_flat_rate: float = DEFAULT_MI_TAX_RATE,
    is_under_24_dependent_student: bool = False,
    parent_marginal_fed_rate: float = 0.35,
    michigan_resident: bool = True,
    include_rejected: bool = False,
) -> List[EvSteamCandidate]:
    """
    Scans parsed MGCB events for single-sided `+EV` steam plays passing the `2026 OBBBA §70114`
    after-tax hurdle (`>= +4.8%`), returning approved plays sorted by after-tax EV descending.
    """
    results: List[EvSteamCandidate] = []
    for ev in events:
        if not ev.fair_probabilities:
            continue
        for q in ev.mgcb_quotes:
            fair_key = f"{q.outcome}@{q.point:g}" if q.point is not None else q.outcome
            fair_p = ev.fair_probabilities.get(fair_key)
            if fair_p is None:
                continue
            cand = evaluate_single_sided_ev_wager(
                event_id=ev.event_id,
                book=q.book,
                outcome=q.outcome,
                odds=q.decimal_odds,
                fair_prob=fair_p,
                bankroll_usd=bankroll_usd,
                min_pre_tax_edge=min_pre_tax_edge,
                kelly_fraction=kelly_fraction,
                fed_marginal_rate=fed_marginal_rate,
                mi_flat_rate=mi_flat_rate,
                is_under_24_dependent_student=is_under_24_dependent_student,
                parent_marginal_fed_rate=parent_marginal_fed_rate,
                is_two_sided_arb=False,
                michigan_resident=michigan_resident,
                oracle_sources=ev.oracle_sources,
            )
            if cand.approved or include_rejected:
                results.append(cand)

    results.sort(key=lambda c: (c.approved, c.after_tax_ev_pct), reverse=True)
    return results


# ═══════════════════════════════════════════════════════════════════════════
# MICHIGAN RAB 2022-22 SQLITE SESSION LOGGER & 32% TAX ESCROW
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class RabSessionRecord:
    """Single-operator Michigan RAB 2022-22 wagering session record."""

    session_id: int
    operator: str
    login_ts_utc: str
    logout_ts_utc: str
    start_balance_usd: float
    end_balance_usd: float
    deposits_usd: float
    withdrawals_usd: float
    net_session_pnl_usd: float
    tax_escrow_usd: float
    fed_1040es_escrow_usd: float
    mi_1040es_escrow_usd: float
    notes: str = ""


class MichiganRabSessionLogger:
    """
    SQLite-backed Michigan `RAB 2022-22` per-operator session logger and `32%`
    quarterly tax escrow tracker (`1040-ES` federal + `MI-1040ES` state).

    Supports `db_path=":memory:"` for deterministic unit testing.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        tax_escrow_rate: float = DEFAULT_TAX_ESCROW_RATE,
        mi_tax_rate: float = DEFAULT_MI_TAX_RATE,
        michigan_resident: bool = True,
    ) -> None:
        self.db_path = db_path
        self.tax_escrow_rate = _require_finite_float(
            "tax_escrow_rate", tax_escrow_rate, min_val=0.0, max_val=0.65
        )
        self.mi_tax_rate = _require_finite_float(
            "mi_tax_rate", mi_tax_rate, min_val=0.0, max_val=self.tax_escrow_rate
        )
        self.michigan_resident = bool(michigan_resident)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        if self.db_path != ":memory:":
            try:
                harden_sqlite_permissions(Path(self.db_path))
            except OSError:
                pass

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rab_sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operator TEXT NOT NULL,
                    login_ts_utc TEXT NOT NULL,
                    logout_ts_utc TEXT NOT NULL,
                    start_balance_usd REAL NOT NULL,
                    end_balance_usd REAL NOT NULL,
                    deposits_usd REAL NOT NULL DEFAULT 0.0,
                    withdrawals_usd REAL NOT NULL DEFAULT 0.0,
                    net_session_pnl_usd REAL NOT NULL,
                    tax_escrow_usd REAL NOT NULL,
                    fed_1040es_escrow_usd REAL NOT NULL,
                    mi_1040es_escrow_usd REAL NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                )
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MichiganRabSessionLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def log_session(
        self,
        *,
        operator: str,
        start_balance_usd: float,
        end_balance_usd: float,
        login_ts_utc: Optional[str] = None,
        logout_ts_utc: Optional[str] = None,
        deposits_usd: float = 0.0,
        withdrawals_usd: float = 0.0,
        notes: str = "",
    ) -> RabSessionRecord:
        """
        Records a completed single-operator sportsbook login/logout session and
        calculates the `32%` quarterly tax escrow (`1040-ES` + `MI-1040ES`).
        """
        book = assert_mgcb_execution_venue(operator, michigan_resident=self.michigan_resident)
        start_b = _require_finite_float("start_balance_usd", start_balance_usd, min_val=0.0)
        end_b = _require_finite_float("end_balance_usd", end_balance_usd, min_val=0.0)
        dep = _require_finite_float("deposits_usd", deposits_usd, min_val=0.0)
        wd = _require_finite_float("withdrawals_usd", withdrawals_usd, min_val=0.0)

        now_iso = datetime.now(timezone.utc).isoformat()
        login_ts = (login_ts_utc or now_iso).strip()
        logout_ts = (logout_ts_utc or now_iso).strip()

        net_pnl = round((end_b - start_b) - dep + wd, 2)
        taxable_gain = max(0.0, net_pnl)
        total_escrow = round(taxable_gain * self.tax_escrow_rate, 2)
        mi_escrow = round(taxable_gain * self.mi_tax_rate, 2)
        fed_escrow = round(max(0.0, total_escrow - mi_escrow), 2)

        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO rab_sessions (
                    operator, login_ts_utc, logout_ts_utc,
                    start_balance_usd, end_balance_usd, deposits_usd, withdrawals_usd,
                    net_session_pnl_usd, tax_escrow_usd, fed_1040es_escrow_usd,
                    mi_1040es_escrow_usd, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    book,
                    login_ts,
                    logout_ts,
                    start_b,
                    end_b,
                    dep,
                    wd,
                    net_pnl,
                    total_escrow,
                    fed_escrow,
                    mi_escrow,
                    str(notes or ""),
                ),
            )
            session_id = int(cur.lastrowid)

        return RabSessionRecord(
            session_id=session_id,
            operator=book,
            login_ts_utc=login_ts,
            logout_ts_utc=logout_ts,
            start_balance_usd=start_b,
            end_balance_usd=end_b,
            deposits_usd=dep,
            withdrawals_usd=wd,
            net_session_pnl_usd=net_pnl,
            tax_escrow_usd=total_escrow,
            fed_1040es_escrow_usd=fed_escrow,
            mi_1040es_escrow_usd=mi_escrow,
            notes=str(notes or ""),
        )

    def list_sessions(self, *, operator: Optional[str] = None) -> List[RabSessionRecord]:
        """Returns persisted RAB 2022-22 sessions, optionally filtered by operator."""
        if operator is not None:
            book = assert_mgcb_execution_venue(operator, michigan_resident=self.michigan_resident)
            rows = self._conn.execute(
                "SELECT * FROM rab_sessions WHERE operator = ? ORDER BY session_id ASC",
                (book,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM rab_sessions ORDER BY session_id ASC"
            ).fetchall()

        return [
            RabSessionRecord(
                session_id=int(r["session_id"]),
                operator=str(r["operator"]),
                login_ts_utc=str(r["login_ts_utc"]),
                logout_ts_utc=str(r["logout_ts_utc"]),
                start_balance_usd=float(r["start_balance_usd"]),
                end_balance_usd=float(r["end_balance_usd"]),
                deposits_usd=float(r["deposits_usd"]),
                withdrawals_usd=float(r["withdrawals_usd"]),
                net_session_pnl_usd=float(r["net_session_pnl_usd"]),
                tax_escrow_usd=float(r["tax_escrow_usd"]),
                fed_1040es_escrow_usd=float(r["fed_1040es_escrow_usd"]),
                mi_1040es_escrow_usd=float(r["mi_1040es_escrow_usd"]),
                notes=str(r["notes"]),
            )
            for r in rows
        ]

    def tax_escrow_summary(self) -> Dict[str, Any]:
        """
        Aggregates RAB 2022-22 session winnings, losses, net PnL, and `32%` quarterly
        tax escrow (`1040-ES` federal + `MI-1040ES` state).
        """
        sessions = self.list_sessions()
        gross_wins = round(sum(s.net_session_pnl_usd for s in sessions if s.net_session_pnl_usd > 0.0), 2)
        gross_losses = round(
            sum(abs(s.net_session_pnl_usd) for s in sessions if s.net_session_pnl_usd < 0.0), 2
        )
        net_pnl = round(gross_wins - gross_losses, 2)
        # 2026 OBBBA §70114 90% gambling-loss deduction cap
        allowable_losses = round(min(0.90 * gross_losses, gross_wins), 2)
        taxable_income = round(max(0.0, gross_wins - allowable_losses), 2)
        net_escrow_total = round(taxable_income * self.tax_escrow_rate, 2)
        net_mi_escrow = round(taxable_income * self.mi_tax_rate, 2)
        net_fed_escrow = round(max(0.0, net_escrow_total - net_mi_escrow), 2)
        per_session_escrow_sum = round(sum(s.tax_escrow_usd for s in sessions), 2)

        return {
            "session_count": len(sessions),
            "operators_logged": sorted({s.operator for s in sessions}),
            "gross_winning_sessions_usd": gross_wins,
            "gross_losing_sessions_usd": gross_losses,
            "net_pnl_usd": net_pnl,
            "allowable_losses_usd": allowable_losses,
            "taxable_income_usd": taxable_income,
            "tax_escrow_rate_pct": round(self.tax_escrow_rate * 100.0, 2),
            "quarterly_escrow_total_usd": net_escrow_total,
            "fed_1040es_usd": net_fed_escrow,
            "mi_1040es_usd": net_mi_escrow,
            "per_session_escrow_sum_usd": per_session_escrow_sum,
        }


# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT SNAPSHOT FOR CLI / API CONSUMPTION
# ═══════════════════════════════════════════════════════════════════════════


def build_default_mgcb_scanner_snapshot(bankroll_usd: float = 2_500.0) -> Dict[str, Any]:
    """
    Builds a deterministic offline snapshot of `FT-01` for CLI/API diagnostics:
      - 12 active Michigan MGCB sportsbooks
      - Parsed `the-odds-api.com` payload + Pinnacle & read-only Kalshi/Polymarket L2 fair probs
      - Stage 0 cross-book welcome-bonus hedge (`>= 72%` conversion)
      - Stage 1 single-sided `+EV` steam plays (`>= +4.8%` OBBBA hurdle, `$10`/`$25` stealth stakes)
      - In-memory Michigan `RAB 2022-22` SQLite session & `32%` tax escrow summary
    """
    sample_payload = [
        {
            "id": "nba_det_bos_20261207",
            "sport_key": "basketball_nba",
            "home_team": "Detroit Pistons",
            "away_team": "Boston Celtics",
            "commence_time": "2026-12-07T23:30:00Z",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "title": "Pinnacle",
                    "last_update": "2026-12-07T18:00:00Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Detroit Pistons", "price": 230},
                                {"name": "Boston Celtics", "price": -275},
                            ],
                        }
                    ],
                },
                {
                    "key": "draftkings",
                    "title": "DraftKings",
                    "last_update": "2026-12-07T18:00:05Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Detroit Pistons", "price": 265},
                                {"name": "Boston Celtics", "price": -310},
                            ],
                        }
                    ],
                },
                {
                    "key": "fanduel",
                    "title": "FanDuel",
                    "last_update": "2026-12-07T18:00:04Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Detroit Pistons", "price": 240},
                                {"name": "Boston Celtics", "price": -280},
                            ],
                        }
                    ],
                },
                {
                    "key": "bet365",
                    "title": "bet365",
                    "last_update": "2026-12-07T18:00:03Z",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Detroit Pistons", "price": 450},
                                {"name": "Boston Celtics", "price": -420},
                            ],
                        }
                    ],
                },
            ],
        }
    ]
    sample_l2 = {
        "nba_det_bos_20261207": {
            "kalshi": {"Detroit Pistons": 0.295, "Boston Celtics": 0.705},
            "polymarket": {"Detroit Pistons": 0.292, "Boston Celtics": 0.708},
        }
    }

    parsed_events = parse_odds_api_payload(sample_payload, read_only_l2_probs=sample_l2)
    promo_hedges = find_stage0_promo_hedges(
        parsed_events,
        bonus_book="bet365",
        bonus_face_usd=200.0,
        target_conversion_rate=DEFAULT_MIN_PROMO_CONVERSION_RATE,
    )
    ev_steam = scan_stage1_ev_steam(
        parsed_events,
        bankroll_usd=bankroll_usd,
        min_pre_tax_edge=DEFAULT_OBBBA_MIN_PRETAX_EDGE,
    )

    with MichiganRabSessionLogger(":memory:") as logger:
        logger.log_session(
            operator="DraftKings",
            login_ts_utc="2026-12-07T17:00:00+00:00",
            logout_ts_utc="2026-12-07T17:45:00+00:00",
            start_balance_usd=500.0,
            end_balance_usd=685.0,
            notes="Stage 0 SNR bonus conversion + Stage 1 +EV",
        )
        logger.log_session(
            operator="FanDuel",
            login_ts_utc="2026-12-07T18:00:00+00:00",
            logout_ts_utc="2026-12-07T18:20:00+00:00",
            start_balance_usd=500.0,
            end_balance_usd=460.0,
            notes="Single-sided +EV variance",
        )
        rab_summary = logger.tax_escrow_summary()

    return {
        "module": "FT-01_MGCB_EV_SESSION_SCANNER",
        "michigan_sports_injunction_active": True,
        "kalshi_polymarket_sports_orders_mi": 0,
        "mgcb_books_count": len(MGCB_CANONICAL_BOOKS),
        "mgcb_books": list(MGCB_CANONICAL_BOOKS),
        "mgcb_catalog_specs": [asdict(s) for s in MICHIGAN_MGCB_BOOKS_2026],
        "parsed_events_count": len(parsed_events),
        "parsed_events": [asdict(e) for e in parsed_events],
        "stage0_promo_hedges": [asdict(h) for h in promo_hedges],
        "stage1_ev_steam": [asdict(c) for c in ev_steam],
        "rab_2022_22_tax_escrow_summary": rab_summary,
    }
