# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // OR-05 CBOE SPXW 0DTE & CME ZQ FEEDS       ·░▒▓ ║
# ║ ──── SPXW Call-Spread Digitals -> KXINX · CME ZQ -> KXFED FOMC     ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Live Cboe `SPXW` 0DTE Option-Chain & CME `ZQ` 30-Day Fed Funds Futures Feeds (`OR-05`).

Implements pure deterministic parsers and SSRF/TLS-hardened async pollers (reusing
`edge_finder.security_guard.open_hardened_https` and `validate_outbound_https_url`):
  1. **Cboe `SPXW` 0DTE Option-Chain JSON / CSV Parser & Digital Extractor**:
     - Parses Cboe delayed-quote JSON (`data.options` with OCC symbols such as
       `SPXW261207C06000000`) or normalized JSON/CSV strike tables.
     - Extracts sorted strike grids, bid/ask midpoints, implied volatilities,
       dealer gamma/OI estimates, and Breeden-Litzenberger call-spread digital
       probabilities `(C(K - dK) - C(K + dK)) / (2 * dK)`.
     - Bridges directly into `EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge`
       for Kalshi `KXINX` pricing.
  2. **CME `ZQ` 30-Day Fed Funds Futures JSON / CSV Parser & FOMC Extractor**:
     - Parses CME CmeWS JSON or normalized JSON/CSV `ZQ` futures quotes.
     - Extracts implied effective Fed Funds rate (`EFFR = 100.0 - ZQ_price`) and
       bridges directly into `SpilloverDispersionAndFomcEngine.extract_cme_zq_fomc_jump`
       for Kalshi `KXFED` 25bp cut / hold / hike probabilities.

NOTE: Do NOT re-export symbols from `edge_finder/__init__.py` (`len(edge_finder.__all__) == 227`
is a test-pinned package invariant). Import directly from `edge_finder.cboe_cme_feeds`.
"""

from __future__ import annotations

import asyncio
import csv
from dataclasses import asdict, dataclass
import io
import json
import math
import re
from typing import Any, Awaitable, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union
import urllib.parse
import urllib.request

from .equities_spillover import EquitiesAnd0dteSpilloverEngine
from .microstructure_toxicity import SpilloverDispersionAndFomcEngine
from .security_guard import open_hardened_https, validate_outbound_https_url


# ══════════════════════════════════════════════════════════════════════════════
# 1. ALLOWLISTED PUBLIC ENDPOINTS & REGEX PATTERNS
# ══════════════════════════════════════════════════════════════════════════════

CBOE_SPXW_DELAYED_QUOTE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"
CME_ZQ_QUOTES_URL = "https://www.cmegroup.com/CmeWS/mvc/Quotes/Future/305/G"

ALLOWED_CBOE_HOSTS: FrozenSet[str] = frozenset({"cdn.cboe.com", "www.cboe.com", "api.cboe.com"})
ALLOWED_CME_HOSTS: FrozenSet[str] = frozenset({"www.cmegroup.com", "cmegroup.com"})

# OCC symbol regex e.g. SPXW261207C06000000 or SPX261207P05950000
_OCC_OPTION_RE = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


# ══════════════════════════════════════════════════════════════════════════════
# 2. NUMERIC VALIDATION & PARSING HELPERS
# ══════════════════════════════════════════════════════════════════════════════


def _parse_optional_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        clean = val.strip().replace(",", "").replace("%", "")
        if not clean or clean in ("-", "--", "N/A", "NA", "null", "None", "nan", "NaN"):
            return None
        try:
            out = float(clean)
        except ValueError:
            return None
    else:
        try:
            out = float(val)
        except (TypeError, ValueError):
            return None
    return out if math.isfinite(out) else None


def _require_finite_float(
    name: str,
    val: Any,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    parsed = _parse_optional_finite_float(val)
    if parsed is None:
        raise ValueError(f"{name} must be a finite numeric value (got {val!r}).")
    if strictly_positive and parsed <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {parsed}).")
    if min_val is not None and parsed < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {parsed}).")
    if max_val is not None and parsed > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {parsed}).")
    return parsed


def _parse_occ_option_symbol(symbol: str) -> Optional[Tuple[str, str, str, float]]:
    """
    Parses an OCC option symbol like `SPXW261207C06000000` into
    `(root, yymmdd, option_type, strike)`.
    """
    m = _OCC_OPTION_RE.match(str(symbol or "").strip().upper())
    if not m:
        return None
    root, yymmdd, opt_type, raw_strike = m.groups()
    strike = int(raw_strike) / 1000.0
    if not math.isfinite(strike) or strike <= 0.0:
        return None
    return root, yymmdd, opt_type, strike


def _validate_pinned_https_url(url: str, allowed_hosts: FrozenSet[str]) -> str:
    """Enforces HTTPS, public non-metadata host, and pinned hostname allowlist."""
    clean = validate_outbound_https_url(url, allow_loopback_override=False, resolve_dns=False)
    host = (urllib.parse.urlsplit(clean).hostname or "").lower()
    if host not in {h.lower() for h in allowed_hosts}:
        raise PermissionError(
            f"Outbound host {host!r} is not in pinned allowlist {sorted(allowed_hosts)}."
        )
    return clean


# ══════════════════════════════════════════════════════════════════════════════
# 3. FROZEN DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class SpxwOptionQuote:
    """One normalized Cboe `SPXW` 0DTE option quote."""

    option_symbol: str
    root: str
    expiration_yymmdd: str
    option_type: str  # "C" or "P"
    strike: float
    bid: float
    ask: float
    mid: float
    iv: Optional[float] = None
    gamma: Optional[float] = None
    delta: Optional[float] = None
    open_interest: float = 0.0


@dataclass(frozen=True)
class SpxwCallSpreadDigital:
    """Breeden-Litzenberger call-spread digital probability centered at `strike`."""

    strike: float
    strike_lower: float
    strike_upper: float
    dk: float
    call_mid_lower: float
    call_mid_center: Optional[float]
    call_mid_upper: float
    iv_at_strike: float
    d_iv_d_strike: float
    raw_digital_prob: float
    clamped_digital_prob: float
    undiscounted_digital_prob: float
    monotone_ok: bool


@dataclass(frozen=True)
class SpxwChainSnapshot:
    """Parsed Cboe `SPXW` 0DTE option chain with sorted strike grid & call/put quotes."""

    spot_spx: float
    expiration_yymmdd: str
    strikes: Tuple[float, ...]
    calls_by_strike: Dict[float, SpxwOptionQuote]
    puts_by_strike: Dict[float, SpxwOptionQuote]
    estimated_net_gex_usd_per_1pct: float
    skipped_invalid_rows: int


@dataclass(frozen=True)
class CmeZqQuote:
    """One normalized CME `ZQ` 30-Day Fed Funds futures quote."""

    contract_code: str
    expiration_month: str
    zq_price: float
    bid: Optional[float]
    ask: Optional[float]
    prior_settle: Optional[float]
    volume: float
    implied_effr_pct: float


# ══════════════════════════════════════════════════════════════════════════════
# 4. PURE PARSERS: CBOE SPXW 0DTE JSON / CSV & CALL-SPREAD DIGITALS
# ══════════════════════════════════════════════════════════════════════════════


def _normalize_option_row(
    row: Mapping[str, Any],
    *,
    expiration_filter: Optional[str] = None,
) -> Optional[SpxwOptionQuote]:
    opt_sym = str(row.get("option") or row.get("option_symbol") or row.get("symbol") or "").strip().upper()
    parsed_occ = _parse_occ_option_symbol(opt_sym) if opt_sym else None

    if parsed_occ is not None:
        root, exp_str, opt_type, strike_val = parsed_occ
    else:
        root = str(row.get("root") or "SPXW").strip().upper()
        exp_str = str(row.get("expiration") or row.get("expiration_yymmdd") or "0DTE").strip()
        raw_type = str(row.get("option_type") or row.get("type") or row.get("right") or "").strip().upper()
        if raw_type in ("C", "CALL"):
            opt_type = "C"
        elif raw_type in ("P", "PUT"):
            opt_type = "P"
        else:
            return None
        s_opt = _parse_optional_finite_float(row.get("strike"))
        if s_opt is None or s_opt <= 0.0:
            return None
        strike_val = s_opt

    if expiration_filter and exp_str != expiration_filter:
        return None

    bid = _parse_optional_finite_float(row.get("bid"))
    ask = _parse_optional_finite_float(row.get("ask"))
    if bid is None or ask is None:
        return None
    if bid < 0.0 or ask < 0.0 or bid > ask:
        return None
    mid = round(0.5 * (bid + ask), 6)

    iv_raw = _parse_optional_finite_float(row.get("iv") if "iv" in row else row.get("implied_volatility"))
    if iv_raw is not None and iv_raw <= 0.0:
        iv_raw = None
    # Normalize percentage-quoted IVs (e.g. 16.5 -> 0.165)
    if iv_raw is not None and iv_raw > 5.0:
        iv_raw = iv_raw / 100.0

    gamma = _parse_optional_finite_float(row.get("gamma"))
    delta = _parse_optional_finite_float(row.get("delta"))
    oi = _parse_optional_finite_float(row.get("open_interest") if "open_interest" in row else row.get("oi"))
    oi_val = max(0.0, oi) if oi is not None else 0.0

    sym_out = opt_sym or f"{root}{exp_str}{opt_type}{int(round(strike_val * 1000)):08d}"
    return SpxwOptionQuote(
        option_symbol=sym_out,
        root=root,
        expiration_yymmdd=exp_str,
        option_type=opt_type,
        strike=round(strike_val, 4),
        bid=round(bid, 6),
        ask=round(ask, 6),
        mid=mid,
        iv=round(iv_raw, 6) if iv_raw is not None else None,
        gamma=round(gamma, 8) if gamma is not None else None,
        delta=round(delta, 6) if delta is not None else None,
        open_interest=round(oi_val, 2),
    )


def _assemble_spxw_snapshot(
    spot_spx: float,
    quotes: Sequence[SpxwOptionQuote],
    skipped_invalid: int,
    *,
    expiration_filter: Optional[str] = None,
) -> SpxwChainSnapshot:
    spot = _require_finite_float("spot_spx", spot_spx, strictly_positive=True)
    all_exps = {q.expiration_yymmdd for q in quotes}
    if expiration_filter is None and len(all_exps) > 1:
        earliest_exp = min(all_exps)
        quotes = [q for q in quotes if q.expiration_yymmdd == earliest_exp]

    calls: Dict[float, SpxwOptionQuote] = {}
    puts: Dict[float, SpxwOptionQuote] = {}
    expirations: List[str] = []

    for q in quotes:
        expirations.append(q.expiration_yymmdd)
        if q.option_type == "C":
            calls[q.strike] = q
        else:
            puts[q.strike] = q

    strikes = tuple(sorted(set(calls.keys()) | set(puts.keys())))
    if not calls:
        raise ValueError("No valid SPXW call quotes found in option chain payload.")

    # Dealer Net GEX approximation: (+Call_Gamma*OI - Put_Gamma*OI) * 100 * S^2 * 0.01
    net_gex = 0.0
    for q in calls.values():
        if q.gamma is not None and q.open_interest > 0.0:
            net_gex += q.gamma * q.open_interest * 100.0 * spot * spot * 0.01
    for q in puts.values():
        if q.gamma is not None and q.open_interest > 0.0:
            net_gex -= q.gamma * q.open_interest * 100.0 * spot * spot * 0.01

    exp_out = expirations[0] if expirations else "0DTE"
    return SpxwChainSnapshot(
        spot_spx=round(spot, 4),
        expiration_yymmdd=exp_out,
        strikes=strikes,
        calls_by_strike=calls,
        puts_by_strike=puts,
        estimated_net_gex_usd_per_1pct=round(net_gex, 2),
        skipped_invalid_rows=skipped_invalid,
    )


def parse_cboe_spxw_json(
    payload: Union[str, bytes, Mapping[str, Any]],
    *,
    expiration_filter: Optional[str] = None,
    spot_spx_override: Optional[float] = None,
) -> SpxwChainSnapshot:
    """
    Pure parser for Cboe `SPXW` 0DTE option-chain JSON (`data.options` or top-level
    `options`/`calls` lists). Rejects NaN/Inf/crossed quotes cleanly.
    """
    if isinstance(payload, (bytes, bytearray)):
        obj = json.loads(payload.decode("utf-8"))
    elif isinstance(payload, str):
        obj = json.loads(payload)
    elif isinstance(payload, Mapping):
        obj = dict(payload)
    else:
        raise ValueError(f"Unsupported SPXW JSON payload type: {type(payload).__name__}")

    data_block = obj.get("data") if isinstance(obj.get("data"), Mapping) else obj
    spot_candidate = (
        spot_spx_override
        if spot_spx_override is not None
        else data_block.get("current_price")
        or data_block.get("spot_spx")
        or data_block.get("spot")
        or obj.get("spot_spx")
    )
    spot = _require_finite_float("spot_spx", spot_candidate, strictly_positive=True)

    raw_rows = data_block.get("options") or data_block.get("calls") or obj.get("options") or []
    if not isinstance(raw_rows, list):
        raise ValueError("SPXW JSON payload must contain a list under 'options' or 'calls'.")

    quotes: List[SpxwOptionQuote] = []
    skipped = 0
    for item in raw_rows:
        if not isinstance(item, Mapping):
            skipped += 1
            continue
        q = _normalize_option_row(item, expiration_filter=expiration_filter)
        if q is None:
            skipped += 1
        else:
            quotes.append(q)

    return _assemble_spxw_snapshot(spot, quotes, skipped, expiration_filter=expiration_filter)


def parse_cboe_spxw_csv(
    csv_text: Union[str, bytes],
    *,
    spot_spx: float,
    expiration_filter: Optional[str] = None,
) -> SpxwChainSnapshot:
    """
    Pure parser for Cboe `SPXW` 0DTE option-chain CSV with headers such as
    `option,bid,ask,iv,gamma,open_interest` or `strike,option_type,bid,ask,iv,gamma,open_interest`.
    """
    text = csv_text.decode("utf-8") if isinstance(csv_text, (bytes, bytearray)) else str(csv_text or "")
    if not text.strip():
        raise ValueError("SPXW CSV payload is empty.")
    reader = csv.DictReader(io.StringIO(text))
    quotes: List[SpxwOptionQuote] = []
    skipped = 0
    for row in reader:
        norm_row = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        q = _normalize_option_row(norm_row, expiration_filter=expiration_filter)
        if q is None:
            skipped += 1
        else:
            quotes.append(q)
    return _assemble_spxw_snapshot(spot_spx, quotes, skipped, expiration_filter=expiration_filter)


def extract_spxw_call_spread_digitals(
    chain: SpxwChainSnapshot,
    *,
    dk: Optional[float] = None,
    risk_free_rate: float = 0.045,
    time_years: float = 1.0 / (252.0 * 6.5),
) -> List[SpxwCallSpreadDigital]:
    """
    Extracts Breeden-Litzenberger call-spread digital probabilities across the sorted
    `SPXW` call strike grid:
        raw_digital_prob = (C(K - dK) - C(K + dK)) / (2 * dK)
        undiscounted_digital_prob = exp(r * T) * raw_digital_prob
    """
    r = _require_finite_float("risk_free_rate", risk_free_rate, min_val=-0.20, max_val=0.50)
    t = _require_finite_float("time_years", time_years, min_val=0.0, max_val=5.0)
    disc_inv = math.exp(r * t)

    call_strikes = sorted(chain.calls_by_strike.keys())
    if len(call_strikes) < 3:
        raise ValueError("At least 3 call strikes are required to extract call-spread digitals.")

    digitals: List[SpxwCallSpreadDigital] = []
    if dk is not None:
        dk_val = _require_finite_float("dk", dk, strictly_positive=True)
        for k in call_strikes:
            k_lo = round(k - dk_val, 4)
            k_hi = round(k + dk_val, 4)
            if k_lo not in chain.calls_by_strike or k_hi not in chain.calls_by_strike:
                continue
            q_lo = chain.calls_by_strike[k_lo]
            q_mid = chain.calls_by_strike[k]
            q_hi = chain.calls_by_strike[k_hi]
            raw_p = (q_lo.mid - q_hi.mid) / (2.0 * dk_val)
            undisc_p = raw_p * disc_inv
            clamped_p = max(1e-5, min(1.0 - 1e-5, undisc_p))
            iv_c = q_mid.iv if q_mid.iv is not None else 0.16
            iv_lo = q_lo.iv if q_lo.iv is not None else iv_c
            iv_hi = q_hi.iv if q_hi.iv is not None else iv_c
            d_iv_dk = (iv_hi - iv_lo) / (2.0 * dk_val)
            digitals.append(
                SpxwCallSpreadDigital(
                    strike=k,
                    strike_lower=k_lo,
                    strike_upper=k_hi,
                    dk=round(dk_val, 4),
                    call_mid_lower=q_lo.mid,
                    call_mid_center=q_mid.mid,
                    call_mid_upper=q_hi.mid,
                    iv_at_strike=round(iv_c, 6),
                    d_iv_d_strike=round(d_iv_dk, 8),
                    raw_digital_prob=round(raw_p, 6),
                    clamped_digital_prob=round(clamped_p, 6),
                    undiscounted_digital_prob=round(undisc_p, 6),
                    monotone_ok=0.0 <= undisc_p <= 1.0,
                )
            )
    else:
        for i in range(1, len(call_strikes) - 1):
            k_lo = call_strikes[i - 1]
            k = call_strikes[i]
            k_hi = call_strikes[i + 1]
            span = k_hi - k_lo
            if span <= 0.0 or abs((k - k_lo) - (k_hi - k)) > 1e-6:
                continue
            half_span = 0.5 * span
            q_lo = chain.calls_by_strike[k_lo]
            q_mid = chain.calls_by_strike[k]
            q_hi = chain.calls_by_strike[k_hi]
            raw_p = (q_lo.mid - q_hi.mid) / span
            undisc_p = raw_p * disc_inv
            clamped_p = max(1e-5, min(1.0 - 1e-5, undisc_p))
            iv_c = q_mid.iv if q_mid.iv is not None else 0.16
            iv_lo = q_lo.iv if q_lo.iv is not None else iv_c
            iv_hi = q_hi.iv if q_hi.iv is not None else iv_c
            d_iv_dk = (iv_hi - iv_lo) / span
            digitals.append(
                SpxwCallSpreadDigital(
                    strike=k,
                    strike_lower=k_lo,
                    strike_upper=k_hi,
                    dk=round(half_span, 4),
                    call_mid_lower=q_lo.mid,
                    call_mid_center=q_mid.mid,
                    call_mid_upper=q_hi.mid,
                    iv_at_strike=round(iv_c, 6),
                    d_iv_d_strike=round(d_iv_dk, 8),
                    raw_digital_prob=round(raw_p, 6),
                    clamped_digital_prob=round(clamped_p, 6),
                    undiscounted_digital_prob=round(undisc_p, 6),
                    monotone_ok=0.0 <= undisc_p <= 1.0,
                )
            )

    if not digitals:
        raise ValueError("No valid symmetric call-spread digital brackets could be constructed.")
    return digitals


def bridge_spxw_chain_to_kxinx(
    chain: SpxwChainSnapshot,
    *,
    target_strike: float,
    kalshi_yes_bid_cents: float,
    kalshi_yes_ask_cents: float,
    dk: Optional[float] = None,
    dealer_net_gex_usd_per_1pct: Optional[float] = None,
    dealer_charm_usd_per_hr: float = 0.0,
    time_years: float = 1.0 / (252.0 * 6.5),
    risk_free_rate: float = 0.045,
    fee_multiplier: float = 1.0,
    clip_contracts: int = 100,
) -> Dict[str, Any]:
    """
    Bridges a parsed Cboe `SPXW` 0DTE chain cleanly into
    `EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge` for `KXINX`.
    """
    target_k = _require_finite_float("target_strike", target_strike, strictly_positive=True)
    digitals = extract_spxw_call_spread_digitals(
        chain, dk=dk, risk_free_rate=risk_free_rate, time_years=time_years
    )
    selected = next((d for d in digitals if abs(d.strike - target_k) <= 1e-6), None)
    if selected is None:
        raise ValueError(
            f"Target strike {target_k} not found in extractable SPXW call-spread digitals "
            f"(available: {[d.strike for d in digitals]})."
        )

    eff_gex = (
        _require_finite_float("dealer_net_gex_usd_per_1pct", dealer_net_gex_usd_per_1pct)
        if dealer_net_gex_usd_per_1pct is not None
        else chain.estimated_net_gex_usd_per_1pct
    )

    wedge = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
        spot_spx=chain.spot_spx,
        strike=selected.strike,
        dk=selected.dk,
        call_lower=selected.call_mid_lower,
        call_upper=selected.call_mid_upper,
        iv_at_strike=selected.iv_at_strike,
        d_iv_d_strike=selected.d_iv_d_strike,
        kalshi_yes_bid_cents=kalshi_yes_bid_cents,
        kalshi_yes_ask_cents=kalshi_yes_ask_cents,
        dealer_net_gex_usd_per_1pct=eff_gex,
        dealer_charm_usd_per_hr=dealer_charm_usd_per_hr,
        time_years=time_years,
        risk_free_rate=risk_free_rate,
        fee_multiplier=fee_multiplier,
        clip_contracts=clip_contracts,
    )

    return {
        "feed_source": "CBOE_SPXW_0DTE",
        "expiration_yymmdd": chain.expiration_yymmdd,
        "spxw_digital": asdict(selected),
        "kxinx_wedge_signal": asdict(wedge),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. PURE PARSERS: CME ZQ 30-DAY FED FUNDS FUTURES & KXFED BRIDGE
# ══════════════════════════════════════════════════════════════════════════════


def _normalize_zq_row(row: Mapping[str, Any]) -> Optional[CmeZqQuote]:
    norm = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    code = str(
        norm.get("quotecode")
        or norm.get("contract_code")
        or norm.get("contract")
        or norm.get("symbol")
        or ""
    ).strip().upper()
    if not code:
        return None
    exp_month = str(
        norm.get("expirationmonth")
        or norm.get("expiration_month")
        or norm.get("month")
        or "UNKNOWN"
    ).strip().upper()

    bid = _parse_optional_finite_float(norm.get("bid"))
    ask = _parse_optional_finite_float(norm.get("ask"))
    last = _parse_optional_finite_float(norm.get("last") if "last" in norm else norm.get("price"))
    prior = _parse_optional_finite_float(
        norm.get("priorsettle") if "priorsettle" in norm else norm.get("prior_settle")
    )

    if bid is not None and not (0.0 < bid <= 100.0):
        return None
    if ask is not None and not (0.0 < ask <= 100.0):
        return None

    if bid is not None and ask is not None:
        if not (0.0 < bid <= ask <= 100.0):
            return None
        zq_px = 0.5 * (bid + ask)
    elif last is not None:
        zq_px = last
    elif prior is not None:
        zq_px = prior
    else:
        return None

    if not math.isfinite(zq_px) or zq_px <= 0.0 or zq_px > 100.0:
        return None

    vol = _parse_optional_finite_float(norm.get("volume"))
    vol_val = max(0.0, vol) if vol is not None else 0.0
    effr_pct = 100.0 - zq_px

    return CmeZqQuote(
        contract_code=code,
        expiration_month=exp_month,
        zq_price=round(zq_px, 4),
        bid=round(bid, 4) if bid is not None else None,
        ask=round(ask, 4) if ask is not None else None,
        prior_settle=round(prior, 4) if prior is not None else None,
        volume=round(vol_val, 2),
        implied_effr_pct=round(effr_pct, 6),
    )


def parse_cme_zq_quotes_json(payload: Union[str, bytes, Mapping[str, Any]]) -> Tuple[List[CmeZqQuote], int]:
    """
    Pure parser for CME `ZQ` 30-Day Fed Funds futures JSON (`quotes` list).
    Returns `(valid_quotes, skipped_invalid_rows)`.
    """
    if isinstance(payload, (bytes, bytearray)):
        obj = json.loads(payload.decode("utf-8"))
    elif isinstance(payload, str):
        obj = json.loads(payload)
    elif isinstance(payload, Mapping):
        obj = dict(payload)
    else:
        raise ValueError(f"Unsupported CME ZQ JSON payload type: {type(payload).__name__}")

    raw_rows = obj.get("quotes") if isinstance(obj.get("quotes"), list) else obj.get("data")
    if not isinstance(raw_rows, list):
        raise ValueError("CME ZQ JSON payload must contain a list under 'quotes' or 'data'.")

    quotes: List[CmeZqQuote] = []
    skipped = 0
    for item in raw_rows:
        if not isinstance(item, Mapping):
            skipped += 1
            continue
        q = _normalize_zq_row(item)
        if q is None:
            skipped += 1
        else:
            quotes.append(q)

    if not quotes:
        raise ValueError("No valid CME ZQ futures quotes found in JSON payload.")
    return quotes, skipped


def parse_cme_zq_quotes_csv(csv_text: Union[str, bytes]) -> Tuple[List[CmeZqQuote], int]:
    """
    Pure parser for CME `ZQ` 30-Day Fed Funds futures CSV.
    Returns `(valid_quotes, skipped_invalid_rows)`.
    """
    text = csv_text.decode("utf-8") if isinstance(csv_text, (bytes, bytearray)) else str(csv_text or "")
    if not text.strip():
        raise ValueError("CME ZQ CSV payload is empty.")
    reader = csv.DictReader(io.StringIO(text))
    quotes: List[CmeZqQuote] = []
    skipped = 0
    for row in reader:
        norm_row = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        q = _normalize_zq_row(norm_row)
        if q is None:
            skipped += 1
        else:
            quotes.append(q)
    if not quotes:
        raise ValueError("No valid CME ZQ futures quotes found in CSV payload.")
    return quotes, skipped


def bridge_zq_quote_to_kxfed(
    quote: CmeZqQuote,
    *,
    effr_start_pct: float,
    total_days_in_month: int,
    days_before_effective: int,
    move_size_bps: float = 25.0,
    kalshi_kxfed_quotes: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """
    Bridges a parsed CME `ZQ` quote cleanly into
    `SpilloverDispersionAndFomcEngine.extract_cme_zq_fomc_jump` for Kalshi `KXFED`.
    """
    fomc_jump = SpilloverDispersionAndFomcEngine.extract_cme_zq_fomc_jump(
        zq_price=quote.zq_price,
        effr_start_pct=effr_start_pct,
        total_days_in_month=total_days_in_month,
        days_before_effective=days_before_effective,
        move_size_bps=move_size_bps,
    )
    move_probs: Dict[str, float] = dict(fomc_jump["move_probabilities_bps"])
    prob_cut_25 = float(move_probs.get("-25bps", 0.0))
    prob_hold_0 = float(move_probs.get("0bps", 0.0))
    prob_hike_25 = float(move_probs.get("+25bps", 0.0))

    kalshi_edges: Dict[str, Dict[str, float]] = {}
    if kalshi_kxfed_quotes:
        for outcome_key, (bid_c, ask_c) in kalshi_kxfed_quotes.items():
            b = _require_finite_float(f"kalshi_bid[{outcome_key}]", bid_c, min_val=0.0, max_val=100.0)
            a = _require_finite_float(f"kalshi_ask[{outcome_key}]", ask_c, min_val=b, max_val=100.0)
            mid = 0.5 * (b + a)
            fair_c = float(move_probs.get(outcome_key, 0.0)) * 100.0
            kalshi_edges[outcome_key] = {
                "zq_fair_cents": round(fair_c, 4),
                "kalshi_bid_cents": round(b, 4),
                "kalshi_ask_cents": round(a, 4),
                "kalshi_mid_cents": round(mid, 4),
                "raw_edge_vs_mid_cents": round(fair_c - mid, 4),
            }

    return {
        "feed_source": "CME_ZQ_30D_FED_FUNDS",
        "zq_quote": asdict(quote),
        "fomc_zq_jump": fomc_jump,
        "fomc_25bp_summary": {
            "prob_cut_25bps": round(prob_cut_25, 6),
            "prob_hold_0bps": round(prob_hold_0, 6),
            "prob_hike_25bps": round(prob_hike_25, 6),
        },
        "kxfed_kalshi_comparison": kalshi_edges,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. SSRF / TLS-SAFE ASYNC POLLER
# ══════════════════════════════════════════════════════════════════════════════


class CboeCmeLiveFeedPoller:
    """
    SSRF- and TLS-1.2+-hardened async poller for Cboe `SPXW` 0DTE chains and CME `ZQ`
    30-Day Fed Funds futures quotes, reusing `edge_finder.security_guard`.
    """

    def __init__(
        self,
        *,
        timeout_sec: float = 10.0,
        max_bytes: int = 8_388_608,
        user_agent: str = "MFAMS-Edge-Finder/OR-05 (+https://github.com/alexsvin-uofm/MFAMS-Edge-Finder)",
        fetcher: Optional[Callable[[str, FrozenSet[str]], Awaitable[bytes]]] = None,
    ) -> None:
        self.timeout_sec = _require_finite_float("timeout_sec", timeout_sec, strictly_positive=True, max_val=60.0)
        self.max_bytes = int(max_bytes)
        if self.max_bytes < 1_024 or self.max_bytes > 32_000_000:
            raise ValueError(f"max_bytes out of safe range [1024, 32000000]: {max_bytes}")
        self.user_agent = str(user_agent)
        self._fetcher = fetcher

    async def _fetch_bytes(self, url: str, allowed_hosts: FrozenSet[str]) -> bytes:
        clean_url = _validate_pinned_https_url(url, allowed_hosts)
        if self._fetcher is not None:
            return await self._fetcher(clean_url, allowed_hosts)

        req = urllib.request.Request(
            clean_url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json,text/csv;q=0.9,*/*;q=0.1",
            },
            method="GET",
        )
        _status, body = await asyncio.to_thread(
            open_hardened_https,
            req,
            timeout_sec=self.timeout_sec,
            max_bytes=self.max_bytes,
            allowed_hosts=allowed_hosts,
        )
        return body

    async def fetch_spxw_chain(
        self,
        *,
        url: str = CBOE_SPXW_DELAYED_QUOTE_URL,
        expiration_filter: Optional[str] = None,
        spot_spx_override: Optional[float] = None,
    ) -> SpxwChainSnapshot:
        """Fetches and parses a live Cboe `SPXW` 0DTE option chain JSON over hardened HTTPS."""
        raw = await self._fetch_bytes(url, ALLOWED_CBOE_HOSTS)
        return parse_cboe_spxw_json(
            raw,
            expiration_filter=expiration_filter,
            spot_spx_override=spot_spx_override,
        )

    async def fetch_zq_quotes(
        self,
        *,
        url: str = CME_ZQ_QUOTES_URL,
    ) -> Tuple[List[CmeZqQuote], int]:
        """Fetches and parses live CME `ZQ` 30-Day Fed Funds futures JSON over hardened HTTPS."""
        raw = await self._fetch_bytes(url, ALLOWED_CME_HOSTS)
        return parse_cme_zq_quotes_json(raw)


# ══════════════════════════════════════════════════════════════════════════════
# 7. DEFAULT SNAPSHOT HELPER (FOR SERVER & CLI)
# ══════════════════════════════════════════════════════════════════════════════


def build_default_cboe_cme_feeds_snapshot(
    *,
    spot_spx: float = 6_000.0,
    target_strike: float = 6_000.0,
    kalshi_kxinx_bid_cents: float = 47.0,
    kalshi_kxinx_ask_cents: float = 49.0,
    zq_price: float = 95.58,
    effr_start_pct: float = 4.50,
) -> Dict[str, Any]:
    """
    Produces a deterministic, strictly finite, JSON-safe snapshot exercising both `OR-05`
    parsers (`SPXW` 0DTE JSON -> `KXINX` wedge via `equities_spillover`, and CME `ZQ` JSON
    -> `KXFED` FOMC jump via `microstructure_toxicity`).
    """
    safe_spot = _require_finite_float("spot_spx", spot_spx, strictly_positive=True)
    safe_k = _require_finite_float("target_strike", target_strike, strictly_positive=True)
    safe_zq = _require_finite_float("zq_price", zq_price, strictly_positive=True, max_val=100.0)
    safe_effr = _require_finite_float("effr_start_pct", effr_start_pct, min_val=0.0, max_val=25.0)

    sample_cboe_json = {
        "data": {
            "current_price": safe_spot,
            "options": [
                {
                    "option": f"SPXW261207C{int(round((safe_k - 10.0) * 1000)):08d}",
                    "bid": 15.80,
                    "ask": 16.20,
                    "iv": 0.168,
                    "gamma": 0.014,
                    "delta": 0.62,
                    "open_interest": 1_850,
                },
                {
                    "option": f"SPXW261207C{int(round((safe_k - 5.0) * 1000)):08d}",
                    "bid": 12.40,
                    "ask": 12.80,
                    "iv": 0.164,
                    "gamma": 0.017,
                    "delta": 0.56,
                    "open_interest": 2_400,
                },
                {
                    "option": f"SPXW261207C{int(round(safe_k * 1000)):08d}",
                    "bid": 9.50,
                    "ask": 9.90,
                    "iv": 0.160,
                    "gamma": 0.019,
                    "delta": 0.51,
                    "open_interest": 3_200,
                },
                {
                    "option": f"SPXW261207C{int(round((safe_k + 5.0) * 1000)):08d}",
                    "bid": 7.10,
                    "ask": 7.50,
                    "iv": 0.156,
                    "gamma": 0.016,
                    "delta": 0.44,
                    "open_interest": 2_100,
                },
                {
                    "option": f"SPXW261207C{int(round((safe_k + 10.0) * 1000)):08d}",
                    "bid": 5.10,
                    "ask": 5.50,
                    "iv": 0.153,
                    "gamma": 0.012,
                    "delta": 0.37,
                    "open_interest": 1_500,
                },
                {
                    "option": f"SPXW261207P{int(round(safe_k * 1000)):08d}",
                    "bid": 9.30,
                    "ask": 9.70,
                    "iv": 0.161,
                    "gamma": 0.018,
                    "delta": -0.49,
                    "open_interest": 1_200,
                },
            ],
        }
    }

    spxw_chain = parse_cboe_spxw_json(sample_cboe_json)
    spxw_digitals = extract_spxw_call_spread_digitals(spxw_chain, dk=5.0)
    kxinx_bridge = bridge_spxw_chain_to_kxinx(
        spxw_chain,
        target_strike=safe_k,
        dk=5.0,
        kalshi_yes_bid_cents=kalshi_kxinx_bid_cents,
        kalshi_yes_ask_cents=kalshi_kxinx_ask_cents,
        dealer_charm_usd_per_hr=125_000_000.0,
    )

    sample_cme_zq_json = {
        "quotes": [
            {
                "quoteCode": "ZQZ26",
                "expirationMonth": "DEC 2026",
                "bid": f"{safe_zq - 0.005:.4f}",
                "ask": f"{safe_zq + 0.005:.4f}",
                "last": f"{safe_zq:.4f}",
                "priorSettle": f"{safe_zq - 0.01:.4f}",
                "volume": "18420",
            },
            {
                "quoteCode": "ZQF27",
                "expirationMonth": "JAN 2027",
                "bid": f"{safe_zq + 0.065:.4f}",
                "ask": f"{safe_zq + 0.075:.4f}",
                "last": f"{safe_zq + 0.07:.4f}",
                "priorSettle": f"{safe_zq + 0.06:.4f}",
                "volume": "14210",
            },
        ]
    }
    zq_quotes, zq_skipped = parse_cme_zq_quotes_json(sample_cme_zq_json)
    kxfed_bridge = bridge_zq_quote_to_kxfed(
        zq_quotes[0],
        effr_start_pct=safe_effr,
        total_days_in_month=31,
        days_before_effective=18,
        move_size_bps=25.0,
        kalshi_kxfed_quotes={
            "-25bps": (72.0, 74.0),
            "0bps": (25.0, 27.0),
            "+25bps": (1.0, 2.0),
        },
    )

    return {
        "engine": "OR-05_CBOE_SPXW_AND_CME_ZQ_FEEDS",
        "spxw_chain_summary": {
            "spot_spx": spxw_chain.spot_spx,
            "expiration_yymmdd": spxw_chain.expiration_yymmdd,
            "strike_count": len(spxw_chain.strikes),
            "strikes": list(spxw_chain.strikes),
            "estimated_net_gex_usd_per_1pct": spxw_chain.estimated_net_gex_usd_per_1pct,
            "skipped_invalid_rows": spxw_chain.skipped_invalid_rows,
            "call_spread_digitals": [asdict(d) for d in spxw_digitals],
        },
        "kxinx_bridge": kxinx_bridge,
        "cme_zq_summary": {
            "quote_count": len(zq_quotes),
            "skipped_invalid_rows": zq_skipped,
            "quotes": [asdict(q) for q in zq_quotes],
        },
        "kxfed_bridge": kxfed_bridge,
    }
