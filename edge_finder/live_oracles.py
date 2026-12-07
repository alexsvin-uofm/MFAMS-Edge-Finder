# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // ZERO-LOOKAHEAD EXTERNAL ORACLE ADAPTERS    ·░▒▓ ║
# ║ ──── METAR/DSM Weather · 1Hz BRTI Crypto · Transcript/NCAAB Streams  ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Zero-Lookahead External Oracle Parsers & Async Streaming Pollers.

All external sensor feeds pass through `clamp_zero_lookahead` + `sanitize_json_payload`
before constructing `TelemetryEvent` so:
  1. `published_ts_ms >= observed_ts_ms` holds strictly across backtests and live runs.
  2. `TelemetryEvent.payload` contains exclusively finite JSON primitives (`dict`, `list`,
     `str`, `int`, `float`, `bool`, `None`) compatible with `ParquetTickRecorder.record`.

Verticals Covered:
  * **Aviation Weather (`MetarAsosDecoder`)**: ICAO `METAR`/`SPECI` (main-body `TT/Td`
    FMH-1 Ch. 10 warmer-whole-degree rounding + `M00`, `RMK` `TsnTTTsnTTT`, `1snTTT`,
    `2snTTT`, `4snTTTsnTTT`), `DSM` daily summaries, and NWS 5-min `F->C->F` artifacts
    feeding `Pod4WeatherAsosStrategy`.
  * **15m Crypto 1Hz BRTI (`SyntheticBrtiAggregator`)**: Coinbase Spot (`snapshot`,
    `l2update`, `ticker`) + Binance USDS-M Perp (`bookTicker`, `aggTrade`), computing
    CF BRTI-proxy depth-weighted spot (`1 BTC` spacing, `0.5%` deviation band),
    Stoikov Spot/Perp OBI microprice, and 1Hz `RBV`/`RJ` volatility in BOTH USD/sqrt(s)
    (`sigma_per_sqrt_sec` for `Pod5TwapAndLadderLagStrategy`) and dimensionless log-return
    units (`cont_sigma_per_sqrt_sec` for `Btc15mExactKernelPricer`).
  * **Earnings & NCAAB (`TranscriptAndNcaabNormalizer`)**: Normalizes transcript chunks
    (`EARNINGS_TRANSCRIPT` for `Pod3`) and NCAAB efficiency/clock telemetry
    (`NCAAB_RATINGS`, `NCAAB_CLOCK` for `Pod2`).
  * **Async Runner (`LiveOraclePoller`)**: Dependency-injected `httpx.AsyncClient` and
    async stream consumers publishing into `UnifiedEventBus` + `ParquetTickRecorder`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import html as _html
from html.parser import HTMLParser
import json
import math
import re
import time
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple, Union

from .bus import UnifiedEventBus
from .crypto_futures_equities import Btc15mExactKernelPricer
from .kalshi_macro_sports_niches import GolfCutLineWavePricer
from .kalshi_zero_fee_altdata import BillboardLuminateReconstructor
from .models import TelemetryEvent, monotonic_epoch_ns
from .niche_exploits import AsosRunningMaxWeatherEngine
from .storage import ParquetTickRecorder

if TYPE_CHECKING:
    import httpx


# ══════════════════════════════════════════════════════════════════════════════
# 1. ANTI-LOOKAHEAD & PURE-JSON TELEMETRY BUILDERS
# ══════════════════════════════════════════════════════════════════════════════


def sanitize_json_payload(obj: Any) -> Any:
    """
    Recursively converts `obj` into pure finite JSON primitives (`dict`, `list`, `str`,
    `int`, `float`, `bool`, `None`) so `ParquetTickRecorder.record` (`json.dumps`) never
    raises `TypeError` on tuples/sets or emits non-standard `NaN`/`Infinity`.
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in TelemetryEvent payload: {obj}")
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json_payload(v) for v in obj]
    if hasattr(obj, "value") and isinstance(getattr(obj, "value"), (str, int, float, bool)):
        return sanitize_json_payload(getattr(obj, "value"))
    return str(obj)


def clamp_zero_lookahead(
    observed_ts_ms: int,
    published_ts_ms: Optional[int] = None,
    recv_ns: Optional[int] = None,
    *,
    strict: bool = False,
) -> Tuple[int, int, int]:
    """
    Enforces the zero-lookahead invariant `published_ts_ms >= observed_ts_ms`.

    When `strict=True`, raises `ValueError` if an upstream caller supplies
    `published_ts_ms < observed_ts_ms`; otherwise clamps `published_ts_ms` upward
    to `observed_ts_ms`.
    """
    obs_ms = int(observed_ts_ms)
    if published_ts_ms is None:
        pub_ms = obs_ms
    else:
        pub_raw = int(published_ts_ms)
        if strict and pub_raw < obs_ms:
            raise ValueError(
                f"Lookahead violation: published_ts_ms={pub_raw} < observed_ts_ms={obs_ms}"
            )
        pub_ms = max(obs_ms, pub_raw)
    r_ns = int(recv_ns) if recv_ns is not None else pub_ms * 1_000_000
    return obs_ms, pub_ms, r_ns


def build_telemetry_event(
    pair_id: str,
    source: str,
    observed_ts_ms: int,
    published_ts_ms: Optional[int] = None,
    recv_ns: Optional[int] = None,
    payload: Optional[Dict[str, Any]] = None,
    *,
    strict: bool = False,
) -> TelemetryEvent:
    """Validates timestamps and JSON-sanitizes `payload` before creating `TelemetryEvent`."""
    obs_ms, pub_ms, r_ns = clamp_zero_lookahead(
        observed_ts_ms, published_ts_ms, recv_ns, strict=strict
    )
    clean_payload = sanitize_json_payload(dict(payload or {}))
    return TelemetryEvent(
        pair_id=pair_id,
        source=source,
        observed_ts_ms=obs_ms,
        published_ts_ms=pub_ms,
        recv_ns=r_ns,
        payload=clean_payload,
    )


def _parse_oracle_ts_ms(raw_ts: object, fallback_ms: Optional[int] = None) -> int:
    """Parses epoch seconds/milliseconds or ISO-8601 strings to epoch milliseconds."""
    fb = fallback_ms if fallback_ms is not None else int(time.time() * 1000)
    if raw_ts is None or isinstance(raw_ts, bool):
        return fb
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        if not math.isfinite(val):
            return fb
        if 0.0 < val < 1_000_000_000_000.0:
            return int(round(val * 1000.0))
        return int(round(val))

    s = str(raw_ts).strip()
    if not s:
        return fb
    try:
        val = float(s)
        if not math.isfinite(val):
            return fb
        if 0.0 < val < 1_000_000_000_000.0:
            return int(round(val * 1000.0))
        return int(round(val))
    except ValueError:
        pass

    s_iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        dt_obj = datetime.fromisoformat(s_iso)
    except ValueError:
        return fb
    if dt_obj.tzinfo is None:
        dt_obj = dt_obj.replace(tzinfo=timezone.utc)
    return int(round(dt_obj.timestamp() * 1000.0))


def _safe_finite_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    """Parses `val` as a finite float; returns `default` on None/bool/malformed/NaN/Inf."""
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


def _require_finite_float(val: Any, name: str) -> float:
    """Validates `val` is a finite non-bool float; raises `ValueError` otherwise."""
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number (got {val!r})")
    parsed = _safe_finite_float(val)
    if parsed is None:
        raise ValueError(f"{name} must be finite (got {val!r})")
    return parsed


def _require_finite_int(val: Any, name: str) -> int:
    """Validates `val` is a finite non-bool integer; raises `ValueError` otherwise."""
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be an integer (got {val!r})")
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite (got {val!r})")
        return int(val)
    if isinstance(val, int):
        return int(val)
    s = str(val).strip().replace(",", "")
    if not s or not re.fullmatch(r"[+-]?\d+", s):
        raise ValueError(f"{name} must be an integer (got {val!r})")
    return int(s)


def _safe_finite_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    """Parses `val` as a non-bool integer; returns `default` on None/bool/malformed/NaN/Inf."""
    try:
        return _require_finite_int(val, "value")
    except ValueError:
        return default


# ══════════════════════════════════════════════════════════════════════════════
# 2. AVIATION WEATHER METAR / SPECI / DSM & NWS 5-MIN DECODER (`Pod4`)
# ══════════════════════════════════════════════════════════════════════════════


_METAR_HEADER_RE = re.compile(
    r"^\s*(?:(METAR|SPECI)\s+)?([A-Z][A-Z0-9]{3})\s+(\d{2})(\d{2})(\d{2})Z\b"
)
_BODY_TEMP_RE = re.compile(r"(?<!\S)(M?\d{2})/(M?\d{2}|/{2})?(?=\s|$)")
_RMK_SPLIT_RE = re.compile(r"\bRMK\b")
_RMK_T_GROUP_RE = re.compile(r"\bT([01])(\d{3})(?:([01])(\d{3})|/{4})(?=\s|$)")
_RMK_6H_MAX_RE = re.compile(r"\b1([01])(\d{3})\b")
_RMK_6H_MIN_RE = re.compile(r"\b2([01])(\d{3})\b")
_RMK_24H_MAXMIN_RE = re.compile(r"\b4([01])(\d{3})([01])(\d{3})\b")
_DSM_WIRE_RE = re.compile(
    r"\b([A-Z][A-Z0-9]{3})\s+DS\s+(\d{4})\s+(\d{2}/\d{2})\s+(-?\d{1,3})(\d{4})/\s+(-?\d{1,3})(\d{4})(?:/|$)"
)
_DSM_TEXT_MAX_RE = re.compile(
    r"\bMAX\s+(-?\d{1,3})(?:\s*(?:F|°F))?(?:\s+(?:AT\s+)?(\d{4}))?\b", re.IGNORECASE
)
_DSM_TEXT_MIN_RE = re.compile(
    r"\bMIN\s+(-?\d{1,3})(?:\s*(?:F|°F))?(?:\s+(?:AT\s+)?(\d{4}))?\b", re.IGNORECASE
)
_DSM_STATION_RE = re.compile(r"\b([A-Z][A-Z0-9]{3})\b")


def _decode_signed_tenths_c(sign_char: str, digits: str) -> float:
    mag = int(digits) / 10.0
    if mag == 0.0:
        return 0.0
    return -mag if sign_char == "1" else mag


def _decode_body_whole_c(token: str) -> Tuple[int, bool]:
    """Parses METAR main-body `TT` / `Td` token (`M00` -> `(0, True)`, `M01` -> `(-1, False)`)."""
    if token.startswith("M"):
        mag = int(token[1:])
        if mag == 0:
            return 0, True
        return -mag, False
    return int(token), False


class MetarAsosDecoder:
    """
    Decodes ICAO `METAR`/`SPECI` reports (main-body FMH-1 whole-°C `TT/Td` plus `RMK`
    tenth-°C `T`-groups and 6h/24h extremes) and NWS `DSM` daily summaries into
    zero-lookahead `TelemetryEvent`s for `Pod4WeatherAsosStrategy`.
    """

    @staticmethod
    def c_to_f(celsius: float) -> float:
        return (float(celsius) * 9.0 / 5.0) + 32.0

    @staticmethod
    def round_half_up_int(x: float) -> int:
        return int(math.floor(float(x) + 0.5 + 1e-12))

    @classmethod
    def fmh1_round_whole_c(cls, celsius: float) -> Tuple[int, str, bool]:
        """
        Applies Federal Meteorological Handbook No. 1 (FMH-1 Ch. 10) warmer-whole-degree
        rounding (`floor(c + 0.5)`), flagging sub-zero temperatures in `[-0.5, 0.0)` as `M00`.
        """
        c_val = float(celsius)
        rounded = int(math.floor(c_val + 0.5 + 1e-12))
        is_m00 = c_val < 0.0 and rounded == 0
        if is_m00:
            code = "M00"
        elif rounded < 0:
            code = f"M{abs(rounded):02d}"
        else:
            code = f"{rounded:02d}"
        return rounded, code, is_m00

    @staticmethod
    def nws_fcf_artifact_f(true_temp_f: int) -> int:
        """
        Computes the NWS 5-minute `F -> whole C -> F` double-rounding shift
        (`displayed_f - true_temp_f`, e.g., `+1` when `69°F` displays as `70°F`).
        """
        tf = int(true_temp_f)
        return AsosRunningMaxWeatherEngine.nws_5min_fcf_forward(tf) - tf

    @classmethod
    def decode_metar(
        cls,
        raw_metar: str,
        observed_ts_ms: int,
        published_ts_ms: Optional[int] = None,
        pair_id: str = "*",
        remaining_peak_mean_f: Optional[float] = None,
        remaining_peak_sd_f: float = 1.8,
    ) -> Dict[str, Any]:
        """Parses a raw ICAO `METAR` or `SPECI` string into exact °C/°F metrics."""
        obs_ms, pub_ms, _ = clamp_zero_lookahead(observed_ts_ms, published_ts_ms)
        text = raw_metar.strip()
        parts = _RMK_SPLIT_RE.split(text, maxsplit=1)
        main_body = parts[0]
        remarks = parts[1] if len(parts) > 1 else ""

        hdr_m = _METAR_HEADER_RE.match(main_body)
        if hdr_m:
            report_type = hdr_m.group(1) or ("SPECI" if "SPECI" in main_body.split()[:2] else "METAR")
            station_id = hdr_m.group(2)
            obs_day: Optional[int] = int(hdr_m.group(3))
            obs_hour_z: Optional[int] = int(hdr_m.group(4))
            obs_min_z: Optional[int] = int(hdr_m.group(5))
        else:
            report_type = "SPECI" if re.search(r"\bSPECI\b", main_body) else "METAR"
            st_m = _DSM_STATION_RE.search(main_body)
            station_id = st_m.group(1) if st_m and st_m.group(1) not in ("METAR", "SPECI") else ""
            obs_day = None
            obs_hour_z = None
            obs_min_z = None

        is_auto = bool(re.search(r"\bAUTO\b", main_body))
        is_cor = bool(re.search(r"\bCOR\b", main_body))

        body_temp_c: Optional[int] = None
        body_dewpoint_c: Optional[int] = None
        main_temp_is_subzero_m00 = False
        body_td_is_subzero_m00 = False

        bm = _BODY_TEMP_RE.search(main_body)
        if bm:
            body_temp_c, main_temp_is_subzero_m00 = _decode_body_whole_c(bm.group(1))
            td_tok = bm.group(2)
            if td_tok and td_tok != "//":
                body_dewpoint_c, body_td_is_subzero_m00 = _decode_body_whole_c(td_tok)

        t_temp_c: Optional[float] = None
        t_dewpoint_c: Optional[float] = None
        has_t_group = False
        tm = _RMK_T_GROUP_RE.search(remarks)
        if tm:
            has_t_group = True
            t_temp_c = _decode_signed_tenths_c(tm.group(1), tm.group(2))
            if tm.group(3) is not None and tm.group(4) is not None:
                t_dewpoint_c = _decode_signed_tenths_c(tm.group(3), tm.group(4))

        max_6h_c: Optional[float] = None
        has_1s_group = False
        m1 = _RMK_6H_MAX_RE.search(remarks)
        if m1:
            has_1s_group = True
            max_6h_c = _decode_signed_tenths_c(m1.group(1), m1.group(2))

        min_6h_c: Optional[float] = None
        m2 = _RMK_6H_MIN_RE.search(remarks)
        if m2:
            min_6h_c = _decode_signed_tenths_c(m2.group(1), m2.group(2))

        max_24h_c: Optional[float] = None
        min_24h_c: Optional[float] = None
        m4 = _RMK_24H_MAXMIN_RE.search(remarks)
        if m4:
            max_24h_c = _decode_signed_tenths_c(m4.group(1), m4.group(2))
            min_24h_c = _decode_signed_tenths_c(m4.group(3), m4.group(4))

        temp_c: Optional[float] = (
            t_temp_c if t_temp_c is not None else (float(body_temp_c) if body_temp_c is not None else None)
        )
        dewpoint_c: Optional[float] = (
            t_dewpoint_c
            if t_dewpoint_c is not None
            else (float(body_dewpoint_c) if body_dewpoint_c is not None else None)
        )

        temp_f: Optional[float] = cls.c_to_f(temp_c) if temp_c is not None else None
        temp_f_int: Optional[int] = cls.round_half_up_int(temp_f) if temp_f is not None else None
        dewpoint_f: Optional[float] = cls.c_to_f(dewpoint_c) if dewpoint_c is not None else None

        c_candidates = [v for v in (temp_c, max_6h_c) if v is not None]
        running_high_c: Optional[float] = max(c_candidates) if c_candidates else None
        exact_running_high_f: Optional[int] = (
            cls.round_half_up_int(cls.c_to_f(running_high_c)) if running_high_c is not None else None
        )

        max_6h_f: Optional[float] = cls.c_to_f(max_6h_c) if max_6h_c is not None else None
        min_6h_f: Optional[float] = cls.c_to_f(min_6h_c) if min_6h_c is not None else None
        max_24h_f: Optional[float] = cls.c_to_f(max_24h_c) if max_24h_c is not None else None
        min_24h_f: Optional[float] = cls.c_to_f(min_24h_c) if min_24h_c is not None else None

        fcf_displayed_f: Optional[int] = (
            AsosRunningMaxWeatherEngine.nws_5min_fcf_forward(temp_f_int)
            if temp_f_int is not None
            else None
        )
        fcf_delta: int = (
            (fcf_displayed_f - temp_f_int)
            if (fcf_displayed_f is not None and temp_f_int is not None)
            else 0
        )

        fmh1_code: Optional[str] = None
        if temp_c is not None:
            _, fmh1_code, fmh1_m00 = cls.fmh1_round_whole_c(temp_c)
            if not bm and fmh1_m00:
                main_temp_is_subzero_m00 = True

        rem_mean = (
            float(remaining_peak_mean_f)
            if remaining_peak_mean_f is not None
            else (float(exact_running_high_f) - 1.5 if exact_running_high_f is not None else 0.0)
        )

        return {
            "station_id": station_id,
            "report_type": report_type,
            "obs_day": obs_day,
            "obs_hour_z": obs_hour_z,
            "obs_min_z": obs_min_z,
            "is_auto": is_auto,
            "is_cor": is_cor,
            "body_temp_c": body_temp_c,
            "body_dewpoint_c": body_dewpoint_c,
            "main_temp_is_subzero_m00": main_temp_is_subzero_m00,
            "body_td_is_subzero_m00": body_td_is_subzero_m00,
            "fmh1_body_code": fmh1_code,
            "temp_c": temp_c,
            "dewpoint_c": dewpoint_c,
            "max_6h_c": max_6h_c,
            "min_6h_c": min_6h_c,
            "max_24h_c": max_24h_c,
            "min_24h_c": min_24h_c,
            "temp_f": round(temp_f, 4) if temp_f is not None else None,
            "temp_f_rounded": temp_f_int,
            "f_rounded_int": temp_f_int,
            "dewpoint_f": round(dewpoint_f, 4) if dewpoint_f is not None else None,
            "max_6h_f": round(max_6h_f, 4) if max_6h_f is not None else None,
            "min_6h_f": round(min_6h_f, 4) if min_6h_f is not None else None,
            "max_24h_f": round(max_24h_f, 4) if max_24h_f is not None else None,
            "min_24h_f": round(min_24h_f, 4) if min_24h_f is not None else None,
            "exact_running_high_f": exact_running_high_f,
            "fcf_displayed_f": fcf_displayed_f,
            "nws_fcf_artifact_f": fcf_displayed_f,
            "nws_fcf_delta_f": fcf_delta,
            "has_t_group": has_t_group,
            "has_1s_group": has_1s_group,
            "remaining_peak_mean_f": rem_mean,
            "remaining_peak_sd_f": max(0.1, float(remaining_peak_sd_f)),
            "observed_ts_ms": obs_ms,
            "published_ts_ms": pub_ms,
            "pair_id": pair_id,
            "raw_metar": text,
        }

    @classmethod
    def decode_dsm(
        cls,
        raw_dsm: str,
        observed_ts_ms: Optional[int] = None,
        published_ts_ms: Optional[int] = None,
        pair_id: str = "*",
        remaining_peak_mean_f: Optional[float] = None,
        remaining_peak_sd_f: float = 1.8,
    ) -> Dict[str, Any]:
        """Parses an NWS/IEM Daily Summary Message (`DSM`) into daily max/min °F."""
        obs_ms_in = int(observed_ts_ms) if observed_ts_ms is not None else int(time.time() * 1000)
        obs_ms, pub_ms, _ = clamp_zero_lookahead(obs_ms_in, published_ts_ms)
        text = raw_dsm.strip()

        wm = _DSM_WIRE_RE.search(text)
        if wm:
            station_id = wm.group(1)
            dsm_time_lst = wm.group(2)
            dsm_date_dd_mm = wm.group(3)
            max_temp_f: Optional[int] = int(wm.group(4))
            max_time_lst = wm.group(5)
            min_temp_f: Optional[int] = int(wm.group(6))
            min_time_lst = wm.group(7)
        else:
            st_m = _DSM_STATION_RE.search(text)
            station_id = st_m.group(1) if st_m else ""
            dsm_time_lst = ""
            dsm_date_dd_mm = ""
            mx_m = _DSM_TEXT_MAX_RE.search(text)
            mn_m = _DSM_TEXT_MIN_RE.search(text)
            max_temp_f = int(mx_m.group(1)) if mx_m else None
            max_time_lst = (mx_m.group(2) or "") if mx_m else ""
            min_temp_f = int(mn_m.group(1)) if mn_m else None
            min_time_lst = (mn_m.group(2) or "") if mn_m else ""

        rem_mean = (
            float(remaining_peak_mean_f)
            if remaining_peak_mean_f is not None
            else (float(max_temp_f) - 1.5 if max_temp_f is not None else 0.0)
        )

        return {
            "station_id": station_id,
            "report_type": "DSM",
            "dsm_time_lst": dsm_time_lst,
            "dsm_date_dd_mm": dsm_date_dd_mm,
            "max_temp_f": max_temp_f,
            "max_time_lst": max_time_lst,
            "min_temp_f": min_temp_f,
            "min_time_lst": min_time_lst,
            "exact_running_high_f": max_temp_f,
            "remaining_peak_mean_f": rem_mean,
            "remaining_peak_sd_f": max(0.1, float(remaining_peak_sd_f)),
            "observed_ts_ms": obs_ms,
            "published_ts_ms": pub_ms,
            "pair_id": pair_id,
            "raw_dsm": text,
        }

    @classmethod
    def to_telemetry_events(
        cls,
        decoded: Optional[Dict[str, Any]] = None,
        pair_id: Optional[str] = None,
        recv_ns: Optional[int] = None,
        emit_nws_5min_mirror: bool = False,
        raw_metar: Optional[str] = None,
        raw_dsm: Optional[str] = None,
        observed_ts_ms: Optional[int] = None,
        published_ts_ms: Optional[int] = None,
        remaining_peak_mean_f: Optional[float] = None,
        remaining_peak_sd_f: float = 1.8,
    ) -> List[TelemetryEvent]:
        """
        Converts a `decode_metar` / `decode_dsm` result (or raw `raw_metar` / `raw_dsm` string)
        into zero-lookahead `TelemetryEvent`s:
          * Tenth-°C METAR (`T`-group / `1sTTT`) or `DSM` -> `source="ASOS_METAR"`
            carrying `exact_running_high_f`.
          * Whole-°C-only METAR (or when `emit_nws_5min_mirror=True`) -> `source="NWS_5MIN"`
            carrying `displayed_temp_f` so `Pod4WeatherAsosStrategy` uses the safe
            `min(nws_5min_possible_true_temps_f)` lower bound instead of overstating high.
        """
        if decoded is None:
            eff_pid = pair_id if pair_id is not None else "*"
            if raw_metar is not None:
                obs_in = int(observed_ts_ms) if observed_ts_ms is not None else int(time.time() * 1000)
                decoded = cls.decode_metar(
                    raw_metar,
                    observed_ts_ms=obs_in,
                    published_ts_ms=published_ts_ms,
                    pair_id=eff_pid,
                    remaining_peak_mean_f=remaining_peak_mean_f,
                    remaining_peak_sd_f=remaining_peak_sd_f,
                )
            elif raw_dsm is not None:
                decoded = cls.decode_dsm(
                    raw_dsm,
                    observed_ts_ms=observed_ts_ms,
                    published_ts_ms=published_ts_ms,
                    pair_id=eff_pid,
                    remaining_peak_mean_f=remaining_peak_mean_f,
                    remaining_peak_sd_f=remaining_peak_sd_f,
                )
            else:
                raise ValueError("to_telemetry_events requires either `decoded`, `raw_metar`, or `raw_dsm`")

        pid = pair_id if pair_id is not None else str(decoded.get("pair_id", "*"))
        obs_ms = int(decoded["observed_ts_ms"])
        pub_ms = int(decoded.get("published_ts_ms", obs_ms))
        events: List[TelemetryEvent] = []

        is_dsm = decoded.get("report_type") == "DSM" or (
            "max_temp_f" in decoded and decoded.get("max_temp_f") is not None
        )
        has_exact_asos = bool(
            is_dsm or decoded.get("has_t_group") or decoded.get("has_1s_group")
        )
        exact_high = decoded.get("exact_running_high_f")

        if has_exact_asos and exact_high is not None:
            events.append(
                build_telemetry_event(
                    pair_id=pid,
                    source="ASOS_METAR",
                    observed_ts_ms=obs_ms,
                    published_ts_ms=pub_ms,
                    recv_ns=recv_ns,
                    payload={
                        "station_id": decoded.get("station_id", ""),
                        "report_type": decoded.get("report_type", "METAR"),
                        "exact_running_high_f": int(exact_high),
                        "remaining_peak_mean_f": float(
                            decoded.get("remaining_peak_mean_f", float(exact_high) - 1.5)
                        ),
                        "remaining_peak_sd_f": float(decoded.get("remaining_peak_sd_f", 1.8)),
                        "temp_c": decoded.get("temp_c"),
                        "temp_f": decoded.get("temp_f"),
                        "max_6h_c": decoded.get("max_6h_c"),
                        "min_6h_c": decoded.get("min_6h_c"),
                        "max_24h_c": decoded.get("max_24h_c"),
                        "min_24h_c": decoded.get("min_24h_c"),
                        "main_temp_is_subzero_m00": bool(
                            decoded.get("main_temp_is_subzero_m00", False)
                        ),
                        "nws_fcf_artifact_f": int(decoded.get("nws_fcf_artifact_f") or 0),
                        "nws_fcf_delta_f": int(decoded.get("nws_fcf_delta_f") or 0),
                    },
                )
            )

        if (not has_exact_asos or emit_nws_5min_mirror) and not is_dsm:
            disp_f = decoded.get("fcf_displayed_f")
            if disp_f is None and exact_high is not None:
                disp_f = AsosRunningMaxWeatherEngine.nws_5min_fcf_forward(int(exact_high))
            if disp_f is not None:
                disp_int = int(disp_f)
                pre_image = list(
                    AsosRunningMaxWeatherEngine.nws_5min_possible_true_temps_f(disp_int)
                )
                events.append(
                    build_telemetry_event(
                        pair_id=pid,
                        source="NWS_5MIN",
                        observed_ts_ms=obs_ms,
                        published_ts_ms=pub_ms,
                        recv_ns=recv_ns,
                        payload={
                            "station_id": decoded.get("station_id", ""),
                            "displayed_temp_f": disp_int,
                            "possible_true_temps_f": pre_image,
                            "remaining_peak_mean_f": float(
                                decoded.get("remaining_peak_mean_f", float(disp_int) - 1.5)
                            ),
                            "remaining_peak_sd_f": float(decoded.get("remaining_peak_sd_f", 1.8)),
                            "nws_fcf_artifact_f": int(decoded.get("nws_fcf_artifact_f") or 0),
                            "nws_fcf_delta_f": int(decoded.get("nws_fcf_delta_f") or 0),
                        },
                    )
                )

        return events


# ══════════════════════════════════════════════════════════════════════════════
# 3. 15M CRYPTO SPOT + PERP + 1HZ SYNTHETIC BRTI AGGREGATOR (`Pod5`)
# ══════════════════════════════════════════════════════════════════════════════


class SyntheticBrtiAggregator:
    """
    Aggregates Coinbase Spot L2/ticker books and Binance USDS-M Perpetual BBO/aggTrades
    into a 1Hz CF BRTI-proxy curve, Stoikov Spot/Perp OBI microprice, and Barndorff-Nielsen
    & Shephard `RBV`/`RJ` volatility for `Pod5TwapAndLadderLagStrategy` and
    `Btc15mExactKernelPricer`.
    """

    def __init__(
        self,
        symbol: str = "BTC-USD",
        spacing_btc: float = 1.0,
        max_deviation_pct: float = 0.005,
        decay_lambda: float = 0.10,
        max_history_sec: int = 120,
    ) -> None:
        self.symbol = symbol
        self.spacing_btc = max(0.01, float(spacing_btc))
        self.max_deviation_pct = max(1e-5, float(max_deviation_pct))
        self.decay_lambda = max(1e-4, float(decay_lambda))
        self.max_history_sec = max(10, int(max_history_sec))

        # Per-exchange spot books: {exchange: (bids_dict, asks_dict)}
        self.spot_books: Dict[str, Tuple[Dict[float, float], Dict[float, float]]] = {}
        self.spot_bbo: Dict[str, Tuple[float, float, float, float]] = {}

        # Perp BBO / OBI / signed trade flow state
        self.perp_bid: Optional[float] = None
        self.perp_ask: Optional[float] = None
        self.perp_bid_size: float = 0.0
        self.perp_ask_size: float = 0.0
        self.perp_mid: Optional[float] = None
        self.perp_obi_signed: float = 0.0
        self.perp_last_trade_price: Optional[float] = None
        self.perp_last_trade_qty: float = 0.0
        self.perp_last_taker_side: Optional[str] = None
        self.perp_signed_trade_flow: float = 0.0

        self.last_spot_ts_ms: int = 0
        self.last_perp_ts_ms: int = 0
        self.brti_ticks_ns: List[Tuple[int, float]] = []

    @staticmethod
    def parse_coinbase_frame(
        raw: Union[str, Dict[str, Any]],
        fallback_ts_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Stateless parser for Coinbase Exchange (`snapshot`, `l2update`, `ticker`) & CDP frames."""
        msg = json.loads(raw) if isinstance(raw, str) else dict(raw)
        fb = fallback_ts_ms if fallback_ts_ms is not None else int(time.time() * 1000)

        # CDP Advanced Trade envelope: {"channel": "ticker", "timestamp": ..., "events": [{"tickers": [...]}]}
        if msg.get("channel") == "ticker" and isinstance(msg.get("events"), list):
            obs_ms = _parse_oracle_ts_ms(msg.get("timestamp"), fallback_ms=fb)
            tickers_out: List[Dict[str, Any]] = []
            for ev in msg["events"]:
                if not isinstance(ev, dict):
                    continue
                for t in ev.get("tickers", []):
                    if not isinstance(t, dict):
                        continue
                    tickers_out.append(
                        {
                            "product_id": str(t.get("product_id", "")),
                            "price": _safe_finite_float(t.get("price"), 0.0) or 0.0,
                            "best_bid": _safe_finite_float(t.get("best_bid"), 0.0) or 0.0,
                            "best_ask": _safe_finite_float(t.get("best_ask"), 0.0) or 0.0,
                            "best_bid_size": _safe_finite_float(t.get("best_bid_quantity"), 1.0) or 1.0,
                            "best_ask_size": _safe_finite_float(t.get("best_ask_quantity"), 1.0) or 1.0,
                        }
                    )
            first = tickers_out[0] if tickers_out else {}
            return {
                "venue": "coinbase",
                "type": "ticker",
                "product_id": first.get("product_id", ""),
                "price": first.get("price", 0.0),
                "best_bid": first.get("best_bid", 0.0),
                "best_ask": first.get("best_ask", 0.0),
                "best_bid_size": first.get("best_bid_size", 1.0),
                "best_ask_size": first.get("best_ask_size", 1.0),
                "observed_ts_ms": obs_ms,
            }

        mtype = str(msg.get("type", "")).lower()
        obs_ms = _parse_oracle_ts_ms(
            msg.get("time") if msg.get("time") is not None else (msg.get("ts_ms") or msg.get("ts")),
            fallback_ms=fb,
        )
        product_id = str(msg.get("product_id", ""))

        if mtype == "snapshot":
            bids: List[Tuple[float, float]] = []
            for lvl in msg.get("bids", []):
                if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                    continue
                px = _safe_finite_float(lvl[0])
                sz = _safe_finite_float(lvl[1])
                if px is not None and px > 0.0 and sz is not None and sz > 0.0:
                    bids.append((px, sz))
            asks: List[Tuple[float, float]] = []
            for lvl in msg.get("asks", []):
                if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                    continue
                px = _safe_finite_float(lvl[0])
                sz = _safe_finite_float(lvl[1])
                if px is not None and px > 0.0 and sz is not None and sz > 0.0:
                    asks.append((px, sz))
            return {
                "venue": "coinbase",
                "type": "snapshot",
                "product_id": product_id,
                "bids": bids,
                "asks": asks,
                "observed_ts_ms": obs_ms,
            }

        if mtype == "l2update":
            normalized_changes: List[Dict[str, Any]] = []
            for ch in msg.get("changes", []):
                if not isinstance(ch, (list, tuple)) or len(ch) < 3:
                    continue
                side_raw, px_raw, sz_raw = ch[0], ch[1], ch[2]
                side = "BID" if str(side_raw).lower() in ("buy", "bid") else "ASK"
                px = _safe_finite_float(px_raw)
                sz_str = str(sz_raw).strip()
                sz = _safe_finite_float(sz_str)
                if px is None or px <= 0.0 or sz is None:
                    continue
                is_delete = sz_str == "0" or sz <= 0.0
                normalized_changes.append(
                    {
                        "side": side,
                        "price": px,
                        "size": 0.0 if is_delete else sz,
                        "delete": is_delete,
                    }
                )
            return {
                "venue": "coinbase",
                "type": "l2update",
                "product_id": product_id,
                "changes": normalized_changes,
                "observed_ts_ms": obs_ms,
            }

        if mtype == "ticker":
            best_bid = _safe_finite_float(msg.get("best_bid"), 0.0) or 0.0
            best_ask = _safe_finite_float(msg.get("best_ask"), 0.0) or 0.0
            price_parsed = _safe_finite_float(msg.get("price"), 0.0) or 0.0
            price = price_parsed if price_parsed > 0.0 else (
                0.5 * (best_bid + best_ask) if best_bid > 0.0 and best_ask > 0.0 else 0.0
            )
            b_sz = _safe_finite_float(msg.get("best_bid_size"), 1.0)
            a_sz = _safe_finite_float(msg.get("best_ask_size"), 1.0)
            l_sz = _safe_finite_float(msg.get("last_size"), 0.0)
            return {
                "venue": "coinbase",
                "type": "ticker",
                "product_id": product_id,
                "price": price,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "best_bid_size": b_sz if (b_sz is not None and b_sz > 0.0) else 1.0,
                "best_ask_size": a_sz if (a_sz is not None and a_sz > 0.0) else 1.0,
                "side": str(msg.get("side", "")).upper(),
                "last_size": l_sz if (l_sz is not None and l_sz >= 0.0) else 0.0,
                "observed_ts_ms": obs_ms,
            }

        return {
            "venue": "coinbase",
            "type": mtype or "unknown",
            "product_id": product_id,
            "observed_ts_ms": obs_ms,
        }

    def normalize_coinbase_frame(
        self,
        raw: Union[str, Dict[str, Any]],
        fallback_ts_ms: Optional[int] = None,
        exchange: str = "coinbase",
    ) -> Dict[str, Any]:
        """Normalizes a Coinbase WS frame and mutates the aggregator's spot book state."""
        parsed = self.parse_coinbase_frame(raw, fallback_ts_ms=fallback_ts_ms)
        self.last_spot_ts_ms = max(self.last_spot_ts_ms, int(parsed["observed_ts_ms"]))
        ftype = parsed["type"]

        if ftype == "snapshot":
            bids_map = {float(px): float(sz) for px, sz in parsed["bids"] if sz > 0.0}
            asks_map = {float(px): float(sz) for px, sz in parsed["asks"] if sz > 0.0}
            self.spot_books[exchange] = (bids_map, asks_map)
        elif ftype == "l2update":
            bids_map, asks_map = self.spot_books.setdefault(exchange, ({}, {}))
            for ch in parsed["changes"]:
                target = bids_map if ch["side"] == "BID" else asks_map
                px = float(ch["price"])
                sz = float(ch["size"])
                if not (math.isfinite(px) and math.isfinite(sz) and px > 0.0):
                    continue
                if ch["delete"] or sz <= 0.0:
                    target.pop(px, None)
                else:
                    target[px] = sz
            if len(bids_map) > 2_500:
                for k_drop in sorted(bids_map.keys())[:-2_000]:
                    bids_map.pop(k_drop, None)
            if len(asks_map) > 2_500:
                for k_drop in sorted(asks_map.keys())[2_000:]:
                    asks_map.pop(k_drop, None)
        elif ftype == "ticker":
            bid = float(parsed.get("best_bid", 0.0))
            ask = float(parsed.get("best_ask", 0.0))
            if bid > 0.0 and ask > 0.0:
                self.spot_bbo[exchange] = (
                    bid,
                    ask,
                    float(parsed.get("best_bid_size", 1.0)),
                    float(parsed.get("best_ask_size", 1.0)),
                )

        if ftype in ("snapshot", "l2update"):
            bids_map, asks_map = self.spot_books.get(exchange, ({}, {}))
            best_bid = max(bids_map.keys()) if bids_map else None
            best_ask = min(asks_map.keys()) if asks_map else None
            if best_bid is not None:
                parsed["best_bid"] = best_bid
                parsed["best_bid_size"] = float(bids_map[best_bid])
            if best_ask is not None:
                parsed["best_ask"] = best_ask
                parsed["best_ask_size"] = float(asks_map[best_ask])
            if best_bid is not None and best_ask is not None:
                self.spot_bbo[exchange] = (
                    best_bid,
                    best_ask,
                    float(bids_map[best_bid]),
                    float(asks_map[best_ask]),
                )
            else:
                self.spot_bbo.pop(exchange, None)

        return parsed

    @staticmethod
    def parse_binance_perp_frame(
        raw: Union[str, Dict[str, Any]],
        fallback_ts_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Stateless parser for Binance USDS-M Perp WS frames (`bookTicker`, `aggTrade`).
        In `aggTrade`, `m == True` indicates buyer is the passive maker => seller-initiated
        market taker (`taker_side = "SELL"`, `sign = -1`).
        """
        msg = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if "data" in msg and isinstance(msg["data"], dict):
            msg = dict(msg["data"])
        fb = fallback_ts_ms if fallback_ts_ms is not None else int(time.time() * 1000)

        etype = msg.get("e")
        ts_raw = msg.get("T") if msg.get("T") is not None else msg.get("E")
        obs_ms = _parse_oracle_ts_ms(ts_raw, fallback_ms=fb)
        symbol = str(msg.get("s", ""))

        if etype == "bookTicker" or (
            etype is None and all(k in msg for k in ("b", "B", "a", "A"))
        ):
            bid = _safe_finite_float(msg.get("b"))
            bid_qty = _safe_finite_float(msg.get("B"))
            ask = _safe_finite_float(msg.get("a"))
            ask_qty = _safe_finite_float(msg.get("A"))
            if (
                bid is None
                or ask is None
                or bid_qty is None
                or ask_qty is None
                or bid <= 0.0
                or ask <= 0.0
                or bid_qty < 0.0
                or ask_qty < 0.0
            ):
                return {
                    "venue": "binance_perp",
                    "type": "unknown",
                    "symbol": symbol,
                    "observed_ts_ms": obs_ms,
                }
            perp_mid = 0.5 * (bid + ask)
            perp_obi_signed = (bid_qty - ask_qty) / max(1e-9, bid_qty + ask_qty)
            return {
                "venue": "binance_perp",
                "type": "bookTicker",
                "symbol": symbol,
                "bid": bid,
                "bid_qty": bid_qty,
                "ask": ask,
                "ask_qty": ask_qty,
                "perp_mid": perp_mid,
                "perp_obi_signed": perp_obi_signed,
                "observed_ts_ms": obs_ms,
            }

        if etype == "aggTrade":
            price = _safe_finite_float(msg.get("p"))
            qty = _safe_finite_float(msg.get("q"))
            if price is None or qty is None or price <= 0.0 or qty <= 0.0:
                return {
                    "venue": "binance_perp",
                    "type": "unknown",
                    "symbol": symbol,
                    "observed_ts_ms": obs_ms,
                }
            is_buyer_maker = bool(msg.get("m", False))
            sign = -1 if is_buyer_maker else 1
            taker_side = "SELL" if is_buyer_maker else "BUY"
            return {
                "venue": "binance_perp",
                "type": "aggTrade",
                "symbol": symbol,
                "agg_trade_id": int(msg.get("a", 0) or 0),
                "price": price,
                "qty": qty,
                "size": qty,
                "is_buyer_maker": is_buyer_maker,
                "sign": sign,
                "taker_side": taker_side,
                "signed_qty": float(sign) * qty,
                "observed_ts_ms": obs_ms,
            }

        return {
            "venue": "binance_perp",
            "type": str(etype or "unknown"),
            "symbol": symbol,
            "observed_ts_ms": obs_ms,
        }

    def normalize_binance_perp_frame(
        self,
        raw: Union[str, Dict[str, Any]],
        fallback_ts_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Normalizes a Binance USDS-M Perp WS frame and mutates perp OBI / flow state."""
        parsed = self.parse_binance_perp_frame(raw, fallback_ts_ms=fallback_ts_ms)
        self.last_perp_ts_ms = max(self.last_perp_ts_ms, int(parsed["observed_ts_ms"]))
        ftype = parsed["type"]

        if ftype == "bookTicker":
            self.perp_bid = float(parsed["bid"])
            self.perp_ask = float(parsed["ask"])
            self.perp_bid_size = float(parsed["bid_qty"])
            self.perp_ask_size = float(parsed["ask_qty"])
            self.perp_mid = float(parsed["perp_mid"])
            self.perp_obi_signed = float(parsed["perp_obi_signed"])
        elif ftype == "aggTrade":
            self.perp_last_trade_price = float(parsed["price"])
            self.perp_last_trade_qty = float(parsed["qty"])
            self.perp_last_taker_side = str(parsed["taker_side"])
            self.perp_signed_trade_flow += float(parsed["signed_qty"])

        return parsed

    @staticmethod
    def _volume_curve_price(levels: List[Tuple[float, float]], target_vol: float) -> float:
        """Evaluates step-function cumulative volume price curve `bidPV(v)` / `askPV(v)`."""
        cum = 0.0
        for px, sz in levels:
            cum += sz
            if cum + 1e-12 >= target_vol:
                return px
        return levels[-1][0]

    def has_two_sided_spot(self) -> bool:
        """Returns True when consolidated spot books/BBO provide at least one bid and one ask."""
        has_l2_bid = any(any(sz > 0.0 for sz in bids.values()) for bids, _ in self.spot_books.values())
        has_l2_ask = any(any(sz > 0.0 for sz in asks.values()) for _, asks in self.spot_books.values())
        if has_l2_bid and has_l2_ask:
            return True
        has_bbo_bid = any(b > 0.0 for b, _, _, _ in self.spot_bbo.values())
        has_bbo_ask = any(a > 0.0 for _, a, _, _ in self.spot_bbo.values())
        return (has_l2_bid or has_bbo_bid) and (has_l2_ask or has_bbo_ask)

    def compute_brti_proxy_tick(
        self,
        observed_ts_ms: Optional[int] = None,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
        *,
        spot_quotes: Optional[Sequence[Any]] = None,
        perp_mid: Optional[float] = None,
        perp_obi_signed: Optional[float] = None,
        ts_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Computes a 1Hz CF BRTI-proxy tick across consolidated spot books:
          1. Merges constituent spot bids/asks across `spot_books`, `spot_bbo` (for exchanges
             not already represented in `spot_books`), and any explicit `spot_quotes`, excluding
             outlier quotes deviating `> max_deviation_pct` from median mid.
          2. Evaluates `bidPV(v)` and `askPV(v)` at `v = k * spacing_btc` (`1 BTC` default),
             filtering to utilized depth `v_bar = max({v : midSV(v) <= max_deviation_pct} U {s})`,
             and weighting `midPV(v)` by `lambda * exp(-lambda * v) / N_F`.
          3. Computes Stoikov Spot/Perp OBI microprice (`stoikov_perp_spot_microprice`).
          4. Appends to `brti_ticks_ns`, buckets at 1Hz (`bucket_ticks_1hz`), and decomposes
             `RBV`/`RJ` (`decompose_bipower_and_jump_vol`), returning BOTH USD/sqrt(s)
             `sigma_per_sqrt_sec` and dimensionless `cont_sigma_per_sqrt_sec`.
        """
        # Collect per-source book/quote entries: (mid, spread_rel, bids_dict, asks_dict)
        sources: List[Tuple[float, float, Dict[float, float], Dict[float, float]]] = []
        for bids_map, asks_map in self.spot_books.values():
            pos_bids = {float(px): float(sz) for px, sz in bids_map.items() if sz > 0.0}
            pos_asks = {float(px): float(sz) for px, sz in asks_map.items() if sz > 0.0}
            if pos_bids and pos_asks:
                b0 = max(pos_bids.keys())
                a0 = min(pos_asks.keys())
                mid = 0.5 * (b0 + a0)
                if mid > 0.0:
                    sources.append((mid, (a0 - b0) / mid, pos_bids, pos_asks))

        for exch, (b0, a0, b_sz, a_sz) in self.spot_bbo.items():
            ex_books = self.spot_books.get(exch)
            has_full_ex_book = bool(ex_books and ex_books[0] and ex_books[1])
            if not has_full_ex_book and b0 > 0.0 and a0 > 0.0 and b_sz > 0.0 and a_sz > 0.0:
                mid = 0.5 * (b0 + a0)
                sources.append((mid, (a0 - b0) / mid, {b0: b_sz}, {a0: a_sz}))

        if spot_quotes is not None:
            for q in spot_quotes:
                b0: Optional[float] = None
                a0: Optional[float] = None
                b_sz_q: Optional[float] = 1.0
                a_sz_q: Optional[float] = 1.0
                if isinstance(q, dict):
                    b0 = _safe_finite_float(q.get("bid", q.get("best_bid")))
                    a0 = _safe_finite_float(q.get("ask", q.get("best_ask")))
                    b_sz_q = _safe_finite_float(q.get("bid_size", q.get("best_bid_size")), 1.0)
                    a_sz_q = _safe_finite_float(q.get("ask_size", q.get("best_ask_size")), 1.0)
                elif isinstance(q, (list, tuple)) and len(q) >= 4:
                    b0 = _safe_finite_float(q[0])
                    a0 = _safe_finite_float(q[1])
                    b_sz_q = _safe_finite_float(q[2], 1.0)
                    a_sz_q = _safe_finite_float(q[3], 1.0)
                elif isinstance(q, (list, tuple)) and len(q) >= 2:
                    b0 = _safe_finite_float(q[0])
                    a0 = _safe_finite_float(q[1])
                if (
                    b0 is not None
                    and a0 is not None
                    and b_sz_q is not None
                    and a_sz_q is not None
                    and b0 > 0.0
                    and a0 > 0.0
                    and b_sz_q > 0.0
                    and a_sz_q > 0.0
                ):
                    mid = 0.5 * (b0 + a0)
                    sources.append((mid, (a0 - b0) / mid, {b0: b_sz_q}, {a0: a_sz_q}))

        if not sources:
            raise ValueError("No spot order book or BBO data available to compute BRTI proxy")

        tight_sources = [s for s in sources if s[1] <= self.max_deviation_pct]
        pool = tight_sources if tight_sources else sources

        mids_sorted = sorted(s[0] for s in pool)
        n_mids = len(mids_sorted)
        if n_mids % 2 == 1:
            median_mid = mids_sorted[n_mids // 2]
        else:
            median_mid = 0.5 * (mids_sorted[n_mids // 2 - 1] + mids_sorted[n_mids // 2])

        in_band = [
            s
            for s in pool
            if abs(s[0] - median_mid) / max(1e-9, median_mid) <= self.max_deviation_pct
        ]
        selected_sources = in_band if in_band else pool

        merged_bids: Dict[float, float] = {}
        merged_asks: Dict[float, float] = {}
        for _, _, b_map, a_map in selected_sources:
            for px, sz in b_map.items():
                merged_bids[px] = merged_bids.get(px, 0.0) + sz
            for px, sz in a_map.items():
                merged_asks[px] = merged_asks.get(px, 0.0) + sz

        bids_sorted = sorted(merged_bids.items(), key=lambda kv: kv[0], reverse=True)
        asks_sorted = sorted(merged_asks.items(), key=lambda kv: kv[0])

        if not bids_sorted or not asks_sorted:
            raise ValueError("No spot order book or BBO data available to compute BRTI proxy")

        best_bid, best_bid_sz = bids_sorted[0]
        best_ask, best_ask_sz = asks_sorted[0]

        total_bid_vol = sum(sz for _, sz in bids_sorted)
        total_ask_vol = sum(sz for _, sz in asks_sorted)
        max_common_vol = min(total_bid_vol, total_ask_vol)

        s = self.spacing_btc
        if max_common_vol + 1e-12 < s:
            utilized_depth_btc = max_common_vol
            brti_px = 0.5 * (best_bid + best_ask)
        else:
            steps: List[Tuple[float, float, float]] = []
            max_steps = min(500, int(math.floor((max_common_vol + 1e-12) / s)))
            for k in range(1, max_steps + 1):
                v = float(k) * s
                b_pv = self._volume_curve_price(bids_sorted, v)
                a_pv = self._volume_curve_price(asks_sorted, v)
                mid_pv = 0.5 * (b_pv + a_pv)
                mid_sv = (a_pv - b_pv) / max(1e-9, mid_pv)
                steps.append((v, mid_pv, mid_sv))

            within_band = [v for v, _, sv in steps if sv <= self.max_deviation_pct]
            utilized_depth_btc = max(within_band) if within_band else s

            num = 0.0
            den = 0.0
            for v, mid_pv, _ in steps:
                if v <= utilized_depth_btc + 1e-12:
                    w_v = self.decay_lambda * math.exp(-self.decay_lambda * v)
                    num += mid_pv * w_v
                    den += w_v
            brti_px = num / max(1e-12, den)

        eff_perp_mid = perp_mid if perp_mid is not None else self.perp_mid
        eff_perp_obi = float(perp_obi_signed) if perp_obi_signed is not None else self.perp_obi_signed

        obi_microprice = Btc15mExactKernelPricer.stoikov_perp_spot_microprice(
            spot_bid=best_bid,
            spot_ask=best_ask,
            spot_bid_size=best_bid_sz,
            spot_ask_size=best_ask_sz,
            perp_mid=eff_perp_mid,
            perp_obi_signed=eff_perp_obi,
        )

        eff_obs_in = observed_ts_ms if observed_ts_ms is not None else ts_ms
        if eff_obs_in is not None:
            raw_obs_ms = int(eff_obs_in)
        elif max(self.last_spot_ts_ms, self.last_perp_ts_ms) > 0:
            raw_obs_ms = max(self.last_spot_ts_ms, self.last_perp_ts_ms)
        else:
            raw_obs_ms = int(time.time() * 1000)

        obs_ms, pub_ms, r_ns = clamp_zero_lookahead(raw_obs_ms, published_ts_ms, recv_ns)
        self.brti_ticks_ns.append((r_ns, brti_px))
        max_keep = self.max_history_sec * 20
        if len(self.brti_ticks_ns) > max_keep:
            self.brti_ticks_ns = self.brti_ticks_ns[-max_keep:]

        prints_1hz = Btc15mExactKernelPricer.bucket_ticks_1hz(
            self.brti_ticks_ns, max_seconds=self.max_history_sec
        )
        if len(prints_1hz) >= 3:
            decomp = Btc15mExactKernelPricer.decompose_bipower_and_jump_vol(
                prints_1hz, sample_interval_sec=1.0
            )
            cont_sigma = decomp.cont_sigma_per_sqrt_sec
            sigma_usd = brti_px * cont_sigma
            jump_ratio = decomp.jump_share_ratio
            rv_total = decomp.realized_var_per_sec
            bv_continuous = decomp.bipower_cont_var_per_sec
        else:
            cont_sigma = 0.00018
            sigma_usd = brti_px * cont_sigma
            jump_ratio = 0.0
            rv_total = cont_sigma ** 2
            bv_continuous = cont_sigma ** 2

        return {
            "symbol": self.symbol,
            "spot_price": round(brti_px, 4),
            "brti_proxy_price": round(brti_px, 4),
            "best_bid": best_bid,
            "best_ask": best_ask,
            "best_bid_size": best_bid_sz,
            "best_ask_size": best_ask_sz,
            "utilized_depth_btc": round(utilized_depth_btc, 4),
            "obi_microprice": obi_microprice,
            "perp_mid": eff_perp_mid,
            "perp_obi_signed": round(eff_perp_obi, 6),
            "perp_signed_trade_flow": round(self.perp_signed_trade_flow, 6),
            "sigma_per_sqrt_sec": sigma_usd,
            "cont_sigma_per_sqrt_sec": cont_sigma,
            "jump_ratio": jump_ratio,
            "rv_total": rv_total,
            "bv_continuous": bv_continuous,
            "prints_1hz_count": len(prints_1hz),
            "observed_ts_ms": obs_ms,
            "published_ts_ms": pub_ms,
            "recv_ns": r_ns,
        }

    def to_telemetry_event(
        self,
        pair_id: str,
        strike: float,
        observed_ts_ms: Optional[int] = None,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
        reset_window: bool = False,
    ) -> TelemetryEvent:
        """
        Emits `TelemetryEvent(source="CF_BRTI_TICK")` consumable directly by
        `Pod5TwapAndLadderLagStrategy` (`sigma_per_sqrt_sec` in USD/sqrt(s)) and
        `Btc15mExactKernelPricer` (`cont_sigma_per_sqrt_sec` dimensionless).
        """
        tick = self.compute_brti_proxy_tick(
            observed_ts_ms=observed_ts_ms,
            published_ts_ms=published_ts_ms,
            recv_ns=recv_ns,
        )
        return build_telemetry_event(
            pair_id=pair_id,
            source="CF_BRTI_TICK",
            observed_ts_ms=int(tick["observed_ts_ms"]),
            published_ts_ms=int(tick["published_ts_ms"]),
            recv_ns=int(tick["recv_ns"]),
            payload={
                "spot_price": tick["brti_proxy_price"],
                "strike": float(strike),
                "sigma_per_sqrt_sec": tick["sigma_per_sqrt_sec"],
                "cont_sigma_per_sqrt_sec": tick["cont_sigma_per_sqrt_sec"],
                "obi_microprice": tick["obi_microprice"],
                "perp_mid": tick["perp_mid"],
                "perp_obi_signed": tick["perp_obi_signed"],
                "jump_ratio": tick["jump_ratio"],
                "rv_total": tick["rv_total"],
                "bv_continuous": tick["bv_continuous"],
                "utilized_depth_btc": tick["utilized_depth_btc"],
                "prints_1hz_count": tick["prints_1hz_count"],
                "reset_window": bool(reset_window),
            },
        )


# ══════════════════════════════════════════════════════════════════════════════
# 4. EARNINGS TRANSCRIPT & NCAAB RATING/CLOCK NORMALIZERS (`Pod3`, `Pod2`)
# ══════════════════════════════════════════════════════════════════════════════


class TranscriptAndNcaabNormalizer:
    """
    Normalizes earnings-call ASR/SIP transcript chunks (`EARNINGS_TRANSCRIPT` -> `Pod3`)
    and NCAA basketball efficiency/clock snapshots (`NCAAB_RATINGS`, `NCAAB_CLOCK` -> `Pod2`).
    """

    @staticmethod
    def normalize_earnings_transcript_chunk(
        pair_id: str,
        observed_ts_ms: int,
        snippet: str = "",
        *,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
        prepared_remarks_prob: float = 0.38,
        prepared_fraction_elapsed: float = 0.0,
        qa_expected_questions: float = 10.0,
        qa_per_question_prob: float = 0.03,
        qa_questions_elapsed: float = 0.0,
        speaker: str = "",
        section: str = "",
    ) -> TelemetryEvent:
        """Builds a zero-lookahead `EARNINGS_TRANSCRIPT` `TelemetryEvent` for `Pod3`."""
        payload: Dict[str, Any] = {
            "snippet": str(snippet),
            "prepared_remarks_prob": max(0.0, min(0.999, float(prepared_remarks_prob))),
            "prepared_fraction_elapsed": max(0.0, min(1.0, float(prepared_fraction_elapsed))),
            "qa_expected_questions": max(0.0, float(qa_expected_questions)),
            "qa_per_question_prob": max(0.0, min(1.0, float(qa_per_question_prob))),
            "qa_questions_elapsed": max(0.0, float(qa_questions_elapsed)),
        }
        if speaker:
            payload["speaker"] = str(speaker)
        if section:
            payload["section"] = str(section)

        return build_telemetry_event(
            pair_id=pair_id,
            source="EARNINGS_TRANSCRIPT",
            observed_ts_ms=observed_ts_ms,
            published_ts_ms=published_ts_ms,
            recv_ns=recv_ns,
            payload=payload,
        )

    @staticmethod
    def normalize_ncaab_ratings(
        pair_id: str,
        observed_ts_ms: int,
        *,
        days_since_tipoff: int = 14,
        team_a_evanmiya_em: float = 15.0,
        team_a_kenpom_em: float = 12.0,
        team_a_torvik_em: float = 16.0,
        portal_turnover_frac: float = 0.55,
        team_b_adj_oe: float = 108.0,
        team_b_adj_de: float = 99.0,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
    ) -> TelemetryEvent:
        """Builds a zero-lookahead `NCAAB_RATINGS` `TelemetryEvent` for `Pod2`."""
        return build_telemetry_event(
            pair_id=pair_id,
            source="NCAAB_RATINGS",
            observed_ts_ms=observed_ts_ms,
            published_ts_ms=published_ts_ms,
            recv_ns=recv_ns,
            payload={
                "days_since_tipoff": max(0, int(days_since_tipoff)),
                "team_a_evanmiya_em": float(team_a_evanmiya_em),
                "team_a_kenpom_em": float(team_a_kenpom_em),
                "team_a_torvik_em": float(team_a_torvik_em),
                "portal_turnover_frac": max(0.0, min(1.0, float(portal_turnover_frac))),
                "team_b_adj_oe": float(team_b_adj_oe),
                "team_b_adj_de": float(team_b_adj_de),
            },
        )

    @classmethod
    def normalize_ncaab_ratings_from_dict(
        cls,
        pair_id: str,
        raw: Dict[str, Any],
        observed_ts_ms: int,
        *,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
    ) -> TelemetryEvent:
        """Normalizes raw ratings dicts supporting EvanMiya/KenPom/BartTorvik field aliases."""
        evan_em = raw.get(
            "team_a_evanmiya_em",
            raw.get("evanmiya_bpr", raw.get("evanmiya_em", 15.0)),
        )
        kp_em = raw.get(
            "team_a_kenpom_em",
            raw.get("kenpom_adj_em", raw.get("kenpom_em", 12.0)),
        )
        tv_em = raw.get(
            "team_a_torvik_em",
            raw.get("torvik_barthag_em", raw.get("torvik_em", 16.0)),
        )
        return cls.normalize_ncaab_ratings(
            pair_id=pair_id,
            observed_ts_ms=observed_ts_ms,
            days_since_tipoff=int(raw.get("days_since_tipoff", 14)),
            team_a_evanmiya_em=float(evan_em),
            team_a_kenpom_em=float(kp_em),
            team_a_torvik_em=float(tv_em),
            portal_turnover_frac=float(
                raw.get("portal_turnover_frac", raw.get("portal_minutes_turnover_frac", 0.55))
            ),
            team_b_adj_oe=float(raw.get("team_b_adj_oe", raw.get("adj_oe_b", 108.0))),
            team_b_adj_de=float(raw.get("team_b_adj_de", raw.get("adj_de_b", 99.0))),
            published_ts_ms=published_ts_ms,
            recv_ns=recv_ns,
        )

    @staticmethod
    def normalize_ncaab_clock(
        pair_id: str,
        observed_ts_ms: int,
        *,
        minutes_remaining: Optional[float] = None,
        lead_a: Optional[float] = None,
        score_a: Optional[float] = None,
        score_b: Optional[float] = None,
        period: Optional[int] = None,
        clock_str: Optional[str] = None,
        published_ts_ms: Optional[int] = None,
        recv_ns: Optional[int] = None,
    ) -> TelemetryEvent:
        """
        Builds a zero-lookahead `NCAAB_CLOCK` `TelemetryEvent` for `Pod2`.
        Derives `minutes_remaining` from `(period, clock_str)` and `lead_a` from
        `(score_a, score_b)` when not passed explicitly.
        """
        if minutes_remaining is None:
            rem_in_period = 20.0
            if clock_str:
                s_clk = str(clock_str).strip()
                parts = s_clk.split(":")
                if len(parts) == 2:
                    rem_in_period = float(parts[0]) + float(parts[1]) / 60.0
                elif "." in s_clk:
                    rem_in_period = float(s_clk) / 60.0
                else:
                    rem_in_period = float(s_clk)
            if period is not None and int(period) == 1:
                mins_rem = 20.0 + rem_in_period
            else:
                mins_rem = rem_in_period
        else:
            mins_rem = float(minutes_remaining)

        if lead_a is None:
            if score_a is not None and score_b is not None:
                eff_lead = float(score_a) - float(score_b)
            else:
                eff_lead = 0.0
        else:
            eff_lead = float(lead_a)

        return build_telemetry_event(
            pair_id=pair_id,
            source="NCAAB_CLOCK",
            observed_ts_ms=observed_ts_ms,
            published_ts_ms=published_ts_ms,
            recv_ns=recv_ns,
            payload={
                "minutes_remaining": max(0.0, mins_rem),
                "lead_a": eff_lead,
            },
        )


# ══════════════════════════════════════════════════════════════════════════════
# 5. KEYLESS PUBLIC UPSTREAM PARSERS & NORMALIZERS (`OR-01`, `OR-02`, `OR-04`)
# ══════════════════════════════════════════════════════════════════════════════


TSA_PASSENGER_VOLUMES_URL = "https://www.tsa.gov/travel/passenger-volumes"
ROTTEN_TOMATOES_BASE_URL = "https://www.rottentomatoes.com/m/"
XTRACKER_DEFAULT_URL_TEMPLATE = "https://xtracker.polymarket.com/api/users/{handle}"
BARTTORVIK_TEAM_RESULTS_URL = "https://barttorvik.com/trank.php?json=1"
FAA_TFR_LIST_URL = "https://tfr.faa.gov/tfrapi/exportTfrList"
CAMERON_COUNTY_SPACEX_URL = "https://www.cameroncountytx.gov/spacex/"
NHC_RECON_ARCHIVE_INDEX_URL = "https://www.nhc.noaa.gov/recon.php"
EIA_V2_PETROLEUM_SUM_URL = "https://api.eia.gov/v2/petroleum/sum/sndw/data/"
EIA_WPSR_WEEKLY_URL = "https://www.eia.gov/petroleum/supply/weekly/"
AAA_GAS_PRICES_URL = "https://gasprices.aaa.com/"
GASBUDDY_AVG_URL = "https://www.gasbuddy.com/home"
MND_MORTGAGE_RATES_URL = "https://www.mortgagenewsdaily.com/mortgage-rates"
FREDDIE_MAC_PMMS_URL = "https://www.freddiemac.com/pmms/docs/PMMS_history.csv"
CDC_MEASLES_CASES_URL = "https://data.cdc.gov/resource/d22u-6m9f.json"
ESPN_PGA_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard"
KWORB_CHARTS_URL = "https://kworb.net/charts/"


class _HtmlTableExtractor(HTMLParser):
    """Lightweight stdlib HTML table and text extractor immune to malformed markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: List[List[List[str]]] = []
        self.table_row_is_header: List[List[bool]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._skip_depth = 0
        self._cur_table: List[List[str]] = []
        self._cur_table_hdr: List[bool] = []
        self._cur_row: List[str] = []
        self._cur_row_has_td = False
        self._cur_row_has_th = False
        self._cur_cell: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "table":
            self._in_table = True
            self._cur_table = []
            self._cur_table_hdr = []
        elif t == "tr" and self._in_table:
            self._in_row = True
            self._cur_row = []
            self._cur_row_has_td = False
            self._cur_row_has_th = False
        elif t in ("td", "th") and self._in_row:
            self._in_cell = True
            self._cur_cell = []
            if t == "td":
                self._cur_row_has_td = True
            else:
                self._cur_row_has_th = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t in ("td", "th") and self._in_cell:
            cell_txt = " ".join("".join(self._cur_cell).split())
            self._cur_row.append(cell_txt)
            self._in_cell = False
            self._cur_cell = []
        elif t == "tr" and self._in_row:
            if any(c for c in self._cur_row):
                self._cur_table.append(self._cur_row)
                self._cur_table_hdr.append(self._cur_row_has_th and not self._cur_row_has_td)
            self._in_row = False
            self._cur_row = []
        elif t == "table" and self._in_table:
            if self._cur_table:
                self.tables.append(self._cur_table)
                self.table_row_is_header.append(self._cur_table_hdr)
            self._in_table = False
            self._cur_table = []
            self._cur_table_hdr = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._in_cell:
            self._cur_cell.append(data)


def _strip_html_tags(raw_html: str) -> str:
    txt = re.sub(r"<(script|style)\b[^>]*>[\s\S]*?</\1>", " ", str(raw_html), flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return " ".join(_html.unescape(txt).split())


def _normalize_date_str(raw: str) -> Optional[str]:
    s = str(raw or "").strip()
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_int_cell(raw: str) -> Optional[int]:
    s = str(raw or "").strip().replace(",", "").replace(" ", "")
    if not s or not re.fullmatch(r"[+-]?\d+", s):
        return None
    return int(s)


def parse_tsa_passenger_html(html_text: str) -> List[Dict[str, Any]]:
    """
    Pure parser for `tsa.gov/travel/passenger-volumes` checkpoint passenger tables.
    Returns rows sorted newest-first with `date`, `raw_date`, `passengers`, and optional
    `prior_year_passengers`.
    """
    if not isinstance(html_text, str) or not html_text.strip():
        return []
    parser = _HtmlTableExtractor()
    parser.feed(html_text)
    parser.close()

    rows_out: List[Dict[str, Any]] = []
    for tbl in parser.tables:
        for row in tbl:
            if len(row) < 2:
                continue
            iso_date = _normalize_date_str(row[0])
            if iso_date is None:
                continue
            current_passengers = _parse_int_cell(row[1])
            if current_passengers is None or current_passengers <= 0:
                continue
            prior_raw = _parse_int_cell(row[2]) if len(row) >= 3 else None
            prior_year_passengers = prior_raw if (prior_raw is not None and prior_raw > 0) else None
            rows_out.append(
                {
                    "date": iso_date,
                    "raw_date": row[0],
                    "passengers": current_passengers,
                    "prior_year_passengers": prior_year_passengers,
                }
            )
    rows_out.sort(key=lambda r: r["date"], reverse=True)
    return rows_out


def parse_rotten_tomatoes_html(html_text: str) -> Dict[str, Any]:
    """
    Pure parser for Rotten Tomatoes movie pages (`rottentomatoes.com/m/<slug>`).
    Extracts `tomatometer_pct`, `current_total`, `current_fresh`, and `movie_title`.
    """
    if not isinstance(html_text, str) or not html_text.strip():
        raise ValueError("Empty Rotten Tomatoes HTML")

    movie_title = ""
    h1_m = re.search(r"<h1[^>]*>([\s\S]*?)</h1>", html_text, flags=re.IGNORECASE)
    if h1_m:
        movie_title = _strip_html_tags(h1_m.group(1))
    if not movie_title:
        og_m = re.search(
            r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
            html_text,
            flags=re.IGNORECASE,
        )
        if og_m:
            movie_title = _html.unescape(og_m.group(1)).strip()
    if not movie_title:
        title_m = re.search(r"<title[^>]*>([\s\S]*?)</title>", html_text, flags=re.IGNORECASE)
        if title_m:
            movie_title = _strip_html_tags(title_m.group(1))
    movie_title = re.sub(r"\s*[\|\-]\s*Rotten Tomatoes\s*$", "", movie_title, flags=re.IGNORECASE).strip()

    tomatometer_pct: Optional[int] = None
    current_total: Optional[int] = None
    current_fresh: Optional[int] = None

    # 1. Inspect embedded JSON scripts (`score-details-json`, `ld+json`, `media-scorecard`)
    for scr_m in re.finditer(
        r"<script\b[^>]*>([\s\S]*?)</script>", html_text, flags=re.IGNORECASE
    ):
        body = scr_m.group(1).strip()
        if not body or not (body.startswith("{") or body.startswith("[")):
            continue
        try:
            data = json.loads(body)
        except Exception:
            continue

        def _walk_rt_json(obj: Any) -> None:
            nonlocal tomatometer_pct, current_total, current_fresh, movie_title
            if isinstance(obj, list):
                for el in obj:
                    _walk_rt_json(el)
                return
            if not isinstance(obj, dict):
                return
            if not movie_title and isinstance(obj.get("name"), str) and obj.get("@type") == "Movie":
                movie_title = obj["name"].strip()
            if "aggregateRating" in obj and isinstance(obj["aggregateRating"], dict):
                ag = obj["aggregateRating"]
                rv = _safe_finite_float(ag.get("ratingValue"))
                rc = _safe_finite_int(ag.get("reviewCount"))
                if rv is not None and 0.0 <= rv <= 100.0 and tomatometer_pct is None:
                    tomatometer_pct = int(round(rv))
                if rc is not None and rc >= 0 and current_total is None:
                    current_total = rc
            for key in ("criticsScore", "tomatometer", "criticsAll", "scoreboard"):
                sub = obj.get(key)
                if isinstance(sub, dict):
                    sc_raw = str(sub.get("score") or sub.get("scorePercent") or "").replace("%", "").strip()
                    sc_val = _safe_finite_float(sc_raw)
                    rc_val = _safe_finite_int(
                        sub.get("reviewCount", sub.get("numberOfReviews", sub.get("totalCount")))
                    )
                    fr_val = _safe_finite_int(
                        sub.get("likedCount", sub.get("freshCount", sub.get("fresh")))
                    )
                    rt_val = _safe_finite_int(
                        sub.get("notLikedCount", sub.get("rottenCount", sub.get("rotten")))
                    )
                    if sc_val is not None and 0.0 <= sc_val <= 100.0 and tomatometer_pct is None:
                        tomatometer_pct = int(round(sc_val))
                    if rc_val is not None and rc_val >= 0 and current_total is None:
                        current_total = rc_val
                    if fr_val is not None and fr_val >= 0 and current_fresh is None:
                        current_fresh = fr_val
                    if current_total is None and fr_val is not None and rt_val is not None and rt_val >= 0:
                        current_total = fr_val + rt_val
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    _walk_rt_json(v)

        _walk_rt_json(data)

    # 2. Web-component attributes & visible HTML text fallbacks
    if tomatometer_pct is None:
        sb_m = re.search(r'tomatometerscore=["\'](\d{1,3})["\']', html_text, flags=re.IGNORECASE)
        if sb_m:
            tomatometer_pct = int(sb_m.group(1))
    if tomatometer_pct is None:
        rt_sc_m = re.search(
            r'slot=["\']criticsScore["\'][^>]*>\s*(\d{1,3})\s*%', html_text, flags=re.IGNORECASE
        )
        if rt_sc_m:
            tomatometer_pct = int(rt_sc_m.group(1))
    if current_total is None:
        rev_m = re.search(
            r'slot=["\']criticsReviews["\'][^>]*>[\s\S]*?(\d[\d,]*)\s+Reviews?',
            html_text,
            flags=re.IGNORECASE,
        )
        if rev_m:
            current_total = _parse_int_cell(rev_m.group(1))

    plain = _strip_html_tags(html_text)
    if current_fresh is None:
        fr_m = re.search(r"\bFresh\s*[:\-]?\s*(\d[\d,]*)\b", plain, flags=re.IGNORECASE)
        if fr_m:
            current_fresh = _parse_int_cell(fr_m.group(1))
    rotten_cnt: Optional[int] = None
    rot_m = re.search(r"\bRotten\s*[:\-]?\s*(\d[\d,]*)\b", plain, flags=re.IGNORECASE)
    if rot_m:
        rotten_cnt = _parse_int_cell(rot_m.group(1))

    if current_total is None and current_fresh is not None and rotten_cnt is not None:
        current_total = current_fresh + rotten_cnt
    if current_total is None:
        tot_m = re.search(r"\b(\d[\d,]*)\s+(?:Reviews|Critic\s+Reviews)\b", plain, flags=re.IGNORECASE)
        if tot_m:
            current_total = _parse_int_cell(tot_m.group(1))
    if tomatometer_pct is None:
        pct_m = re.search(r"\bTomatometer\D{0,25}(\d{1,3})\s*%", plain, flags=re.IGNORECASE)
        if pct_m:
            tomatometer_pct = int(pct_m.group(1))

    if tomatometer_pct is None and (current_total is None or current_total <= 0 or current_fresh is None):
        raise ValueError("Could not extract Rotten Tomatoes score or review counts from HTML")

    if current_total is None:
        current_total = 0
    if current_fresh is None:
        if current_total > 0 and tomatometer_pct is not None:
            current_fresh = max(
                0,
                min(current_total, int(math.floor((tomatometer_pct / 100.0) * current_total + 0.5))),
            )
        else:
            current_fresh = 0
    if tomatometer_pct is None:
        tomatometer_pct = int(math.floor((100.0 * current_fresh / max(1, current_total)) + 0.5 + 1e-12))

    if not (0 <= tomatometer_pct <= 100) or current_total < 0 or current_fresh < 0 or current_fresh > current_total:
        raise ValueError("Inconsistent Rotten Tomatoes counts/score")

    return {
        "movie_title": movie_title,
        "tomatometer_pct": int(tomatometer_pct),
        "current_total": int(current_total),
        "current_fresh": int(current_fresh),
    }


def parse_xtracker_payload(payload: Any) -> Dict[str, Any]:
    """
    Pure parser for `xtracker.polymarket.com` public post-counter payloads.
    Extracts `handle`, `current_count`, `window_hours_remaining`, and `observed_ts_ms`.
    """
    data = json.loads(payload) if isinstance(payload, str) else payload
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        raise ValueError("XTracker payload must be a JSON object")

    inner = data.get("data") if isinstance(data.get("data"), dict) else (
        data.get("user") if isinstance(data.get("user"), dict) else data
    )
    if not isinstance(inner, dict):
        raise ValueError("XTracker payload missing user object")

    raw_handle = inner.get("handle") or inner.get("username") or inner.get("screen_name") or data.get("handle") or ""
    if not isinstance(raw_handle, str) and not isinstance(inner.get("user"), str):
        raw_handle = ""
    elif not raw_handle and isinstance(inner.get("user"), str):
        raw_handle = inner["user"]
    handle = str(raw_handle).strip().lstrip("@")

    count_raw = None
    for k in ("current_count", "post_count", "postCount", "count", "totalPosts", "posts_count", "tweetCount", "tweets_count"):
        if k in inner and inner[k] is not None:
            count_raw = inner[k]
            break
    if count_raw is None:
        raise ValueError("XTracker payload missing post count field")
    current_count = _require_finite_int(count_raw, "current_count")
    if current_count < 0:
        raise ValueError("XTracker current_count must be >= 0")

    hrs_raw = None
    for k in ("window_hours_remaining", "hours_remaining", "hoursRemaining", "remaining_hours"):
        if k in inner and inner[k] is not None:
            hrs_raw = inner[k]
            break
    window_hours_remaining: Optional[float] = None
    if hrs_raw is not None:
        window_hours_remaining = _require_finite_float(hrs_raw, "window_hours_remaining")
        if window_hours_remaining < 0.0:
            raise ValueError("XTracker window_hours_remaining must be >= 0")

    ts_raw = None
    for k in ("observed_ts_ms", "updated_at", "updatedAt", "last_post_at", "lastPostAt", "timestamp", "ts_ms"):
        if k in inner and inner[k] is not None:
            ts_raw = inner[k]
            break
    obs_ts_ms: Optional[int] = _parse_oracle_ts_ms(ts_raw, fallback_ms=0) if ts_raw is not None else None
    if obs_ts_ms == 0 and ts_raw is not None:
        obs_ts_ms = None

    return {
        "handle": handle,
        "current_count": current_count,
        "window_hours_remaining": window_hours_remaining,
        "observed_ts_ms": obs_ts_ms,
    }


def _norm_team_key(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", str(name or "").lower()).strip()
    return s


def _extract_barttorvik_row_metrics(row: Any) -> Optional[Dict[str, Any]]:
    if isinstance(row, dict):
        tname = str(row.get("team") or row.get("team_name") or row.get("name") or "").strip()
        if not tname:
            return None
        oe = _safe_finite_float(row.get("adjoe", row.get("adj_oe", row.get("adjO", row.get("oe")))))
        de = _safe_finite_float(row.get("adjde", row.get("adj_de", row.get("adjD", row.get("de")))))
        em = _safe_finite_float(row.get("adjem", row.get("adj_em", row.get("torvik_em"))))
        if oe is None or de is None:
            if em is None:
                return None
            oe = 105.0 + 0.5 * em
            de = 105.0 - 0.5 * em
        if em is None:
            em = oe - de
        barthag = _safe_finite_float(row.get("barthag"))
        kenpom_em = _safe_finite_float(row.get("kenpom_em", row.get("team_a_kenpom_em")))
        evan_em = _safe_finite_float(row.get("evanmiya_em", row.get("team_a_evanmiya_em")))
        return {
            "team": tname,
            "adj_oe": oe,
            "adj_de": de,
            "adj_em": em,
            "barthag": barthag,
            "kenpom_em": kenpom_em,
            "evanmiya_em": evan_em,
        }
    if isinstance(row, (list, tuple)) and len(row) >= 3:
        # Format A: [rank, team, conf, rec, adjoe, oe_rk, adjde, de_rk, barthag, ...]
        if isinstance(row[0], (int, float)) and not isinstance(row[0], bool) and isinstance(row[1], str) and len(row) >= 7:
            tname = row[1].strip()
            oe = _safe_finite_float(row[4])
            de = _safe_finite_float(row[6])
            barthag = _safe_finite_float(row[8]) if len(row) > 8 else None
            if tname and oe is not None and de is not None:
                return {
                    "team": tname,
                    "adj_oe": oe,
                    "adj_de": de,
                    "adj_em": oe - de,
                    "barthag": barthag,
                    "kenpom_em": None,
                    "evanmiya_em": None,
                }
        # Format B: [team, adjoe, adjde, (optional barthag)]
        if isinstance(row[0], str):
            tname = row[0].strip()
            oe = _safe_finite_float(row[1])
            de = _safe_finite_float(row[2])
            barthag = _safe_finite_float(row[3]) if len(row) > 3 else None
            if tname and oe is not None and de is not None:
                return {
                    "team": tname,
                    "adj_oe": oe,
                    "adj_de": de,
                    "adj_em": oe - de,
                    "barthag": barthag,
                    "kenpom_em": None,
                    "evanmiya_em": None,
                }
    return None


def parse_barttorvik_ratings_payload(payload: Any, team_a: str, team_b: str) -> Dict[str, Any]:
    """
    Pure parser for BartTorvik public NCAAB efficiency ratings (`trank.php?json=1` or
    `team_results.json` list/dict formats). Matches `team_a` and `team_b`.
    """
    data = json.loads(payload) if isinstance(payload, str) else payload
    rows: List[Any]
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        if any(k in data and isinstance(data[k], list) for k in ("teams", "data", "results")):
            rows = next(data[k] for k in ("teams", "data", "results") if isinstance(data.get(k), list))
        else:
            rows = [
                dict(v, team=v.get("team", k)) if isinstance(v, dict) else [k] + list(v)
                for k, v in data.items()
                if isinstance(v, (dict, list, tuple))
            ]
    else:
        raise ValueError("BartTorvik payload must be JSON list or object")

    parsed_teams: List[Dict[str, Any]] = []
    for r in rows:
        m = _extract_barttorvik_row_metrics(r)
        if m is not None:
            parsed_teams.append(m)
    if not parsed_teams:
        raise ValueError("No valid team efficiency rows found in BartTorvik payload")

    def _find_team(query: str) -> Dict[str, Any]:
        qk = _norm_team_key(query)
        if not qk:
            raise ValueError("Team query cannot be empty")
        for item in parsed_teams:
            if _norm_team_key(item["team"]) == qk:
                return item
        matches = [item for item in parsed_teams if qk in _norm_team_key(item["team"])]
        if len(matches) == 1:
            return matches[0]
        if matches:
            return min(matches, key=lambda x: len(x["team"]))
        raise ValueError(f"Team {query!r} not found in BartTorvik ratings payload")

    ta = _find_team(team_a)
    tb = _find_team(team_b)
    ta_em = _require_finite_float(ta["adj_em"], "team_a_torvik_em")
    tb_oe = _require_finite_float(tb["adj_oe"], "team_b_adj_oe")
    tb_de = _require_finite_float(tb["adj_de"], "team_b_adj_de")

    return {
        "team_a": ta["team"],
        "team_b": tb["team"],
        "team_a_adj_oe": round(ta["adj_oe"], 4),
        "team_a_adj_de": round(ta["adj_de"], 4),
        "team_a_torvik_em": round(ta_em, 4),
        "team_a_kenpom_em": round(ta["kenpom_em"] if ta["kenpom_em"] is not None else ta_em, 4),
        "team_a_evanmiya_em": round(ta["evanmiya_em"] if ta["evanmiya_em"] is not None else ta_em, 4),
        "team_a_barthag": ta["barthag"],
        "team_b_adj_oe": round(tb_oe, 4),
        "team_b_adj_de": round(tb_de, 4),
        "team_b_torvik_em": round(tb["adj_em"], 4),
        "team_b_barthag": tb["barthag"],
    }


def parse_faa_tfr_list(payload: Any) -> List[Dict[str, Any]]:
    """
    Pure parser for `tfr.faa.gov/tfrapi/exportTfrList` (JSON list or wrapped dict).
    Flags `91.143` Space Operations / SpaceX / Boca Chica TFRs.
    """
    if payload is None:
        return []
    try:
        data = json.loads(payload) if isinstance(payload, str) else payload
    except Exception:
        return []
    if isinstance(data, dict):
        items = None
        for k in ("tfrs", "data", "items", "features", "list"):
            if isinstance(data.get(k), list):
                items = data[k]
                break
        if items is None:
            return []
    elif isinstance(data, list):
        items = data
    else:
        return []

    out: List[Dict[str, Any]] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        props = raw.get("properties") if isinstance(raw.get("properties"), dict) else raw
        notam_id = str(props.get("notam_id") or props.get("notamId") or props.get("id") or "").strip()
        tfr_type = str(props.get("type") or props.get("tfr_type") or props.get("cfr") or "").strip()
        state = str(props.get("state") or props.get("st") or "").strip().upper()
        facility = str(props.get("facility") or props.get("artcc") or "").strip().upper()
        desc = str(props.get("description") or props.get("desc") or props.get("text") or props.get("title") or "").strip()
        eff_date = str(props.get("mod_date") or props.get("effective_date") or props.get("created") or "").strip()
        blob = f"{notam_id} {tfr_type} {desc}".upper()
        is_91_143 = bool(
            "91.143" in blob
            or "SPACE OPERATION" in blob
            or "SPACE FLIGHT" in blob
            or "ROCKET" in blob
            or "SPACEX" in blob
            or "STARSHIP" in blob
        )
        is_boca = bool("BOCA CHICA" in blob or "STARBASE" in blob or "BROWNSVILLE" in blob or "SPACEX" in blob)
        if not (notam_id or desc or tfr_type):
            continue
        out.append(
            {
                "notam_id": notam_id,
                "tfr_type": tfr_type,
                "state": state,
                "facility": facility,
                "description": desc,
                "effective_date": eff_date,
                "is_91_143_space_ops": is_91_143,
                "is_boca_chica": is_boca,
            }
        )
    return out


def parse_cameron_county_closures_html(html_text: str) -> Dict[str, Any]:
    """
    Pure parser for `cameroncountytx.gov/spacex/` Hwy 4 / Boca Chica Beach closure notices.
    """
    if not isinstance(html_text, str) or not html_text.strip():
        return {
            "closure_posted": False,
            "cameron_county_closure_posted": False,
            "closures_count": 0,
            "active_closures": [],
        }

    parser = _HtmlTableExtractor()
    parser.feed(html_text)
    parser.close()

    neg_re = re.compile(
        r"\b(?:no\s+(?:upcoming\s+|scheduled\s+|active\s+)?(?:road\s+)?closures?|canceled|cancelled|lifted|reopened|none\s+scheduled)\b",
        flags=re.IGNORECASE,
    )
    pos_re = re.compile(
        r"\b(?:road\s+closure|beach\s+closure|highway\s*4|sh\s*4|boca\s*chica|order\s+closing|scheduled\s+closure|primary\s+date)\b",
        flags=re.IGNORECASE,
    )

    active_closures: List[Dict[str, Any]] = []
    for tbl_idx, tbl in enumerate(parser.tables):
        hdr_flags = parser.table_row_is_header[tbl_idx] if tbl_idx < len(parser.table_row_is_header) else []
        for r_idx, row in enumerate(tbl):
            if r_idx < len(hdr_flags) and hdr_flags[r_idx]:
                continue
            joined = " | ".join(row)
            if not joined.strip():
                continue
            if neg_re.search(joined):
                continue
            if pos_re.search(joined) or any(_normalize_date_str(c) for c in row):
                if re.search(r"\b(?:closed|closure|active|scheduled|primary|alternate)\b", joined, flags=re.IGNORECASE):
                    active_closures.append({"raw": joined})

    if not active_closures:
        plain = _strip_html_tags(html_text)
        for seg in re.split(r"(?<=[.!?])\s+|\n+", plain):
            s = seg.strip()
            if not s or neg_re.search(s):
                continue
            if pos_re.search(s) and re.search(
                r"\b(?:closure|closed|active|scheduled|notice|order\s+closing)\b", s, flags=re.IGNORECASE
            ):
                active_closures.append({"raw": s[:240]})

    posted = len(active_closures) > 0
    return {
        "closure_posted": posted,
        "cameron_county_closure_posted": posted,
        "closures_count": len(active_closures),
        "active_closures": active_closures,
    }


def parse_nhc_recon_vdm(text: str) -> Dict[str, Any]:
    """
    Pure parser for WMO `URNT12` / `URPN12` NOAA/NHC Vortex Data Messages (`VDM`).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty NHC VDM text")
    raw = text.strip()
    if not re.search(r"\b(?:URNT12|URPN12|VORTEX DATA MESSAGE)\b", raw, flags=re.IGNORECASE):
        raise ValueError("Text is not a valid URNT12/URPN12 Vortex Data Message")

    storm_m = re.search(r"\b((?:AL|EP|CP)\d{6})\b", raw, flags=re.IGNORECASE)
    storm_id = storm_m.group(1).upper() if storm_m else ""

    fl_mb = 700
    c_m = re.search(r"(?:^|\n)\s*C\.\s*(\d{3,4})\s*MB\b", raw, flags=re.IGNORECASE)
    if c_m:
        fl_mb = int(c_m.group(1))

    est_sfc_kt: Optional[float] = None
    d_m = re.search(r"(?:^|\n)\s*D\.\s*(\d{1,3})\s*KT\b", raw, flags=re.IGNORECASE)
    if d_m:
        est_sfc_kt = float(int(d_m.group(1)))

    fl_winds: List[float] = []
    f_m = re.search(r"(?:^|\n)\s*F\.\s*\d{1,3}\s*DEG\s+(\d{1,3})\s*KT\b", raw, flags=re.IGNORECASE)
    if f_m:
        fl_winds.append(float(int(f_m.group(1))))
    for m_fl in re.finditer(
        r"\bMAX\s+(?:OUTBOUND\s+AND\s+MAX\s+INBOUND\s+|INBOUND\s+|OUTBOUND\s+)?FL\s+WIND\s+(\d{1,3})\s*KT\b",
        raw,
        flags=re.IGNORECASE,
    ):
        fl_winds.append(float(int(m_fl.group(1))))

    sfmr_winds: List[float] = []
    for m_sf in re.finditer(r"\bSFMR(?:\s+(?:PEAK|MAX|SURFACE|SFC|WIND))*\s*[:=]?\s*(\d{1,3})\s*KT\b", raw, flags=re.IGNORECASE):
        sfmr_winds.append(float(int(m_sf.group(1))))

    pressure_mb: Optional[float] = None
    h_m = re.search(r"(?:^|\n)\s*H\.\s*(?:EXTR(?:AP)?\s+)?(\d{3,4})\s*(?:MB|HPA)\b", raw, flags=re.IGNORECASE)
    if h_m:
        pressure_mb = float(int(h_m.group(1)))

    peak_fl_wind_kt = max(fl_winds) if fl_winds else None
    sfmr_surface_wind_kt = max(sfmr_winds) if sfmr_winds else est_sfc_kt
    if sfmr_surface_wind_kt is None and peak_fl_wind_kt is not None:
        rho = 0.90 if fl_mb <= 700 else (0.80 if fl_mb <= 850 else 0.75)
        sfmr_surface_wind_kt = round(rho * peak_fl_wind_kt, 2)
    if peak_fl_wind_kt is None and sfmr_surface_wind_kt is not None:
        rho = 0.90 if fl_mb <= 700 else (0.80 if fl_mb <= 850 else 0.75)
        peak_fl_wind_kt = round(sfmr_surface_wind_kt / rho, 2)

    if peak_fl_wind_kt is None and pressure_mb is None:
        raise ValueError("VDM missing wind and pressure measurements")

    return {
        "packet_type": "VDM",
        "storm_id": storm_id,
        "flight_level_mb": fl_mb,
        "peak_fl_wind_kt": float(peak_fl_wind_kt or 0.0),
        "sfmr_surface_wind_kt": float(sfmr_surface_wind_kt or 0.0),
        "intensity_kt": float(sfmr_surface_wind_kt or 0.0),
        "pressure_mb": float(pressure_mb) if pressure_mb is not None else 1010.0,
    }


def _parse_hdob_slot(tok: str) -> Optional[int]:
    s = str(tok or "").strip()
    if not s or "/" in s or not re.fullmatch(r"\d+", s):
        return None
    return int(s)


def parse_nhc_hdob_packet(text: str) -> Dict[str, Any]:
    """
    Pure parser for 20-line NOAA/NHC `HDOB` (`URNT15` / `URPN15`) telemetry packets.
    Safely ignores `///` missing slots without crashing or coercing to zero.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty NHC HDOB packet")

    fl_pressures: List[int] = []
    slp_vals: List[float] = []
    fl_winds: List[float] = []
    sfmr_winds: List[float] = []
    valid_lines = 0
    missing_sfmr = 0

    line_re = re.compile(
        r"^\s*(\d{6})\s+(\d{4}[NS])\s+(\d{5}[EW])\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)(?:\s+(\S+))?(?:\s+(\S+))?"
    )
    for raw_line in text.splitlines():
        m = line_re.match(raw_line)
        if not m:
            continue
        valid_lines += 1
        p_stat = _parse_hdob_slot(m.group(4))
        if p_stat is not None and 2000 <= p_stat <= 10500:
            fl_pressures.append(int(round(p_stat / 10.0)))
        elif p_stat is not None and 200 <= p_stat <= 1050:
            fl_pressures.append(p_stat)

        slp_raw = _parse_hdob_slot(m.group(6))
        if slp_raw is not None:
            slp_mb = slp_raw / 10.0 if slp_raw >= 8000 else float(slp_raw)
            if 850.0 <= slp_mb <= 1050.0:
                slp_vals.append(slp_mb)

        wwwsss = str(m.group(9) or "").strip()
        if len(wwwsss) == 6 and "/" not in wwwsss and wwwsss.isdigit():
            spd = int(wwwsss[3:])
            if 0 <= spd <= 250:
                fl_winds.append(float(spd))

        peak_10s = _parse_hdob_slot(m.group(10))
        if peak_10s is not None and 0 <= peak_10s <= 250:
            fl_winds.append(float(peak_10s))

        sfmr_slot = _parse_hdob_slot(m.group(11))
        if sfmr_slot is None:
            missing_sfmr += 1
        elif 0 <= sfmr_slot <= 250:
            sfmr_winds.append(float(sfmr_slot))

    if valid_lines == 0:
        raise ValueError("No valid HDOB observation lines found")

    fl_mb = sorted(fl_pressures)[len(fl_pressures) // 2] if fl_pressures else 700
    peak_fl_wind_kt = max(fl_winds) if fl_winds else 0.0
    if sfmr_winds:
        sfmr_surface_wind_kt = max(sfmr_winds)
    else:
        rho = 0.90 if fl_mb <= 700 else (0.80 if fl_mb <= 850 else 0.75)
        sfmr_surface_wind_kt = round(rho * peak_fl_wind_kt, 2)

    return {
        "packet_type": "HDOB",
        "flight_level_mb": int(fl_mb),
        "peak_fl_wind_kt": float(peak_fl_wind_kt),
        "sfmr_surface_wind_kt": float(sfmr_surface_wind_kt),
        "intensity_kt": float(sfmr_surface_wind_kt),
        "pressure_mb": round(min(slp_vals), 2) if slp_vals else 1010.0,
        "valid_lines_count": valid_lines,
        "missing_sfmr_count": missing_sfmr,
    }


def _normalize_eia_mbbl(val: float, units: str = "") -> float:
    u = str(units or "").lower()
    if "thousand" in u or "kbbl" in u or ("mbbl" in u and val > 5_000.0) or val > 10_000.0:
        return val / 1_000.0
    return val


def parse_eia_crude_v2_payload(payload: Any) -> Dict[str, Any]:
    """
    Pure parser for `api.eia.gov/v2/petroleum/sum/sndw/data/` JSON responses.
    Normalizes thousand-barrel (`KBBL`/`MBBL`) series into million barrels (`mbbl`).
    """
    data = json.loads(payload) if isinstance(payload, str) else payload
    if isinstance(data, dict):
        resp = data.get("response") if isinstance(data.get("response"), dict) else data
        rows = resp.get("data") if isinstance(resp, dict) else None
    elif isinstance(data, list):
        rows = data
    else:
        rows = None
    if not isinstance(rows, list) or not rows:
        raise ValueError("EIA v2 payload missing data rows")

    parsed_rows: List[Tuple[str, float]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        val = _safe_finite_float(r.get("value"))
        if val is None or val <= 0.0:
            continue
        period = str(r.get("period") or "")
        units = str(r.get("units") or r.get("unit") or "")
        parsed_rows.append((period, _normalize_eia_mbbl(val, units)))

    if not parsed_rows:
        raise ValueError("EIA v2 payload contained no valid finite stock values")

    if all(p for p, _ in parsed_rows):
        parsed_rows.sort(key=lambda x: x[0], reverse=True)

    latest_period, latest_mbbl = parsed_rows[0]
    prev_mbbl = parsed_rows[1][1] if len(parsed_rows) >= 2 else latest_mbbl
    weekly_chg = latest_mbbl - prev_mbbl if len(parsed_rows) >= 2 else 0.0

    return {
        "period": latest_period,
        "prior_eia_stocks_mbbl": round(latest_mbbl, 3),
        "previous_eia_stocks_mbbl": round(prev_mbbl, 3),
        "weekly_change_mbbl": round(weekly_chg, 3),
    }


def parse_eia_wpsr_text(raw_text: str) -> Dict[str, Any]:
    """
    Pure parser for keyless `eia.gov/petroleum/supply/weekly/` WPSR narrative/CSV/HTML summaries.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty EIA WPSR text")
    plain = _strip_html_tags(raw_text) if "<" in raw_text else raw_text.strip()

    stocks_mbbl: Optional[float] = None
    m_st = re.search(
        r"(?:At|stood\s+at|inventories(?:\s+\([^)]+\))?\s+(?:are|were|stood\s+at)?)\s*(\d{2,3}(?:\.\d+)?)\s*million\s*barrels",
        plain,
        flags=re.IGNORECASE,
    )
    if m_st:
        stocks_mbbl = _safe_finite_float(m_st.group(1))
    if stocks_mbbl is None:
        m_st2 = re.search(
            r"crude\s+oil\s+(?:inventories|stocks)[^0-9]{0,60}(\d{2,6}(?:,\d{3})*(?:\.\d+)?)",
            plain,
            flags=re.IGNORECASE,
        )
        if m_st2:
            raw_num = _safe_finite_float(m_st2.group(1).replace(",", ""))
            if raw_num is not None:
                stocks_mbbl = _normalize_eia_mbbl(raw_num)

    weekly_chg = 0.0
    m_chg = re.search(
        r"(increased|decreased|rose|fell|up|down)\s+by\s+(\d+(?:\.\d+)?)\s*million\s*barrels",
        plain,
        flags=re.IGNORECASE,
    )
    if m_chg:
        mag = _safe_finite_float(m_chg.group(2), 0.0) or 0.0
        sign = -1.0 if m_chg.group(1).lower() in ("decreased", "fell", "down") else 1.0
        weekly_chg = sign * mag

    period = ""
    for line in raw_text.splitlines():
        parts = [c.strip() for c in line.split(",")]
        if len(parts) >= 2:
            iso = _normalize_date_str(parts[0])
            num = _safe_finite_float(parts[1])
            if iso and num is not None and num > 0.0:
                period = iso
                if stocks_mbbl is None:
                    stocks_mbbl = _normalize_eia_mbbl(num)
                break

    if stocks_mbbl is None or not math.isfinite(stocks_mbbl) or stocks_mbbl <= 0.0:
        raise ValueError("Could not extract EIA commercial crude stocks from WPSR text")

    return {
        "period": period,
        "prior_eia_stocks_mbbl": round(stocks_mbbl, 3),
        "weekly_change_mbbl": round(weekly_chg, 3),
    }


def parse_aaa_gas_html(html_text: str) -> Dict[str, Any]:
    """
    Pure parser for `gasprices.aaa.com/` national regular retail gas average (USD/gal).
    """
    if not isinstance(html_text, str) or not html_text.strip():
        raise ValueError("Empty AAA gas prices HTML")

    price: Optional[float] = None
    # Check AAA price badge or table
    for pat in (
        r'class=["\'][^"\']*numb[^"\']*["\'][^>]*>\s*\$?\s*(\d\.\d{2,3})',
        r"(?:Today['\u2019]?s\s+AAA\s+National\s+Average|Current\s+Avg\.?|Regular)[^$]{0,80}\$\s*(\d\.\d{2,3})",
    ):
        m = re.search(pat, html_text, flags=re.IGNORECASE)
        if m:
            cand = _safe_finite_float(m.group(1))
            if cand is not None and 0.50 <= cand <= 15.0:
                price = cand
                break

    if price is None:
        plain = _strip_html_tags(html_text)
        m2 = re.search(r"(?:National\s+Average|Regular)[^$]{0,60}\$\s*(\d\.\d{2,3})", plain, flags=re.IGNORECASE)
        if m2:
            cand = _safe_finite_float(m2.group(1))
            if cand is not None and 0.50 <= cand <= 15.0:
                price = cand

    if price is None:
        raise ValueError("Could not extract AAA national regular gas average from HTML")

    return {"today_aaa_usd": round(price, 4), "channel": "AAA_GAS_PRICES"}


def parse_gasbuddy_payload(raw_text_or_json: Any) -> Dict[str, Any]:
    """
    Pure parser for GasBuddy retail national average JSON or HTML (`gasbuddy.com/home`).
    """
    if isinstance(raw_text_or_json, dict):
        data: Any = raw_text_or_json
    elif isinstance(raw_text_or_json, str):
        s = raw_text_or_json.strip()
        if not s:
            raise ValueError("Empty GasBuddy payload")
        if s.startswith("{") or s.startswith("["):
            data = json.loads(s)
        else:
            data = s
    else:
        raise ValueError("Unsupported GasBuddy payload type")

    price: Optional[float] = None
    if isinstance(data, dict):
        inner = data.get("data") if isinstance(data.get("data"), dict) else data
        for k in ("gasbuddy_2200_et_usd", "nationalAverage", "national_average", "averagePrice", "average", "regular", "price"):
            if k in inner and inner[k] is not None:
                cand = _require_finite_float(inner[k], k)
                if 0.50 <= cand <= 15.0:
                    price = cand
                    break
    elif isinstance(data, str):
        plain = _strip_html_tags(data) if "<" in data else data
        m = re.search(
            r"(?:U\.?S\.?\s*Average|National\s+Average|GasBuddy\s+Average)[^$]{0,80}\$\s*(\d\.\d{2,3})",
            plain,
            flags=re.IGNORECASE,
        )
        if m:
            cand = _safe_finite_float(m.group(1))
            if cand is not None and 0.50 <= cand <= 15.0:
                price = cand

    if price is None:
        raise ValueError("Could not extract GasBuddy national average price")

    return {"gasbuddy_2200_et_usd": round(price, 4), "channel": "GASBUDDY"}


def parse_mnd_or_pmms_rates(raw_text: str) -> Dict[str, Any]:
    """
    Pure parser for Mortgage News Daily (`MND`) HTML/JSON or Freddie Mac `PMMS` CSV.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty MND/PMMS payload")
    s = raw_text.strip()

    if s.startswith("{"):
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError("MND JSON must be an object")
        rate = None
        for k in ("mnd_wednesday_rate_pct", "rate_30yr", "rate30", "pmms30", "rate"):
            if k in obj and obj[k] is not None:
                rate = _require_finite_float(obj[k], k)
                break
        if rate is None or not (0.5 <= rate <= 25.0):
            raise ValueError("MND JSON missing valid 30Y mortgage rate")
        locks_raw = obj.get("obmmi_thu_to_tue_rates_pct") or obj.get("thu_to_tue_rates")
        if isinstance(locks_raw, list) and locks_raw:
            locks = [_require_finite_float(x, "obmmi_rate") for x in locks_raw]
        else:
            locks = [rate, rate, rate, rate]
        tue = (
            _require_finite_float(obj["obmmi_tuesday_rate_pct"], "obmmi_tuesday_rate_pct")
            if obj.get("obmmi_tuesday_rate_pct") is not None
            else locks[-1]
        )
        return {
            "mnd_wednesday_rate_pct": round(rate, 4),
            "obmmi_thu_to_tue_rates_pct": locks,
            "obmmi_tuesday_rate_pct": round(tue, 4),
        }

    # CSV path (e.g. Freddie Mac PMMS_history.csv: date,pmms30,...)
    csv_rates: List[float] = []
    for line in s.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and _normalize_date_str(parts[0]) is not None:
            r = _safe_finite_float(parts[1])
            if r is not None and 0.5 <= r <= 25.0:
                csv_rates.append(r)
    if csv_rates:
        latest = csv_rates[-1]
        tail = csv_rates[-4:] if len(csv_rates) >= 4 else [latest] * 4
        return {
            "mnd_wednesday_rate_pct": round(latest, 4),
            "obmmi_thu_to_tue_rates_pct": tail,
            "obmmi_tuesday_rate_pct": round(tail[-1], 4),
        }

    # HTML path (Mortgage News Daily)
    plain = _strip_html_tags(s) if "<" in s else s
    m = re.search(
        r"(?:30\s*Yr\.?\s*Fixed|30-Year\s*Fixed|PMMS\s*30)[^0-9]{0,50}(\d{1,2}\.\d{2,3})\s*%?",
        plain,
        flags=re.IGNORECASE,
    )
    if m:
        rate = _safe_finite_float(m.group(1))
        if rate is not None and 0.5 <= rate <= 25.0:
            return {
                "mnd_wednesday_rate_pct": round(rate, 4),
                "obmmi_thu_to_tue_rates_pct": [rate, rate, rate, rate],
                "obmmi_tuesday_rate_pct": round(rate, 4),
            }

    raise ValueError("Could not extract 30-year mortgage rate from MND/PMMS text")


def parse_cdc_measles_socrata_or_html(payload: Any) -> Dict[str, Any]:
    """
    Pure parser for CDC Socrata measles JSON or state health dashboard HTML tables.
    Supports negative revisions in `state_incremental_deltas`.
    """
    if payload is None or isinstance(payload, bool):
        raise ValueError("Invalid CDC measles payload")

    data = payload
    if isinstance(payload, str):
        s = payload.strip()
        if not s:
            raise ValueError("Empty CDC measles payload")
        if s.startswith("[") or s.startswith("{"):
            data = json.loads(s)
        elif "<" not in s:
            raise ValueError("Unparseable CDC measles text")

    deltas: Dict[str, int] = {}
    prior_nat: Optional[int] = None

    if isinstance(data, dict):
        if "prior_cdc_national_cases" in data and data["prior_cdc_national_cases"] is not None:
            prior_nat = _require_finite_int(data["prior_cdc_national_cases"], "prior_cdc_national_cases")
        if isinstance(data.get("state_incremental_deltas"), dict):
            for st, dv in data["state_incremental_deltas"].items():
                deltas[str(st).strip().upper()] = _require_finite_int(dv, f"delta[{st}]")
        rows = data.get("data") or data.get("states") or data.get("rows")
        if isinstance(rows, list):
            data = rows
        elif not deltas and prior_nat is None:
            raise ValueError("CDC measles JSON object missing state rows or deltas")

    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            st = str(row.get("state") or row.get("jurisdiction") or row.get("reporting_area") or "").strip().upper()
            if not st:
                continue
            cnt_raw = None
            for k in ("delta", "incremental_cases", "cases", "case_count", "count"):
                if k in row and row[k] is not None:
                    cnt_raw = row[k]
                    break
            if cnt_raw is None:
                continue
            deltas[st] = deltas.get(st, 0) + _require_finite_int(cnt_raw, f"cases[{st}]")
    elif isinstance(data, str):
        parser = _HtmlTableExtractor()
        parser.feed(data)
        parser.close()
        for tbl in parser.tables:
            for row in tbl:
                if len(row) < 2:
                    continue
                st = row[0].strip().upper()
                if not st or st in ("STATE", "JURISDICTION", "AREA", "TOTAL"):
                    if st == "TOTAL" and prior_nat is None:
                        tot = _parse_int_cell(row[1])
                        if tot is not None:
                            prior_nat = tot
                    continue
                iv = _parse_int_cell(row[1])
                if iv is not None:
                    deltas[st] = deltas.get(st, 0) + iv
        if prior_nat is None:
            plain = _strip_html_tags(data)
            m_tot = re.search(r"Total\s+cases\s*[:\-]?\s*(\d[\d,]*)", plain, flags=re.IGNORECASE)
            if m_tot:
                prior_nat = _parse_int_cell(m_tot.group(1))
        if not deltas and prior_nat is None:
            raise ValueError("Could not extract state measles deltas or totals from HTML")

    return {
        "state_incremental_deltas": deltas,
        "prior_cdc_national_cases": prior_nat,
        "total_delta_cases": sum(deltas.values()),
        "records_count": len(deltas),
    }


def _parse_golf_score_to_par(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if math.isfinite(float(raw)) else None
    s = str(raw).strip().upper()
    if not s or s in ("WD", "DQ", "CUT", "MDF", "--", "-"):
        return None
    if s in ("E", "EVEN"):
        return 0.0
    return _safe_finite_float(s)


def parse_espn_pga_scoreboard_payload(payload: Any) -> Dict[str, Any]:
    """
    Pure parser for ESPN PGA scoreboard JSON (`site.api.espn.com/.../golf/pga/scoreboard`).
    Extracts player scores to par, holes remaining to 36, and projected cut line.
    """
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, dict):
        raise ValueError("ESPN PGA payload must be a JSON object")
    events = data.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError("ESPN PGA payload missing events")

    ev = events[0] if isinstance(events[0], dict) else {}
    tourn_name = str(ev.get("name") or ev.get("shortName") or "").strip()
    comps = ev.get("competitions") if isinstance(ev.get("competitions"), list) else []
    comp = comps[0] if comps and isinstance(comps[0], dict) else {}
    competitors = comp.get("competitors") if isinstance(comp.get("competitors"), list) else []

    players: List[Dict[str, Any]] = []
    for c in competitors:
        if not isinstance(c, dict):
            continue
        ath = c.get("athlete") if isinstance(c.get("athlete"), dict) else {}
        pname = str(ath.get("displayName") or ath.get("fullName") or c.get("name") or "").strip()
        if not pname:
            continue
        score_to_par = _parse_golf_score_to_par(c.get("score"))
        if score_to_par is None:
            continue
        status = c.get("status") if isinstance(c.get("status"), dict) else {}
        thru_raw = _safe_finite_int(status.get("thru"), 0)
        period_raw = _safe_finite_int(status.get("period"), 1)
        # Round 1 & 2 sum to 36 holes
        holes_done_36 = 36 if (period_raw or 1) > 2 else min(
            36,
            max(0, ((period_raw or 1) - 1) * 18 + (thru_raw or 0)),
        )
        if "holes_remaining_to_36" in c and c["holes_remaining_to_36"] is not None:
            holes_rem = max(0, min(36, _require_finite_int(c["holes_remaining_to_36"], "holes_remaining_to_36")))
        else:
            holes_rem = max(0, 36 - holes_done_36)
        rank_val = _safe_finite_int(c.get("order"))
        if rank_val is None:
            pos = status.get("position") if isinstance(status.get("position"), dict) else {}
            pos_str = str(pos.get("displayName") or "").lstrip("T")
            rank_val = _safe_finite_int(pos_str)
        players.append(
            {
                "player_name": pname,
                "current_score_to_par": float(score_to_par),
                "holes_remaining_to_36": int(holes_rem),
                "rank": rank_val if rank_val is not None else len(players) + 1,
                "gusty_wave": bool(c.get("gusty_wave", False)),
            }
        )

    if not players:
        raise ValueError("ESPN PGA payload contained no valid player scores")

    players_sorted = sorted(players, key=lambda p: p["current_score_to_par"])
    explicit_cut = _safe_finite_float(comp.get("cutLine", ev.get("cutLine")))
    if explicit_cut is not None:
        proj_cut = explicit_cut
    else:
        cut_idx = min(len(players_sorted) - 1, 64)
        proj_cut = players_sorted[cut_idx]["current_score_to_par"]

    gusty_players = [p for p in players_sorted if p["gusty_wave"]]
    gusty_frac = len(gusty_players) / len(players_sorted) if gusty_players else 0.50
    gusty_holes_avg = (
        sum(min(18, p["holes_remaining_to_36"]) for p in gusty_players) / len(gusty_players)
        if gusty_players
        else 12.0
    )

    return {
        "tournament_name": tourn_name,
        "projected_cut_to_par": float(proj_cut),
        "gusty_wave_field_fraction": round(gusty_frac, 4),
        "gusty_wave_holes_left_avg": round(gusty_holes_avg, 2),
        "players": players_sorted,
    }


def parse_kworb_charts_html(html_text: str) -> List[Dict[str, Any]]:
    """
    Pure parser for `kworb.net/charts/` Billboard/Spotify chart tables.
    """
    if not isinstance(html_text, str) or not html_text.strip():
        return []
    parser = _HtmlTableExtractor()
    parser.feed(html_text)
    parser.close()

    rows_out: List[Dict[str, Any]] = []
    for tbl in parser.tables:
        if len(tbl) < 2:
            continue
        header = [c.lower() for c in tbl[0]]
        for row in tbl[1:]:
            if len(row) < 2:
                continue
            rank = _parse_int_cell(row[0].lstrip("#="))
            if rank is None or rank <= 0:
                continue
            title_cell = row[1].strip()
            if not title_cell:
                continue
            if " - " in title_cell:
                artist, title = [p.strip() for p in title_cell.split(" - ", 1)]
            else:
                artist, title = "", title_cell

            nums: List[float] = []
            for cell in row[2:]:
                f = _safe_finite_float(cell.replace(",", "").replace("%", ""))
                if f is not None and f >= 0.0:
                    nums.append(f)

            # Support rich explicit header columns or default [streams/points, radio_m, sales]
            col_map = {h: idx for idx, h in enumerate(header)}
            def _col_num(keys: Tuple[str, ...]) -> Optional[float]:
                for k in keys:
                    for h_txt, c_idx in col_map.items():
                        if k in h_txt and c_idx < len(row):
                            v = _safe_finite_float(row[c_idx].replace(",", ""))
                            if v is not None and v >= 0.0:
                                return v
                return None

            paid = _col_num(("paid",))
            free = _col_num(("free",))
            streams = _col_num(("stream", "total")) or (nums[0] if nums else 0.0)
            if paid is None and free is None:
                paid = streams * 0.70
                free = streams * 0.30
            elif paid is None:
                paid = max(0.0, streams - (free or 0.0))
            elif free is None:
                free = max(0.0, streams - (paid or 0.0))

            radio_m = _col_num(("radio", "airplay"))
            if radio_m is None:
                radio_m = nums[1] if len(nums) >= 2 and nums[1] < 500.0 else 0.0
            sales = _col_num(("sale",))
            if sales is None:
                sales = nums[2] if len(nums) >= 3 else (nums[1] if len(nums) >= 2 and nums[1] >= 500.0 else 0.0)
            points = _col_num(("point", "pts")) or (nums[-1] if nums else 0.0)

            rows_out.append(
                {
                    "rank": rank,
                    "artist": artist,
                    "title": title,
                    "full_title": title_cell,
                    "streams": float(streams),
                    "paid_streams": float(paid),
                    "free_streams": float(free),
                    "radio_impressions_m": float(radio_m),
                    "digital_sales": float(sales),
                    "points": float(points),
                }
            )
    return rows_out


# ══════════════════════════════════════════════════════════════════════════════
# 6. ASYNC ORACLE POLLER & WEBSOCKET SUPERVISOR
# ══════════════════════════════════════════════════════════════════════════════


COINBASE_WS_URL = "wss://ws-feed.exchange.coinbase.com"
BINANCE_PERP_WS_URL = "wss://fstream.binance.com/ws"
AVIATION_WEATHER_METAR_URL = "https://aviationweather.gov/api/data/metar"


class LiveOraclePoller:
    """
    Async REST/WebSocket oracle runner publishing zero-lookahead `TelemetryEvent`s into
    `UnifiedEventBus` and optional `ParquetTickRecorder`.

    Accepts injected `httpx.AsyncClient` and synthetic `AsyncIterator` frame streams so
    tests run 100% offline with `httpx.MockTransport`.
    """

    def __init__(
        self,
        bus: UnifiedEventBus,
        recorder: Optional[ParquetTickRecorder] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        metar_decoder: Optional[MetarAsosDecoder] = None,
        brti_aggregator: Optional[SyntheticBrtiAggregator] = None,
    ) -> None:
        self.bus = bus
        self.recorder = recorder
        self.http_client = http_client
        self.metar_decoder = metar_decoder or MetarAsosDecoder()
        self.brti_aggregator = brti_aggregator or SyntheticBrtiAggregator()

    async def _emit(self, event: TelemetryEvent) -> None:
        if self.recorder is not None:
            self.recorder.record(event)
        await self.bus.publish(event)

    async def poll_metar_once(
        self,
        station_to_pair: Dict[str, str],
        *,
        url: str = AVIATION_WEATHER_METAR_URL,
        now_ms: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Fetches METAR observations via injected or transient hardened `httpx.AsyncClient`
        (supporting JSON lists or plain-text METAR lines) and emits `TelemetryEvent`s.
        """
        stations_norm = {k.upper(): v for k, v in station_to_pair.items()}
        if not stations_norm:
            return []

        query_params = dict(params or {})
        query_params.setdefault("ids", ",".join(stations_norm.keys()))
        query_params.setdefault("format", "json")

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            params=query_params,
            allow_loopback_override=allow_loopback_override,
            label="METAR",
        )
        body_text = raw_bytes.decode("utf-8", errors="replace").strip()

        emitted: List[TelemetryEvent] = []
        records: List[Tuple[str, Optional[int], Optional[str]]] = []

        if body_text.startswith("[") or body_text.startswith("{"):
            parsed = json.loads(body_text)
            items = parsed if isinstance(parsed, list) else [parsed]
            for item in items:
                if not isinstance(item, dict):
                    continue
                raw_ob = str(item.get("rawOb") or item.get("raw_text") or item.get("metar") or "").strip()
                if not raw_ob:
                    continue
                obs_raw = item.get("obsTime") or item.get("reportTime") or item.get("observed_ts_ms")
                obs_ms = _parse_oracle_ts_ms(obs_raw, fallback_ms=pub_now_ms)
                st_id = str(item.get("icaoId") or item.get("station_id") or "").upper() or None
                records.append((raw_ob, obs_ms, st_id))
        else:
            for line in body_text.splitlines():
                ln = line.strip()
                if ln:
                    records.append((ln, pub_now_ms, None))

        for raw_ob, obs_ms, hint_station in records:
            dec = self.metar_decoder.decode_metar(
                raw_ob,
                observed_ts_ms=obs_ms if obs_ms is not None else pub_now_ms,
                published_ts_ms=pub_now_ms,
            )
            station = (hint_station or str(dec.get("station_id", ""))).upper()
            pair_id = stations_norm.get(station) or stations_norm.get("*")
            if not pair_id:
                continue
            ev_recv_ns = monotonic_epoch_ns() if live_recv_ns is not None else None
            for ev in self.metar_decoder.to_telemetry_events(
                dec, pair_id=pair_id, recv_ns=ev_recv_ns
            ):
                await self._emit(ev)
                emitted.append(ev)

        return emitted

    async def ingest_coinbase_stream(
        self,
        raw_frames: AsyncIterator[Union[str, Dict[str, Any]]],
        *,
        pair_id: str,
        strike: float,
        emit_only_on_new_second: bool = True,
        use_live_clock: bool = False,
    ) -> List[TelemetryEvent]:
        """Consumes Coinbase spot frames, updates 1Hz BRTI proxy, and emits `CF_BRTI_TICK`."""
        emitted: List[TelemetryEvent] = []
        last_sec_bucket: Optional[int] = None

        async for raw in raw_frames:
            parsed = self.brti_aggregator.normalize_coinbase_frame(raw)
            obs_ms = int(parsed["observed_ts_ms"])
            sec_bucket = obs_ms // 1000
            if emit_only_on_new_second and last_sec_bucket == sec_bucket:
                continue
            if not self.brti_aggregator.has_two_sided_spot():
                continue
            now_epoch_ns = monotonic_epoch_ns() if use_live_clock else None
            pub_ms = max(obs_ms, now_epoch_ns // 1_000_000) if now_epoch_ns is not None else obs_ms
            ev = self.brti_aggregator.to_telemetry_event(
                pair_id=pair_id,
                strike=strike,
                observed_ts_ms=obs_ms,
                published_ts_ms=pub_ms,
                recv_ns=now_epoch_ns,
            )
            last_sec_bucket = sec_bucket
            await self._emit(ev)
            emitted.append(ev)

        return emitted

    async def ingest_binance_perp_stream(
        self,
        raw_frames: AsyncIterator[Union[str, Dict[str, Any]]],
        *,
        pair_id: str,
        strike: float,
        emit_on_book: bool = False,
        use_live_clock: bool = False,
    ) -> List[TelemetryEvent]:
        """Consumes Binance USDS-M perp frames, updating OBI & signed flow."""
        emitted: List[TelemetryEvent] = []

        async for raw in raw_frames:
            parsed = self.brti_aggregator.normalize_binance_perp_frame(raw)
            if not emit_on_book:
                continue
            if not self.brti_aggregator.has_two_sided_spot():
                continue
            obs_ms = int(parsed["observed_ts_ms"])
            now_epoch_ns = monotonic_epoch_ns() if use_live_clock else None
            pub_ms = max(obs_ms, now_epoch_ns // 1_000_000) if now_epoch_ns is not None else obs_ms
            ev = self.brti_aggregator.to_telemetry_event(
                pair_id=pair_id,
                strike=strike,
                observed_ts_ms=obs_ms,
                published_ts_ms=pub_ms,
                recv_ns=now_epoch_ns,
            )
            await self._emit(ev)
            emitted.append(ev)

        return emitted

    @staticmethod
    def _safe_finite_float(val: Any, default: float = 0.0) -> float:
        """Parses finite float while rejecting `None`, `bool`, `NaN`, and `Inf`."""
        if val is None or isinstance(val, bool):
            return default
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return default
            val = s
        try:
            f = float(val)
        except (TypeError, ValueError):
            return default
        return f if math.isfinite(f) else default

    async def _fetch_oracle_bytes(
        self,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        allow_loopback_override: bool = False,
        max_bytes: int = 4_194_304,
        label: str = "Oracle",
    ) -> bytes:
        """
        Fetches up to `max_bytes` (`4 MiB`) via streaming chunks. Enforces SSRF/IMDS host
        blocking (`validate_outbound_https_url`), `follow_redirects=False` (refusing `3xx`),
        and `TLSv1.2+` `CERT_REQUIRED` (`build_hardened_ssl_context()`).
        """
        import httpx
        from .security_guard import build_hardened_ssl_context, validate_outbound_https_url

        owns_client = self.http_client is None
        clean_url = validate_outbound_https_url(
            url,
            allow_loopback_override=allow_loopback_override,
            resolve_dns=owns_client,
        )
        if owns_client:
            client = httpx.AsyncClient(
                timeout=10.0,
                follow_redirects=False,
                verify=build_hardened_ssl_context(),
            )
        else:
            client = self.http_client  # type: ignore[assignment]

        chunks: List[bytes] = []
        total = 0
        try:
            async with client.stream(
                "GET",
                clean_url,
                params=params,
                headers=headers,
                follow_redirects=False,
            ) as resp:
                if 300 <= resp.status_code < 400:
                    raise PermissionError(
                        f"Refusing HTTP {resp.status_code} redirect from {label} oracle"
                    )
                resp.raise_for_status()
                cl_raw = resp.headers.get("content-length") if hasattr(resp, "headers") else None
                if cl_raw is not None:
                    try:
                        if int(cl_raw) > max_bytes:
                            raise ValueError(
                                f"{label} response exceeded {max_bytes} byte safety limit"
                            )
                    except (TypeError, ValueError) as exc:
                        if isinstance(exc, ValueError) and "safety limit" in str(exc):
                            raise
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"{label} response exceeded {max_bytes} byte safety limit")
                    chunks.append(chunk)
        finally:
            if owns_client:
                await client.aclose()
        return b"".join(chunks)

    async def poll_treasury_dts_tariffs_once(
        self,
        pair_id: str,
        *,
        url: str = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/deposits_withdrawals_operating_cash",
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls the official US Treasury Daily Treasury Statement (`DTS` 4:00 PM ET JSON feed)
        for `"Customs and Certain Excise Taxes"` deposits (`P1-24` zero-fee alt-data oracle).
        """
        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            params={
                "filter": "transaction_catg:eq:DHS - Customs Duties, Taxes, and Fees",
                "sort": "-record_date",
                "page[size]": "25",
            },
            allow_loopback_override=allow_loopback_override,
            label="Treasury DTS",
        )
        payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))

        rows = payload.get("data", []) if isinstance(payload, dict) else []
        if not isinstance(rows, list) or not rows:
            return []
        latest = rows[0]
        if not isinstance(latest, dict):
            return []
        amt_musd = self._safe_finite_float(latest.get("transaction_today_amt"), 0.0)
        mtd_musd = self._safe_finite_float(latest.get("transaction_mtd_amt"), amt_musd)
        rec_date = str(latest.get("record_date") or "")
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="TREASURY_DTS_CUSTOMS",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "record_date": rec_date,
                "today_customs_musd": round(amt_musd, 3),
                "mtd_customs_busd": round(mtd_musd / 1_000.0, 4),
                "rows_sampled": len(rows),
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_nhc_active_storms_once(
        self,
        storm_to_pair: Dict[str, str],
        *,
        url: str = "https://www.nhc.noaa.gov/CurrentStorms.json",
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls NOAA/NHC `CurrentStorms.json` (`P1-21` hurricane intensity 5-kt lattice oracle)
        and emits zero-lookahead `NHC_RECON_ADVISORY` telemetry events.
        """
        if not storm_to_pair:
            return []
        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="NHC",
        )
        payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))

        storms = payload.get("activeStorms", []) if isinstance(payload, dict) else []
        if not isinstance(storms, list):
            return []
        norm_map = {k.upper(): v for k, v in storm_to_pair.items()}
        emitted: List[TelemetryEvent] = []
        for st in storms:
            if not isinstance(st, dict):
                continue
            sid = str(st.get("id") or st.get("binNumber") or "").upper()
            sname = str(st.get("name") or "").upper()
            target_pair = norm_map.get(sid) or norm_map.get(sname) or norm_map.get("*")
            if not target_pair:
                continue
            intensity_kt = self._safe_finite_float(st.get("intensity"), 0.0)
            pressure_mb = self._safe_finite_float(st.get("pressure"), 1010.0)
            ev = build_telemetry_event(
                pair_id=target_pair,
                source="NHC_RECON_ADVISORY",
                observed_ts_ms=pub_now_ms,
                published_ts_ms=pub_now_ms,
                recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
                payload={
                    "storm_id": sid,
                    "storm_name": sname,
                    "intensity_kt": intensity_kt,
                    "pressure_mb": pressure_mb,
                },
            )
            await self._emit(ev)
            emitted.append(ev)
        return emitted

    async def poll_tsa_passengers_once(
        self,
        pair_id: str,
        *,
        url: str = TSA_PASSENGER_VOLUMES_URL,
        baseline_remaining: float = 0.0,
        active_burst_intensity: float = 0.0,
        hours_remaining: float = 0.0,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls `tsa.gov/travel/passenger-volumes` (`OR-01` `KXTSA`) and emits zero-lookahead
        `TelemetryEvent(source="COUNTER_UPDATE")` consumable by `Pod1CounterSlateStrategy`.
        """
        b_rem = _require_finite_float(baseline_remaining, "baseline_remaining")
        burst = _require_finite_float(active_burst_intensity, "active_burst_intensity")
        h_rem = _require_finite_float(hours_remaining, "hours_remaining")
        if b_rem < 0.0 or burst < 0.0 or h_rem < 0.0:
            raise ValueError("baseline_remaining, active_burst_intensity, and hours_remaining must be >= 0")

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="TSA",
        )
        rows = parse_tsa_passenger_html(raw_bytes.decode("utf-8", errors="replace"))
        if not rows:
            return []
        latest = rows[0]
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="COUNTER_UPDATE",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "current_count": int(latest["passengers"]),
                "baseline_remaining": b_rem,
                "active_burst_intensity": burst,
                "hours_remaining": h_rem,
                "channel": "TSA_CHECKPOINT_VOLUMES",
                "record_date": str(latest["date"]),
                "prior_year_count": latest.get("prior_year_passengers"),
                "rows_parsed": len(rows),
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_rotten_tomatoes_once(
        self,
        pair_id: str,
        slug_or_url: str,
        *,
        expected_remaining_reviews: int = 100,
        wide_alpha: float = 6.5,
        wide_beta: float = 5.5,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls Rotten Tomatoes (`OR-01` `KXRT`) and emits zero-lookahead
        `TelemetryEvent(source="RT_SCORE")` consumable by `Pod1CounterSlateStrategy`.
        """
        rem_rev = _require_finite_int(expected_remaining_reviews, "expected_remaining_reviews")
        w_alpha = _require_finite_float(wide_alpha, "wide_alpha")
        w_beta = _require_finite_float(wide_beta, "wide_beta")
        if rem_rev < 0 or w_alpha <= 0.0 or w_beta <= 0.0:
            raise ValueError("Invalid Rotten Tomatoes Beta-Binomial parameters")

        s_in = str(slug_or_url or "").strip()
        if not s_in:
            raise ValueError("slug_or_url must be non-empty")
        if s_in.lower().startswith(("http://", "https://")):
            target_url = s_in
        else:
            if ".." in s_in or "/" in s_in.strip("/"):
                raise ValueError(f"Unsafe Rotten Tomatoes slug: {slug_or_url!r}")
            target_url = f"{ROTTEN_TOMATOES_BASE_URL}{s_in.strip('/')}"

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            target_url,
            allow_loopback_override=allow_loopback_override,
            label="Rotten Tomatoes",
        )
        parsed = parse_rotten_tomatoes_html(raw_bytes.decode("utf-8", errors="replace"))
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="RT_SCORE",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "current_fresh": int(parsed["current_fresh"]),
                "current_total": int(parsed["current_total"]),
                "expected_remaining_reviews": rem_rev,
                "wide_alpha": w_alpha,
                "wide_beta": w_beta,
                "tomatometer_pct": int(parsed["tomatometer_pct"]),
                "movie_title": str(parsed.get("movie_title") or ""),
                "channel": "ROTTEN_TOMATOES",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_xtracker_once(
        self,
        pair_id: str,
        handle: str,
        *,
        url: Optional[str] = None,
        baseline_remaining: float = 20.0,
        active_burst_intensity: float = 0.5,
        hours_remaining: float = 12.0,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls `xtracker.polymarket.com` (`OR-01` `XTracker`) and emits zero-lookahead
        `TelemetryEvent(source="COUNTER_UPDATE")` consumable by `Pod1CounterSlateStrategy`.
        """
        b_rem = _require_finite_float(baseline_remaining, "baseline_remaining")
        burst = _require_finite_float(active_burst_intensity, "active_burst_intensity")
        h_rem = _require_finite_float(hours_remaining, "hours_remaining")
        if b_rem < 0.0 or burst < 0.0 or h_rem < 0.0:
            raise ValueError("baseline_remaining, active_burst_intensity, and hours_remaining must be >= 0")

        clean_handle = str(handle or "").strip().lstrip("@")
        if not clean_handle or ".." in clean_handle or "/" in clean_handle:
            raise ValueError(f"Invalid XTracker handle: {handle!r}")
        target_url = url if url is not None else XTRACKER_DEFAULT_URL_TEMPLATE.format(handle=clean_handle)

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            target_url,
            allow_loopback_override=allow_loopback_override,
            label="XTracker",
        )
        parsed = parse_xtracker_payload(raw_bytes.decode("utf-8", errors="replace"))
        obs_ms = int(parsed["observed_ts_ms"]) if parsed.get("observed_ts_ms") is not None else pub_now_ms
        eff_hours = (
            float(parsed["window_hours_remaining"])
            if parsed.get("window_hours_remaining") is not None
            else h_rem
        )
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="COUNTER_UPDATE",
            observed_ts_ms=obs_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "current_count": int(parsed["current_count"]),
                "baseline_remaining": b_rem,
                "active_burst_intensity": burst,
                "hours_remaining": eff_hours,
                "channel": "XTRACKER",
                "handle": str(parsed.get("handle") or clean_handle),
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_barttorvik_ratings_once(
        self,
        pair_id: str,
        team_a: str,
        team_b: str,
        *,
        url: str = BARTTORVIK_TEAM_RESULTS_URL,
        days_since_tipoff: int = 14,
        portal_turnover_frac: float = 0.35,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls keyless BartTorvik NCAAB efficiency ratings (`OR-02`) and emits zero-lookahead
        `TelemetryEvent(source="NCAAB_RATINGS")` consumable by `Pod2NcaabPortalMakerStrategy`.
        """
        days = max(0, _require_finite_int(days_since_tipoff, "days_since_tipoff"))
        churn = max(0.0, min(1.0, _require_finite_float(portal_turnover_frac, "portal_turnover_frac")))

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="BartTorvik",
        )
        parsed = parse_barttorvik_ratings_payload(
            raw_bytes.decode("utf-8", errors="replace"), team_a=team_a, team_b=team_b
        )
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="NCAAB_RATINGS",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "days_since_tipoff": days,
                "team_a_torvik_em": float(parsed["team_a_torvik_em"]),
                "team_a_kenpom_em": float(parsed["team_a_kenpom_em"]),
                "team_a_evanmiya_em": float(parsed["team_a_evanmiya_em"]),
                "portal_turnover_frac": churn,
                "team_b_adj_oe": float(parsed["team_b_adj_oe"]),
                "team_b_adj_de": float(parsed["team_b_adj_de"]),
                "team_a": parsed["team_a"],
                "team_b": parsed["team_b"],
                "team_a_adj_oe": float(parsed["team_a_adj_oe"]),
                "team_a_adj_de": float(parsed["team_a_adj_de"]),
                "channel": "BARTTORVIK",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_spacex_regulatory_gates_once(
        self,
        pair_id: str,
        *,
        faa_url: str = FAA_TFR_LIST_URL,
        cameron_url: str = CAMERON_COUNTY_SPACEX_URL,
        hours_to_deadline: float = 36.0,
        faa_license_active: bool = True,
        facility_filter: str = "TX",
        keyword_filter: str = "SPACE",
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls FAA `91.143` TFRs (`tfr.faa.gov`) and Cameron County Hwy 4 SpaceX road closures
        (`OR-04` `P1-24`) and emits `TelemetryEvent(source="SPACEX_GATE_ORACLE")` for `Pod6`.
        """
        h_dead = _require_finite_float(hours_to_deadline, "hours_to_deadline")
        if h_dead < 0.0:
            raise ValueError("hours_to_deadline must be >= 0")

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        faa_bytes = await self._fetch_oracle_bytes(
            faa_url,
            allow_loopback_override=allow_loopback_override,
            label="FAA TFR",
        )
        cam_bytes = await self._fetch_oracle_bytes(
            cameron_url,
            allow_loopback_override=allow_loopback_override,
            label="Cameron County",
        )
        tfrs = parse_faa_tfr_list(faa_bytes.decode("utf-8", errors="replace"))
        fac_u = str(facility_filter or "").strip().upper()
        kw_u = str(keyword_filter or "").strip().upper()
        matched_tfrs = [
            t
            for t in tfrs
            if (not fac_u or t["state"] == fac_u or fac_u in t["facility"] or t["is_boca_chica"])
            and (
                t["is_91_143_space_ops"]
                or (kw_u and (kw_u in t["description"].upper() or kw_u in t["tfr_type"].upper()))
            )
        ]
        cam = parse_cameron_county_closures_html(cam_bytes.decode("utf-8", errors="replace"))
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="SPACEX_GATE_ORACLE",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "hours_to_deadline": h_dead,
                "faa_license_active": bool(faa_license_active),
                "faa_91_143_tfr_posted": len(matched_tfrs) > 0,
                "cameron_county_closure_posted": bool(cam["cameron_county_closure_posted"]),
                "tfr_count": len(matched_tfrs),
                "closures_count": int(cam["closures_count"]),
                "channel": "SPACEX_FAA_CAMERON",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_nhc_recon_once(
        self,
        pair_id: str,
        *,
        url: str = NHC_RECON_ARCHIVE_INDEX_URL,
        target_category: int = 3,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls NOAA/NHC recon text (`URNT12` Vortex Data Message or `HDOB` packet, `OR-04` `P1-21`)
        and emits `TelemetryEvent(source="NHC_RECON_ADVISORY")` for `Pod6`.
        """
        cat = max(1, min(5, _require_finite_int(target_category, "target_category")))
        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="NHC Recon",
        )
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        if "<pre" in raw_text.lower():
            pre_blocks = re.findall(r"<pre[^>]*>([\s\S]*?)</pre>", raw_text, flags=re.IGNORECASE)
            if pre_blocks:
                raw_text = "\n".join(_html.unescape(b) for b in pre_blocks)

        if re.search(r"\b(?:URNT12|URPN12|VORTEX DATA MESSAGE)\b", raw_text, flags=re.IGNORECASE):
            parsed = parse_nhc_recon_vdm(raw_text)
        else:
            parsed = parse_nhc_hdob_packet(raw_text)

        ev = build_telemetry_event(
            pair_id=pair_id,
            source="NHC_RECON_ADVISORY",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "flight_level_mb": int(parsed["flight_level_mb"]),
                "peak_fl_wind_kt": float(parsed["peak_fl_wind_kt"]),
                "sfmr_surface_wind_kt": float(parsed["sfmr_surface_wind_kt"]),
                "intensity_kt": float(parsed["intensity_kt"]),
                "pressure_mb": float(parsed["pressure_mb"]),
                "target_category": cat,
                "packet_type": str(parsed["packet_type"]),
                "channel": "NHC_RECON",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_eia_crude_stocks_once(
        self,
        pair_id: str,
        *,
        url: str = EIA_V2_PETROLEUM_SUM_URL,
        api_key: str = "DEMO_KEY",
        consensus_change_mbbl: float = 0.0,
        api_tuesday_change_mbbl: float = 0.0,
        strike_stocks_mbbl: float = 428.0,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls EIA weekly commercial crude oil stocks (`api.eia.gov` v2 `DEMO_KEY` or keyless
        WPSR text/CSV, `OR-04` `P1-22`) and emits `TelemetryEvent(source="EIA_API_CASCADE")`.
        """
        cons_chg = _require_finite_float(consensus_change_mbbl, "consensus_change_mbbl")
        api_chg = _require_finite_float(api_tuesday_change_mbbl, "api_tuesday_change_mbbl")
        strike = _require_finite_float(strike_stocks_mbbl, "strike_stocks_mbbl")

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        params: Optional[Dict[str, Any]] = None
        if "api.eia.gov" in url.lower():
            params = {
                "api_key": api_key,
                "frequency": "weekly",
                "data[0]": "value",
                "sort[0][column]": "period",
                "sort[0][direction]": "desc",
                "length": "5",
            }
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            params=params,
            allow_loopback_override=allow_loopback_override,
            label="EIA",
        )
        body = raw_bytes.decode("utf-8", errors="replace").strip()
        if body.startswith("{") or body.startswith("["):
            parsed = parse_eia_crude_v2_payload(body)
        else:
            parsed = parse_eia_wpsr_text(body)

        ev = build_telemetry_event(
            pair_id=pair_id,
            source="EIA_API_CASCADE",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "prior_eia_stocks_mbbl": float(parsed["prior_eia_stocks_mbbl"]),
                "consensus_change_mbbl": cons_chg,
                "api_tuesday_change_mbbl": api_chg,
                "strike_stocks_mbbl": strike,
                "period": str(parsed.get("period") or ""),
                "weekly_change_mbbl": float(parsed.get("weekly_change_mbbl", 0.0)),
                "channel": "EIA_WPSR",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_gas_prices_once(
        self,
        pair_id: str,
        *,
        aaa_url: str = AAA_GAS_PRICES_URL,
        gasbuddy_url: Optional[str] = GASBUDDY_AVG_URL,
        rbob_5d_delta_usd_per_gal: float = 0.0,
        strike_usd: float = 3.15,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls AAA & GasBuddy retail gas averages (`OR-04` `P1-19`) and emits
        `TelemetryEvent(source="AAA_GAS_ORACLE")` for `Pod6`.
        """
        rbob_d = _require_finite_float(rbob_5d_delta_usd_per_gal, "rbob_5d_delta_usd_per_gal")
        strike = _require_finite_float(strike_usd, "strike_usd")

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        aaa_bytes = await self._fetch_oracle_bytes(
            aaa_url,
            allow_loopback_override=allow_loopback_override,
            label="AAA Gas",
        )
        aaa = parse_aaa_gas_html(aaa_bytes.decode("utf-8", errors="replace"))
        gb_usd = float(aaa["today_aaa_usd"])
        if gasbuddy_url:
            gb_bytes = await self._fetch_oracle_bytes(
                gasbuddy_url,
                allow_loopback_override=allow_loopback_override,
                label="GasBuddy",
            )
            gb = parse_gasbuddy_payload(gb_bytes.decode("utf-8", errors="replace"))
            gb_usd = float(gb["gasbuddy_2200_et_usd"])

        ev = build_telemetry_event(
            pair_id=pair_id,
            source="AAA_GAS_ORACLE",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "today_aaa_usd": float(aaa["today_aaa_usd"]),
                "gasbuddy_2200_et_usd": gb_usd,
                "rbob_5d_delta_usd_per_gal": rbob_d,
                "strike_usd": strike,
                "channel": "AAA_GASBUDDY",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_mortgage_rates_once(
        self,
        pair_id: str,
        *,
        url: str = MND_MORTGAGE_RATES_URL,
        strike_pct: float = 6.45,
        obmmi_thu_to_tue_rates_pct: Optional[Sequence[float]] = None,
        obmmi_tuesday_rate_pct: Optional[float] = None,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls Mortgage News Daily / Freddie Mac PMMS (`OR-04` `P1-18`) and emits
        `TelemetryEvent(source="PMMS_MORTGAGE_LOCK")` for `Pod6`.
        """
        strike = _require_finite_float(strike_pct, "strike_pct")
        locks_override = (
            [_require_finite_float(x, "obmmi_rate") for x in obmmi_thu_to_tue_rates_pct]
            if obmmi_thu_to_tue_rates_pct is not None
            else None
        )
        tue_override = (
            _require_finite_float(obmmi_tuesday_rate_pct, "obmmi_tuesday_rate_pct")
            if obmmi_tuesday_rate_pct is not None
            else None
        )

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="MND/PMMS",
        )
        parsed = parse_mnd_or_pmms_rates(raw_bytes.decode("utf-8", errors="replace"))
        locks = locks_override if locks_override else list(parsed["obmmi_thu_to_tue_rates_pct"])
        tue_rate = tue_override if tue_override is not None else float(parsed["obmmi_tuesday_rate_pct"])

        ev = build_telemetry_event(
            pair_id=pair_id,
            source="PMMS_MORTGAGE_LOCK",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "obmmi_thu_to_tue_rates_pct": locks,
                "mnd_wednesday_rate_pct": float(parsed["mnd_wednesday_rate_pct"]),
                "obmmi_tuesday_rate_pct": tue_rate,
                "strike_pct": strike,
                "channel": "MND_PMMS",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_cdc_measles_once(
        self,
        pair_id: str,
        *,
        url: str = CDC_MEASLES_CASES_URL,
        prior_cdc_national_cases: Optional[int] = None,
        strike_cases: int = 450,
        cutoff_lag_buffer_cases: int = 2,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls CDC Socrata / state health measles updates (`OR-04` `P1-23`) and emits
        `TelemetryEvent(source="CDC_STATE_ROLLUP")` for `Pod6`.
        """
        strike = _require_finite_int(strike_cases, "strike_cases")
        lag_buf = max(0, _require_finite_int(cutoff_lag_buffer_cases, "cutoff_lag_buffer_cases"))
        prior_in = (
            _require_finite_int(prior_cdc_national_cases, "prior_cdc_national_cases")
            if prior_cdc_national_cases is not None
            else None
        )

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="CDC Measles",
        )
        parsed = parse_cdc_measles_socrata_or_html(raw_bytes.decode("utf-8", errors="replace"))
        eff_prior = (
            prior_in
            if prior_in is not None
            else (
                int(parsed["prior_cdc_national_cases"])
                if parsed.get("prior_cdc_national_cases") is not None
                else 400
            )
        )
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="CDC_STATE_ROLLUP",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "prior_cdc_national_cases": eff_prior,
                "state_incremental_deltas": dict(parsed["state_incremental_deltas"]),
                "strike_cases": strike,
                "cutoff_lag_buffer_cases": lag_buf,
                "channel": "CDC_MEASLES",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_pga_cut_once(
        self,
        pair_id: str,
        player_name: str,
        *,
        url: str = ESPN_PGA_SCOREBOARD_URL,
        cut_line_rank: int = 65,
        wind_penalty_strokes_per_18: float = 2.2,
        player_sg_per_round: float = 0.5,
        player_in_gusty_wave: bool = False,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls ESPN PGA scoreboard (`OR-04` `P1-16`), runs `GolfCutLineWavePricer`, and emits
        `TelemetryEvent(source="ALTDATA_CLIFF_ORACLE", niche_code="P1_16")` for `Pod6`.
        """
        rank_i = _require_finite_int(cut_line_rank, "cut_line_rank")
        wind_pen = _require_finite_float(wind_penalty_strokes_per_18, "wind_penalty_strokes_per_18")
        sg = _require_finite_float(player_sg_per_round, "player_sg_per_round")

        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="ESPN PGA",
        )
        parsed = parse_espn_pga_scoreboard_payload(raw_bytes.decode("utf-8", errors="replace"))
        q = _norm_team_key(player_name)
        matched = next(
            (p for p in parsed["players"] if _norm_team_key(p["player_name"]) == q),
            None,
        )
        if matched is None:
            matched = next(
                (p for p in parsed["players"] if q and q in _norm_team_key(p["player_name"])),
                None,
            )
        if matched is None:
            return []

        golf_eval = GolfCutLineWavePricer.evaluate_player_cut_survival(
            player_name=matched["player_name"],
            current_score_to_par=float(matched["current_score_to_par"]),
            holes_remaining_to_36=int(matched["holes_remaining_to_36"]),
            player_sg_per_round=sg,
            player_in_gusty_wave=bool(player_in_gusty_wave or matched.get("gusty_wave")),
            gusty_wave_field_fraction=float(parsed["gusty_wave_field_fraction"]),
            gusty_wave_holes_left_avg=float(parsed["gusty_wave_holes_left_avg"]),
            wind_penalty_strokes_per_18=wind_pen,
            current_projected_cut_to_par=float(parsed["projected_cut_to_par"]),
            cut_line_rank=rank_i,
        )
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="ALTDATA_CLIFF_ORACLE",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "fair_prob_yes": float(golf_eval.make_cut_prob_yes),
                "niche_code": "P1_16",
                "player_name": golf_eval.player_name,
                "current_score_to_par": golf_eval.current_score_to_par,
                "holes_remaining_to_36": golf_eval.holes_remaining_to_36,
                "naive_projected_cut_to_par": golf_eval.naive_projected_cut_to_par,
                "wind_adjusted_cut_to_par": golf_eval.wind_adjusted_cut_to_par,
                "cut_line_rank": rank_i,
                "channel": "ESPN_PGA",
            },
        )
        await self._emit(ev)
        return [ev]

    async def poll_kworb_billboard_once(
        self,
        pair_id: str,
        song_a_query: str,
        song_b_query: str,
        *,
        url: str = KWORB_CHARTS_URL,
        as_of_date_iso: Optional[str] = None,
        regime_2027_youtube_active: bool = False,
        now_ms: Optional[int] = None,
        allow_loopback_override: bool = False,
    ) -> List[TelemetryEvent]:
        """
        Polls `kworb.net/charts/` (`OR-04` `P1-20`), runs `BillboardLuminateReconstructor`,
        and emits `TelemetryEvent(source="ALTDATA_CLIFF_ORACLE", niche_code="P1_20")` for `Pod6`.
        """
        live_recv_ns = monotonic_epoch_ns() if now_ms is None else None
        pub_now_ms = now_ms if now_ms is not None else (live_recv_ns // 1_000_000)  # type: ignore[operator]
        raw_bytes = await self._fetch_oracle_bytes(
            url,
            allow_loopback_override=allow_loopback_override,
            label="Kworb Charts",
        )
        rows = parse_kworb_charts_html(raw_bytes.decode("utf-8", errors="replace"))
        if not rows:
            return []

        def _find_song(query: str) -> Optional[Dict[str, Any]]:
            q = _norm_team_key(query)
            if not q:
                return None
            for r in rows:
                if _norm_team_key(r["title"]) == q or _norm_team_key(r["full_title"]) == q:
                    return r
            for r in rows:
                if q in _norm_team_key(r["full_title"]):
                    return r
            return None

        sa = _find_song(song_a_query)
        sb = _find_song(song_b_query)
        if sa is None or sb is None:
            return []

        bb = BillboardLuminateReconstructor.compare_chart_contenders(
            song_a_paid_streams=float(sa["paid_streams"]),
            song_a_free_streams=float(sa["free_streams"]),
            song_a_radio_impressions_m=float(sa["radio_impressions_m"]),
            song_a_digital_sales=float(sa["digital_sales"]),
            song_b_paid_streams=float(sb["paid_streams"]),
            song_b_free_streams=float(sb["free_streams"]),
            song_b_radio_impressions_m=float(sb["radio_impressions_m"]),
            song_b_digital_sales=float(sb["digital_sales"]),
            regime_2027_youtube_active=bool(regime_2027_youtube_active),
            as_of_date_iso=as_of_date_iso,
        )
        ev = build_telemetry_event(
            pair_id=pair_id,
            source="ALTDATA_CLIFF_ORACLE",
            observed_ts_ms=pub_now_ms,
            published_ts_ms=pub_now_ms,
            recv_ns=monotonic_epoch_ns() if live_recv_ns is not None else None,
            payload={
                "fair_prob_yes": float(bb["prob_song_a_number_one"]),
                "niche_code": "P1_20",
                "song_a_title": sa["full_title"],
                "song_b_title": sb["full_title"],
                "song_a_points": float(bb["song_a_points"]),
                "song_b_points": float(bb["song_b_points"]),
                "luminate_regime": str(bb["luminate_regime"]),
                "channel": "KWORB_BILLBOARD",
            },
        )
        await self._emit(ev)
        return [ev]

    async def run_live_oracles(
        self,
        *,
        station_to_pair: Optional[Dict[str, str]] = None,
        metar_poll_interval_sec: float = 60.0,
        crypto_pair_id: Optional[str] = None,
        crypto_strike: Optional[float] = None,
        coinbase_product_id: str = "BTC-USD",
        binance_symbol: str = "btcusdt",
        coinbase_ws_url: str = COINBASE_WS_URL,
        binance_ws_url: str = BINANCE_PERP_WS_URL,
    ) -> None:
        """
        Production async entrypoint concurrently running METAR REST polling, Coinbase Spot
        L2 WebSocket, and Binance USDS-M Perp WebSocket (`pip install websockets`).
        """
        import websockets

        tasks: List[Any] = []

        if station_to_pair:
            async def _metar_loop() -> None:
                while True:
                    try:
                        await self.poll_metar_once(station_to_pair)
                    except Exception:
                        pass
                    await asyncio.sleep(max(5.0, float(metar_poll_interval_sec)))

            tasks.append(_metar_loop())

        if crypto_pair_id and crypto_strike and crypto_strike > 0.0:
            from .security_guard import build_hardened_ssl_context

            tls_ctx = build_hardened_ssl_context()

            async def _coinbase_loop() -> None:
                if not str(coinbase_ws_url).lower().startswith("wss://"):
                    raise PermissionError(f"Refusing non-WSS Coinbase URL: {coinbase_ws_url!r}")
                backoff = 1.0
                while True:
                    try:
                        async with websockets.connect(
                            coinbase_ws_url,
                            ssl=tls_ctx,
                            max_size=2_097_152,
                            ping_interval=20,
                            ping_timeout=10,
                        ) as ws:
                            backoff = 1.0
                            sub_cmd = {
                                "type": "subscribe",
                                "product_ids": [coinbase_product_id],
                                "channels": ["level2_batch", "ticker"],
                            }
                            await ws.send(json.dumps(sub_cmd))
                            last_sec: Optional[int] = None
                            async for raw in ws:
                                parsed = self.brti_aggregator.normalize_coinbase_frame(raw)
                                obs_ms = int(parsed["observed_ts_ms"])
                                sec = obs_ms // 1000
                                if last_sec == sec:
                                    continue
                                if not self.brti_aggregator.has_two_sided_spot():
                                    continue
                                now_epoch_ns = monotonic_epoch_ns()
                                pub_ms = max(obs_ms, now_epoch_ns // 1_000_000)
                                ev = self.brti_aggregator.to_telemetry_event(
                                    pair_id=crypto_pair_id,
                                    strike=crypto_strike,
                                    observed_ts_ms=obs_ms,
                                    published_ts_ms=pub_ms,
                                    recv_ns=now_epoch_ns,
                                )
                                last_sec = sec
                                await self._emit(ev)
                    except Exception:
                        await asyncio.sleep(backoff)
                        backoff = min(30.0, backoff * 2.0)

            async def _binance_loop() -> None:
                if not str(binance_ws_url).lower().startswith("wss://"):
                    raise PermissionError(f"Refusing non-WSS Binance URL: {binance_ws_url!r}")
                backoff = 1.0
                base_ws = binance_ws_url.rstrip("/")
                if base_ws.endswith("/ws"):
                    base_ws = base_ws[:-3]
                streams = f"{binance_symbol.lower()}@bookTicker/{binance_symbol.lower()}@aggTrade"
                if "/stream" in base_ws:
                    stream_url = f"{base_ws}?streams={streams}" if "?" not in base_ws else base_ws
                else:
                    stream_url = f"{base_ws}/stream?streams={streams}"
                while True:
                    try:
                        async with websockets.connect(
                            stream_url,
                            ssl=tls_ctx,
                            max_size=2_097_152,
                            ping_interval=20,
                            ping_timeout=10,
                        ) as ws:
                            backoff = 1.0
                            async for raw in ws:
                                self.brti_aggregator.normalize_binance_perp_frame(raw)
                    except Exception:
                        await asyncio.sleep(backoff)
                        backoff = min(30.0, backoff * 2.0)

            tasks.append(_coinbase_loop())
            tasks.append(_binance_loop())

        if tasks:
            await asyncio.gather(*tasks)
