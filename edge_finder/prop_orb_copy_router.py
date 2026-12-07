# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // FT-02 PROP 15m ORB & 8-ACCT COPY-ROUTER   ·░▒▓ ║
# ║ ──── Local-PC MNQ/MES · ProjectX & CrossTrade · OCO · HJB Step-Down ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Local-PC `MNQ`/`MES` 15-Minute Opening Range Breakout (`15m ORB`) Engine &
`TopstepX (ProjectX)` / `CrossTrade` 8-Account EOD Copy-Router (`FT-02`).

Hard-enforced institutional & prop-firm compliance guardrails:
  1. **Personal Device Rule Compliance (`0` VPS / `0` VPN / `0` Proxy)**:
     Blocks order routing if any proxy/VPN/VPS/remote-session environment variable
     or remote host flag is detected.
  2. **Atomic Server-Side OCO Stop-Loss + Take-Profit Payloads**:
     Every order routed to `TopstepX (ProjectX)` or `CrossTrade` MUST include a
     validated server-side OCO stop-loss and take-profit bracket. Naked unbracketed
     orders are structurally impossible and raise `ValueError`.
  3. **`±5 min` Macro Blackout Guard (`CPI`, `FOMC`, `NFP`)**:
     Hard-blocks entries and emits `FLATTEN_AND_BLOCK` within `±300s` of any
     scheduled `CPI`, `FOMC`, or `NFP` release timestamp.
  4. **`>= 5s` Minimum Hold Timer**:
     Rejects bot-initiated exits before `5.0` seconds have elapsed since entry.
  5. **`50%` Daily Consistency Cap**:
     Caps daily realized + projected profit at `50%` of the evaluation profit
     target so a single outsized ORB day never triggers consistency-rule extension.
  6. **Two-Regime HJB Volatility Step-Down (`$340/day` Combine -> `$210/day` XFA)**:
     Sizes micro-futures contracts using `$340/day` target risk in `COMBINE`
     evaluations and automatically steps down to `$210/day` in funded `XFA`
     accounts, while rejecting `INTRADAY_UNREALIZED` trailing accounts (`EOD` only).
  7. **`+$4,500–$5,000` Payout #1 Gate (`$2,500+` Buffer Above `$0` MLL Lock)**:
     Blocks Payout #1 requests until funded profit reaches at least `+$4,500`
     (target band `+$4,500–$5,000`) AND post-withdrawal balance retains at least
     `$2,500` above the permanent `$0` Maximum Loss Limit (`MLL`) lock.

NOTE: Do NOT re-export symbols from `edge_finder/__init__.py` (`len(edge_finder.__all__) == 227`
is a test-pinned package invariant). Import directly from `edge_finder.prop_orb_copy_router`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import socket
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from .equities_spillover import MICRO_FUTURES_SPECS, MicroFuturesSpec


# ══════════════════════════════════════════════════════════════════════════════
# 1. CANONICAL CONSTANTS & GUARDRAIL THRESHOLDS
# ══════════════════════════════════════════════════════════════════════════════

ALLOWED_PROP_SYMBOLS: FrozenSet[str] = frozenset({"MNQ", "MES"})
ALLOWED_MACRO_BLACKOUT_EVENTS: FrozenSet[str] = frozenset({"CPI", "FOMC", "NFP"})

MACRO_BLACKOUT_WINDOW_SEC: float = 300.0  # +-5 minutes around CPI/FOMC/NFP
MIN_HOLD_SECONDS: float = 5.0
DAILY_CONSISTENCY_CAP_FRAC: float = 0.50

HJB_COMBINE_DAILY_VOL_USD: float = 340.0
HJB_XFA_DAILY_VOL_USD: float = 210.0

PAYOUT_ONE_MIN_PROFIT_USD: float = 4_500.0
PAYOUT_ONE_TARGET_UPPER_USD: float = 5_000.0
PAYOUT_ONE_MIN_POST_BUFFER_USD: float = 2_500.0
MLL_LOCK_FLOOR_USD: float = 0.0

MAX_TOPSTEP_ACCOUNTS: int = 5
MAX_MFFU_ACCOUNTS: int = 3
MAX_FLEET_ACCOUNTS: int = 8
MAX_PAYOUTS_BEFORE_LFA_API_BAN: int = 5

# Environment variables indicating VPN, proxy, VPS, container, or remote SSH execution.
FORBIDDEN_REMOTE_ENV_VARS: FrozenSet[str] = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "SOCKS_PROXY",
        "NO_PROXY_VPN",
        "VPN_ACTIVE",
        "VPN_PROVIDER",
        "WG_QUICK",
        "WIREGUARD_INTERFACE",
        "OPENVPN_CONFIG",
        "TAILSCALE_AUTHKEY",
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "SSH_TTY",
        "AWS_EXECUTION_ENV",
        "ECS_CONTAINER_METADATA_URI",
        "ECS_CONTAINER_METADATA_URI_V4",
        "KUBERNETES_SERVICE_HOST",
        "GCE_METADATA_HOST",
        "AZURE_FUNCTIONS_ENVIRONMENT",
        "VPS_MODE",
        "REMOTE_HOST",
        "CLOUD_PROVIDER",
    }
)

FORBIDDEN_HOSTNAME_TOKENS: Tuple[str, ...] = (
    "ec2-",
    "ip-10-",
    "ip-172-",
    "vps",
    "droplet",
    "lightsail",
    "vultr",
    "linode",
    "hetzner",
    "azure-vm",
    "gce-",
)


# ══════════════════════════════════════════════════════════════════════════════
# 2. VALIDATION & TICK-ROUNDING HELPERS
# ══════════════════════════════════════════════════════════════════════════════


def _require_finite_float(
    name: str,
    val: Any,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite numeric value (got {val!r}).")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to float (got {val!r}).") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {out!r}).")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {out}).")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {out}).")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {out}).")
    return out


def _require_int(
    name: str,
    val: Any,
    *,
    min_val: int = 0,
    max_val: Optional[int] = None,
) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be an integer (got {val!r}).")
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"{name} must be an exact integer (got {val!r}).")
        out = int(val)
    else:
        try:
            out = int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer (got {val!r}).") from exc
    if out < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {out}).")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {out}).")
    return out


def _round_to_tick(price: float, tick_size: float) -> float:
    ticks = round(price / tick_size)
    return round(ticks * tick_size, 6)


def _get_prop_spec(symbol: str) -> MicroFuturesSpec:
    sym = str(symbol or "").strip().upper()
    if sym not in ALLOWED_PROP_SYMBOLS:
        raise ValueError(
            f"Unsupported prop ORB symbol {symbol!r}; allowed: {sorted(ALLOWED_PROP_SYMBOLS)}."
        )
    return MICRO_FUTURES_SPECS[sym]


# ══════════════════════════════════════════════════════════════════════════════
# 3. FROZEN DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class PersonalDeviceCheckResult:
    """Result of the Topstep/MFFU Personal Device Rule (0 VPS / 0 VPN) check."""

    compliant: bool
    hostname: str
    remote_host_flag: bool
    violations: Tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class MacroReleaseEvent:
    """Scheduled CPI, FOMC, or NFP macro release timestamp in UTC epoch seconds."""

    event_type: str
    release_ts_utc: float
    label: str = ""

    def __post_init__(self) -> None:
        ev = str(self.event_type or "").strip().upper()
        if ev not in ALLOWED_MACRO_BLACKOUT_EVENTS:
            raise ValueError(
                f"MacroReleaseEvent.event_type must be one of {sorted(ALLOWED_MACRO_BLACKOUT_EVENTS)}, got {self.event_type!r}"
            )
        _require_finite_float("release_ts_utc", self.release_ts_utc, min_val=0.0)


@dataclass(frozen=True)
class MacroBlackoutResult:
    """Evaluation of the `+-5 min` macro blackout window around CPI/FOMC/NFP."""

    is_blackout: bool
    window_sec: float
    blocking_events: Tuple[str, ...]
    nearest_event_delta_sec: Optional[float]
    recommended_action: str
    reason: str


@dataclass(frozen=True)
class MinHoldCheckResult:
    """Evaluation of the `>= 5s` minimum hold-time compliance guard."""

    allowed: bool
    elapsed_sec: float
    min_hold_sec: float
    remaining_sec: float
    reason: str


@dataclass(frozen=True)
class ConsistencyCapResult:
    """Evaluation of the `50%` daily consistency cap against evaluation profit target."""

    allowed: bool
    daily_cap_usd: float
    realized_pnl_today_usd: float
    projected_trade_profit_usd: float
    remaining_daily_headroom_usd: float
    scale_factor: float
    status: str
    reason: str


@dataclass(frozen=True)
class PayoutOneGateResult:
    """Evaluation of the `+$4,500-$5,000` Payout #1 gate (`$2,500+` buffer above `$0` MLL)."""

    eligible: bool
    xfa_profit_usd: float
    requested_payout_usd: float
    post_payout_buffer_usd: float
    max_safe_payout_usd: float
    min_trigger_usd: float
    target_upper_usd: float
    min_post_buffer_usd: float
    mll_lock_floor_usd: float
    status: str
    reason: str


@dataclass(frozen=True)
class PropAccountConfig:
    """Configuration & live state for one EOD `$100k` prop account (`Topstep` or `MFFU`)."""

    account_id: str
    firm: str  # "TOPSTEP" or "MYFUNDEDFUTURES"
    router_protocol: str  # "PROJECTX" or "CROSSTRADE"
    account_size_usd: float = 100_000.0
    trailing_mode: str = "EOD"
    regime: str = "COMBINE"  # "COMBINE" or "XFA"
    drawdown_mll_usd: float = 3_000.0
    profit_target_usd: float = 6_000.0
    realized_pnl_today_usd: float = 0.0
    total_cycle_pnl_usd: float = 0.0
    xfa_profit_above_zero_usd: float = 0.0
    payouts_completed: int = 0
    max_micro_contracts: int = 15
    enabled: bool = True

    def __post_init__(self) -> None:
        if not str(self.account_id or "").strip():
            raise ValueError("account_id must be non-empty.")
        firm_up = str(self.firm or "").strip().upper()
        if firm_up not in ("TOPSTEP", "MYFUNDEDFUTURES"):
            raise ValueError(f"firm must be 'TOPSTEP' or 'MYFUNDEDFUTURES', got {self.firm!r}")
        proto_up = str(self.router_protocol or "").strip().upper()
        if proto_up not in ("PROJECTX", "CROSSTRADE"):
            raise ValueError(
                f"router_protocol must be 'PROJECTX' or 'CROSSTRADE', got {self.router_protocol!r}"
            )
        reg_up = str(self.regime or "").strip().upper()
        if reg_up not in ("COMBINE", "XFA"):
            raise ValueError(f"regime must be 'COMBINE' or 'XFA', got {self.regime!r}")
        _require_finite_float("account_size_usd", self.account_size_usd, strictly_positive=True)
        _require_finite_float("drawdown_mll_usd", self.drawdown_mll_usd, strictly_positive=True)
        _require_finite_float("profit_target_usd", self.profit_target_usd, strictly_positive=True)
        _require_finite_float("realized_pnl_today_usd", self.realized_pnl_today_usd)
        _require_finite_float("total_cycle_pnl_usd", self.total_cycle_pnl_usd)
        _require_finite_float("xfa_profit_above_zero_usd", self.xfa_profit_above_zero_usd)
        _require_int("payouts_completed", self.payouts_completed, min_val=0, max_val=100)
        _require_int("max_micro_contracts", self.max_micro_contracts, min_val=1, max_val=100)


@dataclass(frozen=True)
class Orb15mSignal:
    """Local-PC `MNQ`/`MES` 15-minute Opening Range Breakout (`15m ORB`) signal."""

    symbol: str
    contract_name: str
    or_high: float
    or_low: float
    or_range_points: float
    current_price: float
    atr_14d: float
    rvol_pct: float
    rvol_passed: bool
    direction: str  # "LONG", "SHORT", "FLAT"
    side: Optional[str]  # "BUY", "SELL", None
    entry_price: Optional[float]
    stop_distance_points: float
    stop_price: Optional[float]
    take_profit_points: float
    take_profit_price: Optional[float]
    stop_usd_per_contract: float
    take_profit_usd_per_contract: float
    round_turn_cost_per_contract_usd: float
    actionable: bool
    rationale: str


@dataclass(frozen=True)
class AccountRouteDecision:
    """Per-account sizing, compliance, and atomic server-side OCO payload decision."""

    account_id: str
    firm: str
    router_protocol: str
    regime: str
    trailing_mode: str
    hjb_daily_vol_target_usd: float
    contracts: int
    routed: bool
    status: str
    reason: str
    consistency_check: Optional[Dict[str, Any]]
    payout_one_gate: Optional[Dict[str, Any]]
    oco_payload: Optional[Dict[str, Any]]


# ══════════════════════════════════════════════════════════════════════════════
# 4. HARD GUARDRAIL CHECKERS
# ══════════════════════════════════════════════════════════════════════════════


def check_personal_device_compliance(
    *,
    env: Optional[Mapping[str, str]] = None,
    remote_host_flag: bool = False,
    hostname: Optional[str] = None,
) -> PersonalDeviceCheckResult:
    """
    Enforces Topstep/MFFU Personal Device Rule (`0` VPS / `0` VPN / `0` remote proxy).
    Blocks execution if `remote_host_flag=True`, any proxy/VPN/VPS/SSH env var is set,
    or the hostname matches known cloud/VPS naming patterns.
    """
    env_map = os.environ if env is None else env
    host = str(hostname if hostname is not None else socket.gethostname()).strip()
    host_lc = host.lower()
    violations: List[str] = []

    if remote_host_flag:
        violations.append("remote_host_flag=True (explicit remote/VPS execution blocked)")

    for key, raw_val in env_map.items():
        key_up = str(key).strip().upper()
        val_clean = str(raw_val or "").strip()
        if not val_clean:
            continue
        if key_up in FORBIDDEN_REMOTE_ENV_VARS:
            # Explicit false/0 values on boolean-like flags do not trip the guard
            if val_clean.lower() in ("0", "false", "no", "off", "none"):
                continue
            violations.append(f"env:{key_up} detected")

    for tok in FORBIDDEN_HOSTNAME_TOKENS:
        if tok in host_lc:
            violations.append(f"hostname_vps_token:{tok!r} in {host!r}")

    compliant = len(violations) == 0
    reason = (
        f"Personal Device Rule PASSED on local host {host!r} (0 VPN/VPS/proxy flags)."
        if compliant
        else f"Personal Device Rule BLOCKED execution: {'; '.join(violations)}"
    )
    return PersonalDeviceCheckResult(
        compliant=compliant,
        hostname=host,
        remote_host_flag=bool(remote_host_flag),
        violations=tuple(violations),
        reason=reason,
    )


def check_macro_blackout(
    now_ts_utc: float,
    macro_events: Sequence[MacroReleaseEvent],
    *,
    window_sec: float = MACRO_BLACKOUT_WINDOW_SEC,
) -> MacroBlackoutResult:
    """
    Enforces the `±5 min` (`±300s`) flat blackout guard around `CPI`, `FOMC`, and `NFP`
    release timestamps.
    """
    now_t = _require_finite_float("now_ts_utc", now_ts_utc, min_val=0.0)
    win = _require_finite_float("window_sec", window_sec, strictly_positive=True, max_val=3_600.0)

    blocking: List[str] = []
    nearest_delta: Optional[float] = None

    for ev in macro_events:
        delta = now_t - float(ev.release_ts_utc)
        abs_delta = abs(delta)
        if nearest_delta is None or abs_delta < abs(nearest_delta):
            nearest_delta = round(delta, 3)
        if abs_delta <= win + 1e-9:
            tag = f"{ev.event_type.upper()}({ev.label})" if ev.label else ev.event_type.upper()
            blocking.append(f"{tag}@{delta:+.1f}s")

    is_blackout = len(blocking) > 0
    action = "FLATTEN_AND_BLOCK" if is_blackout else "CLEAR"
    reason = (
        f"Macro blackout ACTIVE (+-{win:.0f}s): {', '.join(blocking)} -> flatten positions and block new entries."
        if is_blackout
        else f"Outside +-{win:.0f}s CPI/FOMC/NFP blackout window (nearest={nearest_delta}s)."
    )
    return MacroBlackoutResult(
        is_blackout=is_blackout,
        window_sec=round(win, 3),
        blocking_events=tuple(blocking),
        nearest_event_delta_sec=nearest_delta,
        recommended_action=action,
        reason=reason,
    )


def check_min_hold_timer(
    entry_ts_utc: float,
    exit_ts_utc: float,
    *,
    min_hold_sec: float = MIN_HOLD_SECONDS,
) -> MinHoldCheckResult:
    """
    Enforces the `>= 5.0s` minimum hold timer on bot-initiated position exits.
    """
    t_in = _require_finite_float("entry_ts_utc", entry_ts_utc, min_val=0.0)
    t_out = _require_finite_float("exit_ts_utc", exit_ts_utc, min_val=0.0)
    min_h = _require_finite_float("min_hold_sec", min_hold_sec, strictly_positive=True, max_val=3_600.0)

    elapsed = t_out - t_in
    if elapsed < 0.0:
        return MinHoldCheckResult(
            allowed=False,
            elapsed_sec=round(elapsed, 4),
            min_hold_sec=round(min_h, 4),
            remaining_sec=round(min_h, 4),
            reason=f"Invalid exit timestamp before entry (elapsed={elapsed:.3f}s < 0).",
        )

    remaining = max(0.0, min_h - elapsed)
    allowed = elapsed >= min_h - 1e-9
    reason = (
        f"Minimum hold timer PASSED ({elapsed:.2f}s >= {min_h:.2f}s)."
        if allowed
        else f"Minimum hold timer BLOCKED exit ({elapsed:.2f}s < {min_h:.2f}s; wait {remaining:.2f}s)."
    )
    return MinHoldCheckResult(
        allowed=allowed,
        elapsed_sec=round(elapsed, 4),
        min_hold_sec=round(min_h, 4),
        remaining_sec=round(remaining, 4),
        reason=reason,
    )


def check_consistency_cap(
    profit_target_usd: float,
    realized_pnl_today_usd: float,
    projected_trade_profit_usd: float,
    *,
    max_daily_consistency_frac: float = DAILY_CONSISTENCY_CAP_FRAC,
) -> ConsistencyCapResult:
    """
    Enforces the `50%` daily consistency cap: a single trading day's realized + projected
    profit cannot exceed `50%` of the evaluation profit target.
    """
    target = _require_finite_float("profit_target_usd", profit_target_usd, strictly_positive=True)
    realized = _require_finite_float("realized_pnl_today_usd", realized_pnl_today_usd)
    proj = _require_finite_float("projected_trade_profit_usd", projected_trade_profit_usd, min_val=0.0)
    frac = _require_finite_float(
        "max_daily_consistency_frac", max_daily_consistency_frac, strictly_positive=True, max_val=1.0
    )

    daily_cap = target * frac
    used_today = max(0.0, realized)
    headroom = max(0.0, daily_cap - used_today)

    if headroom <= 1e-9:
        return ConsistencyCapResult(
            allowed=False,
            daily_cap_usd=round(daily_cap, 2),
            realized_pnl_today_usd=round(realized, 2),
            projected_trade_profit_usd=round(proj, 2),
            remaining_daily_headroom_usd=0.0,
            scale_factor=0.0,
            status="BLOCKED_DAILY_CONSISTENCY_CAP",
            reason=(
                f"Daily realized PnL ${realized:,.2f} has reached 50% consistency cap "
                f"(${daily_cap:,.2f} of ${target:,.2f} target)."
            ),
        )

    if proj > headroom + 1e-9:
        scale = max(0.0, min(1.0, headroom / proj))
        return ConsistencyCapResult(
            allowed=True,
            daily_cap_usd=round(daily_cap, 2),
            realized_pnl_today_usd=round(realized, 2),
            projected_trade_profit_usd=round(proj, 2),
            remaining_daily_headroom_usd=round(headroom, 2),
            scale_factor=round(scale, 6),
            status="SCALED_TO_CONSISTENCY_CAP",
            reason=(
                f"Projected profit ${proj:,.2f} exceeds remaining daily consistency headroom "
                f"${headroom:,.2f}; scaling order/TP by {scale:.3f}x."
            ),
        )

    return ConsistencyCapResult(
        allowed=True,
        daily_cap_usd=round(daily_cap, 2),
        realized_pnl_today_usd=round(realized, 2),
        projected_trade_profit_usd=round(proj, 2),
        remaining_daily_headroom_usd=round(headroom, 2),
        scale_factor=1.0,
        status="WITHIN_CONSISTENCY_CAP",
        reason=(
            f"Projected daily PnL ${used_today + proj:,.2f} <= 50% consistency cap ${daily_cap:,.2f}."
        ),
    )


def evaluate_payout_one_gate(
    xfa_profit_usd: float,
    *,
    requested_payout_usd: float = 2_000.0,
    min_trigger_usd: float = PAYOUT_ONE_MIN_PROFIT_USD,
    target_upper_usd: float = PAYOUT_ONE_TARGET_UPPER_USD,
    min_post_buffer_usd: float = PAYOUT_ONE_MIN_POST_BUFFER_USD,
) -> PayoutOneGateResult:
    """
    Enforces the `+$4,500–$5,000` Payout #1 gate so that after the first withdrawal
    permanently locks the account's Maximum Loss Limit (`MLL`) at `$0`, at least
    `$2,500+` of drawdown buffer survives.
    """
    profit = _require_finite_float("xfa_profit_usd", xfa_profit_usd)
    req = _require_finite_float("requested_payout_usd", requested_payout_usd, strictly_positive=True)
    trig_lo = _require_finite_float("min_trigger_usd", min_trigger_usd, strictly_positive=True)
    trig_hi = _require_finite_float("target_upper_usd", target_upper_usd, min_val=trig_lo)
    min_buf = _require_finite_float("min_post_buffer_usd", min_post_buffer_usd, strictly_positive=True)

    post_buf = profit - req
    max_safe = max(0.0, profit - min_buf) if profit >= trig_lo else 0.0

    if profit < trig_lo - 1e-9:
        return PayoutOneGateResult(
            eligible=False,
            xfa_profit_usd=round(profit, 2),
            requested_payout_usd=round(req, 2),
            post_payout_buffer_usd=round(post_buf, 2),
            max_safe_payout_usd=0.0,
            min_trigger_usd=round(trig_lo, 2),
            target_upper_usd=round(trig_hi, 2),
            min_post_buffer_usd=round(min_buf, 2),
            mll_lock_floor_usd=MLL_LOCK_FLOOR_USD,
            status="BLOCKED_BELOW_PAYOUT1_TRIGGER",
            reason=(
                f"XFA profit ${profit:,.2f} is below Payout #1 gate "
                f"[+${trig_lo:,.0f} to +${trig_hi:,.0f}]; continue building buffer before $0 MLL lock."
            ),
        )

    if post_buf < min_buf - 1e-9:
        return PayoutOneGateResult(
            eligible=False,
            xfa_profit_usd=round(profit, 2),
            requested_payout_usd=round(req, 2),
            post_payout_buffer_usd=round(post_buf, 2),
            max_safe_payout_usd=round(max_safe, 2),
            min_trigger_usd=round(trig_lo, 2),
            target_upper_usd=round(trig_hi, 2),
            min_post_buffer_usd=round(min_buf, 2),
            mll_lock_floor_usd=MLL_LOCK_FLOOR_USD,
            status="BLOCKED_INSUFFICIENT_POST_PAYOUT_BUFFER",
            reason=(
                f"Requested payout ${req:,.2f} leaves only ${post_buf:,.2f} buffer above $0 MLL lock "
                f"(requires >= ${min_buf:,.2f}; max safe payout=${max_safe:,.2f})."
            ),
        )

    return PayoutOneGateResult(
        eligible=True,
        xfa_profit_usd=round(profit, 2),
        requested_payout_usd=round(req, 2),
        post_payout_buffer_usd=round(post_buf, 2),
        max_safe_payout_usd=round(max_safe, 2),
        min_trigger_usd=round(trig_lo, 2),
        target_upper_usd=round(trig_hi, 2),
        min_post_buffer_usd=round(min_buf, 2),
        mll_lock_floor_usd=MLL_LOCK_FLOOR_USD,
        status="ELIGIBLE_PAYOUT1_SAFE_BUFFER",
        reason=(
            f"Payout #1 APPROVED: withdrawing ${req:,.2f} from +${profit:,.2f} preserves "
            f"${post_buf:,.2f} (>= ${min_buf:,.2f}) buffer above $0 MLL lock."
        ),
    )


def build_atomic_oco_payload(
    *,
    account_id: str,
    router_protocol: str,
    symbol: str,
    side: str,
    contracts: int,
    entry_price: float,
    stop_loss_price: Optional[float],
    take_profit_price: Optional[float],
    order_type: str = "MARKET",
    client_order_id: str = "",
) -> Dict[str, Any]:
    """
    Constructs an atomic server-side OCO stop-loss + take-profit payload for
    `TopstepX (ProjectX)` or `CrossTrade`. Refuses naked unbracketed orders.
    """
    acct = str(account_id or "").strip()
    if not acct:
        raise ValueError("account_id must be non-empty.")
    proto = str(router_protocol or "").strip().upper()
    if proto not in ("PROJECTX", "CROSSTRADE"):
        raise ValueError(f"Unsupported router_protocol {router_protocol!r}.")
    spec = _get_prop_spec(symbol)
    side_up = str(side or "").strip().upper()
    if side_up not in ("BUY", "SELL"):
        raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}.")
    qty = _require_int("contracts", contracts, min_val=1, max_val=100)
    entry = _require_finite_float("entry_price", entry_price, strictly_positive=True)

    if stop_loss_price is None or take_profit_price is None:
        raise ValueError(
            "Refusing naked unbracketed order: both stop_loss_price and take_profit_price are mandatory."
        )
    sl = _round_to_tick(
        _require_finite_float("stop_loss_price", stop_loss_price, strictly_positive=True),
        spec.tick_size,
    )
    tp = _round_to_tick(
        _require_finite_float("take_profit_price", take_profit_price, strictly_positive=True),
        spec.tick_size,
    )
    entry_r = _round_to_tick(entry, spec.tick_size)

    if side_up == "BUY" and not (sl < entry_r < tp):
        raise ValueError(
            f"Invalid BUY OCO bracket: require stop_loss ({sl}) < entry ({entry_r}) < take_profit ({tp})."
        )
    if side_up == "SELL" and not (tp < entry_r < sl):
        raise ValueError(
            f"Invalid SELL OCO bracket: require take_profit ({tp}) < entry ({entry_r}) < stop_loss ({sl})."
        )

    ord_type = str(order_type or "MARKET").strip().upper()
    if ord_type not in ("MARKET", "LIMIT", "STOP_LIMIT"):
        raise ValueError(f"Unsupported order_type {order_type!r}.")

    coid = client_order_id or f"MFAMS-{acct}-{spec.symbol}-{side_up}"
    exit_side = "SELL" if side_up == "BUY" else "BUY"

    if proto == "PROJECTX":
        return {
            "protocol": "PROJECTX",
            "accountId": acct,
            "contractSymbol": spec.symbol,
            "side": side_up,
            "quantity": qty,
            "orderType": ord_type,
            "entryPrice": entry_r,
            "timeInForce": "IOC" if ord_type == "MARKET" else "DAY",
            "atomicOco": True,
            "serverSideBracket": True,
            "nakedOrderProhibited": True,
            "clientOrderId": coid,
            "stopLoss": {
                "side": exit_side,
                "orderType": "STOP",
                "stopPrice": sl,
                "quantity": qty,
                "serverSide": True,
            },
            "takeProfit": {
                "side": exit_side,
                "orderType": "LIMIT",
                "limitPrice": tp,
                "quantity": qty,
                "serverSide": True,
            },
        }

    # CROSSTRADE (MyFundedFutures NinjaTrader/Tradovate bridge)
    return {
        "protocol": "CROSSTRADE",
        "account": acct,
        "instrument": spec.symbol,
        "action": side_up,
        "qty": qty,
        "orderType": ord_type,
        "price": entry_r,
        "tif": "DAY",
        "atomicOco": True,
        "serverSideBracket": True,
        "nakedOrderProhibited": True,
        "ocoGroupId": f"OCO-{coid}",
        "stopLossOrder": {
            "action": exit_side,
            "orderType": "STOPMARKET",
            "stopPrice": sl,
            "qty": qty,
            "serverSide": True,
        },
        "takeProfitOrder": {
            "action": exit_side,
            "orderType": "LIMIT",
            "limitPrice": tp,
            "qty": qty,
            "serverSide": True,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. 15m ORB SIGNAL ENGINE & 8-ACCOUNT EOD COPY-ROUTER
# ══════════════════════════════════════════════════════════════════════════════


def build_default_eight_account_fleet() -> Tuple[PropAccountConfig, ...]:
    """
    Returns the canonical 8-account `$100k` EOD fleet:
      - `5x Topstep` (`TS-100K-01..05` via `PROJECTX`: 3 `COMBINE`, 2 `XFA`)
      - `3x MyFundedFutures` (`MFFU-100K-01..03` via `CROSSTRADE`: 2 `COMBINE`, 1 `XFA`)
    """
    return (
        PropAccountConfig(
            account_id="TS-100K-01",
            firm="TOPSTEP",
            router_protocol="PROJECTX",
            regime="COMBINE",
            realized_pnl_today_usd=220.0,
            total_cycle_pnl_usd=1_850.0,
        ),
        PropAccountConfig(
            account_id="TS-100K-02",
            firm="TOPSTEP",
            router_protocol="PROJECTX",
            regime="COMBINE",
            realized_pnl_today_usd=180.0,
            total_cycle_pnl_usd=1_400.0,
        ),
        PropAccountConfig(
            account_id="TS-100K-03",
            firm="TOPSTEP",
            router_protocol="PROJECTX",
            regime="COMBINE",
            realized_pnl_today_usd=0.0,
            total_cycle_pnl_usd=950.0,
        ),
        PropAccountConfig(
            account_id="TS-100K-04",
            firm="TOPSTEP",
            router_protocol="PROJECTX",
            regime="XFA",
            realized_pnl_today_usd=110.0,
            total_cycle_pnl_usd=4_750.0,
            xfa_profit_above_zero_usd=4_750.0,
            payouts_completed=0,
        ),
        PropAccountConfig(
            account_id="TS-100K-05",
            firm="TOPSTEP",
            router_protocol="PROJECTX",
            regime="XFA",
            realized_pnl_today_usd=95.0,
            total_cycle_pnl_usd=3_100.0,
            xfa_profit_above_zero_usd=3_100.0,
            payouts_completed=0,
        ),
        PropAccountConfig(
            account_id="MFFU-100K-01",
            firm="MYFUNDEDFUTURES",
            router_protocol="CROSSTRADE",
            regime="COMBINE",
            realized_pnl_today_usd=150.0,
            total_cycle_pnl_usd=2_100.0,
        ),
        PropAccountConfig(
            account_id="MFFU-100K-02",
            firm="MYFUNDEDFUTURES",
            router_protocol="CROSSTRADE",
            regime="COMBINE",
            realized_pnl_today_usd=0.0,
            total_cycle_pnl_usd=600.0,
        ),
        PropAccountConfig(
            account_id="MFFU-100K-03",
            firm="MYFUNDEDFUTURES",
            router_protocol="CROSSTRADE",
            regime="XFA",
            realized_pnl_today_usd=80.0,
            total_cycle_pnl_usd=4_900.0,
            xfa_profit_above_zero_usd=4_900.0,
            payouts_completed=0,
        ),
    )


class PropOrb15mSignalEngine:
    """
    Evaluates `MNQ`/`MES` 15-minute Opening Range Breakout (`15m ORB`) entries with
    relative-volume gating, `ATR`-scaled server-side stops, and `R:R` take-profits.
    """

    @staticmethod
    def evaluate_15m_orb(
        *,
        symbol: str,
        or_high: float,
        or_low: float,
        current_price: float,
        atr_14d: float,
        or_volume: float,
        avg_15m_volume: float,
        stop_atr_mult: float = 0.22,
        take_profit_rr: float = 2.0,
        min_rvol_pct: float = 100.0,
        slippage_ticks_per_side: float = 1.0,
    ) -> Orb15mSignal:
        spec = _get_prop_spec(symbol)
        hi = _require_finite_float("or_high", or_high, strictly_positive=True)
        lo = _require_finite_float("or_low", or_low, strictly_positive=True)
        if hi <= lo:
            raise ValueError(f"or_high ({hi}) must be strictly greater than or_low ({lo}).")
        px = _require_finite_float("current_price", current_price, strictly_positive=True)
        atr = _require_finite_float("atr_14d", atr_14d, strictly_positive=True)
        vol = _require_finite_float("or_volume", or_volume, min_val=0.0)
        avg_vol = _require_finite_float("avg_15m_volume", avg_15m_volume, strictly_positive=True)
        s_mult = _require_finite_float("stop_atr_mult", stop_atr_mult, strictly_positive=True, max_val=2.0)
        rr = _require_finite_float("take_profit_rr", take_profit_rr, strictly_positive=True, max_val=10.0)
        min_rvol = _require_finite_float("min_rvol_pct", min_rvol_pct, min_val=0.0, max_val=1_000.0)
        slip_t = _require_finite_float("slippage_ticks_per_side", slippage_ticks_per_side, min_val=0.0, max_val=20.0)

        or_range = round(hi - lo, 6)
        rvol_pct = (vol / avg_vol) * 100.0
        rvol_passed = rvol_pct >= min_rvol - 1e-9

        raw_stop_pts = max(spec.tick_size, _round_to_tick(s_mult * atr, spec.tick_size))
        tp_pts = max(spec.tick_size, _round_to_tick(raw_stop_pts * rr, spec.tick_size))

        stop_usd = raw_stop_pts * spec.multiplier_usd
        tp_usd = tp_pts * spec.multiplier_usd
        rt_cost = 2.0 * (spec.default_fee_per_side_usd + slip_t * spec.tick_value_usd)

        if px > hi:
            direction = "LONG"
            side: Optional[str] = "BUY"
            entry_p: Optional[float] = _round_to_tick(px, spec.tick_size)
            stop_p: Optional[float] = _round_to_tick(entry_p - raw_stop_pts, spec.tick_size)
            tp_p: Optional[float] = _round_to_tick(entry_p + tp_pts, spec.tick_size)
        elif px < lo:
            direction = "SHORT"
            side = "SELL"
            entry_p = _round_to_tick(px, spec.tick_size)
            stop_p = _round_to_tick(entry_p + raw_stop_pts, spec.tick_size)
            tp_p = _round_to_tick(entry_p - tp_pts, spec.tick_size)
        else:
            direction = "FLAT"
            side = None
            entry_p = None
            stop_p = None
            tp_p = None

        if direction != "FLAT" and (
            stop_p is None or stop_p <= 0.0 or tp_p is None or tp_p <= 0.0
        ):
            raise ValueError(
                f"Computed bracket prices must be strictly positive "
                f"(stop_price={stop_p}, take_profit_price={tp_p})."
            )

        actionable = direction != "FLAT" and rvol_passed
        rationale = (
            f"{spec.symbol} 15m ORB {direction} @ {px:.2f} (OR=[{lo:.2f}, {hi:.2f}], "
            f"RVOL={rvol_pct:.1f}% >= {min_rvol:.0f}%, stop={raw_stop_pts:.2f}pt/${stop_usd:.2f}, "
            f"TP={tp_pts:.2f}pt/${tp_usd:.2f})."
            if actionable
            else f"{spec.symbol} 15m ORB non-actionable (direction={direction}, RVOL={rvol_pct:.1f}% vs {min_rvol:.0f}%)."
        )

        return Orb15mSignal(
            symbol=spec.symbol,
            contract_name=spec.contract_name,
            or_high=round(hi, 4),
            or_low=round(lo, 4),
            or_range_points=round(or_range, 4),
            current_price=round(px, 4),
            atr_14d=round(atr, 4),
            rvol_pct=round(rvol_pct, 2),
            rvol_passed=rvol_passed,
            direction=direction,
            side=side,
            entry_price=entry_p,
            stop_distance_points=round(raw_stop_pts, 4),
            stop_price=stop_p,
            take_profit_points=round(tp_pts, 4),
            take_profit_price=tp_p,
            stop_usd_per_contract=round(stop_usd, 2),
            take_profit_usd_per_contract=round(tp_usd, 2),
            round_turn_cost_per_contract_usd=round(rt_cost, 2),
            actionable=actionable,
            rationale=rationale,
        )


class PropOrbCopyRouter:
    """
    Local-PC 8-Account EOD Copy-Router (`5x Topstep ProjectX + 3x MyFundedFutures CrossTrade`)
    enforcing Personal Device Rule, `±5 min` CPI/FOMC/NFP blackout, `>= 5s` hold timer,
    `50%` consistency cap, `$340 -> $210` two-regime HJB step-down, atomic server-side OCO
    brackets, and `+$4,500–$5,000` Payout #1 `$2,500+` buffer protection.
    """

    def __init__(
        self,
        accounts: Optional[Sequence[PropAccountConfig]] = None,
        *,
        combine_daily_vol_usd: float = HJB_COMBINE_DAILY_VOL_USD,
        xfa_daily_vol_usd: float = HJB_XFA_DAILY_VOL_USD,
    ) -> None:
        fleet = tuple(accounts) if accounts is not None else build_default_eight_account_fleet()
        self._validate_fleet_composition(fleet)
        self.accounts: Tuple[PropAccountConfig, ...] = fleet
        self.combine_daily_vol_usd = _require_finite_float(
            "combine_daily_vol_usd", combine_daily_vol_usd, strictly_positive=True
        )
        self.xfa_daily_vol_usd = _require_finite_float(
            "xfa_daily_vol_usd", xfa_daily_vol_usd, strictly_positive=True
        )
        if self.xfa_daily_vol_usd > self.combine_daily_vol_usd:
            raise ValueError(
                f"Two-regime HJB requires xfa_daily_vol_usd ({self.xfa_daily_vol_usd}) "
                f"<= combine_daily_vol_usd ({self.combine_daily_vol_usd})."
            )

    @staticmethod
    def _validate_fleet_composition(fleet: Sequence[PropAccountConfig]) -> None:
        if len(fleet) == 0:
            raise ValueError("PropOrbCopyRouter requires at least 1 account.")
        if len(fleet) > MAX_FLEET_ACCOUNTS:
            raise ValueError(f"Fleet exceeds max {MAX_FLEET_ACCOUNTS} accounts (got {len(fleet)}).")
        seen_ids = set()
        topstep_cnt = 0
        mffu_cnt = 0
        for acct in fleet:
            if acct.account_id in seen_ids:
                raise ValueError(f"Duplicate account_id in fleet: {acct.account_id!r}")
            seen_ids.add(acct.account_id)
            if acct.firm.upper() == "TOPSTEP":
                topstep_cnt += 1
            elif acct.firm.upper() == "MYFUNDEDFUTURES":
                mffu_cnt += 1
        if topstep_cnt > MAX_TOPSTEP_ACCOUNTS:
            raise ValueError(f"Topstep account count {topstep_cnt} exceeds cap {MAX_TOPSTEP_ACCOUNTS}.")
        if mffu_cnt > MAX_MFFU_ACCOUNTS:
            raise ValueError(f"MyFundedFutures account count {mffu_cnt} exceeds cap {MAX_MFFU_ACCOUNTS}.")

    def hjb_daily_vol_target(self, regime: str) -> float:
        """Returns `$340/day` for `COMBINE` or `$210/day` for `XFA`."""
        return self.combine_daily_vol_usd if regime.strip().upper() == "COMBINE" else self.xfa_daily_vol_usd

    def size_contracts_for_account(
        self,
        account: PropAccountConfig,
        stop_usd_per_contract: float,
        round_turn_cost_per_contract_usd: float,
    ) -> Tuple[float, int]:
        """Computes `(hjb_daily_vol_target_usd, contracts)` under two-regime HJB step-down."""
        vol_target = self.hjb_daily_vol_target(account.regime)
        risk_per_contract = _require_finite_float(
            "stop_usd_per_contract", stop_usd_per_contract, strictly_positive=True
        ) + _require_finite_float(
            "round_turn_cost_per_contract_usd", round_turn_cost_per_contract_usd, min_val=0.0
        )
        raw_qty = int(math.floor(vol_target / risk_per_contract))
        qty = max(0, min(account.max_micro_contracts, raw_qty))
        return round(vol_target, 2), qty

    def route_signal(
        self,
        signal: Orb15mSignal,
        *,
        now_ts_utc: float,
        macro_events: Sequence[MacroReleaseEvent] = (),
        env: Optional[Mapping[str, str]] = None,
        remote_host_flag: bool = False,
        hostname: Optional[str] = None,
        requested_payout_usd: float = 2_000.0,
    ) -> Dict[str, Any]:
        """
        Fans out an `Orb15mSignal` across the configured 8-account EOD fleet, applying
        every hard compliance guard before emitting atomic server-side OCO payloads.
        """
        device_check = check_personal_device_compliance(
            env=env,
            remote_host_flag=remote_host_flag,
            hostname=hostname,
        )
        blackout_check = check_macro_blackout(now_ts_utc, macro_events)

        decisions: List[AccountRouteDecision] = []
        spec = _get_prop_spec(signal.symbol)

        for acct in self.accounts:
            vol_target = self.hjb_daily_vol_target(acct.regime)
            payout_gate = (
                asdict(
                    evaluate_payout_one_gate(
                        acct.xfa_profit_above_zero_usd,
                        requested_payout_usd=requested_payout_usd,
                    )
                )
                if acct.regime.upper() == "XFA"
                else None
            )

            if not acct.enabled:
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status="SKIPPED_DISABLED",
                        reason="Account disabled in fleet configuration.",
                        consistency_check=None,
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            if acct.trailing_mode.strip().upper() != "EOD":
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status="BLOCKED_NON_EOD_TRAILING_TRAP",
                        reason=f"Only EOD drawdown accounts permitted (got {acct.trailing_mode!r}).",
                        consistency_check=None,
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            if not device_check.compliant:
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status="BLOCKED_PERSONAL_DEVICE_RULE",
                        reason=device_check.reason,
                        consistency_check=None,
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            if blackout_check.is_blackout:
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status="BLOCKED_MACRO_BLACKOUT",
                        reason=blackout_check.reason,
                        consistency_check=None,
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            if acct.regime.upper() == "XFA" and acct.payouts_completed >= MAX_PAYOUTS_BEFORE_LFA_API_BAN:
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status="BLOCKED_LFA_FIVE_PAYOUT_API_BAN",
                        reason=(
                            f"Account has {acct.payouts_completed} payouts (>= {MAX_PAYOUTS_BEFORE_LFA_API_BAN} "
                            "LFA automated-API ban threshold); retire to personal CME §1256."
                        ),
                        consistency_check=None,
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            if not signal.actionable or signal.side is None or signal.entry_price is None:
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status="NO_SIGNAL",
                        reason=signal.rationale,
                        consistency_check=None,
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            vol_target, qty = self.size_contracts_for_account(
                acct,
                signal.stop_usd_per_contract,
                signal.round_turn_cost_per_contract_usd,
            )
            if qty < 1:
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status="BLOCKED_RISK_BUDGET_TOO_SMALL",
                        reason=(
                            f"HJB daily vol target ${vol_target:.2f} < 1-contract risk "
                            f"${signal.stop_usd_per_contract + signal.round_turn_cost_per_contract_usd:.2f}."
                        ),
                        consistency_check=None,
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            projected_profit = qty * signal.take_profit_usd_per_contract
            cons = check_consistency_cap(
                acct.profit_target_usd,
                acct.realized_pnl_today_usd,
                projected_profit,
            )
            if not cons.allowed:
                decisions.append(
                    AccountRouteDecision(
                        account_id=acct.account_id,
                        firm=acct.firm,
                        router_protocol=acct.router_protocol,
                        regime=acct.regime,
                        trailing_mode=acct.trailing_mode,
                        hjb_daily_vol_target_usd=vol_target,
                        contracts=0,
                        routed=False,
                        status=cons.status,
                        reason=cons.reason,
                        consistency_check=asdict(cons),
                        payout_one_gate=payout_gate,
                        oco_payload=None,
                    )
                )
                continue

            eff_tp_price = signal.take_profit_price
            if cons.scale_factor < 1.0 - 1e-9 and eff_tp_price is not None:
                headroom = cons.remaining_daily_headroom_usd
                if headroom < spec.tick_value_usd - 1e-9:
                    decisions.append(
                        AccountRouteDecision(
                            account_id=acct.account_id,
                            firm=acct.firm,
                            router_protocol=acct.router_protocol,
                            regime=acct.regime,
                            trailing_mode=acct.trailing_mode,
                            hjb_daily_vol_target_usd=vol_target,
                            contracts=0,
                            routed=False,
                            status="BLOCKED_DAILY_CONSISTENCY_CAP",
                            reason=(
                                f"Remaining daily consistency headroom ${headroom:.2f} is below "
                                f"1-contract 1-tick value ${spec.tick_value_usd:.2f}."
                            ),
                            consistency_check=asdict(cons),
                            payout_one_gate=payout_gate,
                            oco_payload=None,
                        )
                    )
                    continue

                # Scale qty down first if needed so TP fits inside consistency headroom
                max_qty_for_1tick = int(math.floor(headroom / spec.tick_value_usd))
                if qty > max_qty_for_1tick:
                    qty = max(1, max_qty_for_1tick)

                max_tp_ticks = int(math.floor(headroom / (qty * spec.tick_value_usd)))
                if max_tp_ticks < 1:
                    decisions.append(
                        AccountRouteDecision(
                            account_id=acct.account_id,
                            firm=acct.firm,
                            router_protocol=acct.router_protocol,
                            regime=acct.regime,
                            trailing_mode=acct.trailing_mode,
                            hjb_daily_vol_target_usd=vol_target,
                            contracts=0,
                            routed=False,
                            status="BLOCKED_DAILY_CONSISTENCY_CAP",
                            reason=(
                                f"Remaining daily consistency headroom ${headroom:.2f} cannot fit "
                                f"even 1 tick for {qty} contract(s)."
                            ),
                            consistency_check=asdict(cons),
                            payout_one_gate=payout_gate,
                            oco_payload=None,
                        )
                    )
                    continue

                # Floor TP ticks so single-day profit can never breach 50% consistency cap
                max_pts_per_ct = max_tp_ticks * spec.tick_size
                if signal.side == "BUY":
                    eff_tp_price = _round_to_tick(signal.entry_price + max_pts_per_ct, spec.tick_size)
                else:
                    eff_tp_price = _round_to_tick(signal.entry_price - max_pts_per_ct, spec.tick_size)

            oco_payload = build_atomic_oco_payload(
                account_id=acct.account_id,
                router_protocol=acct.router_protocol,
                symbol=signal.symbol,
                side=signal.side,
                contracts=qty,
                entry_price=signal.entry_price,
                stop_loss_price=signal.stop_price,
                take_profit_price=eff_tp_price,
                order_type="MARKET",
            )

            decisions.append(
                AccountRouteDecision(
                    account_id=acct.account_id,
                    firm=acct.firm,
                    router_protocol=acct.router_protocol,
                    regime=acct.regime,
                    trailing_mode=acct.trailing_mode,
                    hjb_daily_vol_target_usd=vol_target,
                    contracts=qty,
                    routed=True,
                    status="ROUTED_ATOMIC_OCO",
                    reason=(
                        f"Routed {qty}x {signal.symbol} {signal.side} via {acct.router_protocol} "
                        f"({acct.regime} ${vol_target:.0f}/d HJB, server-side OCO SL={signal.stop_price}, TP={eff_tp_price})."
                    ),
                    consistency_check=asdict(cons),
                    payout_one_gate=payout_gate,
                    oco_payload=oco_payload,
                )
            )

        routed_count = sum(1 for d in decisions if d.routed)
        total_contracts = sum(d.contracts for d in decisions if d.routed)

        return {
            "engine": "FT-02_PROP_15M_ORB_COPY_ROUTER",
            "signal": asdict(signal),
            "personal_device_check": asdict(device_check),
            "macro_blackout_check": asdict(blackout_check),
            "fleet_summary": {
                "total_accounts": len(self.accounts),
                "topstep_accounts": sum(1 for a in self.accounts if a.firm.strip().upper() == "TOPSTEP"),
                "mffu_accounts": sum(1 for a in self.accounts if a.firm.strip().upper() == "MYFUNDEDFUTURES"),
                "routed_accounts": routed_count,
                "blocked_accounts": len(self.accounts) - routed_count,
                "total_micro_contracts_routed": total_contracts,
                "hjb_combine_daily_vol_usd": self.combine_daily_vol_usd,
                "hjb_xfa_daily_vol_usd": self.xfa_daily_vol_usd,
            },
            "account_decisions": [asdict(d) for d in decisions],
        }


# ══════════════════════════════════════════════════════════════════════════════
# 6. DEFAULT SNAPSHOT HELPER (FOR SERVER & CLI)
# ══════════════════════════════════════════════════════════════════════════════


def build_default_prop_orb_snapshot(
    *,
    symbol: str = "MNQ",
    current_price: float = 21_485.50,
    or_high: float = 21_478.00,
    or_low: float = 21_432.00,
    atr_14d: float = 165.0,
) -> Dict[str, Any]:
    """
    Produces a deterministic, strictly finite, JSON-safe snapshot of the `FT-02`
    Local-PC `MNQ`/`MES` `15m ORB` engine and 8-account EOD copy-router (`5x Topstep`
    `ProjectX` + `3x MyFundedFutures` `CrossTrade`).
    """
    signal = PropOrb15mSignalEngine.evaluate_15m_orb(
        symbol=symbol,
        or_high=or_high,
        or_low=or_low,
        current_price=current_price,
        atr_14d=atr_14d,
        or_volume=14_800.0,
        avg_15m_volume=10_500.0,
        stop_atr_mult=0.22,
        take_profit_rr=2.0,
    )
    router = PropOrbCopyRouter()
    now_ts = 1_765_120_800.0  # 2025-12-07T15:20:00Z (outside macro blackout)
    upcoming_events = (
        MacroReleaseEvent(event_type="CPI", release_ts_utc=now_ts + 7_200.0, label="US CPI YoY"),
        MacroReleaseEvent(event_type="FOMC", release_ts_utc=now_ts + 86_400.0, label="FOMC Rate Decision"),
        MacroReleaseEvent(event_type="NFP", release_ts_utc=now_ts + 172_800.0, label="US Non-Farm Payrolls"),
    )
    fanout = router.route_signal(
        signal,
        now_ts_utc=now_ts,
        macro_events=upcoming_events,
        env={},  # Deterministic local-PC check independent of caller shell proxy env
        remote_host_flag=False,
        hostname="mfams-local-desktop",
    )
    fanout["min_hold_check_sample"] = asdict(check_min_hold_timer(now_ts, now_ts + 12.5))
    fanout["payout_one_gate_samples"] = {
        "ready_4750_withdraw_2000": asdict(evaluate_payout_one_gate(4_750.0, requested_payout_usd=2_000.0)),
        "blocked_3100_withdraw_2000": asdict(evaluate_payout_one_gate(3_100.0, requested_payout_usd=2_000.0)),
    }
    return fanout
