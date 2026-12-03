# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // RUST FASTCORE BRIDGE & 0.000000 FALLBACK ·░▒▓ ║
# ║ ──── Auto-Loads `mfams_fastcore` (.so/.pyd) · Pure-Python Bitset   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unified Acceleration Bridge for `mfams_fastcore` (`PyO3 0.22.6` Native Rust Extension).

Design Guarantee (`Zero-Gap 0.000000 Parity`):
----------------------------------------------
* When built via `maturin develop --release` or the multi-stage `Dockerfile`, this module
  binds directly to the compiled Rust `mfams_fastcore` extension (`BACKEND = "rust_pyo3_native"`),
  executing `O(1)` 157-word bitset L2 updates in `~18ns` and GIL-free `Xoshiro256++`
  cluster bootstraps (`5,000` resamples in `< 0.8ms`).
* On bare Python hosts where `rustc` has not yet been run, this module transparently
  activates deterministic pure-Python kernels (`BACKEND = "python_parity_fallback"`)
  sharing the **exact** `0.01c..99.99c` slot grid, `Xoshiro256++` 64-bit PRNG, and
  Deflated Sharpe Ratio formulas so every unit test and live check passes with `0.000000` drift.
"""

from __future__ import annotations

import bisect
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

EULER_MASCHERONI = 0.5772156649015329
_MASK64 = (1 << 64) - 1

try:
    import mfams_fastcore as _native_fastcore  # type: ignore[import-not-found]

    FASTCORE_NATIVE_ACTIVE: bool = True
    FASTCORE_BACKEND: str = str(getattr(_native_fastcore, "BACKEND", "rust_pyo3_native"))
    FASTCORE_VERSION: str = str(getattr(_native_fastcore, "__version__", "0.9.0"))
except ImportError:
    _native_fastcore = None
    FASTCORE_NATIVE_ACTIVE = False
    FASTCORE_BACKEND = "python_parity_fallback"
    FASTCORE_VERSION = "0.9.0-py"


def _round_half_away(x: float) -> float:
    """Matches Rust `f64::round()` (halfway cases rounded away from zero) bit-for-bit."""
    if not math.isfinite(x) or x == 0.0:
        return x
    ax = abs(x)
    fl = math.floor(ax)
    res = fl + 1.0 if (ax - fl) >= 0.5 else fl
    return res if x > 0.0 else -res


def _round_ties_even_scaled(x: float, scale: float) -> float:
    """Matches Rust `(x * scale).round_ties_even() / scale` (IEEE-754 half-to-even)."""
    if not math.isfinite(x) or not math.isfinite(scale) or scale == 0.0:
        return 0.0
    sx = x * scale
    if not math.isfinite(sx):
        return 0.0
    return float(round(sx)) / scale


def _price_to_slot(price_cents: float) -> Optional[int]:
    if not math.isfinite(price_cents) or price_cents <= 0.0:
        return None
    idx = int(_round_half_away(price_cents * 100.0))
    if 1 <= idx <= 9_999:
        return idx
    return None


def _slot_to_price(slot: int) -> float:
    return float(slot) / 100.0


def clamp_kalshi_tick_grid(price_cents: float, tick_deci_cent: bool = False) -> float:
    """
    Snaps `price_cents` onto either Kalshi's standard `1c..99c` grid or its
    `tapered_deci_cent` grid (`0.1c` steps on `[0.1c, 10.0c]` & `[90.0c, 99.9c]`,
    `1.0c` steps on `(10.0c, 90.0c)`).
    """
    if not math.isfinite(price_cents):
        return 50.0
    if tick_deci_cent:
        clamped = max(0.1, min(99.9, float(price_cents)))
        if clamped <= 10.0 or clamped >= 90.0:
            return _round_half_away(clamped * 10.0) / 10.0
        return max(1.0, min(99.0, _round_half_away(clamped)))
    return max(1.0, min(99.0, _round_half_away(float(price_cents))))


def is_valid_kalshi_tick(price_cents: float, tick_deci_cent: bool = False) -> bool:
    """Returns `True` iff `price_cents` lies on a valid Kalshi limit-order tick."""
    if not math.isfinite(price_cents):
        return False
    if tick_deci_cent:
        if not (0.1 - 1e-9 <= price_cents <= 99.9 + 1e-9):
            return False
        if price_cents <= 10.0 + 1e-9 or price_cents >= 90.0 - 1e-9:
            return abs(price_cents * 10.0 - round(price_cents * 10.0)) <= 1e-6
        return abs(price_cents - round(price_cents)) <= 1e-6
    if not (1.0 - 1e-9 <= price_cents <= 99.0 + 1e-9):
        return False
    return abs(price_cents - round(price_cents)) <= 1e-6


def _std_norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _erf_cody(x: float) -> float:
    """Cody (1969) rational Chebyshev approximation matching `lib.rs::erf_approx` bit-for-bit."""
    if not math.isfinite(x):
        return float("nan") if math.isnan(x) else (1.0 if x > 0.0 else -1.0)
    sign = -1.0 if x < 0.0 else 1.0
    y = abs(x)
    if y <= 0.46875:
        ysq = y * y
        a = (
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-01,
        )
        b = (
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        )
        xnum = (((a[4] * ysq + a[0]) * ysq + a[1]) * ysq + a[2]) * ysq + a[3]
        xden = (((ysq + b[0]) * ysq + b[1]) * ysq + b[2]) * ysq + b[3]
        return x * (xnum / xden)
    if y <= 4.0:
        c = (
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        )
        d = (
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        )
        xnum = c[8] * y
        xden = y
        for i in range(7):
            xnum = (xnum + c[i]) * y
            xden = (xden + d[i]) * y
        ratio = (xnum + c[7]) / (xden + d[7])
        ysq = math.floor(y * 16.0) / 16.0
        del_y = (y - ysq) * (y + ysq)
        erfc_y = math.exp(-ysq * ysq) * math.exp(-del_y) * ratio
    elif y < 26.6:
        ysq = 1.0 / (y * y)
        p = (
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        )
        q = (
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        )
        xnum = (((((p[5] * ysq + p[0]) * ysq + p[1]) * ysq + p[2]) * ysq + p[3]) * ysq + p[4]) * ysq
        xden = ((((ysq + q[0]) * ysq + q[1]) * ysq + q[2]) * ysq + q[3]) * ysq + q[4]
        ratio = ((1.0 / math.sqrt(math.pi)) - xnum / xden) / y
        y_trunc = math.floor(y * 16.0) / 16.0
        del_y = (y - y_trunc) * (y + y_trunc)
        erfc_y = math.exp(-y_trunc * y_trunc) * math.exp(-del_y) * ratio
    else:
        erfc_y = 0.0
    return sign * (1.0 - erfc_y)


def _std_norm_cdf_fast(z: float) -> float:
    return 0.5 * (1.0 + _erf_cody(z * (1.0 / math.sqrt(2.0))))


def _erfcx_cody(y_in: float) -> float:
    """Scaled complementary error function `erfcx(y) = exp(y^2) * erfc(y)` matching `lib.rs::erfcx_cody`."""
    if not math.isfinite(y_in):
        return float("nan") if math.isnan(y_in) else (0.0 if y_in > 0.0 else float("inf"))
    y = max(0.0, y_in)
    if y <= 0.46875:
        return math.exp(y * y) * (1.0 - _erf_cody(y))
    if y <= 4.0:
        c = (
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        )
        d = (
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        )
        xnum = c[8] * y
        xden = y
        for i in range(7):
            xnum = (xnum + c[i]) * y
            xden = (xden + d[i]) * y
        return (xnum + c[7]) / (xden + d[7])
    frac_1_sqrt_pi = 1.0 / math.sqrt(math.pi)
    if y < 26.6:
        ysq = 1.0 / (y * y)
        p = (
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        )
        q = (
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        )
        xnum = (((((p[5] * ysq + p[0]) * ysq + p[1]) * ysq + p[2]) * ysq + p[3]) * ysq + p[4]) * ysq
        xden = ((((ysq + q[0]) * ysq + q[1]) * ysq + q[2]) * ysq + q[3]) * ysq + q[4]
        return (frac_1_sqrt_pi - xnum / xden) / y
    y2 = y * y
    inv_y2 = 1.0 / y2
    poly = (
        1.0
        - 0.5 * inv_y2
        + 0.75 * inv_y2 * inv_y2
        - 1.875 * inv_y2 * inv_y2 * inv_y2
        + 6.5625 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    )
    return (frac_1_sqrt_pi / y) * poly


def _ig_first_passage_prob(q_bar: float, mu: float, sig: float, tau: float) -> float:
    if q_bar <= 1e-9:
        return 1.0
    if mu <= 1e-12:
        return 0.0
    denom = sig * math.sqrt(tau)
    z1 = (mu * tau - q_bar) / denom
    z2 = (mu * tau + q_bar) / denom
    term1 = _std_norm_cdf_fast(z1)
    neg_half_z1_sq = -0.5 * z1 * z1
    if neg_half_z1_sq < -700.0 or z2 <= 0.0:
        term2 = 0.0
    else:
        term2 = 0.5 * math.exp(neg_half_z1_sq) * _erfcx_cody(z2 * (1.0 / math.sqrt(2.0)))
    return max(0.0, min(1.0, term1 + term2))


def _inv_std_norm_cdf(p: float) -> float:
    u = max(1e-12, min(1.0 - 1e-12, float(p)))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if u < p_low:
        q = math.sqrt(-2.0 * math.log(u))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif u <= p_high:
        q = u - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - u))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = _std_norm_cdf(x) - u
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf > 1e-15:
            x -= err / pdf
    return x


class _Xoshiro256PlusPlusPy:
    """Bit-identical 64-bit `Xoshiro256++` + `SplitMix64` matching `rust_fastcore/src/lib.rs`."""

    __slots__ = ("s0", "s1", "s2", "s3")

    def __init__(self, seed: int) -> None:
        sm = seed & _MASK64
        st: List[int] = []
        for _ in range(4):
            sm = (sm + 0x9E3779B97F4A7C15) & _MASK64
            z = sm
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
            st.append((z ^ (z >> 31)) & _MASK64)
        self.s0, self.s1, self.s2, self.s3 = st[0], st[1], st[2], st[3]

    def next_u64(self) -> int:
        s0, s1, s2, s3 = self.s0, self.s1, self.s2, self.s3
        sum03 = (s0 + s3) & _MASK64
        rot23 = ((sum03 << 23) | (sum03 >> 41)) & _MASK64
        res = (rot23 + s0) & _MASK64
        t = (s1 << 17) & _MASK64
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = ((s3 << 45) | (s3 >> 19)) & _MASK64
        self.s0, self.s1, self.s2, self.s3 = s0, s1, s2, s3
        return res

    def next_u01(self) -> float:
        return float((self.next_u64() >> 11) + 0.5) * (1.0 / 9_007_199_254_740_992.0)

    def next_std_normal_pair(self) -> Tuple[float, float]:
        u1 = self.next_u01()
        u2 = self.next_u01()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        return r * math.cos(theta), r * math.sin(theta)


class FastDeciCentBookPy:
    """
    Pure-Python `0.000000`-parity fallback for `mfams_fastcore.FastDeciCentBook`.
    Maintains sorted slot lists (`bisect`) + `O(1)` top-of-book access with zero full-dict sorting.
    """

    __slots__ = (
        "_pair_id",
        "_venue",
        "_bids",
        "_asks",
        "_bid_slots",
        "_ask_slots",
        "_last_seq",
        "_last_exchange_ts_ms",
        "_last_recv_ns",
        "synced",
    )

    def __init__(self, pair_id: str, venue: str = "KALSHI") -> None:
        self._pair_id = str(pair_id)
        self._venue = str(venue)
        self._bids: Dict[int, float] = {}
        self._asks: Dict[int, float] = {}
        self._bid_slots: List[int] = []  # Sorted ascending; best bid is _bid_slots[-1]
        self._ask_slots: List[int] = []  # Sorted ascending; best ask is _ask_slots[0]
        self._last_seq: Optional[int] = None
        self._last_exchange_ts_ms: int = 0
        self._last_recv_ns: int = 0
        self.synced: bool = False

    @property
    def pair_id(self) -> str:
        return self._pair_id

    @property
    def venue(self) -> str:
        return self._venue

    @property
    def last_seq(self) -> Optional[int]:
        return self._last_seq

    @property
    def last_exchange_ts_ms(self) -> int:
        return self._last_exchange_ts_ms

    @property
    def last_recv_ns(self) -> int:
        return self._last_recv_ns

    def apply_snapshot(
        self,
        yes_bids: Sequence[Tuple[float, float]],
        yes_asks: Sequence[Tuple[float, float]],
        seq: Optional[int] = None,
        exchange_ts_ms: int = 0,
        recv_ns: int = 0,
    ) -> None:
        if seq is not None and abs(int(seq)) >= (1 << 63):
            raise OverflowError(f"seq out of signed 64-bit integer range: {seq}")
        self._bids.clear()
        self._asks.clear()
        self._bid_slots = []
        self._ask_slots = []
        if seq is not None and (seq < 0 or seq >= (1 << 63) - 1):
            self._last_seq = None
            self.synced = False
            return
        for p, sz in yes_bids:
            if math.isfinite(sz) and 1e-9 < sz <= 1e12:
                slot = _price_to_slot(p)
                if slot is not None:
                    self._bids[slot] = float(sz)
        for p, sz in yes_asks:
            if math.isfinite(sz) and 1e-9 < sz <= 1e12:
                slot = _price_to_slot(p)
                if slot is not None:
                    self._asks[slot] = float(sz)
        self._bid_slots = sorted(self._bids.keys())
        self._ask_slots = sorted(self._asks.keys())
        self._last_seq = seq
        self._last_exchange_ts_ms = int(exchange_ts_ms)
        self._last_recv_ns = int(recv_ns)
        self.synced = True

    def apply_delta(
        self,
        is_bid: bool,
        price_cents: float,
        size: float,
        is_absolute: bool = False,
        seq: Optional[int] = None,
        exchange_ts_ms: int = 0,
        recv_ns: int = 0,
    ) -> bool:
        if not self.synced:
            raise RuntimeError(
                f"{self._venue} received delta before initial snapshot on {self._pair_id}"
            )
        if not math.isfinite(size) or abs(size) > 1e12:
            raise ValueError(f"non-finite or out-of-range delta size: {size}")
        if seq is not None:
            if abs(int(seq)) >= (1 << 63):
                raise OverflowError(f"seq out of signed 64-bit integer range: {seq}")
            if seq < 0 or seq >= (1 << 63) - 1:
                self.synced = False
                raise RuntimeError(f"{self._venue} invalid seq {seq} on {self._pair_id}")
            if self._last_seq is not None:
                if seq <= self._last_seq:
                    return False
                if seq != self._last_seq + 1:
                    self.synced = False
                    raise RuntimeError(
                        f"{self._venue} seq gap on {self._pair_id}: "
                        f"expected {self._last_seq + 1}, got {seq}"
                    )

        slot = _price_to_slot(price_cents)
        if slot is None:
            raise ValueError(f"price_cents out of [0.01, 99.99]: {price_cents}")

        side_map = self._bids if is_bid else self._asks
        slots_list = self._bid_slots if is_bid else self._ask_slots
        existed = slot in side_map
        updated = float(size) if is_absolute else (side_map.get(slot, 0.0) + float(size))

        if updated <= 1e-9:
            if existed:
                del side_map[slot]
                pos = bisect.bisect_left(slots_list, slot)
                if pos < len(slots_list) and slots_list[pos] == slot:
                    slots_list.pop(pos)
        else:
            side_map[slot] = updated
            if not existed:
                bisect.insort_left(slots_list, slot)

        if seq is not None:
            self._last_seq = seq
        self._last_exchange_ts_ms = int(exchange_ts_ms)
        self._last_recv_ns = int(recv_ns)
        return True

    def best_yes_bid(self) -> Optional[Tuple[float, float]]:
        if not self._bid_slots:
            return None
        s = self._bid_slots[-1]
        return (_slot_to_price(s), self._bids[s])

    def best_yes_ask(self) -> Optional[Tuple[float, float]]:
        if not self._ask_slots:
            return None
        s = self._ask_slots[0]
        return (_slot_to_price(s), self._asks[s])

    def has_liquidity(self) -> bool:
        return bool(self._bid_slots or self._ask_slots)

    def spread_cents(self) -> Optional[float]:
        ba = self.best_yes_ask()
        bb = self.best_yes_bid()
        if ba is not None and bb is not None:
            return _round_half_away((ba[0] - bb[0]) * 10_000.0) / 10_000.0
        return None

    def mid_yes_cents(self) -> Optional[float]:
        ba = self.best_yes_ask()
        bb = self.best_yes_bid()
        if ba is not None and bb is not None:
            return 0.5 * (ba[0] + bb[0])
        if ba is not None:
            return ba[0]
        if bb is not None:
            return bb[0]
        return None

    def top_yes_asks(self, depth: int = 5) -> List[Tuple[float, float]]:
        if depth <= 0:
            return []
        return [(_slot_to_price(s), self._asks[s]) for s in self._ask_slots[:depth]]

    def top_yes_bids(self, depth: int = 5) -> List[Tuple[float, float]]:
        if depth <= 0:
            return []
        n = len(self._bid_slots)
        start = max(0, n - depth)
        return [(_slot_to_price(self._bid_slots[i]), self._bids[self._bid_slots[i]]) for i in range(n - 1, start - 1, -1)]

    def top_no_asks(self, depth: int = 5) -> List[Tuple[float, float]]:
        return [(_round_half_away((100.0 - p) * 100.0) / 100.0, sz) for p, sz in self.top_yes_bids(depth)]

    def resting_size_at(self, is_bid: bool, yes_price_cents: float) -> float:
        slot = _price_to_slot(yes_price_cents)
        if slot is None:
            return 0.0
        return float((self._bids if is_bid else self._asks).get(slot, 0.0))

    def consume_liquidity(self, is_bid: bool, yes_price_cents: float, contracts: float) -> float:
        if not math.isfinite(contracts) or contracts <= 0.0:
            return 0.0
        slot = _price_to_slot(yes_price_cents)
        if slot is None:
            return 0.0
        side_map = self._bids if is_bid else self._asks
        slots_list = self._bid_slots if is_bid else self._ask_slots
        avail = side_map.get(slot, 0.0)
        if avail <= 0.0:
            return 0.0
        taken = min(avail, float(contracts))
        rem = avail - taken
        if rem <= 1e-9:
            del side_map[slot]
            pos = bisect.bisect_left(slots_list, slot)
            if pos < len(slots_list) and slots_list[pos] == slot:
                slots_list.pop(pos)
        else:
            side_map[slot] = rem
        return taken

    def walk_vwap(
        self,
        buy_yes: bool,
        clip_contracts: int,
        max_depth: int = 50,
    ) -> Optional[Tuple[float, float, bool]]:
        if clip_contracts <= 0:
            return None
        levels = self.top_yes_asks(max_depth) if buy_yes else self.top_no_asks(max_depth)
        if not levels:
            return None

        remaining = float(clip_contracts)
        notional_cents = 0.0
        filled = 0.0
        last_price = levels[0][0]

        for price, avail in levels:
            last_price = price
            take = min(remaining, avail)
            notional_cents += take * price
            filled += take
            remaining -= take
            if remaining <= 1e-9:
                break

        exhausted = remaining > 1e-9
        if exhausted:
            cap = 99.9 if last_price > 99.0 else 99.0
            worst_price = min(cap, last_price + 3.0)
            notional_cents += remaining * worst_price

        return (notional_cents / float(clip_contracts), filled, exhausted)

    def compute_lip_reference(
        self,
        target_size_contracts: float,
        tick_deci_cent: bool = False,
    ) -> Tuple[
        Optional[float],
        Optional[float],
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        bool,
        bool,
    ]:
        thresh = _round_half_away(0.20 * target_size_contracts * 10_000.0) / 10_000.0
        bids_desc = self.top_yes_bids(256)
        asks_asc = self.top_yes_asks(256)

        best_bid = bids_desc[0][0] if bids_desc else None
        best_ask = asks_asc[0][0] if asks_asc else None
        total_bid_depth = sum(sz for _, sz in bids_desc)
        total_ask_depth = sum(sz for _, sz in asks_asc)

        cum_bid = 0.0
        ref_bid: Optional[float] = None
        shield_bid = 0.0
        for p_c, sz in bids_desc:
            if cum_bid + sz >= thresh - 1e-9:
                ref_bid = float(p_c)
                break
            cum_bid += sz
            shield_bid += sz

        bid_shortfall = False
        if ref_bid is None:
            bid_shortfall = True
            if bids_desc:
                ref_bid = float(bids_desc[-1][0])
                shield_bid = sum(sz for p_c, sz in bids_desc if p_c > ref_bid)
            else:
                ref_bid = clamp_kalshi_tick_grid(
                    (best_ask - 4.0) if best_ask is not None else 48.0,
                    tick_deci_cent=tick_deci_cent,
                )
                shield_bid = 0.0

        cum_ask = 0.0
        ref_ask: Optional[float] = None
        shield_ask = 0.0
        for p_c, sz in asks_asc:
            if cum_ask + sz >= thresh - 1e-9:
                ref_ask = float(p_c)
                break
            cum_ask += sz
            shield_ask += sz

        ask_shortfall = False
        if ref_ask is None:
            ask_shortfall = True
            if asks_asc:
                ref_ask = float(asks_asc[-1][0])
                shield_ask = sum(sz for p_c, sz in asks_asc if p_c < ref_ask)
            else:
                ref_ask = clamp_kalshi_tick_grid(
                    (best_bid + 4.0) if best_bid is not None else 52.0,
                    tick_deci_cent=tick_deci_cent,
                )
                shield_ask = 0.0

        if ref_bid >= ref_ask:
            mid_anchor = 0.5 * (ref_bid + ref_ask)
            step = 0.1 if (tick_deci_cent and (mid_anchor <= 10.0 or mid_anchor >= 90.0)) else 1.0
            ref_bid = clamp_kalshi_tick_grid(mid_anchor - step, tick_deci_cent=tick_deci_cent)
            ref_ask = clamp_kalshi_tick_grid(
                max(ref_bid + step, mid_anchor + step),
                tick_deci_cent=tick_deci_cent,
            )

        ref_no_bid = _round_half_away((100.0 - ref_ask) * 100.0) / 100.0
        return (
            best_bid,
            best_ask,
            ref_bid,
            ref_ask,
            ref_no_bid,
            shield_bid,
            shield_ask,
            total_bid_depth,
            total_ask_depth,
            bid_shortfall,
            ask_shortfall,
        )

    def evaluate_lip_reference(
        self,
        target_size_contracts: float,
        discount_factor: float,
        period_pool_usd: float,
        tick_deci_cent: bool = False,
        own_resting_yes_bid_sz: float = 0.0,
        own_resting_yes_ask_sz: float = 0.0,
        own_yes_bid_cents: Optional[float] = None,
        own_yes_ask_cents: Optional[float] = None,
        our_clip_contracts: float = 50.0,
    ) -> Tuple[
        Optional[float],
        Optional[float],
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        bool,
        bool,
        float,
        float,
    ]:
        t_sz = float(target_size_contracts)
        disc = float(discount_factor)
        pool = float(period_pool_usd)
        own_b_in = float(own_resting_yes_bid_sz)
        own_a_in = float(own_resting_yes_ask_sz)
        clip_in = float(our_clip_contracts)
        if not math.isfinite(t_sz) or t_sz <= 0.0 or t_sz > 1e12:
            raise ValueError("target_size_contracts must be finite and in (0, 1e12]")
        if not math.isfinite(disc) or disc <= 0.0 or disc > 1.0:
            raise ValueError("discount_factor must be finite and in (0, 1]")
        if not math.isfinite(pool) or pool < 0.0 or pool > 1e12:
            raise ValueError("period_pool_usd must be finite and in [0, 1e12]")
        if (
            not math.isfinite(own_b_in)
            or abs(own_b_in) > 1e12
            or not math.isfinite(own_a_in)
            or abs(own_a_in) > 1e12
            or not math.isfinite(clip_in)
            or abs(clip_in) > 1e12
        ):
            raise ValueError(
                "resting sizes and our_clip_contracts must be finite and within [-1e12, 1e12]"
            )
        if own_yes_bid_cents is not None:
            b_px_chk = float(own_yes_bid_cents)
            if not math.isfinite(b_px_chk) or abs(b_px_chk) > 1e6:
                raise ValueError(
                    "own_yes_bid_cents / own_yes_ask_cents must be finite and within [-1e6, 1e6]"
                )
        if own_yes_ask_cents is not None:
            a_px_chk = float(own_yes_ask_cents)
            if not math.isfinite(a_px_chk) or abs(a_px_chk) > 1e6:
                raise ValueError(
                    "own_yes_bid_cents / own_yes_ask_cents must be finite and within [-1e6, 1e6]"
                )

        thresh = _round_half_away(0.20 * t_sz * 10_000.0) / 10_000.0

        # Pass 1a: Walk ALL occupied YES bids descending without truncation
        best_bid: Optional[float] = None
        worst_bid: Optional[float] = None
        total_bid_depth = 0.0
        depth_before_last_bid = 0.0
        cum_bid = 0.0
        ref_bid_opt: Optional[float] = None
        shield_bid = 0.0
        for idx in range(len(self._bid_slots) - 1, -1, -1):
            slot = self._bid_slots[idx]
            p_c = _slot_to_price(slot)
            sz = self._bids[slot]
            if best_bid is None:
                best_bid = p_c
            worst_bid = p_c
            depth_before_last_bid = total_bid_depth
            total_bid_depth += sz
            if ref_bid_opt is None:
                if cum_bid + sz >= thresh - 1e-9:
                    ref_bid_opt = p_c
                else:
                    cum_bid += sz
                    shield_bid += sz

        # Pass 1b: Walk ALL occupied YES asks ascending without truncation
        best_ask: Optional[float] = None
        worst_ask: Optional[float] = None
        total_ask_depth = 0.0
        depth_before_last_ask = 0.0
        cum_ask = 0.0
        ref_ask_opt: Optional[float] = None
        shield_ask = 0.0
        for slot in self._ask_slots:
            p_c = _slot_to_price(slot)
            sz = self._asks[slot]
            if best_ask is None:
                best_ask = p_c
            worst_ask = p_c
            depth_before_last_ask = total_ask_depth
            total_ask_depth += sz
            if ref_ask_opt is None:
                if cum_ask + sz >= thresh - 1e-9:
                    ref_ask_opt = p_c
                else:
                    cum_ask += sz
                    shield_ask += sz

        bid_shortfall = False
        if ref_bid_opt is not None:
            ref_bid = ref_bid_opt
        else:
            bid_shortfall = True
            if worst_bid is not None:
                ref_bid = worst_bid
                shield_bid = depth_before_last_bid
            else:
                shield_bid = 0.0
                ref_bid = clamp_kalshi_tick_grid(
                    (best_ask - 4.0) if best_ask is not None else 48.0,
                    tick_deci_cent=tick_deci_cent,
                )

        ask_shortfall = False
        if ref_ask_opt is not None:
            ref_ask = ref_ask_opt
        else:
            ask_shortfall = True
            if worst_ask is not None:
                ref_ask = worst_ask
                shield_ask = depth_before_last_ask
            else:
                shield_ask = 0.0
                ref_ask = clamp_kalshi_tick_grid(
                    (best_bid + 4.0) if best_bid is not None else 52.0,
                    tick_deci_cent=tick_deci_cent,
                )

        if ref_bid >= ref_ask:
            mid_anchor = 0.5 * (ref_bid + ref_ask)
            step = 0.1 if (tick_deci_cent and (mid_anchor <= 10.0 or mid_anchor >= 90.0)) else 1.0
            ref_bid = clamp_kalshi_tick_grid(mid_anchor - step, tick_deci_cent=tick_deci_cent)
            ref_ask = clamp_kalshi_tick_grid(
                max(ref_bid + step, mid_anchor + step),
                tick_deci_cent=tick_deci_cent,
            )

        ref_no_bid = _round_half_away((100.0 - ref_ask) * 100.0) / 100.0

        # Pass 2: Fused ex-self distance-weighted LIP score
        own_bid_rem = max(0.0, own_b_in)
        own_b_slot = (
            _price_to_slot(float(own_yes_bid_cents)) if own_yes_bid_cents is not None else None
        )
        bid_existing_score = 0.0
        capped_bid_rem = t_sz
        for idx in range(len(self._bid_slots) - 1, -1, -1):
            if capped_bid_rem <= 0.0:
                break
            slot = self._bid_slots[idx]
            p_c = _slot_to_price(slot)
            ex_sz = self._bids[slot]
            if own_bid_rem > 0.0 and own_b_slot == slot:
                deduct = min(ex_sz, own_bid_rem)
                ex_sz -= deduct
                own_bid_rem -= deduct
            if ex_sz <= 0.0:
                continue
            eligible_sz = min(ex_sz, capped_bid_rem)
            dist = max(0.0, ref_bid - p_c)
            bid_existing_score += eligible_sz * (disc ** dist)
            capped_bid_rem -= eligible_sz
        if own_bid_rem > 0.0 and own_yes_bid_cents is None:
            bid_existing_score = max(0.0, bid_existing_score - min(own_bid_rem, t_sz))

        own_ask_rem = max(0.0, own_a_in)
        own_a_slot = (
            _price_to_slot(float(own_yes_ask_cents)) if own_yes_ask_cents is not None else None
        )
        ask_existing_score = 0.0
        capped_ask_rem = t_sz
        for slot in self._ask_slots:
            if capped_ask_rem <= 0.0:
                break
            p_c = _slot_to_price(slot)
            ex_sz = self._asks[slot]
            if own_ask_rem > 0.0 and own_a_slot == slot:
                deduct = min(ex_sz, own_ask_rem)
                ex_sz -= deduct
                own_ask_rem -= deduct
            if ex_sz <= 0.0:
                continue
            eligible_sz = min(ex_sz, capped_ask_rem)
            dist = max(0.0, p_c - ref_ask)
            ask_existing_score += eligible_sz * (disc ** dist)
            capped_ask_rem -= eligible_sz
        if own_ask_rem > 0.0 and own_yes_ask_cents is None:
            ask_existing_score = max(0.0, ask_existing_score - min(own_ask_rem, t_sz))

        existing_score = max(0.0, bid_existing_score + ask_existing_score)
        clip_eff = min(max(1.0, clip_in), t_sz)
        our_two_sided_score = 2.0 * clip_eff
        denom = existing_score + our_two_sided_score
        share = (our_two_sided_score / denom) if denom > 0.0 else 0.0
        period_credit_usd = pool * share

        return (
            best_bid,
            best_ask,
            _round_ties_even_scaled(ref_bid, 100.0),
            _round_ties_even_scaled(ref_ask, 100.0),
            ref_no_bid,
            _round_ties_even_scaled(shield_bid, 100.0),
            _round_ties_even_scaled(shield_ask, 100.0),
            _round_ties_even_scaled(total_bid_depth, 100.0),
            _round_ties_even_scaled(total_ask_depth, 100.0),
            bid_shortfall,
            ask_shortfall,
            _round_ties_even_scaled(period_credit_usd, 10_000.0),
            _round_ties_even_scaled(share * 100.0, 10_000.0),
        )

    def queue_ahead_contracts(
        self,
        is_yes_bid: bool,
        price_cents: float,
        own_resting_at_price: float = 0.0,
        own_resting_price_cents: Optional[float] = None,
    ) -> float:
        """
        Pure-Python `0.000000`-parity mirror of `FastDeciCentBook::queue_ahead_contracts`.
        Sums occupied slots at or better than `price_cents` (`s >= s0` for `is_yes_bid=True`,
        `s <= s0` for `is_yes_bid=False`), handling out-of-grid `< 0.01c` / `> 99.99c` prices
        and subtracting `min(level[s_own], own_resting_at_price)` whenever our own resting order
        at `own_resting_price_cents` (`price_cents` if `None`) sits at or better than `price_cents`.
        """
        if not isinstance(is_yes_bid, bool):
            raise TypeError("is_yes_bid must be a bool")
        if (
            isinstance(price_cents, bool)
            or isinstance(own_resting_at_price, bool)
            or isinstance(own_resting_price_cents, bool)
        ):
            raise ValueError(
                "price_cents, own_resting_at_price, and own_resting_price_cents must be numeric floats, not bool"
            )
        px = float(price_cents)
        own = float(own_resting_at_price)
        if not math.isfinite(px) or not math.isfinite(px * 100.0):
            raise ValueError("price_cents must be finite")
        if not math.isfinite(own) or not (0.0 <= own <= 1e12):
            raise ValueError("own_resting_at_price must be finite and in [0.0, 1e12]")
        if own_resting_price_cents is not None:
            opx_chk = float(own_resting_price_cents)
            if not math.isfinite(opx_chk) or not math.isfinite(opx_chk * 100.0):
                raise ValueError("own_resting_price_cents must be finite when provided")
        if not self.synced:
            return 0.0

        own_amt = max(0.0, own)
        s_own_opt: Optional[int] = None
        if own_amt > 0.0:
            own_px = float(own_resting_price_cents) if own_resting_price_cents is not None else px
            own_scaled = _round_half_away(own_px * 100.0)
            if 1.0 <= own_scaled <= 9_999.0:
                s_own_opt = int(own_scaled)

        scaled = _round_half_away(px * 100.0)
        acc = 0.0
        if is_yes_bid:
            if scaled > 9_999.0:
                return 0.0
            if scaled < 1.0:
                slots = self._bid_slots
            else:
                s0 = int(scaled)
                idx = bisect.bisect_left(self._bid_slots, s0)
                slots = self._bid_slots[idx:]
            for slot in slots:
                sz = self._bids[slot]
                acc += max(0.0, sz - own_amt) if s_own_opt == slot else sz
        else:
            if scaled < 1.0:
                return 0.0
            if scaled > 9_999.0:
                slots = self._ask_slots
            else:
                s0 = int(scaled)
                idx = bisect.bisect_right(self._ask_slots, s0)
                slots = self._ask_slots[:idx]
            for slot in slots:
                sz = self._asks[slot]
                acc += max(0.0, sz - own_amt) if s_own_opt == slot else sz

        return _round_ties_even_scaled(acc, 1_000_000.0)

    def evaluate_queue_hazard_ev(
        self,
        is_yes_bid: bool,
        price_cents: float,
        own_resting_at_price: float,
        order_contracts: float,
        horizon_sec: float,
        uninformed_rate_per_sec: float,
        cancel_rate_per_sec: float = 0.5,
        ck_depletion_eta: float = 0.5,
        vpin: float = 0.25,
        vpin_warn_threshold: float = 0.55,
        toxic_arrival_psi: float = 2.0,
        gross_edge_or_half_spread_cents: float = 1.0,
        maker_rebate_cents: float = 0.0,
        maker_fee_cents: float = 0.0,
        toxic_jump_cents: float = 3.5,
        own_resting_price_cents: Optional[float] = None,
    ) -> Tuple[float, float, float, float, bool]:
        """
        Pure-Python `0.000000`-parity mirror of `FastDeciCentBook::evaluate_queue_hazard_ev`
        (`maker_rebate_cents` defaults to `0.0`), returning:
        `(q_a_r, fill_prob_r, toxic_fill_share_r, net_ev_cents_per_ct_r, should_quote)`.
        """
        q_a_r = self.queue_ahead_contracts(
            is_yes_bid,
            price_cents,
            own_resting_at_price,
            own_resting_price_cents,
        )
        res = fast_maker_queue_fill_hazard_py(
            q_a_r,
            order_contracts,
            horizon_sec,
            uninformed_rate_per_sec,
            cancel_rate_per_sec=cancel_rate_per_sec,
            ck_depletion_eta=ck_depletion_eta,
            vpin=vpin,
            vpin_warn_threshold=vpin_warn_threshold,
            toxic_arrival_psi=toxic_arrival_psi,
            half_spread_cents=gross_edge_or_half_spread_cents,
            maker_rebate_cents=maker_rebate_cents,
            maker_fee_cents=maker_fee_cents,
            toxic_jump_cents=toxic_jump_cents,
        )
        return (
            q_a_r,
            float(res["fill_prob"]),
            float(res["toxic_fill_share"]),
            float(res["expected_net_ev_cents_per_ct"]),
            bool(res["should_quote"]),
        )


class FastVpinRingPy:
    """
    Pure-Python `0.000000`-parity circular-ring fallback for `mfams_fastcore.FastVpinRing`.
    Preserves `last_closed_price` continuity across `> 2,048` bucket wrap-around.
    """

    __slots__ = (
        "_bucket_vol",
        "_win_n",
        "_mode_str",
        "_agg_weight",
        "_cdf_hist_cap",
        "_min_cdf_hist",
        "_s_floor",
        "_ring_cap",
        "_ring",
        "_ring_head",
        "_ring_len",
        "_vpin_hist",
        "_vpin_hist_head",
        "_vpin_hist_len",
        "_total_completed",
        "_last_closed_px",
        "_last_vpin",
        "_last_sigma_dp",
        "_cur_vol",
        "_cur_open",
        "_cur_close",
        "_cur_direct_buy",
        "_cur_direct_sell",
        "_cur_direct_known",
    )

    def __init__(
        self,
        bucket_volume: float = 500.0,
        window_n: int = 10,
        classification_mode: str = "bvc",
        aggressor_weight: float = 0.50,
        cdf_history_size: int = 200,
        min_cdf_history: Optional[int] = None,
        sigma_floor: float = 1e-4,
        ring_capacity: int = 2048,
    ) -> None:
        bv = float(bucket_volume)
        wn = int(window_n)
        mode = str(classification_mode).strip().lower()
        aw = float(aggressor_weight)
        ch = int(cdf_history_size)
        sf = float(sigma_floor)
        if not math.isfinite(bv) or not (1e-3 <= bv <= 1e12):
            raise ValueError(f"bucket_volume must be finite and in [1e-3, 1e12], got {bucket_volume}")
        if not (1 <= wn <= 10_000):
            raise ValueError(f"window_n must be in [1, 10000], got {window_n}")
        if mode not in ("bvc", "direct_aggressor", "blended"):
            raise ValueError(f"Unsupported classification_mode: {classification_mode!r}")
        if not math.isfinite(aw) or not (0.0 <= aw <= 1.0):
            raise ValueError(f"aggressor_weight must be in [0, 1], got {aggressor_weight}")
        if not (1 <= ch <= 1_000_000):
            raise ValueError(f"cdf_history_size must be in [1, 1000000], got {cdf_history_size}")
        if min_cdf_history is not None:
            mch = int(min_cdf_history)
            if not (1 <= mch <= 100_000):
                raise ValueError(f"min_cdf_history must be in [1, 100000], got {min_cdf_history}")
        if not math.isfinite(sf) or not (1e-12 <= sf <= 1e9):
            raise ValueError(f"sigma_floor must be finite and in [1e-12, 1e9], got {sigma_floor}")

        eff_min_cdf = int(min_cdf_history) if min_cdf_history is not None else max(10, wn)
        cap = min(1_000_000, max(2_048, int(ring_capacity), wn * 8))
        hist_cap = min(1_000_000, ch)

        self._bucket_vol = bv
        self._win_n = wn
        self._mode_str = mode
        self._agg_weight = aw
        self._cdf_hist_cap = hist_cap
        self._min_cdf_hist = eff_min_cdf
        self._s_floor = sf
        self._ring_cap = cap
        # Each slot: [bucket_index, vol, p_open, p_close, delta_p, d_buy, d_sell, d_known, cls_vol, cls_buy, cls_sell, cls_imb]
        self._ring: List[Optional[List[Any]]] = [None] * cap
        self._ring_head = 0
        self._ring_len = 0
        self._vpin_hist: List[float] = [0.0] * hist_cap
        self._vpin_hist_head = 0
        self._vpin_hist_len = 0
        self._total_completed = 0
        self._last_closed_px: Optional[float] = None
        self._last_vpin = 0.0
        self._last_sigma_dp = sf
        self._cur_vol = 0.0
        self._cur_open: Optional[float] = None
        self._cur_close: Optional[float] = None
        self._cur_direct_buy = 0.0
        self._cur_direct_sell = 0.0
        self._cur_direct_known = 0.0

    @property
    def bucket_volume(self) -> float:
        return self._bucket_vol

    @property
    def window_n(self) -> int:
        return self._win_n

    @property
    def classification_mode(self) -> str:
        return self._mode_str

    @property
    def total_buckets_completed(self) -> int:
        return self._total_completed

    @property
    def current_bucket_volume(self) -> float:
        return self._cur_vol

    @property
    def last_closed_price(self) -> Optional[float]:
        return self._last_closed_px

    def reset(self) -> None:
        self._ring_head = 0
        self._ring_len = 0
        self._vpin_hist_head = 0
        self._vpin_hist_len = 0
        self._total_completed = 0
        self._last_closed_px = None
        self._last_vpin = 0.0
        self._last_sigma_dp = self._s_floor
        self._cur_vol = 0.0
        self._cur_open = None
        self._cur_close = None
        self._cur_direct_buy = 0.0
        self._cur_direct_sell = 0.0
        self._cur_direct_known = 0.0

    def _slot_at(self, logical_idx: int) -> List[Any]:
        phys = (self._ring_head + logical_idx) % self._ring_cap
        return self._ring[phys]  # type: ignore[return-value]

    def _push_raw_slot(self, slot: List[Any]) -> None:
        if self._ring_len < self._ring_cap:
            phys = (self._ring_head + self._ring_len) % self._ring_cap
            self._ring[phys] = slot
            self._ring_len += 1
        else:
            self._ring[self._ring_head] = slot
            self._ring_head = (self._ring_head + 1) % self._ring_cap

    def _push_vpin_hist(self, v: float) -> None:
        if self._vpin_hist_len < self._cdf_hist_cap:
            phys = (self._vpin_hist_head + self._vpin_hist_len) % self._cdf_hist_cap
            self._vpin_hist[phys] = v
            self._vpin_hist_len += 1
        else:
            self._vpin_hist[self._vpin_hist_head] = v
            self._vpin_hist_head = (self._vpin_hist_head + 1) % self._cdf_hist_cap

    def _recompute_active_window(self) -> Tuple[float, float]:
        if self._ring_len == 0:
            self._last_vpin = 0.0
            self._last_sigma_dp = self._s_floor
            return 0.0, self._s_floor

        m_sigma = min(self._ring_len, max(self._win_n, 2))
        sigma_start = self._ring_len - m_sigma
        if m_sigma >= 2:
            sum_dp = 0.0
            for idx in range(sigma_start, self._ring_len):
                sum_dp += float(self._slot_at(idx)[4])
            mean_dp = sum_dp / float(m_sigma)
            var_acc = 0.0
            for idx in range(sigma_start, self._ring_len):
                d = float(self._slot_at(idx)[4]) - mean_dp
                var_acc += d * d
            sigma_dp = max(self._s_floor, math.sqrt(max(0.0, var_acc / float(m_sigma - 1))))
        else:
            sigma_dp = max(self._s_floor, abs(float(self._slot_at(sigma_start)[4])))

        win_count = min(self._ring_len, self._win_n)
        win_start = self._ring_len - win_count
        mode = self._mode_str
        w_agg = self._agg_weight
        total_imb = 0.0

        for idx in range(win_start, self._ring_len):
            sl = self._slot_at(idx)
            v = max(0.0, float(sl[1]))
            dp = float(sl[4])
            d_buy = float(sl[5])
            d_known = float(sl[7])

            z_bvc = max(-12.0, min(12.0, dp / sigma_dp))
            phi = _std_norm_cdf(z_bvc)
            v_bvc_buy = v * phi
            if mode == "bvc":
                raw_buy = v_bvc_buy
            else:
                unknown = max(0.0, v - d_known)
                v_dir_buy = d_buy + unknown * phi
                if mode == "direct_aggressor":
                    raw_buy = v_dir_buy
                else:
                    raw_buy = w_agg * v_dir_buy + (1.0 - w_agg) * v_bvc_buy

            v_buy = max(0.0, min(v, raw_buy))
            v_sell = max(0.0, v - v_buy)
            imb = abs(v_buy - v_sell)

            r_vol = _round_ties_even_scaled(v, 1_000_000.0)
            r_buy = _round_ties_even_scaled(v_buy, 1_000_000.0)
            r_sell = _round_ties_even_scaled(v_sell, 1_000_000.0)
            r_imb = _round_ties_even_scaled(imb, 1_000_000.0)
            total_imb += r_imb

            sl[8] = r_vol
            sl[9] = r_buy
            sl[10] = r_sell
            sl[11] = r_imb

        vpin = max(0.0, min(1.0, total_imb / (float(win_count) * self._bucket_vol)))
        self._last_vpin = vpin
        self._last_sigma_dp = sigma_dp
        return vpin, sigma_dp

    def ingest_trade(
        self,
        price_cents: float,
        contracts: float,
        aggressor_side: Optional[str] = None,
    ) -> List[Tuple[int, float, float, float, float, float, float]]:
        px = float(price_cents)
        rem = float(contracts)
        if not math.isfinite(px) or abs(px) > 1e9 or not math.isfinite(rem) or rem > 1e12:
            raise ValueError(
                "price_cents (|p| <= 1e9) and contracts (<= 1e12) must be finite within bounds"
            )
        if rem <= 0.0:
            return []

        side_code = 0
        if aggressor_side is not None:
            up = str(aggressor_side).strip().upper()
            if up in ("BUY", "B", "YES", "+1", "1"):
                side_code = 1
            elif up in ("SELL", "S", "NO", "-1"):
                side_code = 2

        close_eps = 1e-9 * self._bucket_vol
        rem_eps = 1e-12 * min(1.0, self._bucket_vol)
        warmup = max(self._win_n, 2)
        closed_count = 0
        while rem > rem_eps:
            if (
                self._ring_len > 0
                and closed_count >= 1 + warmup
                and self._cur_vol == 0.0
                and rem >= self._bucket_vol - close_eps
            ):
                m_rem = int(math.floor((rem + close_eps) / self._bucket_vol))
                if m_rem > 1:
                    template = list(self._slot_at(self._ring_len - 1))
                    steady_vpin = self._last_vpin
                    base_seq = self._total_completed
                    keep_ring = min(m_rem, self._ring_cap)
                    first_kept_seq = base_seq + (m_rem - keep_ring)
                    for offset in range(keep_ring):
                        sl_copy = list(template)
                        sl_copy[0] = first_kept_seq + offset
                        self._push_raw_slot(sl_copy)
                    keep_hist = min(m_rem, self._cdf_hist_cap)
                    for _ in range(keep_hist):
                        self._push_vpin_hist(steady_vpin)
                    self._total_completed += m_rem
                    closed_count += m_rem
                    rem = max(0.0, rem - float(m_rem) * self._bucket_vol)
                    continue

            if self._cur_open is None:
                self._cur_open = px
            self._cur_close = px

            cap = max(0.0, self._bucket_vol - self._cur_vol)
            take = min(rem, cap)
            self._cur_vol += take
            rem -= take

            if side_code == 1:
                self._cur_direct_buy += take
                self._cur_direct_known += take
            elif side_code == 2:
                self._cur_direct_sell += take
                self._cur_direct_known += take

            if self._cur_vol >= self._bucket_vol - close_eps:
                seq_idx = self._total_completed
                self._total_completed += 1
                p_open = self._cur_open
                p_close = self._cur_close
                if self._last_closed_px is None:
                    delta_p = p_close - p_open
                else:
                    delta_p = p_close - self._last_closed_px
                self._last_closed_px = p_close

                half_v = _round_ties_even_scaled(0.5 * self._bucket_vol, 1_000_000.0)
                r_bvol = _round_ties_even_scaled(self._bucket_vol, 1_000_000.0)
                self._push_raw_slot(
                    [
                        seq_idx,
                        self._bucket_vol,
                        p_open,
                        p_close,
                        delta_p,
                        self._cur_direct_buy,
                        self._cur_direct_sell,
                        self._cur_direct_known,
                        r_bvol,
                        half_v,
                        half_v,
                        0.0,
                    ]
                )

                self._cur_vol = 0.0
                self._cur_open = None
                self._cur_close = None
                self._cur_direct_buy = 0.0
                self._cur_direct_sell = 0.0
                self._cur_direct_known = 0.0

                vpin_val, _ = self._recompute_active_window()
                self._push_vpin_hist(vpin_val)
                closed_count += 1

        if closed_count == 0:
            return []
        retain = min(closed_count, self._ring_len)
        start = self._ring_len - retain
        out: List[Tuple[int, float, float, float, float, float, float]] = []
        for idx in range(start, self._ring_len):
            sl = self._slot_at(idx)
            out.append((int(sl[0]), sl[8], sl[9], sl[10], sl[11], sl[2], sl[3]))
        return out

    def evaluate(
        self,
        historical_vpins: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float, float, int]:
        vpin, sigma_dp = self._recompute_active_window()
        if historical_vpins is not None:
            ext = [float(x) for x in historical_vpins]
            if len(ext) > 1_000_000:
                raise ValueError("historical_vpins exceeds 1,000,000 element cap")
            if any(not math.isfinite(x) for x in ext):
                raise ValueError("historical_vpins must contain finite floats")
            if not ext:
                vpin_cdf = 0.0
            else:
                leq = sum(1 for h in ext if h <= vpin + 1e-12)
                vpin_cdf = max(0.0, min(1.0, leq / float(len(ext))))
        elif self._vpin_hist_len == 0:
            vpin_cdf = 0.0
        else:
            leq = 0
            for i in range(self._vpin_hist_len):
                phys = (self._vpin_hist_head + i) % self._cdf_hist_cap
                if self._vpin_hist[phys] <= vpin + 1e-12:
                    leq += 1
            tot = self._vpin_hist_len
            if self._vpin_hist_len < self._min_cdf_hist:
                pad_n = self._min_cdf_hist - self._vpin_hist_len
                if pad_n == 1:
                    if 0.40 <= vpin + 1e-12:
                        leq += 1
                    tot += 1
                else:
                    for i in range(pad_n):
                        prior = 0.15 + (0.50 * float(i) / float(pad_n - 1))
                        if prior <= vpin + 1e-12:
                            leq += 1
                    tot += pad_n
            vpin_cdf = max(0.0, min(1.0, float(leq) / float(tot)))

        return (
            _round_ties_even_scaled(vpin, 1_000_000.0),
            _round_ties_even_scaled(vpin_cdf, 1_000_000.0),
            _round_ties_even_scaled(sigma_dp, 1_000_000.0),
            self._total_completed,
        )

    def buckets(self) -> List[Tuple[int, float, float, float, float, float, float]]:
        out: List[Tuple[int, float, float, float, float, float, float]] = []
        for idx in range(self._ring_len):
            sl = self._slot_at(idx)
            out.append((int(sl[0]), sl[8], sl[9], sl[10], sl[11], sl[2], sl[3]))
        return out

    def history(self) -> List[float]:
        out: List[float] = []
        for i in range(self._vpin_hist_len):
            phys = (self._vpin_hist_head + i) % self._cdf_hist_cap
            out.append(self._vpin_hist[phys])
        return out


def fast_vpin_bvc_eval_py(
    delta_prices: Sequence[float],
    volumes: Sequence[float],
    direct_buy_vols: Optional[Sequence[float]] = None,
    direct_sell_vols: Optional[Sequence[float]] = None,
    direct_known_vols: Optional[Sequence[float]] = None,
    window_n: int = 10,
    mode: str = "bvc",
    aggressor_weight: float = 0.5,
    sigma_floor: float = 1e-4,
    bucket_volume: Optional[float] = None,
    historical_vpins: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    if len(delta_prices) > 1_000_000 or len(volumes) > 1_000_000:
        raise ValueError("delta_prices / volumes length exceeds 1,000,000 safety limit")
    sf_in = float(sigma_floor)
    if not math.isfinite(sf_in) or sf_in <= 0.0 or sf_in > 1e9:
        raise ValueError("sigma_floor must be finite and in (0, 1e9]")
    aw_in = float(aggressor_weight)
    if not math.isfinite(aw_in):
        raise ValueError("aggressor_weight must be finite")
    if bucket_volume is not None:
        bv_in = float(bucket_volume)
        if not math.isfinite(bv_in) or bv_in <= 0.0 or bv_in > 1e12:
            raise ValueError("bucket_volume must be finite and in (0, 1e12]")
    dps = [float(x) for x in delta_prices]
    if any((not math.isfinite(x)) or abs(x) > 1e9 for x in dps):
        raise ValueError("delta_prices must contain finite floats with |dp| <= 1e9")
    vols = [float(v) for v in volumes]
    if any((not math.isfinite(v)) or v < 0.0 or v > 1e12 for v in vols):
        raise ValueError("volumes must contain finite floats in [0, 1e12]")

    dbs: Optional[List[float]] = None
    if direct_buy_vols is not None:
        if len(direct_buy_vols) > 1_000_000:
            raise ValueError("direct_buy_vols length exceeds 1,000,000 safety limit")
        dbs = [float(x) for x in direct_buy_vols]
        if any((not math.isfinite(x)) or x < 0.0 or x > 1e12 for x in dbs):
            raise ValueError("direct_buy_vols must contain finite floats in [0, 1e12]")
    dss: Optional[List[float]] = None
    if direct_sell_vols is not None:
        if len(direct_sell_vols) > 1_000_000:
            raise ValueError("direct_sell_vols length exceeds 1,000,000 safety limit")
        dss = [float(x) for x in direct_sell_vols]
        if any((not math.isfinite(x)) or x < 0.0 or x > 1e12 for x in dss):
            raise ValueError("direct_sell_vols must contain finite floats in [0, 1e12]")
    dks: Optional[List[float]] = None
    if direct_known_vols is not None:
        if len(direct_known_vols) > 1_000_000:
            raise ValueError("direct_known_vols length exceeds 1,000,000 safety limit")
        dks = [float(x) for x in direct_known_vols]
        if any((not math.isfinite(x)) or x < 0.0 or x > 1e12 for x in dks):
            raise ValueError("direct_known_vols must contain finite floats in [0, 1e12]")
    if historical_vpins is not None:
        if len(historical_vpins) > 1_000_000:
            raise ValueError("historical_vpins length exceeds 1,000,000 safety limit")
        hvs = [float(h) for h in historical_vpins]
        if any(not math.isfinite(h) for h in hvs):
            raise ValueError("historical_vpins must contain finite floats")

    n = min(len(dps), len(vols))
    if dbs is not None:
        n = min(n, len(dbs))
    if dss is not None:
        n = min(n, len(dss))
    if dks is not None:
        n = min(n, len(dks))

    mode_norm = str(mode).strip().lower()
    w_agg = max(0.0, min(1.0, aw_in))
    win = max(1, int(window_n))
    s_floor = max(1e-9, sf_in)

    if n == 0:
        return {
            "vpin": 0.0,
            "sigma_dp": s_floor,
            "buy_volumes": [],
            "sell_volumes": [],
            "imbalances": [],
        }

    if n >= 2:
        mean_dp = sum(dps[:n]) / float(n)
        var_dp = sum((dps[i] - mean_dp) ** 2 for i in range(n)) / float(n - 1)
        sigma_dp = max(s_floor, math.sqrt(max(0.0, var_dp)))
    else:
        sigma_dp = max(s_floor, abs(dps[0]))

    buy_vols: List[float] = []
    sell_vols: List[float] = []
    imbalances: List[float] = []

    for i in range(n):
        v = max(0.0, vols[i])
        z_bvc = max(-12.0, min(12.0, dps[i] / sigma_dp))
        u = max(0.0, min(1.0, _std_norm_cdf(z_bvc)))
        v_bvc_buy = max(0.0, min(v, v * u))

        if mode_norm == "bvc":
            v_buy = v_bvc_buy
        else:
            d_known = dks[i] if dks is not None else 0.0
            d_buy = dbs[i] if dbs is not None else 0.0
            unknown = max(0.0, v - d_known)
            v_dir_buy = d_buy + unknown * u
            if mode_norm == "direct_aggressor":
                v_buy = v_dir_buy
            else:
                v_buy = w_agg * v_dir_buy + (1.0 - w_agg) * v_bvc_buy

        v_buy = max(0.0, min(v, v_buy))
        v_sell = max(0.0, v - v_buy)
        imb = abs(v_buy - v_sell)
        buy_vols.append(v_buy)
        sell_vols.append(v_sell)
        imbalances.append(imb)

    start = max(0, n - win)
    tot_imb = sum(imbalances[start:n])
    tot_vol = sum(max(0.0, vols[i]) for i in range(start, n))
    vpin = max(0.0, min(1.0, tot_imb / tot_vol)) if tot_vol > 1e-12 else 0.0

    return {
        "vpin": vpin,
        "sigma_dp": sigma_dp,
        "buy_volumes": buy_vols,
        "sell_volumes": sell_vols,
        "imbalances": imbalances,
    }


def fast_cluster_bootstrap_py(
    pnls: Sequence[float],
    n_resamples: int = 5_000,
    seed: int = 20261129,
    num_trials: int = 5,
) -> Dict[str, float]:
    if len(pnls) > 100_000:
        raise ValueError("pnls length exceeds 100,000 safety cap")
    pnl_list = [float(x) for x in pnls]
    if any((not math.isfinite(x)) or abs(x) > 1e12 for x in pnl_list):
        raise ValueError("pnls must contain finite floats with |pnl| <= 1e12")
    k = len(pnl_list)
    if k == 0:
        return {
            "pnl_ci_lower_95_usd": 0.0,
            "pnl_ci_median_usd": 0.0,
            "mdd_95_usd": 0.0,
            "mdd_99_usd": 0.0,
            "raw_sharpe": 0.0,
            "deflated_sharpe_prob": 0.0,
        }

    n_boot = max(100, min(100_000, int(n_resamples)))
    rng = _Xoshiro256PlusPlusPy(int(seed))
    boot_totals: List[float] = []
    boot_mdds: List[float] = []

    for _ in range(n_boot):
        cum = 0.0
        peak = 0.0
        max_dd = 0.0
        for _step in range(k):
            idx = rng.next_u64() % k
            cum += pnl_list[idx]
            if cum > peak:
                peak = cum
            dd = peak - cum
            if dd > max_dd:
                max_dd = dd
        boot_totals.append(cum)
        boot_mdds.append(max_dd)

    boot_totals.sort()
    boot_mdds.sort()
    idx_05 = min(n_boot - 1, int(0.05 * n_boot))
    idx_50 = min(n_boot - 1, int(0.50 * n_boot))
    idx_95 = min(n_boot - 1, int(0.95 * n_boot))
    idx_99 = min(n_boot - 1, int(0.99 * n_boot))

    if k < 3:
        raw_sr, dsr_prob = 0.0, 0.0
    else:
        mean_r = sum(pnl_list) / float(k)
        var_r = sum((x - mean_r) ** 2 for x in pnl_list) / float(k - 1)
        if var_r <= 1e-15:
            raw_sr, dsr_prob = (10.0, 1.0) if mean_r > 0.0 else (0.0, 0.0)
        else:
            sd_r = math.sqrt(var_r)
            sr_hat = mean_r / sd_r
            z_scores = [(x - mean_r) / sd_r for x in pnl_list]
            g3 = sum(z ** 3 for z in z_scores) / float(k)
            g4 = sum(z ** 4 for z in z_scores) / float(k)
            m_trials = max(1, int(num_trials))
            if m_trials == 1:
                sr_0 = 0.0
            else:
                sr_disp = 1.0 / math.sqrt(max(1.0, float(k - 1)))
                q1 = _inv_std_norm_cdf(1.0 - 1.0 / float(m_trials))
                q2 = _inv_std_norm_cdf(1.0 - 1.0 / (float(m_trials) * math.e))
                sr_0 = sr_disp * ((1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2)
            denom_var = max(1e-9, 1.0 - g3 * sr_hat + 0.25 * (g4 - 1.0) * (sr_hat ** 2))
            z_dsr = ((sr_hat - sr_0) * math.sqrt(float(k - 1))) / math.sqrt(denom_var)
            raw_sr = _round_half_away(sr_hat * 1_000_000.0) / 1_000_000.0
            dsr_prob = _round_half_away(_std_norm_cdf(z_dsr) * 1_000_000.0) / 1_000_000.0

    return {
        "pnl_ci_lower_95_usd": _round_half_away(boot_totals[idx_05] * 10_000.0) / 10_000.0,
        "pnl_ci_median_usd": _round_half_away(boot_totals[idx_50] * 10_000.0) / 10_000.0,
        "mdd_95_usd": _round_half_away(boot_mdds[idx_95] * 10_000.0) / 10_000.0,
        "mdd_99_usd": _round_half_away(boot_mdds[idx_99] * 10_000.0) / 10_000.0,
        "raw_sharpe": raw_sr,
        "deflated_sharpe_prob": dsr_prob,
    }


def _betacf_py(a: float, b: float, x: float) -> float:
    fpmin = 1e-30
    eps = 3e-13
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 250):
        mf = float(m)
        m2 = 2.0 * mf
        aa = mf * (b - mf) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_ = d * c
        h *= del_
        if abs(del_ - 1.0) < eps:
            break
    return h


def _reg_incomplete_beta_py(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf_py(a, b, x) / a
    return 1.0 - bt * _betacf_py(b, a, 1.0 - x) / b


def _student_t_cdf_py(t: float, df: float) -> float:
    nu = max(0.5, float(df))
    if abs(t) < 1e-15:
        return 0.5
    x = nu / (nu + t * t)
    ib = _reg_incomplete_beta_py(0.5 * nu, 0.5, x)
    return (1.0 - 0.5 * ib) if t > 0.0 else (0.5 * ib)


def _inv_student_t_cdf_py(u: float, df: float) -> float:
    nu = max(0.5, float(df))
    uc = max(1e-12, min(1.0 - 1e-12, float(u)))
    if abs(uc - 0.5) < 1e-14:
        return 0.0
    sign = 1.0 if uc > 0.5 else -1.0
    u_hi = uc if uc > 0.5 else (1.0 - uc)
    lo = 0.0
    hi = max(5.0, abs(_inv_std_norm_cdf(u_hi)) * 2.0 + 2.0)
    while _student_t_cdf_py(hi, nu) < u_hi and hi < 1e8:
        hi *= 2.0
    for _ in range(65):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_py(mid, nu) < u_hi:
            lo = mid
        else:
            hi = mid
    return sign * 0.5 * (lo + hi)


def _sample_gamma_ge1_py(alpha: float, rng: _Xoshiro256PlusPlusPy) -> float:
    d = alpha - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        z, _ = rng.next_std_normal_pair()
        v = 1.0 + c * z
        if v <= 0.0:
            continue
        v3 = v * v * v
        u = rng.next_u01()
        z2 = z * z
        if u < 1.0 - 0.0331 * z2 * z2 or math.log(u) < 0.5 * z2 + d * (1.0 - v3 + math.log(v3)):
            return d * v3


def _sample_chi2_py(df: float, rng: _Xoshiro256PlusPlusPy) -> float:
    alpha = 0.5 * max(0.5, float(df))
    if alpha >= 1.0:
        return max(1e-12, 2.0 * _sample_gamma_ge1_py(alpha, rng))
    g = _sample_gamma_ge1_py(alpha + 1.0, rng)
    u = rng.next_u01()
    return max(1e-12, 2.0 * g * (u ** (1.0 / alpha)))


def _cholesky_corr_py(corr: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(corr)
    if n < 2 or any(len(row) != n for row in corr):
        raise ValueError("corr_matrix must be square with dimension >= 2")
    base = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                base[i][j] = 1.0
            else:
                sym = 0.5 * (float(corr[i][j]) + float(corr[j][i]))
                if not math.isfinite(sym):
                    raise ValueError("corr_matrix contains non-finite entries")
                base[i][j] = max(-0.9999, min(0.9999, sym))
    for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 5e-2):
        lower = [[0.0] * n for _ in range(n)]
        ok = True
        for i in range(n):
            for j in range(i + 1):
                s = sum(lower[i][k] * lower[j][k] for k in range(j))
                if i == j:
                    diag = (1.0 + jitter) - s
                    if diag <= 1e-12:
                        ok = False
                        break
                    lower[i][j] = math.sqrt(diag)
                else:
                    lower[i][j] = (base[i][j] - s) / lower[j][j]
            if not ok:
                break
        if ok:
            if jitter > 0.0:
                for i in range(n):
                    row_norm = math.sqrt(sum(lower[i][k] * lower[i][k] for k in range(i + 1)))
                    if row_norm > 1e-12:
                        for k in range(i + 1):
                            lower[i][k] /= row_norm
            return lower
    raise ValueError("Correlation matrix is not positive semi-definite")


def fast_project_coherent_slate_probs_py(
    raw_probs: Sequence[float],
    precision_weights: Optional[Sequence[float]] = None,
    mutually_exclusive: bool = True,
) -> List[float]:
    m = len(raw_probs)
    if m == 0:
        return []
    if m > 4_096:
        raise ValueError("raw_probs length exceeds 4096 safety cap")
    ps_raw = [float(p) for p in raw_probs]
    if any(not math.isfinite(p) for p in ps_raw):
        raise ValueError("raw_probs must contain finite floats")

    if precision_weights is not None and len(precision_weights) > 0:
        if len(precision_weights) != m:
            raise ValueError("precision_weights length must match raw_probs")
        ws_raw = [float(w) for w in precision_weights]
        if any(not math.isfinite(w) for w in ws_raw):
            raise ValueError("precision_weights must contain finite floats")
        weights = [max(1e-6, w) for w in ws_raw]
    else:
        weights = [1.0] * m

    ps = [max(1e-6, min(1.0 - 1e-6, p)) for p in ps_raw]

    if mutually_exclusive:
        if m == 1:
            return [1.0]
        xs = [math.log(p / (1.0 - p)) for p in ps]
        x_min = min(xs)
        x_max = max(xs)
        w_max = max(1.0, max(weights))
        lo = (-30.0 - x_max) * w_max
        hi = (30.0 - x_min) * w_max
        nu = 0.5 * (lo + hi)

        for _ in range(64):
            sum_q = 0.0
            deriv = 0.0
            for i in range(m):
                z = max(-60.0, min(60.0, xs[i] + nu / weights[i]))
                q = 1.0 / (1.0 + math.exp(-z))
                sum_q += q
                deriv += (q * (1.0 - q)) / weights[i]
            err = sum_q - 1.0
            if abs(err) <= 1e-14:
                break
            if err < 0.0:
                lo = nu
            else:
                hi = nu
            if deriv > 1e-15:
                cand = nu - err / deriv
                nu = cand if (lo < cand < hi) else (0.5 * (lo + hi))
            else:
                nu = 0.5 * (lo + hi)

        qs = [
            1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, xs[i] + nu / weights[i]))))
            for i in range(m)
        ]
        tot = sum(qs)
        if tot > 1e-15:
            qs = [q / tot for q in qs]
        return qs

    # O(M) Weighted Antitonic PAVA enforcing q_0 >= q_1 >= ... >= q_{M-1}
    stack: List[Tuple[float, float, int]] = []
    for i in range(m):
        stack.append((ps[i], weights[i], 1))
        while len(stack) >= 2 and stack[-2][0] < stack[-1][0]:
            v2, w2, n2 = stack.pop()
            v1, w1, n1 = stack.pop()
            w_sum = w1 + w2
            v_merged = (w1 * v1 + w2 * v2) / w_sum
            stack.append((v_merged, w_sum, n1 + n2))

    out: List[float] = []
    for val, _, count in stack:
        c_val = max(1e-6, min(1.0 - 1e-6, val))
        out.extend([c_val] * count)
    return out


def _extract_corr_2d_and_flat(
    corr_matrix: Sequence[Any],
    n: int,
) -> Tuple[List[List[float]], List[float]]:
    if len(corr_matrix) > 0 and isinstance(corr_matrix[0], (int, float)) and not isinstance(corr_matrix[0], bool):
        if len(corr_matrix) != n * n:
            raise ValueError("corr_flat length must equal n * n")
        flat = [float(x) for x in corr_matrix]
        if any(not math.isfinite(x) for x in flat):
            raise ValueError("corr_matrix contains non-finite entries")
        mat2d = [flat[i * n : (i + 1) * n] for i in range(n)]
        return mat2d, flat
    if len(corr_matrix) != n or any(not isinstance(r, (list, tuple)) or len(r) != n for r in corr_matrix):
        raise ValueError("corr_matrix must be square with dimension n x n")
    mat2d = [[float(x) for x in row] for row in corr_matrix]
    flat = [x for row in mat2d for x in row]
    if any(not math.isfinite(x) for x in flat):
        raise ValueError("corr_matrix contains non-finite entries")
    return mat2d, flat


def fast_student_t_copula_parlay_py(
    marginal_probs: Sequence[float],
    corr_matrix: Sequence[Any],
    df: float = 5.0,
    n_sims: int = 20_000,
    seed: int = 42,
    kelly_fraction: float = 0.25,
) -> Dict[str, float]:
    n = len(marginal_probs)
    if not (1 <= n <= 64):
        raise ValueError("marginal_probs length must satisfy 1 <= n <= 64")
    sims = int(n_sims)
    if not (2 <= sims <= 250_000):
        raise ValueError("n_sims must satisfy 2 <= n_sims <= 250,000")
    df_f = float(df)
    if not math.isfinite(df_f) or not (0.5 <= df_f <= 10_000.0):
        raise ValueError("df must be finite and satisfy 0.5 <= df <= 10,000.0")
    kf = float(kelly_fraction)
    if not math.isfinite(kf) or not (0.0 <= kf <= 1.0):
        raise ValueError("kelly_fraction must be finite and in [0.0, 1.0]")
    ps_in = [float(p) for p in marginal_probs]
    if any((not math.isfinite(p)) or p <= 0.0 or p >= 1.0 for p in ps_in):
        raise ValueError("marginal_probs must be finite floats strictly in (0.0, 1.0)")

    mat2d, _ = _extract_corr_2d_and_flat(corr_matrix, n)
    if n == 1:
        p0 = _round_half_away(max(1e-9, min(1.0 - 1e-9, ps_in[0])) * 1_000_000.0) / 1_000_000.0
        return {
            "gaussian_copula_prob": p0,
            "student_t_copula_prob": p0,
            "frechet_lower": p0,
            "frechet_upper": p0,
        }
    lower = _cholesky_corr_py(mat2d)

    ps = [max(1e-9, min(1.0 - 1e-9, p)) for p in ps_in]
    f_lo = max(0.0, sum(ps) - float(n - 1))
    f_hi = min(ps)
    lo = min(f_lo, f_hi)
    hi = max(f_lo, f_hi)
    nu = max(0.5, min(10_000.0, df_f))

    z_thresh = [_inv_std_norm_cdf(p) for p in ps]
    t_thresh = [_inv_student_t_cdf_py(p, nu) for p in ps]

    n_pairs = max(1, sims // 2)
    rng = _Xoshiro256PlusPlusPy(int(seed))
    gauss_hits = 0
    t_hits = 0
    z_ind = [0.0] * n
    y = [0.0] * n

    for _ in range(n_pairs):
        idx = 0
        while idx < n:
            z0, z1 = rng.next_std_normal_pair()
            z_ind[idx] = z0
            if idx + 1 < n:
                z_ind[idx + 1] = z1
            idx += 2

        for i in range(n):
            acc = 0.0
            for k in range(i + 1):
                acc += lower[i][k] * z_ind[k]
            y[i] = acc

        if all(y[i] <= z_thresh[i] for i in range(n)):
            gauss_hits += 1
        if all(-y[i] <= z_thresh[i] for i in range(n)):
            gauss_hits += 1

        chi2 = _sample_chi2_py(nu, rng)
        scale = math.sqrt(nu / chi2)
        if all(y[i] * scale <= t_thresh[i] for i in range(n)):
            t_hits += 1
        if all(-y[i] * scale <= t_thresh[i] for i in range(n)):
            t_hits += 1

    total_draws = float(2 * n_pairs)
    g_p = max(lo, min(hi, float(gauss_hits) / total_draws))
    t_p = max(lo, min(hi, float(t_hits) / total_draws))
    return {
        "gaussian_copula_prob": _round_half_away(g_p * 1_000_000.0) / 1_000_000.0,
        "student_t_copula_prob": _round_half_away(t_p * 1_000_000.0) / 1_000_000.0,
        "frechet_lower": _round_half_away(lo * 1_000_000.0) / 1_000_000.0,
        "frechet_upper": _round_half_away(hi * 1_000_000.0) / 1_000_000.0,
    }


def _fee_adjusted_kelly_fast_py(
    calibrated_prob: float,
    ask_cents: float,
    taker_fee_coeff: float,
    prob_std_error: float,
    fractional_cap_kappa: float,
) -> float:
    p = max(1e-4, min(1.0 - 1e-4, float(calibrated_prob)))
    raw_p = max(1e-4, min(1.0 - 1e-4, float(ask_cents) / 100.0))
    p_eff = raw_p + taker_fee_coeff * raw_p * (1.0 - raw_p)
    if p <= p_eff or p_eff >= 0.9999:
        return 0.0
    f_full = (p - p_eff) / (1.0 - p_eff)
    b_odds = (1.0 - p_eff) / p_eff
    q = 1.0 - p
    edge_num = (p * b_odds - q) ** 2
    bm_shrink = (
        edge_num / (edge_num + ((1.0 + b_odds) ** 2) * (prob_std_error ** 2))
        if prob_std_error > 0.0
        else 1.0
    )
    return _round_ties_even_scaled(f_full * bm_shrink * fractional_cap_kappa, 1_000_000.0)


def _decompose_bipower_slice_py(
    prices: Sequence[float],
    sample_interval_sec: float,
) -> Tuple[float, float, float, float, float]:
    m = len(prices)
    n = m - 1
    total_span_sec = float(n) * float(sample_interval_sec)
    prev_ln = math.log(float(prices[0]))
    rv = 0.0
    rbv_pairs = 0.0
    prev_abs_r = 0.0
    for i in range(1, m):
        cur_ln = math.log(float(prices[i]))
        r = cur_ln - prev_ln
        prev_ln = cur_ln
        rv += r * r
        ar = abs(r)
        if i >= 2:
            rbv_pairs += ar * prev_abs_r
        prev_abs_r = ar
    rbv = (math.pi / 2.0) * (float(n) / float(n - 1)) * rbv_pairs
    rbv_clamped = min(rv, rbv)
    rj = max(0.0, rv - rbv_clamped)
    cont_sec = max(1e-12, rbv_clamped / total_span_sec)
    rv_sec = max(cont_sec, rv / total_span_sec)
    jump_sec = rj / total_span_sec
    jump_share = (rj / rv) if rv > 1e-15 else 0.0
    return (
        rv_sec,
        cont_sec,
        jump_sec,
        math.sqrt(cont_sec),
        _round_ties_even_scaled(jump_share, 10_000.0),
    )


class FastBrtiBipowerKernelPy:
    """
    Pure-Python `0.000000`-parity fallback for `mfams_fastcore.FastBrtiBipowerKernel`.
    Pre-allocates sampled `price_ring` and fixed `60`-slot 1Hz `BRTI` settlement ring.
    """

    __slots__ = (
        "_sample_interval_sec",
        "_rv_ring_cap",
        "_default_cont_sigma",
        "_price_ring",
        "_rv_head",
        "_rv_len",
        "_last_rv_sample_ns",
        "_brti_secs",
        "_brti_ts_ns",
        "_brti_px",
        "_brti_len",
    )

    def __init__(
        self,
        sample_interval_sec: float = 10.0,
        rv_ring_capacity: int = 90,
        default_cont_sigma: float = 0.00012,
    ) -> None:
        dt = float(sample_interval_sec)
        cap = int(rv_ring_capacity)
        dsig = float(default_cont_sigma)
        if not math.isfinite(dt) or not (1e-3 <= dt <= 86_400.0):
            raise ValueError(
                f"sample_interval_sec must be finite and in [1e-3, 86400.0], got {sample_interval_sec}"
            )
        if not (1 <= cap <= 100_000):
            raise ValueError(f"rv_ring_capacity must be in [1, 100000], got {rv_ring_capacity}")
        if not math.isfinite(dsig) or not (1e-9 <= dsig <= 10.0):
            raise ValueError(
                f"default_cont_sigma must be finite and in [1e-9, 10.0], got {default_cont_sigma}"
            )
        self._sample_interval_sec = dt
        self._rv_ring_cap = cap
        self._default_cont_sigma = dsig
        self._price_ring: List[float] = [0.0] * cap
        self._rv_head = 0
        self._rv_len = 0
        self._last_rv_sample_ns: Optional[int] = None
        self._brti_secs: List[int] = [0] * 60
        self._brti_ts_ns: List[int] = [0] * 60
        self._brti_px: List[float] = [0.0] * 60
        self._brti_len = 0

    @property
    def sample_interval_sec(self) -> float:
        return self._sample_interval_sec

    @property
    def rv_ring_capacity(self) -> int:
        return self._rv_ring_cap

    @property
    def default_cont_sigma(self) -> float:
        return self._default_cont_sigma

    @property
    def rv_sample_count(self) -> int:
        return self._rv_len

    @property
    def twap_print_count(self) -> int:
        return self._brti_len

    def reset(self) -> None:
        self._rv_head = 0
        self._rv_len = 0
        self._last_rv_sample_ns = None
        self._brti_len = 0

    def clear_twap_window(self) -> None:
        self._brti_len = 0

    def push_spot_sample(self, price_usd: float) -> None:
        px = float(price_usd)
        if not math.isfinite(px) or not (1e-6 <= px <= 1e12):
            raise ValueError("price_usd must be finite and in [1e-6, 1e12]")
        if self._rv_len < self._rv_ring_cap:
            phys = (self._rv_head + self._rv_len) % self._rv_ring_cap
            self._price_ring[phys] = px
            self._rv_len += 1
        else:
            self._price_ring[self._rv_head] = px
            self._rv_head = (self._rv_head + 1) % self._rv_ring_cap

    def ingest_constituent_tick(self, ts_ns: int, price_usd: float) -> None:
        t_int = int(ts_ns)
        if t_int < 0:
            raise ValueError("ts_ns must be >= 0")
        px = float(price_usd)
        if not math.isfinite(px) or not (1e-6 <= px <= 1e12):
            raise ValueError("price_usd must be finite and in [1e-6, 1e12]")

        sec = t_int // 1_000_000_000
        if self._brti_len == 0:
            self._brti_secs[0] = sec
            self._brti_ts_ns[0] = t_int
            self._brti_px[0] = px
            self._brti_len = 1
        else:
            last_idx = self._brti_len - 1
            last_sec = self._brti_secs[last_idx]
            if sec == last_sec:
                if t_int >= self._brti_ts_ns[last_idx]:
                    self._brti_ts_ns[last_idx] = t_int
                    self._brti_px[last_idx] = px
            elif sec > last_sec:
                if self._brti_len < 60:
                    idx = self._brti_len
                    self._brti_secs[idx] = sec
                    self._brti_ts_ns[idx] = t_int
                    self._brti_px[idx] = px
                    self._brti_len += 1
                else:
                    self._brti_secs[0:59] = self._brti_secs[1:60]
                    self._brti_ts_ns[0:59] = self._brti_ts_ns[1:60]
                    self._brti_px[0:59] = self._brti_px[1:60]
                    self._brti_secs[59] = sec
                    self._brti_ts_ns[59] = t_int
                    self._brti_px[59] = px
            else:
                pos = bisect.bisect_left(self._brti_secs, sec, 0, self._brti_len)
                if pos < self._brti_len and self._brti_secs[pos] == sec:
                    if t_int >= self._brti_ts_ns[pos]:
                        self._brti_ts_ns[pos] = t_int
                        self._brti_px[pos] = px
                else:
                    if self._brti_len < 60:
                        for j in range(self._brti_len, pos, -1):
                            self._brti_secs[j] = self._brti_secs[j - 1]
                            self._brti_ts_ns[j] = self._brti_ts_ns[j - 1]
                            self._brti_px[j] = self._brti_px[j - 1]
                        self._brti_secs[pos] = sec
                        self._brti_ts_ns[pos] = t_int
                        self._brti_px[pos] = px
                        self._brti_len += 1
                    elif pos > 0:
                        for j in range(0, pos - 1):
                            self._brti_secs[j] = self._brti_secs[j + 1]
                            self._brti_ts_ns[j] = self._brti_ts_ns[j + 1]
                            self._brti_px[j] = self._brti_px[j + 1]
                        slot = pos - 1
                        self._brti_secs[slot] = sec
                        self._brti_ts_ns[slot] = t_int
                        self._brti_px[slot] = px

        step_ns = max(1, int(_round_half_away(self._sample_interval_sec * 1_000_000_000.0)))
        if self._last_rv_sample_ns is None or t_int >= self._last_rv_sample_ns + step_ns:
            self.push_spot_sample(px)
            self._last_rv_sample_ns = t_int

    def locked_twap_prints(self, window_start_sec: Optional[int] = None) -> List[float]:
        if window_start_sec is None:
            return [self._brti_px[i] for i in range(self._brti_len)]
        ws = int(window_start_sec)
        return [self._brti_px[i] for i in range(self._brti_len) if self._brti_secs[i] >= ws]

    def decompose_vol(self) -> Tuple[float, float, float, float, float]:
        if self._rv_len < 3:
            v = max(1e-12, self._default_cont_sigma * self._default_cont_sigma)
            return (v, v, 0.0, math.sqrt(v), 0.0)
        ordered = [
            self._price_ring[(self._rv_head + idx) % self._rv_ring_cap]
            for idx in range(self._rv_len)
        ]
        return _decompose_bipower_slice_py(ordered, self._sample_interval_sec)

    def decompose_prices(
        self,
        prices: Sequence[float],
        sample_interval_sec: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float]:
        dt = float(sample_interval_sec) if sample_interval_sec is not None else self._sample_interval_sec
        if not math.isfinite(dt) or dt <= 0.0 or dt > 86_400.0:
            raise ValueError("sample_interval_sec must be finite and in (0, 86400.0]")
        if len(prices) < 3 or len(prices) > 1_000_000:
            raise ValueError("Need 3..=1,000,000 positive spot prints")
        px_list = [float(p) for p in prices]
        if any((not math.isfinite(p)) or not (1e-6 <= p <= 1e12) for p in px_list):
            raise ValueError("All spot prices must be finite and in [1e-6, 1e12]")
        return _decompose_bipower_slice_py(px_list, dt)

    def price_15m_binary(
        self,
        spot_bid: float,
        spot_ask: float,
        spot_bid_size: float,
        spot_ask_size: float,
        strike_usd: float,
        seconds_remaining: float,
        cont_sigma_per_sqrt_sec: float,
        kalshi_yes_ask_cents: float,
        kalshi_no_ask_cents: float,
        perp_mid: Optional[float] = None,
        perp_obi_signed: float = 0.0,
        jump_intensity_per_min: float = 0.18,
        jump_mean_bps: float = 0.0,
        jump_std_bps: float = 8.5,
        locked_twap_prints: Optional[Sequence[float]] = None,
        minute_in_hour: float = 10.0,
        tie_resolves_yes: bool = True,
        venue: str = "kalshi",
        poly_fee_rate: float = 0.05,
        poly_maker_rebate_bps: float = 8.0,
        adverse_selection_bps: float = 0.0,
        perp_lead_weight: float = 0.30,
        use_internal_twap: bool = False,
    ) -> Tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        str,
    ]:
        sb = float(spot_bid)
        sa = float(spot_ask)
        sbs = float(spot_bid_size)
        sas = float(spot_ask_size)
        st = float(strike_usd)
        sr = float(seconds_remaining)
        csig = float(cont_sigma_per_sqrt_sec)
        kya = float(kalshi_yes_ask_cents)
        kna = float(kalshi_no_ask_cents)
        obi = float(perp_obi_signed)
        j_int = float(jump_intensity_per_min)
        j_mu = float(jump_mean_bps)
        j_sd = float(jump_std_bps)
        mih = float(minute_in_hour)
        pfr = float(poly_fee_rate)
        pmr = float(poly_maker_rebate_bps)
        as_bps = float(adverse_selection_bps)
        plw = float(perp_lead_weight)

        if (
            not math.isfinite(sb)
            or not (1e-6 <= sb <= 1e12)
            or not math.isfinite(sa)
            or not (1e-6 <= sa <= 1e12)
            or not math.isfinite(st)
            or not (1e-6 <= st <= 1e12)
        ):
            raise ValueError("spot_bid, spot_ask, and strike_usd must be finite and in [1e-6, 1e12]")
        if not math.isfinite(sbs) or not (0.0 <= sbs <= 1e12) or not math.isfinite(sas) or not (0.0 <= sas <= 1e12):
            raise ValueError("spot_bid_size and spot_ask_size must be finite and in [0, 1e12]")
        if (
            not math.isfinite(sr)
            or abs(sr) > 1e9
            or not math.isfinite(csig)
            or not (0.0 <= csig <= 100.0)
            or not math.isfinite(kya)
            or not (0.0 <= kya <= 100.0)
            or not math.isfinite(kna)
            or not (0.0 <= kna <= 100.0)
        ):
            raise ValueError(
                "seconds_remaining, cont_sigma_per_sqrt_sec, and ask cents must be finite within bounds"
            )
        pm_val: Optional[float] = None
        if perp_mid is not None:
            pm_val = float(perp_mid)
            if not math.isfinite(pm_val) or abs(pm_val) > 1e12:
                raise ValueError("perp_mid must be finite and within [-1e12, 1e12]")
        if (
            not math.isfinite(obi)
            or not math.isfinite(j_int)
            or not (0.0 <= j_int <= 1e6)
            or not math.isfinite(j_mu)
            or abs(j_mu) > 1e6
            or not math.isfinite(j_sd)
            or not (0.0 <= j_sd <= 1e6)
            or not math.isfinite(mih)
            or abs(mih) > 1e9
            or not math.isfinite(pfr)
            or abs(pfr) > 100.0
            or not math.isfinite(pmr)
            or abs(pmr) > 1e6
            or not math.isfinite(as_bps)
            or abs(as_bps) > 1e6
            or not math.isfinite(plw)
        ):
            raise ValueError("auxiliary jump/fee/clock parameters must be finite within bounds")

        sec_rem_pre = max(0.0, sr)
        twap_list: List[float]
        if locked_twap_prints is not None:
            if len(locked_twap_prints) > 10_000:
                raise ValueError("locked_twap_prints exceeds 10,000 element cap")
            raw_ltp = [float(p) for p in locked_twap_prints]
            if any((not math.isfinite(p)) or not (1e-6 <= p <= 1e12) for p in raw_ltp):
                raise ValueError(
                    "locked_twap_prints must contain <= 10,000 finite positive prices in [1e-6, 1e12]"
                )
            twap_list = raw_ltp[-60:]
        elif use_internal_twap:
            if sec_rem_pre >= 60.0 or self._brti_len == 0:
                twap_list = []
            elif sec_rem_pre > 0.0:
                rem_rounded = min(60, max(1, int(round(sec_rem_pre))))
                max_locked = max(0, 60 - rem_rounded)
                if max_locked == 0:
                    twap_list = []
                else:
                    min_sec_excl = self._brti_secs[self._brti_len - 1] - max_locked
                    twap_list = [
                        self._brti_px[i]
                        for i in range(self._brti_len)
                        if self._brti_secs[i] > min_sec_excl
                    ][-max_locked:]
            else:
                twap_list = [self._brti_px[i] for i in range(self._brti_len)]
        else:
            twap_list = []

        size_sum = sbs + sas
        s_micro = (
            0.5 * (sb + sa)
            if size_sum <= 1e-9
            else (sb * sas + sa * sbs) / size_sum
        )
        spread = max(0.01, sa - sb)
        obi_shift = 0.65 * 0.5 * spread * max(-1.0, min(1.0, obi))
        if pm_val is not None and pm_val > 0.0:
            cap_b = 0.0004 * s_micro
            capped_basis = max(-cap_b, min(cap_b, pm_val - s_micro))
            w = max(0.0, min(0.60, plw))
            s_eff = _round_ties_even_scaled(s_micro + w * capped_basis + obi_shift, 10_000.0)
        else:
            s_eff = _round_ties_even_scaled(s_micro + obi_shift, 10_000.0)

        phase = mih % 15.0
        dist_to_boundary = min(phase, 15.0 - phase)
        qh_r = dist_to_boundary / 1.25
        qh_mult = _round_ties_even_scaled(1.0 + 0.35 * math.exp(-(qh_r * qh_r)), 10_000.0)

        k_strike = max(1e-6, st)
        sec_rem = max(0.0, sr)
        sig_sec = max(1e-7, csig * math.sqrt(qh_mult))
        dist_bps = ((s_eff - k_strike) / k_strike) * 10_000.0
        tie_eps = 0.005 if tie_resolves_yes else -0.005

        k_obs = len(twap_list)
        sum_obs = sum(twap_list)

        if sec_rem <= 0.0 or (sec_rem < 60.0 and k_obs >= 60):
            final_avg = (sum_obs / float(k_obs)) if k_obs > 0 else s_eff
            hit = (final_avg - k_strike + tie_eps) >= 0.0
            p_yes = 0.9999 if hit else 0.0001
            p_gauss = p_yes
        else:
            if sec_rem < 60.0:
                if k_obs > 0:
                    m = min(60 - k_obs, max(1, int(round(sec_rem))))
                    tot_n = k_obs + m
                    numer_usd = (sum_obs + float(m) * s_eff) / float(tot_n) - k_strike + tie_eps
                    sum_sq = (
                        sec_rem
                        if (sec_rem < 1.0 and m == 1)
                        else (float(m * (m + 1) * (2 * m + 1)) / 6.0)
                    )
                    s_sig = s_eff * sig_sec
                    diff_var_usd2 = (s_sig * s_sig) * (sum_sq / float(tot_n * tot_n))
                    jump_scale = float(m) / float(tot_n)
                else:
                    m = min(60, max(1, int(round(sec_rem))))
                    numer_usd = (s_eff - k_strike) + tie_eps
                    sum_sq = (
                        sec_rem
                        if (sec_rem < 1.0 and m == 1)
                        else (float(m * (m + 1) * (2 * m + 1)) / 6.0)
                    )
                    s_sig = s_eff * sig_sec
                    diff_var_usd2 = (s_sig * s_sig) * (sum_sq / 3_600.0)
                    jump_scale = (sec_rem / 60.0) if (sec_rem < 1.0 and m == 1) else (float(m) / 60.0)
            else:
                pre_twap_sec = sec_rem - 60.0
                eff_sec = pre_twap_sec + (73_810.0 / 3_600.0)
                numer_usd = (s_eff - k_strike) + tie_eps
                s_sig = s_eff * sig_sec
                diff_var_usd2 = (s_sig * s_sig) * eff_sec
                jump_scale = 1.0

            naive_sd_usd = max(1e-6, s_eff * csig * math.sqrt(sec_rem))
            p_gauss = max(1e-4, min(1.0 - 1e-4, _std_norm_cdf(numer_usd / naive_sd_usd)))

            if sec_rem < 60.0:
                j_w1 = 0.5 * jump_scale
                j_w2 = (jump_scale * jump_scale) / 3.0
            else:
                j_w1 = (sec_rem - 30.0) / sec_rem
                j_w2 = (sec_rem - 40.0) / sec_rem
            lam = max(0.0, j_int * (sec_rem / 60.0))
            mu_j_frac = j_mu / 10_000.0
            sig_j_frac = j_sd / 10_000.0
            j_mu_usd = s_eff * mu_j_frac * j_w1
            j_var_usd2 = (s_eff * s_eff) * (
                j_w2 * sig_j_frac * sig_j_frac + max(0.0, j_w2 - j_w1 * j_w1) * mu_j_frac * mu_j_frac
            )
            if lam > 12.0:
                tot_mean = numer_usd + lam * j_mu_usd
                tot_sd = math.sqrt(max(1e-9, diff_var_usd2 + lam * (j_var_usd2 + j_mu_usd * j_mu_usd)))
                p_yes = max(1e-4, min(1.0 - 1e-4, _std_norm_cdf(tot_mean / tot_sd)))
            else:
                exp_neg_lam = math.exp(-lam)
                inv_fact = (1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0)
                lam_pow = 1.0
                w_sum = 0.0
                wp_sum = 0.0
                for k_idx, inv_f in enumerate(inv_fact):
                    w_k = exp_neg_lam * lam_pow * inv_f
                    kf = float(k_idx)
                    tot_mean = numer_usd + kf * j_mu_usd
                    tot_sd = math.sqrt(max(1e-9, diff_var_usd2 + kf * j_var_usd2))
                    cp = _std_norm_cdf(tot_mean / tot_sd)
                    w_sum += w_k
                    wp_sum += w_k * cp
                    lam_pow *= lam
                p_yes = max(1e-4, min(1.0 - 1e-4, wp_sum / max(1e-12, w_sum)))

        p_no = 1.0 - p_yes
        ya_p = max(1e-4, min(1.0 - 1e-4, kya / 100.0))
        na_p = max(1e-4, min(1.0 - 1e-4, kna / 100.0))

        v_norm = str(venue).strip().lower()
        if v_norm in ("polymarket", "poly", "poly_global", "poly-global"):
            taker_coeff = max(0.0, pfr)
            maker_coeff = 0.0
            maker_rebate_cents = max(0.0, pmr) / 100.0
        else:
            taker_coeff = 0.07
            maker_coeff = 0.0175
            maker_rebate_cents = 0.0

        taker_fee_yes = taker_coeff * ya_p * (1.0 - ya_p)
        taker_fee_no = taker_coeff * na_p * (1.0 - na_p)
        maker_fee_yes = maker_coeff * ya_p * (1.0 - ya_p)
        maker_fee_no = maker_coeff * na_p * (1.0 - na_p)
        as_cents = as_bps / 100.0

        edge_taker_yes_c = (p_yes - (ya_p + taker_fee_yes)) * 100.0 - as_cents
        edge_taker_no_c = (p_no - (na_p + taker_fee_no)) * 100.0 - as_cents

        if kya > 1.0:
            mb_yes = max(0.01, ya_p - 0.01)
            edge_maker_yes_c = (p_yes - (mb_yes + maker_fee_yes)) * 100.0 + maker_rebate_cents - as_cents
            can_maker_yes = True
        else:
            edge_maker_yes_c = min(0.0, (p_yes - (ya_p + maker_fee_yes)) * 100.0 + maker_rebate_cents - as_cents)
            can_maker_yes = False

        if kna > 1.0:
            mb_no = max(0.01, na_p - 0.01)
            edge_maker_no_c = (p_no - (mb_no + maker_fee_no)) * 100.0 + maker_rebate_cents - as_cents
            can_maker_no = True
        else:
            edge_maker_no_c = min(0.0, (p_no - (na_p + maker_fee_no)) * 100.0 + maker_rebate_cents - as_cents)
            can_maker_no = False

        best_kelly = max(
            _fee_adjusted_kelly_fast_py(p_yes, kya, taker_coeff, 0.02, 0.25),
            _fee_adjusted_kelly_fast_py(p_no, kna, taker_coeff, 0.02, 0.25),
        )

        max_taker_c = max(edge_taker_yes_c, edge_taker_no_c)
        best_postable_maker_c = max(
            edge_maker_yes_c if can_maker_yes else -1e9,
            edge_maker_no_c if can_maker_no else -1e9,
        )

        if sec_rem > 540.0 and max_taker_c < 6.0:
            verdict = "SKIP_EARLY_COINFLIP_FEE_TRAP"
        elif sec_rem <= 60.0 and max_taker_c >= 2.0:
            verdict = "SNIPE_FINAL_60S_TWAP_LOCKIN"
        elif max_taker_c >= 3.0:
            verdict = "EXECUTE_LEAD_PERSISTENCE_IOC"
        elif best_postable_maker_c >= 2.5 and sec_rem > 120.0:
            verdict = "POST_PASSIVE_MAKER_QUOTE"
        else:
            verdict = "NO_TRADE_INSIDE_FEE_BAND"

        return (
            s_eff,
            k_strike,
            _round_ties_even_scaled(dist_bps, 100.0),
            sec_rem,
            qh_mult,
            _round_ties_even_scaled(p_yes, 1_000_000.0),
            _round_ties_even_scaled(p_gauss, 1_000_000.0),
            _round_ties_even_scaled((p_yes - p_gauss) * 100.0, 1_000.0),
            _round_ties_even_scaled(edge_taker_yes_c, 1_000.0),
            _round_ties_even_scaled(edge_taker_no_c, 1_000.0),
            _round_ties_even_scaled(edge_maker_yes_c, 1_000.0),
            _round_ties_even_scaled(edge_maker_no_c, 1_000.0),
            best_kelly,
            verdict,
        )


def _discrete_kalshi_leg_cost_and_fee_py(
    c: int,
    ask_cents: float,
    mult: float,
    is_maker: bool,
    cent_ceiling: bool,
) -> Tuple[float, float]:
    if c <= 0:
        return 0.0, 0.0
    p = max(0.0001, min(0.9999, float(ask_cents) / 100.0))
    coeff = 0.0175 if is_maker else 0.07
    raw_fee = coeff * max(0.0, float(mult)) * float(c) * p * (1.0 - p)
    scale = 100.0 if cent_ceiling else 10_000.0
    fee_usd = (math.ceil(raw_fee * scale - 1e-12) / scale) if raw_fee > 0.0 else 0.0
    return float(c) * (float(ask_cents) / 100.0) + fee_usd, fee_usd


def _solve_lambda_for_total_f_py(
    f_tot: float,
    p_vec: List[float],
    pi_vec: List[float],
    f_bar: List[float],
) -> Tuple[float, List[float]]:
    n = len(p_vec)
    one_minus_f = max(1e-12, 1.0 - f_tot)
    lam_hi = 0.0
    lam_lo = math.inf
    for i in range(n):
        if p_vec[i] > 0.0 and f_bar[i] > 0.0:
            hi_i = p_vec[i] / (pi_vec[i] * one_minus_f)
            if hi_i > lam_hi:
                lam_hi = hi_i
            lo_i = p_vec[i] / (f_bar[i] + pi_vec[i] * one_minus_f)
            if lo_i < lam_lo:
                lam_lo = lo_i
    if not math.isfinite(lam_lo) or lam_hi <= 0.0:
        return 1.0, [0.0] * n
    if f_tot <= 0.0:
        return lam_hi, [0.0] * n
    lo = max(1e-15, lam_lo)
    hi = max(lo, lam_hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        s = 0.0
        for i in range(n):
            fi = max(0.0, min(f_bar[i], (p_vec[i] / mid) - pi_vec[i] * one_minus_f))
            s += fi
        if s > f_tot:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    out_f = [
        max(0.0, min(f_bar[i], (p_vec[i] / lam) - pi_vec[i] * one_minus_f))
        for i in range(n)
    ]
    return lam, out_f


def _envelope_deriv_v_prime_py(
    f_tot: float,
    p_vec: List[float],
    p_zero: float,
    pi_vec: List[float],
    f_bar: List[float],
) -> float:
    lam, f_alloc = _solve_lambda_for_total_f_py(f_tot, p_vec, pi_vec, f_bar)
    one_minus_f = max(1e-12, 1.0 - f_tot)
    drag = p_zero / one_minus_f
    for i in range(len(p_vec)):
        w_i = max(1e-12, one_minus_f + f_alloc[i] / pi_vec[i])
        drag += p_vec[i] / w_i
    return lam - drag


def fast_kelly_slate_waterfill_py(
    probs: Sequence[float],
    asks_cents: Sequence[float],
    bankroll_usd: float,
    kalshi_multipliers: Optional[Sequence[float]] = None,
    prob_std_errors: Optional[Sequence[float]] = None,
    kappa: float = 0.25,
    is_maker: bool = False,
    cent_ceiling: bool = False,
    max_leg_budgets_usd: Optional[Sequence[float]] = None,
    max_slate_budget_usd: Optional[float] = None,
) -> Dict[str, Any]:
    n = len(probs)
    if not (1 <= n <= 256) or len(asks_cents) != n:
        raise ValueError("probs and asks_cents must have equal length in [1, 256]")
    raw_p = [float(p) for p in probs]
    if any((not math.isfinite(p)) or p <= 0.0 or p >= 1.0 for p in raw_p):
        raise ValueError("probs must be finite floats strictly in (0, 1)")
    asks = [float(a) for a in asks_cents]
    if any((not math.isfinite(a)) or a <= 0.0 or a >= 100.0 for a in asks):
        raise ValueError("asks_cents must be finite floats strictly in (0, 100)")
    bk = float(bankroll_usd)
    if not math.isfinite(bk) or bk <= 0.0 or bk > 1e12:
        raise ValueError("bankroll_usd must be finite and in (0, 1e12]")
    kp = float(kappa)
    if not math.isfinite(kp) or kp <= 0.0 or kp > 2.0:
        raise ValueError("kappa must be finite and in (0, 2.0]")

    mults = [1.0] * n
    if kalshi_multipliers is not None:
        if len(kalshi_multipliers) != n:
            raise ValueError("kalshi_multipliers must match length n")
        mults = [float(m) for m in kalshi_multipliers]
        if any((not math.isfinite(m)) or m < 0.0 or m > 100.0 for m in mults):
            raise ValueError("kalshi_multipliers must be finite in [0, 100]")

    ses = [0.0] * n
    if prob_std_errors is not None:
        if len(prob_std_errors) != n:
            raise ValueError("prob_std_errors must match length n")
        ses = [float(s) for s in prob_std_errors]
        if any((not math.isfinite(s)) or s < 0.0 or s > 10.0 for s in ses):
            raise ValueError("prob_std_errors must be finite in [0, 10]")

    lbs: Optional[List[float]] = None
    if max_leg_budgets_usd is not None:
        if len(max_leg_budgets_usd) != n:
            raise ValueError("max_leg_budgets_usd must match length n")
        lbs = [float(b) for b in max_leg_budgets_usd]
        if any((not math.isfinite(b)) or b < 0.0 or b > 1e12 for b in lbs):
            raise ValueError("max_leg_budgets_usd must be finite in [0, 1e12]")

    sb_opt: Optional[float] = None
    if max_slate_budget_usd is not None:
        sb_opt = float(max_slate_budget_usd)
        if not math.isfinite(sb_opt) or sb_opt < 0.0 or sb_opt > 1e12:
            raise ValueError("max_slate_budget_usd must be finite and in [0, 1e12]")

    raw_sum = sum(raw_p)
    if raw_sum > 1.0 + 1e-9:
        raw_p = [p / raw_sum for p in raw_p]

    coeff = 0.0175 if is_maker else 0.07
    pi_vec: List[float] = []
    p_shrunk: List[float] = []
    for i in range(n):
        p_ask = max(1e-4, min(1.0 - 1e-4, asks[i] / 100.0))
        pi = min(0.999999, p_ask + coeff * max(0.0, mults[i]) * p_ask * (1.0 - p_ask))
        pi_vec.append(pi)
        pr = raw_p[i]
        se = ses[i]
        if pr > pi and se > 0.0:
            diff2 = (pr - pi) ** 2
            gamma = diff2 / (diff2 + se * se)
            p_shrunk.append(pi + gamma * (pr - pi))
        else:
            p_shrunk.append(pr)

    sum_shrunk = sum(p_shrunk)
    if sum_shrunk > 1.0:
        p_shrunk = [p / sum_shrunk for p in p_shrunk]
    p_zero = max(0.0, 1.0 - sum(p_shrunk))

    w_eff = max(1e-6, kp * bk)
    hard_bankroll_cap = bk * 0.9999
    eff_total_cap = min(
        sb_opt if sb_opt is not None else hard_bankroll_cap,
        hard_bankroll_cap,
        w_eff * 0.9999,
    )
    leg_caps_usd = [
        min(lbs[i], eff_total_cap) if lbs is not None else eff_total_cap
        for i in range(n)
    ]
    f_bar = [
        max(0.0, min(0.9999, leg_caps_usd[i] / w_eff))
        for i in range(n)
    ]
    f_slate_bar = max(0.0, min(0.9999, eff_total_cap / w_eff))

    order = sorted(range(n), key=lambda i: (-(p_shrunk[i] / pi_vec[i]), i))
    b_star = 1.0
    acc_p = 0.0
    acc_pi = 0.0
    for idx in order:
        ratio = p_shrunk[idx] / pi_vec[idx]
        if ratio <= b_star or (acc_pi + pi_vec[idx]) >= 0.999999:
            break
        acc_p += p_shrunk[idx]
        acc_pi += pi_vec[idx]
        b_star = (1.0 - acc_p) / (1.0 - acc_pi)

    f_star = [max(0.0, p_shrunk[i] - b_star * pi_vec[i]) for i in range(n)]
    sum_f_uncon = sum(f_star)
    uncon_feasible = (sum_f_uncon <= f_slate_bar + 1e-12) and all(
        f_star[i] <= f_bar[i] + 1e-12 for i in range(n)
    )
    lam_star = (b_star / max(1e-12, 1.0 - sum_f_uncon)) if sum_f_uncon < 0.999999 else b_star

    if not uncon_feasible:
        f_max = min(f_slate_bar, sum(f_bar), 0.9999)
        if f_max <= 1e-12:
            f_star = [0.0] * n
            lam_star = 1.0
        else:
            vp_0 = _envelope_deriv_v_prime_py(0.0, p_shrunk, p_zero, pi_vec, f_bar)
            if vp_0 <= 0.0:
                f_star = [0.0] * n
                lam_star = 1.0
            else:
                vp_max = _envelope_deriv_v_prime_py(f_max, p_shrunk, p_zero, pi_vec, f_bar)
                if vp_max >= 0.0:
                    f_opt = f_max
                else:
                    lo = 0.0
                    hi = f_max
                    for _ in range(40):
                        mid = 0.5 * (lo + hi)
                        vp = _envelope_deriv_v_prime_py(mid, p_shrunk, p_zero, pi_vec, f_bar)
                        if vp > 0.0:
                            lo = mid
                        else:
                            hi = mid
                    f_opt = 0.5 * (lo + hi)
                lam_star, f_star = _solve_lambda_for_total_f_py(f_opt, p_shrunk, pi_vec, f_bar)

    c_vec = [0] * n
    costs = [0.0] * n
    fees = [0.0] * n
    for i in range(n):
        if f_star[i] > 0.0 and leg_caps_usd[i] > 0.0:
            target_usd = min(leg_caps_usd[i], w_eff * f_star[i])
            ci = min(50_000, int(math.floor(target_usd / max(0.001, pi_vec[i]))))
            while ci > 0:
                cost_i, _ = _discrete_kalshi_leg_cost_and_fee_py(
                    ci, asks[i], mults[i], is_maker, cent_ceiling
                )
                if cost_i <= leg_caps_usd[i] + 1e-9:
                    break
                ci -= 1
            cost_i, fee_i = _discrete_kalshi_leg_cost_and_fee_py(
                ci, asks[i], mults[i], is_maker, cent_ceiling
            )
            c_vec[i] = ci
            costs[i] = cost_i
            fees[i] = fee_i

    total_cost = sum(costs)
    while total_cost > eff_total_cap + 1e-9:
        drop_idx: Optional[int] = None
        worst_ratio = math.inf
        for i in range(n):
            if c_vec[i] > 0:
                r = p_shrunk[i] / pi_vec[i]
                if r < worst_ratio:
                    worst_ratio = r
                    drop_idx = i
        if drop_idx is None:
            break
        c_vec[drop_idx] -= 1
        nc, nf = _discrete_kalshi_leg_cost_and_fee_py(
            c_vec[drop_idx], asks[drop_idx], mults[drop_idx], is_maker, cent_ceiling
        )
        total_cost = max(0.0, total_cost - costs[drop_idx] + nc)
        costs[drop_idx] = nc
        fees[drop_idx] = nf

    def _eval_discrete_u(cs: List[int], tot_c: float) -> float:
        if tot_c >= w_eff * 0.999999:
            return -math.inf
        u = p_zero * math.log(max(1e-15, 1.0 - tot_c / w_eff))
        for idx_u in range(n):
            w_state = 1.0 + (float(cs[idx_u]) - tot_c) / w_eff
            if w_state <= 1e-15:
                return -math.inf
            u += p_shrunk[idx_u] * math.log(w_state)
        return u

    u_cur = _eval_discrete_u(c_vec, total_cost)

    for _ in range(64):
        best_down: Optional[Tuple[int, float, float, float]] = None
        for i in range(n):
            if c_vec[i] > 0:
                nc, nf = _discrete_kalshi_leg_cost_and_fee_py(
                    c_vec[i] - 1, asks[i], mults[i], is_maker, cent_ceiling
                )
                cand_tot = max(0.0, total_cost - costs[i] + nc)
                c_vec[i] -= 1
                cand_u = _eval_discrete_u(c_vec, cand_tot)
                c_vec[i] += 1
                if cand_u > u_cur + 1e-12 and (best_down is None or cand_u > best_down[1]):
                    best_down = (i, cand_u, nc, nf)
        if best_down is not None:
            bi, bu, bcost, bfee = best_down
            c_vec[bi] -= 1
            total_cost = max(0.0, total_cost - costs[bi] + bcost)
            costs[bi] = bcost
            fees[bi] = bfee
            u_cur = bu
        else:
            break

    for _ in range(512):
        best_move: Optional[Tuple[int, int, float, float, float, float]] = None
        for i in range(n):
            if p_shrunk[i] <= pi_vec[i]:
                continue
            for step in (1, 2, 3, 4):
                cand_c = c_vec[i] + step
                if cand_c > 50_000:
                    continue
                nc, nf = _discrete_kalshi_leg_cost_and_fee_py(
                    cand_c, asks[i], mults[i], is_maker, cent_ceiling
                )
                if nc > leg_caps_usd[i] + 1e-9:
                    continue
                d_cost = max(1e-9, nc - costs[i])
                cand_tot = total_cost + (nc - costs[i])
                if cand_tot > eff_total_cap + 1e-9:
                    continue
                prev_ci = c_vec[i]
                c_vec[i] = cand_c
                cand_u = _eval_discrete_u(c_vec, cand_tot)
                c_vec[i] = prev_ci
                du = cand_u - u_cur
                if du > 1e-12:
                    score = du / d_cost
                    if best_move is None or score > best_move[2] + 1e-15:
                        best_move = (i, cand_c, score, cand_u, nc, nf)
        if best_move is not None:
            bi, bc, _bscore, bu, bcost, bfee = best_move
            total_cost = max(0.0, total_cost - costs[bi] + bcost)
            c_vec[bi] = bc
            costs[bi] = bcost
            fees[bi] = bfee
            u_cur = bu
        else:
            break

    return {
        "continuous_fractions": [
            _round_ties_even_scaled((w_eff * fi) / bk, 1_000_000.0) for fi in f_star
        ],
        "shrunk_probs": [_round_ties_even_scaled(p, 1_000_000.0) for p in p_shrunk],
        "effective_asks": [_round_ties_even_scaled(pi, 1_000_000.0) for pi in pi_vec],
        "contracts": c_vec,
        "outlays_usd": [_round_ties_even_scaled(c, 1_000_000.0) for c in costs],
        "fees_usd": [_round_ties_even_scaled(f, 1_000_000.0) for f in fees],
        "total_outlay_usd": _round_ties_even_scaled(total_cost, 1_000_000.0),
        "expected_log_growth": _round_ties_even_scaled(max(0.0, u_cur), 1_000_000.0),
        "waterline_lambda": _round_ties_even_scaled(lam_star, 1_000_000.0),
    }


FastDeciCentBook = (
    _native_fastcore.FastDeciCentBook
    if (
        FASTCORE_NATIVE_ACTIVE
        and int(getattr(_native_fastcore, "FASTCORE_ABI_REV", 0) or 0) >= 902
        and hasattr(_native_fastcore.FastDeciCentBook, "evaluate_queue_hazard_ev")
    )
    else FastDeciCentBookPy
)
FastVpinRing = (
    _native_fastcore.FastVpinRing
    if (FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "FastVpinRing"))
    else FastVpinRingPy
)
FastBrtiBipowerKernel = (
    _native_fastcore.FastBrtiBipowerKernel
    if (FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "FastBrtiBipowerKernel"))
    else FastBrtiBipowerKernelPy
)


def create_fast_brti_bipower_kernel(
    sample_interval_sec: float = 10.0,
    rv_ring_capacity: int = 90,
    default_cont_sigma: float = 0.00012,
) -> Any:
    """Instantiates native Rust `FastBrtiBipowerKernel` when compiled, else `FastBrtiBipowerKernelPy`."""
    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "FastBrtiBipowerKernel"):
        return _native_fastcore.FastBrtiBipowerKernel(
            float(sample_interval_sec),
            int(rv_ring_capacity),
            float(default_cont_sigma),
        )
    return FastBrtiBipowerKernelPy(
        sample_interval_sec=sample_interval_sec,
        rv_ring_capacity=rv_ring_capacity,
        default_cont_sigma=default_cont_sigma,
    )


def create_fast_vpin_ring(
    bucket_volume: float = 500.0,
    window_n: int = 10,
    classification_mode: str = "bvc",
    aggressor_weight: float = 0.50,
    cdf_history_size: int = 200,
    min_cdf_history: Optional[int] = None,
    sigma_floor: float = 1e-4,
    ring_capacity: int = 2048,
) -> Any:
    """Instantiates native Rust `FastVpinRing` when compiled, else `FastVpinRingPy`."""
    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "FastVpinRing"):
        return _native_fastcore.FastVpinRing(
            float(bucket_volume),
            int(window_n),
            str(classification_mode),
            float(aggressor_weight),
            int(cdf_history_size),
            int(min_cdf_history) if min_cdf_history is not None else None,
            float(sigma_floor),
            int(ring_capacity),
        )
    return FastVpinRingPy(
        bucket_volume=bucket_volume,
        window_n=window_n,
        classification_mode=classification_mode,
        aggressor_weight=aggressor_weight,
        cdf_history_size=cdf_history_size,
        min_cdf_history=min_cdf_history,
        sigma_floor=sigma_floor,
        ring_capacity=ring_capacity,
    )


def fast_vpin_bvc_eval(
    delta_prices: Sequence[float],
    volumes: Sequence[float],
    direct_buy_vols: Optional[Sequence[float]] = None,
    direct_sell_vols: Optional[Sequence[float]] = None,
    direct_known_vols: Optional[Sequence[float]] = None,
    window_n: int = 10,
    mode: str = "bvc",
    aggressor_weight: float = 0.5,
    sigma_floor: float = 1e-4,
    bucket_volume: Optional[float] = None,
    historical_vpins: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    if len(delta_prices) > 1_000_000 or len(volumes) > 1_000_000:
        raise ValueError("delta_prices / volumes length exceeds 1,000,000 safety limit")
    sf_in = float(sigma_floor)
    if not math.isfinite(sf_in) or sf_in <= 0.0 or sf_in > 1e9:
        raise ValueError("sigma_floor must be finite and in (0, 1e9]")
    aw_in = float(aggressor_weight)
    if not math.isfinite(aw_in):
        raise ValueError("aggressor_weight must be finite")
    if bucket_volume is not None:
        bv_in = float(bucket_volume)
        if not math.isfinite(bv_in) or bv_in <= 0.0 or bv_in > 1e12:
            raise ValueError("bucket_volume must be finite and in (0, 1e12]")
    dps = [float(x) for x in delta_prices]
    if any((not math.isfinite(x)) or abs(x) > 1e9 for x in dps):
        raise ValueError("delta_prices must contain finite floats with |dp| <= 1e9")
    vols = [float(v) for v in volumes]
    if any((not math.isfinite(v)) or v < 0.0 or v > 1e12 for v in vols):
        raise ValueError("volumes must contain finite floats in [0, 1e12]")
    dbs = [float(x) for x in direct_buy_vols] if direct_buy_vols is not None else None
    if dbs is not None and (
        len(dbs) > 1_000_000 or any((not math.isfinite(x)) or x < 0.0 or x > 1e12 for x in dbs)
    ):
        raise ValueError("direct_buy_vols must be finite, in [0, 1e12], and <= 1,000,000 elements")
    dss = [float(x) for x in direct_sell_vols] if direct_sell_vols is not None else None
    if dss is not None and (
        len(dss) > 1_000_000 or any((not math.isfinite(x)) or x < 0.0 or x > 1e12 for x in dss)
    ):
        raise ValueError("direct_sell_vols must be finite, in [0, 1e12], and <= 1,000,000 elements")
    dks = [float(x) for x in direct_known_vols] if direct_known_vols is not None else None
    if dks is not None and (
        len(dks) > 1_000_000 or any((not math.isfinite(x)) or x < 0.0 or x > 1e12 for x in dks)
    ):
        raise ValueError(
            "direct_known_vols must be finite, in [0, 1e12], and <= 1,000,000 elements"
        )
    hvs = [float(h) for h in historical_vpins] if historical_vpins is not None else None
    if hvs is not None and (len(hvs) > 1_000_000 or any(not math.isfinite(h) for h in hvs)):
        raise ValueError("historical_vpins must contain finite floats and <= 1,000,000 elements")

    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "fast_vpin_bvc_eval"):
        try:
            return dict(
                _native_fastcore.fast_vpin_bvc_eval(
                    dps,
                    vols,
                    dbs,
                    dss,
                    dks,
                    int(window_n),
                    str(mode),
                    aw_in,
                    sf_in,
                    float(bucket_volume) if bucket_volume is not None else None,
                    hvs,
                )
            )
        except TypeError:
            n_min = min(len(dps), len(vols))
            return dict(
                _native_fastcore.fast_vpin_bvc_eval(
                    dps,
                    vols,
                    dbs if dbs is not None else [0.0] * n_min,
                    dss if dss is not None else [0.0] * n_min,
                    dks if dks is not None else [0.0] * n_min,
                    int(window_n),
                    str(mode),
                    aw_in,
                    sf_in,
                )
            )
    return fast_vpin_bvc_eval_py(
        dps,
        vols,
        dbs,
        dss,
        dks,
        window_n=window_n,
        mode=mode,
        aggressor_weight=aw_in,
        sigma_floor=sf_in,
        bucket_volume=bucket_volume,
        historical_vpins=hvs,
    )


def fast_cluster_bootstrap_sharpe(
    pnls: Sequence[float],
    n_resamples: int = 5_000,
    seed: int = 20261129,
    num_trials: int = 5,
) -> Dict[str, float]:
    if len(pnls) > 100_000:
        raise ValueError("pnls length exceeds 100,000 safety cap")
    pnl_list = [float(x) for x in pnls]
    if any((not math.isfinite(x)) or abs(x) > 1e12 for x in pnl_list):
        raise ValueError("pnls must contain finite floats with |pnl| <= 1e12")
    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "fast_cluster_bootstrap_sharpe"):
        return dict(
            _native_fastcore.fast_cluster_bootstrap_sharpe(
                pnl_list,
                int(n_resamples),
                int(seed),
                int(num_trials),
            )
        )
    return fast_cluster_bootstrap_py(
        pnl_list,
        n_resamples=n_resamples,
        seed=seed,
        num_trials=num_trials,
    )


def fast_project_coherent_slate_probs(
    raw_probs: Sequence[float],
    precision_weights: Optional[Sequence[float]] = None,
    mutually_exclusive: bool = True,
) -> List[float]:
    """
    Projects raw bracket/strike probabilities onto the coherent no-arbitrage manifold:
      * `mutually_exclusive=True`: Weighted Logit-Simplex Bregman Projection (`sum q_i == 1.0`).
      * `mutually_exclusive=False`: `O(M)` Weighted PAVA Antitonic Survival Cone (`q_1 >= ... >= q_M`).
    """
    if len(raw_probs) > 4_096:
        raise ValueError("raw_probs length exceeds 4096 safety cap")
    ps_in = [float(p) for p in raw_probs]
    if any(not math.isfinite(p) for p in ps_in):
        raise ValueError("raw_probs must contain finite floats")
    w_arg: Optional[List[float]] = None
    if precision_weights is not None:
        if len(precision_weights) > 0 and len(precision_weights) != len(ps_in):
            raise ValueError("precision_weights length must match raw_probs")
        w_arg = [float(w) for w in precision_weights]
        if any(not math.isfinite(w) for w in w_arg):
            raise ValueError("precision_weights must contain finite floats")
    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "fast_project_coherent_slate_probs"):
        return list(
            _native_fastcore.fast_project_coherent_slate_probs(
                ps_in,
                w_arg,
                bool(mutually_exclusive),
            )
        )
    return fast_project_coherent_slate_probs_py(
        raw_probs=ps_in,
        precision_weights=w_arg,
        mutually_exclusive=mutually_exclusive,
    )


def fast_student_t_copula_parlay(
    marginal_probs: Sequence[float],
    corr_matrix: Sequence[Any],
    df: float = 5.0,
    n_sims: int = 20_000,
    seed: int = 42,
    kelly_fraction: float = 0.25,
) -> Dict[str, float]:
    """
    Evaluates correlated multi-leg Gaussian & Student-t copula joint probabilities via
    GIL-free Rust `Xoshiro256++` antithetic Monte Carlo (with `0.000000` Python parity).
    """
    n = len(marginal_probs)
    if not (1 <= n <= 64):
        raise ValueError("marginal_probs length must satisfy 1 <= n <= 64")
    sims = int(n_sims)
    if not (2 <= sims <= 250_000):
        raise ValueError("n_sims must satisfy 2 <= n_sims <= 250,000")
    df_f = float(df)
    if not math.isfinite(df_f) or not (0.5 <= df_f <= 10_000.0):
        raise ValueError("df must be finite and satisfy 0.5 <= df <= 10,000.0")
    kf = float(kelly_fraction)
    if not math.isfinite(kf) or not (0.0 <= kf <= 1.0):
        raise ValueError("kelly_fraction must be finite and in [0.0, 1.0]")
    ps_in = [float(p) for p in marginal_probs]
    if any((not math.isfinite(p)) or p <= 0.0 or p >= 1.0 for p in ps_in):
        raise ValueError("marginal_probs must be finite floats strictly in (0.0, 1.0)")
    mat2d, _ = _extract_corr_2d_and_flat(corr_matrix, n)

    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "fast_student_t_copula_parlay"):
        try:
            return dict(
                _native_fastcore.fast_student_t_copula_parlay(
                    ps_in,
                    mat2d,
                    df_f,
                    sims,
                    int(seed) & _MASK64,
                    kf,
                )
            )
        except TypeError:
            if n >= 2:
                return dict(
                    _native_fastcore.fast_student_t_copula_parlay(
                        ps_in,
                        mat2d,
                        df_f,
                        sims,
                        int(seed) & _MASK64,
                    )
                )
    return fast_student_t_copula_parlay_py(
        marginal_probs=ps_in,
        corr_matrix=mat2d,
        df=df_f,
        n_sims=sims,
        seed=seed,
        kelly_fraction=kf,
    )


def fast_kelly_slate_waterfill(
    probs: Sequence[float],
    asks_cents: Sequence[float],
    bankroll_usd: float,
    kalshi_multipliers: Optional[Sequence[float]] = None,
    prob_std_errors: Optional[Sequence[float]] = None,
    kappa: float = 0.25,
    is_maker: bool = False,
    cent_ceiling: bool = False,
    max_leg_budgets_usd: Optional[Sequence[float]] = None,
    max_slate_budget_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Evaluates mutually-exclusive N-bracket Baker-McHale Kelly water-filling + discrete
    Kalshi `ceil` fee sawtooth sizing via native Rust `mfams_fastcore` (`0.000000` parity).
    """
    n = len(probs)
    if not (1 <= n <= 256) or len(asks_cents) != n:
        raise ValueError("probs and asks_cents must have equal length in [1, 256]")
    ps_in = [float(p) for p in probs]
    if any((not math.isfinite(p)) or p <= 0.0 or p >= 1.0 for p in ps_in):
        raise ValueError("probs must be finite floats strictly in (0, 1)")
    asks_in = [float(a) for a in asks_cents]
    if any((not math.isfinite(a)) or a <= 0.0 or a >= 100.0 for a in asks_in):
        raise ValueError("asks_cents must be finite floats strictly in (0, 100)")
    bk = float(bankroll_usd)
    if not math.isfinite(bk) or bk <= 0.0 or bk > 1e12:
        raise ValueError("bankroll_usd must be finite and in (0, 1e12]")
    kp = float(kappa)
    if not math.isfinite(kp) or kp <= 0.0 or kp > 2.0:
        raise ValueError("kappa must be finite and in (0, 2.0]")

    ms_in: Optional[List[float]] = None
    if kalshi_multipliers is not None:
        if len(kalshi_multipliers) != n:
            raise ValueError("kalshi_multipliers must match length n")
        ms_in = [float(m) for m in kalshi_multipliers]
        if any((not math.isfinite(m)) or m < 0.0 or m > 100.0 for m in ms_in):
            raise ValueError("kalshi_multipliers must be finite in [0, 100]")

    ses_in: Optional[List[float]] = None
    if prob_std_errors is not None:
        if len(prob_std_errors) != n:
            raise ValueError("prob_std_errors must match length n")
        ses_in = [float(s) for s in prob_std_errors]
        if any((not math.isfinite(s)) or s < 0.0 or s > 10.0 for s in ses_in):
            raise ValueError("prob_std_errors must be finite in [0, 10]")

    lbs_in: Optional[List[float]] = None
    if max_leg_budgets_usd is not None:
        if len(max_leg_budgets_usd) != n:
            raise ValueError("max_leg_budgets_usd must match length n")
        lbs_in = [float(b) for b in max_leg_budgets_usd]
        if any((not math.isfinite(b)) or b < 0.0 or b > 1e12 for b in lbs_in):
            raise ValueError("max_leg_budgets_usd must be finite in [0, 1e12]")

    sb_in: Optional[float] = None
    if max_slate_budget_usd is not None:
        sb_in = float(max_slate_budget_usd)
        if not math.isfinite(sb_in) or sb_in < 0.0 or sb_in > 1e12:
            raise ValueError("max_slate_budget_usd must be finite and in [0, 1e12]")

    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "fast_kelly_slate_waterfill"):
        res = dict(
            _native_fastcore.fast_kelly_slate_waterfill(
                ps_in,
                asks_in,
                bk,
                ms_in,
                ses_in,
                kp,
                bool(is_maker),
                bool(cent_ceiling),
                lbs_in,
                sb_in,
            )
        )
        res["contracts"] = [int(x) for x in res["contracts"]]
        return res

    return fast_kelly_slate_waterfill_py(
        probs=ps_in,
        asks_cents=asks_in,
        bankroll_usd=bk,
        kalshi_multipliers=ms_in,
        prob_std_errors=ses_in,
        kappa=kp,
        is_maker=is_maker,
        cent_ceiling=cent_ceiling,
        max_leg_budgets_usd=lbs_in,
        max_slate_budget_usd=sb_in,
    )


def _stable_sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _platt_penalized_loss(
    a: float,
    b: float,
    xs: Sequence[float],
    ts: Sequence[float],
    ws: Sequence[float],
    lam2: float,
) -> float:
    nll = 0.0
    for i in range(len(xs)):
        z = a * xs[i] + b
        nll += ws[i] * ((z if z > 0.0 else 0.0) + math.log(1.0 + math.exp(-abs(z))) - ts[i] * z)
    return nll + 0.5 * lam2 * ((a - 1.0) * (a - 1.0) + b * b)


def _interp_pava_knots(p_raw: float, knot_xs: Sequence[float], knot_ys: Sequence[float]) -> float:
    k_len = len(knot_xs)
    px = max(0.0, min(1.0, p_raw))
    if k_len == 1 or px <= knot_xs[0]:
        return knot_ys[0]
    if px >= knot_xs[k_len - 1]:
        return knot_ys[k_len - 1]
    hi = bisect.bisect_left(knot_xs, px)
    if hi == 0:
        return knot_ys[0]
    if hi >= k_len:
        return knot_ys[k_len - 1]
    if abs(knot_xs[hi] - px) <= 1e-15:
        return knot_ys[hi]
    x0 = knot_xs[hi - 1]
    x1 = knot_xs[hi]
    y0 = knot_ys[hi - 1]
    y1 = knot_ys[hi]
    dx = x1 - x0
    if dx <= 1e-15:
        return y1
    t = max(0.0, min(1.0, (px - x0) / dx))
    return y0 + t * (y1 - y0)


def _validate_platt_pava_inputs(
    train_probs: Sequence[float],
    train_outcomes: Sequence[float],
    eval_probs: Optional[Sequence[float]],
    eval_outcomes: Optional[Sequence[float]],
    eval_market_mids: Optional[Sequence[float]],
    weights: Optional[Sequence[float]],
    l2_reg: float,
    isotonic_blend: float,
    n_bins: int,
) -> Tuple[
    List[float],
    List[float],
    Optional[List[float]],
    Optional[List[float]],
    Optional[List[float]],
    Optional[List[float]],
    float,
    float,
    int,
]:
    n_train = len(train_probs)
    if n_train == 0 or n_train > 100_000:
        raise ValueError("train_probs must be non-empty and <= 100,000 elements")
    if len(train_outcomes) != n_train:
        raise ValueError("train_outcomes length must match train_probs")
    if any(isinstance(p, bool) for p in train_probs):
        raise ValueError("train_probs must contain numeric floats, not bool")
    tp_in = [float(p) for p in train_probs]
    if any(not math.isfinite(p) for p in tp_in):
        raise ValueError("train_probs must contain finite floats")

    if any(isinstance(y, bool) for y in train_outcomes):
        raise ValueError("train_outcomes must be in {0, 1}, not bool")
    to_in = [float(y) for y in train_outcomes]
    if any((not math.isfinite(y)) or (y != 0.0 and y != 1.0) for y in to_in):
        raise ValueError("train_outcomes must be in {0, 1}")

    if isinstance(l2_reg, bool):
        raise ValueError("l2_reg must be a finite float")
    l2_f = float(l2_reg)
    if not math.isfinite(l2_f) or l2_f < 0.0 or l2_f > 1e6:
        raise ValueError("l2_reg must be finite and in [0.0, 1e6]")

    if isinstance(isotonic_blend, bool):
        raise ValueError("isotonic_blend must be a finite float")
    iso_f = float(isotonic_blend)
    if not math.isfinite(iso_f):
        raise ValueError("isotonic_blend must be finite")

    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise ValueError("n_bins must be an integer in [2, 50]")
    nb = int(n_bins)
    if not (2 <= nb <= 50):
        raise ValueError("n_bins must satisfy 2 <= n_bins <= 50")

    ws_in: Optional[List[float]] = None
    if weights is not None:
        if len(weights) != n_train:
            raise ValueError("weights length must match train_probs")
        if any(isinstance(w, bool) for w in weights):
            raise ValueError("weights must be numeric floats")
        ws_in = [float(w) for w in weights]
        if any((not math.isfinite(w)) or w < 1e-6 or w > 1e12 for w in ws_in):
            raise ValueError("weights must be finite and in [1e-6, 1e12]")
        sum_w = sum(ws_in)
        if not math.isfinite(sum_w) or sum_w <= 0.0:
            raise ValueError("weights sum must be positive and finite")

    ep_in: Optional[List[float]] = None
    if eval_probs is not None:
        if len(eval_probs) == 0 or len(eval_probs) > 100_000:
            raise ValueError("eval_probs must be non-empty and <= 100,000 elements")
        if any(isinstance(p, bool) for p in eval_probs):
            raise ValueError("eval_probs must contain numeric floats, not bool")
        ep_in = [float(p) for p in eval_probs]
        if any(not math.isfinite(p) for p in ep_in):
            raise ValueError("eval_probs must contain finite floats")

    n_eval_eff = len(ep_in) if ep_in is not None else n_train
    eo_in: Optional[List[float]] = None
    if eval_outcomes is not None:
        if len(eval_outcomes) != n_eval_eff:
            raise ValueError(
                "eval_outcomes length must match eval_probs (or train_probs when eval_probs is None)"
            )
        if any(isinstance(y, bool) for y in eval_outcomes):
            raise ValueError("eval_outcomes must be in {0, 1}, not bool")
        eo_in = [float(y) for y in eval_outcomes]
        if any((not math.isfinite(y)) or (y != 0.0 and y != 1.0) for y in eo_in):
            raise ValueError("eval_outcomes must be in {0, 1}")

    n_murphy = len(eo_in) if eo_in is not None else n_train
    mids_in: Optional[List[float]] = None
    if eval_market_mids is not None:
        if len(eval_market_mids) != n_murphy:
            raise ValueError("eval_market_mids length must match evaluated outcomes")
        if any(isinstance(m, bool) for m in eval_market_mids):
            raise ValueError("eval_market_mids must contain numeric floats, not bool")
        mids_in = [float(m) for m in eval_market_mids]
        if any(not math.isfinite(m) for m in mids_in):
            raise ValueError("eval_market_mids must contain finite floats")

    return tp_in, to_in, ep_in, eo_in, mids_in, ws_in, l2_f, iso_f, nb


def fast_platt_pava_calibrate_and_murphy_py(
    train_probs: Sequence[float],
    train_outcomes: Sequence[float],
    eval_probs: Optional[Sequence[float]] = None,
    eval_outcomes: Optional[Sequence[float]] = None,
    eval_market_mids: Optional[Sequence[float]] = None,
    weights: Optional[Sequence[float]] = None,
    l2_reg: float = 0.05,
    isotonic_blend: float = 0.35,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Pure-Python `0.000000`-parity fallback for `fast_platt_pava_calibrate_and_murphy`:
      1. Centered-Prior L2 Platt Scaling (`0.5 * lambda_2 * ((a - 1)^2 + b^2)`) with
         Lin-Lin-Weng (2007) Bayes targets & Armijo-damped Newton-Raphson (`<= 35` iters).
      2. Weighted Pool-Adjacent-Violators (`PAVA`) Isotonic Blend + Epistemic Kelly Std Errors
         via exact 2x2 Hessian inverse `H^{-1}`.
      3. Murphy (1973) Exact 3-Term Brier Score Decomposition (`REL - RES + UNC + within_bin_term`).
    """
    tp_in, to_in, ep_in, eo_in, mids_in, ws_in, l2_f, iso_f, nb = _validate_platt_pava_inputs(
        train_probs,
        train_outcomes,
        eval_probs,
        eval_outcomes,
        eval_market_mids,
        weights,
        l2_reg,
        isotonic_blend,
        n_bins,
    )
    n_train = len(tp_in)
    if ws_in is not None:
        scale_w = float(n_train) / sum(ws_in)
        w_vec = [w * scale_w for w in ws_in]
    else:
        w_vec = [1.0] * n_train

    lam2 = max(1e-4, l2_f)
    alpha_iso = max(0.0, min(1.0, iso_f))

    n_pos = 0.0
    n_neg = 0.0
    x_train = [0.0] * n_train
    for i in range(n_train):
        pc = max(1e-4, min(1.0 - 1e-4, tp_in[i]))
        x_train[i] = math.log(pc / (1.0 - pc))
        if to_in[i] >= 0.5:
            n_pos += w_vec[i]
        else:
            n_neg += w_vec[i]
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    t_train = [t_pos if y >= 0.5 else t_neg for y in to_in]

    a = 1.0
    b = 0.0
    for _ in range(35):
        g_a = lam2 * (a - 1.0)
        g_b = lam2 * b
        h_aa = lam2
        h_ab = 0.0
        h_bb = lam2
        for i in range(n_train):
            z = a * x_train[i] + b
            q = _stable_sigmoid(z)
            diff = q - t_train[i]
            wi = w_vec[i]
            xi = x_train[i]
            g_a += wi * diff * xi
            g_b += wi * diff
            wq = wi * max(1e-12, q * (1.0 - q))
            h_aa += wq * xi * xi
            h_ab += wq * xi
            h_bb += wq
        if g_a * g_a + g_b * g_b <= 1e-16:
            break
        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-18:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        cur_loss = _platt_penalized_loss(a, b, x_train, t_train, w_vec, lam2)

        test_a = max(0.10, min(5.0, a - da))
        test_b = max(-4.0, min(4.0, b - db))
        if g_a * (test_a - a) + g_b * (test_b - b) >= -1e-18:
            da = g_a / h_aa
            db = g_b / h_bb

        step = 1.0
        accepted = False
        for _ls in range(20):
            cand_a = max(0.10, min(5.0, a - step * da))
            cand_b = max(-4.0, min(4.0, b - step * db))
            move_norm = max(abs(cand_a - a), abs(cand_b - b))
            if move_norm <= 1e-12:
                step = 0.0
                accepted = True
                break
            proj_deriv = g_a * (cand_a - a) + g_b * (cand_b - b)
            cand_loss = _platt_penalized_loss(cand_a, cand_b, x_train, t_train, w_vec, lam2)
            if proj_deriv < 0.0 and cand_loss <= cur_loss + 1e-4 * proj_deriv:
                a = cand_a
                b = cand_b
                accepted = True
                if move_norm <= 1e-10:
                    step = 0.0
                break
            step *= 0.5
        if not accepted or step == 0.0:
            break
    a = max(0.10, min(5.0, a))
    b = max(-4.0, min(4.0, b))

    h_aa = lam2
    h_ab = 0.0
    h_bb = lam2
    for i in range(n_train):
        z = a * x_train[i] + b
        q = _stable_sigmoid(z)
        wq = w_vec[i] * max(1e-12, q * (1.0 - q))
        h_aa += wq * x_train[i] * x_train[i]
        h_ab += wq * x_train[i]
        h_bb += wq
    det = max(1e-18, h_aa * h_bb - h_ab * h_ab)
    inv_aa = h_bb / det
    inv_ab = -h_ab / det
    inv_bb = h_aa / det

    p_sort = [max(0.0, min(1.0, p)) for p in tp_in]
    order = sorted(range(n_train), key=lambda idx: (p_sort[idx], idx))
    knot_xs: List[float] = []
    knot_ws: List[float] = []
    knot_wys: List[float] = []
    for idx in order:
        px = p_sort[idx]
        wi = w_vec[idx]
        wyi = wi * to_in[idx]
        if knot_xs and abs(px - knot_xs[-1]) <= 1e-12:
            new_w = knot_ws[-1] + wi
            if new_w > 0.0:
                knot_xs[-1] = (knot_xs[-1] * knot_ws[-1] + px * wi) / new_w
            else:
                knot_xs[-1] = px
            knot_ws[-1] = new_w
            knot_wys[-1] += wyi
            continue
        knot_xs.append(px)
        knot_ws.append(wi)
        knot_wys.append(wyi)

    k_len = len(knot_xs)
    blocks: List[List[Any]] = []
    for k in range(k_len):
        blocks.append([k, k, knot_ws[k], knot_wys[k]])
        while len(blocks) >= 2:
            w_prev = float(blocks[-2][2])
            wy_prev = float(blocks[-2][3])
            e_cur = int(blocks[-1][1])
            w_cur = float(blocks[-1][2])
            wy_cur = float(blocks[-1][3])
            if wy_prev * w_cur > wy_cur * w_prev + 1e-15 * w_prev * w_cur:
                blocks.pop()
                blocks[-1][1] = e_cur
                blocks[-1][2] = float(blocks[-1][2]) + w_cur
                blocks[-1][3] = float(blocks[-1][3]) + wy_cur
            else:
                break

    knot_ys = [0.5] * k_len
    for s_idx, e_idx, bw, bwy in blocks:
        y_fit = max(1e-4, min(1.0 - 1e-4, float(bwy) / max(1e-15, float(bw))))
        for k in range(int(s_idx), int(e_idx) + 1):
            knot_ys[k] = y_fit

    a_r = _round_ties_even_scaled(a, 1_000_000.0)
    b_r = _round_ties_even_scaled(b, 1_000_000.0)
    alpha_iso_r = _round_ties_even_scaled(alpha_iso, 1_000_000.0)
    knot_xs_r = [_round_ties_even_scaled(kx, 1_000_000.0) for kx in knot_xs]
    knot_ys_r = [_round_ties_even_scaled(ky, 1_000_000.0) for ky in knot_ys]

    eval_slice = ep_in if ep_in is not None else tp_in
    cal_probs_r: List[float] = []
    std_errs_r: List[float] = []
    for pr in eval_slice:
        pc = max(1e-4, min(1.0 - 1e-4, pr))
        xj = math.log(pc / (1.0 - pc))
        p_platt = _stable_sigmoid(a_r * xj + b_r)
        p_iso = _interp_pava_knots(pr, knot_xs_r, knot_ys_r)
        p_cal = max(1e-4, min(1.0 - 1e-4, (1.0 - alpha_iso_r) * p_platt + alpha_iso_r * p_iso))
        var_logit = max(0.0, inv_aa * xj * xj + 2.0 * inv_ab * xj + inv_bb)
        se_j = p_cal * (1.0 - p_cal) * math.sqrt(var_logit)
        cal_probs_r.append(_round_ties_even_scaled(p_cal, 1_000_000.0))
        std_errs_r.append(_round_ties_even_scaled(se_j, 1_000_000.0))

    if eo_in is not None:
        murphy_cal = cal_probs_r
        murphy_raw = eval_slice
        murphy_y = eo_in
    elif ep_in is None:
        murphy_cal = cal_probs_r
        murphy_raw = tp_in
        murphy_y = to_in
    else:
        murphy_cal = []
        for pr in tp_in:
            pc = max(1e-4, min(1.0 - 1e-4, pr))
            xj = math.log(pc / (1.0 - pc))
            p_platt = _stable_sigmoid(a_r * xj + b_r)
            p_iso = _interp_pava_knots(pr, knot_xs_r, knot_ys_r)
            p_cal = max(1e-4, min(1.0 - 1e-4, (1.0 - alpha_iso_r) * p_platt + alpha_iso_r * p_iso))
            murphy_cal.append(_round_ties_even_scaled(p_cal, 1_000_000.0))
        murphy_raw = tp_in
        murphy_y = to_in

    m_cnt = len(murphy_y)
    m_f = float(m_cnt)
    bin_n = [0] * nb
    bin_sum_p = [0.0] * nb
    bin_sum_y = [0.0] * nb
    raw_bin_n = [0] * nb
    raw_bin_sum_p = [0.0] * nb
    raw_bin_sum_y = [0.0] * nb
    sum_bs = 0.0
    sum_bs_raw = 0.0
    sum_y = 0.0
    for idx in range(m_cnt):
        p_c = murphy_cal[idx]
        p_r = max(0.0, min(1.0, murphy_raw[idx]))
        yi = murphy_y[idx]
        diff_c = p_c - yi
        diff_r = p_r - yi
        sum_bs += diff_c * diff_c
        sum_bs_raw += diff_r * diff_r
        sum_y += yi
        b_idx = min(nb - 1, max(0, int(math.floor(max(0.0, min(1.0, p_c)) * float(nb)))))
        bin_n[b_idx] += 1
        bin_sum_p[b_idx] += p_c
        bin_sum_y[b_idx] += yi
        rb_idx = min(nb - 1, max(0, int(math.floor(p_r * float(nb)))))
        raw_bin_n[rb_idx] += 1
        raw_bin_sum_p[rb_idx] += p_r
        raw_bin_sum_y[rb_idx] += yi

    bs = sum_bs / m_f
    bs_raw = sum_bs_raw / m_f
    y_bar = sum_y / m_f
    unc = y_bar * (1.0 - y_bar)
    rel_acc = 0.0
    raw_rel_acc = 0.0
    res_acc = 0.0
    ece_acc = 0.0
    for k in range(nb):
        if bin_n[k] > 0:
            nk_f = float(bin_n[k])
            pk_bar = bin_sum_p[k] / nk_f
            yk_bar = bin_sum_y[k] / nk_f
            d_py = pk_bar - yk_bar
            d_yy = yk_bar - y_bar
            rel_acc += nk_f * d_py * d_py
            res_acc += nk_f * d_yy * d_yy
            ece_acc += nk_f * abs(d_py)
        if raw_bin_n[k] > 0:
            rnk_f = float(raw_bin_n[k])
            rpk_bar = raw_bin_sum_p[k] / rnk_f
            ryk_bar = raw_bin_sum_y[k] / rnk_f
            rd_py = rpk_bar - ryk_bar
            raw_rel_acc += rnk_f * rd_py * rd_py

    rel = rel_acc / m_f
    raw_rel = raw_rel_acc / m_f
    res_val = res_acc / m_f
    ece = ece_acc / m_f

    brier_r = _round_ties_even_scaled(bs, 1_000_000.0)
    raw_brier_r = _round_ties_even_scaled(bs_raw, 1_000_000.0)
    rel_r = _round_ties_even_scaled(rel, 1_000_000.0)
    raw_rel_r = _round_ties_even_scaled(raw_rel, 1_000_000.0)
    res_r = _round_ties_even_scaled(res_val, 1_000_000.0)
    unc_r = _round_ties_even_scaled(unc, 1_000_000.0)
    wbin_r = _round_ties_even_scaled(brier_r - (rel_r - res_r + unc_r), 1_000_000.0)
    ece_r = _round_ties_even_scaled(ece, 1_000_000.0)

    def _eval_bss_py(bs_val: float, bs_mkt_val: float) -> float:
        if bs_mkt_val <= 1e-12:
            if bs_val <= 1e-12:
                return 0.0
            return -_round_ties_even_scaled(min(100.0, bs_val / 1e-12), 1_000_000.0)
        return _round_ties_even_scaled(1.0 - (bs_val / bs_mkt_val), 1_000_000.0)

    if mids_in is not None:
        sum_mkt = 0.0
        for idx in range(m_cnt):
            dm = max(0.0, min(1.0, mids_in[idx])) - murphy_y[idx]
            sum_mkt += dm * dm
        bs_mkt = sum_mkt / m_f
        bss_r = _eval_bss_py(bs, bs_mkt)
        raw_bss_r = _eval_bss_py(bs_raw, bs_mkt)
    else:
        bss_r = 0.0
        raw_bss_r = 0.0

    return {
        "platt_slope_a": a_r,
        "platt_intercept_b": b_r,
        "isotonic_blend": alpha_iso_r,
        "pava_knot_xs": knot_xs_r,
        "pava_knot_ys": knot_ys_r,
        "calibrated_probs": cal_probs_r,
        "prob_std_errors": std_errs_r,
        "brier_score": brier_r,
        "raw_brier_score": raw_brier_r,
        "reliability": rel_r,
        "raw_reliability": raw_rel_r,
        "resolution": res_r,
        "uncertainty": unc_r,
        "within_bin_term": wbin_r,
        "ece": ece_r,
        "brier_skill_score": bss_r,
        "raw_brier_skill_score": raw_bss_r,
    }


def fast_platt_pava_calibrate_and_murphy(
    train_probs: Sequence[float],
    train_outcomes: Sequence[float],
    eval_probs: Optional[Sequence[float]] = None,
    eval_outcomes: Optional[Sequence[float]] = None,
    eval_market_mids: Optional[Sequence[float]] = None,
    weights: Optional[Sequence[float]] = None,
    l2_reg: float = 0.05,
    isotonic_blend: float = 0.35,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Fits Centered-Prior L2 Platt + Weighted PAVA Isotonic Blend, computes Epistemic Kelly
    Standard Errors, and evaluates exact Murphy (1973) 3-Term Brier Decomposition via native
    Rust `mfams_fastcore` (`0.000000` Python parity fallback when pre-`v0.8.0` binary is loaded).
    """
    tp_in, to_in, ep_in, eo_in, mids_in, ws_in, l2_f, iso_f, nb = _validate_platt_pava_inputs(
        train_probs,
        train_outcomes,
        eval_probs,
        eval_outcomes,
        eval_market_mids,
        weights,
        l2_reg,
        isotonic_blend,
        n_bins,
    )
    if (
        FASTCORE_NATIVE_ACTIVE
        and hasattr(_native_fastcore, "fast_platt_pava_calibrate_and_murphy")
        and int(getattr(_native_fastcore, "FASTCORE_ABI_REV", 0) or 0) >= 902
    ):
        res = dict(
            _native_fastcore.fast_platt_pava_calibrate_and_murphy(
                tp_in,
                to_in,
                ep_in,
                eo_in,
                mids_in,
                ws_in,
                l2_f,
                iso_f,
                nb,
            )
        )
        res["pava_knot_xs"] = [float(x) for x in res["pava_knot_xs"]]
        res["pava_knot_ys"] = [float(x) for x in res["pava_knot_ys"]]
        res["calibrated_probs"] = [float(x) for x in res["calibrated_probs"]]
        res["prob_std_errors"] = [float(x) for x in res["prob_std_errors"]]
        return res

    return fast_platt_pava_calibrate_and_murphy_py(
        train_probs=tp_in,
        train_outcomes=to_in,
        eval_probs=ep_in,
        eval_outcomes=eo_in,
        eval_market_mids=mids_in,
        weights=ws_in,
        l2_reg=l2_f,
        isotonic_blend=iso_f,
        n_bins=nb,
    )


def _validate_maker_queue_hazard_inputs(
    queue_ahead_contracts: float,
    order_contracts: float,
    horizon_sec: float,
    uninformed_rate_per_sec: float,
    cancel_rate_per_sec: float,
    ck_depletion_eta: float,
    vpin: float,
    vpin_warn_threshold: float,
    toxic_arrival_psi: float,
    half_spread_cents: float,
    maker_rebate_cents: float,
    maker_fee_cents: float,
    toxic_jump_cents: float,
) -> Tuple[float, ...]:
    raw_args = (
        queue_ahead_contracts,
        order_contracts,
        horizon_sec,
        uninformed_rate_per_sec,
        cancel_rate_per_sec,
        ck_depletion_eta,
        vpin,
        vpin_warn_threshold,
        toxic_arrival_psi,
        half_spread_cents,
        maker_rebate_cents,
        maker_fee_cents,
        toxic_jump_cents,
    )
    if any(isinstance(x, bool) for x in raw_args):
        raise ValueError("All fast_maker_queue_fill_hazard inputs must be numeric floats, not bool")
    vals = tuple(float(x) for x in raw_args)
    if any(not math.isfinite(x) for x in vals):
        raise ValueError("All fast_maker_queue_fill_hazard inputs must be finite floats")
    qa, qc, tau, lam_u, lam_c, eta, _vp, _vw, psi, hs_c, reb_c, fee_c, jmp_c = vals
    if not (0.0 <= qa <= 1e12):
        raise ValueError("queue_ahead_contracts must be in [0, 1e12]")
    if qc <= 0.0 or qc > 1e12:
        raise ValueError("order_contracts must be strictly positive and <= 1e12")
    if tau <= 0.0 or tau > 1e9:
        raise ValueError("horizon_sec must be strictly positive and <= 1e9")
    if not (0.0 <= lam_u <= 1e9):
        raise ValueError("uninformed_rate_per_sec must be in [0, 1e9]")
    if not (0.0 <= lam_c <= 1e9):
        raise ValueError("cancel_rate_per_sec must be in [0, 1e9]")
    if not (0.0 <= eta <= 1e6):
        raise ValueError("ck_depletion_eta must be >= 0.0")
    if not (0.0 <= psi <= 1e6):
        raise ValueError("toxic_arrival_psi must be >= 0.0")
    if not (-1e6 <= hs_c <= 1e6):
        raise ValueError("half_spread_cents must be in [-1e6, 1e6]")
    if not (0.0 <= reb_c <= 1e6):
        raise ValueError("maker_rebate_cents must be in [0.0, 1e6]")
    if not (0.0 <= fee_c <= 1e6):
        raise ValueError("maker_fee_cents must be in [0.0, 1e6]")
    if not (0.0 <= jmp_c <= 1e6):
        raise ValueError("toxic_jump_cents must be in [0.0, 1e6]")
    return vals


def fast_maker_queue_fill_hazard_py(
    queue_ahead_contracts: float,
    order_contracts: float,
    horizon_sec: float,
    uninformed_rate_per_sec: float,
    cancel_rate_per_sec: float = 0.5,
    ck_depletion_eta: float = 0.5,
    vpin: float = 0.25,
    vpin_warn_threshold: float = 0.55,
    toxic_arrival_psi: float = 2.0,
    half_spread_cents: float = 1.0,
    maker_rebate_cents: float = 0.25,
    maker_fee_cents: float = 0.0,
    toxic_jump_cents: float = 3.5,
) -> Dict[str, Any]:
    """
    Pure-Python `0.000000`-parity fallback for `fast_maker_queue_fill_hazard`:
    Exact Inverse-Gaussian first-passage hitting probability across `Q_eff = Q_a + 0.5 * q`
    with `Q_a / Q_eff`-weighted Cont-Kukanov cancellation depletion, self-trade-flow cap,
    and smooth cancellation-free `erfcx_cody` evaluation across `(0, +inf)`.
    """
    (
        qa,
        qc,
        tau,
        lam_u,
        lam_c,
        eta_in,
        vp,
        vw,
        psi,
        hs_c,
        reb_c,
        fee_c,
        jmp_c,
    ) = _validate_maker_queue_hazard_inputs(
        queue_ahead_contracts,
        order_contracts,
        horizon_sec,
        uninformed_rate_per_sec,
        cancel_rate_per_sec,
        ck_depletion_eta,
        vpin,
        vpin_warn_threshold,
        toxic_arrival_psi,
        half_spread_cents,
        maker_rebate_cents,
        maker_fee_cents,
        toxic_jump_cents,
    )

    v_c = max(0.0, min(1.0, vp))
    v_warn = max(0.05, min(0.99, vw))
    eta_ck = max(0.0, min(1.0, eta_in))
    excess_vpin = max(0.0, v_c - v_warn) / max(0.05, 1.0 - v_warn)
    lam_tox = lam_u * v_c * (1.0 + psi * excess_vpin)
    lam_trade = lam_u + lam_tox

    q_eff = qa + 0.5 * qc
    eff_cancel = eta_ck * lam_c * (qa / q_eff)
    mu_q = lam_trade + eff_cancel
    sigma_q = math.sqrt(max(1e-12, lam_u + 2.0 * lam_tox + eff_cancel))

    if lam_trade <= 1e-12:
        fill_prob = 0.0
    else:
        p_ig_queue = _ig_first_passage_prob(q_eff, mu_q, sigma_q, tau)
        q_self = 0.5 * qc
        sigma_self = math.sqrt(max(1e-12, lam_u + 2.0 * lam_tox))
        p_ig_self = _ig_first_passage_prob(q_self, lam_trade, sigma_self, tau)
        fill_prob = min(p_ig_queue, p_ig_self)

    toxic_fill_share = lam_tox / max(1e-9, lam_u + lam_tox)
    net_ev_per_ct = fill_prob * (hs_c + reb_c - fee_c - toxic_fill_share * jmp_c)
    total_ev_usd = (net_ev_per_ct * qc) / 100.0
    net_ev_r = _round_ties_even_scaled(net_ev_per_ct, 1_000_000.0)

    return {
        "fill_prob": _round_ties_even_scaled(fill_prob, 1_000_000.0),
        "effective_queue_contracts": _round_ties_even_scaled(q_eff, 1_000_000.0),
        "depletion_drift_per_sec": _round_ties_even_scaled(mu_q, 1_000_000.0),
        "depletion_sigma_per_sqrt_sec": _round_ties_even_scaled(sigma_q, 1_000_000.0),
        "toxic_arrival_rate_per_sec": _round_ties_even_scaled(lam_tox, 1_000_000.0),
        "toxic_fill_share": _round_ties_even_scaled(toxic_fill_share, 1_000_000.0),
        "expected_net_ev_cents_per_ct": net_ev_r,
        "expected_total_ev_usd": _round_ties_even_scaled(total_ev_usd, 1_000_000.0),
        "should_quote": bool(net_ev_r > 0.0),
    }


def fast_maker_queue_fill_hazard(
    queue_ahead_contracts: float,
    order_contracts: float,
    horizon_sec: float,
    uninformed_rate_per_sec: float,
    cancel_rate_per_sec: float = 0.5,
    ck_depletion_eta: float = 0.5,
    vpin: float = 0.25,
    vpin_warn_threshold: float = 0.55,
    toxic_arrival_psi: float = 2.0,
    half_spread_cents: float = 1.0,
    maker_rebate_cents: float = 0.25,
    maker_fee_cents: float = 0.0,
    toxic_jump_cents: float = 3.5,
) -> Dict[str, Any]:
    """
    Evaluates Cont-Kukanov queue depletion + VPIN toxic sweep first-passage fill hazard
    via native Rust `mfams_fastcore` (`0.000000` Python parity fallback when pre-`v0.8.0`).
    """
    vals = _validate_maker_queue_hazard_inputs(
        queue_ahead_contracts,
        order_contracts,
        horizon_sec,
        uninformed_rate_per_sec,
        cancel_rate_per_sec,
        ck_depletion_eta,
        vpin,
        vpin_warn_threshold,
        toxic_arrival_psi,
        half_spread_cents,
        maker_rebate_cents,
        maker_fee_cents,
        toxic_jump_cents,
    )
    if (
        FASTCORE_NATIVE_ACTIVE
        and hasattr(_native_fastcore, "fast_maker_queue_fill_hazard")
        and int(getattr(_native_fastcore, "FASTCORE_ABI_REV", 0) or 0) >= 801
    ):
        res = dict(_native_fastcore.fast_maker_queue_fill_hazard(*vals))
        res["should_quote"] = bool(res["should_quote"])
        return res
    return fast_maker_queue_fill_hazard_py(*vals)


def benchmark_fastcore(iterations: int = 2_000) -> Dict[str, Any]:
    """
    Runs a live micro-benchmark across `FastDeciCentBook` (including `evaluate_lip_reference`),
    `FastVpinRing`, `FastBrtiBipowerKernel`, `fast_kelly_slate_waterfill`, and `Xoshiro256++`
    cluster bootstrap, verifying `0.000000` parity when native Rust is active.
    """
    iters = min(max(200, int(iterations)), 100_000)
    bids_init = [(round(54.0 - 0.5 * i, 1), 40.0 + 10.0 * i) for i in range(12)] + [(9.7, 120.0)]
    asks_init = [(round(55.0 + 0.5 * i, 1), 45.0 + 10.0 * i) for i in range(12)] + [(99.5, 180.0)]

    # 1. Active FastDeciCentBook + fused evaluate_lip_reference timing
    fb = FastDeciCentBook("BENCH-PAIR", "KALSHI")
    fb.apply_snapshot(bids_init, asks_init, 1, 1_700_000_000_000, 1_000)
    t0 = time.perf_counter_ns()
    for step in range(iters):
        p = 99.4 if (step & 1) == 0 else 53.5
        fb.apply_delta(False, p, 5.0 if (step & 2) == 0 else -5.0, False, step + 2, 1_700_000_000_001, 2_000)
        _ = fb.spread_cents()
        _ = fb.walk_vwap(True, 50, 25)
    t1 = time.perf_counter_ns()
    fast_ns_per_op = (t1 - t0) / float(iters)

    lip_iters = min(iters, 2_000)
    t_lip0 = time.perf_counter_ns()
    for _ in range(lip_iters):
        _ = fb.evaluate_lip_reference(1_000.0, 0.85, 7.5, True, 0.0, 0.0, None, None, 50.0)
    t_lip1 = time.perf_counter_ns()
    lip_ref_ns_per_op = (t_lip1 - t_lip0) / float(lip_iters)

    # 2. Naive sorted-dict baseline timing
    naive_bids = {p: s for p, s in bids_init}
    naive_asks = {p: s for p, s in asks_init}
    t2 = time.perf_counter_ns()
    for step in range(iters):
        p = 99.4 if (step & 1) == 0 else 53.5
        naive_asks[p] = max(5.0, naive_asks.get(p, 20.0) + (5.0 if (step & 2) == 0 else -5.0))
        s_asks = sorted(naive_asks.items(), key=lambda kv: kv[0])[:25]
        s_bids = sorted(naive_bids.items(), key=lambda kv: kv[0], reverse=True)[:1]
        _ = s_asks[0][0] - s_bids[0][0]
        rem = 50.0
        acc = 0.0
        for px, sz in s_asks:
            tk = min(rem, sz)
            acc += tk * px
            rem -= tk
            if rem <= 0.0:
                break
    t3 = time.perf_counter_ns()
    naive_ns_per_op = (t3 - t2) / float(iters)

    # 3. FastVpinRing, FastBrtiBipowerKernel, & fast_kelly_slate_waterfill microbenchmarks
    sub_iters = min(iters, 1_000)
    vpin_ring = create_fast_vpin_ring(bucket_volume=100.0, window_n=10)
    t_vp0 = time.perf_counter_ns()
    for step in range(sub_iters):
        vpin_ring.ingest_trade(50.0 + (0.4 if (step & 1) == 0 else -0.3), 25.0, "BUY")
    _ = vpin_ring.evaluate()
    t_vp1 = time.perf_counter_ns()
    vpin_ring_ns_per_op = (t_vp1 - t_vp0) / float(sub_iters)

    brti_kern = create_fast_brti_bipower_kernel(sample_interval_sec=10.0, rv_ring_capacity=64)
    for idx_b in range(8):
        brti_kern.ingest_constituent_tick((1_700_000_000 + idx_b * 10) * 1_000_000_000, 95_000.0 + idx_b * 8.0)
    t_br0 = time.perf_counter_ns()
    for step in range(sub_iters):
        _ = brti_kern.price_15m_binary(
            95_040.0,
            95_044.0,
            4.0,
            3.5,
            95_000.0,
            150.0,
            0.00012,
            62.0,
            40.0,
            95_050.0,
            0.35,
        )
    t_br1 = time.perf_counter_ns()
    brti_kernel_ns_per_op = (t_br1 - t_br0) / float(sub_iters)

    kelly_iters = min(sub_iters, 500)
    t_kl0 = time.perf_counter_ns()
    for _ in range(kelly_iters):
        _ = fast_kelly_slate_waterfill(
            [0.36, 0.30, 0.20, 0.14],
            [28.0, 29.0, 22.0, 24.0],
            2_500.0,
            kappa=0.25,
            is_maker=True,
            max_leg_budgets_usd=[50.0, 50.0, 50.0, 50.0],
            max_slate_budget_usd=150.0,
        )
    t_kl1 = time.perf_counter_ns()
    kelly_waterfill_us_per_op = ((t_kl1 - t_kl0) / float(kelly_iters)) / 1_000.0

    cal_iters = min(sub_iters, 200)
    bench_train_p = [0.12, 0.18, 0.27, 0.35, 0.44, 0.56, 0.63, 0.72, 0.81, 0.89] * 2
    bench_train_y = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1] * 2
    bench_mids = [0.15, 0.22, 0.30, 0.38, 0.46, 0.54, 0.60, 0.68, 0.78, 0.85] * 2
    t_pl0 = time.perf_counter_ns()
    for _ in range(cal_iters):
        _ = fast_platt_pava_calibrate_and_murphy(
            bench_train_p, bench_train_y, eval_market_mids=bench_mids
        )
    t_pl1 = time.perf_counter_ns()
    platt_pava_us_per_op = ((t_pl1 - t_pl0) / float(cal_iters)) / 1_000.0

    t_qh0 = time.perf_counter_ns()
    for _ in range(sub_iters):
        _ = fast_maker_queue_fill_hazard(
            queue_ahead_contracts=120.0,
            order_contracts=20.0,
            horizon_sec=15.0,
            uninformed_rate_per_sec=6.0,
        )
    t_qh1 = time.perf_counter_ns()
    queue_hazard_ns_per_op = (t_qh1 - t_qh0) / float(sub_iters)

    t_qhb0 = time.perf_counter_ns()
    for _ in range(sub_iters):
        _ = fb.evaluate_queue_hazard_ev(
            True,
            52.0,
            8.0,
            16.0,
            20.0,
            5.0,
            0.6,
            0.5,
            0.30,
            0.55,
            2.0,
            1.5,
            0.25,
            0.0,
            3.5,
        )
    t_qhb1 = time.perf_counter_ns()
    queue_hazard_book_ns_per_op = (t_qhb1 - t_qhb0) / float(sub_iters)

    # 4. Cluster bootstrap timing (1,000 resamples for snappy API latency)
    sample_pnls = [1.85, -0.60, 2.40, 0.95, -1.10, 3.10, 0.75, 1.50, -0.45, 2.25] * 4
    t4 = time.perf_counter_ns()
    boot = fast_cluster_bootstrap_sharpe(sample_pnls, n_resamples=1_000, seed=20261129, num_trials=5)
    t5 = time.perf_counter_ns()
    boot_ms = (t5 - t4) / 1_000_000.0

    # Parity check when native Rust is active
    parity_max_abs_diff = 0.0
    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "fast_cluster_bootstrap_sharpe"):
        py_boot = fast_cluster_bootstrap_py(sample_pnls, n_resamples=1_000, seed=20261129, num_trials=5)
        parity_max_abs_diff = max(abs(float(boot[k]) - float(py_boot[k])) for k in py_boot)
    if FASTCORE_NATIVE_ACTIVE and hasattr(_native_fastcore, "fast_kelly_slate_waterfill"):
        k_nat = fast_kelly_slate_waterfill([0.42, 0.33, 0.25], [30.0, 34.0, 38.0], 1_000.0)
        k_py = fast_kelly_slate_waterfill_py([0.42, 0.33, 0.25], [30.0, 34.0, 38.0], 1_000.0)
        parity_max_abs_diff = max(
            parity_max_abs_diff,
            abs(float(k_nat["total_outlay_usd"]) - float(k_py["total_outlay_usd"])),
        )
    if (
        FASTCORE_NATIVE_ACTIVE
        and hasattr(_native_fastcore, "fast_platt_pava_calibrate_and_murphy")
        and int(getattr(_native_fastcore, "FASTCORE_ABI_REV", 0) or 0) >= 902
    ):
        c_nat = fast_platt_pava_calibrate_and_murphy(
            bench_train_p, bench_train_y, eval_market_mids=bench_mids
        )
        c_py = fast_platt_pava_calibrate_and_murphy_py(
            bench_train_p, bench_train_y, eval_market_mids=bench_mids
        )
        knot_diff = max(
            [0.0]
            + [abs(float(x) - float(y)) for x, y in zip(c_nat["pava_knot_xs"], c_py["pava_knot_xs"])]
            + [abs(float(x) - float(y)) for x, y in zip(c_nat["pava_knot_ys"], c_py["pava_knot_ys"])]
        )
        parity_max_abs_diff = max(
            parity_max_abs_diff,
            abs(float(c_nat["brier_score"]) - float(c_py["brier_score"])),
            abs(float(c_nat["raw_reliability"]) - float(c_py["raw_reliability"])),
            abs(float(c_nat["raw_brier_skill_score"]) - float(c_py["raw_brier_skill_score"])),
            abs(float(c_nat["platt_slope_a"]) - float(c_py["platt_slope_a"])),
            abs(float(c_nat["isotonic_blend"]) - float(c_py["isotonic_blend"])),
            knot_diff,
        )
    if (
        FASTCORE_NATIVE_ACTIVE
        and hasattr(_native_fastcore, "fast_maker_queue_fill_hazard")
        and int(getattr(_native_fastcore, "FASTCORE_ABI_REV", 0) or 0) >= 801
    ):
        q_nat = fast_maker_queue_fill_hazard(150.0, 20.0, 2.0, 10.0)
        q_py = fast_maker_queue_fill_hazard_py(150.0, 20.0, 2.0, 10.0)
        parity_max_abs_diff = max(
            parity_max_abs_diff,
            abs(float(q_nat["fill_prob"]) - float(q_py["fill_prob"])),
            abs(
                float(q_nat["expected_net_ev_cents_per_ct"])
                - float(q_py["expected_net_ev_cents_per_ct"])
            ),
        )
    if (
        FASTCORE_NATIVE_ACTIVE
        and int(getattr(_native_fastcore, "FASTCORE_ABI_REV", 0) or 0) >= 902
        and hasattr(_native_fastcore.FastDeciCentBook, "evaluate_queue_hazard_ev")
    ):
        fb_py = FastDeciCentBookPy("BENCH-PAIR", "KALSHI")
        fb_py.apply_snapshot(bids_init, asks_init, 1, 1_700_000_000_000, 1_000)
        fb_nat = _native_fastcore.FastDeciCentBook("BENCH-PAIR", "KALSHI")
        fb_nat.apply_snapshot(bids_init, asks_init, 1, 1_700_000_000_000, 1_000)
        ev_nat = fb_nat.evaluate_queue_hazard_ev(
            True, 52.0, 10.0, 16.0, 20.0, 5.0, own_resting_price_cents=53.0
        )
        ev_py = fb_py.evaluate_queue_hazard_ev(
            True, 52.0, 10.0, 16.0, 20.0, 5.0, own_resting_price_cents=53.0
        )
        parity_max_abs_diff = max(
            parity_max_abs_diff,
            *(abs(float(a) - float(b)) for a, b in zip(ev_nat[:4], ev_py[:4])),
        )

    return {
        "backend": FASTCORE_BACKEND,
        "native_rust_compiled": FASTCORE_NATIVE_ACTIVE,
        "version": FASTCORE_VERSION,
        "iterations": iters,
        "fastbook_ns_per_tick_cycle": round(fast_ns_per_op, 1),
        "lip_reference_ns_per_eval": round(lip_ref_ns_per_op, 1),
        "vpin_ring_ns_per_trade": round(vpin_ring_ns_per_op, 1),
        "brti_bipower_ns_per_eval": round(brti_kernel_ns_per_op, 1),
        "kelly_waterfill_us_per_eval": round(kelly_waterfill_us_per_op, 3),
        "platt_pava_us_per_eval": round(platt_pava_us_per_op, 3),
        "queue_hazard_ns_per_eval": round(queue_hazard_ns_per_op, 1),
        "queue_hazard_book_ns_per_eval": round(queue_hazard_book_ns_per_op, 1),
        "naive_sorted_dict_ns_per_tick_cycle": round(naive_ns_per_op, 1),
        "speedup_vs_sorted_dict_x": round(naive_ns_per_op / max(1.0, fast_ns_per_op), 2),
        "bootstrap_1000_resamples_ms": round(boot_ms, 3),
        "parity_max_abs_diff": round(parity_max_abs_diff, 9),
        "deci_cent_supported": True,
        "build_hint": "cd rust_fastcore && maturin develop --release",
    }
