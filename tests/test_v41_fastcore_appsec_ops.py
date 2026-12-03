# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // V4.1 FASTCORE V0.6.0, APPSEC & OPS SUITE  ·░▒▓ ║
# ║ ──── FFI Hardening · Symlink/SSRF · LipRef · FastVpinRing · FastArb ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Adversarial Security, Cloud Ops & `0.000000` Microstructure Parity Suite (`v4.1` / `mfams_fastcore v0.6.0`):
  1. Workstream A (`AppSec` + `Ops/Docker`):
     - FFI input hardening (`NaN`/`Inf`/negative/bounds) across `fast_vpin_bvc_eval`,
       `fast_student_t_copula_parlay`, `fast_project_coherent_slate_probs`, and `benchmark_fastcore`.
     - Symlink & path-traversal rejection in `ParquetTickRecorder` and `ParquetReplayReader`.
     - Safe WebSocket integer parsing (`_safe_ws_int`) mapping corrupt `seq` -> `-1` (clean
       per-market quarantine) and corrupt `clock` -> `None`.
     - Hardened ad-hoc HTTPS/SSRF/4-MiB-streaming client in `LiveOraclePoller`.
     - `LedgerStore` `limit` bounds (`bool` rejection, `<= 0` empty fast-return, `100,000` cap)
       and `redact_secrets` in `security_guard.py`.
     - Docker `allowed_hosts_set()` (`mfams-edge-finder`, `mfams-trader`), `docker-compose.yml`
       `mfams-shared-net`, and `/api/healthz` `HTTP 503` zombie daemon task detection.
  2. Workstream B (`FastDeciCentBook.evaluate_lip_reference`):
     - `0.000000` parity against reference Python across empty, 1-sided, `279`-tick `tapered_deci_cent`,
       and ex-self deduction books.
  3. Workstream C (`FastVpinRing` + `VpinToxicityEngine`):
     - `0.000000` parity across warmup (`1..9` buckets), multi-bucket sweeps, all 3 modes, and
       `2,600`-bucket circular ring wrap-around (`> 2,048` `last_closed_price` continuity).
  4. Workstream D (`CrossVenueBookPair.evaluate_arb`):
     - `O(1)` BBO non-crossing fast-exit (`0` VWAP walks), Route B pruning, exact parity with
       `best_arbitrage_quote` whenever `net_edge_cents >= min_net_cents`, and `StaticGapNullStrategy`
       negative-spread telemetry preservation.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import socket
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unittest
from unittest.mock import patch
import urllib.request

from fastapi.testclient import TestClient
import httpx

import edge_finder
from edge_finder.alpha_models import std_norm_cdf
from edge_finder.bus import UnifiedEventBus
from edge_finder.cloud_daemon import (
    CloudDaemonConfig,
    CloudDaemonMode,
    CloudTraderDaemon,
)
from edge_finder.fastcore_bridge import (
    FASTCORE_VERSION,
    FastDeciCentBook,
    FastDeciCentBookPy,
    FastVpinRingPy,
    _round_half_away,
    benchmark_fastcore,
    clamp_kalshi_tick_grid,
    create_fast_vpin_ring,
    fast_cluster_bootstrap_sharpe,
    fast_project_coherent_slate_probs,
    fast_student_t_copula_parlay,
    fast_vpin_bvc_eval,
)
from edge_finder.lip_rebate_maker import (
    LipBookEvaluation,
    LipOptimalPlacementEngine,
    LipProgramParams,
)
from edge_finder.live_ingestor import _safe_ws_int, parse_kalshi_ws_frame
from edge_finder.live_oracles import LiveOraclePoller
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.microstructure_toxicity import (
    VpinBucket,
    VpinToxicityEngine,
)
from edge_finder.models import (
    BookSide,
    ExecMode,
    FeeEngine,
    L2DeltaEvent,
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderSide,
    PaperTradeRecord,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import (
    CrossVenueBookPair,
    L2OrderBook,
    SingleMarketState,
)
from edge_finder.risk_guardian import RiskGuardian
from edge_finder.security_guard import (
    allowed_hosts_set,
    open_hardened_https,
    run_security_posture_audit,
    validate_outbound_https_url,
)
from edge_finder.server import create_cockpit_app
from edge_finder.storage import (
    LedgerStore,
    ParquetReplayReader,
    ParquetTickRecorder,
    PortfolioLedger,
    SymlinkEscapeError,
    _assert_no_symlink_escape,
)
from edge_finder.strategies import LeadLagImpulseStrategy, StaticGapNullStrategy


REPO_ROOT = Path(__file__).resolve().parent.parent


def _reference_python_lip_eval(
    book: L2OrderBook,
    params: LipProgramParams,
    *,
    tick_deci_cent: bool = False,
    own_resting_yes_bid_sz: float = 0.0,
    own_resting_yes_ask_sz: float = 0.0,
    own_yes_bid_cents: Optional[float] = None,
    own_yes_ask_cents: Optional[float] = None,
    our_clip_contracts: int = 50,
) -> LipBookEvaluation:
    """Reference pure-Python multi-pass LIP evaluator over all resting book levels."""
    thresh = _round_half_away(0.20 * params.target_size_contracts * 10_000.0) / 10_000.0
    bids_desc = book.top_yes_bids(depth=10_000)
    asks_asc = book.top_yes_asks(depth=10_000)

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
            max(ref_bid + step, mid_anchor + step), tick_deci_cent=tick_deci_cent
        )

    ref_no_bid = _round_half_away((100.0 - ref_ask) * 100.0) / 100.0

    own_bid_rem = max(0.0, float(own_resting_yes_bid_sz))
    own_ask_rem = max(0.0, float(own_resting_yes_ask_sz))
    bid_existing_score = 0.0
    capped_bid_rem = params.target_size_contracts
    for p_c, sz in bids_desc:
        if capped_bid_rem <= 0.0:
            break
        ex_sz = sz
        if own_bid_rem > 0.0 and own_yes_bid_cents is not None and abs(p_c - own_yes_bid_cents) <= 0.005:
            deduct = min(ex_sz, own_bid_rem)
            ex_sz -= deduct
            own_bid_rem -= deduct
        if ex_sz <= 0.0:
            continue
        eligible_sz = min(ex_sz, capped_bid_rem)
        dist = max(0.0, ref_bid - p_c)
        bid_existing_score += eligible_sz * (params.discount_factor ** dist)
        capped_bid_rem -= eligible_sz
    if own_bid_rem > 0.0 and own_yes_bid_cents is None:
        bid_existing_score = max(0.0, bid_existing_score - min(own_bid_rem, params.target_size_contracts))

    ask_existing_score = 0.0
    capped_ask_rem = params.target_size_contracts
    for p_c, sz in asks_asc:
        if capped_ask_rem <= 0.0:
            break
        ex_sz = sz
        if own_ask_rem > 0.0 and own_yes_ask_cents is not None and abs(p_c - own_yes_ask_cents) <= 0.005:
            deduct = min(ex_sz, own_ask_rem)
            ex_sz -= deduct
            own_ask_rem -= deduct
        if ex_sz <= 0.0:
            continue
        eligible_sz = min(ex_sz, capped_ask_rem)
        dist = max(0.0, p_c - ref_ask)
        ask_existing_score += eligible_sz * (params.discount_factor ** dist)
        capped_ask_rem -= eligible_sz
    if own_ask_rem > 0.0 and own_yes_ask_cents is None:
        ask_existing_score = max(0.0, ask_existing_score - min(own_ask_rem, params.target_size_contracts))

    existing_score = max(0.0, bid_existing_score + ask_existing_score)
    clip_eff = min(float(max(1, our_clip_contracts)), params.target_size_contracts)
    our_two_sided_score = 2.0 * clip_eff
    denom = existing_score + our_two_sided_score
    share = (our_two_sided_score / denom) if denom > 0.0 else 0.0
    hourly_usd = (params.daily_pool_usd / 24.0) * share

    return LipBookEvaluation(
        pair_id=book.pair_id,
        target_size_contracts=params.target_size_contracts,
        ref_depth_threshold_contracts=params.ref_depth_threshold_contracts,
        best_yes_bid_cents=best_bid,
        best_yes_ask_cents=best_ask,
        ref_yes_bid_cents=round(ref_bid, 2),
        ref_yes_ask_cents=round(ref_ask, 2),
        ref_no_bid_cents=ref_no_bid,
        queue_shield_contracts_yes_bid=round(shield_bid, 2),
        queue_shield_contracts_no_bid=round(shield_ask, 2),
        total_visible_yes_bid_depth=round(total_bid_depth, 2),
        total_visible_no_bid_depth=round(total_ask_depth, 2),
        bid_depth_shortfall=bid_shortfall,
        ask_depth_shortfall=ask_shortfall,
        est_lip_credit_per_hour_usd=round(hourly_usd, 4),
        est_lip_share_pct=round(share * 100.0, 4),
    )


class _UnboundedReferenceVpin:
    """Unbounded pure-Python reference VPIN oracle verifying `0.000000` parity across >2,500 buckets."""

    def __init__(
        self,
        bucket_volume: float = 100.0,
        window_n: int = 10,
        mode: str = "bvc",
        aggressor_weight: float = 0.50,
        cdf_history_size: int = 200,
        min_cdf_history: Optional[int] = None,
        sigma_floor: float = 1e-4,
    ) -> None:
        self.bucket_volume = float(bucket_volume)
        self.window_n = int(window_n)
        self.mode = mode
        self.aggressor_weight = float(aggressor_weight)
        self.cdf_history_size = int(cdf_history_size)
        self.min_cdf_history = int(min_cdf_history) if min_cdf_history is not None else max(10, self.window_n)
        self.sigma_floor = float(sigma_floor)
        self.raw_buckets: List[Tuple[int, float, float, float, float, float, float, float]] = []
        self.cls_buckets: List[VpinBucket] = []
        self.vpin_history: List[float] = []
        self.cur_vol = 0.0
        self.cur_open: Optional[float] = None
        self.cur_close: Optional[float] = None
        self.cur_buy = 0.0
        self.cur_sell = 0.0
        self.cur_known = 0.0

    def _recompute(self) -> Tuple[float, float]:
        if not self.raw_buckets:
            return 0.0, self.sigma_floor
        m_sigma = min(len(self.raw_buckets), max(self.window_n, 2))
        dps = [rb[4] for rb in self.raw_buckets[-m_sigma:]]
        if len(dps) >= 2:
            mean_dp = sum(dps) / float(len(dps))
            var_dp = sum((d - mean_dp) ** 2 for d in dps) / float(len(dps) - 1)
            sigma_dp = max(self.sigma_floor, math.sqrt(max(0.0, var_dp)))
        else:
            sigma_dp = max(self.sigma_floor, abs(dps[0]))

        win_count = min(len(self.raw_buckets), self.window_n)
        start = len(self.raw_buckets) - win_count
        window_cls: List[VpinBucket] = []
        for rb in self.raw_buckets[start:]:
            idx, vol, p_o, p_c, dp, d_b, _d_s, d_k = rb
            z = max(-12.0, min(12.0, dp / sigma_dp))
            phi = std_norm_cdf(z)
            v_bvc = vol * phi
            if self.mode == "bvc":
                v_buy = v_bvc
            else:
                unk = max(0.0, vol - d_k)
                v_dir = d_b + unk * phi
                v_buy = v_dir if self.mode == "direct_aggressor" else (
                    self.aggressor_weight * v_dir + (1.0 - self.aggressor_weight) * v_bvc
                )
            v_buy = max(0.0, min(vol, v_buy))
            v_sell = max(0.0, vol - v_buy)
            imb = abs(v_buy - v_sell)
            window_cls.append(
                VpinBucket(
                    bucket_index=idx,
                    volume=round(vol, 6),
                    buy_volume=round(v_buy, 6),
                    sell_volume=round(v_sell, 6),
                    imbalance=round(imb, 6),
                    price_open=p_o,
                    price_close=p_c,
                )
            )
        self.cls_buckets[start:] = window_cls
        vpin = max(0.0, min(1.0, sum(b.imbalance for b in window_cls) / (float(win_count) * self.bucket_volume)))
        return vpin, sigma_dp

    def ingest(self, price: float, volume: float, side: Optional[str] = None) -> None:
        rem = float(volume)
        px = float(price)
        close_eps = 1e-9 * self.bucket_volume
        rem_eps = 1e-12 * min(1.0, self.bucket_volume)
        while rem > rem_eps:
            if self.cur_open is None:
                self.cur_open = px
            self.cur_close = px
            take = min(rem, max(0.0, self.bucket_volume - self.cur_vol))
            self.cur_vol += take
            rem -= take
            if side == "BUY":
                self.cur_buy += take
                self.cur_known += take
            elif side == "SELL":
                self.cur_sell += take
                self.cur_known += take
            if self.cur_vol >= self.bucket_volume - close_eps:
                seq = len(self.raw_buckets)
                dp = (self.cur_close - self.cur_open) if seq == 0 else (self.cur_close - self.raw_buckets[-1][3])
                self.raw_buckets.append(
                    (seq, self.bucket_volume, self.cur_open, self.cur_close, dp, self.cur_buy, self.cur_sell, self.cur_known)
                )
                self.cls_buckets.append(
                    VpinBucket(seq, self.bucket_volume, 0.5 * self.bucket_volume, 0.5 * self.bucket_volume, 0.0, self.cur_open, self.cur_close)
                )
                self.cur_vol = 0.0
                self.cur_open = None
                self.cur_close = None
                self.cur_buy = 0.0
                self.cur_sell = 0.0
                self.cur_known = 0.0
                vpin_val, _ = self._recompute()
                self.vpin_history.append(vpin_val)
                if len(self.vpin_history) > self.cdf_history_size:
                    del self.vpin_history[0]

    def evaluate(self) -> Tuple[float, float, float, int]:
        vpin, sigma_dp = self._recompute()
        hist = list(self.vpin_history)
        if not hist:
            cdf = 0.0
        else:
            if len(hist) < self.min_cdf_history:
                pad_n = self.min_cdf_history - len(hist)
                priors = [0.40] if pad_n == 1 else [0.15 + (0.50 * i / float(pad_n - 1)) for i in range(pad_n)]
                hist = hist + priors
            leq = sum(1 for h in hist if h <= vpin + 1e-12)
            cdf = max(0.0, min(1.0, leq / float(len(hist))))
        return round(vpin, 6), round(cdf, 6), round(sigma_dp, 6), len(self.raw_buckets)


class TestWorkstreamAFfiAndAppSecHardening(unittest.TestCase):
    """Tests FFI bounds/NaN rejection, Parquet symlink shields, WS int safety, Oracle SSRF, & SQL limits."""

    def test_ffi_input_hardening_nan_inf_negative_and_length_caps(self) -> None:
        self.assertTrue(FASTCORE_VERSION.startswith(("0.6.0", "0.7.0", "0.8.0", "0.9.0")))
        self.assertEqual(len(edge_finder.__all__), 227)

        # 1. fast_vpin_bvc_eval hardening
        for bad_kwargs in (
            {"delta_prices": [float("nan")], "volumes": [100.0]},
            {"delta_prices": [float("inf")], "volumes": [100.0]},
            {"delta_prices": [0.5], "volumes": [-10.0]},
            {"delta_prices": [0.5], "volumes": [float("nan")]},
            {"delta_prices": [0.5], "volumes": [100.0], "sigma_floor": 0.0},
            {"delta_prices": [0.5], "volumes": [100.0], "sigma_floor": -1e-4},
            {"delta_prices": [0.5], "volumes": [100.0], "sigma_floor": float("nan")},
            {"delta_prices": [0.5], "volumes": [100.0], "bucket_volume": 0.0},
            {"delta_prices": [0.5], "volumes": [100.0], "bucket_volume": -50.0},
            {"delta_prices": [0.5], "volumes": [100.0], "bucket_volume": 2e12},
            {"delta_prices": [0.5], "volumes": [100.0], "sigma_floor": 2e9},
            {"delta_prices": [2e9], "volumes": [100.0]},
            {"delta_prices": [0.5], "volumes": [2e12]},
            {"delta_prices": [0.5], "volumes": [100.0], "historical_vpins": [0.2, float("nan")]},
        ):
            with self.assertRaises(ValueError, msg=f"Did not reject {bad_kwargs}"):
                fast_vpin_bvc_eval(**bad_kwargs)

        with self.assertRaises(ValueError):
            fast_vpin_bvc_eval([0.1] * 1_000_001, [1.0] * 1_000_001)

        # 1b. fast_cluster_bootstrap_sharpe extreme / NaN / length hardening
        for bad_pnls in (
            [float("nan"), 1.0],
            [float("inf"), -1.0],
            [2e12, 1.0],
            [1.0] * 100_001,
        ):
            with self.assertRaises(ValueError):
                fast_cluster_bootstrap_sharpe(bad_pnls, n_resamples=200)

        # 2. fast_student_t_copula_parlay hardening
        c2 = [[1.0, 0.4], [0.4, 1.0]]
        for bad_call in (
            ([], [], 5.0, 1_000),
            ([0.5] * 65, [[1.0] * 65 for _ in range(65)], 5.0, 1_000),
            ([0.5, 0.5], c2, 5.0, 1),
            ([0.5, 0.5], c2, 5.0, 250_001),
            ([0.5, 0.5], c2, 0.4, 1_000),
            ([0.5, 0.5], c2, 10_001.0, 1_000),
            ([0.5, 0.5], c2, float("nan"), 1_000),
            ([0.0, 0.5], c2, 5.0, 1_000),
            ([1.0, 0.5], c2, 5.0, 1_000),
            ([float("nan"), 0.5], c2, 5.0, 1_000),
            ([0.5, 0.5], [[1.0, float("nan")], [0.2, 1.0]], 5.0, 1_000),
            ([0.5, 0.5], [1.0, 0.4, 0.4], 5.0, 1_000),
        ):
            with self.assertRaises(ValueError, msg=f"Did not reject copula args {bad_call[:4]}"):
                fast_student_t_copula_parlay(
                    bad_call[0], bad_call[1], df=bad_call[2], n_sims=bad_call[3]
                )
        with self.assertRaises(ValueError):
            fast_student_t_copula_parlay([0.5, 0.5], c2, kelly_fraction=float("nan"))

        # Valid 1-leg & 1D corr_flat calls succeed cleanly
        one_leg = fast_student_t_copula_parlay([0.42], [[1.0]], df=5.0, n_sims=1_000)
        self.assertAlmostEqual(one_leg["student_t_copula_prob"], 0.42, places=6)
        flat_res = fast_student_t_copula_parlay([0.35, 0.45], [1.0, 0.5, 0.5, 1.0], df=4.0, n_sims=2_000, seed=7)
        mat_res = fast_student_t_copula_parlay([0.35, 0.45], [[1.0, 0.5], [0.5, 1.0]], df=4.0, n_sims=2_000, seed=7)
        self.assertEqual(flat_res, mat_res)

        # 3. fast_project_coherent_slate_probs hardening
        with self.assertRaises(ValueError):
            fast_project_coherent_slate_probs([0.25] * 4_097)
        with self.assertRaises(ValueError):
            fast_project_coherent_slate_probs([0.3, float("nan"), 0.4])
        with self.assertRaises(ValueError):
            fast_project_coherent_slate_probs([0.3, 0.4], precision_weights=[1.0, float("inf")])

        # 4. benchmark_fastcore clamps [200, 100_000]
        b_lo = benchmark_fastcore(iterations=5)
        self.assertEqual(b_lo["iterations"], 200)
        b_hi = benchmark_fastcore(iterations=9_999_999)
        self.assertEqual(b_hi["iterations"], 100_000)

    def test_parquet_symlink_traversal_and_escape_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ticks"
            outside = Path(tmp) / "outside_secret"
            root.mkdir(parents=True)
            outside.mkdir(parents=True)

            # Direct relative `..` escape is rejected immediately
            with self.assertRaises((PermissionError, ValueError)):
                _assert_no_symlink_escape(root / ".." / "outside_secret" / "part-00000001.parquet", root)

            # Write one valid Parquet shard first
            rec = ParquetTickRecorder(root, flush_every=10)
            rec.record(
                L2SnapshotEvent(
                    pair_id="PAIR-SYM",
                    venue=Venue.KALSHI,
                    yes_bids=((48.0, 50.0),),
                    yes_asks=((52.0, 50.0),),
                    exchange_ts_ms=1_764_500_000_000,
                    recv_ns=1_000,
                    seq=1,
                )
            )
            flushed = rec.flush()
            self.assertIsNotNone(flushed)
            self.assertEqual(len(list(ParquetReplayReader(root).iter_events())), 1)

            # Simulated symlink detection (platform-independent, runs even without Windows symlink privs)
            orig_is_symlink = Path.is_symlink

            def _mock_part_symlink(self_p: Path) -> bool:
                if self_p.name.startswith("part-"):
                    return True
                return orig_is_symlink(self_p)

            with patch.object(Path, "is_symlink", _mock_part_symlink):
                with self.assertRaises(SymlinkEscapeError):
                    list(ParquetReplayReader(root).iter_events())

            def _mock_dir_symlink(self_p: Path) -> bool:
                if self_p.name.startswith("date="):
                    return True
                return orig_is_symlink(self_p)

            with patch.object(Path, "is_symlink", _mock_dir_symlink):
                rec.record(
                    L2SnapshotEvent(
                        pair_id="PAIR-SYM",
                        venue=Venue.KALSHI,
                        yes_bids=((49.0, 50.0),),
                        yes_asks=((51.0, 50.0),),
                        exchange_ts_ms=1_764_500_001_000,
                        recv_ns=2_000,
                        seq=2,
                    )
                )
                with self.assertRaises(SymlinkEscapeError):
                    rec.flush()

            # Child symlink inside `root_dir` MUST raise SymlinkEscapeError in `_scan_total_disk_bytes`
            # and `_enforce_disk_quota` (never swallowed by inner `except (OSError, ValueError):`)!
            root_q = Path(tmp) / "ticks_quota"
            rec_q = ParquetTickRecorder(root_q, flush_every=10, max_disk_bytes=0)
            for idx_q in (1, 2):
                rec_q.record(
                    L2SnapshotEvent(
                        pair_id="PAIR-Q",
                        venue=Venue.KALSHI,
                        yes_bids=((48.0, 50.0),),
                        yes_asks=((52.0, 50.0),),
                        exchange_ts_ms=1_764_500_000_000 + idx_q * 1_000,
                        recv_ns=1_000 * idx_q,
                        seq=idx_q,
                    )
                )
                self.assertIsNotNone(rec_q.flush())
            rec_q.max_disk_bytes = 1

            def _mock_first_part_symlink(self_p: Path) -> bool:
                if self_p.name == "part-00000001.parquet":
                    return True
                return orig_is_symlink(self_p)

            with patch.object(Path, "is_symlink", _mock_first_part_symlink):
                with self.assertRaises(SymlinkEscapeError):
                    rec_q._scan_total_disk_bytes()
                with self.assertRaises(SymlinkEscapeError):
                    rec_q._enforce_disk_quota()

            # Real OS symlink test when host OS grants symlink creation privileges
            evil_link = root / "date=2099-01-01"
            symlink_supported = False
            try:
                evil_link.symlink_to(outside, target_is_directory=True)
                symlink_supported = True
            except OSError:
                symlink_supported = False
            if symlink_supported:
                try:
                    with self.assertRaises(SymlinkEscapeError):
                        list(ParquetReplayReader(root).iter_events())
                finally:
                    evil_link.unlink(missing_ok=True)

    def test_safe_ws_int_seq_quarantine_and_clock_sanitization(self) -> None:
        self.assertIsNone(_safe_ws_int(None))
        self.assertEqual(_safe_ws_int(True, default=-1), -1)
        self.assertEqual(_safe_ws_int(False, default=-1), -1)
        self.assertEqual(_safe_ws_int("not_an_int", default=-1), -1)
        self.assertEqual(_safe_ws_int(3.14, default=-1), -1)
        self.assertEqual(_safe_ws_int(-7, default=-1, min_val=0), -1)
        self.assertEqual(_safe_ws_int(10**18, default=-1, min_val=0, max_val=10**15), -1)
        self.assertEqual(_safe_ws_int("42", default=-1, min_val=0, max_val=10**15), 42)

        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "ws.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=2_500.0)
                bus = UnifiedEventBus()
                inst = MarketInstrument(
                    market_id="PAIR-WS-SEQ",
                    kalshi_ticker="KXWS-SEQ",
                    title="WS Seq Test",
                    category="MACRO",
                    venue=Venue.KALSHI,
                )
                bus.register_market(SingleMarketState(inst))
                sim = SimulatedBroker(bus=bus, portfolio=portfolio)
                guardian = RiskGuardian(inner_broker=sim, bus=bus, portfolio=portfolio)
                guardian.attach_to_bus()

                # 1. Valid snapshot at seq=10 syncs cleanly
                snap_evs = parse_kalshi_ws_frame(
                    json.dumps(
                        {
                            "type": "orderbook_snapshot",
                            "seq": "10",
                            "msg": {
                                "market_ticker": "KXWS-SEQ",
                                "yes": [[48, 100]],
                                "no": [[50, 100]],
                                "clock": "bad_clock_str",
                            },
                        }
                    ),
                    {"KXWS-SEQ": "PAIR-WS-SEQ"},
                    recv_ns=1_000_000,
                )
                self.assertEqual(len(snap_evs), 1)
                self.assertEqual(snap_evs[0].seq, 10)  # type: ignore[attr-defined]
                self.assertIsNone(snap_evs[0].clock)  # type: ignore[attr-defined]
                asyncio.run(bus.publish(snap_evs[0]))
                self.assertNotIn("PAIR-WS-SEQ", guardian.quarantined_markets)

                # 2. Malformed WS delta seq ("corrupt_seq" / True / > 10**15) maps to seq=-1 ->
                #    triggers clean per-market quarantine instead of crashing WS loop!
                for bad_seq in ("corrupt_seq", True, -99, 10**16):
                    bad_evs = parse_kalshi_ws_frame(
                        json.dumps(
                            {
                                "type": "orderbook_delta",
                                "seq": bad_seq,
                                "msg": {
                                    "market_ticker": "KXWS-SEQ",
                                    "side": "yes",
                                    "price": 48,
                                    "delta": 10,
                                    "clock": True,
                                },
                            }
                        ),
                        {"KXWS-SEQ": "PAIR-WS-SEQ"},
                        recv_ns=2_000_000,
                    )
                    self.assertEqual(len(bad_evs), 1)
                    self.assertEqual(bad_evs[0].seq, -1)  # type: ignore[attr-defined]
                    self.assertIsNone(bad_evs[0].clock)  # type: ignore[attr-defined]

                asyncio.run(bus.publish(bad_evs[0]))
                self.assertIn("PAIR-WS-SEQ", guardian.quarantined_markets)
            finally:
                store.close()

    def test_live_oracle_poller_ssrf_stream_cap_and_malformed_row_guards(self) -> None:
        bus = UnifiedEventBus()
        poller_adhoc = LiveOraclePoller(bus=bus, http_client=None)

        # Ad-hoc client blocks non-HTTPS, AWS IMDS 169.254.169.254, RFC1918, loopback & GCP metadata
        for forbidden_url in (
            "http://aviationweather.gov/api/data/metar",
            "https://169.254.169.254/latest/meta-data/",
            "https://127.0.0.1/CurrentStorms.json",
            "https://10.0.0.8/internal.json",
            "https://metadata.google.internal/computeMetadata/v1/",
        ):
            with self.assertRaises(PermissionError, msg=f"Did not block {forbidden_url}"):
                validate_outbound_https_url(forbidden_url)
            with self.assertRaises(PermissionError):
                asyncio.run(
                    poller_adhoc.poll_nhc_active_storms_once(
                        {"*": "PAIR-NHC"}, url=forbidden_url, now_ms=1_764_500_000_000
                    )
                )

        # Wildcard DNS-rebinding (`169.254.169.254.nip.io`) blocked via socket.getaddrinfo IP check
        fake_imds_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]
        with patch("edge_finder.security_guard.socket.getaddrinfo", return_value=fake_imds_dns):
            with self.assertRaises(PermissionError):
                validate_outbound_https_url(
                    "https://169.254.169.254.nip.io/CurrentStorms.json", resolve_dns=True
                )
            with self.assertRaises(PermissionError):
                open_hardened_https(
                    urllib.request.Request("https://169.254.169.254.nip.io/CurrentStorms.json")
                )
            with self.assertRaises(PermissionError):
                asyncio.run(
                    poller_adhoc.poll_nhc_active_storms_once(
                        {"*": "PAIR-NHC"},
                        url="https://169.254.169.254.nip.io/CurrentStorms.json",
                        now_ms=1_764_500_000_000,
                    )
                )

        # Streaming > 4 MiB response is aborted immediately with ValueError
        oversized_transport = httpx.MockTransport(
            lambda _req: httpx.Response(200, content=b"X" * 4_200_000)
        )

        async def _run_oversized() -> None:
            async with httpx.AsyncClient(transport=oversized_transport) as client:
                p = LiveOraclePoller(bus=bus, http_client=client)
                await p.poll_metar_once({"KMDW": "PAIR-M"}, now_ms=1_764_500_000_000)

        with self.assertRaises(ValueError):
            asyncio.run(_run_oversized())

        # Non-dict latest row and NaN/bool numeric fields handled safely in Treasury DTS & NHC
        def _malformed_handler(req: httpx.Request) -> httpx.Response:
            if "nondict" in str(req.url):
                return httpx.Response(200, json={"data": ["not_a_dict_row"]})
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "record_date": "2026-11-30",
                            "transaction_today_amt": "NaN",
                            "transaction_mtd_amt": True,
                        }
                    ]
                },
            )

        async def _run_dts_checks() -> Tuple[List[Any], List[Any]]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(_malformed_handler)) as client:
                p = LiveOraclePoller(bus=bus, http_client=client)
                ev_empty = await p.poll_treasury_dts_tariffs_once(
                    "PAIR-DTS", url="https://api.fiscaldata.treasury.gov/nondict", now_ms=1_764_500_000_000
                )
                ev_safe = await p.poll_treasury_dts_tariffs_once(
                    "PAIR-DTS", url="https://api.fiscaldata.treasury.gov/safe", now_ms=1_764_500_000_000
                )
                return ev_empty, ev_safe

        ev_empty, ev_safe = asyncio.run(_run_dts_checks())
        self.assertEqual(ev_empty, [])
        self.assertEqual(len(ev_safe), 1)
        self.assertEqual(ev_safe[0].payload["today_customs_musd"], 0.0)
        self.assertEqual(ev_safe[0].payload["mtd_customs_busd"], 0.0)

    def test_sqlite_query_limit_bounds_and_security_audit_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "lim.db")
            try:
                store.upsert_pair(
                    MatchedPair(
                        pair_id="PAIR-SQL",
                        title="SQL Limit Pair",
                        category="MACRO",
                        kalshi_ticker="KXSQL",
                        poly_condition_id="0xsql",
                        poly_yes_token_id="y1",
                        poly_no_token_id="n1",
                    )
                )
                store.record_trade_idempotent(
                    PaperTradeRecord(
                        trade_id="TR-1",
                        idempotency_key="idem_1",
                        strategy_id="TEST",
                        pair_id="PAIR-SQL",
                        exec_mode=ExecMode.TWO_LEG_LOCK,
                        contracts=5,
                        leg1_venue=Venue.KALSHI,
                        leg1_side=OrderSide.YES,
                        leg1_vwap_cents=45.0,
                        leg1_fee_usd=0.05,
                        leg2_venue=Venue.POLY_GLOBAL,
                        leg2_side=OrderSide.NO,
                        leg2_vwap_cents=50.0,
                        leg2_fee_usd=0.05,
                        gross_gap_cents=5.0,
                        net_edge_cents=3.0,
                        total_outlay_usd=4.85,
                        locked_profit_usd=0.15,
                        signal_recv_ns=1_000,
                        rationale="sql limit check",
                    )
                )
                for fn in (store.list_trades, store.list_orders, store.list_fills):
                    with self.assertRaises(ValueError):
                        fn(limit=True)  # type: ignore[arg-type]
                    with self.assertRaises(ValueError):
                        fn(limit=False)  # type: ignore[arg-type]
                    self.assertEqual(fn(limit=0), [])
                    self.assertEqual(fn(limit=-10), [])
                self.assertEqual(len(store.list_trades(limit=500_000)), 1)
            finally:
                store.close()

        # Verify run_security_posture_audit scrubs secrets from exception strings
        leaked_wh = "https://discord.com/api/webhooks/999999/SuperSecretWebhookToken987654"
        with patch.dict(os.environ, {"DISCORD_WEBHOOK_URL": leaked_wh}, clear=False), patch(
            "edge_finder.security_guard.validate_discord_webhook_url",
            side_effect=ValueError(
                f"Rejected {leaked_wh} with Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            ),
        ):
            rep = run_security_posture_audit(REPO_ROOT)
            joined_warnings = " ".join(rep["warnings"])
            self.assertNotIn("SuperSecretWebhookToken987654", joined_warnings)
            self.assertNotIn("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", joined_warnings)
            self.assertIn("[REDACTED_WEBHOOK_TOKEN]", joined_warnings)
            self.assertIn("[REDACTED_TOKEN]", joined_warnings)


class TestWorkstreamADockerBridgeAndZombieHealthz(unittest.TestCase):
    """Tests Docker cross-container `allowed_hosts_set()`, `mfams-shared-net`, and `/api/healthz` 503."""

    def test_docker_allowed_hosts_compose_network_and_zombie_daemon_healthz(self) -> None:
        compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("mfams-shared-net", compose_txt)
        self.assertIn("name: mfams-shared-net", compose_txt)
        self.assertIn("127.0.0.1,localhost,mfams-edge-finder,mfams-trader", compose_txt)

        deploy_doc = (REPO_ROOT / "docs" / "CLOUD_DEPLOYMENT_US_EAST_1.md").read_text(encoding="utf-8")
        self.assertIn("v4.1", deploy_doc)
        self.assertIn("mfams-shared-net", deploy_doc)
        self.assertIn("8001", deploy_doc)

        with patch("edge_finder.security_guard.is_running_in_docker", return_value=True):
            hosts = allowed_hosts_set()
            self.assertIn("mfams-edge-finder", hosts)
            self.assertIn("mfams-trader", hosts)

        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "hz.db")
            try:
                bus = UnifiedEventBus()
                portfolio = PortfolioLedger(store, initial_cash_usd=2_500.0)
                sim = SimulatedBroker(bus=bus, portfolio=portfolio)
                guardian = RiskGuardian(inner_broker=sim, bus=bus, portfolio=portfolio)
                app = create_cockpit_app(
                    bus=bus,
                    ledger=store,
                    ui_html_path=REPO_ROOT / "ui" / "index.html",
                    portfolio=portfolio,
                    risk_guardian=guardian,
                )
                client = TestClient(app)

                # 1. Sister container Host header succeeds inside Docker while evil DNS rebind stays 403
                with patch("edge_finder.security_guard.is_running_in_docker", return_value=True):
                    r_sister = client.get("/api/state", headers={"Host": "mfams-edge-finder:8000"})
                    self.assertEqual(r_sister.status_code, 200)
                    r_evil = client.get("/api/state", headers={"Host": "evil.attacker:8000"})
                    self.assertEqual(r_evil.status_code, 403)

                # 2. Normal app without background daemon task -> 200 active
                r_ok = client.get("/api/healthz")
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.json(), {"ok": True, "status": "active"})

                # 3. Running background daemon task -> 200 active
                class _RunningTaskStub:
                    def done(self) -> bool:
                        return False

                app.state.cloud_daemon_task = _RunningTaskStub()
                self.assertEqual(client.get("/api/healthz").status_code, 200)

                # 4. Crashed background daemon task -> HTTP 503 degraded_daemon_crashed
                class _CrashedTaskStub:
                    def done(self) -> bool:
                        return True

                    def cancelled(self) -> bool:
                        return False

                    def exception(self) -> Optional[BaseException]:
                        return RuntimeError("WebSocket supervisor died")

                app.state.cloud_daemon_task = _CrashedTaskStub()
                r_dead = client.get("/api/healthz")
                self.assertEqual(r_dead.status_code, 503)
                self.assertEqual(r_dead.json()["status"], "degraded_daemon_crashed")
                self.assertFalse(r_dead.json()["ok"])

                # 5. Unexpected silent exit while not kill_switch_latched -> HTTP 503
                class _UnexpectedExitStub:
                    def done(self) -> bool:
                        return True

                    def cancelled(self) -> bool:
                        return False

                    def exception(self) -> Optional[BaseException]:
                        return None

                app.state.cloud_daemon_task = _UnexpectedExitStub()
                self.assertEqual(client.get("/api/healthz").status_code, 503)

                # 5b. Regression: unexpected exit AFTER `run_live_forever` finally sets `is_shutdown=True`
                #     while `stop_requested == False` MUST STILL return HTTP 503 (never masked as 200)!
                class _DaemonShutdownStateStub:
                    def __init__(self, rg: RiskGuardian, stop_req: bool) -> None:
                        self.risk_guardian = rg
                        self.is_shutdown = True
                        self.stop_requested = stop_req

                app.state.cloud_daemon = _DaemonShutdownStateStub(guardian, stop_req=False)
                r_unexp_shutdown = client.get("/api/healthz")
                self.assertEqual(r_unexp_shutdown.status_code, 503)
                self.assertEqual(r_unexp_shutdown.json()["status"], "degraded_daemon_crashed")

                # Intentional SIGTERM (`stop_requested == True`) returns 200 cleanly
                app.state.cloud_daemon = _DaemonShutdownStateStub(guardian, stop_req=True)
                self.assertEqual(client.get("/api/healthz").status_code, 200)
                app.state.cloud_daemon = None

                # 6. Clean SIGTERM cancellation -> 200 active / halted_safe
                class _CancelledTaskStub:
                    def done(self) -> bool:
                        return True

                    def cancelled(self) -> bool:
                        return True

                app.state.cloud_daemon_task = _CancelledTaskStub()
                self.assertEqual(client.get("/api/healthz").status_code, 200)
            finally:
                store.close()

    def test_cloud_daemon_vpin_pull_unlatch_recovery_and_deferred_sqlite_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = CloudDaemonConfig(
                mode=CloudDaemonMode.SHADOW_PAPER,
                bankroll_usd=2_500.0,
                db_path=Path(tmp) / "vpin_daemon.db",
                ticks_dir=Path(tmp) / "vpin_ticks",
                clip_contracts=20,
            )
            inst = MarketInstrument(
                market_id="KXBTC-VPIN-LIVE",
                kalshi_ticker="KXBTC-VPIN-LIVE",
                title="BTC Live VPIN Recovery Test",
                category="CRYPTO_15M",
                venue=Venue.KALSHI,
                kalshi_multiplier=0.0,
            )
            daemon = CloudTraderDaemon(cfg, instruments=[inst], pairs=[])
            try:
                # 1. Sync book -> LIP strategy posts resting two-sided quotes
                asyncio.run(
                    daemon.bus.publish(
                        L2SnapshotEvent(
                            pair_id="KXBTC-VPIN-LIVE",
                            venue=Venue.KALSHI,
                            yes_bids=((46.0, 300.0), (45.0, 300.0)),
                            yes_asks=((54.0, 300.0), (55.0, 300.0)),
                            exchange_ts_ms=1_764_500_000_000,
                            recv_ns=1_000_000_000,
                            seq=1,
                        )
                    )
                )
                self.assertGreater(
                    len(daemon.inner_broker.active_orders(pair_id="KXBTC-VPIN-LIVE")), 0
                )

                # 2. Toxic one-way directional sweep inside [46.0c, 54.0c] closes 5 buckets (bucket_volume=80) ->
                #    triggers quote pull AND rising-edge `vpin_pulls_triggered == 1` across multiple toxic buckets!
                for step_i, px in enumerate((49.0, 49.5, 50.0, 50.5, 51.0), start=1):
                    asyncio.run(
                        daemon.bus.publish(
                            TradePrintEvent(
                                pair_id="KXBTC-VPIN-LIVE",
                                venue=Venue.KALSHI,
                                side=OrderSide.YES,
                                price_cents=px,
                                size=80.0,
                                exchange_ts_ms=1_764_500_000_000 + step_i * 100,
                                recv_ns=1_000_000_000 + step_i * 10_000_000,
                            )
                        )
                    )
                self.assertTrue(daemon.lip_strategy._vpin_pull_by_pair["KXBTC-VPIN-LIVE"])
                self.assertEqual(daemon.lip_strategy.vpin_pulls_triggered, 1)
                self.assertEqual(
                    len(daemon.inner_broker.active_orders(pair_id="KXBTC-VPIN-LIVE")), 0
                )

                # 3. Balanced constant-price prints cool VPIN back down -> `_vpin_trade_bridge`
                #    dispatches `should_pull_quotes=False`, unlatching `_vpin_pull_by_pair` and resuming quotes!
                for cool_i in range(12):
                    asyncio.run(
                        daemon.bus.publish(
                            TradePrintEvent(
                                pair_id="KXBTC-VPIN-LIVE",
                                venue=Venue.KALSHI,
                                side=OrderSide.YES if (cool_i % 2 == 0) else OrderSide.NO,
                                price_cents=50.0,
                                size=80.0,
                                exchange_ts_ms=1_764_500_002_000 + cool_i * 100,
                                recv_ns=2_000_000_000 + cool_i * 10_000_000,
                            )
                        )
                    )
                self.assertFalse(daemon.lip_strategy._vpin_pull_by_pair["KXBTC-VPIN-LIVE"])
                self.assertEqual(daemon.lip_strategy.vpin_pulls_triggered, 1)
                self.assertGreater(
                    len(daemon.inner_broker.active_orders(pair_id="KXBTC-VPIN-LIVE")), 0
                )

                # 4. Deferred `close_store=False` cancels resting quotes while keeping SQLite open
                #    for Uvicorn HTTP drain, then `close_store=True` closes SQLite cleanly.
                drain_res = daemon.graceful_shutdown(reason="LIVE_LOOP_EXIT", close_store=False)
                self.assertFalse(drain_res["already_shutdown"])
                self.assertTrue(daemon.is_shutdown)
                self.assertFalse(daemon.stop_requested)
                positions_during_drain = daemon.store.list_positions()
                self.assertIsInstance(positions_during_drain, list)
                self.assertEqual(positions_during_drain, [])
            finally:
                daemon.graceful_shutdown(reason="SERVER_EXIT", close_store=True)


class TestWorkstreamBFusedLipReferenceZeroDiffParity(unittest.TestCase):
    """Verifies `0.000000` parity of `evaluate_lip_reference` across empty, 1-sided, 279-tick, & ex-self books."""

    def _assert_lip_zero_diff(self, a: LipBookEvaluation, b: LipBookEvaluation) -> None:
        self.assertEqual(a.best_yes_bid_cents, b.best_yes_bid_cents)
        self.assertEqual(a.best_yes_ask_cents, b.best_yes_ask_cents)
        self.assertEqual(a.bid_depth_shortfall, b.bid_depth_shortfall)
        self.assertEqual(a.ask_depth_shortfall, b.ask_depth_shortfall)
        for attr in (
            "ref_yes_bid_cents",
            "ref_yes_ask_cents",
            "ref_no_bid_cents",
            "queue_shield_contracts_yes_bid",
            "queue_shield_contracts_no_bid",
            "total_visible_yes_bid_depth",
            "total_visible_no_bid_depth",
            "est_lip_credit_per_hour_usd",
            "est_lip_share_pct",
        ):
            self.assertAlmostEqual(
                getattr(a, attr),
                getattr(b, attr),
                places=6,
                msg=f"Mismatch on {attr}: {getattr(a, attr)} vs {getattr(b, attr)}",
            )

    def test_evaluate_lip_reference_empty_onesided_279tick_and_exself_parity(self) -> None:
        params = LipProgramParams(
            target_size_contracts=1_000.0,
            daily_pool_usd=240.0,
            discount_factor=0.82,
        )

        # 1. Empty book (standard & tapered_deci_cent)
        for deci in (False, True):
            empty_book = L2OrderBook("LIP-EMPTY", Venue.KALSHI)
            empty_book.apply_snapshot(
                L2SnapshotEvent("LIP-EMPTY", Venue.KALSHI, (), (), 1_764_500_000_000, 1_000, seq=1)
            )
            fused = LipOptimalPlacementEngine.compute_lip_reference_prices(
                empty_book, params, our_clip_contracts=40, tick_deci_cent=deci
            )
            ref = _reference_python_lip_eval(
                empty_book, params, tick_deci_cent=deci, our_clip_contracts=40
            )
            self._assert_lip_zero_diff(fused, ref)

        # 2. One-sided bid-only and ask-only shortfall books
        bid_only = L2OrderBook("LIP-BIDONLY", Venue.KALSHI)
        bid_only.apply_snapshot(
            L2SnapshotEvent(
                "LIP-BIDONLY",
                Venue.KALSHI,
                yes_bids=((54.0, 60.0), (52.0, 50.0)),
                yes_asks=(),
                exchange_ts_ms=1_764_500_000_000,
                recv_ns=2_000,
                seq=1,
            )
        )
        self._assert_lip_zero_diff(
            LipOptimalPlacementEngine.compute_lip_reference_prices(bid_only, params),
            _reference_python_lip_eval(bid_only, params),
        )

        ask_only = L2OrderBook("LIP-ASKONLY", Venue.KALSHI)
        ask_only.apply_snapshot(
            L2SnapshotEvent(
                "LIP-ASKONLY",
                Venue.KALSHI,
                yes_bids=(),
                yes_asks=((92.4, 75.0), (93.1, 45.0)),
                exchange_ts_ms=1_764_500_000_000,
                recv_ns=3_000,
                seq=1,
            )
        )
        self._assert_lip_zero_diff(
            LipOptimalPlacementEngine.compute_lip_reference_prices(ask_only, params, tick_deci_cent=True),
            _reference_python_lip_eval(ask_only, params, tick_deci_cent=True),
        )

        # 3. Full 279-tick tapered_deci_cent ladder (139 bid ticks + 140 ask ticks = 279 levels,
        #    plus a 270-level bid side exercising > 256-level non-truncation)
        all_279_ticks = (
            [round(0.1 * i, 1) for i in range(1, 101)]
            + [float(c) for c in range(11, 90)]
            + [round(90.0 + 0.1 * i, 1) for i in range(0, 100)]
        )
        self.assertEqual(len(all_279_ticks), 279)
        bids_270 = tuple((px, 2.0) for px in reversed(all_279_ticks[:270]))
        asks_9 = tuple((px, 35.0) for px in all_279_ticks[270:])
        tapered_book = L2OrderBook("LIP-279", Venue.KALSHI)
        tapered_book.apply_snapshot(
            L2SnapshotEvent("LIP-279", Venue.KALSHI, bids_270, asks_9, 1_764_500_000_000, 4_000, seq=1)
        )
        params_big = LipProgramParams(target_size_contracts=2_000.0, daily_pool_usd=360.0, discount_factor=0.85)

        # Also verify FastDeciCentBookPy directly alongside L2OrderBook
        fb_py = FastDeciCentBookPy("LIP-279-PY", "KALSHI")
        fb_py.apply_snapshot(bids_270, asks_9, 1, 1_764_500_000_000, 4_000)
        tup_py = fb_py.evaluate_lip_reference(2_000.0, 0.85, 360.0 / 24.0, True, 0.0, 0.0, None, None, 50.0)
        fused_279 = LipOptimalPlacementEngine.compute_lip_reference_prices(
            tapered_book, params_big, our_clip_contracts=50, tick_deci_cent=True
        )
        ref_279 = _reference_python_lip_eval(
            tapered_book, params_big, tick_deci_cent=True, our_clip_contracts=50
        )
        self._assert_lip_zero_diff(fused_279, ref_279)
        self.assertAlmostEqual(tup_py[11], ref_279.est_lip_credit_per_hour_usd, places=6)
        self.assertAlmostEqual(tup_py[12], ref_279.est_lip_share_pct, places=6)
        self.assertAlmostEqual(fused_279.total_visible_yes_bid_depth, 540.0, places=6)

        # 4. Ex-self deductions (exact price match AND conservative None fallback)
        for own_b_px, own_a_px in ((99.0, 99.1), (None, None)):
            fused_ex = LipOptimalPlacementEngine.compute_lip_reference_prices(
                tapered_book,
                params_big,
                our_clip_contracts=45,
                tick_deci_cent=True,
                own_resting_yes_bid_sz=2.0,
                own_resting_yes_ask_sz=20.0,
                own_yes_bid_cents=own_b_px,
                own_yes_ask_cents=own_a_px,
            )
            ref_ex = _reference_python_lip_eval(
                tapered_book,
                params_big,
                tick_deci_cent=True,
                own_resting_yes_bid_sz=2.0,
                own_resting_yes_ask_sz=20.0,
                own_yes_bid_cents=own_b_px,
                own_yes_ask_cents=own_a_px,
                our_clip_contracts=45,
            )
            self._assert_lip_zero_diff(fused_ex, ref_ex)

        # 5. Sub-penny `0.01c` adjacent slot isolation (`48.01c` vs `48.02c`) & extreme float caps
        subpenny_book = L2OrderBook("LIP-SUBPENNY", Venue.POLY_GLOBAL)
        subpenny_book.apply_snapshot(
            L2SnapshotEvent(
                "LIP-SUBPENNY",
                Venue.POLY_GLOBAL,
                yes_bids=((48.02, 50.0), (48.01, 50.0), (47.50, 150.0)),
                yes_asks=((51.98, 50.0), (51.99, 50.0), (52.50, 150.0)),
                exchange_ts_ms=1_764_500_000_000,
                recv_ns=5_000,
            )
        )
        fused_sp = LipOptimalPlacementEngine.compute_lip_reference_prices(
            subpenny_book,
            params,
            our_clip_contracts=50,
            own_resting_yes_bid_sz=50.0,
            own_resting_yes_ask_sz=50.0,
            own_yes_bid_cents=48.01,
            own_yes_ask_cents=51.99,
        )
        ref_sp = _reference_python_lip_eval(
            subpenny_book,
            params,
            own_resting_yes_bid_sz=50.0,
            own_resting_yes_ask_sz=50.0,
            own_yes_bid_cents=48.01,
            own_yes_ask_cents=51.99,
            our_clip_contracts=50,
        )
        self._assert_lip_zero_diff(fused_sp, ref_sp)

        for fb_cls in (FastDeciCentBook, FastDeciCentBookPy):
            fb_chk = fb_cls("LIP-CAP", "KALSHI")
            with self.assertRaises(ValueError):
                fb_chk.evaluate_lip_reference(2e12, 0.85, 10.0, False, 0.0, 0.0, None, None, 50.0)
            with self.assertRaises(ValueError):
                fb_chk.evaluate_lip_reference(1_000.0, 0.85, 2e12, False, 0.0, 0.0, None, None, 50.0)
            with self.assertRaises(ValueError):
                fb_chk.evaluate_lip_reference(1_000.0, 0.85, 10.0, False, 2e12, 0.0, None, None, 50.0)
            with self.assertRaises(ValueError):
                fb_chk.evaluate_lip_reference(1_000.0, 0.85, 10.0, False, 0.0, 0.0, 2e6, None, 50.0)


class TestWorkstreamCFastVpinRingZeroDiffParity(unittest.TestCase):
    """Verifies `FastVpinRing` & `VpinToxicityEngine` `0.000000` parity across >2,500-bucket wrap-around."""

    def test_fast_vpin_ring_warmup_modes_and_2600_bucket_circular_wrap_parity(self) -> None:
        ring = create_fast_vpin_ring(bucket_volume=100.0, window_n=10)
        with self.assertRaises(ValueError):
            ring.ingest_trade(float("nan"), 10.0, "BUY")
        with self.assertRaises(ValueError):
            ring.ingest_trade(50.0, float("inf"), "SELL")
        self.assertEqual(ring.ingest_trade(50.0, 0.0, "BUY"), [])
        self.assertEqual(ring.ingest_trade(50.0, -5.0, "BUY"), [])

        # Verify warmup (buckets 1..12, including min_cdf_history - len == 1) across all 3 modes
        for mode in ("bvc", "direct_aggressor", "blended"):
            eng = VpinToxicityEngine(
                bucket_volume=100.0,
                window_n=6,
                classification_mode=mode,
                aggressor_weight=0.55,
                cdf_history_size=120,
                min_cdf_history=8,
            )
            py_ring = FastVpinRingPy(
                bucket_volume=100.0,
                window_n=6,
                classification_mode=mode,
                aggressor_weight=0.55,
                cdf_history_size=120,
                min_cdf_history=8,
            )
            ref = _UnboundedReferenceVpin(
                bucket_volume=100.0,
                window_n=6,
                mode=mode,
                aggressor_weight=0.55,
                cdf_history_size=120,
                min_cdf_history=8,
            )
            for step in range(25):
                px = 45.0 + 2.75 * math.sin(step * 0.6) + 0.15 * (step % 5)
                vol = 65.0 + 30.0 * (step % 4)  # Exercises multi-bucket trade splitting
                side = "BUY" if (step % 3 != 0) else "SELL"
                eng.ingest_trade(px, vol, aggressor_side=side)
                py_ring.ingest_trade(px, vol, side)
                ref.ingest(px, vol, side)

                ev = eng.evaluate()
                r_vpin, r_cdf, r_sig, r_cnt = ref.evaluate()
                p_vpin, p_cdf, p_sig, p_cnt = py_ring.evaluate()
                self.assertEqual(ev.bucket_count, r_cnt)
                self.assertEqual(p_cnt, r_cnt)
                self.assertAlmostEqual(ev.vpin, r_vpin, places=6)
                self.assertAlmostEqual(ev.vpin_cdf, r_cdf, places=6)
                self.assertAlmostEqual(ev.sigma_dp, r_sig, places=6)
                self.assertAlmostEqual(p_vpin, r_vpin, places=6)
                self.assertAlmostEqual(p_cdf, r_cdf, places=6)
                self.assertAlmostEqual(p_sig, r_sig, places=6)

        # Verify > 2,500-bucket circular buffer wrap-around (`2,600` buckets > `2,048` ring_capacity)
        # with Intra-Bucket Open != Close so broken `p_close - p_open` at bucket 2,048 would immediately diverge!
        eng_wrap = VpinToxicityEngine(
            bucket_volume=50.0,
            window_n=12,
            classification_mode="blended",
            aggressor_weight=0.40,
            cdf_history_size=200,
        )
        ref_wrap = _UnboundedReferenceVpin(
            bucket_volume=50.0,
            window_n=12,
            mode="blended",
            aggressor_weight=0.40,
            cdf_history_size=200,
        )
        for b_idx in range(2_600):
            p_open = 50.0 + 6.0 * math.sin(b_idx * 0.17)
            p_close = p_open + (1.8 if (b_idx & 1) == 0 else -1.3)
            side = "BUY" if (b_idx % 3 != 1) else "SELL"
            eng_wrap.ingest_trade(p_open, 25.0, aggressor_side=side)
            eng_wrap.ingest_trade(p_close, 25.0, aggressor_side=side)
            ref_wrap.ingest(p_open, 25.0, side)
            ref_wrap.ingest(p_close, 25.0, side)

            if b_idx in (2_046, 2_047, 2_048, 2_049, 2_599):
                ev_w = eng_wrap.evaluate()
                rv, rc, rs, rcnt = ref_wrap.evaluate()
                self.assertEqual(ev_w.bucket_count, rcnt)
                self.assertAlmostEqual(ev_w.vpin, rv, places=6)
                self.assertAlmostEqual(ev_w.vpin_cdf, rc, places=6)
                self.assertAlmostEqual(ev_w.sigma_dp, rs, places=6)

        self.assertEqual(eng_wrap.evaluate().bucket_count, 2_600)
        self.assertEqual(len(eng_wrap.completed_buckets), 2_048)
        self.assertEqual(eng_wrap.completed_buckets[-12:], ref_wrap.cls_buckets[-12:])

        # Verify FastVpinRing bounds, O(1) 10,000-bucket whale-sweep fast-forward 0.000000 parity, & reset()
        for bad_wn in (0, 20_000):
            with self.assertRaises(ValueError):
                create_fast_vpin_ring(bucket_volume=500.0, window_n=bad_wn)
            with self.assertRaises(ValueError):
                FastVpinRingPy(bucket_volume=500.0, window_n=bad_wn)
            with self.assertRaises(ValueError):
                VpinToxicityEngine(bucket_volume=500.0, window_n=bad_wn)
        for bad_ch in (0, 2_000_000):
            with self.assertRaises(ValueError):
                create_fast_vpin_ring(bucket_volume=500.0, cdf_history_size=bad_ch)
            with self.assertRaises(ValueError):
                FastVpinRingPy(bucket_volume=500.0, cdf_history_size=bad_ch)
        for bad_mch in (0, 200_000):
            with self.assertRaises(ValueError):
                create_fast_vpin_ring(bucket_volume=500.0, min_cdf_history=bad_mch)
            with self.assertRaises(ValueError):
                FastVpinRingPy(bucket_volume=500.0, min_cdf_history=bad_mch)
        for bad_bv in (1e-4, 2e12):
            with self.assertRaises(ValueError):
                VpinToxicityEngine(bucket_volume=bad_bv)
            with self.assertRaises(ValueError):
                FastVpinRingPy(bucket_volume=bad_bv)
        for bad_sf in (1e-15, 2e9):
            with self.assertRaises(ValueError):
                VpinToxicityEngine(bucket_volume=100.0, sigma_floor=bad_sf)
            with self.assertRaises(ValueError):
                FastVpinRingPy(bucket_volume=100.0, sigma_floor=bad_sf)
        with self.assertRaises(ValueError):
            ring.ingest_trade(50.0, 2e12, "BUY")
        with self.assertRaises(ValueError):
            ring.ingest_trade(2e9, 10.0, "BUY")

        eng_whale = VpinToxicityEngine(
            bucket_volume=50.0,
            window_n=12,
            classification_mode="blended",
            aggressor_weight=0.50,
            cdf_history_size=200,
        )
        py_whale = FastVpinRingPy(
            bucket_volume=50.0,
            window_n=12,
            classification_mode="blended",
            aggressor_weight=0.50,
            cdf_history_size=200,
        )
        ref_whale = _UnboundedReferenceVpin(
            bucket_volume=50.0,
            window_n=12,
            mode="blended",
            aggressor_weight=0.50,
            cdf_history_size=200,
        )
        for w_step, (w_px, w_vol, w_side) in enumerate(
            (
                (48.0, 50.0, "BUY"),
                (49.5, 50.0, "BUY"),
                (48.8, 50.0, "SELL"),
                (50.2, 50.0, "BUY"),
                (51.0, 30.0, "SELL"),
            )
        ):
            eng_whale.ingest_trade(w_px, w_vol, aggressor_side=w_side)
            py_whale.ingest_trade(w_px, w_vol, w_side)
            ref_whale.ingest(w_px, w_vol, w_side)

        # Single 500,000-contract whale sweep (`10,000` buckets + `30.0` leftover partial bucket)
        eng_whale.ingest_trade(54.0, 500_000.0, aggressor_side="BUY")
        py_whale.ingest_trade(54.0, 500_000.0, "BUY")
        ref_whale.ingest(54.0, 500_000.0, "BUY")

        ev_wh = eng_whale.evaluate()
        pw_vpin, pw_cdf, pw_sig, pw_cnt = py_whale.evaluate()
        rw_vpin, rw_cdf, rw_sig, rw_cnt = ref_whale.evaluate()
        self.assertEqual(ev_wh.bucket_count, 10_004)
        self.assertEqual(ev_wh.bucket_count, rw_cnt)
        self.assertEqual(pw_cnt, rw_cnt)
        self.assertAlmostEqual(ev_wh.vpin, rw_vpin, places=6)
        self.assertAlmostEqual(ev_wh.vpin_cdf, rw_cdf, places=6)
        self.assertAlmostEqual(ev_wh.sigma_dp, rw_sig, places=6)
        self.assertAlmostEqual(pw_vpin, rw_vpin, places=6)
        self.assertAlmostEqual(pw_cdf, rw_cdf, places=6)
        self.assertAlmostEqual(pw_sig, rw_sig, places=6)
        self.assertAlmostEqual(py_whale.current_bucket_volume, ref_whale.cur_vol, places=6)
        self.assertEqual(eng_whale.completed_buckets[-12:], ref_whale.cls_buckets[-12:])

        # Verify reset() restores clean initial state with 0 residual buckets or open volume
        eng_whale.reset()
        py_whale.reset()
        self.assertEqual(eng_whale.evaluate().bucket_count, 0)
        self.assertEqual(eng_whale.evaluate().vpin, 0.0)
        self.assertEqual(eng_whale.completed_buckets, [])
        self.assertEqual(py_whale.total_buckets_completed, 0)
        self.assertEqual(py_whale.current_bucket_volume, 0.0)
        self.assertIsNone(py_whale.last_closed_price)


class TestWorkstreamDEvaluateArbFastExitAndParity(unittest.TestCase):
    """Verifies `CrossVenueBookPair.evaluate_arb` O(1) fast-exit, Route B pruning, & strategy parity."""

    def test_evaluate_arb_o1_fast_exit_route_pruning_and_strategy_parity(self) -> None:
        pair = MatchedPair(
            pair_id="PAIR-ARB-FAST",
            title="Fast Arb Parity Pair",
            category="NCAAB",
            kalshi_ticker="KXNCAAB-FAST",
            poly_condition_id="0xfast",
            poly_yes_token_id="tok_y",
            poly_no_token_id="tok_n",
            poly_fee_rate=0.03,
            kalshi_multiplier=1.0,
            rule_verified=True,
        )
        bp = CrossVenueBookPair(pair, poly_venue=Venue.POLY_GLOBAL)

        # 1. Non-crossing equilibrium book: Kalshi 49/51, Poly 49/51 -> gross_max_a = -2, gross_max_b = -2
        bp.kalshi_book.apply_snapshot(
            L2SnapshotEvent("PAIR-ARB-FAST", Venue.KALSHI, ((49.0, 200.0),), ((51.0, 200.0),), 1_000, 1_000, seq=1)
        )
        bp.poly_book.apply_snapshot(
            L2SnapshotEvent("PAIR-ARB-FAST", Venue.POLY_GLOBAL, ((49.0, 200.0),), ((51.0, 200.0),), 1_000, 1_000)
        )

        with patch.object(bp.kalshi_book, "walk_vwap", wraps=bp.kalshi_book.walk_vwap) as spy_k, patch.object(
            bp.poly_book, "walk_vwap", wraps=bp.poly_book.walk_vwap
        ) as spy_p:
            res_none = bp.evaluate_arb(50, recv_ns=2_000, min_net_cents=0.5)
            self.assertIsNone(res_none)
            self.assertEqual(spy_k.call_count, 0)
            self.assertEqual(spy_p.call_count, 0)

        # Meanwhile best_arbitrage_quote still returns negative-net spread telemetry for StaticGapNullStrategy
        neg_q = bp.best_arbitrage_quote(50, recv_ns=2_000)
        self.assertIsNotNone(neg_q)
        self.assertLess(neg_q.net_edge_cents, 0.0)  # type: ignore[union-attr]

        # 2. Route A strong dislocation (Kalshi YES ask 42c, Poly YES bid 54c => Poly NO ask 46c, gross=+12c)
        #    while Route B is deeply negative -> Route B VWAP walk is pruned!
        bp.kalshi_book.apply_snapshot(
            L2SnapshotEvent("PAIR-ARB-FAST", Venue.KALSHI, ((40.0, 200.0),), ((42.0, 200.0),), 2_000, 3_000, seq=2)
        )
        bp.poly_book.apply_snapshot(
            L2SnapshotEvent("PAIR-ARB-FAST", Venue.POLY_GLOBAL, ((54.0, 200.0),), ((56.0, 200.0),), 2_000, 3_000)
        )
        with patch.object(bp.kalshi_book, "walk_vwap", wraps=bp.kalshi_book.walk_vwap) as spy_k2, patch.object(
            bp.poly_book, "walk_vwap", wraps=bp.poly_book.walk_vwap
        ) as spy_p2:
            fast_q = bp.evaluate_arb(50, recv_ns=3_000, min_net_cents=1.0)
            self.assertEqual(spy_k2.call_count, 1)
            self.assertEqual(spy_p2.call_count, 1)
        full_q = bp.best_arbitrage_quote(50, recv_ns=3_000)
        self.assertEqual(fast_q, full_q)

        # 3. Sweep 40 multi-level crossing & non-crossing scenarios verifying exact parity with best_arbitrage_quote
        for idx in range(40):
            k_b = 35.0 + float((idx * 7) % 30)
            k_a = k_b + 2.0
            p_b = 35.0 + float((idx * 11 + 5) % 30)
            p_a = p_b + 2.0
            bp.kalshi_book.apply_snapshot(
                L2SnapshotEvent(
                    "PAIR-ARB-FAST",
                    Venue.KALSHI,
                    ((k_b, 30.0), (k_b - 1.0, 40.0)),
                    ((k_a, 30.0), (k_a + 1.0, 40.0)),
                    3_000 + idx,
                    4_000 + idx,
                    seq=10 + idx,
                )
            )
            bp.poly_book.apply_snapshot(
                L2SnapshotEvent(
                    "PAIR-ARB-FAST",
                    Venue.POLY_GLOBAL,
                    ((p_b, 30.0), (p_b - 1.0, 40.0)),
                    ((p_a, 30.0), (p_a + 1.0, 40.0)),
                    3_000 + idx,
                    4_000 + idx,
                )
            )
            for thresh in (0.0, 1.25):
                fq = bp.evaluate_arb(50, recv_ns=5_000 + idx, min_net_cents=thresh)
                bq = bp.best_arbitrage_quote(50, recv_ns=5_000 + idx)
                expected = bq if (bq is not None and bq.net_edge_cents >= thresh) else None
                self.assertEqual(fq, expected)

        # 3b. $0-fee (`kalshi_multiplier=0.0, poly_fee_rate=0.0`) boundary tie + negative-fee clamp
        zero_fee_pair = MatchedPair(
            pair_id="PAIR-ZERO-FEE-TIE",
            title="Zero Fee Boundary Tie",
            category="MACRO",
            kalshi_ticker="KXMACRO-TIE",
            poly_condition_id="0xtie",
            poly_yes_token_id="ty",
            poly_no_token_id="tn",
            poly_fee_rate=0.0,
            kalshi_multiplier=0.0,
            rule_verified=True,
        )
        bp_tie = CrossVenueBookPair(zero_fee_pair, poly_venue=Venue.POLY_GLOBAL)
        bp_tie.kalshi_book.apply_snapshot(
            L2SnapshotEvent(
                "PAIR-ZERO-FEE-TIE",
                Venue.KALSHI,
                ((50.0, 100.0),),
                ((48.0, 10.0), (49.0, 40.0)),
                1_000,
                1_000,
                seq=1,
            )
        )
        bp_tie.poly_book.apply_snapshot(
            L2SnapshotEvent(
                "PAIR-ZERO-FEE-TIE",
                Venue.POLY_GLOBAL,
                ((50.0, 100.0),),
                ((48.8, 100.0),),
                1_000,
                1_000,
            )
        )
        with patch.object(bp_tie.poly_book, "walk_vwap", wraps=bp_tie.poly_book.walk_vwap) as spy_tie_p:
            tie_fast = bp_tie.evaluate_arb(50, recv_ns=6_000, min_net_cents=1.2 - 1e-9)
            self.assertEqual(spy_tie_p.call_count, 2)
        tie_full = bp_tie.best_arbitrage_quote(50, recv_ns=6_000)
        self.assertEqual(tie_fast, tie_full)

        neg_fee_pair = MatchedPair(
            pair_id="PAIR-NEG-FEE",
            title="Negative Fee Clamp",
            category="MACRO",
            kalshi_ticker="KXNEG",
            poly_condition_id="0xneg",
            poly_yes_token_id="ny",
            poly_no_token_id="nn",
            poly_fee_rate=-0.05,
            kalshi_multiplier=-1.0,
        )
        self.assertEqual(FeeEngine.taker_fee_usd(Venue.KALSHI, 50.0, 10, neg_fee_pair), 0.0)
        self.assertEqual(FeeEngine.maker_fee_usd(Venue.KALSHI, 50.0, 10, neg_fee_pair), 0.0)
        self.assertEqual(FeeEngine.taker_fee_usd(Venue.POLY_GLOBAL, 50.0, 10, neg_fee_pair), 0.0)

        # 4. End-to-end StaticGapNullStrategy (negative spread telemetry) + LeadLagImpulseStrategy (evaluate_arb)
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "strat.db")
            try:
                store.upsert_pair(pair)
                bus = UnifiedEventBus()
                pair_state = CrossVenueBookPair(pair, poly_venue=Venue.POLY_GLOBAL)
                bus.register_pair(pair_state)
                static_strat = StaticGapNullStrategy(ledger=store, clip_contracts=25, min_net_cents=1.0)
                ll_strat = LeadLagImpulseStrategy(
                    ledger=store,
                    clip_contracts=25,
                    min_impulse_cents=5.0,
                    max_lag_drift_cents=1.5,
                    min_leader_volume=20.0,
                    min_net_cents=1.0,
                )
                bus.subscribe(static_strat.on_event)
                bus.subscribe(ll_strat.on_event)

                # Equilibrium 1c gross gap (< quadratic fees => negative net edge):
                # StaticGapNullStrategy records ticks_evaluated & gross_gaps_found; LeadLag fast-exits cleanly
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(pair.pair_id, Venue.KALSHI, ((48.0, 100.0),), ((50.0, 100.0),), 1_000, 1_000_000_000, seq=1)
                    )
                )
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(pair.pair_id, Venue.POLY_GLOBAL, ((51.0, 100.0),), ((53.0, 100.0),), 1_000, 1_010_000_000)
                    )
                )
                self.assertGreaterEqual(static_strat.stats.ticks_evaluated, 1)
                self.assertGreaterEqual(static_strat.stats.gross_gaps_found, 1)
                self.assertEqual(static_strat.stats.gaps_survived_fees, 0)
                self.assertEqual(ll_strat.impulses_triggered, 0)

                # Poly reprices +8c with 40-contract trade print while Kalshi lags -> LeadLagImpulseStrategy fires!
                asyncio.run(
                    bus.publish(
                        L2DeltaEvent(pair.pair_id, Venue.KALSHI, BookSide.BID, 48.0, 105.0, True, 1_100, 1_100_000_000, seq=2)
                    )
                )
                asyncio.run(
                    bus.publish(
                        TradePrintEvent(pair.pair_id, Venue.POLY_GLOBAL, OrderSide.YES, 58.0, 40.0, 1_200, 1_200_000_000)
                    )
                )
                asyncio.run(
                    bus.publish(
                        L2SnapshotEvent(pair.pair_id, Venue.POLY_GLOBAL, ((59.0, 100.0),), ((61.0, 100.0),), 1_210, 1_210_000_000)
                    )
                )
                self.assertEqual(ll_strat.impulses_triggered, 1)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
