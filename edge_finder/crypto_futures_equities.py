# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // LAYER 11: 15M BTC, FUTURES & EQUITY VRP   ·░▒▓ ║
# ║ ──── Bipower Jump-TWAP Kernel · Multi-Level OFI · Earnings Iron Fly ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Cross-Asset Microstructure & Non-Gaussian Pricing Engine (`Layer 11`).

Extends MFAMS Edge Finder beyond event counters and NCAAB slates into:
  1. **15-Minute Bitcoin Binaries (`Btc15mExactKernelPricer` — Kalshi `KXBTC15M` & Poly 15m)**:
     - Standard Black-Scholes `Phi(d_2)` fails on 15-minute Bitcoin contracts for four reasons:
       (a) Raw rolling standard deviation (`RV`) conflates past discontinuous jumps with future
           diffusive volatility; we decompose `RV` via Barndorff-Nielsen & Shephard (2004)
           **Realized Bipower Variation (`RBV`)** and **Jump Variation (`RJ = max(0, RV - RBV)`)**.
       (b) Mid-price lags order-book pressure by 5-30 seconds; we anchor on **Stoikov (2018)
           OBI Microprice + Perpetual Futures Basis Lead**.
       (c) Volatility surges systematically at `:00 / :15 / :30 / :45` boundaries due to
           institutional TWAP execution (**Kim & Hansen 2026, `arXiv:2607.09426`, "The Quarter-Hour Effect"**).
       (d) Settlement is NOT terminal spot `S_T`, but the **60-second arithmetic average** of
           CF Benchmarks `BRTI` (or Chainlink), reducing final-minute variance by `~3x`
           (`sum_{j=1}^m j^2 / 60^2`) and seamlessly bridging pre-TWAP (`t > 60s`) into
           locked partial sums (`t <= 60s`), evaluated under a Poisson jump-diffusion mixture
           (`Sakuma 2026, arXiv:2603.07600`).

  2. **Futures Order-Flow Imbalance & Cash-and-Carry Basis (`FuturesOfiAndBasisEngine`)**:
     - Implements Cont, Kukanov & Stoikov (2014) + **Takahashi (2025, `arXiv:2508.06788`)**
       exponentially depth-weighted Multi-Level Order Flow Imbalance (`ML-OFI`) for CME Micro
       E-mini (`MES`, `MNQ`, `MBT`) and crypto perpetuals, plus annualized futures/perp carry.

  3. **Defined-Risk Equity Earnings VRP & Hard-to-Value PEAD (`EquityEarningsVrpAndPeadEngine`)**:
     - Captures retail lottery overpricing around corporate earnings (**Bali, Kelly & Mörke**;
       **Beckmeyer et al.**) via wing-capped **Iron Butterflies** (eliminating naked short-vol
       ruin!) alongside Post-Earnings Announcement Drift (`PEAD`) scoring.

  4. **Cross-Asset Compounding-Velocity Ranker (`CrossAssetVelocityRanker`)**:
     - Ranks opportunities across Prediction Markets, 15m Crypto, Futures, and Equities by
       **Net Daily Log-Wealth Growth Rate (`g_daily`)** given exact team bankroll and latency.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .alpha_models import ForecastAndKellyEngine, clamp_prob, std_norm_cdf
from .fastcore_bridge import create_fast_brti_bipower_kernel

_SHARED_BRTI_KERNEL = create_fast_brti_bipower_kernel()


# ══════════════════════════════════════════════════════════════════════════════
# 1. 15-MINUTE BITCOIN BINARY JUMP-BIPOWER-TWAP PRICING ENGINE (`KXBTC15M`)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class BipowerVolDecomposition:
    """Barndorff-Nielsen & Shephard (2004) continuous vs. jump variance split."""
    realized_var_per_sec: float
    bipower_cont_var_per_sec: float
    jump_var_per_sec: float
    cont_sigma_per_sqrt_sec: float
    jump_share_ratio: float


@dataclass(frozen=True)
class Btc15mPricingResult:
    """Actionable output of `Btc15mExactKernelPricer.price_15m_binary`."""
    effective_spot_usd: float
    strike_usd: float
    distance_bps: float
    seconds_remaining: float
    quarter_hour_vol_mult: float
    win_prob_yes: float
    gaussian_naive_prob_yes: float
    jump_tail_adjustment_cents: float
    net_taker_edge_yes_cents: float
    net_taker_edge_no_cents: float
    net_maker_edge_yes_cents: float
    quarter_kelly_fraction: float
    regime_verdict: str
    net_maker_edge_no_cents: float = 0.0


class Btc15mExactKernelPricer:
    """
    First-principles pricer for 15-minute Bitcoin `Up/Down` (`KXBTC15M` / Polymarket 15m)
    contracts settling on a final 60-second constituent index average.
    """

    @staticmethod
    def decompose_bipower_and_jump_vol(
        prices: Sequence[float],
        sample_interval_sec: float = 10.0,
    ) -> BipowerVolDecomposition:
        """
        Separates total Realized Variance (`RV = sum r_i^2`) into:
          * Continuous diffusive variance `RBV = (pi / 2) * (n / (n - 1)) * sum_{i=2}^n |r_i| |r_{i-1}|`
          * Discontinuous jump variance `RJ = max(0, RV - RBV)`
        Normalized to per-second log-return variance (`1 / sec`), enforcing strict positive
        finiteness on `prices` and `realized_var_per_sec >= bipower_cont_var_per_sec`.
        """
        rv_sec, cont_sec, jump_sec, cont_sig, jump_share = _SHARED_BRTI_KERNEL.decompose_prices(
            list(prices), float(sample_interval_sec)
        )
        return BipowerVolDecomposition(
            realized_var_per_sec=rv_sec,
            bipower_cont_var_per_sec=cont_sec,
            jump_var_per_sec=jump_sec,
            cont_sigma_per_sqrt_sec=cont_sig,
            jump_share_ratio=jump_share,
        )

    @staticmethod
    def stoikov_perp_spot_microprice(
        spot_bid: float,
        spot_ask: float,
        spot_bid_size: float,
        spot_ask_size: float,
        perp_mid: Optional[float] = None,
        perp_obi_signed: float = 0.0,
        perp_lead_weight: float = 0.30,
    ) -> float:
        """
        Computes lead-adjusted short-horizon fair BTC spot `S_eff`:
          1. Stoikov volume-weighted microprice on constituent spot BBO:
                 S_micro = (B * V_ask + A * V_bid) / (V_bid + V_ask)
          2. Blends short-term perpetual futures price-discovery lead (`perp_obi_signed in [-1, 1]`)
             while stripping steady-state funding basis so we never confuse carry with direction.
        """
        size_sum = float(spot_bid_size) + float(spot_ask_size)
        s_micro = (
            0.5 * (float(spot_bid) + float(spot_ask))
            if size_sum <= 1e-9
            else (float(spot_bid) * float(spot_ask_size) + float(spot_ask) * float(spot_bid_size)) / size_sum
        )
        spread = max(0.01, float(spot_ask) - float(spot_bid))

        # Perp order-book imbalance shifts fair value by up to +-0.65 half-spreads over 5-30s
        obi_clamped = max(-1.0, min(1.0, float(perp_obi_signed)))
        obi_shift = 0.65 * 0.5 * spread * obi_clamped

        if perp_mid is None or perp_mid <= 0.0:
            return round(s_micro + obi_shift, 4)

        # Cap raw perp-spot basis contribution to +-4 bps so funding carry doesn't bias spot
        raw_basis = float(perp_mid) - s_micro
        capped_basis = max(-0.0004 * s_micro, min(0.0004 * s_micro, raw_basis))
        w = max(0.0, min(0.60, float(perp_lead_weight)))
        return round(s_micro + w * capped_basis + obi_shift, 4)

    @staticmethod
    def quarter_hour_clock_vol_multiplier(minute_in_hour: float) -> float:
        """
        Kim & Hansen (2026, `arXiv:2607.09426`, *The Quarter-Hour Effect*) periodic
        volatility multiplier capturing algorithmic execution surges around `:00, :15, :30, :45`.
        """
        phase = float(minute_in_hour) % 15.0
        dist_to_boundary = min(phase, 15.0 - phase)
        # Algorithmic TWAP/VWAP participation elevates variance ~35% inside +-1.5m of quarter-hour marks
        return round(1.0 + 0.35 * math.exp(-((dist_to_boundary / 1.25) ** 2)), 4)

    @staticmethod
    def bucket_ticks_1hz(
        ticks: Sequence[Tuple[int, float]],
        max_seconds: int = 60,
    ) -> List[float]:
        """
        Groups `(ts_ns, price)` constituent ticks into integer-second buckets
        (`ts_ns // 1_000_000_000`), keeping the latest print per second in chronological
        order up to `max_seconds` (mapping 10Hz feeds onto the 60-second BRTI TWAP grid).
        """
        if max_seconds <= 0 or not ticks:
            return []
        buckets: Dict[int, Tuple[int, float]] = {}
        for ts_ns, px in ticks:
            ts_int = int(ts_ns)
            sec = ts_int // 1_000_000_000
            prev = buckets.get(sec)
            if prev is None or ts_int >= prev[0]:
                buckets[sec] = (ts_int, float(px))
        ordered = [buckets[sec][1] for sec in sorted(buckets.keys())]
        return ordered[-max_seconds:]

    @classmethod
    def price_15m_binary(
        cls,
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
    ) -> Btc15mPricingResult:
        """
        Computes exact `P(TWAP_60s >= K)` under a Poisson jump-diffusion + 60-second
        arithmetic-average settlement kernel:
          * Pre-window (`seconds_remaining > 60`):
            Diffusive variance of the future 60-second average equals
            `(seconds_remaining - 60) * sigma^2 + (60 * 61 * 121) / (6 * 60^2) * sigma^2`
            (`~ 20.5s` inside the final 60s instead of `60s` — a `3x` variance reduction!).
          * In-window (`seconds_remaining <= 60`):
            Uses exact already-realized `locked_twap_prints` partial sum + residual bridge.
          * Mixes over `k = 0..4` Poisson liquidation jumps (`Sakuma 2026` short-tenor jump correction).
        """
        (
            s_eff,
            k_strike,
            dist_bps,
            sec_rem,
            qh_mult,
            p_yes,
            p_gauss,
            jump_adj_c,
            edge_taker_yes_c,
            edge_taker_no_c,
            edge_maker_yes_c,
            edge_maker_no_c,
            best_kelly,
            verdict,
        ) = _SHARED_BRTI_KERNEL.price_15m_binary(
            float(spot_bid),
            float(spot_ask),
            float(spot_bid_size),
            float(spot_ask_size),
            float(strike_usd),
            float(seconds_remaining),
            float(cont_sigma_per_sqrt_sec),
            float(kalshi_yes_ask_cents),
            float(kalshi_no_ask_cents),
            float(perp_mid) if perp_mid is not None else None,
            float(perp_obi_signed),
            float(jump_intensity_per_min),
            float(jump_mean_bps),
            float(jump_std_bps),
            list(locked_twap_prints) if locked_twap_prints is not None else None,
            float(minute_in_hour),
            bool(tie_resolves_yes),
            str(venue),
            float(poly_fee_rate),
            float(poly_maker_rebate_bps),
            float(adverse_selection_bps),
            0.30,
            False,
        )

        return Btc15mPricingResult(
            effective_spot_usd=s_eff,
            strike_usd=k_strike,
            distance_bps=dist_bps,
            seconds_remaining=sec_rem,
            quarter_hour_vol_mult=qh_mult,
            win_prob_yes=p_yes,
            gaussian_naive_prob_yes=p_gauss,
            jump_tail_adjustment_cents=jump_adj_c,
            net_taker_edge_yes_cents=edge_taker_yes_c,
            net_taker_edge_no_cents=edge_taker_no_c,
            net_maker_edge_yes_cents=edge_maker_yes_c,
            quarter_kelly_fraction=best_kelly,
            regime_verdict=verdict,
            net_maker_edge_no_cents=edge_maker_no_c,
        )

    @classmethod
    def compare_kalshi_vs_polymarket_15m(
        cls,
        spot_bid: float = 95_015.0,
        spot_ask: float = 95_019.0,
        spot_bid_size: float = 4.5,
        spot_ask_size: float = 3.5,
        strike_usd: float = 95_000.0,
        seconds_remaining_early: float = 420.0,
        seconds_remaining_twap: float = 15.0,
        cont_sigma_per_sqrt_sec: float = 0.00012,
        kalshi_yes_ask_cents: float = 51.0,
        kalshi_no_ask_cents: float = 51.0,
        poly_yes_ask_cents: float = 51.0,
        poly_no_ask_cents: float = 51.0,
        poly_fee_rate: float = 0.05,
        poly_maker_rebate_bps: float = 8.0,
        taker_adverse_selection_bps: float = 85.0,
        maker_adverse_selection_bps: float = 25.0,
        locked_twap_prints: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """
        Side-by-side 15m crypto microstructure comparison:
          1. Kalshi naive taker (`0.07 * p * (1 - p)` = 1.75c at 50c + latency AS)
          2. Polymarket naive taker (`0.05 * p * (1 - p)` = 1.25c at 50c + latency AS)
          3. Kalshi maker + 60s BRTI TWAP partial-sum lock-in
          4. Polymarket maker (`$0.00` protocol fee + pooled taker-fee rebate)
        """
        k_taker = cls.price_15m_binary(
            spot_bid=spot_bid,
            spot_ask=spot_ask,
            spot_bid_size=spot_bid_size,
            spot_ask_size=spot_ask_size,
            strike_usd=strike_usd,
            seconds_remaining=seconds_remaining_early,
            cont_sigma_per_sqrt_sec=cont_sigma_per_sqrt_sec,
            kalshi_yes_ask_cents=kalshi_yes_ask_cents,
            kalshi_no_ask_cents=kalshi_no_ask_cents,
            venue="kalshi",
            adverse_selection_bps=taker_adverse_selection_bps,
        )
        p_taker = cls.price_15m_binary(
            spot_bid=spot_bid,
            spot_ask=spot_ask,
            spot_bid_size=spot_bid_size,
            spot_ask_size=spot_ask_size,
            strike_usd=strike_usd,
            seconds_remaining=seconds_remaining_early,
            cont_sigma_per_sqrt_sec=cont_sigma_per_sqrt_sec,
            kalshi_yes_ask_cents=poly_yes_ask_cents,
            kalshi_no_ask_cents=poly_no_ask_cents,
            venue="polymarket",
            poly_fee_rate=poly_fee_rate,
            poly_maker_rebate_bps=poly_maker_rebate_bps,
            adverse_selection_bps=taker_adverse_selection_bps,
        )
        twap_prints = (
            list(locked_twap_prints)
            if locked_twap_prints is not None
            else [float(strike_usd) + 120.0] * 45
        )
        k_twap = cls.price_15m_binary(
            spot_bid=float(strike_usd) - 35.0,
            spot_ask=float(strike_usd) - 30.0,
            spot_bid_size=spot_bid_size,
            spot_ask_size=spot_ask_size,
            strike_usd=strike_usd,
            seconds_remaining=seconds_remaining_twap,
            cont_sigma_per_sqrt_sec=cont_sigma_per_sqrt_sec,
            kalshi_yes_ask_cents=55.0,
            kalshi_no_ask_cents=47.0,
            locked_twap_prints=twap_prints,
            venue="kalshi",
            adverse_selection_bps=maker_adverse_selection_bps,
        )
        p_maker = cls.price_15m_binary(
            spot_bid=spot_bid,
            spot_ask=spot_ask,
            spot_bid_size=spot_bid_size,
            spot_ask_size=spot_ask_size,
            strike_usd=strike_usd,
            seconds_remaining=seconds_remaining_early,
            cont_sigma_per_sqrt_sec=cont_sigma_per_sqrt_sec,
            kalshi_yes_ask_cents=poly_yes_ask_cents,
            kalshi_no_ask_cents=poly_no_ask_cents,
            venue="polymarket",
            poly_fee_rate=poly_fee_rate,
            poly_maker_rebate_bps=poly_maker_rebate_bps,
            adverse_selection_bps=maker_adverse_selection_bps,
        )

        def _row(label: str, res: Btc15mPricingResult, fee_50c_c: float, as_bps: float, is_maker: bool) -> Dict[str, Any]:
            edge_c = res.net_maker_edge_yes_cents if is_maker else res.net_taker_edge_yes_cents
            return {
                "profile": label,
                "win_prob_yes": res.win_prob_yes,
                "fee_at_50c_cents": round(fee_50c_c, 4),
                "adverse_selection_bps": round(as_bps, 1),
                "net_edge_cents": round(edge_c, 3),
                "net_taker_edge_yes_cents": res.net_taker_edge_yes_cents,
                "net_maker_edge_yes_cents": res.net_maker_edge_yes_cents,
                "regime_verdict": res.regime_verdict,
                "result": res,
            }

        return {
            "kalshi_naive_taker": _row("Kalshi Naive Taker (0.07)", k_taker, 1.75, taker_adverse_selection_bps, False),
            "polymarket_naive_taker": _row(
                f"Polymarket Naive Taker ({poly_fee_rate:.2f})",
                p_taker,
                poly_fee_rate * 25.0,
                taker_adverse_selection_bps,
                False,
            ),
            "kalshi_maker_twap": _row("Kalshi Maker + 60s BRTI TWAP", k_twap, 0.4375, maker_adverse_selection_bps, True),
            "polymarket_maker_rebate": _row(
                f"Polymarket Maker + {poly_maker_rebate_bps:.0f}bps Rebate",
                p_maker,
                0.0,
                maker_adverse_selection_bps,
                True,
            ),
            "verdict": (
                "Dynamic variance fees (1.75c Kalshi / 1.25c Poly @ 50c) + adverse selection "
                "render naive mid-window 15m taking negative-EV; edge survives via Polymarket "
                "0% maker rebates and Kalshi final-60s BRTI TWAP partial-sum lock-in."
            ),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. FUTURES MULTI-LEVEL ORDER FLOW IMBALANCE (`ML-OFI`) & BASIS ENGINE
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class FuturesBasisCarryEvaluation:
    """Annualized CME / Perpetual cash-and-carry yield net of round-trip friction."""
    spot_price: float
    futures_price: float
    days_to_expiry: float
    raw_basis_pct: float
    gross_annualized_yield_pct: float
    net_annualized_yield_over_rf_pct: float
    actionable_carry: bool

    @property
    def net_annualized_yield_Over_rf_pct(self) -> float:
        """Backward-compatible property alias for legacy capitalized attribute name."""
        return self.net_annualized_yield_over_rf_pct


class FuturesOfiAndBasisEngine:
    """
    Order-book microstructure & basis analytics for CME Micro Futures (`MES`, `MNQ`, `MBT`)
    and crypto perpetuals (`Cont, Kukanov & Stoikov 2014`; `Takahashi 2025, arXiv:2508.06788`;
    `Kim & Hansen 2026, arXiv:2607.09426`).
    """

    @staticmethod
    def multi_level_ofi(
        prev_bids: Sequence[Tuple[float, float]],
        prev_asks: Sequence[Tuple[float, float]],
        curr_bids: Sequence[Tuple[float, float]],
        curr_asks: Sequence[Tuple[float, float]],
        decay_alpha: float = 0.50,
    ) -> float:
        """
        Computes normalized, exponentially depth-weighted Multi-Level Order Flow Imbalance
        `ML_OFI in [-1.0, +1.0]` across up to `K` book levels:
          * Bid flow at level `m`: `+q_curr` if `P_curr > P_prev`, `q_curr - q_prev` if `==`, `-q_prev` if `<`
          * Ask flow at level `m`: `-q_prev` if `P_curr > P_prev`, `q_curr - q_prev` if `==`, `+q_curr` if `<`
          * `OFI_m = e_bid_m - e_ask_m`, weighted by `exp(-decay_alpha * m)` and normalized by average depth.
        """
        k = min(len(prev_bids), len(prev_asks), len(curr_bids), len(curr_asks))
        if k == 0:
            return 0.0

        weighted_ofi = 0.0
        weighted_depth = 0.0
        for m in range(k):
            w = math.exp(-float(decay_alpha) * float(m))
            pb0, qb0 = float(prev_bids[m][0]), float(prev_bids[m][1])
            pb1, qb1 = float(curr_bids[m][0]), float(curr_bids[m][1])
            if pb1 > pb0 + 1e-9:
                e_bid = qb1
            elif abs(pb1 - pb0) <= 1e-9:
                e_bid = qb1 - qb0
            else:
                e_bid = -qb0

            pa0, qa0 = float(prev_asks[m][0]), float(prev_asks[m][1])
            pa1, qa1 = float(curr_asks[m][0]), float(curr_asks[m][1])
            if pa1 > pa0 + 1e-9:
                e_ask = -qa0
            elif abs(pa1 - pa0) <= 1e-9:
                e_ask = qa1 - qa0
            else:
                e_ask = qa1

            ofi_m = e_bid - e_ask
            avg_q = 0.25 * (qb0 + qb1 + qa0 + qa1)
            weighted_ofi += w * ofi_m
            weighted_depth += w * max(1e-6, avg_q)

        return round(max(-1.0, min(1.0, weighted_ofi / max(1e-6, weighted_depth))), 6)

    @staticmethod
    def evaluate_cash_and_carry_basis(
        spot_price: float,
        futures_price: float,
        days_to_expiry: float,
        risk_free_rate_annual: float = 0.045,
        roundtrip_fees_and_slippage_bps: float = 12.0,
        margin_haircut_mult: float = 1.25,
    ) -> FuturesBasisCarryEvaluation:
        """
        Evaluates delta-neutral spot-long / futures-short basis carry (`CME MBT` vs. spot BTC/IBIT),
        penalizing round-trip fees and variation-margin buffer (`margin_haircut_mult`).
        """
        s = max(1e-6, float(spot_price))
        f = max(1e-6, float(futures_price))
        d = max(0.5, float(days_to_expiry))

        raw_basis = (f - s) / s
        fee_frac = float(roundtrip_fees_and_slippage_bps) / 10_000.0
        net_cycle_return = (raw_basis - fee_frac) / max(1.0, float(margin_haircut_mult))
        gross_apy = raw_basis * (365.0 / d)
        net_excess_apy = net_cycle_return * (365.0 / d) - float(risk_free_rate_annual)

        return FuturesBasisCarryEvaluation(
            spot_price=round(s, 4),
            futures_price=round(f, 4),
            days_to_expiry=d,
            raw_basis_pct=round(raw_basis * 100.0, 4),
            gross_annualized_yield_pct=round(gross_apy * 100.0, 2),
            net_annualized_yield_over_rf_pct=round(net_excess_apy * 100.0, 2),
            actionable_carry=(net_excess_apy >= 0.04),  # >= +400 bps net over T-bills
        )


# ══════════════════════════════════════════════════════════════════════════════
# 3. EQUITY DEFINED-RISK EARNINGS VRP & HARD-TO-VALUE PEAD ENGINE
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class DefinedRiskEarningsIronFly:
    """
    Wing-capped short-volatility structure harvesting single-stock Earnings IV Crush
    with strictly bounded max loss (`wing_width_usd - net_credit_usd`).
    """
    implied_move_pct: float
    historical_realized_move_pct: float
    vrp_ratio: float
    net_credit_per_share_usd: float
    max_loss_per_share_usd: float
    expected_pnl_per_share_usd: float
    expected_return_on_risk_pct: float
    verdict: str


class EquityEarningsVrpAndPeadEngine:
    """
    Models the two highest-Sharpe small-account equity/options anomalies documented in
    2024–2026 empirical literature (`Bali, Kelly & Mörke`; `Beckmeyer et al.`):
      1. **Defined-Risk Earnings Variance Risk Premium (`Iron Butterfly`)**:
         Retail lottery demand inflates ATM straddle implied moves above realized jumps;
         buying protective OTM wings caps tail blowups (`max_loss = W - C`) so a single
         Biotech/AI 25% gap cannot wipe out the account.
      2. **Hard-to-Value Post-Earnings Announcement Drift (`PEAD`)**:
         High-retail, low-analyst-coverage earnings surprises underreact at the open and
         drift in the direction of `SUE` + transcript guidance over days `1..10`.
    """

    @staticmethod
    def evaluate_earnings_iron_fly(
        spot_price: float,
        atm_straddle_credit_usd: float,
        wing_width_pct: float,
        wing_strangle_debit_usd: float,
        historical_abs_moves_pct: Sequence[float],
        slippage_and_comm_per_share_usd: float = 0.08,
    ) -> DefinedRiskEarningsIronFly:
        """
        Integrates exact Iron Butterfly payoff `C_net - min(W, |Delta_S|)` across empirical
        past earnings move realizations (plus a synthetic `1.75x` tail stress observation so
        small sample histories never understate fat tails!).
        """
        s = float(spot_price)
        w_pct = float(wing_width_pct)
        atm_cred = float(atm_straddle_credit_usd)
        wing_deb = float(wing_strangle_debit_usd)
        slip = float(slippage_and_comm_per_share_usd)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError("spot_price must be finite and > 0")
        if not math.isfinite(w_pct) or w_pct <= 0.0:
            raise ValueError("wing_width_pct must be finite and > 0")
        if (
            not math.isfinite(atm_cred)
            or atm_cred < 0.0
            or not math.isfinite(wing_deb)
            or wing_deb < 0.0
            or not math.isfinite(slip)
            or slip < 0.0
        ):
            raise ValueError(
                "atm_straddle_credit_usd, wing_strangle_debit_usd, and slippage must be finite and >= 0"
            )
        if not historical_abs_moves_pct:
            raise ValueError("Provide >= 1 historical earnings move percentage")
        clean_moves = [float(x) for x in historical_abs_moves_pct]
        if any(not math.isfinite(x) for x in clean_moves):
            raise ValueError("historical_abs_moves_pct must contain only finite floats")

        imp_move_pct = (atm_cred / s) * 100.0
        hist_mean_pct = sum(abs(x) for x in clean_moves) / float(len(clean_moves))
        vrp_ratio = imp_move_pct / max(0.1, hist_mean_pct)

        wing_usd = s * (w_pct / 100.0)
        net_credit = atm_cred - wing_deb - slip
        if net_credit >= wing_usd:
            return DefinedRiskEarningsIronFly(
                implied_move_pct=round(imp_move_pct, 2),
                historical_realized_move_pct=round(hist_mean_pct, 2),
                vrp_ratio=round(vrp_ratio, 3),
                net_credit_per_share_usd=round(net_credit, 4),
                max_loss_per_share_usd=0.0,
                expected_pnl_per_share_usd=round(net_credit - wing_usd, 4),
                expected_return_on_risk_pct=0.0,
                verdict="PASS_STALE_OR_CROSSED_CHAIN",
            )
        max_loss = max(0.01, wing_usd - net_credit)

        # Augment empirical sample with a conservative 1.75x worst-case jump stress scenario
        sample_pcts = [abs(x) for x in clean_moves] + [1.75 * max(abs(x) for x in clean_moves)]
        payoffs: List[float] = []
        for mv_pct in sample_pcts:
            move_usd = s * (mv_pct / 100.0)
            intrinsic_payout = min(wing_usd, move_usd)
            payoffs.append(net_credit - intrinsic_payout)

        exp_pnl = sum(payoffs) / float(len(payoffs))
        ror_pct = (exp_pnl / max_loss) * 100.0

        if vrp_ratio >= 1.25 and ror_pct >= 8.0 and net_credit > 0.25 * wing_usd:
            verdict = "TRADE_DEFINED_RISK_IRON_FLY"
        else:
            verdict = "PASS_INSUFFICIENT_VRP_CUSHION"

        return DefinedRiskEarningsIronFly(
            implied_move_pct=round(imp_move_pct, 2),
            historical_realized_move_pct=round(hist_mean_pct, 2),
            vrp_ratio=round(vrp_ratio, 3),
            net_credit_per_share_usd=round(net_credit, 4),
            max_loss_per_share_usd=round(max_loss, 4),
            expected_pnl_per_share_usd=round(exp_pnl, 4),
            expected_return_on_risk_pct=round(ror_pct, 2),
            verdict=verdict,
        )

    @staticmethod
    def score_pead_continuation_bps(
        sue_z_score: float,
        opening_gap_pct: float,
        transcript_guidance_score: float,
        analyst_coverage_count: int = 5,
    ) -> float:
        """
        Estimates expected 5-day post-earnings drift (`bps`) after the opening auction:
        Strongest when `|SUE| >= 2.0`, transcript guidance confirms `SUE`, analyst coverage
        is thin (`<= 6`), and the opening gap has not already exhausted the historical surprise multiple.
        """
        if sue_z_score * transcript_guidance_score < 0.0:
            # Guidance contradicts headline EPS beat/miss -> classic reversal trap!
            return 0.0
        scarcity_mult = 1.0 / math.sqrt(max(1.0, float(analyst_coverage_count) / 3.0))
        expected_full_move_pct = 2.4 * sue_z_score * scarcity_mult + 1.5 * transcript_guidance_score
        unpriced_gap_pct = expected_full_move_pct - opening_gap_pct
        if sue_z_score > 0 and unpriced_gap_pct <= 0.0:
            return 0.0
        if sue_z_score < 0 and unpriced_gap_pct >= 0.0:
            return 0.0
        return round(0.45 * unpriced_gap_pct * 100.0, 1)


# ══════════════════════════════════════════════════════════════════════════════
# 4. CROSS-ASSET COMPOUNDING-VELOCITY RANKER ("WHERE TO START AT BANKROLL W")
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class AssetPlaybookSpec:
    """Cross-market strategy archetype parameterized by edge, turnover, capacity, and minimum capital."""
    code: str
    asset_class: str
    title: str
    min_capital_usd: float
    capacity_ceiling_usd: float
    net_edge_per_turn_pct: float
    win_std_per_turn_pct: float
    turns_per_year: float
    hft_competition_intensity: str     # 'LOW_UNCROWDED', 'MEDIUM', 'EXTREME_COLO'


@dataclass(frozen=True)
class RankedPlaybookVerdict:
    spec: AssetPlaybookSpec
    eligible_at_bankroll: bool
    deployable_capital_usd: float
    expected_annual_dollar_pnl: float
    risk_adj_annual_cagr_pct: float
    rank_rationale: str


CROSS_ASSET_PLAYBOOKS: Tuple[AssetPlaybookSpec, ...] = (
    AssetPlaybookSpec(
        code="KALSHI_NICHE_PODS_S1_S4",
        asset_class="PREDICTION_MARKETS",
        title="Kalshi Niche Pods (Counters, Earnings NO-Maker, ASOS Weather, Nov-Jan NCAAB)",
        min_capital_usd=750.0,
        capacity_ceiling_usd=28_000.0,
        net_edge_per_turn_pct=4.8,
        win_std_per_turn_pct=38.0,
        turns_per_year=240.0,
        hft_competition_intensity="LOW_UNCROWDED",
    ),
    AssetPlaybookSpec(
        code="BTC_15M_LEAD_AND_TWAP_BRIDGE",
        asset_class="CRYPTO_15M_BINARIES",
        title="15m BTC (`KXBTC15M`) Min 8-14 Bipower/Microprice Lead + Final-60s TWAP Lock-In",
        min_capital_usd=1_000.0,
        capacity_ceiling_usd=45_000.0,
        net_edge_per_turn_pct=3.1,
        win_std_per_turn_pct=34.0,
        turns_per_year=320.0,
        hft_competition_intensity="MEDIUM",
    ),
    AssetPlaybookSpec(
        code="EQUITY_EARNINGS_IRON_FLY_PEAD",
        asset_class="EQUITIES_AND_OPTIONS",
        title="Defined-Risk Earnings IV-Crush Iron Butterflies + Low-Coverage Transcript PEAD",
        min_capital_usd=5_000.0,
        capacity_ceiling_usd=350_000.0,
        net_edge_per_turn_pct=6.5,
        win_std_per_turn_pct=42.0,
        turns_per_year=52.0,
        hft_competition_intensity="MEDIUM",
    ),
    AssetPlaybookSpec(
        code="CME_MICRO_FUTURES_QH_OFI_BASIS",
        asset_class="REGULATED_FUTURES",
        title="CME Micro Futures (`MBT`/`MES`/`ZQ`) Quarter-Hour OFI + Cash-and-Carry Basis",
        min_capital_usd=10_000.0,
        capacity_ceiling_usd=2_500_000.0,
        net_edge_per_turn_pct=0.85,
        win_std_per_turn_pct=11.0,
        turns_per_year=180.0,
        hft_competition_intensity="MEDIUM",
    ),
    AssetPlaybookSpec(
        code="COLO_0MS_MACRO_AND_NBA_TAKER",
        asset_class="HFT_TRAP",
        title="0ms CPI/FOMC Wire Sniping & Mainline NBA Taker Arb (SIG / Citadel Turf)",
        min_capital_usd=250_000.0,
        capacity_ceiling_usd=50_000_000.0,
        net_edge_per_turn_pct=-1.4,
        win_std_per_turn_pct=45.0,
        turns_per_year=400.0,
        hft_competition_intensity="EXTREME_COLO",
    ),
)


class CrossAssetVelocityRanker:
    """
    Ranks all 5 cross-market playbooks for a specific liquid bankroll `bankroll_usd`
    by Quarter-Kelly risk-adjusted compounding velocity (`CAGR`), accounting for both
    minimum margin gates (e.g., PDT / options / futures margin) and capacity saturation.
    """

    @staticmethod
    def rank_for_bankroll(
        bankroll_usd: float,
        playbooks: Sequence[AssetPlaybookSpec] = CROSS_ASSET_PLAYBOOKS,
    ) -> List[RankedPlaybookVerdict]:
        w = max(100.0, float(bankroll_usd))
        results: List[RankedPlaybookVerdict] = []

        for pb in playbooks:
            if pb.net_edge_per_turn_pct <= 0.0:
                results.append(
                    RankedPlaybookVerdict(
                        spec=pb,
                        eligible_at_bankroll=False,
                        deployable_capital_usd=0.0,
                        expected_annual_dollar_pnl=0.0,
                        risk_adj_annual_cagr_pct=0.0,
                        rank_rationale="AVOID: Negative-EV latency war dominated by co-located HFT desks (SIG/Jump).",
                    )
                )
                continue

            if w < pb.min_capital_usd:
                results.append(
                    RankedPlaybookVerdict(
                        spec=pb,
                        eligible_at_bankroll=False,
                        deployable_capital_usd=0.0,
                        expected_annual_dollar_pnl=0.0,
                        risk_adj_annual_cagr_pct=0.0,
                        rank_rationale=f"LOCKED: Requires >= ${pb.min_capital_usd:,.0f} margin/account floor.",
                    )
                )
                continue

            deployable = min(0.65 * w, pb.capacity_ceiling_usd)
            mu = pb.net_edge_per_turn_pct / 100.0
            sig = max(0.01, pb.win_std_per_turn_pct / 100.0)
            # Quarter-Kelly fraction per turn capped at 12% of deployable pool
            f_qkelly = min(0.12, 0.25 * (mu / (sig * sig)))
            alpha = deployable / w
            f_eff = alpha * f_qkelly
            stake_per_turn = deployable * f_qkelly
            ann_pnl = pb.turns_per_year * stake_per_turn * mu
            log_growth_per_turn = f_eff * mu - 0.5 * (f_qkelly ** 2) * (alpha ** 2) * (sig ** 2)
            g_annual = pb.turns_per_year * log_growth_per_turn
            eff_cagr_pct = (math.exp(min(15.0, g_annual)) - 1.0) * 100.0

            sat_note = (
                "Saturated at niche capacity ceiling — route overflow to next tier"
                if 0.65 * w > pb.capacity_ceiling_usd
                else "Sweet-spot compounding (below Kyle capacity ceiling)"
            )
            results.append(
                RankedPlaybookVerdict(
                    spec=pb,
                    eligible_at_bankroll=True,
                    deployable_capital_usd=round(deployable, 2),
                    expected_annual_dollar_pnl=round(ann_pnl, 2),
                    risk_adj_annual_cagr_pct=round(eff_cagr_pct, 2),
                    rank_rationale=f"ACTIVE ({pb.hft_competition_intensity}): {sat_note}",
                )
            )

        results.sort(
            key=lambda r: (r.eligible_at_bankroll, r.risk_adj_annual_cagr_pct, r.expected_annual_dollar_pnl),
            reverse=True,
        )
        return results


# ══════════════════════════════════════════════════════════════════════════════
# 5. BANKROLL-TIER EDGE DECOMPOSITION & OPTIMAL STARTING STRATEGY ENGINE
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class BankrollTierSpec:
    """Capital-tier specification encoding regulatory PDT & margin eligibility gates."""
    tier_name: str
    bankroll_usd: float
    is_pdt_eligible: bool
    futures_margin_eligible: bool
    description: str = ""


@dataclass(frozen=True)
class StrategyEdgeDecomposition:
    """
    Full fee-, spread-, slippage-, and adverse-selection-adjusted edge decomposition
    for one strategy at a specific bankroll tier (`net = gross - fee - spread - slip - as`).
    """
    strategy_id: str
    strategy_name: str
    venue_asset_class: str
    tier_name: str
    bankroll_usd: float
    required_pool_usd: float
    capacity_ceiling_usd: float
    gross_edge_bps: float
    fee_bps: float
    half_spread_bps: float
    slippage_bps: float
    adverse_selection_bps: float
    net_edge_bps: float
    expected_monthly_return_pct: float
    expected_cagr_pct: float
    mdd_95_pct: float
    mdd_99_pct: float
    eligible: bool
    sig_exposure: str
    starting_rank: int
    rationale: str


@dataclass(frozen=True)
class _TierStrategyTemplate:
    """Internal model-calibrated strategy prior template for cross-tier edge decomposition."""
    strategy_id: str
    strategy_name: str
    venue_asset_class: str
    required_pool_usd: float
    capacity_ceiling_usd: float
    gross_edge_bps: float
    fee_bps: float
    half_spread_bps: float
    base_slippage_bps: float
    adverse_selection_bps: float
    win_std_pct: float
    turns_per_year: float
    sig_exposure: str
    requires_pdt: bool = False
    requires_futures_margin: bool = False
    is_delta_neutral: bool = False
    edge_thesis: str = ""


DEFAULT_BANKROLL_TIERS: Tuple[BankrollTierSpec, ...] = (
    BankrollTierSpec(
        tier_name="Small Retail ($2,500)",
        bankroll_usd=2_500.0,
        is_pdt_eligible=False,
        futures_margin_eligible=True,
        description="Below $25k FINRA PDT equity floor; optimal in uncrowded Kalshi/Poly niche & 15m maker pods.",
    ),
    BankrollTierSpec(
        tier_name="Mid Pod ($15,000)",
        bankroll_usd=15_000.0,
        is_pdt_eligible=False,
        futures_margin_eligible=True,
        description="Unlocks CME micro futures OFI & cash-and-carry basis; still gated by $25k US equity PDT floor.",
    ),
    BankrollTierSpec(
        tier_name="Larger Liquidity Pool ($100,000)",
        bankroll_usd=100_000.0,
        is_pdt_eligible=True,
        futures_margin_eligible=True,
        description="Clears $25k PDT gate; niche PM pods hit Kyle-depth ceilings so overflow routes to Equities VRP/PEAD & CME Futures.",
    ),
)


_TIER_STRATEGY_TEMPLATES: Tuple[_TierStrategyTemplate, ...] = (
    _TierStrategyTemplate(
        strategy_id="KALSHI_NICHE_MAKER",
        strategy_name="Niche Maker / Calibration (Counters, Earnings NO, NCAAB Portal)",
        venue_asset_class="Prediction Markets (Kalshi / Polymarket)",
        required_pool_usd=750.0,
        capacity_ceiling_usd=28_000.0,
        gross_edge_bps=620.0,
        fee_bps=45.0,
        half_spread_bps=35.0,
        base_slippage_bps=18.0,
        adverse_selection_bps=42.0,
        win_std_pct=36.0,
        turns_per_year=240.0,
        sig_exposure="LOW_UNCROWDED",
        edge_thesis="Sub-$30k Kyle ceiling sits below institutional HFT pod overhead (~$300k/yr); passive NO/maker posting harvests retail salience & calibration edge.",
    ),
    _TierStrategyTemplate(
        strategy_id="WEATHER_ASOS_EMOS",
        strategy_name="Weather / ASOS Running-Max & EMOS+ Calibration",
        venue_asset_class="Prediction Markets (Kalshi Weather)",
        required_pool_usd=1_000.0,
        capacity_ceiling_usd=22_000.0,
        gross_edge_bps=540.0,
        fee_bps=55.0,
        half_spread_bps=40.0,
        base_slippage_bps=22.0,
        adverse_selection_bps=38.0,
        win_std_pct=38.0,
        turns_per_year=200.0,
        sig_exposure="LOW_UNCROWDED",
        edge_thesis="Zero-lookahead FAA/NWS ASOS METAR running-high truncation + Gneiting EMOS+ calibration with minimal HFT competition.",
    ),
    _TierStrategyTemplate(
        strategy_id="CRYPTO_15M_MAKER_TWAP",
        strategy_name="15m Crypto Maker + 60s BRTI TWAP Lock-In",
        venue_asset_class="Crypto 15m Binaries (Kalshi / Polymarket)",
        required_pool_usd=1_000.0,
        capacity_ceiling_usd=45_000.0,
        gross_edge_bps=440.0,
        fee_bps=20.0,
        half_spread_bps=25.0,
        base_slippage_bps=20.0,
        adverse_selection_bps=65.0,
        win_std_pct=34.0,
        turns_per_year=320.0,
        sig_exposure="MODERATE_TOXICITY_MANAGED",
        edge_thesis="Avoids 50c taker fee trap (1.75c Kalshi / 1.25c Poly) by quoting post-only with rebates and locking in final-60s BRTI partial sums.",
    ),
    _TierStrategyTemplate(
        strategy_id="PARLAY_COMBO_NEGRISK",
        strategy_name="Parlay / Combo RFQ Maker & NegRisk convertPositions",
        venue_asset_class="Combinatorial / Multi-Leg Markets",
        required_pool_usd=2_000.0,
        capacity_ceiling_usd=35_000.0,
        gross_edge_bps=480.0,
        fee_bps=50.0,
        half_spread_bps=45.0,
        base_slippage_bps=30.0,
        adverse_selection_bps=75.0,
        win_std_pct=40.0,
        turns_per_year=180.0,
        sig_exposure="LOW_TO_MODERATE",
        edge_thesis="Student-t copula pricing captures correlated same-game mispricing while Kalshi 50% combo maker discount + CLIFF rebate cuts fee drag.",
    ),
    _TierStrategyTemplate(
        strategy_id="CME_MICRO_FUTURES_OFI",
        strategy_name="CME Micro Futures (MES/MNQ/MBT) ML-OFI & Intraday Momentum",
        venue_asset_class="Regulated Futures (CME Micros)",
        required_pool_usd=5_000.0,
        capacity_ceiling_usd=1_500_000.0,
        gross_edge_bps=125.0,
        fee_bps=6.0,
        half_spread_bps=10.0,
        base_slippage_bps=9.0,
        adverse_selection_bps=18.0,
        win_std_pct=12.0,
        turns_per_year=220.0,
        sig_exposure="MODERATE_QUEUE_MANAGED",
        requires_futures_margin=True,
        edge_thesis="Quarter-hour institutional rebalancing & multi-level OFI on regulated CME micros with deep order books and zero PDT cap.",
    ),
    _TierStrategyTemplate(
        strategy_id="CASH_AND_CARRY_BASIS",
        strategy_name="CME MBT / Spot Cash-and-Carry Basis",
        venue_asset_class="Regulated Futures / Spot Basis",
        required_pool_usd=15_000.0,
        capacity_ceiling_usd=2_500_000.0,
        gross_edge_bps=185.0,
        fee_bps=8.0,
        half_spread_bps=6.0,
        base_slippage_bps=8.0,
        adverse_selection_bps=6.0,
        win_std_pct=3.5,
        turns_per_year=12.0,
        sig_exposure="LOW_DELTA_NEUTRAL",
        requires_futures_margin=True,
        is_delta_neutral=True,
        edge_thesis="Delta-neutral CME MBT vs. spot/IBIT basis capture; low directional variance and multi-million dollar institutional capacity.",
    ),
    _TierStrategyTemplate(
        strategy_id="EQUITY_EARNINGS_VRP_PEAD",
        strategy_name="Defined-Risk Equity Earnings Iron Fly (VRP) & PEAD",
        venue_asset_class="US Equities & Options",
        required_pool_usd=25_000.0,
        capacity_ceiling_usd=500_000.0,
        gross_edge_bps=780.0,
        fee_bps=18.0,
        half_spread_bps=45.0,
        base_slippage_bps=35.0,
        adverse_selection_bps=40.0,
        win_std_pct=38.0,
        turns_per_year=65.0,
        sig_exposure="MODERATE_FUNDAMENTAL",
        requires_pdt=True,
        edge_thesis="Harvests retail earnings lottery overpricing via wing-capped iron butterflies + low-coverage PEAD drift once $25k FINRA PDT clears.",
    ),
    _TierStrategyTemplate(
        strategy_id="MACRO_MAINLINE_TAKER_VS_SIG",
        strategy_name="Macro / Mainline Sports & 15m Taker vs SIG/Jump",
        venue_asset_class="HFT Latency Trap (Cross-Venue)",
        required_pool_usd=250_000.0,
        capacity_ceiling_usd=50_000_000.0,
        gross_edge_bps=220.0,
        fee_bps=175.0,
        half_spread_bps=50.0,
        base_slippage_bps=40.0,
        adverse_selection_bps=125.0,
        win_std_pct=45.0,
        turns_per_year=400.0,
        sig_exposure="EXTREME_UNWINNABLE",
        edge_thesis="Co-located HFT desks (SIG/Citadel/Jump) pick off stale quotes in milliseconds; quadratic taker fees + toxic adverse selection yield negative net EV.",
    ),
)


class BankrollTierComparisonEngine:
    """
    Compares 8 prediction-market, crypto, futures, and equity strategies across bankroll
    tiers (`$2.5k`, `$15k`, `$100k`) with exact additive friction decomposition, FINRA PDT
    and futures margin gating, Kyle-depth capacity saturation, and starting-strategy ranking.
    """

    @staticmethod
    def _evaluate_tier(tier: BankrollTierSpec) -> List[StrategyEdgeDecomposition]:
        w = max(100.0, float(tier.bankroll_usd))
        rows: List[StrategyEdgeDecomposition] = []

        for tmpl in _TIER_STRATEGY_TEMPLATES:
            pdt_ok = (not tmpl.requires_pdt) or (tier.is_pdt_eligible and w >= 25_000.0)
            margin_ok = (not tmpl.requires_futures_margin) or tier.futures_margin_eligible
            pool_ok = w >= tmpl.required_pool_usd

            deployable = (
                min(0.65 * w, tmpl.capacity_ceiling_usd)
                if (pdt_ok and margin_ok and pool_ok and tmpl.gross_edge_bps > 0.0)
                else 0.0
            )
            sat_ratio = deployable / max(1.0, tmpl.capacity_ceiling_usd)
            gross_bps = round(tmpl.gross_edge_bps, 2)
            fee_bps = round(tmpl.fee_bps, 2)
            half_spread_bps = round(tmpl.half_spread_bps, 2)
            slippage_bps = round(tmpl.base_slippage_bps * (1.0 + 1.5 * sat_ratio), 2)
            as_bps = round(tmpl.adverse_selection_bps, 2)
            net_bps = round(gross_bps - fee_bps - half_spread_bps - slippage_bps - as_bps, 2)

            eligible = bool(pdt_ok and margin_ok and pool_ok and net_bps > 0.0)
            if eligible and deployable > 0.0:
                mu = net_bps / 10_000.0
                sig = max(0.01, tmpl.win_std_pct / 100.0)
                kelly_cap = 0.50 if tmpl.is_delta_neutral else 0.12
                f_qkelly = min(kelly_cap, 0.25 * (mu / (sig * sig)))
                alpha = deployable / w
                f_eff = alpha * f_qkelly
                log_g_turn = f_eff * mu - 0.5 * (f_qkelly ** 2) * (alpha ** 2) * (sig ** 2)
                g_annual = tmpl.turns_per_year * log_g_turn
                cagr_pct = round(math.expm1(min(15.0, g_annual)) * 100.0, 2)
                monthly_pct = round(((1.0 + max(-0.99, cagr_pct / 100.0)) ** (1.0 / 12.0) - 1.0) * 100.0, 2)

                sigma_p = f_eff * sig * math.sqrt(tmpl.turns_per_year)
                dd_exp = min(0.85, (sigma_p * sigma_p) / max(1e-6, 2.0 * max(0.02, g_annual)))
                mdd_95 = round((1.0 - (0.05 ** dd_exp)) * 100.0, 2)
                mdd_99 = round((1.0 - (0.01 ** dd_exp)) * 100.0, 2)
                sat_note = (
                    f"Saturated at ${tmpl.capacity_ceiling_usd:,.0f} Kyle cap (overflow spills to higher-capacity pods)"
                    if 0.65 * w > tmpl.capacity_ceiling_usd
                    else f"Deploying ${deployable:,.0f} inside sweet-spot capacity"
                )
                rationale = f"{tmpl.edge_thesis} [{sat_note}]"
            else:
                cagr_pct = 0.0
                monthly_pct = 0.0
                mdd_95 = 0.0
                mdd_99 = 0.0
                if net_bps <= 0.0:
                    rationale = f"AVOID ({tmpl.sig_exposure}): Negative net edge ({net_bps:+.1f} bps). {tmpl.edge_thesis}"
                elif not pdt_ok:
                    rationale = "LOCKED (FINRA PDT Gate): Requires >= $25,000 US equity margin equity."
                elif not margin_ok:
                    rationale = "LOCKED (Futures Margin Gate): Account not approved for CME futures margin."
                else:
                    rationale = f"LOCKED (Pool Minimum): Requires >= ${tmpl.required_pool_usd:,.0f} operating pool."

            rows.append(
                StrategyEdgeDecomposition(
                    strategy_id=tmpl.strategy_id,
                    strategy_name=tmpl.strategy_name,
                    venue_asset_class=tmpl.venue_asset_class,
                    tier_name=tier.tier_name,
                    bankroll_usd=round(w, 2),
                    required_pool_usd=tmpl.required_pool_usd,
                    capacity_ceiling_usd=tmpl.capacity_ceiling_usd,
                    gross_edge_bps=gross_bps,
                    fee_bps=fee_bps,
                    half_spread_bps=half_spread_bps,
                    slippage_bps=slippage_bps,
                    adverse_selection_bps=as_bps,
                    net_edge_bps=net_bps,
                    expected_monthly_return_pct=monthly_pct,
                    expected_cagr_pct=cagr_pct,
                    mdd_95_pct=mdd_95,
                    mdd_99_pct=mdd_99,
                    eligible=eligible,
                    sig_exposure=tmpl.sig_exposure,
                    starting_rank=0,
                    rationale=rationale,
                )
            )

        # Rank eligible strategies by compounding velocity (CAGR), then net_edge_bps
        eligible_sorted = sorted(
            [r for r in rows if r.eligible],
            key=lambda r: (r.expected_cagr_pct, r.net_edge_bps, -r.required_pool_usd),
            reverse=True,
        )
        ineligible_sorted = sorted(
            [r for r in rows if not r.eligible],
            key=lambda r: (r.net_edge_bps, -r.required_pool_usd),
            reverse=True,
        )

        ranked_rows: List[StrategyEdgeDecomposition] = []
        for idx, r in enumerate(eligible_sorted, 1):
            ranked_rows.append(
                StrategyEdgeDecomposition(
                    strategy_id=r.strategy_id,
                    strategy_name=r.strategy_name,
                    venue_asset_class=r.venue_asset_class,
                    tier_name=r.tier_name,
                    bankroll_usd=r.bankroll_usd,
                    required_pool_usd=r.required_pool_usd,
                    capacity_ceiling_usd=r.capacity_ceiling_usd,
                    gross_edge_bps=r.gross_edge_bps,
                    fee_bps=r.fee_bps,
                    half_spread_bps=r.half_spread_bps,
                    slippage_bps=r.slippage_bps,
                    adverse_selection_bps=r.adverse_selection_bps,
                    net_edge_bps=r.net_edge_bps,
                    expected_monthly_return_pct=r.expected_monthly_return_pct,
                    expected_cagr_pct=r.expected_cagr_pct,
                    mdd_95_pct=r.mdd_95_pct,
                    mdd_99_pct=r.mdd_99_pct,
                    eligible=r.eligible,
                    sig_exposure=r.sig_exposure,
                    starting_rank=idx,
                    rationale=r.rationale,
                )
            )
        ranked_rows.extend(ineligible_sorted)
        return ranked_rows

    @classmethod
    def compare_all_tiers(
        cls,
        tiers: Optional[Sequence[BankrollTierSpec]] = None,
    ) -> List[StrategyEdgeDecomposition]:
        """Evaluates all 8 strategies across the 3 default (or custom) bankroll tiers."""
        tier_list = list(tiers) if tiers is not None else list(DEFAULT_BANKROLL_TIERS)
        out: List[StrategyEdgeDecomposition] = []
        for tier in tier_list:
            out.extend(cls._evaluate_tier(tier))
        return out

    @classmethod
    def recommend_starting_strategy(cls, bankroll_usd: float) -> Dict[str, Any]:
        """
        Recommends the #1 starting strategy for `bankroll_usd` across all asset classes,
        reporting exact friction-adjusted edge, monthly/annual growth, MDD_95/99, PDT/margin
        eligibility, and scalable spillover once niche prediction-market pods saturate.
        """
        w = max(100.0, float(bankroll_usd))
        tier = BankrollTierSpec(
            tier_name=f"Custom (${w:,.0f})",
            bankroll_usd=w,
            is_pdt_eligible=(w >= 25_000.0),
            futures_margin_eligible=(w >= 5_000.0),
        )
        ranked = cls._evaluate_tier(tier)
        eligible = [r for r in ranked if r.eligible]
        is_eligible = bool(eligible)
        if eligible:
            top = eligible[0]
        else:
            pdt_required_ids = {t.strategy_id for t in _TIER_STRATEGY_TEMPLATES if t.requires_pdt}
            non_pdt_positive = [
                r for r in ranked if r.net_edge_bps > 0.0 and r.strategy_id not in pdt_required_ids
            ]
            pool_candidates = (
                non_pdt_positive
                if non_pdt_positive
                else [r for r in ranked if r.net_edge_bps > 0.0]
            )
            top = (
                min(pool_candidates, key=lambda r: (r.required_pool_usd, -r.net_edge_bps))
                if pool_candidates
                else ranked[0]
            )

        spillover = next(
            (
                r
                for r in eligible
                if r.capacity_ceiling_usd >= 250_000.0 and r.strategy_id != top.strategy_id
            ),
            None,
        )
        saturated_core = (0.65 * w) > top.capacity_ceiling_usd
        if is_eligible:
            recommendation_summary = (
                f"Start with {top.strategy_name} ({top.net_edge_bps:+.1f} bps net/turn, "
                f"~{top.expected_monthly_return_pct:.1f}%/mo, MDD_95={top.mdd_95_pct:.1f}%). "
                + (
                    f"Because 65% of ${w:,.0f} exceeds its ${top.capacity_ceiling_usd:,.0f} Kyle ceiling, "
                    f"route overflow capital into {spillover.strategy_name}."
                    if (saturated_core and spillover is not None)
                    else "Sub-$30k niche capacity keeps SIG/Citadel excluded while maximizing short-timeframe compounding."
                )
            )
        else:
            shortfall = max(0.0, top.required_pool_usd - w)
            recommendation_summary = (
                f"Below minimum $750 pool (${w:,.0f} provided): build pool to >= ${top.required_pool_usd:,.0f} "
                f"(${shortfall:,.0f} shortfall) via $0-maker-fee micro-niches (P1-14..P1-24) before deploying "
                f"multi-market {top.strategy_name} ({top.net_edge_bps:+.1f} bps projected net/turn once funded; "
                f"avoids $25k FINRA PDT gate)."
            )

        return {
            "bankroll_usd": round(w, 2),
            "eligible": is_eligible,
            "pdt_eligible": tier.is_pdt_eligible,
            "futures_margin_eligible": tier.futures_margin_eligible,
            "recommended_strategy_id": top.strategy_id,
            "recommended_strategy_name": top.strategy_name,
            "venue_asset_class": top.venue_asset_class,
            "net_edge_bps": top.net_edge_bps,
            "expected_monthly_return_pct": top.expected_monthly_return_pct,
            "expected_cagr_pct": top.expected_cagr_pct,
            "mdd_95_pct": top.mdd_95_pct,
            "mdd_99_pct": top.mdd_99_pct,
            "required_pool_usd": top.required_pool_usd,
            "sig_exposure": top.sig_exposure,
            "core_saturated": saturated_core,
            "overflow_strategy_id": spillover.strategy_id if spillover is not None else None,
            "overflow_strategy_name": spillover.strategy_name if spillover is not None else None,
            "rationale": recommendation_summary,
            "ranked_strategies": [
                {
                    "starting_rank": r.starting_rank,
                    "strategy_id": r.strategy_id,
                    "strategy_name": r.strategy_name,
                    "venue_asset_class": r.venue_asset_class,
                    "eligible": r.eligible,
                    "required_pool_usd": r.required_pool_usd,
                    "capacity_ceiling_usd": r.capacity_ceiling_usd,
                    "gross_edge_bps": r.gross_edge_bps,
                    "fee_bps": r.fee_bps,
                    "half_spread_bps": r.half_spread_bps,
                    "slippage_bps": r.slippage_bps,
                    "adverse_selection_bps": r.adverse_selection_bps,
                    "net_edge_bps": r.net_edge_bps,
                    "expected_monthly_return_pct": r.expected_monthly_return_pct,
                    "expected_cagr_pct": r.expected_cagr_pct,
                    "mdd_95_pct": r.mdd_95_pct,
                    "mdd_99_pct": r.mdd_99_pct,
                    "sig_exposure": r.sig_exposure,
                    "rationale": r.rationale,
                }
                for r in ranked
            ],
        }
