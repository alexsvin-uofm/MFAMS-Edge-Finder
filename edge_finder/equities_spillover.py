# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // EQUITIES, 0DTE GAMMA & FUTURES SPILLOVER  ·░▒▓ ║
# ║ ──── KXINX/SPXW Digital · GEX/Charm · Overnight/Intraday · Micro ORB ─── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Equities, 0DTE Dealer Gamma & Intraday Micro-Futures Spillover Engine (`Wave 3`).

LITERATURE & EMPIRICAL FOUNDATIONS
----------------------------------
1. **Breeden-Litzenberger (`KXINX` vs. `SPXW` 0DTE Digital Call-Spread Wedge)**:
   - Breeden & Litzenberger (1978, *Journal of Business* 51(4):621-651):
     `Q(S_T > K) = -exp(rT) * (dC / dK) ~ exp(rT) * (C(K - dK) - C(K + dK)) / (2 * dK)`.
     Note the positive sign on `(C(K - dK) - C(K + dK))`: because call prices decrease
     in strike `K`, `C(K - dK) >= C(K + dK)` yields a valid survival probability in `[0, 1]`.
   - Cross-checked against skew-adjusted Black-76 digital pricing via
     `CrossAssetBasisEngine.breeden_litzenberger_digital_call(forward_price=S*exp(rT), ..., risk_free_rate=0.0)`
     so both spread and Black-76 quantities live on the undiscounted terminal payout scale
     matching Kalshi `KXINX` 4:00 PM ET binary settlement.

2. **0DTE Dealer Net Gamma (`GEX`) & Afternoon Charm Regime Classifier**:
   - Barbon & Buraschi (2020/2021, *Gamma Fragility*, `SSRN 3725454`), Dim, Eraker & Vilkov
     (2024, `SSRN 4692190`), and Adams et al. (2025/2026, `SSRN 5641974`):
     * Positive dealer net gamma (`GEX > 0`) induces counter-cyclical delta-hedging that
       dampens intraday realized volatility and supports both taker locks and passive maker
       quoting on `KXINX`.
     * Negative dealer net gamma (`GEX < 0`) forces pro-cyclical hedging into moves, creating
       cascade risk near ATM where passive maker quotes suffer toxic adverse selection.
     * Late-day dealer charm (`<= 1.5h` to 4:00 PM ET close) drives mechanical afternoon
       hedging flows in `ES`/`MES`.

3. **Overnight vs. Intraday Tug-of-War & Opening Auction Imbalance**:
   - Lou, Polk & Skouras (2019, *J. Financial Economics* 134(1):192-213):
     Multiplicative decomposition `(1 + r_total) = (1 + r_on) * (1 + r_id)` separating
     overnight close-to-open drift from institutional intraday open-to-close rebalancing,
     paired with opening auction imbalance as a share of ADV.

4. **Volatility-Targeted Micro-Futures 5m Opening Range Breakout (`ORB`)**:
   - Zarattini, Barbon & Aziz (2024, `SSRN 4729284`):
     Relative-volume filter (`RVOL >= 100%`), `0.10 * ATR_14d` stop-loss (floored at 1 tick),
     and friction-inclusive position sizing (`floor(risk_budget / (stop_usd + round_turn_cost))`)
     across CME `MES`, `MNQ`, and `MBT`.

5. **Kalshi Macro/Policy Probability Shocks -> Sector ETF Beta Spillover**:
   - Maps Kalshi `KXFED`/FOMC, Tariff/Trade, CPI/Inflation, and generic macro probability
     shocks onto `TLT`, `KRE`, `IWM`, and `SMH` expected basis-point moves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

from .alpha_models import CrossAssetBasisEngine, clamp_prob, logit
from .crypto_futures_equities import EquityEarningsVrpAndPeadEngine, FuturesOfiAndBasisEngine
from .microstructure_toxicity import SpilloverDispersionAndFomcEngine
from .models import FeeEngine, MatchedPair, Venue


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _r(v: float, ndigits: int) -> float:
    return _clean_zero(round(v, ndigits))


def _fmt_signed(v: float, ndigits: int = 2) -> str:
    return f"{_r(v, ndigits):+.{ndigits}f}"


# ══════════════════════════════════════════════════════════════════════════════
# 1. CME MICRO FUTURES CONTRACT SPECIFICATIONS
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class MicroFuturesSpec:
    """Canonical CME Globex micro-futures contract specifications and default per-side fees."""

    symbol: str
    contract_name: str
    multiplier_usd: float
    tick_size: float
    tick_value_usd: float
    default_fee_per_side_usd: float


MICRO_FUTURES_SPECS: Dict[str, MicroFuturesSpec] = {
    "MES": MicroFuturesSpec(
        symbol="MES",
        contract_name="Micro E-mini S&P 500",
        multiplier_usd=5.0,
        tick_size=0.25,
        tick_value_usd=1.25,
        default_fee_per_side_usd=0.52,
    ),
    "MNQ": MicroFuturesSpec(
        symbol="MNQ",
        contract_name="Micro E-mini Nasdaq-100",
        multiplier_usd=2.0,
        tick_size=0.25,
        tick_value_usd=0.50,
        default_fee_per_side_usd=0.52,
    ),
    "MBT": MicroFuturesSpec(
        symbol="MBT",
        contract_name="CME Micro Bitcoin",
        multiplier_usd=0.10,
        tick_size=5.0,
        tick_value_usd=0.50,
        default_fee_per_side_usd=1.32,
    ),
}


# ══════════════════════════════════════════════════════════════════════════════
# 2. SIGNAL DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class KxinxSpxwWedgeSignal:
    """Breeden-Litzenberger `KXINX` vs. `SPXW` 0DTE digital wedge and dealer `GEX`/`Charm` evaluation."""

    spot_spx: float
    strike: float
    dk: float
    time_years: float
    risk_free_rate: float
    p_spread: float
    raw_p_spread: float
    call_spread_monotone_ok: bool
    p_black76_skew: float
    p_black76_naive: float
    skew_correction_cents: float
    model_disagreement_cents: float
    spxw_fair_yes_cents: float
    kalshi_yes_bid_cents: float
    kalshi_yes_ask_cents: float
    kalshi_mid_cents: float
    kalshi_no_ask_cents: float
    raw_wedge_yes_cents: float
    taker_fee_yes_cents: float
    taker_fee_no_cents: float
    maker_fee_yes_cents: float
    maker_fee_no_cents: float
    taker_net_edge_yes_cents: float
    taker_net_edge_no_cents: float
    maker_net_edge_yes_cents: float
    maker_net_edge_no_cents: float
    best_net_edge_cents: float
    best_net_edge_bps: float
    action_net_edge_cents: float
    action_net_edge_bps: float
    dealer_net_gex_usd_per_1pct: float
    gex_regime: str
    dealer_charm_usd_per_hr: float
    charm_direction: str
    is_late_day_charm_window: bool
    recommended_action: str
    rationale: str


@dataclass(frozen=True)
class OvernightIntradaySignal:
    """Lou, Polk & Skouras (2019) overnight-vs-intraday return decomposition & auction imbalance."""

    prev_close: float
    open_price: float
    current_or_close: float
    r_on: float
    r_id: float
    r_total: float
    overnight_bps: float
    intraday_bps: float
    total_bps: float
    tug_of_war_spread_bps: float
    auction_imbalance_ratio: float
    trailing_20d_overnight_bps: float
    is_tug_of_war_reversal: bool
    expected_intraday_reversal_bps: float
    regime: str
    direction: str
    rationale: str


@dataclass(frozen=True)
class MicroFuturesOrbSignal:
    """Zarattini, Barbon & Aziz (2024) micro-futures 5m ORB sizing & friction evaluation."""

    symbol: str
    contract_name: str
    multiplier_usd: float
    tick_size: float
    tick_value_usd: float
    or_high: float
    or_low: float
    or_range_points: float
    current_price: float
    atr_14d: float
    rvol_pct: float
    rvol_passed: bool
    direction: str
    stop_distance_points: float
    stop_price: Optional[float]
    stop_usd_per_contract: float
    fee_per_side_usd: float
    slippage_ticks_per_side: float
    round_turn_fee_per_contract_usd: float
    round_turn_slippage_per_contract_usd: float
    round_turn_cost_per_contract_usd: float
    total_risk_per_contract_usd: float
    account_equity_usd: float
    risk_frac: float
    risk_budget_usd: float
    sized_contracts_if_triggered: int
    contracts: int
    total_risk_usd: float
    total_round_turn_cost_usd: float
    friction_pct_of_stop: float
    actionable: bool
    verdict: str
    rationale: str


@dataclass(frozen=True)
class EtfSpilloverImpact:
    """Expected sector ETF basis-point reaction to a Kalshi macro/policy probability shock."""

    event_ticker: str
    regime: str
    etf_ticker: str
    baseline_prob: float
    post_shock_prob: float
    effective_delta_prob: float
    prob_shock_bps: float
    beta_bps_per_unit_prob: float
    expected_etf_move_bps: float
    logit_surprise: float
    direction: str
    rationale: str


@dataclass(frozen=True)
class CrossDeskTailHedgeQuote:
    """
    Optimal Kalshi digital jump-tail hedge sizing for a Port-8001 equity/ETF position
    (`SPY`, `QQQ`, `TLT`, `SMH`, `IWM`), solving exact Minimum-Variance (`N_MV^*`),
    Alpha-Tilted Kelly (`N_opt^*`), and Rockafellar-Uryasev two-state Gaussian-mixture
    `CVaR_99` (`N_CVaR^*`) binary contracts with integer quantization slack reporting.
    """

    equity_symbol: str
    equity_notional_usd: float
    kalshi_ticker: str
    hedge_side: str
    kalshi_ask_cents: float
    effective_cost_per_contract_usd: float
    physical_event_prob: float
    adverse_state_prob: float
    expected_jump_loss_usd: float
    min_variance_contracts_exact: float
    alpha_kelly_contracts_exact: float
    cvar_99_contracts_exact: float
    recommended_contracts: int
    hedge_outlay_usd: float
    cvar_99_unhedged_usd: float
    cvar_99_hedged_usd: float
    cvar_99_reduction_usd: float
    quantization_slack_usd: float
    rationale: str


# ══════════════════════════════════════════════════════════════════════════════
# 3. CALIBRATED MACRO-TO-ETF BETA TABLE
# ══════════════════════════════════════════════════════════════════════════════

_ETF_ORDER: Tuple[str, ...] = ("TLT", "KRE", "IWM", "SMH")

# Structural calibrated priors: ETF move in bps per +1.0 (+100pp) event probability jump
_MACRO_ETF_BETAS: Dict[str, Tuple[Tuple[str, float, str], ...]] = {
    "FED_POLICY": (
        ("TLT", -140.0, "Long-duration Treasuries reprice sharply lower on hawkish policy odds"),
        ("KRE", -95.0, "Regional banks face funding-cost & unrealized HTM security compression"),
        ("IWM", -110.0, "Floating-rate small-cap leverage is rate-sensitive to tighter policy"),
        ("SMH", -85.0, "Higher discount rates compress long-duration semiconductor multiples"),
    ),
    "TARIFF_TRADE": (
        ("TLT", -55.0, "Tariff import-inflation risk adds term premium to long-end Treasuries"),
        ("KRE", 20.0, "Domestic regional lenders have minimal direct cross-border goods exposure"),
        ("IWM", 35.0, "Relative rotation toward domestic US small-cap revenue shares"),
        ("SMH", -180.0, "Global semiconductor supply chains carry the steepest tariff sensitivity"),
    ),
    "CPI_INFLATION": (
        ("TLT", -165.0, "Upside inflation prints directly reprice terminal rates & long bond yields"),
        ("KRE", -75.0, "Sticky inflation pressures credit quality and securities mark-to-market"),
        ("IWM", -90.0, "Input-cost inflation and higher yields weigh on small-cap margins"),
        ("SMH", -95.0, "Higher real yields compress high-beta growth & semiconductor valuations"),
    ),
    "MACRO_GENERIC": (
        ("TLT", -60.0, "Risk-on macro growth shock lifts yields and weighs on long duration"),
        ("KRE", 65.0, "Cyclical credit expansion supports regional bank net interest income"),
        ("IWM", 85.0, "Broad cyclical beta benefits domestic small-cap equities"),
        ("SMH", 75.0, "Growth & capex demand tailwinds lift semiconductor leadership"),
    ),
}


# ══════════════════════════════════════════════════════════════════════════════
# 4. EQUITIES, 0DTE GAMMA & FUTURES SPILLOVER ENGINE
# ══════════════════════════════════════════════════════════════════════════════


class EquitiesAnd0dteSpilloverEngine:
    """
    Cross-asset equities, 0DTE option dealer gamma/charm, and intraday micro-futures
    analytical suite unifying prediction-market probabilities with SPX/ETF/CME pricing.
    """

    @staticmethod
    def evaluate_kxinx_vs_spxw_digital_wedge(
        spot_spx: float,
        strike: float,
        dk: float,
        call_lower: float,
        call_upper: float,
        iv_at_strike: float,
        d_iv_d_strike: float,
        kalshi_yes_bid_cents: float,
        kalshi_yes_ask_cents: float,
        dealer_net_gex_usd_per_1pct: float,
        dealer_charm_usd_per_hr: float = 0.0,
        time_years: float = 1.0 / (252.0 * 6.5),
        risk_free_rate: float = 0.045,
        fee_multiplier: float = 1.0,
        clip_contracts: int = 100,
    ) -> KxinxSpxwWedgeSignal:
        """
        Prices a `KXINX` (`SPX > K`) binary contract against an `SPXW` 0DTE vertical call
        spread via Breeden-Litzenberger (`+(C(K - dK) - C(K + dK)) / (2 * dK) * exp(rT)`),
        cross-checks skew-adjusted Black-76 via `CrossAssetBasisEngine`, deducts exact
        Kalshi quadratic `FeeEngine` taker/maker fees, and gates execution by dealer `GEX`
        and late-day `Charm`.
        """
        numeric_vals = (
            spot_spx,
            strike,
            dk,
            call_lower,
            call_upper,
            iv_at_strike,
            d_iv_d_strike,
            kalshi_yes_bid_cents,
            kalshi_yes_ask_cents,
            dealer_net_gex_usd_per_1pct,
            dealer_charm_usd_per_hr,
            time_years,
            risk_free_rate,
            fee_multiplier,
        )
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in numeric_vals):
            raise ValueError("All numeric inputs to evaluate_kxinx_vs_spxw_digital_wedge must be finite non-bool numbers.")

        if isinstance(clip_contracts, bool) or not isinstance(clip_contracts, int) or clip_contracts < 1:
            raise ValueError("clip_contracts must be an integer >= 1.")

        s = float(spot_spx)
        k = float(strike)
        dk_val = float(dk)
        c_lo = float(call_lower)
        c_hi = float(call_upper)
        iv = float(iv_at_strike)
        d_iv_dk = float(d_iv_d_strike)
        k_bid = float(kalshi_yes_bid_cents)
        k_ask = float(kalshi_yes_ask_cents)
        gex = float(dealer_net_gex_usd_per_1pct)
        charm = float(dealer_charm_usd_per_hr)
        t_raw = float(time_years)
        r = float(risk_free_rate)
        mult = float(fee_multiplier)
        safe_clip = clip_contracts

        if s <= 0.0 or k <= 0.0 or dk_val <= 0.0:
            raise ValueError("spot_spx, strike, and dk must be strictly positive.")
        if c_lo < 0.0 or c_hi < 0.0:
            raise ValueError("call_lower and call_upper must be non-negative.")
        if iv <= 0.0 or t_raw < 0.0:
            raise ValueError("iv_at_strike must be > 0 and time_years must be >= 0.")
        if not (0.0 < k_bid <= k_ask < 100.0):
            raise ValueError("Kalshi YES bid/ask cents must satisfy 0 < bid <= ask < 100.")
        if mult < 0.0:
            raise ValueError("fee_multiplier must be >= 0.")

        t = max(1e-6, t_raw)
        if abs(r * t) > 50.0:
            raise ValueError("risk_free_rate * time_years magnitude exceeds numerical bounds.")
        eff_iv = max(1e-4, iv)
        if t * eff_iv * eff_iv > 100.0:
            raise ValueError("time_years * iv_at_strike^2 exceeds numerical bounds (max 100.0).")

        disc_inv = math.exp(r * t)
        # Positive sign: C(K) is decreasing in K, so C(K - dK) - C(K + dK) >= 0.
        raw_p_spread = ((c_lo - c_hi) / (2.0 * dk_val)) * disc_inv
        if not math.isfinite(raw_p_spread):
            raise ValueError("raw_p_spread overflowed numerical bounds.")
        p_spread = clamp_prob(raw_p_spread, 1e-5)
        call_spread_monotone_ok = 0.0 <= raw_p_spread <= 1.0

        # Undiscounted forward Black-76 survival probability Q(S_T > K) aligned to p_spread
        f_spx = s * disc_inv
        if not math.isfinite(f_spx) or f_spx <= 0.0 or not math.isfinite(f_spx * math.sqrt(t)):
            raise ValueError("Forward SPX price overflowed numerical bounds.")
        p_black76_skew = CrossAssetBasisEngine.breeden_litzenberger_digital_call(
            forward_price=f_spx,
            strike=k,
            time_years=t,
            iv_at_strike=iv,
            d_iv_d_strike=d_iv_dk,
            risk_free_rate=0.0,
        )
        p_black76_naive = CrossAssetBasisEngine.breeden_litzenberger_digital_call(
            forward_price=f_spx,
            strike=k,
            time_years=t,
            iv_at_strike=iv,
            d_iv_d_strike=0.0,
            risk_free_rate=0.0,
        )
        skew_correction_cents = (p_black76_skew - p_black76_naive) * 100.0
        model_disagreement_cents = abs(p_spread - p_black76_skew) * 100.0

        spxw_fair_yes_cents = p_spread * 100.0
        k_mid = 0.5 * (k_bid + k_ask)
        k_no_ask = 100.0 - k_bid
        k_no_bid = 100.0 - k_ask
        raw_wedge_yes_cents = spxw_fair_yes_cents - k_mid

        pair_stub = MatchedPair(
            pair_id="KXINX-WEDGE",
            title="KXINX vs SPXW Digital Wedge",
            category="MACRO",
            kalshi_ticker="KXINX",
            poly_condition_id="",
            poly_yes_token_id="",
            poly_no_token_id="",
            poly_fee_rate=0.0,
            kalshi_multiplier=mult,
        )
        taker_fee_yes_c = FeeEngine.taker_fee_usd(Venue.KALSHI, k_ask, safe_clip, pair=pair_stub) * 100.0 / float(safe_clip)
        taker_fee_no_c = FeeEngine.taker_fee_usd(Venue.KALSHI, k_no_ask, safe_clip, pair=pair_stub) * 100.0 / float(safe_clip)
        maker_fee_yes_c = FeeEngine.maker_fee_usd(Venue.KALSHI, k_bid, safe_clip, pair=pair_stub) * 100.0 / float(safe_clip)
        maker_fee_no_c = FeeEngine.maker_fee_usd(Venue.KALSHI, k_no_bid, safe_clip, pair=pair_stub) * 100.0 / float(safe_clip)

        taker_net_edge_yes_c = (spxw_fair_yes_cents - k_ask) - taker_fee_yes_c
        taker_net_edge_no_c = (k_bid - spxw_fair_yes_cents) - taker_fee_no_c
        maker_net_edge_yes_c = (spxw_fair_yes_cents - k_bid) - maker_fee_yes_c
        maker_net_edge_no_c = (k_ask - spxw_fair_yes_cents) - maker_fee_no_c

        # GEX classifier per PROJECT.md §3 rule (gex == 0.0 noted in rationale)
        gex_regime = "POSITIVE_GEX_PIN" if gex > 0.0 else "NEGATIVE_GEX_CASCADE"
        charm_direction = "BUY_PRESSURE" if charm > 1e-9 else ("SELL_PRESSURE" if charm < -1e-9 else "NONE")
        hours_rem = t * 252.0 * 6.5
        is_late_day_charm_window = hours_rem <= 1.5

        best_taker = max(taker_net_edge_yes_c, taker_net_edge_no_c)
        best_maker = max(maker_net_edge_yes_c, maker_net_edge_no_c)

        if not call_spread_monotone_ok:
            recommended_action = "REJECT_NON_MONOTONE_SPXW_SPREAD"
            best_net_edge_c = 0.0
            action_net_edge_c = 0.0
        elif gex_regime == "NEGATIVE_GEX_CASCADE":
            # Prohibit crediting passive maker edge during negative dealer gamma cascades
            if best_taker >= 1.0:
                if taker_net_edge_yes_c >= taker_net_edge_no_c:
                    recommended_action = "BUY_KXINX_YES_TAKER"
                    selected_edge = taker_net_edge_yes_c
                else:
                    recommended_action = "BUY_KXINX_NO_TAKER"
                    selected_edge = taker_net_edge_no_c
                best_net_edge_c = selected_edge
                action_net_edge_c = selected_edge
            else:
                recommended_action = "HOLD_OFF_NEGATIVE_GEX_VOL_REGIME"
                best_net_edge_c = best_taker
                action_net_edge_c = 0.0
        else:
            if best_taker >= 1.5:
                if taker_net_edge_yes_c >= taker_net_edge_no_c:
                    recommended_action = "BUY_KXINX_YES_TAKER"
                    selected_edge = taker_net_edge_yes_c
                else:
                    recommended_action = "BUY_KXINX_NO_TAKER"
                    selected_edge = taker_net_edge_no_c
                best_net_edge_c = selected_edge
                action_net_edge_c = selected_edge
            elif best_maker >= 1.0:
                if maker_net_edge_yes_c >= maker_net_edge_no_c:
                    recommended_action = "POST_KXINX_YES_MAKER"
                    selected_edge = maker_net_edge_yes_c
                else:
                    recommended_action = "POST_KXINX_NO_MAKER"
                    selected_edge = maker_net_edge_no_c
                best_net_edge_c = selected_edge
                action_net_edge_c = selected_edge
            else:
                recommended_action = "NO_TRADE_INSIDE_FEE_BAND"
                best_net_edge_c = max(best_taker, best_maker)
                action_net_edge_c = 0.0

        best_net_edge_rounded_c = _r(best_net_edge_c, 4)
        best_net_edge_bps = _r(best_net_edge_rounded_c * 100.0, 2)
        action_net_edge_rounded_c = _r(action_net_edge_c, 4)
        action_net_edge_bps = _r(action_net_edge_rounded_c * 100.0, 2)
        zero_gex_note = " (gex==0.0 conservatively classified as NEGATIVE_GEX_CASCADE)" if gex == 0.0 else ""
        rationale = (
            f"SPXW digital fair={spxw_fair_yes_cents:.2f}c vs KXINX mid={k_mid:.2f}c "
            f"(Black-76 skew={p_black76_skew * 100.0:.2f}c, model diff={model_disagreement_cents:.2f}c); "
            f"GEX={gex_regime}{zero_gex_note}, Charm={charm_direction}, "
            f"late_window={is_late_day_charm_window} ({hours_rem:.2f}h rem) -> {recommended_action} "
            f"(action_edge={_fmt_signed(action_net_edge_rounded_c, 2)}c)."
        )

        return KxinxSpxwWedgeSignal(
            spot_spx=_r(s, 4),
            strike=_r(k, 4),
            dk=_r(dk_val, 4),
            time_years=_r(t, 8),
            risk_free_rate=_r(r, 6),
            p_spread=_r(p_spread, 6),
            raw_p_spread=_r(raw_p_spread, 6),
            call_spread_monotone_ok=call_spread_monotone_ok,
            p_black76_skew=_r(p_black76_skew, 6),
            p_black76_naive=_r(p_black76_naive, 6),
            skew_correction_cents=_r(skew_correction_cents, 4),
            model_disagreement_cents=_r(model_disagreement_cents, 4),
            spxw_fair_yes_cents=_r(spxw_fair_yes_cents, 4),
            kalshi_yes_bid_cents=_r(k_bid, 4),
            kalshi_yes_ask_cents=_r(k_ask, 4),
            kalshi_mid_cents=_r(k_mid, 4),
            kalshi_no_ask_cents=_r(k_no_ask, 4),
            raw_wedge_yes_cents=_r(raw_wedge_yes_cents, 4),
            taker_fee_yes_cents=_r(taker_fee_yes_c, 4),
            taker_fee_no_cents=_r(taker_fee_no_c, 4),
            maker_fee_yes_cents=_r(maker_fee_yes_c, 4),
            maker_fee_no_cents=_r(maker_fee_no_c, 4),
            taker_net_edge_yes_cents=_r(taker_net_edge_yes_c, 4),
            taker_net_edge_no_cents=_r(taker_net_edge_no_c, 4),
            maker_net_edge_yes_cents=_r(maker_net_edge_yes_c, 4),
            maker_net_edge_no_cents=_r(maker_net_edge_no_c, 4),
            best_net_edge_cents=best_net_edge_rounded_c,
            best_net_edge_bps=best_net_edge_bps,
            action_net_edge_cents=action_net_edge_rounded_c,
            action_net_edge_bps=action_net_edge_bps,
            dealer_net_gex_usd_per_1pct=_r(gex, 2),
            gex_regime=gex_regime,
            dealer_charm_usd_per_hr=_r(charm, 2),
            charm_direction=charm_direction,
            is_late_day_charm_window=is_late_day_charm_window,
            recommended_action=recommended_action,
            rationale=rationale,
        )

    @staticmethod
    def decompose_overnight_vs_intraday(
        prev_close: float,
        open_price: float,
        current_or_close: float,
        auction_imbalance_shares: float = 0.0,
        avg_daily_volume_shares: float = 1.0,
        trailing_20d_overnight_bps: float = 0.0,
    ) -> OvernightIntradaySignal:
        """
        Decomposes close-to-close equity returns into overnight (`prev_close -> open_price`)
        and intraday (`open_price -> current_or_close`) legs per Lou, Polk & Skouras (2019),
        scoring opening auction imbalance and tug-of-war intraday reversal pressure.
        """
        vals = (
            prev_close,
            open_price,
            current_or_close,
            auction_imbalance_shares,
            avg_daily_volume_shares,
            trailing_20d_overnight_bps,
        )
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals):
            raise ValueError("All numeric inputs to decompose_overnight_vs_intraday must be finite non-bool numbers.")

        p_prev = float(prev_close)
        p_open = float(open_price)
        p_curr = float(current_or_close)
        imb_sh = float(auction_imbalance_shares)
        adv_sh = float(avg_daily_volume_shares)
        trail_on_bps = float(trailing_20d_overnight_bps)

        if p_prev <= 0.0 or p_open <= 0.0 or p_curr <= 0.0:
            raise ValueError("prev_close, open_price, and current_or_close must be strictly positive.")
        if adv_sh < 0.0:
            raise ValueError("avg_daily_volume_shares must be non-negative.")

        r_on = (p_open - p_prev) / p_prev
        r_id = (p_curr - p_open) / p_open
        r_total = (1.0 + r_on) * (1.0 + r_id) - 1.0

        overnight_bps = r_on * 10_000.0
        intraday_bps = r_id * 10_000.0
        total_bps = r_total * 10_000.0
        tug_of_war_spread_bps = overnight_bps - intraday_bps
        if not all(
            math.isfinite(v)
            for v in (r_on, r_id, r_total, overnight_bps, intraday_bps, total_bps, tug_of_war_spread_bps)
        ):
            raise ValueError("Return decomposition overflowed numerical bounds.")

        imb_note = ""
        if adv_sh <= 0.0:
            auction_imbalance_ratio = 0.0
            if imb_sh != 0.0:
                imb_note = "; ADV<=0 -> imbalance ratio=0.0"
        else:
            raw_ratio = imb_sh / adv_sh
            if (adv_sh == 1.0 and abs(imb_sh) > 1.0) or abs(raw_ratio) > 1.0:
                auction_imbalance_ratio = max(-1.0, min(1.0, raw_ratio))
                imb_note = (
                    "; default ADV=1.0 with share imbalance -> ratio clamped to [-1, 1]"
                    if adv_sh == 1.0
                    else "; imbalance ratio clamped to [-1, 1]"
                )
            else:
                auction_imbalance_ratio = raw_ratio

        is_tug_of_war_reversal = (overnight_bps * intraday_bps) < 0.0
        expected_intraday_reversal_bps = (
            -0.35 * overnight_bps
            - 0.20 * trail_on_bps
            - 2500.0 * auction_imbalance_ratio
        )
        if not math.isfinite(expected_intraday_reversal_bps):
            raise ValueError("expected_intraday_reversal_bps overflowed numerical bounds.")

        if overnight_bps >= 25.0 and intraday_bps <= -10.0:
            regime = "TUG_OF_WAR_FADE_BEARISH"
            direction = "SHORT_INTRADAY_FADE"
        elif overnight_bps <= -25.0 and intraday_bps >= 10.0:
            regime = "TUG_OF_WAR_BOUNCE_BULLISH"
            direction = "LONG_INTRADAY_BOUNCE"
        elif overnight_bps >= 25.0 and auction_imbalance_ratio >= 0.002:
            regime = "OPENING_IMBALANCE_OVEREXTENSION"
            direction = "FADE_OVERNIGHT_SHORT"
        elif overnight_bps <= -25.0 and auction_imbalance_ratio <= -0.002:
            regime = "OPENING_IMBALANCE_CAPITULATION"
            direction = "FADE_OVERNIGHT_LONG"
        elif (overnight_bps * intraday_bps) > 0.0 and abs(overnight_bps) >= 15.0 and abs(intraday_bps) >= 15.0:
            regime = "ALIGNED_CONTINUATION"
            direction = "FOLLOW_TREND"
        else:
            regime = "NEUTRAL_BALANCED"
            direction = "NO_TRADE"

        rationale = (
            f"Overnight={_fmt_signed(overnight_bps)} bps vs Intraday={_fmt_signed(intraday_bps)} bps "
            f"(Total={_fmt_signed(total_bps)} bps, Spread={_fmt_signed(tug_of_war_spread_bps)} bps, "
            f"AuctionImb={_fmt_signed(auction_imbalance_ratio * 100.0)}% ADV{imb_note}) -> {regime} ({direction})."
        )

        return OvernightIntradaySignal(
            prev_close=_r(p_prev, 4),
            open_price=_r(p_open, 4),
            current_or_close=_r(p_curr, 4),
            r_on=_r(r_on, 6),
            r_id=_r(r_id, 6),
            r_total=_r(r_total, 6),
            overnight_bps=_r(overnight_bps, 2),
            intraday_bps=_r(intraday_bps, 2),
            total_bps=_r(total_bps, 2),
            tug_of_war_spread_bps=_r(tug_of_war_spread_bps, 2),
            auction_imbalance_ratio=_r(auction_imbalance_ratio, 6),
            trailing_20d_overnight_bps=_r(trail_on_bps, 2),
            is_tug_of_war_reversal=is_tug_of_war_reversal,
            expected_intraday_reversal_bps=_r(expected_intraday_reversal_bps, 2),
            regime=regime,
            direction=direction,
            rationale=rationale,
        )

    @staticmethod
    def evaluate_micro_futures_orb(
        symbol: str,
        or_high: float,
        or_low: float,
        current_price: float,
        atr_14d: float,
        rvol_pct: float,
        account_equity_usd: float = 15_000.0,
        risk_frac: float = 0.01,
        slippage_ticks: float = 1.0,
        fee_per_side_usd: Optional[float] = None,
    ) -> MicroFuturesOrbSignal:
        """
        Evaluates a Zarattini, Barbon & Aziz (2024) 5-minute Opening Range Breakout (`ORB`)
        on CME micro-futures (`MES`, `MNQ`, `MBT`) with `RVOL >= 100%` gating, `0.10 * ATR`
        stop distance (1-tick floor), and friction-inclusive contract sizing.
        """
        if not isinstance(symbol, str):
            raise ValueError(f"Unsupported micro-futures symbol '{symbol}'. Supported: {sorted(MICRO_FUTURES_SPECS)}")
        sym = symbol.strip().upper()
        if sym not in MICRO_FUTURES_SPECS:
            raise ValueError(f"Unsupported micro-futures symbol '{symbol}'. Supported: {sorted(MICRO_FUTURES_SPECS)}")
        spec = MICRO_FUTURES_SPECS[sym]

        vals = (or_high, or_low, current_price, atr_14d, rvol_pct, account_equity_usd, risk_frac, slippage_ticks)
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals):
            raise ValueError("All numeric inputs to evaluate_micro_futures_orb must be finite non-bool numbers.")
        if fee_per_side_usd is not None and (
            isinstance(fee_per_side_usd, bool)
            or not math.isfinite(float(fee_per_side_usd))
            or float(fee_per_side_usd) < 0.0
        ):
            raise ValueError("fee_per_side_usd must be finite, non-bool, and >= 0 when provided.")

        hi = float(or_high)
        lo = float(or_low)
        px = float(current_price)
        atr = float(atr_14d)
        rvol = float(rvol_pct)
        eq = float(account_equity_usd)
        rf = float(risk_frac)
        slip_t = float(slippage_ticks)

        if lo <= 0.0 or hi < lo or px <= 0.0 or atr <= 0.0:
            raise ValueError("Prices/ATR must be > 0 and or_high >= or_low.")
        if rvol < 0.0 or eq <= 0.0 or not (0.0 < rf <= 0.25) or slip_t < 0.0:
            raise ValueError("Invalid rvol_pct, account_equity_usd, risk_frac in (0, 0.25], or slippage_ticks.")

        rvol_passed = rvol >= 100.0
        if px > hi:
            direction = "LONG"
        elif px < lo:
            direction = "SHORT"
        else:
            direction = "NO_BREAKOUT"

        or_range_points = hi - lo
        stop_distance_points = max(spec.tick_size, 0.10 * atr)
        stop_usd_per_contract = stop_distance_points * spec.multiplier_usd

        if direction == "LONG":
            raw_stop_px = px - stop_distance_points
            rounded_stop_px = _r(raw_stop_px, 4)
            stop_price: Optional[float] = rounded_stop_px if (raw_stop_px > 0.0 and rounded_stop_px > 0.0) else None
        elif direction == "SHORT":
            stop_price = _r(px + stop_distance_points, 4)
        else:
            stop_price = None

        eff_fee_side = spec.default_fee_per_side_usd if fee_per_side_usd is None else float(fee_per_side_usd)
        round_turn_fee_per_contract_usd = 2.0 * eff_fee_side
        round_turn_slippage_per_contract_usd = 2.0 * slip_t * spec.tick_value_usd
        round_turn_cost_per_contract_usd = round_turn_fee_per_contract_usd + round_turn_slippage_per_contract_usd
        total_risk_per_contract_usd = stop_usd_per_contract + round_turn_cost_per_contract_usd
        if not math.isfinite(total_risk_per_contract_usd):
            raise ValueError("total_risk_per_contract_usd overflowed numerical bounds.")

        friction_exceeds_stop = round_turn_cost_per_contract_usd >= stop_usd_per_contract

        risk_budget_usd = eq * rf
        sized_contracts_if_triggered = int(math.floor(risk_budget_usd / max(1e-9, total_risk_per_contract_usd)))
        contracts = (
            sized_contracts_if_triggered
            if (direction != "NO_BREAKOUT" and rvol_passed and not friction_exceeds_stop)
            else 0
        )

        total_risk_usd = float(contracts) * total_risk_per_contract_usd
        total_round_turn_cost_usd = float(contracts) * round_turn_cost_per_contract_usd
        friction_pct_of_stop = (round_turn_cost_per_contract_usd / max(1e-9, stop_usd_per_contract)) * 100.0

        if direction == "NO_BREAKOUT":
            verdict = "NO_BREAKOUT_INSIDE_RANGE"
            actionable = False
        elif not rvol_passed:
            verdict = "FILTERED_LOW_RVOL"
            actionable = False
        elif friction_exceeds_stop:
            verdict = "PASS_FRICTION_EXCEEDS_STOP"
            actionable = False
        elif contracts <= 0:
            verdict = "PASS_RISK_BUDGET_TOO_SMALL"
            actionable = False
        else:
            verdict = f"ENTER_{direction}_ORB"
            actionable = True

        rationale = (
            f"{sym} ({spec.contract_name}): dir={direction}, RVOL={rvol:.1f}% "
            f"({'PASS' if rvol_passed else 'FAIL'}), 0.10*ATR stop={stop_distance_points:.2f} pts "
            f"(${stop_usd_per_contract:.2f}) + RT friction=${round_turn_cost_per_contract_usd:.2f} "
            f"(${total_risk_per_contract_usd:.2f}/ct) -> {contracts} cts within ${risk_budget_usd:.2f} budget"
            f"{' [PASS: friction >= stop]' if (direction != 'NO_BREAKOUT' and rvol_passed and friction_exceeds_stop) else ''}."
        )

        return MicroFuturesOrbSignal(
            symbol=sym,
            contract_name=spec.contract_name,
            multiplier_usd=spec.multiplier_usd,
            tick_size=spec.tick_size,
            tick_value_usd=spec.tick_value_usd,
            or_high=_r(hi, 4),
            or_low=_r(lo, 4),
            or_range_points=_r(or_range_points, 4),
            current_price=_r(px, 4),
            atr_14d=_r(atr, 4),
            rvol_pct=_r(rvol, 2),
            rvol_passed=rvol_passed,
            direction=direction,
            stop_distance_points=_r(stop_distance_points, 4),
            stop_price=stop_price,
            stop_usd_per_contract=_r(stop_usd_per_contract, 4),
            fee_per_side_usd=_r(eff_fee_side, 4),
            slippage_ticks_per_side=_r(slip_t, 4),
            round_turn_fee_per_contract_usd=_r(round_turn_fee_per_contract_usd, 4),
            round_turn_slippage_per_contract_usd=_r(round_turn_slippage_per_contract_usd, 4),
            round_turn_cost_per_contract_usd=_r(round_turn_cost_per_contract_usd, 4),
            total_risk_per_contract_usd=_r(total_risk_per_contract_usd, 4),
            account_equity_usd=_r(eq, 4),
            risk_frac=_r(rf, 6),
            risk_budget_usd=_r(risk_budget_usd, 4),
            sized_contracts_if_triggered=sized_contracts_if_triggered,
            contracts=contracts,
            total_risk_usd=_r(total_risk_usd, 4),
            total_round_turn_cost_usd=_r(total_round_turn_cost_usd, 4),
            friction_pct_of_stop=_r(friction_pct_of_stop, 2),
            actionable=actionable,
            verdict=verdict,
            rationale=rationale,
        )

    @staticmethod
    def map_kalshi_macro_to_etf_betas(
        event_ticker: str,
        delta_prob: float,
        baseline_prob: float = 0.50,
    ) -> List[EtfSpilloverImpact]:
        """
        Maps a Kalshi macro/policy probability shock (`KXFED`, `TARIFF`, `CPI`, etc.)
        onto expected sector ETF moves (`TLT`, `KRE`, `IWM`, `SMH`) in basis points,
        clamping post-shock probability inside `[0.0, 1.0]` and sorting by `|move_bps|`.
        """
        if not isinstance(event_ticker, str):
            raise ValueError("event_ticker must be a non-empty string.")
        ticker_clean = event_ticker.strip()
        if not ticker_clean:
            raise ValueError("event_ticker must be a non-empty string.")
        if (
            isinstance(delta_prob, bool)
            or isinstance(baseline_prob, bool)
            or not math.isfinite(float(delta_prob))
            or not math.isfinite(float(baseline_prob))
        ):
            raise ValueError("delta_prob and baseline_prob must be finite non-bool numbers.")
        p0 = float(baseline_prob)
        if not (0.0 <= p0 <= 1.0):
            raise ValueError(f"baseline_prob must be in [0.0, 1.0], got {baseline_prob}")

        p1 = max(0.0, min(1.0, p0 + float(delta_prob)))
        eff_dp = _clean_zero(p1 - p0)
        prob_shock_bps = _clean_zero(eff_dp * 10_000.0)
        logit_surprise = _clean_zero(logit(clamp_prob(p1, 1e-4)) - logit(clamp_prob(p0, 1e-4)))

        ticker_up = ticker_clean.upper()
        if any(tok in ticker_up for tok in ("TARIFF", "TRADE")):
            regime = "TARIFF_TRADE"
        elif any(tok in ticker_up for tok in ("CPI", "PCE", "INFLATION")):
            regime = "CPI_INFLATION"
        elif any(tok in ticker_up for tok in ("KXFED", "FOMC", "FED", "EFFR", "RATEHIKE", "RATECUT")):
            regime = "FED_POLICY"
        else:
            regime = "MACRO_GENERIC"

        impacts: List[EtfSpilloverImpact] = []
        for etf_ticker, beta_bps, etf_note in _MACRO_ETF_BETAS[regime]:
            move_bps = _clean_zero(beta_bps * eff_dp)
            if abs(move_bps) < 1.0:
                direction = "NEUTRAL"
            elif move_bps > 0.0:
                direction = "LONG"
            else:
                direction = "SHORT"
            impacts.append(
                EtfSpilloverImpact(
                    event_ticker=ticker_clean,
                    regime=regime,
                    etf_ticker=etf_ticker,
                    baseline_prob=_r(p0, 6),
                    post_shock_prob=_r(p1, 6),
                    effective_delta_prob=_r(eff_dp, 6),
                    prob_shock_bps=_r(prob_shock_bps, 2),
                    beta_bps_per_unit_prob=_r(beta_bps, 2),
                    expected_etf_move_bps=_r(move_bps, 2),
                    logit_surprise=_r(logit_surprise, 4),
                    direction=direction,
                    rationale=f"{regime} shock ({_fmt_signed(eff_dp)} prob): {etf_note} -> {_fmt_signed(move_bps)} bps.",
                )
            )

        impacts.sort(
            key=lambda item: (
                -abs(item.expected_etf_move_bps),
                _ETF_ORDER.index(item.etf_ticker),
            )
        )
        return impacts


class CrossDeskTailHedgeSolver:
    """
    Cross-Desk Digital Jump-Tail Hedge Solver bridging Port-8001 equity/ETF exposures
    (`SPY`, `QQQ`, `TLT`, `SMH`, `IWM`) to Port-8000 Kalshi binary event contracts.
    """

    _INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)

    @classmethod
    def _norm_pdf(cls, z: float) -> float:
        if abs(z) > 38.0:
            return 0.0
        return cls._INV_SQRT_2PI * math.exp(-0.5 * z * z)

    @staticmethod
    def _norm_cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    @classmethod
    def _normal_tail_hinge(cls, mean_minus_zeta: float, sigma: float) -> float:
        """Exact closed-form `E[max(0, N(mean, sigma^2) - zeta)]`."""
        if sigma <= 1e-12:
            return max(0.0, mean_minus_zeta)
        z = mean_minus_zeta / sigma
        return mean_minus_zeta * cls._norm_cdf(z) + sigma * cls._norm_pdf(z)

    @classmethod
    def mixture_cvar(
        cls,
        prob_state1: float,
        mean0: float,
        sd0: float,
        mean1: float,
        sd1: float,
        alpha: float = 0.99,
    ) -> float:
        """
        Exact Rockafellar-Uryasev (2000) `CVaR_alpha` for a two-state Gaussian loss mixture
        `(1 - p) * N(mean0, sd0^2) + p * N(mean1, sd1^2)` solved via analytical tail-CDF
        bisection (`< 1e-12` quantile residual) + exact closed-form Gaussian hinge expectation.
        """
        p = max(1e-6, min(1.0 - 1e-6, float(prob_state1)))
        tail = max(1e-5, min(0.5, 1.0 - float(alpha)))
        s0 = max(1e-8, abs(float(sd0)))
        s1 = max(1e-8, abs(float(sd1)))

        lo = min(mean0 - 8.0 * s0, mean1 - 8.0 * s1)
        hi = max(mean0 + 8.0 * s0, mean1 + 8.0 * s1)
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            surv = (1.0 - p) * cls._norm_cdf((mean0 - mid) / s0) + p * cls._norm_cdf(
                (mean1 - mid) / s1
            )
            if surv > tail:
                lo = mid
            else:
                hi = mid
        zeta = 0.5 * (lo + hi)
        hinge = (1.0 - p) * cls._normal_tail_hinge(mean0 - zeta, s0) + p * cls._normal_tail_hinge(
            mean1 - zeta, s1
        )
        return zeta + hinge / tail

    @classmethod
    def compute_optimal_kalshi_hedge(
        cls,
        *,
        equity_symbol: str,
        equity_notional_usd: float,
        kalshi_ticker: str,
        kalshi_yes_ask_cents: float,
        kalshi_no_ask_cents: Optional[float] = None,
        physical_event_prob: float = 0.25,
        calm_return_mean: float = 0.0020,
        calm_return_sd: float = 0.0085,
        crash_return_mean: float = -0.0280,
        crash_return_sd: float = 0.0180,
        total_desk_bankroll_usd: float = 15_000.0,
        max_hedge_budget_usd: Optional[float] = None,
        kelly_fraction_kappa: float = 0.25,
        cvar_alpha: float = 0.99,
        fee_multiplier: float = 1.0,
        is_maker: bool = False,
    ) -> CrossDeskTailHedgeQuote:
        """
        Computes exact `N_MV^*`, `N_opt^*` (Alpha-Tilted Kelly), and `N_CVaR^*` (`CVaR_99`)
        Kalshi binary contract hedge quantities and integer-rounding `quantization_slack_usd`.
        """
        sym = str(equity_symbol).strip().upper() or "SPY"
        tkr = str(kalshi_ticker).strip().upper() or "KXFED"
        v_eq = float(equity_notional_usd)
        p_ev = max(1e-4, min(1.0 - 1e-4, float(physical_event_prob)))
        mu_calm = float(calm_return_mean)
        sd_calm = max(1e-5, abs(float(calm_return_sd)))
        mu_crash = float(crash_return_mean)
        sd_crash = max(1e-5, abs(float(crash_return_sd)))
        w_tot = max(100.0, float(total_desk_bankroll_usd))
        kappa = max(0.05, min(1.0, float(kelly_fraction_kappa)))
        alpha = max(0.80, min(0.999, float(cvar_alpha)))

        # Determine whether event E=1 or E=0 is the adverse jump state for signed `v_eq`
        pnl_e1 = v_eq * mu_crash
        pnl_e0 = v_eq * mu_calm
        if pnl_e1 <= pnl_e0:
            hedge_side = "YES"
            ask_c = max(1.0, min(99.0, float(kalshi_yes_ask_cents)))
            p_adv = p_ev
            loss_mean_calm = -pnl_e0
            loss_sd_calm = abs(v_eq) * sd_calm
            loss_mean_adv = -pnl_e1
            loss_sd_adv = abs(v_eq) * sd_crash
        else:
            hedge_side = "NO"
            raw_no = kalshi_no_ask_cents if kalshi_no_ask_cents is not None else (100.0 - float(kalshi_yes_ask_cents) + 1.0)
            ask_c = max(1.0, min(99.0, float(raw_no)))
            p_adv = 1.0 - p_ev
            loss_mean_calm = -pnl_e1
            loss_sd_calm = abs(v_eq) * sd_crash
            loss_mean_adv = -pnl_e0
            loss_sd_adv = abs(v_eq) * sd_calm

        pair_stub = MatchedPair(
            pair_id=f"HEDGE-{tkr}",
            title=f"{sym} Tail Hedge via {tkr}",
            category="MACRO",
            kalshi_ticker=tkr,
            poly_condition_id="",
            poly_yes_token_id="",
            poly_no_token_id="",
            poly_fee_rate=0.0,
            kalshi_multiplier=max(0.0, float(fee_multiplier)),
        )
        probe_qty = 100
        unit_fee = (
            FeeEngine.maker_fee_usd(Venue.KALSHI, ask_c, probe_qty, pair_stub) / probe_qty
            if is_maker
            else FeeEngine.taker_fee_usd(Venue.KALSHI, ask_c, probe_qty, pair_stub) / probe_qty
        )
        q_eff = min(0.995, max(0.005, ask_c / 100.0 + unit_fee))

        jump_loss_usd = max(0.0, loss_mean_adv - loss_mean_calm)
        if abs(v_eq) <= 1e-9:
            return CrossDeskTailHedgeQuote(
                equity_symbol=sym,
                equity_notional_usd=0.0,
                kalshi_ticker=tkr,
                hedge_side=hedge_side,
                kalshi_ask_cents=_r(ask_c, 2),
                effective_cost_per_contract_usd=_r(q_eff, 4),
                physical_event_prob=_r(p_ev, 4),
                adverse_state_prob=_r(p_adv, 4),
                expected_jump_loss_usd=0.0,
                min_variance_contracts_exact=0.0,
                alpha_kelly_contracts_exact=0.0,
                cvar_99_contracts_exact=0.0,
                recommended_contracts=0,
                hedge_outlay_usd=0.0,
                cvar_99_unhedged_usd=0.0,
                cvar_99_hedged_usd=0.0,
                cvar_99_reduction_usd=0.0,
                quantization_slack_usd=0.0,
                rationale=f"{sym}: zero equity notional -> 0 Kalshi hedge contracts.",
            )

        # 1. Closed-form Minimum-Variance digital hedge: N_MV^* = -Cov(dV, I_H) / Var(I_H) = jump_loss_usd
        n_mv = max(0.0, jump_loss_usd)

        # 2. Closed-form Alpha-Tilted Fractional Kelly hedge:
        #    N_opt^* = max(0, N_MV^* + (kappa * W_tot) * (p_adv - q_eff) / (p_adv * (1 - p_adv)))
        var_i = max(1e-6, p_adv * (1.0 - p_adv))
        alpha_tilt = (kappa * w_tot * (p_adv - q_eff)) / var_i
        n_kelly = max(0.0, n_mv + alpha_tilt)

        # 3. Rockafellar-Uryasev convex CVaR_alpha minimization via golden-section search
        def _cvar_at(n_cts: float) -> float:
            m0_n = loss_mean_calm + n_cts * q_eff
            m1_n = loss_mean_adv - n_cts * (1.0 - q_eff)
            return cls.mixture_cvar(
                prob_state1=p_adv,
                mean0=m0_n,
                sd0=loss_sd_calm,
                mean1=m1_n,
                sd1=loss_sd_adv,
                alpha=alpha,
            )

        cvar_unhedged = _cvar_at(0.0)
        search_hi = max(50.0, 3.0 * (jump_loss_usd + 3.0 * loss_sd_adv))
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        a_g = 0.0
        b_g = search_hi
        c_g = b_g - inv_phi * (b_g - a_g)
        d_g = a_g + inv_phi * (b_g - a_g)
        fc = _cvar_at(c_g)
        fd = _cvar_at(d_g)
        for _ in range(56):
            if fc <= fd:
                b_g = d_g
                d_g = c_g
                fd = fc
                c_g = b_g - inv_phi * (b_g - a_g)
                fc = _cvar_at(c_g)
            else:
                a_g = c_g
                c_g = d_g
                fc = fd
                d_g = a_g + inv_phi * (b_g - a_g)
                fd = _cvar_at(d_g)
        n_cvar = 0.5 * (a_g + b_g)
        if cvar_unhedged <= _cvar_at(n_cvar) + 1e-9:
            n_cvar = 0.0

        # Blend conservative floor: satisfy CVaR tail protection anchored toward Kelly when cost-effective
        target_exact = n_cvar if q_eff <= p_adv + 0.12 else min(n_cvar, 0.5 * (n_mv + n_kelly))
        budget_cap = (
            float(max_hedge_budget_usd)
            if max_hedge_budget_usd is not None
            else (0.10 * w_tot)
        )
        max_affordable_cts = max(0, int(math.floor(max(0.0, budget_cap) / q_eff + 1e-9)))
        rounded_target_cts = max(0, int(math.floor(target_exact + 0.5)))
        rec_cts = min(max_affordable_cts, rounded_target_cts)
        exact_fee = (
            FeeEngine.maker_fee_usd(Venue.KALSHI, ask_c, rec_cts, pair_stub)
            if (is_maker and rec_cts > 0)
            else (FeeEngine.taker_fee_usd(Venue.KALSHI, ask_c, rec_cts, pair_stub) if rec_cts > 0 else 0.0)
        )
        outlay_usd = (rec_cts * ask_c) / 100.0 + exact_fee if rec_cts > 0 else 0.0
        cvar_hedged = _cvar_at(float(rec_cts))
        cvar_red = max(0.0, cvar_unhedged - cvar_hedged)
        q_slack = abs(target_exact - float(rounded_target_cts)) * q_eff

        rationale = (
            f"{sym} (${v_eq:,.0f}) hedged via BUY {rec_cts} {tkr} {hedge_side} @ {ask_c:.1f}c "
            f"(N_MV={n_mv:.1f}, N_Kelly={n_kelly:.1f}, N_CVaR99={n_cvar:.1f} | "
            f"CVaR99 ${cvar_unhedged:.2f} -> ${cvar_hedged:.2f}, slack=${q_slack:.2f})."
        )
        return CrossDeskTailHedgeQuote(
            equity_symbol=sym,
            equity_notional_usd=_r(v_eq, 2),
            kalshi_ticker=tkr,
            hedge_side=hedge_side,
            kalshi_ask_cents=_r(ask_c, 2),
            effective_cost_per_contract_usd=_r(q_eff, 4),
            physical_event_prob=_r(p_ev, 4),
            adverse_state_prob=_r(p_adv, 4),
            expected_jump_loss_usd=_r(jump_loss_usd, 4),
            min_variance_contracts_exact=_r(n_mv, 4),
            alpha_kelly_contracts_exact=_r(n_kelly, 4),
            cvar_99_contracts_exact=_r(n_cvar, 4),
            recommended_contracts=rec_cts,
            hedge_outlay_usd=_r(outlay_usd, 4),
            cvar_99_unhedged_usd=_r(cvar_unhedged, 4),
            cvar_99_hedged_usd=_r(cvar_hedged, 4),
            cvar_99_reduction_usd=_r(cvar_red, 4),
            quantization_slack_usd=_r(q_slack, 4),
            rationale=rationale,
        )

    @classmethod
    def build_port8001_hedge_book(
        cls,
        total_desk_bankroll_usd: float = 15_000.0,
        *,
        include_kxnfp: bool = False,
        live_ask_overrides_cents: Optional[Dict[str, float]] = None,
    ) -> Tuple[List[CrossDeskTailHedgeQuote], float]:
        """Builds canonical Port-8001 (`SPY`/`QQQ`/`TLT`/`SMH`/`IWM` + optional `DIA`/`KXNFP`) Kalshi tail-hedge quotes."""
        safe_w = max(100.0, float(total_desk_bankroll_usd))
        scale = safe_w / 15_000.0
        base_specs: List[Tuple[str, float, str, float, float, float, float, float, float]] = [
            ("SPY", 4_500.0 * scale, "KXINX-26DEC-CRASH", 22.0, 0.24, 0.0020, 0.0085, -0.0260, 0.0175),
            ("QQQ", 3_000.0 * scale, "KXCPI-26DEC-HOT", 28.0, 0.30, 0.0025, 0.0105, -0.0320, 0.0210),
            ("TLT", 2_500.0 * scale, "KXFED-26DEC-T425", 34.0, 0.36, 0.0010, 0.0075, -0.0240, 0.0150),
            ("SMH", 2_000.0 * scale, "KXTARIFF-SEMI-26", 19.0, 0.22, 0.0030, 0.0135, -0.0420, 0.0260),
            ("IWM", 1_500.0 * scale, "KXFED-26DEC-T425", 34.0, 0.36, 0.0015, 0.0110, -0.0290, 0.0195),
        ]
        if include_kxnfp:
            base_specs.append(
                ("DIA", 1_800.0 * scale, "KXNFP-26DEC-WEAK", 26.0, 0.28, 0.0018, 0.0090, -0.0250, 0.0165)
            )
        overrides = live_ask_overrides_cents or {}
        quotes: List[CrossDeskTailHedgeQuote] = []
        for sym, notional, tkr, ask_c, p_phys, mu0, sd0, mu1, sd1 in base_specs:
            eff_ask = ask_c
            if tkr in overrides and 0.5 <= float(overrides[tkr]) <= 99.5:
                eff_ask = float(overrides[tkr])
            else:
                prefix = tkr.split("-", 1)[0]
                for ov_tkr, ov_px in overrides.items():
                    if ov_tkr.startswith(prefix) and 0.5 <= float(ov_px) <= 99.5:
                        eff_ask = float(ov_px)
                        break
            quotes.append(
                cls.compute_optimal_kalshi_hedge(
                    equity_symbol=sym,
                    equity_notional_usd=notional,
                    kalshi_ticker=tkr,
                    kalshi_yes_ask_cents=eff_ask,
                    physical_event_prob=p_phys,
                    calm_return_mean=mu0,
                    calm_return_sd=sd0,
                    crash_return_mean=mu1,
                    crash_return_sd=sd1,
                    total_desk_bankroll_usd=safe_w,
                    max_hedge_budget_usd=0.04 * safe_w,
                    is_maker=True,
                )
            )
        tot_slack = _r(sum(q.quantization_slack_usd for q in quotes), 4)
        return quotes, tot_slack


# ══════════════════════════════════════════════════════════════════════════════
# 5. DEFAULT EQUITIES & 0DTE SNAPSHOT HELPER (FOR SERVER, CLI & UI)
# ══════════════════════════════════════════════════════════════════════════════


def build_default_equities_snapshot(starting_equity_usd: float = 15_000.0) -> Dict[str, Any]:
    """
    Produces a deterministic, strictly finite JSON-safe snapshot unifying `KXINX` vs. `SPXW`
    0DTE digital wedge pricing (positive-GEX & negative-GEX regimes), Lou-Polk-Skouras
    overnight/intraday decomposition, `MES`/`MNQ`/`MBT` micro-futures ORB sizing,
    Kalshi `KXFED` ETF spillover betas, and reused Wave 2 cross-asset context.
    """
    if starting_equity_usd is None or isinstance(starting_equity_usd, bool):
        raw_eq = 15_000.0
    else:
        try:
            raw_eq = float(starting_equity_usd)
        except (TypeError, ValueError):
            raw_eq = 15_000.0
    safe_equity = max(100.0, raw_eq) if (math.isfinite(raw_eq) and raw_eq > 0.0) else 15_000.0

    kxinx_primary = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
        spot_spx=6000.0,
        strike=6000.0,
        dk=5.0,
        call_lower=12.10,
        call_upper=6.90,
        iv_at_strike=0.16,
        d_iv_d_strike=-0.00025,
        kalshi_yes_bid_cents=46.0,
        kalshi_yes_ask_cents=48.0,
        dealer_net_gex_usd_per_1pct=850_000_000.0,
        dealer_charm_usd_per_hr=120_000_000.0,
        time_years=1.0 / (252.0 * 6.5),
        risk_free_rate=0.045,
        fee_multiplier=1.0,
        clip_contracts=100,
    )

    kxinx_neg_gex = EquitiesAnd0dteSpilloverEngine.evaluate_kxinx_vs_spxw_digital_wedge(
        spot_spx=6000.0,
        strike=6010.0,
        dk=5.0,
        call_lower=7.60,
        call_upper=4.00,
        iv_at_strike=0.18,
        d_iv_d_strike=-0.00025,
        kalshi_yes_bid_cents=37.0,
        kalshi_yes_ask_cents=39.0,
        dealer_net_gex_usd_per_1pct=-650_000_000.0,
        dealer_charm_usd_per_hr=-90_000_000.0,
        time_years=1.0 / (252.0 * 6.5),
        risk_free_rate=0.045,
        fee_multiplier=1.0,
        clip_contracts=100,
    )

    overnight_sig = EquitiesAnd0dteSpilloverEngine.decompose_overnight_vs_intraday(
        prev_close=500.0,
        open_price=504.0,
        current_or_close=501.48,
        auction_imbalance_shares=450_000.0,
        avg_daily_volume_shares=50_000_000.0,
        trailing_20d_overnight_bps=12.0,
    )

    mes_orb = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
        symbol="MES",
        or_high=6010.0,
        or_low=6002.0,
        current_price=6012.0,
        atr_14d=60.0,
        rvol_pct=140.0,
        account_equity_usd=safe_equity,
        risk_frac=0.01,
        slippage_ticks=1.0,
    )
    mnq_orb = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
        symbol="MNQ",
        or_high=21120.0,
        or_low=21060.0,
        current_price=21128.0,
        atr_14d=280.0,
        rvol_pct=135.0,
        account_equity_usd=safe_equity,
        risk_frac=0.01,
        slippage_ticks=1.0,
    )
    mbt_orb = EquitiesAnd0dteSpilloverEngine.evaluate_micro_futures_orb(
        symbol="MBT",
        or_high=95400.0,
        or_low=94950.0,
        current_price=94910.0,
        atr_14d=3200.0,
        rvol_pct=120.0,
        account_equity_usd=safe_equity,
        risk_frac=0.01,
        slippage_ticks=1.0,
    )

    etf_impacts = EquitiesAnd0dteSpilloverEngine.map_kalshi_macro_to_etf_betas(
        event_ticker="KXFED-26DEC-T425",
        delta_prob=0.20,
        baseline_prob=0.50,
    )
    hedge_quotes, total_quant_slack = CrossDeskTailHedgeSolver.build_port8001_hedge_book(
        total_desk_bankroll_usd=safe_equity
    )

    return {
        "starting_equity_usd": round(safe_equity, 2),
        "pdt_eligible": safe_equity >= 25_000.0,
        "pdt_note": "FINRA Rule 4210 $25k gate (Reg Notice 26-10 phase-in through Oct 20, 2027)",
        "futures_margin_eligible": safe_equity >= 5_000.0,
        "kxinx_spxw_wedge": asdict(kxinx_primary),
        "kxinx_spxw_negative_gex_scenario": asdict(kxinx_neg_gex),
        "overnight_intraday": asdict(overnight_sig),
        "micro_futures_orb": asdict(mes_orb),
        "micro_futures_suite": [asdict(mes_orb), asdict(mnq_orb), asdict(mbt_orb)],
        "etf_macro_spillover": [asdict(item) for item in etf_impacts],
        "cross_desk_hedge_quotes": [asdict(q) for q in hedge_quotes],
        "quantization_slack_usd": total_quant_slack,
        "reused_cross_asset_context": {
            "cash_and_carry_basis": asdict(
                FuturesOfiAndBasisEngine.evaluate_cash_and_carry_basis(95_000.0, 96_250.0, 30.0)
            ),
            "earnings_iron_fly": asdict(
                EquityEarningsVrpAndPeadEngine.evaluate_earnings_iron_fly(
                    100.0, 9.5, 10.0, 1.8, [4.0, 5.5, 6.2, 7.1]
                )
            ),
            "pead_continuation_bps": EquityEarningsVrpAndPeadEngine.score_pead_continuation_bps(
                2.4, 1.8, 0.8, 4
            ),
            "etf_dispersion": SpilloverDispersionAndFomcEngine.evaluate_etf_earnings_dispersion(
                0.26, [0.50, 0.30, 0.20], [0.32, 0.28, 0.40], 0.35, 0.45, 1.20
            ),
            "fomc_zq_jump": SpilloverDispersionAndFomcEngine.extract_cme_zq_fomc_jump(
                95.54, 4.50, 30, 18, 25.0
            ),
        },
        "params": {
            "starting_equity_usd": round(safe_equity, 2),
            "risk_frac": 0.01,
            "slippage_ticks": 1.0,
        },
    }


__all__ = [
    "CrossDeskTailHedgeQuote",
    "CrossDeskTailHedgeSolver",
    "EtfSpilloverImpact",
    "EquitiesAnd0dteSpilloverEngine",
    "KxinxSpxwWedgeSignal",
    "MICRO_FUTURES_SPECS",
    "MicroFuturesOrbSignal",
    "MicroFuturesSpec",
    "OvernightIntradaySignal",
    "build_default_equities_snapshot",
]
