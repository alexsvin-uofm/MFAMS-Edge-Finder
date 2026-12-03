# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // QUANTITATIVE ALPHA & PRICING MODELS       ·░▒▓ ║
# ║ ──── Logit Market Making · Smart-Money Flow · Futures Basis · Kelly ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Quantitative Alpha Reference Suite across the Four Profitable Prediction-Market Verticals.

LITERATURE & EMPIRICAL FOUNDATIONS
----------------------------------
1. **Binary Logit Market Making & Subsidy Scoring (`LogitAvellanedaStoikovMaker`)**:
   - Standard equity Avellaneda-Stoikov (2008) assumes arithmetic Brownian motion on `(-inf, +inf)`,
     which violates `[0, 1]` contract bounds, misses heteroskedastic compression `p(1-p)` near
     certainty, and ignores unhedgeable terminal Bernoulli settlement risk `q_T^2 p_T(1-p_T)`.
   - Following Dalen (2025, *Toward Black-Scholes for Prediction Markets*, arXiv:2510.15205) and
     Feil & Nendel (2026, *Optimal Market Making in Prediction Markets*, arXiv:2607.17991), we
     map probability `p in (0, 1)` into log-odds `x = ln(p / (1 - p))`, apply inventory skew
     and spread control in logit space using structural Deadline-Resolution + Adverse-Selection
     (`DR-AS`) variance (Xi, Moallemi, Pai & Wang 2026, arXiv:2607.08199), and project back via
     the logistic sigmoid `S(x) = 1 / (1 + exp(-x))`.
   - Also implements `warproxxx/poly-maker`'s post-only dual-bid complete-set collateral merge
     (`BUY YES @ p_bid` + `BUY NO @ q_bid` -> merge into `$1.00` USDC for locked `1 - p_bid - q_bid`)
     plus Polymarket's quadratic liquidity-reward formula `((v - s) / v)^2 * b * size` with the
     mandatory `3:1` two-sided balance rule.

2. **On-Chain Informed-Wallet & Wash-Filter Pipeline (`OnChainSmartMoneyScorer`)**:
   - Across 1.72M Polymarket accounts, only `3.14%` form the informed minority driving price discovery
     (Gómez-Cram, Guo, Jensen & Kung 2026, `SSRN 6617059`; see also Nechepurenko 2026,
     `arXiv:2605.00459` on 12,708 markets for deadline-resolved information leakage), while `~25%`
     of historical share volume comes from Sybil wash rings (Sirolly et al. 2025, Columbia
     Wash-Trading Study) and raw `matchOrders()` logs double-count volume by `2x` via
     exchange-targeted summary `OrderFilled` events (Paradigm 2025).
   - Implements: (a) V2 `OrderFilled` summary-event deduplication, (b) the Columbia iterative
     Friedkin-Johnsen network wash-propensity matrix solver `x^{(k)} = 0.5 * (x^{(0)} + B x^{(k-1)})`,
     (c) Empirical-Bayes shrunk `1h-24h` post-latency markout `n / (n + K) * mean_markout`
     (filtering out ephemeral `0-1h` impact you cannot copy after Polygon block latency), and
     (d) Fill-and-Kill (`FAK`) price-cap + `10x` L2 depth execution gating.

3. **Cross-Asset Futures/Options/Sportsbook Basis & Combinatorial Arb (`CrossAssetBasisEngine`)**:
   - **CME FedWatch (`ZQ` 30-Day Fed Funds Futures)**: Extracts day-weighted implied FOMC rate
     jumps `dEFFR` and characteristic-mantissa discrete 25bp probabilities (CME FedWatch
     Methodology) as a faster macro lead-lag anchor for Kalshi `KXFED` rate pricing.
   - **Breeden-Litzenberger Skew-Adjusted Digital Call (`-dC/dK`)**: Prices `"BTC > K"` or
     Kalshi `KXINX` S&P 500 brackets from Deribit / Cboe `SPXW` options including the critical
     vega-skew correction `-Vega_BS * (d_sigma / dK)` (which materially shifts ATM digitals under steep skew).
   - **Power & Shin (1993) Sharp-Book Devigging**: Strips asymmetric favorite-longshot vig from
     Pinnacle / Circa decimal odds via exact bisection on `sum(pi_i^kappa) = 1` and Shin's
     insider-share fixed point `z` (Clarke, Kovalchik & Ingram 2017; `kachence/polymm`).
   - **NegRisk Multi-Outcome Rebalancing**: Evaluates both long `YES` Dutch books (`sum(ask_i) < 1`)
     and `NegRiskAdapter.convertPositions` `NO`-bundle conversions (`(m - 1)*(1 - f_conv)`),
     a core market-rebalancing mechanism in Saguillo et al. (2025, `arXiv:2508.03474`, `~$40M` total Polymarket arbitrage).

4. **Calibrated Domain Forecasting & Fee-Aware Multi-Bet Kelly (`ForecastAndKellyEngine`)**:
   - **Sports**: BartTorvik `Barthag` (`AdjOE^11.5 / (AdjOE^11.5 + AdjDE^11.5)`) + Bill James
     `Log5` pre-game win probability + Stern (1994) live Brownian score-lead updater.
   - **Weather**: Gneiting et al. (2005) `EMOS+` Gaussian bracket integrator with `+-0.5°F`
     NWS integer rounding continuity correction.
   - **Calibration**: Satopää-Baron-Tetlock (2014) log-odds extremizing & Hierarchical Platt scaling
     `sigmoid(a * logit(p) + b)` (Murphy 2026, `arXiv:2604.18576`, *Agentic Forecasting with Structured Linguistic Beliefs*).
   - **Sizing**: Exact quadratic-fee binary Kelly (`|p - P| <= c * P(1-P) -> 0` dead-zone),
     Baker-McHale (2013) estimation-variance shrinkage `kappa_BM`, and Kelly (1956) exact
     water-filling algorithm across mutually exclusive outcome brackets.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .fastcore_bridge import (
    _interp_pava_knots,
    _stable_sigmoid,
    fast_platt_pava_calibrate_and_murphy,
)


# ══════════════════════════════════════════════════════════════════════════════
# SHARED PROBABILITY & LOG-ODDS PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════


def clamp_prob(p: float, eps: float = 1e-6) -> float:
    """Clamps probability strictly inside `(eps, 1 - eps)` to prevent `log(0)` singularities; rejects `NaN`/`Inf`."""
    pf = float(p)
    ef = float(eps)
    if not math.isfinite(pf) or not math.isfinite(ef) or not (0.0 < ef < 0.5):
        raise ValueError(f"clamp_prob requires finite p and eps in (0, 0.5); got p={p!r}, eps={eps!r}")
    return max(ef, min(1.0 - ef, pf))


def logit(p: float) -> float:
    """Maps bounded probability `p in (0, 1)` to unconstrained log-odds `x in (-inf, +inf)`."""
    pc = clamp_prob(p)
    return math.log(pc / (1.0 - pc))


def sigmoid(x: float) -> float:
    """Numerically stable logistic map `S(x) = 1 / (1 + exp(-x))` from log-odds back to `(0, 1)`."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def std_norm_cdf(z: float) -> float:
    """Exact standard normal CDF `Phi(z)` via `math.erf` (zero external SciPy dependency)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def std_norm_pdf(z: float) -> float:
    """Exact standard normal density `phi(z) = exp(-z^2 / 2) / sqrt(2*pi)`."""
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


# ══════════════════════════════════════════════════════════════════════════════
# PILLAR 1: LOGIT AVELLANEDA-STOIKOV BINARY MARKET MAKING & REWARD SCORING
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class BinaryMakerQuote:
    """
    Post-only two-sided quote produced by `LogitAvellanedaStoikovMaker`.

    Notice the `poly-maker` dual-bid equivalence:
      Posting `SELL YES @ ask_yes_cents` is economically identical to posting a USDC-backed
      `BUY NO @ bid_no_cents = 100 - ask_yes_cents`! When both `BUY YES` and `BUY NO` fill,
      `bid_yes_cents + bid_no_cents < 100`, allowing immediate on-chain `mergePositions`
      redemption back into `$1.00` USDC without crossing the spread to unwind inventory.
    """

    reservation_yes_cents: float
    bid_yes_cents: float
    ask_yes_cents: float
    bid_no_cents: float
    spread_cents: float
    complete_set_merge_edge_cents: float
    dr_as_logit_var: float


class LogitAvellanedaStoikovMaker:
    """
    Logit-space Avellaneda-Stoikov market maker with `DR-AS` structural variance and
    Polymarket quadratic liquidity-reward optimization (Dalen 2025; Xi et al. 2026).
    """

    @staticmethod
    def dr_as_hourly_prob_variance(
        mid_prob: float,
        hours_to_resolution: float,
        spread_prob: float,
        hourly_trade_count: float,
        impact_k: float = 0.35,
    ) -> float:
        """
        Xi, Moallemi, Pai & Wang (2026, arXiv:2607.08199) Structural `DR-AS` Variance:
            h_t^2 = p(1 - p) / tau_t  +  K * sqrt(V_t) * (s_t^2 / 4)

        Combines Wright-Fisher deadline resolution variance (`p(1-p)/tau`) with square-root
        trade-count scaling of binary Glosten-Milgrom adverse selection (`s_t^2 / 4`).
        Empirically outperforms baseline ARCH/GARCH volatility benchmarks on Kalshi panels (Xi et al. 2026).
        """
        p = clamp_prob(mid_prob, 1e-4)
        tau = max(0.05, float(hours_to_resolution))
        s = max(0.0, float(spread_prob))
        v = max(0.0, float(hourly_trade_count))
        return (p * (1.0 - p)) / tau + impact_k * math.sqrt(v) * (0.25 * s * s)

    @classmethod
    def compute_quotes(
        cls,
        mid_yes_cents: float,
        inventory_yes_contracts: float,
        hours_to_resolution: float,
        current_spread_cents: float = 2.0,
        hourly_trade_count: float = 25.0,
        gamma_risk: float = 0.04,
        kappa_arrival: float = 1.8,
        min_half_spread_cents: float = 0.5,
        optimism_tax_lean_logit: float = 0.0,
    ) -> BinaryMakerQuote:
        """
        Computes inventory-skewed `BUY YES` and `SELL YES` (`BUY NO`) post-only quotes in
        log-odds coordinates:
            r_x = x_mid + optimism_lean - q * gamma * sigma_b^2 * tau
            2 * delta_x = gamma * sigma_b^2 * tau + (2 / k) * ln(1 + gamma / k)

        Why logit space matters (Dalen 2025, `arXiv:2510.15205`):
          By Ito's lemma `dp = p(1 - p) dx`, probability variance relates to logit variance via
          `sigma_p^2 = [p(1 - p)]^2 * sigma_b^2`. Quoting in `x` automatically compresses dollar
          spreads near `1c` and `99c` while widening maximally at `50c` where binary gamma peaks.
          `optimism_tax_lean_logit < 0` optionally leans quotes against retail `YES` overbetting
          documented by Bartlett & O'Hara (2026, *Adverse Selection in Prediction Markets: Evidence from Kalshi*).
        """
        p = clamp_prob(mid_yes_cents / 100.0, 0.005)
        tau = max(0.05, float(hours_to_resolution))
        h_p2 = cls.dr_as_hourly_prob_variance(
            p, tau, current_spread_cents / 100.0, hourly_trade_count
        )
        # Convert probability-space variance `h_p^2` to belief log-odds variance `sigma_b^2`
        jacobian_sq = max(1e-6, (p * (1.0 - p)) ** 2)
        sigma_b2 = min(4.0, h_p2 / jacobian_sq)

        x_mid = logit(p) + optimism_tax_lean_logit
        integrated_var = sigma_b2 * min(tau, 24.0)  # Cap horizon scaling on multi-week markets

        # Reservation log-odds shifts DOWN when long YES (`q > 0`) to attract buyers & deter sellers
        r_x = x_mid - float(inventory_yes_contracts) * gamma_risk * integrated_var
        half_delta_x = 0.5 * gamma_risk * integrated_var + (1.0 / kappa_arrival) * math.log(
            1.0 + gamma_risk / kappa_arrival
        )

        r_cents = round(sigmoid(r_x) * 100.0, 2)
        raw_bid = sigmoid(r_x - half_delta_x) * 100.0
        raw_ask = sigmoid(r_x + half_delta_x) * 100.0

        # Enforce minimum tick/fee half-spread floor around reservation price
        bid_c = round(max(1.0, min(raw_bid, r_cents - min_half_spread_cents)), 2)
        ask_c = round(min(99.0, max(raw_ask, r_cents + min_half_spread_cents)), 2)
        if bid_c >= ask_c:
            mid_round = round(0.5 * (bid_c + ask_c), 2)
            bid_c = max(1.0, round(mid_round - 0.5, 2))
            ask_c = min(99.0, round(mid_round + 0.5, 2))

        bid_no_c = round(100.0 - ask_c, 2)
        spread_c = round(ask_c - bid_c, 2)
        merge_edge_c = round(100.0 - (bid_c + bid_no_c), 2)

        return BinaryMakerQuote(
            reservation_yes_cents=r_cents,
            bid_yes_cents=bid_c,
            ask_yes_cents=ask_c,
            bid_no_cents=bid_no_c,
            spread_cents=spread_c,
            complete_set_merge_edge_cents=merge_edge_c,
            dr_as_logit_var=round(sigma_b2, 6),
        )

    @staticmethod
    def polymarket_liquidity_reward_score(
        bid_dist_cents: float,
        bid_size: float,
        ask_dist_cents: float,
        ask_size: float,
        max_qualifying_spread_cents: float,
        mid_yes_cents: float = 50.0,
        multiplier_b: float = 1.0,
    ) -> float:
        """
        Exact Polymarket Quadratic Liquidity Reward Score (`S(v, s)` + `3:1` Balance Rule):
            S_side = ((v - s) / v)^2 * b * size     for s < v (else 0)
            Q_combined = max(min(Q_bid, Q_ask), max(Q_bid, Q_ask) / 3.0)  if mid in [10c, 90c]
                         else min(Q_bid, Q_ask)

        Key Insight: Because `(v - s)^2` is quadratic while `size` is linear, quoting 1c from mid
        on a `v = 3c` pool earns `4x` more per dollar of capital than quoting 2c from mid!
        """
        v = float(max_qualifying_spread_cents)
        if v <= 0.0:
            return 0.0

        q_bid = (
            ((v - bid_dist_cents) / v) ** 2 * multiplier_b * bid_size
            if 0.0 <= bid_dist_cents < v and bid_size > 0
            else 0.0
        )
        q_ask = (
            ((v - ask_dist_cents) / v) ** 2 * multiplier_b * ask_size
            if 0.0 <= ask_dist_cents < v and ask_size > 0
            else 0.0
        )

        if 10.0 <= mid_yes_cents <= 90.0:
            return max(min(q_bid, q_ask), max(q_bid, q_ask) / 3.0)
        # Extreme tail markets (`< 10c` or `> 90c`) strictly require two-sided quoting!
        return min(q_bid, q_ask)


# ══════════════════════════════════════════════════════════════════════════════
# PILLAR 2: POLYGON ON-CHAIN SMART-MONEY SCORER & WASH-RING MATRIX FILTER
# ══════════════════════════════════════════════════════════════════════════════


# Canonical Polygon (`chainId = 137`) Exchange Contract Addresses (V1 & Apr 28, 2026+ V2)
POLY_EXCHANGE_CONTRACTS: Set[str] = {
    "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e",  # CTF Exchange V1
    "0xc5d563a36ae78145c45a50134d48a1215220f80a",  # NegRisk CTF Exchange V1
    "0xe111180000d2663c0091e4f400237545b87b996b",  # CTF Exchange V2 (pUSD)
    "0xe2222d279d744050d28e00520010520000310f59",  # NegRisk CTF Exchange V2 (pUSD)
}


@dataclass(frozen=True)
class OrderFilledLogV2:
    """Decoded Polygon `OrderFilled` event from Polymarket CTF / NegRisk Exchange V2."""

    order_hash: str
    maker: str
    taker: str
    maker_side: int           # `0` = maker BUY outcome token; `1` = maker SELL outcome token
    token_id: str
    maker_amount_filled: int  # 6-decimal `pUSD` or outcome micro-shares
    taker_amount_filled: int
    fee: int


@dataclass(frozen=True)
class CleanOnChainFill:
    """Deduplicated fill attributing exact maker and true aggressor (`taker`) roles."""

    maker: str
    taker: str
    token_id: str
    taker_bought_token: bool
    price_cents: float
    shares: float


class OnChainSmartMoneyScorer:
    """
    Deduplicates raw Polygon `OrderFilled` logs, filters Sybil wash-trading rings via the
    Columbia Friedkin-Johnsen network operator, and ranks wallets by Empirical-Bayes shrunk
    post-latency (`1h-24h`) excess markout rather than raw leaderboard PnL.
    """

    @staticmethod
    def deduplicate_v2_order_filled(logs: Iterable[OrderFilledLogV2]) -> List[CleanOnChainFill]:
        """
        Strips the `matchOrders()` 2x summary-event trap documented by Paradigm (2025):
          For every match batch, Polymarket emits `M` individual maker-fill logs (`taker` = real
          counterparty wallet) PLUS 1 summary log where `taker` equals the Exchange contract
          address itself! Dropping `taker in POLY_EXCHANGE_CONTRACTS` eliminates the 2x volume
          double-count and prevents misclassifying aggressive sweepers as passive makers.
        """
        clean: List[CleanOnChainFill] = []
        for lg in logs:
            taker_lc = lg.taker.lower()
            maker_lc = lg.maker.lower()
            if taker_lc in POLY_EXCHANGE_CONTRACTS:
                # Summary event emitted to the Exchange contract itself -> skip!
                continue

            if lg.maker_side == 0:
                # Maker BOUGHT outcome shares (`maker_amount` = pUSD, `taker_amount` = shares)
                # -> Therefore the active Taker SOLD outcome shares!
                if lg.taker_amount_filled <= 0:
                    continue
                price_c = (lg.maker_amount_filled / lg.taker_amount_filled) * 100.0
                shares = lg.taker_amount_filled / 1_000_000.0
                taker_bought = False
            else:
                # Maker SOLD outcome shares (`maker_amount` = shares, `taker_amount` = pUSD)
                # -> Therefore the active Taker BOUGHT outcome shares!
                if lg.maker_amount_filled <= 0:
                    continue
                price_c = (lg.taker_amount_filled / lg.maker_amount_filled) * 100.0
                shares = lg.maker_amount_filled / 1_000_000.0
                taker_bought = True

            clean.append(
                CleanOnChainFill(
                    maker=maker_lc,
                    taker=taker_lc,
                    token_id=lg.token_id,
                    taker_bought_token=taker_bought,
                    price_cents=round(price_c, 4),
                    shares=round(shares, 4),
                )
            )
        return clean

    @staticmethod
    def friedkin_johnsen_wash_scores(
        initial_roundtrip_propensity: Dict[str, float],
        counterparty_volumes: Dict[Tuple[str, str], float],
        iterations: int = 15,
    ) -> Dict[str, float]:
        """
        Columbia Wash-Trading Network Filter (Sirolly et al. 2025):
            x^{(k)} = 0.5 * (x^{(0)} + B * x^{(k-1)})

        where `x^{(0)}_i in [0, 1]` measures how frequently wallet `i` round-trips inventory
        flat prior to settlement, and `B_{ij}` is the row-normalized share of wallet `i`'s
        volume traded specifically against counterparty `j`. Tight Sybil rings (`A <-> B <-> C`)
        converge near `1.0` within ~12 iterations, whereas organic traders trading against
        diverse counterparties decay below `0.80`.
        """
        wallets = sorted(initial_roundtrip_propensity.keys())
        adj: Dict[str, List[Tuple[str, float]]] = {w: [] for w in wallets}
        row_totals: Dict[str, float] = {w: 0.0 for w in wallets}

        for (u, v), vol in counterparty_volumes.items():
            if u in row_totals and v in row_totals and vol > 0.0 and u != v:
                row_totals[u] += vol
                row_totals[v] += vol

        for (u, v), vol in counterparty_volumes.items():
            if u in adj and v in adj and vol > 0.0 and u != v:
                if row_totals[u] > 0:
                    adj[u].append((v, vol / row_totals[u]))
                if row_totals[v] > 0:
                    adj[v].append((u, vol / row_totals[v]))

        x_curr = {w: max(0.0, min(1.0, float(initial_roundtrip_propensity[w]))) for w in wallets}
        for _ in range(iterations):
            x_next: Dict[str, float] = {}
            for w in wallets:
                nbr_sum = sum(weight * x_curr[nbr] for nbr, weight in adj[w])
                x_next[w] = 0.5 * (initial_roundtrip_propensity[w] + nbr_sum)
            if max(abs(x_next[w] - x_curr[w]) for w in wallets) < 1e-6:
                x_curr = x_next
                break
            x_curr = x_next

        return x_curr

    @staticmethod
    def empirical_bayes_post_latency_markout(
        post_1h_to_24h_markouts_cents: Sequence[float],
        prior_pseudocount_k: float = 5.0,
    ) -> float:
        """
        Empirical-Bayes Shrinkage Markout Scorer (model-calibrated prior):
            mu_hat = (n / (n + K)) * mean(markout_{1h -> 24h})

        Why we score `1h -> 24h` drift instead of `0 -> 24h` markout:
          Most immediate post-trade markout (`0 -> 1h`) reflects transient leader self-impact and
          fast arbitrage before a follower can clear Polygon block finality.
          Scoring strictly `1h -> 24h` continuation isolates slow-diffusing fundamental alpha
          that a follower can still capture net of slippage and quadratic taker fees.
        """
        n = len(post_1h_to_24h_markouts_cents)
        if n == 0:
            return 0.0
        mean_m = sum(post_1h_to_24h_markouts_cents) / float(n)
        return (float(n) / (float(n) + prior_pseudocount_k)) * mean_m

    @staticmethod
    def should_copy_whale_fill(
        leader_price_cents: float,
        current_best_ask_cents: float,
        available_depth_within_cap: float,
        desired_copy_contracts: float,
        expected_1h_24h_markout_cents: float,
        taker_fee_coeff: float = 0.05,
        max_drift_cents: float = 1.5,
        min_depth_multiple: float = 10.0,
    ) -> bool:
        """
        Execution Gate for `OrderType.FAK` Copy Orders:
          1. Entry price drift `(ask - leader_price)` must not exceed `max_drift_cents`.
          2. L2 ask depth within cap must be `>= 10x` our copy size (avoids sweeping thin books).
          3. Shrunk `1h-24h` markout must strictly exceed `entry_drift + quadratic_taker_fee`.
        """
        drift = current_best_ask_cents - leader_price_cents
        if drift > max_drift_cents:
            return False
        if available_depth_within_cap < min_depth_multiple * desired_copy_contracts:
            return False
        p = clamp_prob(current_best_ask_cents / 100.0)
        fee_cents = taker_fee_coeff * p * (1.0 - p) * 100.0
        return expected_1h_24h_markout_cents > max(0.0, drift) + fee_cents


# ══════════════════════════════════════════════════════════════════════════════
# PILLAR 3: CROSS-ASSET FUTURES/OPTIONS/SHARP-BOOK & COMBINATORIAL ARBITRAGE
# ══════════════════════════════════════════════════════════════════════════════


class CrossAssetBasisEngine:
    """
    Exact cross-market fair-value extractors bridging CME Fed Funds futures (`ZQ`),
    Deribit / Cboe `SPXW` vanilla option smiles, Pinnacle sharp sportsbooks, and
    Polymarket `NegRisk` multi-outcome bundles.
    """

    @staticmethod
    def cme_fedwatch_25bp_probs(
        zq_meeting_month_price: float,
        zq_next_non_meeting_month_price: float,
        days_before_meeting: int,
        days_on_or_after_meeting: int,
    ) -> Dict[int, float]:
        """
        Exact CME FedWatch Methodology for a Single-Meeting FOMC Month:
            EFFR_avg = 100 - F_t = (N / D) * EFFR_start + (M / D) * EFFR_end
            EFFR_end = 100 - F_{t+1}   (anchored by adjacent non-FOMC month `t+1`)

        Decomposes expected rate change `Delta_bps = (EFFR_end - EFFR_start) * 100` via
        characteristic-mantissa (`H = |Delta_bps| / 25 = k + alpha`) into adjacent 25bp
        outcome probabilities `{sign * 25*k: 1 - alpha, sign * 25*(k+1): alpha}`.
        """
        if days_before_meeting <= 0 or days_on_or_after_meeting <= 0:
            raise ValueError("Days before and on/after FOMC meeting must both be positive.")
        total_days = float(days_before_meeting + days_on_or_after_meeting)
        effr_avg = 100.0 - float(zq_meeting_month_price)
        effr_end = 100.0 - float(zq_next_non_meeting_month_price)

        w_pre = days_before_meeting / total_days
        w_post = days_on_or_after_meeting / total_days
        effr_start = (effr_avg - w_post * effr_end) / w_pre

        delta_bps = (effr_end - effr_start) * 100.0
        sign = -1 if delta_bps < 0 else 1
        h = abs(delta_bps) / 25.0
        k = int(math.floor(h))
        alpha = round(h - k, 6)

        move_lo = sign * 25 * k if k > 0 else 0
        move_hi = sign * 25 * (k + 1)
        if alpha <= 1e-6:
            return {move_lo: 1.0}
        return {move_lo: round(1.0 - alpha, 6), move_hi: alpha}

    @staticmethod
    def breeden_litzenberger_digital_call(
        forward_price: float,
        strike: float,
        time_years: float,
        iv_at_strike: float,
        d_iv_d_strike: float = 0.0,
        risk_free_rate: float = 0.0,
    ) -> float:
        """
        Skew-Adjusted Breeden-Litzenberger (`-dC/dK`) Cash-or-Nothing Digital Call Price:
            D(K, T) = exp(-rT) * N(d_2)  -  Vega_BS(K, sigma) * (d_sigma / dK)

        CRITICAL QUANT CAVEAT:
          Using naive Black-Scholes `N(d_2)` without `-Vega_BS * (d_sigma / dK)` misprices
          S&P 500 (`SPXW` vs Kalshi `KXINX`) and crypto (`Deribit` vs Polymarket BTC) binaries
          by up to 10-24 cents under steep negative equity skew (`d_sigma / dK < 0` -> ADDS
          positive probability mass above `N(d_2)`!).
        """
        f = float(forward_price)
        k = float(strike)
        t = max(1e-6, float(time_years))
        vol = max(1e-4, float(iv_at_strike))
        disc = math.exp(-risk_free_rate * t)

        sqrt_t = math.sqrt(t)
        d1 = (math.log(f / k) + 0.5 * vol * vol * t) / (vol * sqrt_t)
        d2 = d1 - vol * sqrt_t

        # Discounted Black-76 vega `dC / d_sigma = exp(-rT) * F * phi(d1) * sqrt(T)`
        vega_bs = disc * f * std_norm_pdf(d1) * sqrt_t
        digital = disc * std_norm_cdf(d2) - vega_bs * float(d_iv_d_strike)
        return clamp_prob(digital, 1e-5)

    @staticmethod
    def devig_power(decimal_odds: Sequence[float], tol: float = 1e-10) -> List[float]:
        """
        Power Devigging (`Clarke, Kovalchik & Ingram 2017`, *Am. J. Sports Sci.* 5(6)):
            Solves sum_{i=1}^n (1 / o_i)^kappa = 1 for kappa >= 1 via bisection.

        Outperforms proportional/multiplicative devigging across sportsbooks (Pinnacle/Circa)
        because bookmakers load disproportionate overround onto longshots (`pi_i << 0.5`).
        """
        raw = [1.0 / float(o) for o in decimal_odds]
        s = sum(raw)
        if abs(s - 1.0) <= tol:
            return raw
        if s < 1.0:
            # Sub-100% booksum (already an arb!) -> normalize proportionally
            return [p / s for p in raw]

        lo, hi = 1.0, 20.0
        while sum(p ** hi for p in raw) > 1.0:
            hi *= 2.0

        for _ in range(80):
            mid = 0.5 * (lo + hi)
            val = sum(p ** mid for p in raw)
            if abs(val - 1.0) < tol:
                lo = hi = mid
                break
            if val > 1.0:
                lo = mid
            else:
                hi = mid

        kappa = 0.5 * (lo + hi)
        return [p ** kappa for p in raw]

    @staticmethod
    def devig_shin(decimal_odds: Sequence[float], tol: float = 1e-10) -> List[float]:
        """
        Shin (1992, 1993) Adverse-Selection Insider Devigging:
            p_i(z) = (sqrt(z^2 + 4*(1 - z)*pi_i^2 / S) - z) / (2*(1 - z))
            solving sum_{i=1}^n p_i(z) = 1 for insider volume fraction z in [0, 1).
        """
        raw = [1.0 / float(o) for o in decimal_odds]
        s = sum(raw)
        n = len(raw)
        if n < 2 or s <= 1.0 + tol:
            return [p / s for p in raw]

        # Note: For n == 2, Clarke et al. (2017) prove Shin's formula reduces algebraically
        # to additive margin removal `p_i = pi_i - (S - 1)/2`! For general n >= 2, bisection
        # on z in (0, (S - 1)/(n - 1)) converges to 1e-10 in ~40 steps.
        lo, hi = 0.0, min(0.99, (s - 1.0) / max(1.0, float(n - 1)) + 0.05)

        def _shin_probs(z: float) -> List[float]:
            denom = 2.0 * (1.0 - z)
            return [
                (math.sqrt(z * z + 4.0 * (1.0 - z) * (pi * pi) / s) - z) / denom
                for pi in raw
            ]

        for _ in range(80):
            mid = 0.5 * (lo + hi)
            tot = sum(_shin_probs(mid))
            if abs(tot - 1.0) < tol:
                return _shin_probs(mid)
            if tot > 1.0:
                lo = mid
            else:
                hi = mid

        return _shin_probs(0.5 * (lo + hi))

    @staticmethod
    def negrisk_bundle_arbitrage_cents(
        yes_asks_cents: Sequence[float],
        no_asks_cents: Sequence[float],
        has_exhaustive_other_bucket: bool = True,
        conversion_fee_rate: float = 0.0,
        taker_fee_rate: float = 0.0,
    ) -> Dict[str, float]:
        """
        Evaluates Polymarket Multi-Outcome (`NegRisk`) Complete-Set Rebalancing (`arXiv:2508.03474`):
          1. **Long YES Bundle (`sum(Ask_YES_i) < 100c`)**:
             Buy 1 YES share on every mutually exclusive outcome `i = 1..n` -> guaranteed `$1.00`
             payout (provided `has_exhaustive_other_bucket` is True!).
          2. **Short Rebalance via NO-Bundle `convertPositions` (`sum(Ask_NO_i) < (n - 1)*100c`)**:
             Buy 1 NO share across all `n` outcomes -> converts immediately via `NegRiskAdapter`
             into `(n - 1) * (1 - f_conv) * $1.00` USDC (a primary intra-market rebalancing
             mechanism documented in Saguillo et al. 2025, `arXiv:2508.03474`).
        """
        n = len(yes_asks_cents)
        if n < 2 or len(no_asks_cents) != n or not has_exhaustive_other_bucket:
            # Without an exhaustive partition (the `NegRiskAdapter.md` all-false tail trap!),
            # a non-listed candidate winning pays $0 on converted YES positions -> block!
            return {"long_yes_net_cents": -999.0, "short_no_convert_net_cents": -999.0}

        yes_fees = sum(
            taker_fee_rate * (a / 100.0) * (1.0 - a / 100.0) * 100.0 for a in yes_asks_cents
        )
        no_fees = sum(
            taker_fee_rate * (a / 100.0) * (1.0 - a / 100.0) * 100.0 for a in no_asks_cents
        )

        long_yes_net = 100.0 - (sum(yes_asks_cents) + yes_fees)
        short_no_payout = float(n - 1) * 100.0 * (1.0 - conversion_fee_rate)
        short_no_net = short_no_payout - (sum(no_asks_cents) + no_fees)

        return {
            "long_yes_net_cents": round(long_yes_net, 4),
            "short_no_convert_net_cents": round(short_no_net, 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# PILLAR 4: CALIBRATED FORECASTING & FEE-AWARE MULTI-BET KELLY ENGINE
# ══════════════════════════════════════════════════════════════════════════════


class ForecastAndKellyEngine:
    """
    Domain probability generators (BartTorvik Log5 + Stern live Brownian motion, EMOS+
    weather brackets, Satopaa log-odds extremizing) coupled to exact quadratic-fee Kelly
    and Kelly (1956) multi-bracket water-filling.
    """

    @staticmethod
    def barttorvik_log5_and_live_stern_wp(
        adj_oe_a: float,
        adj_de_a: float,
        adj_oe_b: float,
        adj_de_b: float,
        current_lead_a: float = 0.0,
        fraction_elapsed: float = 0.0,
        full_game_sd: float = 11.0,
    ) -> float:
        """
        1. Pre-game prior via BartTorvik `Barthag` (Pythagorean exponent `11.5`) + Bill James `Log5`:
               Barthag_i = AdjOE_i^11.5 / (AdjOE_i^11.5 + AdjDE_i^11.5)
               p_0       = p_A * (1 - p_B) / (p_A * (1 - p_B) + p_B * (1 - p_A))
        2. Live in-game Bayesian update via Stern (1994) Brownian motion score differential:
               P(Win_A | Lead_t = l) = Phi( (l + mu_spread * (1 - t)) / (sigma * sqrt(1 - t)) )
        """
        exp_p = 11.5
        p_a = (adj_oe_a ** exp_p) / ((adj_oe_a ** exp_p) + (adj_de_a ** exp_p))
        p_b = (adj_oe_b ** exp_p) / ((adj_oe_b ** exp_p) + (adj_de_b ** exp_p))
        p0 = (p_a * (1.0 - p_b)) / (p_a * (1.0 - p_b) + p_b * (1.0 - p_a))

        if fraction_elapsed <= 0.0:
            return clamp_prob(p0)
        if fraction_elapsed >= 1.0:
            return 0.9999 if current_lead_a > 0 else (0.0001 if current_lead_a < 0 else 0.5)

        # Invert pre-game win probability `p0` to implied full-game point spread `mu = sigma * Phi^{-1}(p0)`
        # using Winitzki / logit normal-quantile approximation accurate to <1e-3, or exact Newton polish:
        z0 = 0.0
        for _ in range(8):
            z0 -= (std_norm_cdf(z0) - p0) / max(1e-9, std_norm_pdf(z0))
        mu_spread = full_game_sd * z0

        rem = 1.0 - fraction_elapsed
        z_live = (current_lead_a + mu_spread * rem) / (full_game_sd * math.sqrt(rem))
        return clamp_prob(std_norm_cdf(z_live))

    @staticmethod
    def emos_temperature_bracket_prob(
        ensemble_members_f: Sequence[float],
        bracket_low_f: Optional[float],
        bracket_high_f: Optional[float],
        bias_a: float = 0.0,
        scale_b: float = 1.0,
        var_floor_c: float = 1.8,
        var_scale_d: float = 1.25,
    ) -> float:
        """
        Gneiting et al. (2005) `EMOS+` Calibrated Weather Bracket Probability:
            Y | X_1..X_m ~ N(a + b * X_bar,  c + d * S_ens^2)

        Applies exact `+-0.5°F` continuity correction (`[L - 0.5, U + 0.5)`) for NWS Daily
        Climate Report (`CLI`) integer Fahrenheit rounding, correcting raw ensemble
        underdispersion via minimum-CRPS Gaussian calibration (Gneiting et al. 2005).
        """
        m = len(ensemble_members_f)
        if m == 0:
            raise ValueError("Ensemble forecast list cannot be empty.")
        mean_x = sum(ensemble_members_f) / float(m)
        ens_var = (
            sum((x - mean_x) ** 2 for x in ensemble_members_f) / float(m - 1) if m > 1 else 0.0
        )

        mu = bias_a + scale_b * mean_x
        sigma = math.sqrt(max(0.05, var_floor_c + var_scale_d * ens_var))

        cdf_hi = (
            1.0
            if bracket_high_f is None
            else std_norm_cdf((float(bracket_high_f) + 0.5 - mu) / sigma)
        )
        cdf_lo = (
            0.0
            if bracket_low_f is None
            else std_norm_cdf((float(bracket_low_f) - 0.5 - mu) / sigma)
        )
        return max(0.0, min(1.0, cdf_hi - cdf_lo))

    @staticmethod
    def fit_platt_pava_calibrator(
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
        Fits Centered-Prior L2 Platt Scaling + Weighted PAVA Isotonic Blend + Epistemic Kelly
        Standard Errors + Murphy (1973) Exact 3-Term Brier Decomposition via `mfams_fastcore v0.8.0`.
        """
        return fast_platt_pava_calibrate_and_murphy(
            train_probs=train_probs,
            train_outcomes=train_outcomes,
            eval_probs=eval_probs,
            eval_outcomes=eval_outcomes,
            eval_market_mids=eval_market_mids,
            weights=weights,
            l2_reg=l2_reg,
            isotonic_blend=isotonic_blend,
            n_bins=n_bins,
        )

    @staticmethod
    def extremize_platt(
        prob: float,
        slope_a: float = 1.45,
        intercept_b: float = 0.0,
        calibrator: Optional[Mapping[str, Any]] = None,
    ) -> float:
        """
        Satopää-Baron-Tetlock (2014) Log-Odds Extremizing / Platt-PAVA Hybrid Calibration:
            p^* = (1 - alpha_iso) * sigmoid(a * logit(p) + b) + alpha_iso * PAVA(p)

        When `calibrator` (from `fit_platt_pava_calibrator`) is supplied, evaluates both its
        fitted `(platt_slope_a, platt_intercept_b)` Platt curve and `(pava_knot_xs, pava_knot_ys)`
        isotonic blend (`0.000000` parity with `calibrated_probs`); when `calibrator=None`
        (default), preserves `(slope_a=1.45, intercept_b=0.0)` behavior 100%.
        """
        if calibrator is not None:
            pf = float(prob)
            if not math.isfinite(pf):
                raise ValueError(f"extremize_platt requires finite prob; got {prob!r}")
            eff_a = float(calibrator.get("platt_slope_a", slope_a))
            eff_b = float(calibrator.get("platt_intercept_b", intercept_b))
            raw_iso = float(calibrator.get("isotonic_blend", 0.0))
            if not math.isfinite(eff_a) or not math.isfinite(eff_b) or not math.isfinite(raw_iso):
                raise ValueError(
                    "calibrator platt_slope_a, platt_intercept_b, and isotonic_blend must be finite"
                )
            pc = max(1e-4, min(1.0 - 1e-4, pf))
            p_platt = _stable_sigmoid(eff_a * math.log(pc / (1.0 - pc)) + eff_b)
            raw_kxs = calibrator.get("pava_knot_xs")
            raw_kys = calibrator.get("pava_knot_ys")
            alpha_iso = max(0.0, min(1.0, raw_iso))
            if raw_kxs and raw_kys and alpha_iso > 0.0:
                kxs = [float(x) for x in raw_kxs]
                kys = [float(y) for y in raw_kys]
                if len(kxs) != len(kys) or any(
                    (not math.isfinite(x)) or (not math.isfinite(y)) for x, y in zip(kxs, kys)
                ):
                    raise ValueError("calibrator pava_knot_xs and pava_knot_ys must be equal-length finite lists")
                p_iso = _interp_pava_knots(pf, kxs, kys)
                p_cal = max(1e-4, min(1.0 - 1e-4, (1.0 - alpha_iso) * p_platt + alpha_iso * p_iso))
            else:
                p_cal = max(1e-4, min(1.0 - 1e-4, p_platt))
            return round(p_cal, 6)
        return sigmoid(slope_a * logit(prob) + intercept_b)

    @staticmethod
    def fee_adjusted_kelly_fraction(
        calibrated_prob: float,
        ask_yes_cents: float,
        taker_fee_coeff: float = 0.07,
        prob_std_error: float = 0.0,
        fractional_cap_kappa: float = 0.5,
    ) -> float:
        """
        Exact Fee-Adjusted Binary Kelly with Baker-McHale (2013) Estimation-Error Shrinkage:
            P_eff = P + c_fee * P * (1 - P)
            f_full = max(0, (p - P_eff) / (1 - P_eff))     [0 inside quadratic dead-zone!]
            kappa_BM = (p*b - q)^2 / ((p*b - q)^2 + (1 + b)^2 * sigma_p^2)

        Automatically returns `0.0` inside the quadratic taker-fee no-trade band
        `p - P <= c_fee * P * (1 - P)` and shrinks smoothly toward `0` as model standard
        error `prob_std_error` increases.
        """
        p = clamp_prob(calibrated_prob)
        raw_p = clamp_prob(ask_yes_cents / 100.0)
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
        return round(f_full * bm_shrink * fractional_cap_kappa, 6)

    @staticmethod
    def kelly_1956_mutually_exclusive_slate(
        calibrated_probs: Sequence[float],
        effective_asks_prob: Sequence[float],
    ) -> List[float]:
        """
        Kelly (1956, *Bell System Technical Journal*) Exact Water-Filling Algorithm for `M`
        Mutually Exclusive Brackets (`sum(p_s) = 1`, `sum(P_eff_s) > 1` track overround):
          1. Rank brackets in descending gross edge ratio `p_s / P_eff_s`.
          2. Find active cutoff `t` minimizing cash-reserve threshold:
                 b^* = (1 - sum_{s <= t} p_s) / (1 - sum_{s <= t} P_eff_s)
             subject to `sum_{s <= t} P_eff_s < 1` and `p_t / P_eff_t > b^*`.
          3. Optimal simultaneous bankroll allocation is `a_s^* = max(0, p_s - b^* * P_eff_s)`.
        """
        m = len(calibrated_probs)
        if m == 0 or len(effective_asks_prob) != m:
            raise ValueError("Probability and price vectors must have equal non-zero length.")

        indexed = sorted(
            range(m),
            key=lambda i: calibrated_probs[i] / max(1e-9, effective_asks_prob[i]),
            reverse=True,
        )

        b_star = 1.0
        sum_p = 0.0
        sum_price = 0.0

        for idx in indexed:
            p_i = calibrated_probs[idx]
            c_i = effective_asks_prob[idx]
            ratio = p_i / max(1e-9, c_i)
            if ratio <= b_star or (sum_price + c_i) >= 0.999999:
                break
            sum_p += p_i
            sum_price += c_i
            b_star = (1.0 - sum_p) / (1.0 - sum_price)

        alloc = [0.0] * m
        for i in range(m):
            alloc[i] = round(max(0.0, calibrated_probs[i] - b_star * effective_asks_prob[i]), 6)
        return alloc
