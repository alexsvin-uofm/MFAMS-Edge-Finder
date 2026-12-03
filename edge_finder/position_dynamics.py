"""
╔══════════════════════════════════════════════════════════════════════════════╗
║ ▓▓▒▒░░ MFAMS EDGE FINDER · LAYER 10: POSITION PATHOLOGIES & BIG MOVERS ░░▒▒▓ ║
║──────────────────────────────────────────────────────────────────────────────║
║ Module:      edge_finder/position_dynamics.py                                ║
║ Purpose:     First-principles analytical & execution engines governing the   ║
║              lifecycle of specific binary position archetypes and violent    ║
║              ("Big Mover") price jumps across Kalshi & Polymarket:           ║
║                                                                              ║
║   1. `DualSpaceBinaryGreeks`                                                 ║
║      Couples Dalen (2025, arXiv:2510.15205) Belief-Space Logit Jump-Diffusion║
║      Greeks (`Delta_x`, `Gamma_x`, `LogitTheta`, `BeliefVega`) with          ║
║      Underlying Spot-Space Digital Greeks (`Delta_S`, `Gamma_S`, `Charm`,    ║
║      `Vanna`), explaining the `$0.40-$0.50` pin-risk/fee valley and          ║
║      quiet-period longshot bleed.                                            ║
║                                                                              ║
║   2. `BigMoverJumpClassifier`                                                ║
║      Separates permanent informed cascades from transient liquidity-vacuum   ║
║      overreactions and final-minute settlement pushes using Glosten-Harris   ║
║      (`lambda_perm` vs. `lambda_trans`), model-calibrated Signal Credibility ║
║      scoring (`PR`, `1 - TS`, Sybil-cleaned `HHI`), and salience/illiquidity ║
║      underreaction heuristics. Avoids Polymarket WS `change_side` (use       ║
║      on-chain `OrderFilled` where needed; Dubach (2026, arXiv:2604.24366) /  ║
║      Paradigm (2025)).                                                       ║
║                                                                              ║
║   3. `LadderLagMonotonicityScanner`                                          ║
║      Detects fee-adjusted Layer-3 `Above K` threshold monotonicity           ║
║      inversions (`b_tilde(K_high) > a_tilde(K_low)`) and post-shock OTM      ║
║      upper-tail volatility lag while penalizing non-atomic legging delay     ║
║      via a model-calibrated Poisson leg-failure guard.                       ║
║                                                                              ║
║   4. `TwapPartialSumLockInEngine`                                            ║
║      Exact Brownian-bridge conditional settlement pricer during the final    ║
║      60 seconds of Kalshi `KXBTC15M` (CF Benchmarks BRTI 60-print mean) and  ║
║      Polymarket 60-second Chainlink TWAP binaries—fading 5s perp liquidation ║
║      wicks once `k >= 38..50` samples mathematically lock in the mean.       ║
║                                                                              ║
║   5. `BondCarryWipeoutAnalyzer`                                              ║
║      Evaluates `92c-99.5c` "Bond Harvesting" net of Annualized Settlement    ║
║      Wedge `ASW(tau)` (Gebele & Matthes 2026), Jon Becker (2026, *The         ║
║      Microstructure of Wealth Transfer in Prediction Markets*) YES/NO         ║
║      Optimism Tax heuristics, and UMA dispute lockup/wipeout hazard,         ║
║      solving the optimal pre-settlement recycle price `p_exit^*`.            ║
║                                                                              ║
║   6. `TailConvexityResaleOptimizer`                                          ║
║      Reconciles Doob optional stopping + discrete tick quantization with     ║
║      model-calibrated Platt calibration (`DOMAIN_PLATT_SLOPES`) to contrast  ║
║      longshot hold-to-expiry bleed vs. maker-posted pre-catalyst gamma       ║
║      resale and weather `NO` bust-day tail opportunities.                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _clamp_prob(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def _logit(p: float) -> float:
    pc = _clamp_prob(p)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        ez = math.exp(-x)
        return 1.0 / (1.0 + ez)
    ez = math.exp(x)
    return ez / (1.0 + ez)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DUAL-SPACE BINARY GREEKS (BELIEF LOGIT-JD + SPOT DIGITAL ASYMPTOTICS)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BeliefLogitGreeks:
    """
    Intrinsic belief-space sensitivities under Dalen (2025, arXiv:2510.15205) Risk-Neutral Logit
    Jump-Diffusion (`https://arxiv.org/html/2510.15205v2`):
        dx_t = mu_Q(t, x_t) dt + sigma_b dW_t + int z N_tilde(dt, dz)
        p_t  = S(x_t) = 1 / (1 + e^{-x_t})
    """

    prob: float
    log_odds: float
    delta_x: float                 # dp / dx = p(1 - p)
    gamma_x: float                 # d^2p / dx^2 = p(1 - p)(1 - 2p)
    martingale_logit_drift: float  # mu_Q(x): required log-odds drift so E^Q[dp_t] = 0
    quiet_period_dp_dt: float      # expected probability bleed per unit time if jumps = 0
    belief_vega: float             # sensitivity scaling ~ [p(1 - p)]^2 * sigma_b
    quadratic_taker_drag: float    # c_fee * p * (1 - p)


@dataclass(frozen=True)
class SpotDigitalGreeks:
    """
    Underlying asset-space sensitivities for strike-based binary call `1{S_T > K}`
    with zero-rate Black-Scholes digital kernel `P(S, tau) = Phi(d_2)`.
    """

    prob_itm: float
    d1: float
    d2: float
    delta_spot: float              # dP / dS = phi(d2) / (S * sigma * sqrt(tau))
    gamma_spot: float              # d^2P / dS^2 = -phi(d2) * d1 / (S^2 * sigma^2 * tau)
    vega_spot: float               # dP / d(sigma) = -phi(d2) * d1 / sigma
    theta_spot: float              # dP / dt (per year, negative of dP / d_tau)
    charm_spot: float              # -d(Delta_S) / d_tau
    vanna_spot: float              # d(Delta_S) / d(sigma)
    ntm_pin_hazard_score: float    # Diverges ~ 1/tau near S == K (triggers MM quote pull)


class DualSpaceBinaryGreeks:
    """
    Computes exact sensitivities in both log-odds belief space (for non-asset event
    contracts) and underlying spot space (for BTC / SPX / CPI / Weather strike ladders).
    """

    @staticmethod
    def compute_belief_greeks(
        prob: float,
        sigma_b: float,
        jump_intensity: float = 0.0,
        mean_jump_logit: float = 0.0,
        std_jump_logit: float = 0.0,
        fee_coeff: float = 0.07,
    ) -> BeliefLogitGreeks:
        p = _clamp_prob(prob, 1e-5)
        x = _logit(p)
        s1 = p * (1.0 - p)
        s2 = s1 * (1.0 - 2.0 * p)

        gh_nodes = (-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287)
        gh_weights = (0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324)

        jump_comp = 0.0
        if jump_intensity > 0.0 and (abs(mean_jump_logit) > 1e-9 or std_jump_logit > 1e-9):
            acc = 0.0
            for node, w in zip(gh_nodes, gh_weights):
                z = mean_jump_logit + math.sqrt(2.0) * std_jump_logit * node
                acc += w * (_sigmoid(x + z) - p)
            jump_comp = jump_intensity * (acc / math.sqrt(math.pi))

        mu_q = -(0.5 * s2 * (sigma_b ** 2) + jump_comp) / max(1e-12, s1)
        quiet_dp_dt = -jump_comp

        return BeliefLogitGreeks(
            prob=p,
            log_odds=x,
            delta_x=s1,
            gamma_x=s2,
            martingale_logit_drift=mu_q,
            quiet_period_dp_dt=quiet_dp_dt,
            belief_vega=(s1 * s1) * sigma_b,
            quadratic_taker_drag=fee_coeff * s1,
        )

    @staticmethod
    def compute_spot_digital_greeks(
        spot: float,
        strike: float,
        tau_years: float,
        sigma_annual: float,
    ) -> SpotDigitalGreeks:
        tau = max(1e-8, tau_years)
        sig = max(1e-6, sigma_annual)
        s = max(1e-9, spot)
        k = max(1e-9, strike)
        sqrt_tau = math.sqrt(tau)

        d2 = (math.log(s / k) - 0.5 * sig * sig * tau) / (sig * sqrt_tau)
        d1 = d2 + sig * sqrt_tau
        phi_d2 = _norm_pdf(d2)
        prob = _norm_cdf(d2)

        delta_s = phi_d2 / (s * sig * sqrt_tau)
        gamma_s = -(phi_d2 * d1) / (s * s * sig * sig * tau)
        vega_s = -(phi_d2 * d1) / sig
        dd2_dtau = -0.5 * math.log(s / k) / (sig * (tau ** 1.5)) - 0.25 * sig / sqrt_tau
        theta_s = -phi_d2 * dd2_dtau

        charm_s = (phi_d2 / (2.0 * s * sig * (tau ** 1.5))) * (1.0 - d1 * d2)
        vanna_s = -(phi_d2 / (s * sig * sig * sqrt_tau)) * (1.0 - d1 * d2)
        pin_hazard = phi_d2 * math.sqrt((1.0 / (365.0 * 24.0)) / tau)

        return SpotDigitalGreeks(
            prob_itm=prob,
            d1=d1,
            d2=d2,
            delta_spot=delta_s,
            gamma_spot=gamma_s,
            vega_spot=vega_s,
            theta_spot=theta_s,
            charm_spot=charm_s,
            vanna_spot=vanna_s,
            ntm_pin_hazard_score=pin_hazard,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 2. BIG-MOVER JUMP CLASSIFIER (CONTINUATION DRIFT VS. VACUUM MEAN-REVERSION)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class JumpWindowObservation:
    prob_path: Sequence[float]
    signed_flows: Sequence[float]
    buy_volume_usd: float
    sell_volume_usd: float
    sybil_cleaned_wallet_shares: Sequence[float]
    resting_depth_ratio_vs_baseline: float
    underlying_spot_depth_ratio: float = 1.0
    seconds_to_settlement: float = 86_400.0
    final_bin_flow_multiple: float = 1.0
    has_verified_primary_catalyst: bool = False


@dataclass(frozen=True)
class BigMoverClassification:
    regime: str
    logit_persistence_pr: float
    two_sidedness_ts: float
    sybil_cleaned_hhi: float
    glosten_harris_perm_share: float
    supervised_credibility_prob: float
    expected_15m_continuation_cents: float
    recommended_action: str


class BigMoverJumpClassifier:
    # Model-calibrated heuristic constants (prior defaults, not raw exchange constants):
    _HEURISTIC_GH_PERM_PRIOR = 0.455
    _HEURISTIC_PUSH_FLOW_MULTIPLE = 16.11
    _HEURISTIC_PUSH_REVERT_COEFF = -0.255

    @staticmethod
    def glosten_harris_perm_ratio(
        prob_path: Sequence[float],
        signed_flows: Sequence[float],
    ) -> float:
        n = min(len(prob_path) - 1, len(signed_flows))
        if n < 3:
            return 0.455  # Model-calibrated fallback prior when sample path < 3 steps

        dx = [_logit(prob_path[i + 1]) - _logit(prob_path[i]) for i in range(n)]
        q_lvl = list(signed_flows[:n])
        dq = [q_lvl[0]] + [q_lvl[i] - q_lvl[i - 1] for i in range(1, n)]

        s11 = sum(x * x for x in q_lvl) + 1e-9
        s12 = sum(x * z for x, z in zip(q_lvl, dq))
        s22 = sum(z * z for z in dq) + 1e-9
        y1 = sum(x * y for x, y in zip(q_lvl, dx))
        y2 = sum(z * y for z, y in zip(dq, dx))

        det = s11 * s22 - s12 * s12
        if abs(det) <= 1e-12:
            return 0.455  # Model-calibrated fallback prior for singular covariance matrix
        lam_perm = max(0.0, (s22 * y1 - s12 * y2) / det)
        lam_trans = max(0.0, (-s12 * y1 + s11 * y2) / det)
        denom = lam_perm + lam_trans
        if denom <= 1e-12:
            return 0.455  # Model-calibrated fallback prior when flow impact is near zero
        return lam_perm / denom

    @classmethod
    def classify(cls, obs: JumpWindowObservation) -> BigMoverClassification:
        if len(obs.prob_path) < 2:
            raise ValueError("prob_path must contain at least 2 observations")

        p0, p_end = obs.prob_path[0], obs.prob_path[-1]
        raw_jump = p_end - p0

        # Heuristic final-30s manipulation push gate (16.11 = calibrated flow-surge threshold)
        if (
            obs.seconds_to_settlement <= 30.0
            and obs.final_bin_flow_multiple >= cls._HEURISTIC_PUSH_FLOW_MULTIPLE
            and obs.resting_depth_ratio_vs_baseline <= 0.50
            and obs.underlying_spot_depth_ratio >= 1.0
        ):
            return BigMoverClassification(
                regime="MANIPULATION_PUSH",
                logit_persistence_pr=0.0,
                two_sidedness_ts=0.0,
                sybil_cleaned_hhi=sum(s * s for s in obs.sybil_cleaned_wallet_shares),
                glosten_harris_perm_share=0.0,
                supervised_credibility_prob=0.02,
                expected_15m_continuation_cents=cls._HEURISTIC_PUSH_REVERT_COEFF * raw_jump * 100.0,
                recommended_action=(
                    "PULL NTM MAKER QUOTES IMMEDIATELY; do NOT hold 90c-99c naked "
                    "into short-tenor spot close (elevated flip hazard); only fade if "
                    "60s TWAP/BRTI partial sum mathematically locks in settlement."
                ),
            )

        logits = [_logit(p) for p in obs.prob_path]
        net_logit = abs(logits[-1] - logits[0])
        path_logit = sum(abs(logits[i + 1] - logits[i]) for i in range(len(logits) - 1))
        pr = net_logit / max(1e-9, path_logit)

        tot_vol = max(1e-9, obs.buy_volume_usd + obs.sell_volume_usd)
        ts = 1.0 - abs(obs.buy_volume_usd - obs.sell_volume_usd) / tot_vol

        hhi = sum(s * s for s in obs.sybil_cleaned_wallet_shares) if obs.sybil_cleaned_wallet_shares else 0.05
        hhi = max(0.0, min(1.0, hhi))

        gh_perm = cls.glosten_harris_perm_ratio(obs.prob_path, obs.signed_flows)

        # Model-calibrated heuristic logistic weights for Signal Credibility Index (SCI)
        sci_logit = (
            -5.60
            + 6.29 * pr
            + 3.99 * (1.0 - ts)
            - 4.84 * (1.0 - hhi)
            + 2.40 * (gh_perm - cls._HEURISTIC_GH_PERM_PRIOR)
            + (1.10 if obs.has_verified_primary_catalyst else 0.0)
        )
        cred_prob = _sigmoid(sci_logit)

        if cred_prob >= 0.60:
            # Model-calibrated underreaction beta & 15m drift projection heuristics (0.54 / 0.638 / 0.484)
            beta_impact = 0.54 if obs.resting_depth_ratio_vs_baseline < 0.70 else 0.638
            implied_gap = raw_jump * ((1.0 - beta_impact) / beta_impact)
            drift_15m_cents = 0.484 * implied_gap * 100.0
            return BigMoverClassification(
                regime="INFORMED_CONTINUATION",
                logit_persistence_pr=pr,
                two_sidedness_ts=ts,
                sybil_cleaned_hhi=hhi,
                glosten_harris_perm_share=gh_perm,
                supervised_credibility_prob=cred_prob,
                expected_15m_continuation_cents=drift_15m_cents,
                recommended_action=(
                    "JOIN CONTINUATION VIA PASSIVE BID SKEWING (never cross wide taker "
                    "spreads on the headline contract) AND immediately scan Layer-3 "
                    "`Above K` adjacent strikes for lagging monotonicity arbs."
                ),
            )

        # Model-calibrated mean-reversion fraction heuristic (0.545 baseline + 0.275 * uncredibility)
        reversion_frac = 0.545 + 0.275 * (1.0 - cred_prob)
        rev_15m_cents = -reversion_frac * raw_jump * 100.0
        return BigMoverClassification(
            regime="VACUUM_OVERREACTION",
            logit_persistence_pr=pr,
            two_sidedness_ts=ts,
            sybil_cleaned_hhi=hhi,
            glosten_harris_perm_share=gh_perm,
            supervised_credibility_prob=cred_prob,
            expected_15m_continuation_cents=rev_15m_cents,
            recommended_action=(
                "SUPPLY PASSIVE OPPOSITE-SIDE MAKER LIQUIDITY (0% Poly maker fee + "
                "rebate) into retail overshoot after verifying settlement `ancillaryData` "
                "/ CFTC rule text has NOT been satisfied."
            ),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 3. MULTI-STRIKE LADDER LAG & MONOTONICITY / TAIL SCANNER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ThresholdStrikeQuote:
    market_id: str
    strike: float
    best_bid_prob: float
    best_ask_prob: float
    top_size_contracts: float
    taker_fee_coeff: float = 0.0175


@dataclass(frozen=True)
class MonotonicityViolationSignal:
    low_strike_market_id: str
    high_strike_market_id: str
    k_low: float
    k_high: float
    net_ask_low: float
    net_bid_high: float
    guaranteed_floor_edge_cents: float
    legging_adjusted_ev_cents: float
    executable_contracts: float


class LadderLagMonotonicityScanner:
    @staticmethod
    def scan_threshold_ladder(
        quotes: Sequence[ThresholdStrikeQuote],
        execution_delay_sec: float = 0.35,
        adverse_legging_cost_prob: float = 0.035,
    ) -> List[MonotonicityViolationSignal]:
        ordered = sorted(quotes, key=lambda q: q.strike)
        signals: List[MonotonicityViolationSignal] = []
        # Model-calibrated Poisson legging-hazard rate (0.25/sec prior)
        p_leg_fail = 1.0 - math.exp(-0.25 * max(0.0, execution_delay_sec))

        for i in range(len(ordered)):
            ql = ordered[i]
            fee_low = ql.taker_fee_coeff * ql.best_ask_prob * (1.0 - ql.best_ask_prob)
            net_ask_low = ql.best_ask_prob + fee_low

            for j in range(i + 1, len(ordered)):
                qh = ordered[j]
                if qh.strike <= ql.strike:
                    continue
                fee_high = qh.taker_fee_coeff * qh.best_bid_prob * (1.0 - qh.best_bid_prob)
                net_bid_high = qh.best_bid_prob - fee_high

                floor_edge = net_bid_high - net_ask_low
                if floor_edge <= 0.0:
                    continue

                leg_adj_ev = (1.0 - p_leg_fail) * floor_edge - p_leg_fail * adverse_legging_cost_prob
                if leg_adj_ev > 0.0:
                    signals.append(
                        MonotonicityViolationSignal(
                            low_strike_market_id=ql.market_id,
                            high_strike_market_id=qh.market_id,
                            k_low=ql.strike,
                            k_high=qh.strike,
                            net_ask_low=net_ask_low,
                            net_bid_high=net_bid_high,
                            guaranteed_floor_edge_cents=floor_edge * 100.0,
                            legging_adjusted_ev_cents=leg_adj_ev * 100.0,
                            executable_contracts=min(ql.top_size_contracts, qh.top_size_contracts),
                        )
                    )

        signals.sort(key=lambda s: s.legging_adjusted_ev_cents, reverse=True)
        return signals


# ══════════════════════════════════════════════════════════════════════════════
# 4. 60-SECOND TWAP / CF BENCHMARKS BRTI PARTIAL-SUM LOCK-IN ENGINE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class TwapLockInSignal:
    observed_seconds: int
    remaining_seconds: int
    locked_partial_mean: float
    required_remaining_mean: float
    analytical_win_prob: float
    net_edge_over_market_cents: float
    is_near_deterministic_lockin: bool


class TwapPartialSumLockInEngine:
    @staticmethod
    def evaluate_window(
        observed_prints: Sequence[float],
        strike: float,
        sigma_per_sqrt_sec: float,
        market_yes_ask_prob: float,
        total_window_seconds: int = 60,
        taker_fee_coeff: float = 0.07,
    ) -> TwapLockInSignal:
        k = len(observed_prints)
        if k == 0 or k > total_window_seconds:
            raise ValueError("observed_prints length must be in 1..total_window_seconds")

        m = total_window_seconds - k
        partial_sum = sum(observed_prints)
        s_now = observed_prints[-1]

        if m == 0:
            win_prob = 1.0 if (partial_sum / total_window_seconds) >= strike else 0.0
            req_rem = strike
        else:
            req_rem = (total_window_seconds * strike - partial_sum) / m
            numer = partial_sum + m * s_now - total_window_seconds * strike
            sum_sq = m * (m + 1) * (2 * m + 1) / 6.0
            denom = max(1e-9, sigma_per_sqrt_sec * math.sqrt(sum_sq))
            win_prob = _norm_cdf(numer / denom)

        fee = taker_fee_coeff * market_yes_ask_prob * (1.0 - market_yes_ask_prob)
        net_edge = win_prob - (market_yes_ask_prob + fee)

        return TwapLockInSignal(
            observed_seconds=k,
            remaining_seconds=m,
            locked_partial_mean=partial_sum / k,
            required_remaining_mean=req_rem,
            analytical_win_prob=win_prob,
            net_edge_over_market_cents=net_edge * 100.0,
            is_near_deterministic_lockin=(win_prob >= 0.995 or win_prob <= 0.005),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 5. BOND CARRY (`92c-99.5c`) WIPEOUT & PRE-DISPUTE RECYCLE OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BondCarryAssessment:
    entry_price_prob: float
    side: str
    implied_settlement_wedge_apy: float
    hold_to_par_net_ev_cents: float
    hold_to_par_annualized_yield: float
    pre_dispute_recycle_price: float
    recycle_annualized_yield: float
    prefer_pre_settlement_recycle: bool
    verdict: str


class BondCarryWipeoutAnalyzer:
    @staticmethod
    def evaluate_bond(
        entry_price_prob: float,
        side: str,
        days_to_event_close: float,
        dispute_prob: float = 0.010,
        dispute_delay_days: float = 5.0,
        non_fundamental_wipeout_prob: float = 0.004,
        fundamental_loss_prob: Optional[float] = None,
        is_maker_entry: bool = True,
        fee_coeff: float = 0.0,
        opportunity_hurdle_apy: float = 0.35,
    ) -> BondCarryAssessment:
        p = _clamp_prob(entry_price_prob, 1e-4)
        side_up = side.upper()
        if fundamental_loss_prob is None:
            tail = 1.0 - p
            # Model-calibrated NO vs YES asymmetry multipliers (0.68 / 1.12 heuristic optimism tax priors)
            fundamental_loss_prob = 0.68 * tail if side_up == "NO" else 1.12 * tail

        entry_fee = 0.0 if is_maker_entry else fee_coeff * p * (1.0 - p)
        cost = p + entry_fee

        p_win_settle = max(0.0, (1.0 - fundamental_loss_prob) * (1.0 - non_fundamental_wipeout_prob))
        ev_settle = p_win_settle * 1.0 - cost
        # 0.03d baseline settlement lag + dispute probability * dispute delay
        eff_lock_settle = max(0.05, days_to_event_close + 0.03 + dispute_prob * dispute_delay_days)
        apy_settle = (ev_settle / cost) * (365.0 / eff_lock_settle)
        asw = (1.0 / p) ** (365.0 / max(0.1, days_to_event_close)) - 1.0

        # Heuristic pre-dispute recycle haircut & survival priors (0.35 / 0.002 / 0.008 / 0.996 / 0.85 / 0.02)
        exit_haircut = min(0.008, 0.35 * (1.0 - p) + 0.002)
        p_exit = min(0.996, 1.0 - exit_haircut)
        p_survive_to_recycle = max(0.0, 1.0 - 0.85 * fundamental_loss_prob)
        ev_recycle = p_survive_to_recycle * p_exit + (1.0 - p_survive_to_recycle) * 0.02 - cost
        eff_lock_recycle = max(0.04, days_to_event_close - 0.02)
        apy_recycle = (ev_recycle / cost) * (365.0 / eff_lock_recycle)

        net_excess_settle = apy_settle - opportunity_hurdle_apy
        net_excess_recycle = apy_recycle - opportunity_hurdle_apy
        prefer_recycle = (p_exit > cost) and (net_excess_recycle > net_excess_settle)

        best_apy = max(apy_settle, apy_recycle)
        if best_apy < opportunity_hurdle_apy or max(ev_settle, ev_recycle) <= 0.0:
            verdict = "REJECT_BOND_TRAP"
        elif prefer_recycle:
            verdict = "HARVEST_AND_RECYCLE_PRE_CLOSE"
        else:
            verdict = "HOLD_DETERMINISTIC_TO_PAR"

        return BondCarryAssessment(
            entry_price_prob=p,
            side=side_up,
            implied_settlement_wedge_apy=asw,
            hold_to_par_net_ev_cents=ev_settle * 100.0,
            hold_to_par_annualized_yield=apy_settle,
            pre_dispute_recycle_price=p_exit,
            recycle_annualized_yield=apy_recycle,
            prefer_pre_settlement_recycle=prefer_recycle,
            verdict=verdict,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 6. LONGSHOT / CHEAP OPTIONALITY (`1c-15c`) GAMMA RESALE OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class LongshotArchetypeEvaluation:
    entry_price_prob: float
    domain: str
    platt_calibration_slope_b: float
    calibrated_true_win_prob: float
    hold_to_expiry_roi_pct: float
    pre_catalyst_resale_target_prob: float
    first_passage_hit_prob: float
    active_resale_roi_pct: float
    recommended_playbook: str


class TailConvexityResaleOptimizer:
    """
    Reconciles Doob's Optional Stopping Theorem with longshot resale & calibration dynamics:
      - On a continuous frictionless martingale `p_t`, NO stopping rule `tau <= T`
        can create positive EV from zero-edge entry (`E[p_tau] = p_0`).
      - Two structural mechanisms explain why passive maker longshot resale and weather
        NO tails can diverge from naive hold-to-expiry longshot bleed (Cardozo &
        Rivero-Wildemauwe 2026; Jon Becker 2026, *The Microstructure of Wealth Transfer in Prediction Markets*):
        1. **Discrete Tick-Floor & Bid-Ask Wedge (`Delta_tick`)**: On a `$0.01` grid,
           passive `$0.01` bids capture conditional maker fair value above the `1c`
           quote floor, while `2c-10c` passive bids enter below mid (`p_mid = p_bid + offset`).
        2. **Escaping Terminal FLB Convergence**: Exiting into pre-catalyst variance
           before full terminal Favorite-Longshot Bias convergence avoids absorbing
           the entire terminal calibration drag (`DOMAIN_PLATT_SLOPES` heuristic priors).
    """

    # Model-calibrated heuristic Platt calibration slopes per domain (prior parameters)
    DOMAIN_PLATT_SLOPES = {
        "POLITICS_LONG": 1.73,
        "FINANCE_FOMC_TAIL": 1.42,
        "SPORTS_FINAL_10M_COMEBACK": 2.05,
        "CRYPTO_15M_MAKER_PENNY": 1.00,
        "WEATHER_BUST_DAY_NO_T6H": 0.69,
    }

    @classmethod
    def evaluate_longshot(
        cls,
        entry_price_prob: float,
        domain: str,
        num_child_brackets: int = 2,
        is_maker_entry: bool = True,
        logit_vol_over_window: float = 0.85,
        resale_multiple: float = 2.0,
        taker_fee_coeff: float = 0.0,
    ) -> LongshotArchetypeEvaluation:
        p0 = _clamp_prob(entry_price_prob, 1e-4)
        b_slope = cls.DOMAIN_PLATT_SLOPES.get(domain, 1.32)

        # Model-calibrated discrete tick-floor & maker half-spread conditional fair-value priors
        # (0.0057 at penny floor, 0.0035 elsewhere; -0.38 multi-bracket logit drag heuristic)
        if is_maker_entry:
            p_mid_entry = p0 + (0.0057 if p0 <= 0.015 else 0.0035)
        else:
            p_mid_entry = max(0.0040, p0 - (0.0057 if p0 <= 0.015 else 0.0035))

        bracket_drag_logit = -0.38 if num_child_brackets >= 26 else 0.0
        p_true = _sigmoid(b_slope * _logit(p_mid_entry) + bracket_drag_logit)

        entry_fee = 0.0 if is_maker_entry else taker_fee_coeff * p0 * (1.0 - p0)
        cost = p0 + entry_fee
        hold_roi = ((p_true - cost) / cost) * 100.0

        # Pre-catalyst first-passage resale from `p_mid_entry` to `p_target`
        p_target = min(0.55, resale_multiple * p0)
        x_start = _logit(p_mid_entry)
        xb = _logit(p_target)
        d = max(1e-6, xb - x_start)
        sig = max(1e-4, logit_vol_over_window)
        # Heuristic pre-catalyst drift share prior (0.35 of terminal FLB collapse)
        mu_eff = -0.5 * (1.0 - 2.0 * p_mid_entry) * (sig ** 2) + 0.35 * (_logit(p_true) - x_start)

        z1 = (-d + mu_eff) / sig
        z2 = (-d - mu_eff) / sig
        exp_term = min(40.0, (2.0 * mu_eff * d) / (sig * sig))
        p_hit = max(0.0, min(1.0, _norm_cdf(z1) + math.exp(exp_term) * _norm_cdf(z2)))

        # By optional stopping conservation on the residual unhit density, unhit paths
        # conditioned on not hitting `p_target` retain conditional value:
        unhit_cond_val = max(0.0, (p_true - p_hit * p_target * (p_true / max(1e-6, p_mid_entry)))) / max(
            1e-6, 1.0 - p_hit
        )
        ev_resale = p_hit * p_target + (1.0 - p_hit) * max(0.0, min(p_mid_entry, unhit_cond_val))
        resale_roi = ((ev_resale - cost) / cost) * 100.0

        if hold_roi > 15.0 and hold_roi >= resale_roi:
            playbook = "BUY_NO_BUST_TAIL_AND_HOLD_OR_SCALE_OUT"
        elif resale_roi > 8.0 and is_maker_entry:
            playbook = "POST_MAKER_BID_AND_AUTO_STAGE_2X_GAMMA_ASK"
        else:
            playbook = "AVOID_LONGSHOT_LOTTO_BLEED"

        return LongshotArchetypeEvaluation(
            entry_price_prob=p0,
            domain=domain,
            platt_calibration_slope_b=b_slope,
            calibrated_true_win_prob=p_true,
            hold_to_expiry_roi_pct=hold_roi,
            pre_catalyst_resale_target_prob=p_target,
            first_passage_hit_prob=p_hit,
            active_resale_roi_pct=resale_roi,
            recommended_playbook=playbook,
        )
