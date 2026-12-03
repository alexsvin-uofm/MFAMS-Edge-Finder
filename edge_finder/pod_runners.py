# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // MULTI-STRATEGY POD RUNNERS (LIVE == REPLAY)·░▒▓ ║
# ║ ──── Event-Driven Wrappers Over Niche Exploits, Maker & TWAP Engines ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Stateful Event-Driven Strategy Pod Runners (`UnifiedEventBus` -> `BrokerPort`).

Every strategy pod implemented here satisfies three production invariants:
  1. **Zero Lookahead (`TelemetryEvent` Arrival Only)**:
     External data (`KXTSA` passenger counts, `KXRT` review tallies, `ASOS_METAR`
     running highs, `EARNINGS_TRANSCRIPT` chunks, `CF_BRTI_TICK` spot prints, and
     `NCAAB_CLOCK` game states) is ONLY read after `UnifiedEventBus` delivers a
     validated `TelemetryEvent` (`published_ts_ms >= observed_ts_ms`).
  2. **Fidelity Tier Guard (`FidelityTier.BAR_1M_SYNTH` Blocked Where Unsafe)**:
     Sub-minute impulse, TWAP, and maker pods automatically skip synthetic 1-minute
     candlestick bars so backtests never manufacture illusory execution alpha.
  3. **Live == Replay Parity via `BrokerPort`**:
     Pods emit pure `OrderIntent` / `amend_order` / `cancel_order` calls against
     `BrokerPort` — running identically over `SimulatedBroker` in offline Parquet
     replay and over `RiskGuardian(KalshiOrderManager)` in Kalshi Demo / Canary.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple
import uuid

from .alpha_models import ForecastAndKellyEngine, LogitAvellanedaStoikovMaker
from .bus import BookTopology, MarketEvent
from .maker_sim import BrokerPort
from .models import (
    FidelityTier,
    L2DeltaEvent,
    L2SnapshotEvent,
    OrderAction,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    ResolutionEvent,
    TelemetryEvent,
    TimeInForce,
    Venue,
)
from .niche_exploits import (
    AsosRunningMaxWeatherEngine,
    DiurnalHawkesCounterPricer,
    EarlySeasonNcaabPortalEngine,
    EarningsMentionHazardEngine,
    RottenTomatoesNowcaster,
)
from .orderbook import CrossVenueBookPair, EventSlateState, L2OrderBook, SingleMarketState
from .position_dynamics import (
    LadderLagMonotonicityScanner,
    ThresholdStrikeQuote,
    TwapPartialSumLockInEngine,
)
from .storage import PortfolioLedger


def _new_client_oid(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _extract_single_kalshi_book(
    state: BookTopology,
) -> Optional[Tuple[str, str, L2OrderBook, Dict[str, TelemetryEvent]]]:
    """Extracts `(pair_id, kalshi_ticker, kalshi_book, latest_telemetry)` from Single or Paired state."""
    if isinstance(state, SingleMarketState):
        return (
            state.instrument.market_id,
            state.instrument.kalshi_ticker,
            state.book,
            state.latest_telemetry,
        )
    if isinstance(state, CrossVenueBookPair):
        return (
            state.pair.pair_id,
            state.pair.kalshi_ticker,
            state.kalshi_book,
            state.latest_telemetry,
        )
    return None


# ══════════════════════════════════════════════════════════════════════════════
# POD 1: ADDITIVE COUNTER & ROTTEN TOMATOES DILUTION SLATE RUNNER (`S1`)
# ══════════════════════════════════════════════════════════════════════════════


class Pod1CounterSlateStrategy:
    """
    Event-driven runner for `KXTSA` / `XTracker` additive counters and `KXRT`
    Rotten Tomatoes critic-dilution slates (`DiurnalHawkesCounterPricer` +
    `RottenTomatoesNowcaster`).
    """

    STRATEGY_ID = "POD1_COUNTER_SLATE"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        base_clip_contracts: int = 25,
        min_cluster_edge_prob: float = 0.05,
        cooldown_ns: int = 5_000_000_000,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.base_clip_contracts = base_clip_contracts
        self.min_cluster_edge_prob = min_cluster_edge_prob
        self.cooldown_ns = cooldown_ns
        self._last_action_ns: Dict[str, int] = {}
        self.dead_no_sweeps: int = 0
        self.cluster_quotes_sent: int = 0
        self.rt_dilution_trades: int = 0

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return
        if not isinstance(state, EventSlateState):
            return
        if not state.all_synced():
            return

        now_ns = event.recv_ns
        # 1. Rotten Tomatoes Critic-Dilution Mode (`source == 'RT_SCORE'`)
        rt_tel = state.latest_telemetry.get("RT_SCORE")
        if rt_tel is not None:
            self._evaluate_rt_slate(state, rt_tel, now_ns)

        # 2. Additive Hawkes / TSA Counter Mode (`source == 'COUNTER_UPDATE'`)
        cnt_tel = state.latest_telemetry.get("COUNTER_UPDATE")
        if cnt_tel is not None:
            self._evaluate_counter_slate(state, cnt_tel, now_ns)

    def _can_act(self, key: str, now_ns: int) -> bool:
        prev = self._last_action_ns.get(key, -10**18)
        if now_ns - prev < self.cooldown_ns:
            return False
        self._last_action_ns[key] = now_ns
        return True

    def _evaluate_counter_slate(
        self, slate: EventSlateState, tel: TelemetryEvent, now_ns: int
    ) -> None:
        p = tel.payload
        current_count = int(p.get("current_count", 0))
        baseline_rem = float(p.get("baseline_remaining", 20.0))
        burst_r = float(p.get("active_burst_intensity", 0.5))
        hours_rem = float(p.get("hours_remaining", 12.0))

        mean_rem, var_rem = DiurnalHawkesCounterPricer.hawkes_residual_moments(
            baseline_remaining_posts=baseline_rem,
            active_burst_intensity=burst_r,
            hours_remaining=hours_rem,
        )

        ordered_legs = sorted(
            slate.legs.values(),
            key=lambda lg: float(lg.instrument.strike_floor or 0.0),
        )
        brackets: List[Tuple[int, Optional[int]]] = []
        yes_asks: List[float] = []
        no_asks: List[float] = []

        for lg in ordered_legs:
            lo = int(lg.instrument.strike_floor or 0)
            hi = int(lg.instrument.strike_cap) if lg.instrument.strike_cap is not None else None
            ya = lg.book.top_yes_asks(1)
            na = lg.book.top_no_asks(1)
            if not ya or not na:
                return
            brackets.append((lo, hi))
            yes_asks.append(ya[0][0] / 100.0)
            no_asks.append(na[0][0] / 100.0)

        opp = DiurnalHawkesCounterPricer.evaluate_bracket_ladder(
            current_count=current_count,
            brackets=brackets,
            yes_asks_prob=yes_asks,
            no_asks_prob=no_asks,
            mean_remaining=mean_rem,
            var_remaining=var_rem,
        )

        # (A) Sweep mathematically dead NO brackets (`current_count > hi` -> P(YES) == 0!)
        dead_set = set(opp.dead_no_brackets)
        for lg in ordered_legs:
            lo = int(lg.instrument.strike_floor or 0)
            hi = int(lg.instrument.strike_cap) if lg.instrument.strike_cap is not None else None
            if hi is not None and (lo, hi) in dead_set:
                na = lg.book.top_no_asks(1)
                if na and na[0][0] <= 98.0 and self._can_act(f"DEAD:{lg.instrument.market_id}", now_ns):
                    mid = lg.book.mid_yes_cents or 50.0
                    self.portfolio.store.log_pod_forecast(
                        lg.instrument.market_id, self.STRATEGY_ID, 0.0, mid / 100.0, tel.published_ts_ms
                    )
                    qty = max(1, min(self.base_clip_contracts, int(na[0][1])))
                    self.broker.submit_order(
                        OrderIntent(
                            client_order_id=_new_client_oid("P1DEAD"),
                            strategy_id=self.STRATEGY_ID,
                            pair_id=lg.instrument.market_id,
                            kalshi_ticker=lg.instrument.kalshi_ticker,
                            venue=lg.instrument.venue,
                            action=OrderAction.BUY,
                            side=OrderSide.NO,
                            limit_price_cents=min(98.0, na[0][0]),
                            contracts=qty,
                            tif=TimeInForce.IOC,
                            post_only=False,
                            slate_id=slate.slate_id,
                            submitted_recv_ns=now_ns,
                            rationale=f"Dead counter bracket [{lo},{hi}] (realized={current_count})",
                        ),
                        now_ns=now_ns,
                    )
                    self.dead_no_sweeps += 1

        # (B) Post passive maker bids on high-edge 3-bucket neighbor cluster
        if opp.cluster_net_edge_prob >= self.min_cluster_edge_prob:
            cluster_los = {b[0] for b in opp.best_cluster_brackets}
            per_leg_prob = opp.cluster_model_prob / max(1, len(cluster_los))
            for lg in ordered_legs:
                lo = int(lg.instrument.strike_floor or 0)
                if lo not in cluster_los:
                    continue
                if self.broker.active_orders(pair_id=lg.instrument.market_id, strategy_id=self.STRATEGY_ID):
                    continue
                asks = lg.book.top_yes_asks(1)
                bids = lg.book.top_yes_bids(1)
                if not asks:
                    continue
                target_bid = bids[0][0] if bids else max(1.0, asks[0][0] - 2.0)
                if target_bid >= asks[0][0]:
                    target_bid = max(1.0, asks[0][0] - 1.0)
                if not self._can_act(f"CLUST:{lg.instrument.market_id}", now_ns):
                    continue
                self.portfolio.store.log_pod_forecast(
                    lg.instrument.market_id,
                    self.STRATEGY_ID,
                    min(0.99, per_leg_prob),
                    (lg.book.mid_yes_cents or target_bid) / 100.0,
                    tel.published_ts_ms,
                )
                self.broker.submit_order(
                    OrderIntent(
                        client_order_id=_new_client_oid("P1CLUS"),
                        strategy_id=self.STRATEGY_ID,
                        pair_id=lg.instrument.market_id,
                        kalshi_ticker=lg.instrument.kalshi_ticker,
                        venue=lg.instrument.venue,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=target_bid,
                        contracts=max(1, self.base_clip_contracts // 2),
                        tif=TimeInForce.GTC,
                        post_only=True,
                        slate_id=slate.slate_id,
                        submitted_recv_ns=now_ns,
                        rationale=f"Hawkes cluster maker +{opp.cluster_net_edge_prob*100:.1f}c edge",
                    ),
                    now_ns=now_ns,
                )
                self.cluster_quotes_sent += 1

    def _evaluate_rt_slate(
        self, slate: EventSlateState, tel: TelemetryEvent, now_ns: int
    ) -> None:
        p = tel.payload
        cur_fresh = int(p.get("current_fresh", 0))
        cur_total = int(p.get("current_total", 1))
        rem_rev = int(p.get("expected_remaining_reviews", 100))
        w_alpha = float(p.get("wide_alpha", 6.5))
        w_beta = float(p.get("wide_beta", 5.5))

        for lg in slate.legs.values():
            if lg.instrument.strike_floor is None:
                continue
            strike_k = int(lg.instrument.strike_floor)
            prob_yes = RottenTomatoesNowcaster.beta_binomial_strike_prob(
                current_fresh=cur_fresh,
                current_total=cur_total,
                expected_remaining_reviews=rem_rev,
                wide_alpha=w_alpha,
                wide_beta=w_beta,
                strike_k=strike_k,
                kalshi_strict_above=True,
            )
            no_asks = lg.book.top_no_asks(1)
            if not no_asks:
                continue
            prob_no = 1.0 - prob_yes
            f_k = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
                calibrated_prob=prob_no,
                ask_yes_cents=no_asks[0][0],
                taker_fee_coeff=0.07,
                fractional_cap_kappa=0.25,
            )
            if f_k > 0.005 and self._can_act(f"RT:{lg.instrument.market_id}", now_ns):
                self.portfolio.store.log_pod_forecast(
                    lg.instrument.market_id,
                    self.STRATEGY_ID,
                    prob_yes,
                    (lg.book.mid_yes_cents or 50.0) / 100.0,
                    tel.published_ts_ms,
                )
                self.broker.submit_order(
                    OrderIntent(
                        client_order_id=_new_client_oid("P1RT"),
                        strategy_id=self.STRATEGY_ID,
                        pair_id=lg.instrument.market_id,
                        kalshi_ticker=lg.instrument.kalshi_ticker,
                        venue=lg.instrument.venue,
                        action=OrderAction.BUY,
                        side=OrderSide.NO,
                        limit_price_cents=no_asks[0][0],
                        contracts=max(1, min(self.base_clip_contracts, int(no_asks[0][1]))),
                        tif=TimeInForce.IOC,
                        post_only=False,
                        slate_id=slate.slate_id,
                        submitted_recv_ns=now_ns,
                        rationale=f"RT dilution Above {strike_k}: model YES={prob_yes:.2%}",
                    ),
                    now_ns=now_ns,
                )
                self.rt_dilution_trades += 1


# ══════════════════════════════════════════════════════════════════════════════
# POD 2: EARLY-SEASON NCAAB PORTAL MAKER & FINAL-10M TAIL FADER (`S2` + `AS`)
# ══════════════════════════════════════════════════════════════════════════════


class Pod2NcaabPortalMakerStrategy:
    """
    Combines `EarlySeasonNcaabPortalEngine` (73-day transfer-portal efficiency blend),
    `LogitAvellanedaStoikovMaker` inventory-skewed post-only quoting with `>= 0.75c`
    amend hysteresis, and Moshrefi (2026) final-10-minute Prelec underdog fading.
    """

    STRATEGY_ID = "POD2_NCAAB_PORTAL_MAKER"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        quote_contracts: int = 20,
        amend_hysteresis_cents: float = 0.75,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.quote_contracts = quote_contracts
        self.amend_hysteresis_cents = amend_hysteresis_cents
        self._resting_bid_id: Dict[str, str] = {}
        self._resting_ask_id: Dict[str, str] = {}
        self._faded_games: set[str] = set()
        self.maker_quotes_posted: int = 0
        self.maker_amends_sent: int = 0
        self.late_game_fades: int = 0

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return
        if isinstance(state, SingleMarketState) and state.instrument.category != "NCAAB":
            return
        if isinstance(state, CrossVenueBookPair) and state.pair.category != "NCAAB":
            return
        extracted = _extract_single_kalshi_book(state)
        if extracted is None:
            return
        pair_id, ticker, book, telemetry = extracted
        if not book.synced or book.mid_yes_cents is None:
            return

        now_ns = event.recv_ns
        mid_c = book.mid_yes_cents
        spread_c = book.spread_cents or 2.0

        # Check live game clock telemetry for Final-10-Minute Prelec S-Curve Fade
        clk_tel = telemetry.get("NCAAB_CLOCK")
        mins_rem = float(clk_tel.payload.get("minutes_remaining", 30.0)) if clk_tel else 30.0
        hours_rem = max(0.05, mins_rem / 60.0)

        if mins_rem <= 10.0 and 10.0 <= mid_c <= 40.0:
            cal_yes = EarlySeasonNcaabPortalEngine.final_10min_calibrated_prob(
                kalshi_mid_yes_cents=mid_c,
                minutes_remaining=mins_rem,
            )
            no_asks = book.top_no_asks(1)
            if no_asks:
                f_no = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
                    calibrated_prob=1.0 - cal_yes,
                    ask_yes_cents=no_asks[0][0],
                    taker_fee_coeff=0.07,
                    fractional_cap_kappa=0.25,
                )
                if f_no >= 0.01 and pair_id not in self._faded_games:
                    self._faded_games.add(pair_id)
                    self.broker.cancel_all(pair_id=pair_id, now_ns=now_ns, reason="PRELEC_FADE_SWITCH")
                    if clk_tel is not None:
                        self.portfolio.store.log_pod_forecast(
                            pair_id, self.STRATEGY_ID, cal_yes, mid_c / 100.0, clk_tel.published_ts_ms
                        )
                    rec_fade = self.broker.submit_order(
                        OrderIntent(
                            client_order_id=_new_client_oid("P2FADE"),
                            strategy_id=self.STRATEGY_ID,
                            pair_id=pair_id,
                            kalshi_ticker=ticker,
                            venue=Venue.KALSHI,
                            action=OrderAction.BUY,
                            side=OrderSide.NO,
                            limit_price_cents=no_asks[0][0],
                            contracts=max(1, min(self.quote_contracts, int(no_asks[0][1]))),
                            tif=TimeInForce.IOC,
                            post_only=False,
                            submitted_recv_ns=now_ns,
                            rationale=f"Final-10m Prelec fade: mid={mid_c:.1f}c vs cal={cal_yes*100:.1f}c",
                        ),
                        now_ns=now_ns,
                    )
                    if rec_fade.status.value != "REJECTED":
                        self.late_game_fades += 1
                    return

        # Compute portal-adjusted fair anchor if ratings telemetry is present
        anchor_c = mid_c
        rat_tel = telemetry.get("NCAAB_RATINGS")
        if rat_tel is not None:
            rp = rat_tel.payload
            adj_a = EarlySeasonNcaabPortalEngine.blend_portal_adjusted_efficiency(
                days_since_season_tipoff=int(rp.get("days_since_tipoff", 14)),
                evanmiya_player_transfer_em=float(rp.get("team_a_evanmiya_em", 15.0)),
                kenpom_em=float(rp.get("team_a_kenpom_em", 12.0)),
                torvik_prior_free_em=float(rp.get("team_a_torvik_em", 16.0)),
                portal_minutes_turnover_frac=float(rp.get("portal_turnover_frac", 0.55)),
            )
            wp = ForecastAndKellyEngine.barttorvik_log5_and_live_stern_wp(
                adj_oe_a=110.0 + 0.5 * adj_a,
                adj_de_a=100.0 - 0.5 * adj_a,
                adj_oe_b=float(rp.get("team_b_adj_oe", 108.0)),
                adj_de_b=float(rp.get("team_b_adj_de", 99.0)),
                current_lead_a=float(clk_tel.payload.get("lead_a", 0.0)) if clk_tel else 0.0,
                fraction_elapsed=max(0.0, min(0.99, (40.0 - mins_rem) / 40.0)),
            )
            anchor_c = 0.65 * (wp * 100.0) + 0.35 * mid_c

        yes_pos = self.portfolio.positions.get((Venue.KALSHI, pair_id, OrderSide.YES))
        no_pos = self.portfolio.positions.get((Venue.KALSHI, pair_id, OrderSide.NO))
        net_yes_inv = float((yes_pos.open_contracts if yes_pos else 0) - (no_pos.open_contracts if no_pos else 0))

        quote = LogitAvellanedaStoikovMaker.compute_quotes(
            mid_yes_cents=anchor_c,
            inventory_yes_contracts=net_yes_inv / max(1.0, float(self.quote_contracts)),
            hours_to_resolution=hours_rem,
            current_spread_cents=spread_c,
            min_half_spread_cents=1.0,
        )

        best_ask = book.top_yes_asks(1)
        bid_px = round(quote.bid_yes_cents)
        if best_ask and bid_px >= best_ask[0][0]:
            bid_px = best_ask[0][0] - 1.0
        no_bid_px = round(100.0 - quote.ask_yes_cents)
        best_no_ask = book.top_no_asks(1)
        if best_no_ask and no_bid_px >= best_no_ask[0][0]:
            no_bid_px = best_no_ask[0][0] - 1.0

        self._sync_resting_quote(
            slot_map=self._resting_bid_id,
            pair_id=pair_id,
            ticker=ticker,
            side=OrderSide.YES,
            target_px=float(bid_px),
            now_ns=now_ns,
        )
        self._sync_resting_quote(
            slot_map=self._resting_ask_id,
            pair_id=pair_id,
            ticker=ticker,
            side=OrderSide.NO,
            target_px=float(no_bid_px),
            now_ns=now_ns,
        )

    def _sync_resting_quote(
        self,
        slot_map: Dict[str, str],
        pair_id: str,
        ticker: str,
        side: OrderSide,
        target_px: float,
        now_ns: int,
    ) -> None:
        if not (1.0 <= target_px <= 99.0):
            return
        oid = slot_map.get(pair_id)
        existing: Optional[OrderRecord] = self.portfolio.orders.get(oid) if oid else None
        if existing is not None and existing.status.value in ("PENDING_NEW", "RESTING", "PARTIAL"):
            if abs(existing.limit_price_cents - target_px) < self.amend_hysteresis_cents:
                return
            if existing.status.value in ("RESTING", "PARTIAL"):
                self.broker.amend_order(
                    existing.order_id,
                    new_limit_price_cents=target_px,
                    new_total_contracts=existing.filled_contracts + self.quote_contracts,
                    now_ns=now_ns,
                )
                self.maker_amends_sent += 1
            return

        rec = self.broker.submit_order(
            OrderIntent(
                client_order_id=_new_client_oid(f"P2MM{side.value}"),
                strategy_id=self.STRATEGY_ID,
                pair_id=pair_id,
                kalshi_ticker=ticker,
                venue=Venue.KALSHI,
                action=OrderAction.BUY,
                side=side,
                limit_price_cents=target_px,
                contracts=self.quote_contracts,
                tif=TimeInForce.GTC,
                post_only=True,
                submitted_recv_ns=now_ns,
                rationale=f"Logit-AS maker {side.value} @ {target_px:.0f}c",
            ),
            now_ns=now_ns,
        )
        slot_map[pair_id] = rec.order_id
        self.maker_quotes_posted += 1


# ══════════════════════════════════════════════════════════════════════════════
# POD 3: EARNINGS & FOMC MENTION HAZARD + MORPHOLOGY SNIPER (`S3`)
# ══════════════════════════════════════════════════════════════════════════════


class Pod3EarningsMentionStrategy:
    """
    Executes the full 2-stage Earnings / FOMC Mention lifecycle (`EarningsMentionHazardEngine`):
      1. Pre-call & live prepared-remarks `NO` maker harvesting retail salience overpricing
         and hyper-convex Bayesian silence decay (`intraday_silence_survival_prob`).
      2. Live SIP/ASR transcript morphological sniper (`matches_strict_mention_rule`) that
         cancels `NO` bids and snipes `YES` ONLY on exact/plural/possessive rule hits
         (blocking derivational traps like `"inflationary"` != `"inflation"`).
    """

    STRATEGY_ID = "POD3_EARNINGS_MENTION"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        target_words: Dict[str, str],
        clip_contracts: int = 25,
        amend_hysteresis_cents: float = 1.0,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        # Map: pair_id -> exact contract strike word/phrase (e.g. 'inflation', 'Warner Bros')
        self.target_words = dict(target_words)
        self.clip_contracts = clip_contracts
        self.amend_hysteresis_cents = amend_hysteresis_cents
        self._mentioned_locked: Dict[str, bool] = {}
        self._no_order_id: Dict[str, str] = {}
        self.false_morphology_blocks: int = 0
        self.verified_yes_snipes: int = 0
        self.silence_decay_quotes: int = 0

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        extracted = _extract_single_kalshi_book(state)
        if extracted is None:
            return
        pair_id, ticker, book, telemetry = extracted
        strike_word = self.target_words.get(pair_id)
        if not strike_word or not book.synced:
            return
        if self._mentioned_locked.get(pair_id, False):
            return

        now_ns = event.recv_ns

        # 1. Inspect newly arrived transcript telemetry
        if isinstance(event, TelemetryEvent) and event.source == "EARNINGS_TRANSCRIPT":
            snippet = str(event.payload.get("snippet", ""))
            if snippet:
                if EarningsMentionHazardEngine.matches_strict_mention_rule(strike_word, snippet):
                    self._mentioned_locked[pair_id] = True
                    self.broker.cancel_all(pair_id=pair_id, now_ns=now_ns, reason="MENTION_HIT_CANCEL_NO")
                    yes_asks = book.top_yes_asks(1)
                    if yes_asks and yes_asks[0][0] <= 94.0:
                        self.portfolio.store.log_pod_forecast(
                            pair_id,
                            self.STRATEGY_ID,
                            0.99,
                            (book.mid_yes_cents or yes_asks[0][0]) / 100.0,
                            event.published_ts_ms,
                        )
                        snipe_rec = self.broker.submit_order(
                            OrderIntent(
                                client_order_id=_new_client_oid("P3YES"),
                                strategy_id=self.STRATEGY_ID,
                                pair_id=pair_id,
                                kalshi_ticker=ticker,
                                venue=Venue.KALSHI,
                                action=OrderAction.BUY,
                                side=OrderSide.YES,
                                limit_price_cents=min(94.0, yes_asks[0][0] + 2.0),
                                contracts=max(1, min(self.clip_contracts, int(yes_asks[0][1]))),
                                tif=TimeInForce.IOC,
                                post_only=False,
                                submitted_recv_ns=now_ns,
                                rationale=f"Strict mention verified for '{strike_word}'",
                            ),
                            now_ns=now_ns,
                        )
                        if snipe_rec.status.value != "REJECTED":
                            self.verified_yes_snipes += 1
                    return
                if strike_word.lower()[:5] in snippet.lower():
                    # Near-stem false friend appeared (e.g. 'inflationary' vs 'inflation') -> blocked!
                    self.false_morphology_blocks += 1

        # 2. Compute pre-call or in-call Bayesian silence-decay NO fair value
        tr_tel = telemetry.get("EARNINGS_TRANSCRIPT")
        if tr_tel is not None:
            tp = tr_tel.payload
            p_yes = EarningsMentionHazardEngine.intraday_silence_survival_prob(
                prepared_remarks_prob=float(tp.get("prepared_remarks_prob", 0.38)),
                prepared_fraction_elapsed=float(tp.get("prepared_fraction_elapsed", 0.0)),
                qa_expected_questions=float(tp.get("qa_expected_questions", 10.0)),
                qa_per_question_prob=float(tp.get("qa_per_question_prob", 0.03)),
                qa_questions_elapsed=float(tp.get("qa_questions_elapsed", 0.0)),
            )
            pub_ms = tr_tel.published_ts_ms
        else:
            p_yes = EarningsMentionHazardEngine.negbin_zero_avoidance_prior(
                shape_r=0.55, rate_beta=12.0, expected_call_k_tokens=8.5
            )
            pub_ms = now_ns // 1_000_000

        fair_no_cents = (1.0 - p_yes) * 100.0
        no_asks = book.top_no_asks(1)
        if not no_asks:
            return
        # Post passive NO bid 2.5c below fair NO value, strictly below best NO ask
        target_no_bid = round(min(no_asks[0][0] - 1.0, fair_no_cents - 2.5))
        if not (1.0 <= target_no_bid <= 98.0):
            return

        oid = self._no_order_id.get(pair_id)
        existing = self.portfolio.orders.get(oid) if oid else None
        if existing and existing.status.value in ("PENDING_NEW", "RESTING", "PARTIAL"):
            if abs(existing.limit_price_cents - target_no_bid) >= self.amend_hysteresis_cents:
                if existing.status.value in ("RESTING", "PARTIAL"):
                    self.broker.amend_order(
                        existing.order_id,
                        new_limit_price_cents=float(target_no_bid),
                        new_total_contracts=existing.filled_contracts + self.clip_contracts,
                        now_ns=now_ns,
                    )
            return

        self.portfolio.store.log_pod_forecast(
            pair_id, self.STRATEGY_ID, p_yes, (book.mid_yes_cents or 50.0) / 100.0, pub_ms
        )
        rec = self.broker.submit_order(
            OrderIntent(
                client_order_id=_new_client_oid("P3NO"),
                strategy_id=self.STRATEGY_ID,
                pair_id=pair_id,
                kalshi_ticker=ticker,
                venue=Venue.KALSHI,
                action=OrderAction.BUY,
                side=OrderSide.NO,
                limit_price_cents=float(target_no_bid),
                contracts=self.clip_contracts,
                tif=TimeInForce.GTC,
                post_only=True,
                submitted_recv_ns=now_ns,
                rationale=f"Silence-decay NO maker @ {target_no_bid:.0f}c (fair NO={fair_no_cents:.1f}c)",
            ),
            now_ns=now_ns,
        )
        self._no_order_id[pair_id] = rec.order_id
        self.silence_decay_quotes += 1


# ══════════════════════════════════════════════════════════════════════════════
# POD 4: ASOS RUNNING-MAX WEATHER & F-C-F DE-ROUNDING SLATE RUNNER (`S4`)
# ══════════════════════════════════════════════════════════════════════════════


class Pod4WeatherAsosStrategy:
    """
    Intraday & pre-peak `KXHIGH` weather slate strategy (`AsosRunningMaxWeatherEngine`
    + `ForecastAndKellyEngine.emos_temperature_bracket_prob`):
      * De-rounds NWS 5-minute `F -> C -> F` quantized temperatures (`min(pre_image)`
        safe lower bound) and ingests exact `DSM` / `1sTTT` `ASOS_METAR` highs at true
        wire publication timestamps (`published_ts_ms >= observed_ts_ms`).
      * Sweeps dead `NO` brackets (`bracket_high_f < confirmed_running_high_f`) and
        sizes Quarter-Kelly trades into the truncated running-max bucket.
    """

    STRATEGY_ID = "POD4_WEATHER_ASOS"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        clip_contracts: int = 25,
        cooldown_ns: int = 5_000_000_000,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.clip_contracts = clip_contracts
        self.cooldown_ns = cooldown_ns
        self._confirmed_high_f: Dict[str, int] = {}
        self._last_trade_ns: Dict[str, int] = {}
        self.dead_temp_no_sweeps: int = 0
        self.truncated_yes_entries: int = 0

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if not isinstance(state, EventSlateState) or not state.all_synced():
            return

        now_ns = event.recv_ns
        # Update confirmed running-max temperature ONLY from arrived telemetry
        nws_tel = state.latest_telemetry.get("NWS_5MIN")
        if nws_tel is not None and "displayed_temp_f" in nws_tel.payload:
            pre = AsosRunningMaxWeatherEngine.nws_5min_possible_true_temps_f(
                int(nws_tel.payload["displayed_temp_f"])
            )
            if pre:
                # Conservative lower bound across F-C-F pre-images (never overstates true high!)
                safe_low = min(pre)
                self._confirmed_high_f[state.slate_id] = max(
                    self._confirmed_high_f.get(state.slate_id, -999), safe_low
                )

        metar_tel = state.latest_telemetry.get("ASOS_METAR")
        if metar_tel is not None and "exact_running_high_f" in metar_tel.payload:
            exact_f = int(metar_tel.payload["exact_running_high_f"])
            self._confirmed_high_f[state.slate_id] = max(
                self._confirmed_high_f.get(state.slate_id, -999), exact_f
            )

        if state.slate_id not in self._confirmed_high_f:
            return

        m_t = self._confirmed_high_f[state.slate_id]
        freshest_tel = max(
            [t for t in (metar_tel, nws_tel) if t is not None],
            key=lambda t: t.published_ts_ms,
        )
        rem_mean = float(freshest_tel.payload.get("remaining_peak_mean_f", float(m_t) - 1.5))
        rem_sd = float(freshest_tel.payload.get("remaining_peak_sd_f", 1.8))
        pub_ms = freshest_tel.published_ts_ms

        for lg in state.legs.values():
            mid = lg.instrument.market_id
            if now_ns - self._last_trade_ns.get(mid, -10**18) < self.cooldown_ns:
                continue

            lo_f = int(lg.instrument.strike_floor) if lg.instrument.strike_floor is not None else None
            hi_f = int(lg.instrument.strike_cap) if lg.instrument.strike_cap is not None else None
            p_yes = AsosRunningMaxWeatherEngine.running_max_bracket_prob(
                confirmed_running_high_f=m_t,
                remaining_peak_mean_f=rem_mean,
                remaining_peak_sd_f=rem_sd,
                bracket_low_f=lo_f,
                bracket_high_f=hi_f,
            )

            # 1. Mathematically eliminated low bracket (`hi_f < m_t` -> `p_yes == 0.0`)
            if p_yes == 0.0:
                no_asks = lg.book.top_no_asks(1)
                if no_asks and no_asks[0][0] <= 98.0:
                    self._last_trade_ns[mid] = now_ns
                    self.portfolio.store.log_pod_forecast(
                        mid, self.STRATEGY_ID, 0.0, (lg.book.mid_yes_cents or 50.0) / 100.0, pub_ms
                    )
                    self.broker.submit_order(
                        OrderIntent(
                            client_order_id=_new_client_oid("P4DEAD"),
                            strategy_id=self.STRATEGY_ID,
                            pair_id=mid,
                            kalshi_ticker=lg.instrument.kalshi_ticker,
                            venue=lg.instrument.venue,
                            action=OrderAction.BUY,
                            side=OrderSide.NO,
                            limit_price_cents=min(98.0, no_asks[0][0]),
                            contracts=max(1, min(self.clip_contracts, int(no_asks[0][1]))),
                            tif=TimeInForce.IOC,
                            post_only=False,
                            slate_id=state.slate_id,
                            submitted_recv_ns=now_ns,
                            rationale=f"ASOS running high {m_t}F eliminated [{lo_f},{hi_f}]",
                        ),
                        now_ns=now_ns,
                    )
                    self.dead_temp_no_sweeps += 1
                continue

            # 2. Truncated peak bracket absorbing left-tail cooling mass
            yes_asks = lg.book.top_yes_asks(1)
            if yes_asks:
                f_yes = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
                    calibrated_prob=p_yes,
                    ask_yes_cents=yes_asks[0][0],
                    taker_fee_coeff=0.07,
                    fractional_cap_kappa=0.25,
                )
                if f_yes >= 0.02:
                    self._last_trade_ns[mid] = now_ns
                    self.portfolio.store.log_pod_forecast(
                        mid, self.STRATEGY_ID, p_yes, (lg.book.mid_yes_cents or 50.0) / 100.0, pub_ms
                    )
                    self.broker.submit_order(
                        OrderIntent(
                            client_order_id=_new_client_oid("P4YES"),
                            strategy_id=self.STRATEGY_ID,
                            pair_id=mid,
                            kalshi_ticker=lg.instrument.kalshi_ticker,
                            venue=lg.instrument.venue,
                            action=OrderAction.BUY,
                            side=OrderSide.YES,
                            limit_price_cents=yes_asks[0][0],
                            contracts=max(1, min(self.clip_contracts, int(yes_asks[0][1]))),
                            tif=TimeInForce.IOC,
                            post_only=False,
                            slate_id=state.slate_id,
                            submitted_recv_ns=now_ns,
                            rationale=f"ASOS running-max truncation p_yes={p_yes:.1%} vs ask={yes_asks[0][0]:.0f}c",
                        ),
                        now_ns=now_ns,
                    )
                    self.truncated_yes_entries += 1


# ══════════════════════════════════════════════════════════════════════════════
# POD 5: 60S BRTI/TWAP PARTIAL-SUM LOCK-IN & LADDER MONOTONICITY (`TWAP`/`LADDER`)
# ══════════════════════════════════════════════════════════════════════════════


class Pod5TwapAndLadderLagStrategy:
    """
    Executes two analytical microstructure edges from `position_dynamics.py`:
      1. `TwapPartialSumLockInEngine`: Tracks the final 60 1-second CF Benchmarks BRTI
         constituent prints on `KXBTC15M` and fades perp liquidation wicks once `k >= 38`
         samples mathematically lock in the 60-second settlement average.
      2. `LadderLagMonotonicityScanner`: Scans nested `Above K` threshold slates (`K_low < K_high`)
         and sweeps fee-adjusted monotonicity inversions (`Bid_net(K_high) > Ask_net(K_low)`).
    """

    STRATEGY_ID = "POD5_TWAP_LADDER"

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        clip_contracts: int = 25,
        min_twap_lock_seconds: int = 38,
        min_edge_cents: float = 2.0,
        cooldown_ns: int = 3_000_000_000,
    ) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.clip_contracts = clip_contracts
        self.min_twap_lock_seconds = min_twap_lock_seconds
        self.min_edge_cents = min_edge_cents
        self.cooldown_ns = cooldown_ns
        self._twap_prints: Dict[str, Deque[float]] = {}
        self._twap_buckets: Dict[str, Deque[Tuple[int, float]]] = {}
        self._last_fire_ns: Dict[str, int] = {}
        self.twap_lockin_snipes: int = 0
        self.monotonicity_arbs: int = 0

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return
        now_ns = event.recv_ns

        # Branch A: Nested `Above K` threshold slate monotonicity scan
        if isinstance(state, EventSlateState) and not state.mutually_exclusive and state.all_synced():
            self._scan_ladder_monotonicity(state, now_ns)
            return

        # Branch B: Single-market 60-second BRTI / TWAP partial-sum lock-in
        extracted = _extract_single_kalshi_book(state)
        if extracted is None:
            return
        pair_id, ticker, book, telemetry = extracted

        if isinstance(event, TelemetryEvent) and event.source == "CF_BRTI_TICK":
            bq = self._twap_buckets.setdefault(pair_id, deque(maxlen=60))
            if event.payload.get("reset_window"):
                bq.clear()
                self._twap_prints.setdefault(pair_id, deque(maxlen=60)).clear()
            if "spot_price" in event.payload:
                px = float(event.payload["spot_price"])
                ts_ns = event.recv_ns if event.recv_ns > 0 else event.observed_ts_ms * 1_000_000
                sec_bucket = ts_ns // 1_000_000_000
                if bq and bq[-1][0] == sec_bucket:
                    bq[-1] = (sec_bucket, px)
                elif not bq or sec_bucket > bq[-1][0]:
                    bq.append((sec_bucket, px))
                else:
                    items = list(bq)
                    updated = False
                    for idx, (b_sec, _) in enumerate(items):
                        if b_sec == sec_bucket:
                            items[idx] = (sec_bucket, px)
                            updated = True
                            break
                    if not updated:
                        items.append((sec_bucket, px))
                        items.sort(key=lambda item: item[0])
                    bq.clear()
                    for item in items[-60:]:
                        bq.append(item)
                self._twap_prints[pair_id] = deque((p for _, p in bq), maxlen=60)

        dq = self._twap_prints.get(pair_id)
        brti_tel = telemetry.get("CF_BRTI_TICK")
        if not dq or len(dq) < self.min_twap_lock_seconds or not book.synced or brti_tel is None:
            return

        strike = float(brti_tel.payload.get("strike", 0.0))
        sigma_1s = float(brti_tel.payload.get("sigma_per_sqrt_sec", max(1.0, strike * 0.00018)))
        if strike <= 0.0:
            return
        if now_ns - self._last_fire_ns.get(pair_id, -10**18) < self.cooldown_ns:
            return

        yes_asks = book.top_yes_asks(1)
        no_asks = book.top_no_asks(1)
        if yes_asks:
            sig_yes = TwapPartialSumLockInEngine.evaluate_window(
                observed_prints=list(dq),
                strike=strike,
                sigma_per_sqrt_sec=sigma_1s,
                market_yes_ask_prob=yes_asks[0][0] / 100.0,
                total_window_seconds=60,
                taker_fee_coeff=0.07,
            )
            if sig_yes.net_edge_over_market_cents >= self.min_edge_cents:
                self._last_fire_ns[pair_id] = now_ns
                self.portfolio.store.log_pod_forecast(
                    pair_id,
                    self.STRATEGY_ID,
                    sig_yes.analytical_win_prob,
                    (book.mid_yes_cents or yes_asks[0][0]) / 100.0,
                    brti_tel.published_ts_ms,
                )
                self.broker.submit_order(
                    OrderIntent(
                        client_order_id=_new_client_oid("P5TWAPYES"),
                        strategy_id=self.STRATEGY_ID,
                        pair_id=pair_id,
                        kalshi_ticker=ticker,
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.YES,
                        limit_price_cents=yes_asks[0][0],
                        contracts=max(1, min(self.clip_contracts, int(yes_asks[0][1]))),
                        tif=TimeInForce.IOC,
                        post_only=False,
                        submitted_recv_ns=now_ns,
                        rationale=(
                            f"60s BRTI lock-in ({sig_yes.observed_seconds}/60s): "
                            f"win={sig_yes.analytical_win_prob:.3f}, +{sig_yes.net_edge_over_market_cents:.1f}c"
                        ),
                    ),
                    now_ns=now_ns,
                )
                self.twap_lockin_snipes += 1
                return

        if no_asks:
            # Evaluate NO side symmetrically via `win_prob_no = 1 - analytical_win_prob`
            sig_probe = TwapPartialSumLockInEngine.evaluate_window(
                observed_prints=list(dq),
                strike=strike,
                sigma_per_sqrt_sec=sigma_1s,
                market_yes_ask_prob=0.50,
                total_window_seconds=60,
                taker_fee_coeff=0.07,
            )
            win_no = 1.0 - sig_probe.analytical_win_prob
            no_p = no_asks[0][0] / 100.0
            no_fee = 0.07 * no_p * (1.0 - no_p)
            edge_no_cents = (win_no - (no_p + no_fee)) * 100.0
            if edge_no_cents >= self.min_edge_cents:
                self._last_fire_ns[pair_id] = now_ns
                self.portfolio.store.log_pod_forecast(
                    pair_id,
                    self.STRATEGY_ID,
                    sig_probe.analytical_win_prob,
                    (book.mid_yes_cents or 50.0) / 100.0,
                    brti_tel.published_ts_ms,
                )
                self.broker.submit_order(
                    OrderIntent(
                        client_order_id=_new_client_oid("P5TWAPNO"),
                        strategy_id=self.STRATEGY_ID,
                        pair_id=pair_id,
                        kalshi_ticker=ticker,
                        venue=Venue.KALSHI,
                        action=OrderAction.BUY,
                        side=OrderSide.NO,
                        limit_price_cents=no_asks[0][0],
                        contracts=max(1, min(self.clip_contracts, int(no_asks[0][1]))),
                        tif=TimeInForce.IOC,
                        post_only=False,
                        submitted_recv_ns=now_ns,
                        rationale=f"60s BRTI NO lock-in ({sig_probe.observed_seconds}/60s): +{edge_no_cents:.1f}c",
                    ),
                    now_ns=now_ns,
                )
                self.twap_lockin_snipes += 1

    def _scan_ladder_monotonicity(self, slate: EventSlateState, now_ns: int) -> None:
        if now_ns - self._last_fire_ns.get(slate.slate_id, -10**18) < self.cooldown_ns:
            return

        quotes: List[ThresholdStrikeQuote] = []
        for lg in slate.legs.values():
            if lg.instrument.strike_floor is None:
                continue
            bids = lg.book.top_yes_bids(1)
            asks = lg.book.top_yes_asks(1)
            if not bids or not asks:
                continue
            quotes.append(
                ThresholdStrikeQuote(
                    market_id=lg.instrument.market_id,
                    strike=float(lg.instrument.strike_floor),
                    best_bid_prob=bids[0][0] / 100.0,
                    best_ask_prob=asks[0][0] / 100.0,
                    top_size_contracts=min(bids[0][1], asks[0][1]),
                    taker_fee_coeff=0.07,
                )
            )

        if len(quotes) < 2:
            return
        violations = LadderLagMonotonicityScanner.scan_threshold_ladder(quotes)
        if not violations:
            return
        best = violations[0]
        if best.legging_adjusted_ev_cents < self.min_edge_cents:
            return

        low_leg = slate.legs[best.low_strike_market_id]
        high_leg = slate.legs[best.high_strike_market_id]
        qty = max(1, min(self.clip_contracts, int(math.floor(best.executable_contracts))))
        low_ask = low_leg.book.top_yes_asks(1)[0][0]
        high_no_ask = high_leg.book.top_no_asks(1)[0][0]

        self._last_fire_ns[slate.slate_id] = now_ns
        # Buy YES on K_low + Buy NO on K_high (dominance arb: `{S > K_high}` subset of `{S > K_low}`!)
        self.broker.submit_order(
            OrderIntent(
                client_order_id=_new_client_oid("P5MONOLOW"),
                strategy_id=self.STRATEGY_ID,
                pair_id=low_leg.instrument.market_id,
                kalshi_ticker=low_leg.instrument.kalshi_ticker,
                venue=low_leg.instrument.venue,
                action=OrderAction.BUY,
                side=OrderSide.YES,
                limit_price_cents=low_ask,
                contracts=qty,
                tif=TimeInForce.IOC,
                post_only=False,
                slate_id=slate.slate_id,
                submitted_recv_ns=now_ns,
                rationale=f"Monotonicity arb BUY YES Above {best.k_low} (+{best.legging_adjusted_ev_cents:.1f}c)",
            ),
            now_ns=now_ns,
        )
        self.broker.submit_order(
            OrderIntent(
                client_order_id=_new_client_oid("P5MONOHI"),
                strategy_id=self.STRATEGY_ID,
                pair_id=high_leg.instrument.market_id,
                kalshi_ticker=high_leg.instrument.kalshi_ticker,
                venue=high_leg.instrument.venue,
                action=OrderAction.BUY,
                side=OrderSide.NO,
                limit_price_cents=high_no_ask,
                contracts=qty,
                tif=TimeInForce.IOC,
                post_only=False,
                slate_id=slate.slate_id,
                submitted_recv_ns=now_ns,
                rationale=f"Monotonicity arb BUY NO Above {best.k_high} (+{best.legging_adjusted_ev_cents:.1f}c)",
            ),
            now_ns=now_ns,
        )
        self.monotonicity_arbs += 1


# ══════════════════════════════════════════════════════════════════════════════
# POD 6: ZERO-FEE ALTDATA & ROUNDING-CLIFF PASSIVE MAKER (`P1-14..P1-24`)
# ══════════════════════════════════════════════════════════════════════════════


class Pod6AltDataAndCliffMaker:
    """
    Live event-bus strategy runner bridging `P1-14..P1-24` structural/alt-data oracles
    (`InflationRoundingCliffEngine`, `LegislativeProceduralClockEngine`, `FreddieMacPmmsLockEngine`,
    `AaaGasAsymmetricPassThroughEngine`, `NhcHurricaneReconLatticeEngine`, `EiaCrudeApiCascadeEngine`,
    `CdcStateLowerBoundEngine`, `SpaceXRegulatoryGateAndTariffEngine`) directly into `BrokerPort`:
      1. Zero-lookahead: acts strictly after `UnifiedEventBus` delivers a `TelemetryEvent`.
      2. Non-crossing `post_only=True` maker pricing: `min(bid + 1.0, ask - 1.0)` clamped to `[1, 99]`.
      3. Baker-McHale shrunk fee-aware Quarter-Kelly sizing snapped to `C ≡ 0 (mod 4)` on
         fee-bearing series (or `>= 1` on `$0`-maker `M = 0` series).
    """

    STRATEGY_ID = "POD6_ALTDATA_CLIFF_MAKER"
    SUPPORTED_SOURCES = frozenset(
        {
            "ALTDATA_CLIFF_ORACLE",
            "CPI_ROUNDING_CLIFF",
            "SENATE_CLOCK_ORACLE",
            "PMMS_MORTGAGE_LOCK",
            "PMMS_LOCK_ORACLE",
            "AAA_GAS_ORACLE",
            "NHC_RECON_ADVISORY",
            "EIA_API_CASCADE",
            "CDC_STATE_ROLLUP",
            "SPACEX_GATE_ORACLE",
            "TREASURY_DTS_CUSTOMS",
        }
    )

    def __init__(
        self,
        broker: BrokerPort,
        portfolio: PortfolioLedger,
        *,
        max_clip_contracts: int = 32,
        min_maker_edge_cents: float = 2.0,
        kelly_kappa: float = 0.25,
        default_prob_std_error: float = 0.025,
        amend_hysteresis_cents: float = 1.0,
        snap_mod4_always: bool = False,
        enable_queue_hazard_shield: bool = False,
        queue_hazard_horizon_sec: float = 30.0,
        uninformed_rate_per_sec: float = 3.5,
        cancel_rate_per_sec: float = 0.8,
        toxic_jump_cents: float = 4.0,
        calibrator: Optional[Callable[[str, float, float], Tuple[float, float]]] = None,
    ) -> None:
        if (
            isinstance(queue_hazard_horizon_sec, bool)
            or not math.isfinite(float(queue_hazard_horizon_sec))
            or not (0.0 < float(queue_hazard_horizon_sec) <= 1e9)
        ):
            raise ValueError("queue_hazard_horizon_sec must be finite and in (0.0, 1e9]")
        if (
            isinstance(uninformed_rate_per_sec, bool)
            or not math.isfinite(float(uninformed_rate_per_sec))
            or not (0.0 <= float(uninformed_rate_per_sec) <= 1e9)
        ):
            raise ValueError("uninformed_rate_per_sec must be finite and in [0.0, 1e9]")
        if (
            isinstance(cancel_rate_per_sec, bool)
            or not math.isfinite(float(cancel_rate_per_sec))
            or not (0.0 <= float(cancel_rate_per_sec) <= 1e9)
        ):
            raise ValueError("cancel_rate_per_sec must be finite and in [0.0, 1e9]")
        if (
            isinstance(toxic_jump_cents, bool)
            or not math.isfinite(float(toxic_jump_cents))
            or not (0.0 <= float(toxic_jump_cents) <= 1e6)
        ):
            raise ValueError("toxic_jump_cents must be finite and in [0.0, 1e6]")
        self.broker = broker
        self.portfolio = portfolio
        self.max_clip_contracts = max(1, int(max_clip_contracts))
        self.min_maker_edge_cents = float(min_maker_edge_cents)
        self.kelly_kappa = float(kelly_kappa)
        self.default_prob_std_error = float(default_prob_std_error)
        self.amend_hysteresis_cents = float(amend_hysteresis_cents)
        self.snap_mod4_always = bool(snap_mod4_always)
        self.enable_queue_hazard_shield = bool(enable_queue_hazard_shield)
        self.queue_hazard_horizon_sec = float(queue_hazard_horizon_sec)
        self.uninformed_rate_per_sec = float(uninformed_rate_per_sec)
        self.cancel_rate_per_sec = float(cancel_rate_per_sec)
        self.toxic_jump_cents = float(toxic_jump_cents)
        self.calibrator = calibrator
        self._active_order_by_pair: Dict[str, str] = {}
        self._resolved_pairs: Set[str] = set()
        self.quotes_submitted: int = 0
        self.quotes_amended: int = 0
        self.queue_hazard_blocks: int = 0
        self.queue_hazard_stepdowns: int = 0

    @property
    def orders_submitted(self) -> int:
        return self.quotes_submitted

    @property
    def orders_amended(self) -> int:
        return self.quotes_amended

    def _resolve_vpin(
        self,
        pair_id: str,
        active_tel: TelemetryEvent,
        telemetry: Dict[str, TelemetryEvent],
    ) -> float:
        raw_payload = active_tel.payload or {}
        if "vpin" in raw_payload and raw_payload["vpin"] is not None and not isinstance(raw_payload["vpin"], bool):
            try:
                vp = float(raw_payload["vpin"])
                if math.isfinite(vp):
                    return max(0.0, min(1.0, vp))
            except (TypeError, ValueError):
                pass
        for vkey in ("VPIN_TOXICITY", "VPIN_MONITOR"):
            vtel = telemetry.get(vkey)
            if vtel is not None and vtel.payload and "vpin" in vtel.payload and not isinstance(vtel.payload["vpin"], bool):
                try:
                    vp = float(vtel.payload["vpin"])
                    if math.isfinite(vp):
                        return max(0.0, min(1.0, vp))
                except (TypeError, ValueError):
                    pass
        for cand_guardian in (self.broker, getattr(self.broker, "guardian", None)):
            if cand_guardian is None:
                continue
            eval_map = getattr(cand_guardian, "_vpin_evals", None)
            if isinstance(eval_map, dict) and pair_id in eval_map:
                ev_obj = eval_map[pair_id]
                vp_attr = getattr(ev_obj, "vpin", None)
                if vp_attr is not None and not isinstance(vp_attr, bool):
                    try:
                        vp = float(vp_attr)
                        if math.isfinite(vp):
                            return max(0.0, min(1.0, vp))
                    except (TypeError, ValueError):
                        pass
        return 0.25

    def _prune_active_map(self, max_entries: int = 4_096) -> None:
        if len(self._active_order_by_pair) <= max_entries:
            return
        active_statuses = (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL)
        for pid, oid in list(self._active_order_by_pair.items()):
            rec = self.portfolio.orders.get(oid)
            if rec is None or rec.status not in active_statuses:
                self._active_order_by_pair.pop(pid, None)
                if len(self._active_order_by_pair) <= max_entries:
                    return
        while len(self._active_order_by_pair) > max_entries:
            self._active_order_by_pair.pop(next(iter(self._active_order_by_pair)), None)

    def _resolve_active_order(self, pair_id: str) -> Optional[OrderRecord]:
        active_statuses = (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL)
        oid = self._active_order_by_pair.get(pair_id)
        existing = self.portfolio.orders.get(oid) if oid else None
        if existing is not None and existing.status in active_statuses:
            return existing
        live_list = self.broker.active_orders(pair_id=pair_id, strategy_id=self.STRATEGY_ID)
        if live_list:
            found = live_list[0]
            self._active_order_by_pair[pair_id] = found.order_id
            self._prune_active_map()
            return found
        self._active_order_by_pair.pop(pair_id, None)
        return None

    def _cancel_stale_if_active(
        self, existing: Optional[OrderRecord], pair_id: str, now_ns: int
    ) -> None:
        if existing is None:
            return
        canceled = self.broker.cancel_order(
            existing.order_id, now_ns=now_ns, reason="POD6_STALE_EDGE"
        )
        if canceled is not None or existing.status in (
            OrderStatus.CANCELED,
            OrderStatus.FILLED,
            OrderStatus.REJECTED,
        ):
            self._active_order_by_pair.pop(pair_id, None)

    @staticmethod
    def _non_crossing_maker_bid(bid_cents: Optional[float], ask_cents: float) -> Optional[float]:
        a_val = float(ask_cents)
        if not math.isfinite(a_val) or a_val <= 1.0:
            return None
        b_val = float(bid_cents) if (bid_cents is not None and math.isfinite(float(bid_cents))) else max(1.0, a_val - 2.0)
        eff_ask = min(99.9, a_val)
        eff_bid = max(1.0, min(eff_ask - 1.0, b_val))
        return round(max(1.0, min(99.0, min(eff_bid + 1.0, eff_ask - 1.0))), 2)

    @classmethod
    def _extract_fair_prob_yes(cls, tel: TelemetryEvent) -> Optional[Tuple[float, float]]:
        from .alpha_models import clamp_prob
        from .kalshi_macro_sports_niches import (
            InflationRoundingCliffEngine,
            InflationSubcomponentInput,
            LegislativeProceduralClockEngine,
        )
        from .kalshi_zero_fee_altdata import (
            AaaGasAsymmetricPassThroughEngine,
            CdcStateLowerBoundEngine,
            EiaCrudeApiCascadeEngine,
            FreddieMacPmmsLockEngine,
            NhcHurricaneReconLatticeEngine,
            SpaceXRegulatoryGateAndTariffEngine,
        )

        pl = tel.payload or {}
        raw_se_val = pl.get("prob_std_error", 0.025)
        if isinstance(raw_se_val, bool):
            raise ValueError("prob_std_error must not be bool")
        se = float(raw_se_val)
        if not math.isfinite(se) or se < 0.0:
            se = 0.025

        if "fair_prob_yes" in pl and pl["fair_prob_yes"] is not None:
            if isinstance(pl["fair_prob_yes"], bool):
                raise ValueError("fair_prob_yes must not be bool")
            return clamp_prob(float(pl["fair_prob_yes"]), 1e-4), se

        src = str(pl.get("niche_code") or tel.source).upper()
        if src in ("CPI_ROUNDING_CLIFF", "P1_14"):
            cpi_ev = InflationRoundingCliffEngine.evaluate_cpi_strike(
                InflationSubcomponentInput(
                    cleveland_fed_mom_pct=float(pl.get("cleveland_fed_mom_pct", 0.24)),
                    gas_retail_mom_pct=float(pl.get("gas_retail_mom_pct", 0.0)),
                    used_cars_mom_pct=float(pl.get("used_cars_mom_pct", 0.0)),
                    shelter_zillow_adj_pct=float(pl.get("shelter_zillow_adj_pct", 0.0)),
                    nowcast_std_pct=float(pl.get("nowcast_std_pct", 0.042)),
                ),
                strike_tenths_pct=float(pl.get("strike_tenths_pct", 0.2)),
                consensus_rounded_pct=float(pl.get("consensus_rounded_pct", 0.2)),
            )
            return clamp_prob(cpi_ev.exact_cliff_prob_yes, 1e-4), se

        if src in ("SENATE_CLOCK_ORACLE", "P1_17"):
            sen = LegislativeProceduralClockEngine.evaluate_senate_deadline(
                market_id=tel.pair_id,
                hours_until_deadline=float(pl.get("hours_until_deadline", 24.0)),
                cloture_filed=bool(pl.get("cloture_filed", False)),
                cloture_invoked=bool(pl.get("cloture_invoked", False)),
                is_executive_nomination=bool(pl.get("is_executive_nomination", False)),
                is_cabinet_or_circuit_or_scotus=bool(pl.get("is_cabinet_or_circuit_or_scotus", False)),
                scheduled_recess_hours_in_window=float(pl.get("scheduled_recess_hours_in_window", 0.0)),
                contested_opposition=bool(pl.get("contested_opposition", True)),
            )
            return clamp_prob(sen.fair_prob_yes, 1e-4), se

        if src in ("PMMS_MORTGAGE_LOCK", "PMMS_LOCK_ORACLE", "P1_18"):
            pmms = FreddieMacPmmsLockEngine.evaluate_pmms_strike(
                obmmi_thu_to_tue_rates_pct=list(pl.get("obmmi_thu_to_tue_rates_pct", [6.45, 6.45, 6.45, 6.45])),
                mnd_wednesday_rate_pct=float(pl.get("mnd_wednesday_rate_pct", 6.45)),
                obmmi_tuesday_rate_pct=float(pl.get("obmmi_tuesday_rate_pct", 6.45)),
                strike_pct=float(pl.get("strike_pct", 6.45)),
            )
            return clamp_prob(float(pmms["fair_prob_yes"]), 1e-4), se

        if src in ("AAA_GAS_ORACLE", "P1_19"):
            gas = AaaGasAsymmetricPassThroughEngine.evaluate_aaa_strike(
                today_aaa_usd=float(pl.get("today_aaa_usd", 3.14)),
                gasbuddy_2200_et_usd=float(pl.get("gasbuddy_2200_et_usd", 3.15)),
                rbob_5d_delta_usd_per_gal=float(pl.get("rbob_5d_delta_usd_per_gal", 0.0)),
                strike_usd=float(pl.get("strike_usd", 3.15)),
            )
            return clamp_prob(float(gas["fair_prob_yes"]), 1e-4), se

        if src in ("NHC_RECON_ADVISORY", "P1_21"):
            intensity = float(pl.get("intensity_kt", pl.get("sfmr_surface_wind_kt", 100.0)))
            fl_wind = float(pl.get("peak_fl_wind_kt", intensity / 0.90))
            nhc = NhcHurricaneReconLatticeEngine.evaluate_recon_pass(
                flight_level_mb=int(pl.get("flight_level_mb", 700)),
                peak_fl_wind_kt=fl_wind,
                sfmr_surface_wind_kt=intensity,
                target_category=int(pl.get("target_category", 3)),
            )
            return clamp_prob(float(nhc["prob_category_reached"]), 1e-4), se

        if src in ("EIA_API_CASCADE", "P1_22"):
            eia = EiaCrudeApiCascadeEngine.evaluate_eia_strike(
                prior_eia_stocks_mbbl=float(pl.get("prior_eia_stocks_mbbl", 428.0)),
                consensus_change_mbbl=float(pl.get("consensus_change_mbbl", 0.0)),
                api_tuesday_change_mbbl=float(pl.get("api_tuesday_change_mbbl", 0.0)),
                strike_stocks_mbbl=float(pl.get("strike_stocks_mbbl", 428.0)),
            )
            return clamp_prob(float(eia["posterior_prob_above_strike"]), 1e-4), se

        if src in ("CDC_STATE_ROLLUP", "P1_23"):
            cdc = CdcStateLowerBoundEngine.evaluate_cdc_threshold(
                prior_cdc_national_cases=int(pl.get("prior_cdc_national_cases", 400)),
                state_incremental_deltas=dict(pl.get("state_incremental_deltas", {})),
                strike_cases=int(pl.get("strike_cases", 450)),
            )
            return clamp_prob(float(cdc["fair_prob_above_strike"]), 1e-4), se

        if src in ("SPACEX_GATE_ORACLE", "P1_24_SPACEX"):
            spx = SpaceXRegulatoryGateAndTariffEngine.evaluate_launch_window(
                hours_to_deadline=float(pl.get("hours_to_deadline", 36.0)),
                faa_license_active=bool(pl.get("faa_license_active", True)),
                faa_91_143_tfr_posted=bool(pl.get("faa_91_143_tfr_posted", False)),
                cameron_county_closure_posted=bool(pl.get("cameron_county_closure_posted", False)),
            )
            return clamp_prob(float(spx["fair_prob_launch_by_deadline"]), 1e-4), se

        if src in ("TREASURY_DTS_CUSTOMS", "P1_24_DTS"):
            mtd_busd = float(pl.get("mtd_customs_busd", 0.0))
            deps = list(pl.get("observed_mtd_deposits_musd", [mtd_busd * 1_000.0] if mtd_busd > 0 else [400.0]))
            dts = SpaceXRegulatoryGateAndTariffEngine.evaluate_dts_tariff_accrual(
                observed_mtd_deposits_musd=deps,
                business_days_elapsed=int(pl.get("business_days_elapsed", max(1, len(deps)))),
                total_business_days_in_month=int(pl.get("total_business_days_in_month", 21)),
                pms_15th_working_day_yet_to_hit=bool(pl.get("pms_15th_working_day_yet_to_hit", True)),
                monthly_strike_busd=float(pl.get("monthly_strike_busd", 9.0)),
            )
            return clamp_prob(float(dts["fair_prob_above_strike"]), 1e-4), se

        return None

    def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        from .models import FeeEngine

        if isinstance(event, ResolutionEvent):
            self._active_order_by_pair.pop(event.pair_id, None)
            if len(self._resolved_pairs) >= 8_192 and event.pair_id not in self._resolved_pairs:
                self._resolved_pairs.discard(next(iter(self._resolved_pairs)))
            self._resolved_pairs.add(event.pair_id)
            return
        if not isinstance(event, (L2SnapshotEvent, L2DeltaEvent, TelemetryEvent)):
            return
        if isinstance(event, (L2SnapshotEvent, L2DeltaEvent)) and event.fidelity == FidelityTier.BAR_1M_SYNTH:
            return
        extracted = _extract_single_kalshi_book(state)
        if extracted is None:
            return
        pair_id, ticker, book, telemetry = extracted
        if pair_id in self._resolved_pairs or not book.synced:
            return

        now_ns = event.recv_ns
        existing = self._resolve_active_order(pair_id)

        mult = (
            max(0.0, float(state.instrument.kalshi_multiplier))
            if isinstance(state, SingleMarketState)
            else (max(0.0, float(state.pair.kalshi_multiplier)) if isinstance(state, CrossVenueBookPair) else 1.0)
        )
        slate_id = state.instrument.slate_id if isinstance(state, SingleMarketState) else None

        active_tel: Optional[TelemetryEvent] = None
        if isinstance(event, TelemetryEvent) and event.source in self.SUPPORTED_SOURCES:
            active_tel = event
        else:
            for src_key in self.SUPPORTED_SOURCES:
                cand_tel = telemetry.get(src_key)
                if cand_tel is not None and (
                    active_tel is None or cand_tel.published_ts_ms >= active_tel.published_ts_ms
                ):
                    active_tel = cand_tel
        if active_tel is None:
            return

        try:
            extracted_prob = self._extract_fair_prob_yes(active_tel)
        except (TypeError, ValueError, OverflowError):
            return
        if extracted_prob is None:
            return
        raw_p_yes, raw_se = extracted_prob
        p_yes, prob_se = raw_p_yes, raw_se
        if self.calibrator is not None:
            cal_p, cal_se = self.calibrator(self.STRATEGY_ID, raw_p_yes, raw_se)
            if math.isfinite(cal_p):
                p_yes = max(1e-4, min(1.0 - 1e-4, float(cal_p)))
            if math.isfinite(cal_se) and cal_se >= 0.0:
                prob_se = float(cal_se)
        p_no = 1.0 - p_yes

        yes_bids = book.top_yes_bids(2)
        yes_asks = book.top_yes_asks(2)

        # Ex-self top-of-book rival bid/ask check: NEVER penny our own solo resting quote!
        maker_yes_px: Optional[float] = None
        if yes_asks:
            best_yes_ask = float(yes_asks[0][0])
            if (
                existing is not None
                and existing.side == OrderSide.YES
                and yes_bids
                and abs(float(yes_bids[0][0]) - existing.limit_price_cents) <= 1e-9
                and float(yes_bids[0][1]) <= float(existing.remaining_contracts) + 1e-9
            ):
                if len(yes_bids) >= 2:
                    maker_yes_px = self._non_crossing_maker_bid(yes_bids[1][0], best_yes_ask)
                elif best_yes_ask > 1.0:
                    maker_yes_px = round(
                        max(1.0, min(99.0, min(existing.limit_price_cents, min(99.9, best_yes_ask) - 1.0))),
                        2,
                    )
            else:
                maker_yes_px = self._non_crossing_maker_bid(
                    yes_bids[0][0] if yes_bids else None, best_yes_ask
                )

        maker_no_px: Optional[float] = None
        if yes_bids:
            no_ask = 100.0 - float(yes_bids[0][0])
            if (
                existing is not None
                and existing.side == OrderSide.NO
                and yes_asks
                and abs((100.0 - float(yes_asks[0][0])) - existing.limit_price_cents) <= 1e-9
                and float(yes_asks[0][1]) <= float(existing.remaining_contracts) + 1e-9
            ):
                if len(yes_asks) >= 2:
                    maker_no_px = self._non_crossing_maker_bid(100.0 - float(yes_asks[1][0]), no_ask)
                elif no_ask > 1.0:
                    maker_no_px = round(
                        max(1.0, min(99.0, min(existing.limit_price_cents, min(99.9, no_ask) - 1.0))),
                        2,
                    )
            else:
                no_bid = (100.0 - float(yes_asks[0][0])) if yes_asks else None
                maker_no_px = self._non_crossing_maker_bid(no_bid, no_ask)

        maker_coeff = FeeEngine.KALSHI_MAKER_COEFF * mult
        edge_yes_c = -1e9
        if maker_yes_px is not None:
            py_q = maker_yes_px / 100.0
            edge_yes_c = (p_yes - (py_q + maker_coeff * py_q * (1.0 - py_q))) * 100.0

        edge_no_c = -1e9
        if maker_no_px is not None:
            pn_q = maker_no_px / 100.0
            edge_no_c = (p_no - (pn_q + maker_coeff * pn_q * (1.0 - pn_q))) * 100.0

        if edge_yes_c >= edge_no_c and edge_yes_c >= self.min_maker_edge_cents and maker_yes_px is not None:
            chosen_side = OrderSide.YES
            target_px = maker_yes_px
            side_prob = p_yes
        elif edge_no_c >= self.min_maker_edge_cents and maker_no_px is not None:
            chosen_side = OrderSide.NO
            target_px = maker_no_px
            side_prob = p_no
        else:
            self._cancel_stale_if_active(existing, pair_id, now_ns)
            return

        f_kelly = ForecastAndKellyEngine.fee_adjusted_kelly_fraction(
            calibrated_prob=side_prob,
            ask_yes_cents=target_px,
            taker_fee_coeff=maker_coeff,
            prob_std_error=prob_se if prob_se > 0.0 else self.default_prob_std_error,
            fractional_cap_kappa=self.kelly_kappa,
        )
        if f_kelly <= 0.0:
            self._cancel_stale_if_active(existing, pair_id, now_ns)
            return

        existing_res = max(0.0, float(existing.reserved_cash_usd)) if existing is not None else 0.0
        avail_usd = max(0.0, self.portfolio.available_cash_usd + existing_res)
        ref_bankroll = max(avail_usd, self.portfolio.initial_cash_usd)
        budget_usd = avail_usd
        limits = getattr(self.broker, "limits", None)
        if limits is not None:
            ref_eq = float(getattr(self.broker, "session_high_water_equity_usd", ref_bankroll))
            used_mkt_usd = max(0.0, self.portfolio.market_exposure_usd(pair_id) - existing_res)
            rem_mkt_usd = max(
                0.0,
                float(limits.max_single_market_frac) * max(1.0, ref_eq) - used_mkt_usd,
            )
            budget_usd = min(budget_usd, rem_mkt_usd, float(limits.max_single_order_usd))
        unit_cost_usd = max(0.01, (target_px / 100.0) * (1.0 + maker_coeff * (1.0 - target_px / 100.0)))
        raw_cts = int(math.floor((ref_bankroll * f_kelly) / unit_cost_usd + 1e-9))
        max_afford = int(math.floor(budget_usd / unit_cost_usd + 1e-9))
        capped_cts = min(self.max_clip_contracts, max_afford, max(1, raw_cts))
        if capped_cts <= 0 or max_afford <= 0:
            return

        if mult > 0.0 or self.snap_mod4_always:
            if capped_cts >= 4:
                contracts = (capped_cts // 4) * 4
            elif max_afford >= 4 and raw_cts >= 2:
                contracts = 4
            elif mult == 0.0:
                contracts = capped_cts
            else:
                return
        else:
            contracts = (capped_cts // 4) * 4 if capped_cts >= 4 else capped_cts

        # Ensure discrete centicent fee ceiling never nudges total reservation above budget_usd
        while contracts > 0:
            p_dec = max(0.0001, min(0.9999, target_px / 100.0))
            fee_tot = (
                math.ceil(maker_coeff * contracts * p_dec * (1.0 - p_dec) * 10000.0 - 1e-12) / 10000.0
                if mult > 0.0
                else 0.0
            )
            if contracts * (target_px / 100.0) + fee_tot <= budget_usd + 1e-9:
                break
            if mult > 0.0 or self.snap_mod4_always:
                contracts = (contracts - 4) if contracts >= 8 else 0
            else:
                contracts -= 1
        if contracts <= 0:
            return

        stepped_down = False
        raw_eqh = (active_tel.payload or {}).get("enforce_queue_hazard")
        tel_eqh = raw_eqh is True or (
            isinstance(raw_eqh, str) and raw_eqh.strip().lower() in ("1", "true", "yes")
        )
        enforce_qh = self.enable_queue_hazard_shield or tel_eqh
        if enforce_qh:
            vpin_now = self._resolve_vpin(pair_id, active_tel, telemetry)
            has_resting_same_side = (
                existing is not None
                and existing.status in (OrderStatus.RESTING, OrderStatus.PARTIAL)
                and existing.side == chosen_side
            )
            own_resting_qty = float(existing.remaining_contracts) if has_resting_same_side else 0.0
            own_resting_px = float(existing.limit_price_cents) if has_resting_same_side else None
            gross_edge_c = (side_prob - target_px / 100.0) * 100.0
            maker_fee_c = (fee_tot / float(contracts)) * 100.0
            hz = book.evaluate_maker_queue_hazard(
                chosen_side,
                target_px,
                float(contracts),
                horizon_sec=self.queue_hazard_horizon_sec,
                uninformed_rate_per_sec=self.uninformed_rate_per_sec,
                own_resting_contracts=own_resting_qty,
                cancel_rate_per_sec=self.cancel_rate_per_sec,
                vpin=vpin_now,
                gross_edge_or_half_spread_cents=gross_edge_c,
                maker_rebate_cents=0.0,
                maker_fee_cents=maker_fee_c,
                toxic_jump_cents=self.toxic_jump_cents,
                own_resting_price_cents=own_resting_px,
            )
            if float(hz["expected_net_ev_cents_per_ct"]) <= 0.0:
                retreat_px = round(max(1.0, target_px - 1.0), 2)
                half_raw = max(1, contracts // 2)
                if mult > 0.0 or self.snap_mod4_always:
                    if contracts >= 8:
                        step_cts = max(4, (half_raw // 4) * 4)
                    elif contracts >= 4:
                        step_cts = 4
                    elif mult == 0.0:
                        step_cts = half_raw
                    else:
                        step_cts = 0
                else:
                    step_cts = (half_raw // 4) * 4 if half_raw >= 4 else half_raw

                adopted_retreat = False
                if step_cts > 0 and (retreat_px < target_px or step_cts < contracts):
                    p_ret = max(0.0001, min(0.9999, retreat_px / 100.0))
                    ret_fee_tot = (
                        math.ceil(maker_coeff * step_cts * p_ret * (1.0 - p_ret) * 10000.0 - 1e-12)
                        / 10000.0
                        if mult > 0.0
                        else 0.0
                    )
                    ret_maker_edge_c = (
                        side_prob - (p_ret + maker_coeff * p_ret * (1.0 - p_ret))
                    ) * 100.0
                    if (
                        step_cts * (retreat_px / 100.0) + ret_fee_tot <= budget_usd + 1e-9
                        and ret_maker_edge_c >= self.min_maker_edge_cents
                    ):
                        ret_gross_edge_c = (side_prob - retreat_px / 100.0) * 100.0
                        ret_fee_c = (ret_fee_tot / float(step_cts)) * 100.0
                        hz_ret = book.evaluate_maker_queue_hazard(
                            chosen_side,
                            retreat_px,
                            float(step_cts),
                            horizon_sec=self.queue_hazard_horizon_sec,
                            uninformed_rate_per_sec=self.uninformed_rate_per_sec,
                            own_resting_contracts=own_resting_qty,
                            cancel_rate_per_sec=self.cancel_rate_per_sec,
                            vpin=vpin_now,
                            gross_edge_or_half_spread_cents=ret_gross_edge_c,
                            maker_rebate_cents=0.0,
                            maker_fee_cents=ret_fee_c,
                            toxic_jump_cents=self.toxic_jump_cents,
                            own_resting_price_cents=own_resting_px,
                        )
                        if float(hz_ret["expected_net_ev_cents_per_ct"]) > 0.0:
                            target_px = retreat_px
                            contracts = step_cts
                            fee_tot = ret_fee_tot
                            stepped_down = True
                            adopted_retreat = True

                if not adopted_retreat:
                    self.queue_hazard_blocks += 1
                    if existing is not None and existing.status in (
                        OrderStatus.PENDING_NEW,
                        OrderStatus.RESTING,
                        OrderStatus.PARTIAL,
                    ):
                        self.broker.cancel_order(
                            existing.order_id,
                            now_ns=now_ns,
                            reason="POD6_QUEUE_HAZARD_SHIELD",
                        )
                        self._active_order_by_pair.pop(pair_id, None)
                    return

        if existing is not None and existing.status in (
            OrderStatus.PENDING_NEW,
            OrderStatus.RESTING,
            OrderStatus.PARTIAL,
        ):
            if existing.side != chosen_side:
                ok_cancel = self.broker.cancel_order(
                    existing.order_id, now_ns=now_ns, reason="POD6_SIDE_FLIP"
                )
                if not ok_cancel and existing.status.value not in ("CANCELED", "FILLED", "REJECTED"):
                    return
                self._active_order_by_pair.pop(pair_id, None)
                if existing.status.value not in ("CANCELED", "FILLED", "REJECTED"):
                    return
            elif existing.status == OrderStatus.PENDING_NEW:
                if stepped_down and (
                    target_px < existing.limit_price_cents - 1e-9
                    or existing.remaining_contracts > contracts
                ):
                    self.broker.cancel_order(
                        existing.order_id, now_ns=now_ns, reason="POD6_QUEUE_HAZARD_SHIELD"
                    )
                    self._active_order_by_pair.pop(pair_id, None)
                    if existing.status.value not in ("CANCELED", "FILLED", "REJECTED"):
                        return
                else:
                    return
            else:
                price_moved = abs(existing.limit_price_cents - target_px) >= self.amend_hysteresis_cents
                hazard_retreat = stepped_down and (
                    target_px < existing.limit_price_cents - 1e-9
                    or existing.remaining_contracts > contracts
                )
                if price_moved or hazard_retreat:
                    pre_px = existing.limit_price_cents
                    pre_rem = existing.remaining_contracts
                    pre_id = existing.order_id
                    amended = self.broker.amend_order(
                        existing.order_id,
                        new_limit_price_cents=target_px,
                        new_total_contracts=existing.filled_contracts + contracts,
                        now_ns=now_ns,
                    )
                    if amended is not None:
                        self._active_order_by_pair[pair_id] = amended.order_id
                        inner_b = getattr(self.broker, "inner", self.broker)
                        pend_am = getattr(inner_b, "_pending_amends", {}).get(pre_id)
                        queued_change = (
                            pend_am is not None
                            and getattr(pend_am, "effective_ns", 0) >= now_ns
                            and (
                                abs(getattr(pend_am, "new_limit_price_cents", pre_px) - pre_px) > 1e-9
                                or (getattr(pend_am, "new_total_contracts", existing.filled_contracts + pre_rem) - existing.filled_contracts) != pre_rem
                            )
                        )
                        if (
                            amended.order_id != pre_id
                            or abs(amended.limit_price_cents - pre_px) > 1e-9
                            or amended.remaining_contracts != pre_rem
                            or queued_change
                        ):
                            self.quotes_amended += 1
                            if stepped_down:
                                self.queue_hazard_stepdowns += 1
                return

        self.portfolio.store.log_pod_forecast(
            pair_id,
            self.STRATEGY_ID,
            raw_p_yes,
            (book.mid_yes_cents or target_px) / 100.0,
            active_tel.published_ts_ms,
        )
        rec = self.broker.submit_order(
            OrderIntent(
                client_order_id=_new_client_oid("P6MK"),
                strategy_id=self.STRATEGY_ID,
                pair_id=pair_id,
                kalshi_ticker=ticker,
                venue=Venue.KALSHI,
                action=OrderAction.BUY,
                side=chosen_side,
                limit_price_cents=target_px,
                contracts=contracts,
                tif=TimeInForce.GTC,
                post_only=True,
                slate_id=slate_id,
                submitted_recv_ns=now_ns,
                rationale=(
                    f"Pod6 {active_tel.source} {chosen_side.value} maker {contracts}x @ {target_px:.1f}c "
                    f"(p_yes={p_yes:.3f})"
                ),
            ),
            now_ns=now_ns,
        )
        if rec.status != OrderStatus.REJECTED:
            self._active_order_by_pair[pair_id] = rec.order_id
            self._prune_active_map()
            self.quotes_submitted += 1
            if stepped_down:
                self.queue_hazard_stepdowns += 1
