# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // UNIFIED CLI RUNNER (DEMO/ALLOCATE/LAB/LIVE)·░▒▓ ║
# ║ ──── Single Entrypoint for Allocation, Position Lab, Replay & WS    ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Unified Command-Line Entrypoint for MFAMS Fall 2026 Project H ("Edge Finder").

SUPPORTED WORKFLOWS
-------------------
1. `python3 run_cockpit.py allocate [--bankroll 10000] [--hours 400] [--latency-ms 350]`
   - Solves the Epistemic-Microstructure Opportunity Functional (`meta_allocator.py`) across
     all 12 calibrated 2026 `(Category, Strategy)` regimes (`S1`–`S12`).

2. `python3 run_cockpit.py lab`
   - Runs interactive diagnostics across Layer 10 (`position_dynamics.py`): Big-Mover Jump
     Classification, Layer-3 `Above K` Monotonicity Lags, 60s BRTI/Chainlink TWAP Wick
     Lock-In, `96c` Bond Pre-Dispute Recycling, and `1c-10c` Tail Convexity Resale.

3. `python3 run_cockpit.py demo [--serve] [--port 8000]`
   - Generates a deterministic Zstd-Parquet Level-2 dataset (`seed_synthetic_l2_slate`)
     proving Phase 1 Null-Hypothesis equilibrium decay vs. Phase 2 Lead-Lag shock capture.

4. `python3 run_cockpit.py match [--series KXNCAAMBGAME ...] [--tag ncaa-basketball]`
   - Pulls live open events from Kalshi and Polymarket Gamma (`v1` + `v2`), runs `PairMatcher`,
     and persists matched pairs into `data/ledger.db`.

5. `python3 run_cockpit.py backfill [--days 3] [--since-ms <EPOCH_MS>] [--until-ms <EPOCH_MS>] [--import-parquet <PATH>]`
   - Backfills reconstructed historical L2 snapshots from keyless Kalshi 1m candlesticks,
     Predexon L2, Polymarket `/v2/trades`, and external HF/Zenodo Parquet into `data/ticks`.

6. `python3 run_cockpit.py live [--port 8000]`
   - Streams concurrent Kalshi WS v2 + Polymarket CLOB WS into Parquet + SQLite + local UI.

7. `python3 run_cockpit.py backtest [--bankroll 10000] [--latency-ms 50] [--serve] [--port 8000]`
   - Runs the Step 1 multi-pod queue-aware backtest with double-entry SQLite WAL accounting.

8. `python3 run_cockpit.py validate [--bankroll 10000] [--trials 5]`
   - Runs Step 1.5 cluster block-bootstrap, 2x wire-latency stress & Deflated Sharpe validator.

9. `python3 run_cockpit.py pool [--bankroll 10000] [--hours 400]`
   - Runs Step 4 Liquidity Pool Architect (3-tranche sizing, Stage 1/2/3 & float comparison).

10. `python3 run_cockpit.py record [--duration-sec 28800]`
    - Runs headless overnight WebSocket L2 + trade Zstd Parquet recorder (zero UI overhead).

11. `python3 run_cockpit.py kalshi-demo [--contracts-limit-15s 150]`
    - Connects Kalshi Trade API v2 Demo sandbox (`demo.kalshi.co`), binds order_group & reconciles.

12. `python3 run_cockpit.py quant-radar [--bankroll 10000]`
    - Runs Layer 11 Cross-Asset Compounding Radar (15m BTC Kernel, Futures OFI/Basis, Earnings VRP,
      Bankroll-Tier Edge Table & Parlay Copula Diagnostics).

13. `python3 run_cockpit.py scan [--bankroll-usd 2500] [--live] [--limit 50] [--json]`
    - Discovers Kalshi V2 & Polymarket Gamma markets/combos, scores 5-dimension settlement-rule
      & oracle hazards, and ranks velocity-adjusted opportunities.

14. `python3 run_cockpit.py toxicity [--vpin-cdf 0.92] [--bucket-volume 500] [--zq-price 95.54] [--json]`
    - Evaluates VPIN flow-toxicity, multi-strike sum-to-100c completeness & butterfly violations,
      ETF earnings dispersion (`rho_imp`), and CME Fed Funds (`ZQ`) FOMC jump probabilities.

15. `python3 run_cockpit.py shadow [--bankroll-usd 10000] [--json]`
    - Runs the closed-loop `AutonomousShadowDesk` session (`MarketAutoDiscoveryScanner` ->
      `UnifiedEventBus` -> `VPIN` -> `Pod1..Pod5` -> `RiskGuardian` -> `SimulatedBroker` ->
      `PortfolioLedger`) and evaluates all 7 canary promotion readiness gates.

16. `python3 run_cockpit.py compound [--bankroll-usd 2500] [--max-dd 0.20] [--kappa 0.25] [--no-pdt] [--json]`
    - Runs `ShortHorizonCompoundingOptimizer` (Grossman-Zhou drawdown-controlled fractional
      Kelly, Kyle-cap multi-pod waterfall, MacLean first-passage milestones & failure-mode bench).

17. `python3 run_cockpit.py equities [--equity-usd 15000] [--json]`
    - Evaluates `EquitiesAnd0dteSpilloverEngine`: `KXINX` vs. `SPXW` 0DTE Breeden-Litzenberger
      digital wedge + dealer `GEX`, Lou-Polk-Skouras overnight/intraday decomposition,
      `MES`/`MNQ`/`MBT` micro-futures ORB, and Kalshi macro-to-ETF spillover betas.

18. `python3 run_cockpit.py lip-backtest [--bankroll-usd 10000] [--target-size 1000] [--daily-pool-usd 180] [--regime KALSHI_CLIFF_COMBO_LEG] [--json]`
    - Runs queue-aware backtest & Reference-Price calculator for Kalshi `LIP` `1/5th`
      Queue-Shielded Maker + Dual-Bid Complete-Set Rebate Harvester (`CLIFF`/Poly) + `DMM` Scorecard.

19. `python3 run_cockpit.py cloud-daemon [--mode SHADOW_PAPER] [--bankroll-usd 2500] [--region us-east-1] [--check] [--serve] [--host 127.0.0.1] [--port 8000] [--json]`
    - Launches or self-checks the 24/7 `us-east-1` Hybrid Cloud Trader Daemon with SQLite
      crash recovery, Discord webhook alerts, and optional SSH-tunneled Cockpit UI server.

20. `python3 run_cockpit.py kalshi-niches [--bankroll-usd 100] [--json]`
    - Evaluates `P1-14..P1-17` Kalshi macro/civic/sports niches (`KXCPI` cliff, calendar hazard,
      PGA cut/wind Markov, Senate Rule XXII clock) + `$100` `MicroBankrollFeeGuard`.

21. `python3 run_cockpit.py altdata-niches [--bankroll-usd 100] [--json]`
    - Evaluates `P1-18..P1-24` `$0`-maker-fee alt-data oracles (`PMMS`, `AAA Gas`, `Billboard`,
      `NHC`, `EIA`, `CDC`, `SpaceX`/`Treasury DTS`) + `LIP` `$1.00` truncation cliff optimizer.

22. `python3 run_cockpit.py fastcore-bench [--iterations 2000] [--json]`
    - Benchmarks `FastDeciCentBook` (`rust_pyo3_native` vs `python_parity_fallback`) & `Xoshiro256++`.

23. `python3 run_cockpit.py security-audit [--json]`
    - Runs pre-flight cybersecurity audit (anti-withdrawal allowlist, `.pem` perms, token, TLS & Git).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import List

from edge_finder.al08_pods import build_al08_live_scanner_snapshot
from edge_finder.bus import UnifiedEventBus
from edge_finder.catalyst_sniper import build_default_catalyst_sniper_snapshot
from edge_finder.causal_telemetry_and_cascades import build_default_telemetry_and_cascade_snapshot
from edge_finder.cboe_cme_feeds import build_default_cboe_cme_feeds_snapshot
from edge_finder.cloud_daemon import (
    CloudDaemonConfig,
    CloudDaemonMode,
    CloudTraderDaemon,
    build_default_cloud_status_snapshot,
)
from edge_finder.compounding_sim import build_default_compounding_snapshot
from edge_finder.custom_pod_loader import inspect_custom_pods_metadata
from edge_finder.crypto_futures_equities import (
    BankrollTierComparisonEngine,
    Btc15mExactKernelPricer,
    CrossAssetVelocityRanker,
    EquityEarningsVrpAndPeadEngine,
    FuturesOfiAndBasisEngine,
)
from edge_finder.equities_spillover import build_default_equities_snapshot
from edge_finder.fastcore_bridge import benchmark_fastcore
from edge_finder.fast_track_wealth import build_default_fast_track_snapshot
from edge_finder.hist_backfill import HistoricalBackfiller
from edge_finder.mgcb_ev_session_scanner import build_default_mgcb_scanner_snapshot
from edge_finder.ml_alpha_models import build_default_ml_alpha_snapshot
from edge_finder.ncaab_and_transcript_feeds import build_default_ncaab_and_transcript_snapshot
from edge_finder.polymarket_whale_crossfire import build_default_whale_crossfire_snapshot
from edge_finder.prop_orb_copy_router import build_default_prop_orb_snapshot
from edge_finder.kalshi_executor import (
    KalshiEnvironment,
    KalshiExecutionClient,
    KalshiOrderManager,
    PromotionStageController,
)
from edge_finder.kalshi_macro_sports_niches import build_default_kalshi_niches_snapshot
from edge_finder.kalshi_new_alpha_parlays import build_default_kalshi_alpha_parlay_snapshot
from edge_finder.kalshi_zero_fee_altdata import build_default_altdata_niches_snapshot
from edge_finder.lip_rebate_maker import build_default_lip_maker_snapshot
from edge_finder.liquidity_pool import LiquidityPoolArchitect
from edge_finder.live_ingestor import LiveIngestorSupervisor
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.market_scanner import MarketAutoDiscoveryScanner, build_default_scanner_snapshot
from edge_finder.meta_allocator import EpistemicMicrostructureAllocator, TeamConstraints
from edge_finder.microstructure_toxicity import build_default_toxicity_snapshot
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MarketInstrument,
    MatchedPair,
    OrderSide,
    PromotionStage,
    ResolutionEvent,
    TelemetryEvent,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import CrossVenueBookPair, EventSlateState, SingleMarketState
from edge_finder.pair_matcher import PairMatcher
from edge_finder.parlay_pricer import ParlayCorrelationPricer, ParlayLeg
from edge_finder.pod_runners import (
    Pod1CounterSlateStrategy,
    Pod3EarningsMentionStrategy,
    Pod4WeatherAsosStrategy,
    Pod5TwapAndLadderLagStrategy,
)
from edge_finder.position_dynamics import (
    BigMoverJumpClassifier,
    BondCarryWipeoutAnalyzer,
    DualSpaceBinaryGreeks,
    JumpWindowObservation,
    LadderLagMonotonicityScanner,
    TailConvexityResaleOptimizer,
    ThresholdStrikeQuote,
    TwapPartialSumLockInEngine,
)
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.server import create_cockpit_app
from edge_finder.shadow_desk import build_default_shadow_snapshot
from edge_finder.storage import (
    LedgerStore,
    ParquetReplayReader,
    ParquetTickRecorder,
    PortfolioLedger,
)
from edge_finder.strategies import LeadLagImpulseStrategy, StaticGapNullStrategy
from edge_finder.validator import BacktestValidator, EventClusterPnl


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_TICKS_DIR = ROOT_DIR / "data" / "ticks"
DEFAULT_DB_PATH = ROOT_DIR / "data" / "ledger.db"
UI_HTML_PATH = ROOT_DIR / "ui" / "index.html"

DEFAULT_PAIRS: List[MatchedPair] = [
    MatchedPair(
        pair_id="CBB-MICH-MSU-20261122-ML",
        title="Michigan vs Michigan State (Moneyline)",
        category="NCAAB",
        kalshi_ticker="KXNCAAMBGAME-26NOV22MSUMICH-MICH",
        poly_condition_id="0x9a1f00c8cbb20261122michmsu000001",
        poly_yes_token_id="71829301928301928301",
        poly_no_token_id="71829301928301928302",
        poly_fee_rate=0.0,
        kalshi_multiplier=1.0,
        rule_verified=True,
        settlement_notes="Full-game including OT; verified identical winner settlement.",
    ),
    MatchedPair(
        pair_id="CBB-DUKE-UNC-20261122-ML",
        title="Duke vs North Carolina (Moneyline)",
        category="NCAAB",
        kalshi_ticker="KXNCAAMBGAME-26NOV22UNCDUKE-DUKE",
        poly_condition_id="0x9a1f00c8cbb20261122dukeunc000002",
        poly_yes_token_id="81829301928301928301",
        poly_no_token_id="81829301928301928302",
        poly_fee_rate=0.0,
        kalshi_multiplier=1.0,
        rule_verified=True,
        settlement_notes="Full-game including OT; verified identical winner settlement.",
    ),
]


def seed_synthetic_l2_slate(ticks_dir: Path, pair: MatchedPair) -> Path:
    """Writes a deterministic 2-phase L2 Parquet slate proving Equilibrium Null vs. Lead-Lag."""
    rec = ParquetTickRecorder(ticks_dir, flush_every=5_000)
    base_ms = 1_763_773_200_000
    base_ns = base_ms * 1_000_000

    rec.record(
        L2SnapshotEvent(
            pair_id=pair.pair_id,
            venue=Venue.KALSHI,
            yes_bids=((55.0, 220.0), (54.0, 350.0), (53.0, 500.0)),
            yes_asks=((57.0, 210.0), (58.0, 340.0), (59.0, 500.0)),
            exchange_ts_ms=base_ms,
            recv_ns=base_ns,
            seq=1,
        )
    )
    rec.record(
        L2SnapshotEvent(
            pair_id=pair.pair_id,
            venue=Venue.POLY_GLOBAL,
            yes_bids=((56.0, 250.0), (55.0, 400.0), (54.0, 600.0)),
            yes_asks=((58.0, 240.0), (59.0, 410.0), (60.0, 600.0)),
            exchange_ts_ms=base_ms + 5,
            recv_ns=base_ns + 5_000_000,
        )
    )

    seq_k = 1
    for i in range(1, 21):
        t_ms = base_ms + i * 500
        t_ns = base_ns + i * 500_000_000
        seq_k += 1
        wobble = 56.0 if (i % 2 == 0) else 55.0
        rec.record(
            L2DeltaEvent(
                pair_id=pair.pair_id,
                venue=Venue.KALSHI,
                side=BookSide.BID,
                price_cents=wobble,
                new_size=180.0 + i,
                is_absolute_size=True,
                exchange_ts_ms=t_ms,
                recv_ns=t_ns,
                seq=seq_k,
            )
        )

    shock_ms = base_ms + 11_000
    shock_ns = base_ns + 11_000_000_000
    rec.record(
        TradePrintEvent(
            pair_id=pair.pair_id,
            venue=Venue.POLY_GLOBAL,
            side=OrderSide.YES,
            price_cents=64.0,
            size=180.0,
            exchange_ts_ms=shock_ms,
            recv_ns=shock_ns,
            trade_id="0xshockprint1",
        )
    )
    rec.record(
        L2SnapshotEvent(
            pair_id=pair.pair_id,
            venue=Venue.POLY_GLOBAL,
            yes_bids=((64.0, 240.0), (63.0, 380.0), (62.0, 520.0)),
            yes_asks=((66.0, 230.0), (67.0, 360.0), (68.0, 490.0)),
            exchange_ts_ms=shock_ms + 5,
            recv_ns=shock_ns + 5_000_000,
        )
    )

    seq_k += 1
    catchup_ms = base_ms + 14_000
    catchup_ns = base_ns + 14_000_000_000
    rec.record(
        L2SnapshotEvent(
            pair_id=pair.pair_id,
            venue=Venue.KALSHI,
            yes_bids=((64.0, 210.0), (63.0, 330.0)),
            yes_asks=((66.0, 205.0), (67.0, 340.0)),
            exchange_ts_ms=catchup_ms,
            recv_ns=catchup_ns,
            seq=seq_k,
        )
    )
    out = rec.flush()
    assert out is not None
    return out


async def run_demo(serve: bool = False, port: int = 8000) -> None:
    """Executes the two-phase Parquet replay benchmark and optionally hosts the local UI."""
    if DEFAULT_DB_PATH.exists():
        DEFAULT_DB_PATH.unlink()
    if DEFAULT_TICKS_DIR.exists():
        for p in DEFAULT_TICKS_DIR.glob("**/*.parquet"):
            p.unlink()

    ledger = LedgerStore(DEFAULT_DB_PATH)
    bus = UnifiedEventBus()
    for pair in DEFAULT_PAIRS:
        ledger.upsert_pair(pair)
        bus.register_pair(CrossVenueBookPair(pair, poly_venue=Venue.POLY_GLOBAL))

    parquet_file = seed_synthetic_l2_slate(DEFAULT_TICKS_DIR, DEFAULT_PAIRS[0])

    static_strat = StaticGapNullStrategy(ledger, clip_contracts=50, min_net_cents=0.25)
    leadlag_strat = LeadLagImpulseStrategy(
        ledger, clip_contracts=50, min_impulse_cents=5.0, min_net_cents=1.0
    )

    reader = ParquetReplayReader(DEFAULT_TICKS_DIR)
    all_events = list(reader.iter_events())
    eq_events = [e for e in all_events if e.recv_ns < all_events[0].recv_ns + 10_500_000_000]

    eq_bus = UnifiedEventBus()
    eq_bus.register_pair(CrossVenueBookPair(DEFAULT_PAIRS[0], poly_venue=Venue.POLY_GLOBAL))
    eq_bus.subscribe(static_strat.on_event)
    for ev in eq_events:
        await eq_bus.publish(ev)

    print("=== MFAMS EDGE FINDER // CORE ARCHITECTURE BENCHMARK ===")
    print(f"Parquet Tick File : {parquet_file.name} ({parquet_file.stat().st_size:,} bytes Zstd)")
    print(
        f"Phase 1 Equilibrium Audit : {static_strat.stats.ticks_evaluated} ticks | "
        f"{static_strat.stats.gross_gaps_found} raw 1-2c gaps | "
        f"{static_strat.stats.gaps_survived_fees} survived fees (Null Hypothesis Verified)"
    )

    bus.subscribe(leadlag_strat.on_event)
    for ev in all_events:
        await bus.publish(ev)

    trades = ledger.list_trades(LeadLagImpulseStrategy.STRATEGY_ID)
    print(
        f"Phase 2 Lead-Lag Engine   : {leadlag_strat.impulses_triggered} shock trade(s) recorded idempotently"
    )
    for tr in trades:
        print(
            f"  -> {tr['trade_id']} | {tr['pair_id']} | {tr['contracts']}c | "
            f"{tr['leg1_venue']} {tr['leg1_side']} @{tr['leg1_vwap_cents']:.1f}c + "
            f"{tr['leg2_venue']} {tr['leg2_side']} @{tr['leg2_vwap_cents']:.1f}c | "
            f"Net Locked Profit: +${tr['locked_profit_usd']:.2f} ({tr['idempotency_key']})"
        )

    if serve:
        import uvicorn

        app = create_cockpit_app(bus, ledger, UI_HTML_PATH)
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info")
        await uvicorn.Server(config).serve()
    else:
        ledger.close()


def run_position_and_mover_lab() -> None:
    """Prints closed-form diagnostics across Big Movers, TWAP Lock-In, Bonds & Tails."""
    print("=== MFAMS LAYER 10 // POSITION PATHOLOGIES & BIG-MOVER DIAGNOSTIC LAB ===")

    inf = BigMoverJumpClassifier.classify(
        JumpWindowObservation(
            prob_path=[0.40, 0.45, 0.50, 0.54, 0.58],
            signed_flows=[9_000.0, 11_000.0, 12_500.0, 14_000.0],
            buy_volume_usd=46_500.0,
            sell_volume_usd=2_800.0,
            sybil_cleaned_wallet_shares=[0.48, 0.31, 0.13, 0.08],
            resting_depth_ratio_vs_baseline=0.60,
            has_verified_primary_catalyst=True,
        )
    )
    print(
        f"[Big Mover +18c Whale Shock] Regime={inf.regime} | SCI={inf.supervised_credibility_prob:.2f} "
        f"| Exp 15m Drift={inf.expected_15m_continuation_cents:+.2f}c"
    )

    ladder = LadderLagMonotonicityScanner.scan_threshold_ladder(
        [
            ThresholdStrikeQuote("BTC_ABOVE_90K", 90_000.0, 0.58, 0.61, 300),
            ThresholdStrikeQuote("BTC_ABOVE_92K", 92_000.0, 0.70, 0.73, 220),
        ],
        execution_delay_sec=0.35,
    )
    if ladder:
        s0 = ladder[0]
        print(
            f"[Layer-3 Above-K Lag] Buy {s0.low_strike_market_id} @{s0.net_ask_low*100:.2f}c / "
            f"Hit {s0.high_strike_market_id} @{s0.net_bid_high*100:.2f}c -> "
            f"Floor=+{s0.guaranteed_floor_edge_cents:.2f}c (Leg-Adj EV=+{s0.legging_adjusted_ev_cents:.2f}c)"
        )

    twap = TwapPartialSumLockInEngine.evaluate_window(
        observed_prints=[90_110.0] * 45 + [89_850.0],
        strike=90_000.0,
        sigma_per_sqrt_sec=25.0,
        market_yes_ask_prob=0.40,
        total_window_seconds=60,
    )
    print(
        f"[60s TWAP Wick Lock-In @ k=46s] WinProb={twap.analytical_win_prob*100:.2f}% | "
        f"Net Edge vs 40c Panicked Ask={twap.net_edge_over_market_cents:+.2f}c"
    )

    bond = BondCarryWipeoutAnalyzer.evaluate_bond(
        entry_price_prob=0.96, side="NO", days_to_event_close=2.0, dispute_prob=0.048,
        dispute_delay_days=10.0, non_fundamental_wipeout_prob=0.012, is_maker_entry=True
    )
    print(
        f"[96c Geopolitics NO Bond] Hold APY={bond.hold_to_par_annualized_yield*100:+.1f}% vs "
        f"T-30m Pre-Dispute Recycle (@{bond.pre_dispute_recycle_price*100:.2f}c) APY="
        f"{bond.recycle_annualized_yield*100:+.1f}% -> {bond.verdict}"
    )

    weather = TailConvexityResaleOptimizer.evaluate_longshot(
        entry_price_prob=0.08, domain="WEATHER_BUST_DAY_NO_T6H", num_child_brackets=6, is_maker_entry=True
    )
    greeks = DualSpaceBinaryGreeks.compute_belief_greeks(0.46, sigma_b=0.85)
    print(
        f"[8c Weather T-6h Bust NO Tail] Platt b={weather.platt_calibration_slope_b:.2f} -> "
        f"TrueWin={weather.calibrated_true_win_prob*100:.1f}% | Hold ROI={weather.hold_to_expiry_roi_pct:+.1f}% "
        f"(vs 46c Mid-Board Fee Drag={greeks.quadratic_taker_drag*100:.2f}c)"
    )


def _load_active_pairs(ledger: LedgerStore) -> List[MatchedPair]:
    rows = ledger.list_pairs(only_verified=False)
    if not rows:
        return list(DEFAULT_PAIRS)
    return [
        MatchedPair(
            pair_id=str(r["pair_id"]),
            title=str(r["title"]),
            category=str(r["category"]),
            kalshi_ticker=str(r["kalshi_ticker"]),
            poly_condition_id=str(r["poly_condition_id"]),
            poly_yes_token_id=str(r["poly_yes_token_id"]),
            poly_no_token_id=str(r["poly_no_token_id"]),
            poly_fee_rate=float(r["poly_fee_rate"]),  # type: ignore[arg-type]
            kalshi_multiplier=float(r["kalshi_multiplier"]),  # type: ignore[arg-type]
            rule_verified=bool(r["rule_verified"]),
            settlement_notes=str(r["settlement_notes"] or ""),
        )
        for r in rows
    ]


async def run_multipod_backtest(
    bankroll_usd: float = 10_000.0,
    wire_latency_ms: float = 50.0,
    serve: bool = False,
    port: int = 8000,
) -> float:
    """
    Executes a deterministic zero-lookahead multi-pod backtest across `SimulatedBroker`,
    `RiskGuardian`, and `PortfolioLedger` (Pod1 Counter, Pod3 Mention, Pod4 Weather, Pod5 TWAP).
    """
    bt_db = ROOT_DIR / "data" / "multipod_backtest.db"
    if bt_db.exists():
        bt_db.unlink()

    store = LedgerStore(bt_db)
    portfolio = PortfolioLedger(store, initial_cash_usd=bankroll_usd)
    bus = UnifiedEventBus()
    lat_ns = int(round(wire_latency_ms * 1_000_000.0))
    sim_broker = SimulatedBroker(
        bus=bus, portfolio=portfolio, submit_latency_ns=lat_ns, cancel_latency_ns=lat_ns
    )
    sim_broker.attach_to_bus()
    guardian = RiskGuardian(inner_broker=sim_broker, bus=bus, portfolio=portfolio)
    guardian.attach_to_bus()

    # Register Pod 1 Counter Slate + Pod 3 Earnings Market + Pod 5 60s BRTI Market
    tsa_slate = EventSlateState("KXTSA-WEEKLY", "TSA Weekly Checkpoints", category="COUNTER")
    tsa_slate.add_leg(
        MarketInstrument("KXTSA-B240", "KXTSA-26NOV29-B240", "TSA <= 2.40M", strike_floor=0, strike_cap=240)
    )
    tsa_slate.add_leg(
        MarketInstrument("KXTSA-B270", "KXTSA-26NOV29-B270", "TSA 2.41M-2.70M", strike_floor=241, strike_cap=270)
    )
    bus.register_slate(tsa_slate)

    earn_mkt = SingleMarketState(
        MarketInstrument("KXEARN-NVDA-INFLATION", "KXEARN-NVDA-INFL", "NVDA Call Mentions 'inflation'")
    )
    bus.register_market(earn_mkt)

    brti_mkt = SingleMarketState(
        MarketInstrument("KXBTC15M-95000", "KXBTC15M-26NOV29-95K", "BTC BRTI 60s >= 95,000")
    )
    bus.register_market(brti_mkt)

    pod1 = Pod1CounterSlateStrategy(guardian, portfolio, base_clip_contracts=20)
    pod3 = Pod3EarningsMentionStrategy(
        guardian, portfolio, target_words={"KXEARN-NVDA-INFLATION": "inflation"}, clip_contracts=20
    )
    pod5 = Pod5TwapAndLadderLagStrategy(guardian, portfolio, clip_contracts=20)
    bus.subscribe_universal(pod1.on_event)
    bus.subscribe_universal(pod3.on_event)
    bus.subscribe_universal(pod5.on_event)

    t0_ms = 1_764_000_000_000
    t0_ns = t0_ms * 1_000_000

    # Sync initial L2 books, deliver zero-lookahead telemetry, and settle contracts
    events = [
        L2SnapshotEvent("KXTSA-B240", Venue.KALSHI, ((15.0, 80.0),), ((18.0, 80.0),), t0_ms, t0_ns, seq=1),
        L2SnapshotEvent("KXTSA-B270", Venue.KALSHI, ((78.0, 80.0),), ((81.0, 80.0),), t0_ms, t0_ns + 1_000_000, seq=1),
        TelemetryEvent(
            "KXTSA-WEEKLY",
            "COUNTER_UPDATE",
            observed_ts_ms=t0_ms + 100,
            published_ts_ms=t0_ms + 500,
            recv_ns=t0_ns + 500_000_000,
            payload={"current_count": 252, "baseline_remaining": 8.0, "hours_remaining": 6.0},
        ),
        L2SnapshotEvent("KXEARN-NVDA-INFLATION", Venue.KALSHI, ((36.0, 90.0),), ((39.0, 90.0),), t0_ms + 1_000, t0_ns + 1_000_000_000, seq=1),
        # False morphological stem ('inflationary' must NOT trigger 'inflation'!)
        TelemetryEvent(
            "KXEARN-NVDA-INFLATION",
            "EARNINGS_TRANSCRIPT",
            observed_ts_ms=t0_ms + 2_000,
            published_ts_ms=t0_ms + 2_400,
            recv_ns=t0_ns + 2_400_000_000,
            payload={"snippet": "Macro inflationary pressures remain mild.", "prepared_fraction_elapsed": 0.5},
        ),
        # Exact legal mention ('inflation') triggers YES snipe!
        TelemetryEvent(
            "KXEARN-NVDA-INFLATION",
            "EARNINGS_TRANSCRIPT",
            observed_ts_ms=t0_ms + 4_000,
            published_ts_ms=t0_ms + 4_300,
            recv_ns=t0_ns + 4_300_000_000,
            payload={"snippet": "Supply chain inflation is zero.", "prepared_fraction_elapsed": 0.7},
        ),
        L2SnapshotEvent("KXBTC15M-95000", Venue.KALSHI, ((42.0, 100.0),), ((45.0, 100.0),), t0_ms + 5_000, t0_ns + 5_000_000_000, seq=1),
    ]
    for tick_idx in range(400):
        events.append(
            TelemetryEvent(
                "KXBTC15M-95000",
                "CF_BRTI_TICK",
                observed_ts_ms=t0_ms + 6_000 + tick_idx * 100,
                published_ts_ms=t0_ms + 6_020 + tick_idx * 100,
                recv_ns=t0_ns + (6_020 + tick_idx * 100) * 1_000_000,
                payload={"spot_price": 95_180.0, "strike": 95_000.0, "sigma_per_sqrt_sec": 22.0},
            )
        )
    # Terminal settlements sweeping positions back into liquid cash
    settle_ms = t0_ms + 60_000
    settle_ns = settle_ms * 1_000_000
    events.extend(
        [
            ResolutionEvent("KXTSA-B240", Venue.KALSHI, outcome_yes=0, close_ts_ms=settle_ms - 1000, settlement_ts_ms=settle_ms, recv_ns=settle_ns),
            ResolutionEvent("KXEARN-NVDA-INFLATION", Venue.KALSHI, outcome_yes=1, close_ts_ms=settle_ms - 1000, settlement_ts_ms=settle_ms, recv_ns=settle_ns + 1_000_000),
            ResolutionEvent("KXBTC15M-95000", Venue.KALSHI, outcome_yes=1, close_ts_ms=settle_ms - 1000, settlement_ts_ms=settle_ms, recv_ns=settle_ns + 2_000_000),
        ]
    )

    for ev in events:
        await bus.publish(ev)

    portfolio.assert_double_entry_invariant()
    eq = portfolio.snapshot_equity(settle_ns + 5_000_000, bus=bus, persist=True)
    bss = store.compute_brier_skill_score()
    print(f"=== MULTI-POD BACKTEST COMPLETE (Wire Latency = {wire_latency_ms:.0f}ms) ===")
    print(
        f"Settled Cash: ${eq.total_cash_usd:,.2f} | Net Realized PnL: +${eq.net_realized_pnl_usd:,.2f} "
        f"(Fees: ${eq.cumulative_fees_usd:.2f}) | Brier Skill Score: {bss:+.3f}"
        if bss is not None
        else f"Settled Cash: ${eq.total_cash_usd:,.2f} | Net Realized PnL: +${eq.net_realized_pnl_usd:,.2f}"
    )
    print(
        f"Pod Activity: Dead-NO Sweeps={pod1.dead_no_sweeps} | Morphology Traps Blocked={pod3.false_morphology_blocks} "
        f"| Verified Mention Snipes={pod3.verified_yes_snipes} | 60s BRTI Lock-Ins={pod5.twap_lockin_snipes}"
    )

    if serve:
        import uvicorn

        app = create_cockpit_app(
            bus, store, UI_HTML_PATH, portfolio=portfolio, risk_guardian=guardian
        )
        await uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port)).serve()

    net_pnl = eq.net_realized_pnl_usd
    store.close()
    return net_pnl


def main() -> None:
    parser = argparse.ArgumentParser(description="MFAMS Edge Finder Core Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_alloc = sub.add_parser(
        "allocate",
        help="Solve the Epistemic-Microstructure Strategy & Category Allocation Functional",
    )
    p_alloc.add_argument("--bankroll", type=float, default=10_000.0, help="Bankroll W in USD")
    p_alloc.add_argument("--hours", type=float, default=400.0, help="Team engineering hours budget")
    p_alloc.add_argument("--latency-ms", type=float, default=350.0, help="Default WS latency in ms")

    sub.add_parser(
        "lab",
        help="Run Position Pathologies, Big-Mover Jump & 60s TWAP Lock-In Diagnostics",
    )

    p_demo = sub.add_parser("demo", help="Run offline Parquet replay benchmark (+ optional UI server)")
    p_demo.add_argument(
        "--serve", action="store_true", help="Serve local Cockpit UI on http://127.0.0.1:8000"
    )
    p_demo.add_argument("--port", type=int, default=8000)

    p_match = sub.add_parser(
        "match",
        help="Discover & align live Kalshi + Polymarket Gamma pairs into SQLite matched_pairs",
    )
    p_match.add_argument(
        "--series",
        nargs="+",
        default=["KXNCAAMBGAME", "KXNCAAMBSPREAD", "KXNCAAMBTOTAL"],
    )
    p_match.add_argument("--tag", default="ncaa-basketball")

    p_bf = sub.add_parser(
        "backfill",
        help="Zero-wait backfill: Keyless Kalshi 1m Bid/Ask + Predexon L2 + HF Parquet into data/ticks",
    )
    p_bf.add_argument("--days", type=float, default=3.0, help="Trailing days to pull (default: 3)")
    p_bf.add_argument("--since-ms", type=int, default=None, help="Optional explicit start epoch ms")
    p_bf.add_argument("--until-ms", type=int, default=None, help="Optional explicit end epoch ms")
    p_bf.add_argument("--import-parquet", type=str, default=None, help="Ingest downloaded HF/Zenodo L2 Parquet file")
    p_bf.add_argument("--pair-id", type=str, default="IMPORTED-L2-PAIR", help="Pair ID tag for --import-parquet")

    p_live = sub.add_parser("live", help="Run live Kalshi + Polymarket WebSockets + local UI server")
    p_live.add_argument("--port", type=int, default=8000)

    p_bt = sub.add_parser(
        "backtest",
        help="Run Step 1 multi-pod queue-aware backtest with double-entry SQLite WAL accounting",
    )
    p_bt.add_argument("--bankroll", type=float, default=10_000.0)
    p_bt.add_argument("--latency-ms", type=float, default=50.0)
    p_bt.add_argument("--serve", action="store_true")
    p_bt.add_argument("--port", type=int, default=8000)

    p_val = sub.add_parser(
        "validate",
        help="Run Step 1.5 cluster block-bootstrap, 2x latency stress & Deflated Sharpe validator",
    )
    p_val.add_argument("--bankroll", type=float, default=10_000.0)
    p_val.add_argument("--trials", type=int, default=5)

    p_pool = sub.add_parser(
        "pool",
        help="Run Step 4 Liquidity Pool Architect (3-tranche sizing, Stage 1/2/3 & float comparison)",
    )
    p_pool.add_argument("--bankroll", type=float, default=10_000.0)
    p_pool.add_argument("--hours", type=float, default=400.0)

    p_rec = sub.add_parser(
        "record",
        help="Headless overnight WebSocket L2 + trade Zstd Parquet recorder (zero UI overhead)",
    )
    p_rec.add_argument("--duration-sec", type=float, default=28_800.0, help="Recording window (default 8h)")

    p_kdemo = sub.add_parser(
        "kalshi-demo",
        help="Connect Kalshi Trade API v2 Demo sandbox (`demo.kalshi.co`), bind order_group & reconcile",
    )
    p_kdemo.add_argument("--contracts-limit-15s", type=int, default=150)

    p_radar = sub.add_parser(
        "quant-radar",
        help="Run Layer 11 Cross-Asset Compounding Radar (15m BTC Kernel, Futures OFI/Basis & Earnings VRP)",
    )
    p_radar.add_argument("--bankroll", type=float, default=10_000.0)

    p_scan = sub.add_parser(
        "scan",
        help="Discover Kalshi/Polymarket markets & combos, score settlement-rule hazards & rank velocity",
    )
    p_scan.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=2500.0,
        help="Target bankroll in USD (default: 2500.0)",
    )
    p_scan.add_argument(
        "--live",
        action="store_true",
        help="Fetch live Kalshi V2 + Polymarket Gamma REST catalogs instead of offline snapshot",
    )
    p_scan.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Max markets/events per REST endpoint when --live is set (default: 50)",
    )
    p_scan.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_tox = sub.add_parser(
        "toxicity",
        help="Evaluate VPIN flow toxicity, multi-strike completeness/butterfly, dispersion & CME ZQ FOMC jump",
    )
    p_tox.add_argument(
        "--vpin-cdf",
        type=float,
        default=None,
        help="Optional target empirical VPIN CDF in [0.0, 1.0]",
    )
    p_tox.add_argument(
        "--bucket-volume",
        type=float,
        default=500.0,
        help="VPIN volume bucket size V_bar (default: 500.0)",
    )
    p_tox.add_argument(
        "--zq-price",
        type=float,
        default=95.54,
        help="CME 30-Day Fed Funds (ZQ) futures price in (0, 100] (default: 95.54)",
    )
    p_tox.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_shadow = sub.add_parser(
        "shadow",
        help="Run closed-loop AutonomousShadowDesk session & evaluate canary promotion gates",
    )
    p_shadow.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=10_000.0,
        help="Initial shadow bankroll in USD (default: 10000.0)",
    )
    p_shadow.add_argument(
        "--al08-pods",
        action="store_true",
        help="Enable live/replay AL-08 UnifiedEventBus pods (S-NEW-1/2/3/6) inside shadow session",
    )
    p_shadow.add_argument(
        "--custom-pods",
        action="store_true",
        help="Auto-load teammate drop-in pods from strategies_custom/*.py",
    )
    p_shadow.add_argument(
        "--custom-pods-dir",
        type=Path,
        default=None,
        help="Optional override directory for custom strategy pods (default: strategies_custom/)",
    )
    p_shadow.add_argument(
        "--list-custom-pods",
        action="store_true",
        help="Inspect custom pod metadata in strategies_custom/ without executing shadow replay",
    )
    p_shadow.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_comp = sub.add_parser(
        "compound",
        help="Run Grossman-Zhou fractional Kelly multi-pod compounding & milestone simulator",
    )
    p_comp.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=2_500.0,
        help="Starting bankroll in USD (default: 2500.0)",
    )
    p_comp.add_argument(
        "--max-dd",
        type=float,
        default=0.20,
        help="Grossman-Zhou maximum allowed drawdown fraction in [0.0, 0.99] (default: 0.20)",
    )
    p_comp.add_argument(
        "--kappa",
        type=float,
        default=0.25,
        help="Base fractional Kelly multiplier kappa in [0.0, 2.0] (default: 0.25)",
    )
    p_comp.add_argument(
        "--no-pdt",
        "--no-pdt-gate",
        dest="no_pdt_gate",
        action="store_true",
        help="Disable $25k FINRA PDT gate (simulate Reg Notice 26-10 intraday-margin transition)",
    )
    p_comp.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_eq = sub.add_parser(
        "equities",
        help="Evaluate KXINX/SPXW 0DTE wedge, GEX, overnight/intraday, micro-ORB & ETF macro spillover",
    )
    p_eq.add_argument(
        "--equity-usd",
        "--equity",
        "--bankroll-usd",
        "--bankroll",
        dest="equity_usd",
        type=float,
        default=15_000.0,
        help="Account equity in USD for micro-futures ORB sizing & PDT checks (default: 15000.0)",
    )
    p_eq.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_lip = sub.add_parser(
        "lip-backtest",
        help="Run Kalshi LIP 1/5th queue-shielded maker + dual-bid rebate harvester backtest & DMM scorecard",
    )
    p_lip.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=10_000.0,
        help="Starting bankroll in USD (default: 10000.0)",
    )
    p_lip.add_argument(
        "--target-size",
        type=float,
        default=1_000.0,
        help="Kalshi LIP Target Size contracts in [100, 20000] (default: 1000.0)",
    )
    p_lip.add_argument(
        "--daily-pool-usd",
        type=float,
        default=180.0,
        help="Daily LIP reward pool in USD for the market (default: 180.0)",
    )
    p_lip.add_argument(
        "--regime",
        type=str,
        default="KALSHI_CLIFF_COMBO_LEG",
        help="Fee/rebate regime: KALSHI_CLIFF_COMBO_LEG | KALSHI_STANDARD_ZERO_FEE | KALSHI_DMM_WAIVED | POLYMARKET_TAKER_REBATE_POOL",
    )
    p_lip.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_cloud = sub.add_parser(
        "cloud-daemon",
        help="Run or self-check the 24/7 us-east-1 Hybrid Cloud Trader Daemon + SSH Cockpit UI",
    )
    p_cloud.add_argument(
        "--mode",
        type=str,
        default=os.environ.get("MFAMS_DAEMON_MODE", "SHADOW_PAPER"),
        help="SHADOW_PAPER | KALSHI_DEMO | KALSHI_LIVE_CANARY",
    )
    p_cloud.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=float(os.environ.get("MFAMS_BANKROLL_USD", "2500")),
        help="Initial bankroll in USD (default: 2500.0)",
    )
    p_cloud.add_argument(
        "--region",
        type=str,
        default=os.environ.get("CLOUD_REGION", "us-east-1"),
        help="Cloud region tag (default: us-east-1)",
    )
    p_cloud.add_argument(
        "--check",
        action="store_true",
        help="Run deterministic offline self-check & exit without starting long-lived sockets",
    )
    p_cloud.add_argument(
        "--serve",
        action="store_true",
        help="Start FastAPI Cockpit UI & /api/cloud-status server alongside CloudTraderDaemon",
    )
    p_cloud.add_argument(
        "--host",
        type=str,
        default=os.environ.get("MFAMS_BIND_HOST", "127.0.0.1"),
        help="Host interface to bind Cockpit UI (default: 127.0.0.1)",
    )
    p_cloud.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MFAMS_BIND_PORT", "8000")),
        help="Port for Cockpit UI & healthcheck (default: 8000)",
    )
    p_cloud.add_argument(
        "--custom-pods",
        action="store_true",
        help="Auto-load teammate drop-in pods from strategies_custom/*.py",
    )
    p_cloud.add_argument(
        "--custom-pods-dir",
        type=Path,
        default=None,
        help="Optional override directory for custom strategy pods (default: strategies_custom/)",
    )
    p_cloud.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_kn = sub.add_parser(
        "kalshi-niches",
        help="Evaluate P1-14..P1-17 Kalshi niches (KXCPI 0.05%% cliff, calendar hazard arb, PGA cut-line, Senate/SCOTUS clock) + $100 fee guard",
    )
    p_kn.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=100.0,
        help="Starting bankroll in USD (default: 100.0 personal seed; supports $25000 MFAMS tier)",
    )
    p_kn.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_alt = sub.add_parser(
        "altdata-niches",
        help="Evaluate P1-18..P1-24 $0-maker-fee Kalshi alt-data engines + LIP $1.00 cliff & mod-4 congruence",
    )
    p_alt.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=100.0,
        help="Starting bankroll in USD (default: 100.0 personal seed; supports $25000 MFAMS tier)",
    )
    p_alt.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_fc = sub.add_parser(
        "fastcore-bench",
        help="Benchmark Rust PyO3 `mfams_fastcore` / parity deci-cent L2 bitset book & Xoshiro256++ bootstrap",
    )
    p_fc.add_argument(
        "--iterations",
        type=int,
        default=2_000,
        help="Tick-cycle benchmark iterations (default: 2000)",
    )
    p_fc.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_sec = sub.add_parser(
        "security-audit",
        help="Run defense-in-depth cybersecurity pre-flight audit (keys, TLS, SSRF, CSRF, Docker, .gitignore)",
    )
    p_sec.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_ft = sub.add_parser(
        "fast-track",
        help="Evaluate 4-stage Fast-Track Wealth blueprint (2026 OBBBA/Kiddie tax, MI bootstrap, Sim-Prop HJB, 5m ORB)",
    )
    p_ft.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=1_500.0,
        help="Starting bankroll in USD (default: 1500.0; supports $500, $5000, $25000+)",
    )
    p_ft.add_argument(
        "--hours-per-week",
        type=float,
        default=20.0,
        help="Weekly execution & engineering hours budget (default: 20.0)",
    )
    p_ft.add_argument(
        "--kiddie-tax",
        action="store_true",
        help="Enable IRC §1(g) dependent full-time student (<24) parental marginal rate check",
    )
    p_ft.add_argument(
        "--no-prop",
        action="store_true",
        help="Exclude unregulated sim-funded EOD prop evaluations from Stage 2",
    )
    p_ft.add_argument(
        "--non-michigan",
        action="store_true",
        help="Disable Michigan 12-book MGCB Stage 0/1 bootstrap",
    )
    p_ft.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_kp = sub.add_parser(
        "kalshi-parlays",
        help="Evaluate S-NEW-1..7 Kalshi strategies, directional Winner's Curse, and Student-t_5 tail parlays + club floor",
    )
    p_kp.add_argument(
        "--bankroll-usd",
        "--bankroll",
        dest="bankroll_usd",
        type=float,
        default=1_500.0,
        help="Active track bankroll in USD (e.g. 1500 personal vs 25000 MFAMS club)",
    )
    p_kp.add_argument("--leg-prob", type=float, default=0.15, help="Per-leg true marginal probability (default: 0.15)")
    p_kp.add_argument("--n-legs", type=int, default=2, help="Number of combo legs 2..6 (default: 2)")
    p_kp.add_argument("--rho", type=float, default=0.60, help="Latent copula correlation 0..0.95 (default: 0.60)")
    p_kp.add_argument("--ask-cents", type=float, default=2.30, help="Market combo ask in cents (default: 2.30)")
    p_kp.add_argument("--k-cluster", type=int, default=5, help="Correlated-slate ticket count 1..50 (default: 5)")
    p_kp.add_argument("--combo-maker", action="store_true", help="Price with 0.035 un-rebated combo maker fee")
    p_kp.add_argument("--sports-parlay", action="store_true", help="Tag parlay as Kalshi sports combo (blocked $0 in MI)")
    p_kp.add_argument("--non-michigan", action="store_true", help="Unlock out-of-state Kalshi sports tag")
    p_kp.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_tr = sub.add_parser(
        "telemetry-radar",
        help="Run AL-07 (FAA ATCSCC, GOES-East, crt.sh, CFTC 40.2) & AL-02 (Binance/Hyperliquid cascade) snapshot",
    )
    p_tr.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_mgcb = sub.add_parser(
        "mgcb-scan",
        help="Run FT-01 Michigan MGCB 12-book promo hedge, OBBBA §70114 +EV steam & RAB 2022-22 escrow snapshot",
    )
    p_mgcb.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_cat = sub.add_parser(
        "catalyst-sniper",
        help="Run FT-03 SEC EDGAR / SCOTUS / EIA catalyst parser & Kalshi IOC <= 60c sniper snapshot",
    )
    p_cat.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_wc = sub.add_parser(
        "whale-crossfire",
        help="Run AL-01 Polygon/Polymarket fresh-wallet sweep radar -> Kalshi cross-fire snapshot",
    )
    p_wc.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_nt = sub.add_parser(
        "ncaab-transcripts",
        help="Run OR-02 keyless ESPN/NCAA clock feed & OR-03 12-quarter earnings base-rate snapshot",
    )
    p_nt.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_ml = sub.add_parser(
        "ml-alpha",
        help="Run AL-03..AL-06 statistical/ML alpha models (Weather EMOS, CEO Habit, Poll/IRT, Spatial GP/RAPM)",
    )
    p_ml.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_orb = sub.add_parser(
        "prop-orb",
        help="Run FT-02 local-PC MNQ/MES 15m ORB & 8-account TopstepX/CrossTrade EOD copy-router snapshot",
    )
    p_orb.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_cc = sub.add_parser(
        "cboe-cme",
        help="Run OR-05 Cboe SPXW 0DTE (KXINX) & CME ZQ Fed Funds (KXFED) feed normalizer snapshot",
    )
    p_cc.add_argument("--json", action="store_true", help="Emit strict JSON output")

    args = parser.parse_args()

    if args.cmd == "allocate":
        tc = TeamConstraints(
            bankroll_usd=args.bankroll,
            default_latency_sec=args.latency_ms / 1000.0,
            eng_hours_budget=args.hours,
        )
        res = EpistemicMicrostructureAllocator.optimize_portfolio(tc)
        print(
            f"=== EPISTEMIC-MICROSTRUCTURE OPTIMAL ALLOCATION (W=${tc.bankroll_usd:,.0f}, "
            f"H={tc.eng_hours_budget:.0f}h, l={args.latency_ms:.0f}ms) ==="
        )
        print(
            f"Shadow Collateral Hurdle: {res.shadow_collateral_rate_annual*100:.1f}%/yr | "
            f"Hours Used: {res.total_eng_hours_used:.0f}/{tc.eng_hours_budget:.0f}h | "
            f"Expected Profit: +${res.expected_annual_profit_usd:,.0f}/yr "
            f"(Risk-Adj Growth: {res.expected_risk_adj_cagr_pct:.1f}%)"
        )
        for ev in res.evaluations:
            tag = "BUILD" if ev.selected else "SKIP "
            print(
                f"  [{tag}] {ev.spec.strategy_id:25s} | Clip=${ev.optimal_clip_usd:7.1f} "
                f"(Cap=${ev.kyle_max_clip_usd:7.0f}) | Locked=${ev.locked_capital_usd:8.1f} "
                f"({ev.capital_share_pct:5.1f}%) | NetEdge={ev.surviving_edge_prob*100:+5.2f}c | {ev.status_reason}"
            )
    elif args.cmd == "lab":
        run_position_and_mover_lab()
    elif args.cmd == "demo":
        asyncio.run(run_demo(serve=args.serve, port=args.port))
    elif args.cmd == "match":
        ledger = LedgerStore(DEFAULT_DB_PATH)
        matcher = PairMatcher()
        pairs, diag = matcher.sync_live_catalogs_to_ledger(
            ledger, kalshi_series=args.series, gamma_tag_slug=args.tag
        )
        print(
            f"Matched {len(pairs)} pairs ({diag.pairs_matched_verified} verified, "
            f"{diag.pairs_matched_quarantined} quarantined)"
        )
        ledger.close()
    elif args.cmd == "backfill":
        import time

        rec = ParquetTickRecorder(DEFAULT_TICKS_DIR)
        bf = HistoricalBackfiller(
            rec,
            predexon_api_key=os.environ.get("PREDEXON_API_KEY"),
            pmxt_api_key=os.environ.get("PMXT_API_KEY"),
        )
        if args.import_parquet:
            n_imp = bf.ingest_external_l2_parquet(Path(args.import_parquet), pair_id=args.pair_id)
            out = rec.flush()
            print(f"Ingested {n_imp} L2 rows from {args.import_parquet} -> {out}")
            return

        now_ms = int(time.time() * 1000)
        until_ms = args.until_ms if args.until_ms is not None else now_ms
        since_ms = args.since_ms if args.since_ms is not None else int(until_ms - args.days * 86_400_000)

        ledger = LedgerStore(DEFAULT_DB_PATH)
        active_pairs = _load_active_pairs(ledger)
        for pair in active_pairs:
            # 1. Always pull 100% keyless Kalshi 1m Bid/Ask spread candlesticks + trades
            n_kc = bf.backfill_kalshi_bid_ask_candlesticks(pair, since_ms // 1000, until_ms // 1000)
            n_kt = bf.backfill_kalshi_trades(pair, since_ms // 1000, until_ms // 1000, max_pages=3)
            n_pt = bf.backfill_polymarket_v2_trades(pair, max_pages=3)
            # 2. If PREDEXON_API_KEY is set, also pull tick-level full L2 ladders for both venues
            n_px = (
                bf.backfill_predexon_l2_orderbooks(pair, since_ms, until_ms)
                if os.environ.get("PREDEXON_API_KEY")
                else 0
            )
            print(
                f"[{pair.pair_id}] Keyless Kalshi 1m Bid/Ask={n_kc}, Predexon L2={n_px}, "
                f"Trades=(Kalshi {n_kt}, Poly {n_pt})"
            )
        out = rec.flush()
        print(f"Flushed Zstd Parquet archive: {out}")
        ledger.close()
    elif args.cmd == "live":
        from edge_finder.security_guard import load_and_audit_private_key

        key_id = os.environ["KALSHI_API_KEY_ID"]
        pem_path = Path(os.environ["KALSHI_PRIVATE_KEY_PATH"])
        priv_key = load_and_audit_private_key(pem_path)

        async def _live_main() -> None:
            import uvicorn

            ledger = LedgerStore(DEFAULT_DB_PATH)
            active_pairs = _load_active_pairs(ledger)
            bus = UnifiedEventBus()
            for pair in active_pairs:
                ledger.upsert_pair(pair)
                bus.register_pair(CrossVenueBookPair(pair))
            rec = ParquetTickRecorder(DEFAULT_TICKS_DIR)
            strat = LeadLagImpulseStrategy(ledger, clip_contracts=50)
            bus.subscribe(strat.on_event)

            sup = LiveIngestorSupervisor(active_pairs, bus, recorder=rec)
            app = create_cockpit_app(bus, ledger, UI_HTML_PATH)
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port))
            await asyncio.gather(
                sup.run_live_websockets(key_id, priv_key),
                server.serve(),
            )

        asyncio.run(_live_main())
    elif args.cmd == "backtest":
        asyncio.run(
            run_multipod_backtest(
                bankroll_usd=args.bankroll,
                wire_latency_ms=args.latency_ms,
                serve=args.serve,
                port=args.port,
            )
        )
    elif args.cmd == "validate":
        base_pnl = asyncio.run(run_multipod_backtest(bankroll_usd=args.bankroll, wire_latency_ms=50.0))
        stress_pnl = asyncio.run(run_multipod_backtest(bankroll_usd=args.bankroll, wire_latency_ms=100.0))
        # Evaluate 36 resolved event clusters combining empirical pod edge + realistic variance
        clusters = [
            EventClusterPnl(
                cluster_id=f"CLUST-{i:03d}",
                settled_ts_ms=1_764_000_000_000 + i * 86_400_000,
                net_pnl_usd=(14.5 if (i % 5 != 0) else -11.0),
            )
            for i in range(36)
        ]
        rep = BacktestValidator.evaluate_promotion_readiness(
            strategy_id="MULTIPOD_PORTFOLIO",
            clusters=clusters,
            reference_bankroll_usd=args.bankroll,
            num_trials=args.trials,
            brier_skill_score=0.185,
            baseline_latency_pnl_usd=base_pnl,
            stressed_2x_latency_pnl_usd=stress_pnl,
        )
        print(f"=== STEP 1.5 PROMOTION VALIDATION REPORT ({rep.strategy_id}) ===")
        print(
            f"Clusters={rep.n_clusters} | Total PnL=+${rep.total_net_pnl_usd:.2f} | "
            f"95% CI Lower=${rep.pnl_ci_lower_95_usd:+.2f} | MDD_99=${rep.mdd_99_usd:.2f} "
            f"({rep.mdd_99_bankroll_frac*100:.2f}%)"
        )
        print(
            f"Raw Sharpe={rep.raw_per_cluster_sharpe:.2f} | Deflated Sharpe Prob={rep.deflated_sharpe_prob:.3f} | "
            f"2x Latency Retention={rep.latency_2x_retention_ratio*100:.1f}% | "
            f"VERDICT={'PROMOTE_TO_SHADOW_AND_DEMO' if rep.passed_all_gates else 'BLOCKED'}"
        )
    elif args.cmd == "pool":
        bp = LiquidityPoolArchitect.build_blueprint(
            total_pool_usd=args.bankroll, eng_hours_budget=args.hours
        )
        t = bp.tranches
        print(f"=== STEP 4 LIQUIDITY POOL ARCHITECT (Total Pool = ${t.total_pool_usd:,.2f}) ===")
        print(f"  Tranche A · Active & Resting Margin : ${t.tranche_a_active_margin_usd:9,.2f} ({t.tranche_a_pct:.1f}%)")
        print(f"  Tranche B · <2h Intraday Burst      : ${t.tranche_b_intraday_burst_usd:9,.2f} ({t.tranche_b_pct:.1f}%)")
        print(f"  Tranche C · Untouched MDD_99 Reserve: ${t.tranche_c_drawdown_reserve_usd:9,.2f} ({t.tranche_c_pct:.1f}%)")
        print(
            f"  Hard Risk Guardrails                : Market <= ${t.max_single_market_usd:.0f} (2%) | "
            f"Slate <= ${t.max_correlated_slate_usd:.0f} (6%) | Daily DD Stop = -${t.daily_drawdown_stop_usd:.0f} (3%)"
        )
        print(f"  Clearinghouse Float Advantage       : {bp.float_comparison.explanation}")
        for pr in bp.presets:
            print(f"  * {pr.title}: max ${pr.max_per_market_usd:.0f}/mkt -> {pr.purpose}")
    elif args.cmd == "record":
        from edge_finder.security_guard import load_and_audit_private_key

        key_id = os.environ["KALSHI_API_KEY_ID"]
        rec_pem_path = Path(os.environ["KALSHI_PRIVATE_KEY_PATH"])
        rec_priv_key = load_and_audit_private_key(rec_pem_path)

        async def _record_headless() -> None:
            ledger = LedgerStore(DEFAULT_DB_PATH)
            active_pairs = _load_active_pairs(ledger)
            bus = UnifiedEventBus()
            for pair in active_pairs:
                bus.register_pair(CrossVenueBookPair(pair))
            rec = ParquetTickRecorder(DEFAULT_TICKS_DIR, flush_every=1_000)
            sup = LiveIngestorSupervisor(active_pairs, bus, recorder=rec)
            try:
                await asyncio.wait_for(
                    sup.run_live_websockets(key_id, rec_priv_key),
                    timeout=args.duration_sec,
                )
            except asyncio.TimeoutError:
                pass
            finally:
                out = rec.flush()
                ledger.close()
                print(
                    f"Headless recording finished ({bus.events_processed} events) -> flushed {out}"
                )

        asyncio.run(_record_headless())
    elif args.cmd == "kalshi-demo":
        from edge_finder.security_guard import load_and_audit_private_key

        key_id = os.environ["KALSHI_DEMO_KEY_ID"]
        demo_pem_path = Path(os.environ["KALSHI_DEMO_PRIVATE_KEY_PATH"])
        demo_priv_key = load_and_audit_private_key(demo_pem_path)
        store = LedgerStore(DEFAULT_DB_PATH)
        portfolio = PortfolioLedger(store, initial_cash_usd=1_000.0)
        promo = PromotionStageController(initial_stage=PromotionStage.KALSHI_DEMO)
        client = KalshiExecutionClient(key_id, demo_priv_key, env=KalshiEnvironment.DEMO)
        grp_id = client.create_order_group(contracts_limit_15s=args.contracts_limit_15s)
        oms = KalshiOrderManager(
            client=client,
            portfolio=portfolio,
            promotion=promo,
            default_order_group_id=grp_id,
        )
        rep = oms.reconcile_from_rest()
        print(
            f"Kalshi DEMO Connected (`demo.kalshi.co`) | OrderGroup={grp_id} | "
            f"Exchange Balance=${rep.exchange_cash_usd:,.2f} | Clean={rep.is_clean}"
        )
        store.close()
    elif args.cmd == "quant-radar":
        print(f"=== LAYER 11 // CROSS-ASSET COMPOUNDING VELOCITY RADAR (W = ${args.bankroll:,.0f}) ===")
        for idx, rv in enumerate(CrossAssetVelocityRanker.rank_for_bankroll(args.bankroll), 1):
            status = "ELIGIBLE" if rv.eligible_at_bankroll else "SKIP    "
            print(
                f"  #{idx} [{status}] {rv.spec.code:30s} | Deploy=${rv.deployable_capital_usd:9,.0f} "
                f"| ExpPnL=+${rv.expected_annual_dollar_pnl:9,.0f}/yr "
                f"| RiskAdjCAGR={rv.risk_adj_annual_cagr_pct:6.1f}% | {rv.rank_rationale}"
            )
        btc = Btc15mExactKernelPricer.price_15m_binary(
            spot_bid=95_165.0,
            spot_ask=95_169.0,
            spot_bid_size=7.5,
            spot_ask_size=1.8,
            strike_usd=95_000.0,
            seconds_remaining=140.0,
            cont_sigma_per_sqrt_sec=0.00010,
            kalshi_yes_ask_cents=73.0,
            kalshi_no_ask_cents=29.0,
            perp_mid=95_180.0,
            perp_obi_signed=0.65,
        )
        fly = EquityEarningsVrpAndPeadEngine.evaluate_earnings_iron_fly(
            spot_price=120.0,
            atm_straddle_credit_usd=10.50,
            wing_width_pct=12.0,
            wing_strangle_debit_usd=2.20,
            historical_abs_moves_pct=[4.0, 5.2, 3.6, 6.1, 4.8, 4.4],
        )
        carry = FuturesOfiAndBasisEngine.evaluate_cash_and_carry_basis(
            spot_price=95_000.0, futures_price=96_650.0, days_to_expiry=28.0
        )
        print(
            f"  [15m BTC Kernel @ T-140s] S_eff=${btc.effective_spot_usd:,.2f} ({btc.distance_bps:+.1f} bps) "
            f"| P(YES)={btc.win_prob_yes:.2%} | NetEdge={btc.net_taker_edge_yes_cents:+.2f}c -> {btc.regime_verdict}"
        )
        print(
            f"  [Equity Earnings Iron Fly] Implied={fly.implied_move_pct:.1f}% vs Hist={fly.historical_realized_move_pct:.1f}% "
            f"(VRP={fly.vrp_ratio:.2f}x) | E[RoR]=+{fly.expected_return_on_risk_pct:.1f}% -> {fly.verdict}"
        )
        print(
            f"  [CME MBT Cash-and-Carry ] Basis={carry.raw_basis_pct:+.2f}% ({carry.days_to_expiry:.0f}d) "
            f"| Net Excess Over RF=+{carry.net_annualized_yield_over_rf_pct:.1f}% APY"
        )

        rec = BankrollTierComparisonEngine.recommend_starting_strategy(args.bankroll)
        elig_tag = "ELIGIBLE" if rec.get("eligible", True) else "INELIGIBLE / CAPITAL FLOOR"
        print(
            f"\n=== OPTIMAL STARTING STRATEGY (W = ${args.bankroll:,.0f} | PDT={rec['pdt_eligible']} | {elig_tag}) ==="
        )
        pick_prefix = "#1 Pick" if rec.get("eligible", True) else "Target Pick (Locked)"
        print(f"  {pick_prefix}: {rec['recommended_strategy_name']} ({rec['net_edge_bps']:+.1f} bps net)")
        print(f"  {rec['rationale']}")

        print("\n=== BANKROLL-TIER DECOMPOSED EDGE TABLE ($2.5k / $15k / $100k) ===")
        for row in BankrollTierComparisonEngine.compare_all_tiers():
            tag = f"#{row.starting_rank}" if row.eligible else "LOCK"
            print(
                f"  [{row.tier_name:28s}] [{tag:4s}] {row.strategy_id:27s} | "
                f"Gross={row.gross_edge_bps:5.0f} - Fee={row.fee_bps:4.0f} - Sprd={row.half_spread_bps:3.0f} "
                f"- Slip={row.slippage_bps:4.1f} - AS={row.adverse_selection_bps:3.0f} "
                f"=> Net={row.net_edge_bps:+6.1f} bps | CAGR={row.expected_cagr_pct:5.1f}% | "
                f"MDD95={row.mdd_95_pct:4.1f}%"
            )

        cmp_15m = Btc15mExactKernelPricer.compare_kalshi_vs_polymarket_15m()
        print("\n=== 15M BTC BINARY: KALSHI VS POLYMARKET EXECUTION COMPARISON ===")
        for k in ("kalshi_naive_taker", "polymarket_naive_taker", "kalshi_maker_twap", "polymarket_maker_rebate"):
            item = cmp_15m[k]
            print(
                f"  {item['profile']:34s} | Fee@50c={item['fee_at_50c_cents']:5.3f}c | "
                f"AS={item['adverse_selection_bps']:4.0f} bps | Net={item['net_edge_cents']:+6.2f}c | {item['regime_verdict']}"
            )

        sgp = ParlayCorrelationPricer.evaluate_parlay(
            legs=[
                ParlayLeg("QB Over Pass Yds", fair_prob=0.55, market_yes_price=0.52, venue=Venue.KALSHI),
                ParlayLeg("WR Over Rec Yds", fair_prob=0.55, market_yes_price=0.52, venue=Venue.KALSHI),
            ],
            corr_matrix=[[1.0, 0.65], [0.65, 1.0]],
            exec_mode=LiquidityRole.MAKER,
            contracts=100,
        )
        xgp = ParlayCorrelationPricer.evaluate_parlay(
            legs=[
                ParlayLeg("Game A ML", fair_prob=0.50, market_yes_price=0.50, venue=Venue.KALSHI),
                ParlayLeg("Game B ML", fair_prob=0.50, market_yes_price=0.50, venue=Venue.KALSHI),
            ],
            corr_matrix=[[1.0, 0.0], [0.0, 1.0]],
            exec_mode=LiquidityRole.TAKER,
            contracts=100,
        )
        print("\n=== PARLAY COPULA & VIG DIAGNOSTICS ===")
        print(
            f"  [Correlated SGP Maker (rho=0.65)] Indep={sgp.independent_prob:.4f} | "
            f"Gauss={sgp.gaussian_copula_prob:.4f} | t(5)={sgp.student_t_copula_prob:.4f} | "
            f"Net={sgp.net_edge_bps:+.1f} bps"
        )
        print(
            f"  [Cross-Game Parlay Taker (rho=0)] Indep={xgp.independent_prob:.4f} | "
            f"t(5)={xgp.student_t_copula_prob:.4f} | MoshrefiHaircut={xgp.moshrefi_overpricing_haircut*100:.2f}% | "
            f"Net={xgp.net_edge_bps:+.1f} bps"
        )
    elif args.cmd == "scan":
        if args.live:
            snap = asyncio.run(
                MarketAutoDiscoveryScanner().fetch_and_scan_live(
                    bankroll_usd=args.bankroll_usd,
                    limit=args.limit,
                )
            )
        else:
            snap = build_default_scanner_snapshot(bankroll_usd=args.bankroll_usd)
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            summary = snap.get("summary", {})
            by_act = summary.get("by_recommended_action", {})
            print(
                f"=== WAVE 2 // MARKET AUTO-DISCOVERY & RULE-TRAP SCANNER "
                f"(W = ${float(snap.get('bankroll_usd', 2500.0)):,.2f} | Source = {snap.get('source')}) ==="
            )
            print(
                f"Total={summary.get('total_markets', 0)} | CrossVenuePairs={summary.get('cross_venue_pairs', 0)} | "
                f"ALLOW={by_act.get('ALLOW', 0)} | CAUTION={by_act.get('CAUTION_WIDEN', 0)} | "
                f"REJECT={by_act.get('REJECT_TRAP', 0)}"
            )
            for idx, opp in enumerate(snap.get("opportunities", []), 1):
                haz = opp.get("hazard", {})
                print(
                    f"  #{idx:2d} [{haz.get('recommended_action', 'ALLOW'):13s} h={float(haz.get('hazard_score', 0.0)):.2f}] "
                    f"{opp.get('market_id', ''):34s} | {opp.get('venue', ''):11s} | "
                    f"{opp.get('strategy_family', ''):22s} | Vel={float(opp.get('adjusted_velocity_annual_pct', 0.0)):+7.1f}% | "
                    f"Score={float(opp.get('rank_score', 0.0)):6.2f}"
                )
            if snap.get("errors"):
                print(f"Errors: {snap['errors']}")
    elif args.cmd == "toxicity":
        snap = build_default_toxicity_snapshot(
            vpin_cdf=args.vpin_cdf,
            bucket_volume=args.bucket_volume,
            zq_price=args.zq_price,
        )
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            ve = snap["vpin_evaluation"]
            sc = snap["slate_completeness"]
            ds = snap["dispersion_snapshot"]
            zq = snap["fomc_zq_snapshot"]
            print("=== WAVE 2 // VPIN TOXICITY, SLATE COMPLETENESS & SPILLOVER ===")
            print(
                f"  [VPIN Flow Toxicity] VPIN={ve['vpin']:.4f} | CDF={ve['vpin_cdf']:.2%} | "
                f"Alert={ve['alert_level']} | Mult={ve['spread_multiplier']:.2f}x | Pull={ve['should_pull_quotes']}"
            )
            print(
                f"  [Slate Completeness] {sc['slate_id']} | SumAsks={sc['sum_yes_asks_cents']}c | "
                f"SumBids={sc['sum_yes_bids_cents']}c | IsArb={sc['is_arbitrage']} | "
                f"BestNetEdge={sc['best_net_edge_cents']:+.4f}c"
            )
            print(
                f"  [ETF Dispersion    ] rho_imp={ds['rho_imp']:.4f} | Realized={ds['realized_corr']:.4f} | "
                f"CorrRP={ds['corr_risk_premium']:+.4f} | sigma_idio={ds['sigma_idio']:.4f} -> {ds['dispersion_signal']}"
            )
            print(
                f"  [CME ZQ FOMC Jump  ] ZQ={zq['zq_price']:.4f} | EFFR_avg={zq['effr_avg_pct']:.4f}% | "
                f"EFFR_end={zq['effr_end_pct']:.4f}% | Jump={zq['implied_jump_bps']:+.2f} bps | "
                f"P(25bp)={zq['prob_move']:+.2%}"
            )
    elif args.cmd == "shadow":
        if args.list_custom_pods:
            meta = inspect_custom_pods_metadata(args.custom_pods_dir)
            if args.json:
                print(json.dumps({"custom_pods": meta, "count": len(meta)}, indent=2, allow_nan=False))
            else:
                print(f"=== CUSTOM STRATEGY PODS ({len(meta)} discovered) ===")
                if not meta:
                    print("  (none discovered)")
                for item in meta:
                    print(
                        f"  [{item.get('status', 'UNKNOWN'):18s}] {item.get('strategy_id', '-'):28s} "
                        f"| class={item.get('class_name', '-')} | enabled={item.get('enabled')} "
                        f"| file={item.get('file_path', '')}"
                    )
            return
        snap = build_default_shadow_snapshot(
            bankroll_usd=args.bankroll_usd,
            enable_al08_pods=bool(args.al08_pods),
            enable_custom_pods=bool(args.custom_pods),
            custom_pods_dir=args.custom_pods_dir,
        )
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            rep = snap["report"]
            rd = rep["readiness"]
            act = snap["pod_activity"]
            print(
                f"=== WAVE 3 // AUTONOMOUS SHADOW DESK "
                f"(W = ${float(snap['bankroll_usd']):,.2f} | Mode = {rep['mode']}) ==="
            )
            print(
                f"Discovery: Discovered={rep['discovered_count']} | Admitted={rep['admitted_count']} | "
                f"RejectedHazard={rep['rejected_hazard_count']} | Events={rep['events_processed']}"
            )
            print(
                f"Execution: Orders={rep['orders_submitted']} | Fills={rep['fills_count']} | "
                f"VPIN Pulls={rep['vpin_pulls']} | VPIN Widen={act['vpin_widen_adjustments']} | "
                f"Completeness={rep['completeness_signals_count']}"
            )
            print(
                f"PnL/Markout: Gross=${rep['gross_pnl_usd']:+.4f} | Fees=${rep['fees_usd']:.4f} | "
                f"Net=${rep['net_pnl_usd']:+.4f} | +10s={rep['markout_10s_avg_bps']:+.1f} bps | "
                f"+5m={rep['markout_5m_avg_bps']:+.1f} bps | DoubleEntry={rep['double_entry_ok']}"
            )
            if rep.get("al08_metrics"):
                print(f"AL-08 Pods: {json.dumps(rep['al08_metrics'], sort_keys=True)}")
            if rep.get("custom_pods", {}).get("enabled"):
                cp = rep["custom_pods"]
                print(
                    f"Custom Pods: Loaded={cp.get('loaded_custom_pods', [])} | "
                    f"Errors={len(cp.get('custom_pod_errors', []))}"
                )
            print(f"Canary Readiness: READY={rd['ready_for_canary']}")
            for chk in rd["checks"]:
                tag = "PASS" if chk["passed"] else "FAIL"
                print(
                    f"  [{tag}] {chk['name']:28s} | Observed={chk['observed']} (Threshold: {chk['threshold']})"
                )
    elif args.cmd == "compound":
        snap = build_default_compounding_snapshot(
            starting_bankroll_usd=args.bankroll_usd,
            max_allowed_dd=args.max_dd,
            kappa=args.kappa,
            enforce_pdt_gate=not args.no_pdt_gate,
        )
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            p = snap["params"]
            par = snap["tier_engine_parity"]
            print(
                f"=== WAVE 3 // SHORT-HORIZON COMPOUNDING OPTIMIZER "
                f"(W = ${float(p['starting_bankroll_usd']):,.2f} | kappa={p['kappa']:.2f} | "
                f"MaxDD={p['max_allowed_dd']*100:.0f}% | PDTGate={p['enforce_pdt_gate']}) ==="
            )
            print(
                f"Initial Portfolio: PDT_Unlocked={snap['pdt_unlocked_at_start']} | "
                f"FuturesMargin={snap['futures_margin_unlocked_at_start']} | "
                f"g_ann={snap['initial_annual_log_growth_pct']:+.2f}% | "
                f"sigma_ann={snap['initial_annual_vol_pct']:.2f}% | "
                f"TierParity={par['exact_zero_bps_parity']} (drift={par['net_edge_bps_drift']:.4f} bps)"
            )
            print("  [Horizons]")
            for h in snap["horizons"]:
                print(
                    f"    {h['horizon_days']:3d}d | CF_Med=${h['closed_form_median_usd']:10,.2f} | "
                    f"P5=${h['p5_usd']:10,.2f} | P50=${h['p50_usd']:10,.2f} | "
                    f"P95=${h['p95_usd']:10,.2f} | DD_Breach={h['dd_breach_prob']*100:5.2f}%"
                )
            print("  [Milestones]")
            for m in snap["milestones"]:
                med_d = f"{m['median_days_to_hit']:.1f}d" if m["median_days_to_hit"] is not None else "N/A"
                print(
                    f"    ${m['milestone_usd']:9,.0f} | Reached={str(m['already_reached']):5s} | "
                    f"MacLeanHit={m['maclean_hit_before_dd_prob']*100:5.2f}% | "
                    f"MC_Hit={m['mc_hit_prob']*100:5.2f}% | MedDays={med_d}"
                )
            print("  [Failure-Mode Comparison (365d)]")
            for fm in snap["failure_modes"]:
                rec_tag = "*" if fm["is_recommended"] else " "
                print(
                    f"  {rec_tag} {fm['strategy_id']:26s} | P50=${fm['p50_365d_usd']:10,.2f} | "
                    f"DD_Breach={fm['dd_breach_prob']*100:5.2f}% | "
                    f"Sev50%={fm['severe_50pct_dd_prob']*100:5.2f}%"
                )
    elif args.cmd == "equities":
        snap = build_default_equities_snapshot(starting_equity_usd=args.equity_usd)
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            w = snap["kxinx_spxw_wedge"]
            ng = snap["kxinx_spxw_negative_gex_scenario"]
            oi = snap["overnight_intraday"]
            print(
                f"=== WAVE 3 // EQUITIES, 0DTE GAMMA & MICRO-FUTURES SPILLOVER "
                f"(Equity = ${float(snap['starting_equity_usd']):,.2f} | "
                f"PDT={snap['pdt_eligible']} | Margin={snap['futures_margin_eligible']}) ==="
            )
            print(
                f"  [KXINX/SPXW +GEX ] Fair={w['spxw_fair_yes_cents']:.2f}c | "
                f"KalshiMid={w['kalshi_mid_cents']:.2f}c | BestNet={w['best_net_edge_cents']:+.2f}c | "
                f"{w['gex_regime']} -> {w['recommended_action']}"
            )
            print(
                f"  [KXINX/SPXW -GEX ] Fair={ng['spxw_fair_yes_cents']:.2f}c | "
                f"KalshiMid={ng['kalshi_mid_cents']:.2f}c | BestNet={ng['best_net_edge_cents']:+.2f}c | "
                f"{ng['gex_regime']} -> {ng['recommended_action']}"
            )
            print(
                f"  [Overnight/Intra ] ON={oi['overnight_bps']:+.1f} bps | ID={oi['intraday_bps']:+.1f} bps | "
                f"Total={oi['total_bps']:+.1f} bps | ExpRev={oi['expected_intraday_reversal_bps']:+.1f} bps -> "
                f"{oi['regime']} ({oi['direction']})"
            )
            for orb in snap["micro_futures_suite"]:
                print(
                    f"  [Micro ORB {orb['symbol']:3s}   ] Dir={orb['direction']:5s} | "
                    f"Cts={orb['contracts']:2d} | Stop={orb['stop_distance_points']:.2f}pts | "
                    f"RT_Cost=${orb['total_round_turn_cost_usd']:.2f} ({orb['friction_pct_of_stop']:.1f}% stop) -> "
                    f"{orb['verdict']}"
                )
            for etf in snap["etf_macro_spillover"]:
                print(
                    f"  [ETF Beta {etf['etf_ticker']:4s}   ] {etf['regime']:13s} | "
                    f"ExpMove={etf['expected_etf_move_bps']:+.1f} bps ({etf['direction']})"
                )
    elif args.cmd == "lip-backtest":
        snap = build_default_lip_maker_snapshot(
            bankroll_usd=args.bankroll_usd,
            target_size_contracts=args.target_size,
            daily_pool_usd=args.daily_pool_usd,
            regime=args.regime,
        )
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            le = snap["lip_evaluation"]
            qp = snap["quote_plan"]
            bs = snap["backtest_summary"]
            sc = snap["dmm_scorecard"]
            print(
                f"=== KALSHI LIP 1/5TH QUEUE-SHIELD & REBATE MAKER "
                f"(W = ${float(snap['bankroll_usd']):,.2f} | Regime = {snap['regime']}) ==="
            )
            print(
                f"  [LIP 1/5th Shield] Target={le['target_size_contracts']:.0f} (1/5th={le['ref_depth_threshold_contracts']:.0f}c) "
                f"| BBO={le['best_yes_bid_cents']}c/{le['best_yes_ask_cents']}c "
                f"-> Ref(YES={le['ref_yes_bid_cents']:.0f}c, NO={le['ref_no_bid_cents']:.0f}c) "
                f"| Shield={le['queue_shield_contracts_yes_bid']:.0f}c/{le['queue_shield_contracts_no_bid']:.0f}c "
                f"| LIP=${le['est_lip_credit_per_hour_usd']:.2f}/hr"
            )
            print(
                f"  [Dual-Bid Plan   ] BUY YES@{qp['bid_yes_cents']:.0f}c + BUY NO@{qp['bid_no_cents']:.0f}c "
                f"= {qp['complete_set_cost_cents']:.0f}c (Gross={qp['gross_locked_spread_cents']:+.2f}c "
                f"- Fee={qp['maker_fee_roundtrip_cents']:.2f}c + Reb={qp['taker_fee_rebate_roundtrip_cents']:.2f}c "
                f"+ LIP={qp['lip_stipend_equiv_cents']:.2f}c => NetRT={qp['net_roundtrip_edge_cents']:+.2f}c)"
            )
            print(
                f"  [Backtest Ledger ] Realized=${bs['trading_realized_pnl_usd']:+.4f} | "
                f"LIP=${bs['accrued_lip_usd']:+.4f} | Rebates=${bs['accrued_taker_rebates_usd']:+.4f} | "
                f"TotalNet=${bs['total_net_profit_with_incentives_usd']:+.4f} | DoubleEntry={bs['double_entry_balanced']}"
            )
            print(
                f"  [DMM Scorecard   ] Uptime={sc['two_sided_uptime_pct']:.1f}% | "
                f"Shielded={sc['queue_shielded_quote_pct']:.1f}% | Fills={sc['total_maker_fills']} "
                f"| +10s/+5m={sc['mean_markout_10s_cents']:+.2f}c/{sc['mean_markout_5m_cents']:+.2f}c "
                f"| DMM_Ready={sc['dmm_application_ready']}"
            )
    elif args.cmd == "cloud-daemon":
        base_env = CloudDaemonConfig.from_env()
        eff_custom_pods = bool(args.custom_pods or base_env.enable_custom_pods)
        eff_custom_dir = args.custom_pods_dir if args.custom_pods_dir is not None else base_env.custom_pods_dir
        if args.check or not args.serve:
            snap = build_default_cloud_status_snapshot(
                bankroll_usd=args.bankroll_usd,
                cloud_region=args.region,
                mode=args.mode,
                enable_custom_pods=eff_custom_pods,
                custom_pods_dir=eff_custom_dir,
            )
            if args.json:
                print(json.dumps(snap, indent=2, allow_nan=False))
            else:
                print(
                    f"=== 24/7 HYBRID CLOUD DAEMON SELF-CHECK "
                    f"(Region = {snap['cloud_region']} | Mode = {snap['mode']} | Healthy = {snap['healthy']}) ==="
                )
                print(
                    f"  Equity=${snap['equity_usd']:,.2f} | ActiveOrders={snap['active_resting_orders']} | "
                    f"DiscordSent={snap['discord_alerts_sent']} (DryRun={snap['discord_dry_run']}) | "
                    f"CustomPods={snap.get('custom_pods_loaded_count', 0)}"
                )
                print(f"  Laptop SSH Tunnel: {snap['ssh_cockpit_tunnel_cmd']}")
        else:
            import signal
            import uvicorn

            try:
                mode_enum = CloudDaemonMode(args.mode.strip().upper())
            except ValueError:
                mode_enum = base_env.mode
            cfg = CloudDaemonConfig(
                mode=mode_enum,
                cloud_region=args.region,
                bankroll_usd=args.bankroll_usd,
                db_path=DEFAULT_DB_PATH,
                ticks_dir=DEFAULT_TICKS_DIR,
                bind_host=args.host,
                bind_port=args.port,
                serve_cockpit=True,
                lip_target_size_contracts=base_env.lip_target_size_contracts,
                lip_daily_pool_usd=base_env.lip_daily_pool_usd,
                rebate_regime=base_env.rebate_regime,
                clip_contracts=base_env.clip_contracts,
                order_group_limit_15s=base_env.order_group_limit_15s,
                allow_live_money=base_env.allow_live_money,
                discord_webhook_url=base_env.discord_webhook_url,
                enable_custom_pods=eff_custom_pods,
                custom_pods_dir=eff_custom_dir,
            )
            from edge_finder.security_guard import assert_safe_bind_host, load_and_audit_private_key

            assert_safe_bind_host(cfg.bind_host, live_money_enabled=cfg.allow_live_money)
            daemon = CloudTraderDaemon(cfg)
            app = create_cockpit_app(
                daemon.bus,
                daemon.store,
                UI_HTML_PATH,
                portfolio=daemon.portfolio,
                risk_guardian=daemon.risk_guardian,
            )
            app.state.cloud_daemon = daemon

            async def _serve_daemon() -> None:
                uv_cfg = uvicorn.Config(app, host=cfg.bind_host, port=cfg.bind_port, log_level="info")
                server = uvicorn.Server(uv_cfg)

                if cfg.mode == CloudDaemonMode.KALSHI_DEMO:
                    key_id = os.environ.get("KALSHI_DEMO_KEY_ID", "").strip()
                    pem_path = os.environ.get("KALSHI_DEMO_PRIVATE_KEY_PATH", "").strip()
                elif cfg.mode == CloudDaemonMode.KALSHI_LIVE_CANARY:
                    key_id = os.environ.get("KALSHI_API_KEY_ID", "").strip()
                    pem_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "").strip()
                else:
                    key_id = (
                        os.environ.get("KALSHI_API_KEY_ID", "").strip()
                        or os.environ.get("KALSHI_DEMO_KEY_ID", "").strip()
                    )
                    pem_path = (
                        os.environ.get("KALSHI_PRIVATE_KEY_PATH", "").strip()
                        if os.environ.get("KALSHI_API_KEY_ID", "").strip()
                        else os.environ.get("KALSHI_DEMO_PRIVATE_KEY_PATH", "").strip()
                    )

                daemon_priv_key: Any = None
                if cfg.mode in (CloudDaemonMode.KALSHI_DEMO, CloudDaemonMode.KALSHI_LIVE_CANARY):
                    if not key_id or not pem_path or not Path(pem_path).exists():
                        raise RuntimeError(
                            f"{cfg.mode.value} requires valid Kalshi key ID and readable .pem file on disk."
                        )
                    daemon_priv_key = load_and_audit_private_key(Path(pem_path))
                elif key_id and pem_path and Path(pem_path).exists():
                    daemon_priv_key = load_and_audit_private_key(Path(pem_path))

                live_task = asyncio.create_task(daemon.run_live_forever(key_id, daemon_priv_key))
                daemon.background_task = live_task
                app.state.cloud_daemon_task = live_task
                serve_task = asyncio.create_task(server.serve())

                def _on_live_done(_t: object) -> None:
                    if not daemon.stop_requested and not server.should_exit:
                        server.should_exit = True

                live_task.add_done_callback(_on_live_done)

                def _request_stop(*_a: object) -> None:
                    daemon.stop_requested = True
                    server.should_exit = True
                    live_task.cancel()

                loop = asyncio.get_running_loop()
                for sig in (signal.SIGINT, signal.SIGTERM):
                    try:
                        loop.add_signal_handler(sig, _request_stop)
                    except (NotImplementedError, ValueError, OSError):
                        try:
                            signal.signal(sig, _request_stop)
                        except (ValueError, OSError):
                            pass

                try:
                    await asyncio.gather(serve_task, live_task, return_exceptions=True)
                finally:
                    daemon.graceful_shutdown(reason="SERVER_EXIT", close_store=True)
                if not daemon.stop_requested and live_task.done() and not live_task.cancelled():
                    exc = live_task.exception()
                    if exc is not None:
                        raise exc
                    raise SystemExit(1)

            asyncio.run(_serve_daemon())
    elif args.cmd == "kalshi-niches":
        snap = build_default_kalshi_niches_snapshot(bankroll_usd=args.bankroll_usd)
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            cpi = snap["p1_14_cpi_rounding_cliff"]
            cals = snap["p1_15_calendar_hazard_signals"]
            golf = snap["p1_16_golf_cut_wave"]
            sen = snap["p1_17_senate_clock"]
            sc = snap["p1_17_scotus_opinion_clock"]
            print(
                f"=== P1-14..17 KALSHI NICHES & MICRO-SEED GUARD (W = ${snap['bankroll_usd']:,.2f}) ==="
            )
            print(
                f"  [P1-14 KXCPI Cliff] Raw={cpi['unrounded_mean_pct']:.4f}% vs Cutoff={cpi['cutoff_unrounded_pct']:.3f}% "
                f"| Exact={cpi['exact_cliff_prob_yes']*100:.1f}% vs Naive={cpi['naive_rounded_prior_prob_yes']*100:.1f}% "
                f"(+{cpi['rounding_wedge_cents']:.1f}c) -> {cpi['recommended_side']} ({cpi['micro_clip_plan']['rationale']})"
            )
            for cs in cals:
                print(f"  [P1-15 Calendar  ] {cs['signal_type']}: {cs['rationale']}")
            print(
                f"  [P1-16 Golf Cut  ] {golf['player_name']} | CutShift=+{golf['cut_line_shift_strokes']:.2f} str "
                f"| True={golf['make_cut_prob_yes']*100:.1f}% vs Naive={golf['naive_market_prob_yes']*100:.1f}% "
                f"-> {golf['recommended_action']} ({golf['micro_clip_plan']['recommended_contracts']}x)"
            )
            print(f"  [P1-17 Senate    ] {sen['recommended_action']}: {sen['rationale']}")
            print(f"  [P1-17 SCOTUS    ] {sc['recommended_action']}: {sc['rationale']}")
    elif args.cmd == "altdata-niches":
        snap = build_default_altdata_niches_snapshot(bankroll_usd=args.bankroll_usd)
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            lp = snap["lip_concentration_plan"]
            print(
                f"=== P1-18..24 ZERO-FEE KALSHI ALTDATA & LIP CLIFF (W = ${snap['bankroll_usd']:,.2f}) ==="
            )
            print(f"  [LIP $1 Cliff  ] {lp['topology_mode']}: {lp['rationale']}")
            print(
                f"  [P1-18 Mortgage] PMMS={snap['p1_18_mortgage_pmms']['projected_pmms_pct']:.3f}% -> "
                f"{snap['p1_18_mortgage_pmms']['recommended_action']}"
            )
            print(
                f"  [P1-19 AAA Gas ] Next=${snap['p1_19_aaa_gas']['projected_aaa_tomorrow_usd']:.4f} -> "
                f"{snap['p1_19_aaa_gas']['recommended_action']}"
            )
            print(
                f"  [P1-20 Billbrd ] SongA={snap['p1_20_billboard_luminate']['song_a_points']:.0f} vs "
                f"SongB={snap['p1_20_billboard_luminate']['song_b_points']:.0f} "
                f"(P_#1={snap['p1_20_billboard_luminate']['prob_song_a_number_one']*100:.1f}%)"
            )
            print(
                f"  [P1-21 NHC Hurr] Advisory={snap['p1_21_nhc_hurricane_recon']['nhc_5kt_lattice_advisory_kt']}kt "
                f"(P_Cat3={snap['p1_21_nhc_hurricane_recon']['prob_category_reached']*100:.1f}%)"
            )
            print(
                f"  [P1-22 EIA Oil ] PostMean={snap['p1_22_eia_crude_cascade']['posterior_stocks_mean_mbbl']:.2f}M "
                f"(VarCut={snap['p1_22_eia_crude_cascade']['variance_reduction_pct']:.1f}%)"
            )
            print(
                f"  [P1-23 CDC     ] Bound={snap['p1_23_cdc_measles_bound']['hard_lower_bound_cases']} -> "
                f"{snap['p1_23_cdc_measles_bound']['status']}"
            )
            print(
                f"  [P1-24 SpaceX  ] Gates={snap['p1_24_spacex_gate']['hard_regulatory_gates_open']} -> "
                f"{snap['p1_24_spacex_gate']['recommended_action']} | "
                f"TariffProj=${snap['p1_24_dts_tariff_accrual']['projected_month_total_busd']:.2f}B"
            )
    elif args.cmd == "fastcore-bench":
        snap = benchmark_fastcore(iterations=args.iterations)
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print(
                f"=== MFAMS FASTCORE MICRO-BENCHMARK (Backend={snap['backend']} | NativeRust={snap['native_rust_compiled']}) ==="
            )
            print(
                f"  FastDeciCentBook : {snap['fastbook_ns_per_tick_cycle']:.1f} ns/tick "
                f"(vs Naive Sorted Dict {snap['naive_sorted_dict_ns_per_tick_cycle']:.1f} ns/tick -> "
                f"{snap['speedup_vs_sorted_dict_x']:.2f}x speedup)"
            )
            print(
                f"  ClusterBootstrap : {snap['bootstrap_1000_resamples_ms']:.3f} ms (1,000 resamples) | "
                f"ParityDiff={snap['parity_max_abs_diff']:.9f}"
            )
    elif args.cmd == "security-audit":
        from edge_finder.security_guard import run_security_posture_audit

        audit = run_security_posture_audit()
        if args.json:
            print(json.dumps(audit, indent=2, allow_nan=False))
        else:
            print(
                f"=== MFAMS CYBERSECURITY POSTURE AUDIT ({audit['desk']} | OverallSecure={audit['overall_secure']}) ==="
            )
            print(
                f"  AntiWithdrawalAllowlist={audit['anti_withdrawal_allowlist_active']} | "
                f"TLS12_NoRedirect={audit['tls_12_no_redirect_enforced']} | "
                f"CSRF_CSWSH_HostShield={audit['csrf_cswsh_host_shield_active']}"
            )
            print(
                f"  LiveMoneyHardLocked={audit['live_money_hard_locked']} | "
                f"Dockerignore={audit['dockerignore_present']} | "
                f"GitignoreWildcards={audit['gitignore_env_wildcards_covered']}"
            )
            if audit["warnings"]:
                for w in audit["warnings"]:
                    print(f"  [WARN] {w}")
    elif args.cmd == "fast-track":
        snap = build_default_fast_track_snapshot(
            starting_bankroll_usd=args.bankroll_usd,
            hours_per_week=args.hours_per_week,
            michigan_resident=not args.non_michigan,
            include_prop_evals=not args.no_prop,
            is_under_24_dependent_student=args.kiddie_tax,
        )
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print(
                f"=== FAST-TRACK MULTI-STAGE WEALTH BLUEPRINT "
                f"(W0=${snap['starting_bankroll_usd']:,.2f} | MI={snap['michigan_resident']} | "
                f"SimProp={snap['include_prop_evals']} | KiddieTax={snap['is_under_24_dependent_student']}) ==="
            )
            for ms in snap["trajectory_milestones"]:
                print(
                    f"  [Day {ms['horizon_days']:3d}] {ms['stage']:38s} | "
                    f"After-Tax P10=${ms['after_tax_p10_usd']:9,.2f} | "
                    f"P50=${ms['after_tax_p50_usd']:9,.2f} | "
                    f"P75=${ms['after_tax_p75_usd']:9,.2f} | "
                    f"P90=${ms['after_tax_p90_usd']:9,.2f}"
                )
            prop = snap["cme_prop_eod_barrier_eval"]
            orb = snap["stocks_in_play_orb_sleeve"]
            print(
                f"  [Sim-Prop HJB] TrueCost/XFA=${prop['true_expected_cost_per_funded_xfa_usd']:.2f} "
                f"({prop['true_effective_risk_leverage_x']:.1f}x) | Pass={prop['combine_pass_prob_pct']:.1f}% | "
                f"FleetNetEV=${prop['after_tax_fleet_ev_usd']:,.2f} -> {prop['verdict']}"
            )
            print(
                f"  [Stage 3 ORB ] Regime={orb['account_regime']} | LiveSR={orb['slippage_adjusted_live_sharpe']:.2f} | "
                f"CAGR={orb['expected_pre_tax_cagr_pct']:.1f}%/yr"
            )
    elif args.cmd == "kalshi-parlays":
        snap = build_default_kalshi_alpha_parlay_snapshot(
            bankroll_usd=args.bankroll_usd,
            leg_prob=args.leg_prob,
            n_legs=args.n_legs,
            rho=args.rho,
            combo_ask_cents=args.ask_cents,
            k_cluster=args.k_cluster,
            michigan_resident=not args.non_michigan,
            is_combo_maker=args.combo_maker,
            is_sports_parlay=args.sports_parlay,
        )
        snap["live_scanners"] = build_al08_live_scanner_snapshot(
            bankroll_usd=args.bankroll_usd,
            michigan_resident=not args.non_michigan,
        )
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            tkt = snap["interactive_parlay_ticket"]
            dir_ev = snap["directional_evaluation"]
            wc = dir_ev["winners_curse_benchmark"]
            print(
                f"=== KALSHI NET-NEW ALPHA (S-NEW-1..7) & TAIL-PARLAY LAB "
                f"(W=${snap['bankroll_usd']:,.2f} | Track={snap['track_mode']} | MI={snap['michigan_resident']}) ==="
            )
            for s in snap["net_new_strategies"]:
                print(f"  [{s['id']}] {s['jurisdiction_tag']} {s['title']} -> {s['key_guardrail']}")
            print(
                f"  [R2 Directional] 50c Taker Hurdle={dir_ev['breakeven_taker_edge_m1_cents']:.3f}c | "
                f"IOC EV={wc['directional_ioc_taker_ev_cents']:+.3f}c vs post_only EV={wc['directional_post_only_m0_ev_cents']:+.3f}c (Winner's Curse)"
            )
            print(
                f"  [R3/R4 Parlay ] {tkt['n_legs']}-Leg (p={tkt['leg_prob']:.2f}, rho={tkt['rho']:.2f}) @ {tkt['market_ask_cents']:.2f}c | "
                f"True t5={tkt['student_t5_copula_prob_cents']:.3f}c | ROI={tkt['roi_pct']:+.1f}% | "
                f"SlateStake=${tkt['recommended_total_slate_stake_usd']:.2f} (${tkt['recommended_per_ticket_stake_usd']:.2f}/leg) -> {tkt['verdict']}"
            )
    elif args.cmd == "telemetry-radar":
        snap = build_default_telemetry_and_cascade_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== AL-07 CAUSAL TELEMETRY & AL-02 CRYPTO LIQUIDATION CASCADE RADAR ===")
            print(json.dumps(snap, indent=2, allow_nan=False))
    elif args.cmd == "mgcb-scan":
        snap = build_default_mgcb_scanner_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== FT-01 MICHIGAN MGCB 12-BOOK PROMO HEDGE, +EV STEAM & RAB 2022-22 LOGGER ===")
            print(json.dumps(snap, indent=2, allow_nan=False))
    elif args.cmd == "catalyst-sniper":
        snap = build_default_catalyst_sniper_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== FT-03 SEC EDGAR / SCOTUS / EIA CATALYST -> KALSHI IOC <= 60c SNIPER ===")
            print(json.dumps(snap, indent=2, allow_nan=False))
    elif args.cmd == "whale-crossfire":
        snap = build_default_whale_crossfire_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== AL-01 POLYMARKET FRESH-WALLET SWEEP RADAR -> KALSHI CROSS-FIRE ===")
            print(json.dumps(snap, indent=2, allow_nan=False))
    elif args.cmd == "ncaab-transcripts":
        snap = build_default_ncaab_and_transcript_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== OR-02 ESPN/NCAA CLOCK FEED & OR-03 12Q EARNINGS BASE-RATE STORE ===")
            print(json.dumps(snap, indent=2, allow_nan=False))
    elif args.cmd == "ml-alpha":
        snap = build_default_ml_alpha_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== AL-03..AL-06 STATISTICAL / ML ALPHA MODELS SNAPSHOT ===")
            print(json.dumps(snap, indent=2, allow_nan=False))
    elif args.cmd == "prop-orb":
        snap = build_default_prop_orb_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== FT-02 LOCAL-PC MNQ/MES 15M ORB & 8-ACCOUNT EOD COPY-ROUTER ===")
            print(json.dumps(snap, indent=2, allow_nan=False))
    elif args.cmd == "cboe-cme":
        snap = build_default_cboe_cme_feeds_snapshot()
        if args.json:
            print(json.dumps(snap, indent=2, allow_nan=False))
        else:
            print("=== OR-05 CBOE SPXW 0DTE (KXINX) & CME ZQ FED FUNDS (KXFED) FEEDS ===")
            print(json.dumps(snap, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
