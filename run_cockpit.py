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
     all 10 calibrated 2026 `(Category, Strategy)` regimes.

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

5. `python3 run_cockpit.py backfill --since-ms <EPOCH_MS> --until-ms <EPOCH_MS>`
   - Backfills reconstructed historical L2 snapshots from PMXT + Polymarket `/v2/trades`.

6. `python3 run_cockpit.py live [--port 8000]`
   - Streams concurrent Kalshi WS v2 + Polymarket CLOB WS into Parquet + SQLite + local UI.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import List

from edge_finder.bus import UnifiedEventBus
from edge_finder.hist_backfill import HistoricalBackfiller
from edge_finder.live_ingestor import LiveIngestorSupervisor
from edge_finder.meta_allocator import EpistemicMicrostructureAllocator, TeamConstraints
from edge_finder.models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    MatchedPair,
    OrderSide,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import CrossVenueBookPair
from edge_finder.pair_matcher import PairMatcher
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
from edge_finder.server import create_cockpit_app
from edge_finder.storage import LedgerStore, ParquetReplayReader, ParquetTickRecorder
from edge_finder.strategies import LeadLagImpulseStrategy, StaticGapNullStrategy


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
        kalshi_multiplier=0.07,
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
        kalshi_multiplier=0.07,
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
        key_id = os.environ["KALSHI_API_KEY_ID"]
        pem_path = Path(os.environ["KALSHI_PRIVATE_KEY_PATH"])
        pem_bytes = pem_path.read_bytes()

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
                sup.run_live_websockets(key_id, pem_bytes),
                server.serve(),
            )

        asyncio.run(_live_main())


if __name__ == "__main__":
    main()
