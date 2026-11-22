# MFAMS Edge Finder — Core L2 Microstructure, Lead-Lag, Niche Alpha & Position Dynamics Engine

Watch two prediction markets price the same event, prove via Level-2 backtesting why static resting gaps vanish after quadratic taker fees, capture asynchronous **cross-venue lead-lag dislocations**, classify **Big-Mover jumps** (`Informed Continuation` vs. `Vacuum Mean-Reversion` + `30.8s` Layer-3 `Above K` ladder lags), lock in `60s` TWAP/BRTI settlement partial sums, and allocate engineering hours + bankroll via the closed-form **Epistemic-Microstructure Allocation Functional**.

## Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `edge_finder/position_dynamics.py` | Layer 10 Position Pathologies & Big-Mover Engine: [Dalen (2026) Dual-Space Binary Greeks](https://arxiv.org/html/2510.15205v2), [Glosten-Harris + Supervised Whale `SCI` Jump Classifier](https://arxiv.org/html/2604.27041v1) (`AUC = 0.908`), [Shi & Zhai (2026) Layer-3 `Above K` Monotonicity Lag Scanner](https://arxiv.org/html/2610.23517v1), 60-second CF Benchmarks BRTI / Chainlink TWAP Partial-Sum Lock-In, [Gebele & Matthes (2026) `ASW` + Pre-Dispute Bond Recycle](https://arxiv.org/abs/2605.31431), and [Cardozo (2026)](https://arxiv.org/html/2609.12878v1) / [Qiu & Qiu (2026)](https://arxiv.org/html/2610.13593v1) Tail Convexity Optimizer |
| `edge_finder/meta_allocator.py` | Epistemic-Microstructure Strategy & Category Meta-Allocator: Friction- & Slippage-Saturated Dollar Kelly Law ([Kelly, 1956](https://www.princeton.edu/~wbialek/rome/refs/kelly_56.pdf); [Kyle, 1985](https://econpapers.repec.org/RePEc:ecm:emetrp:v:53:y:1985:i:6:p:1315-35); [Baker & McHale, 2013](https://pubsonline.informs.org/doi/10.1287/deca.2013.0271)), [Grossman-Stiglitz (1980)](https://www.aeaweb.org/aer/top20/70.3.393-408.pdf) HFT entry barrier (`Goldilocks Basin`), KKT collateral water-filling, and joint `(Bankroll, Engineering-Hours)` knapsack solver |
| `edge_finder/niche_exploits.py` | High-EV uncrowded niche engines: [Rotten Tomatoes `KXRT` Dilution & Strict/Inclusive Wedge](https://www.oddsshopper.com/articles/prediction-markets/primetime-rotten-tomatoes-odds), [Diurnal Hawkes `XTracker` & `KXTSA` Counters](https://github.com/ubean-nn/trading-on-Kalshi-w-ML/blob/main/README.md), [ASOS F-C-F De-Rounding & `DSM` Running-Max Weather](https://mesonet.agron.iastate.edu/onsite/news.phtml?id=1469), [Earnings Mention Survival & Morphology](https://github.com/DanMcInerney/kalshi-analysis), and [Nov–Jan NCAAB Portal Blend + Late-Game Prelec S-Curve Fade](https://arxiv.org/html/2607.14430v1) |
| `edge_finder/alpha_models.py` | Institutional alpha reference suite: [Logit Avellaneda-Stoikov Market Making](https://arxiv.org/html/2510.15205v2) (`DR-AS` variance + Polymarket quadratic rewards), [Polygon V2 Smart-Money & Columbia Wash Filter](https://gamblingharm.org/wp-content/uploads/2025/11/Polymarket-Wash-Trading-Study.pdf), [CME FedWatch `ZQ` / Breeden-Litzenberger Skew / Shin Devig / NegRisk Bundles](https://arxiv.org/html/2508.03474v1), and [BartTorvik + `EMOS+` + Kelly (1956) Water-Filling](https://www.princeton.edu/~wbialek/rome/refs/kelly_56.pdf) |
| `edge_finder/pair_matcher.py` | Deterministic cross-venue instrument matcher joining [Kalshi `/events` & `/markets`](https://docs.kalshi.com/api-reference/events/get-events) with [Polymarket Gamma V1/V2](https://www.totalis.trade/blogs/prediction-markets/polymarket-api) |
| `edge_finder/models.py` | Normalized L2 snapshots, deltas, trade prints, and exact Nov 2026 fee curves ([Kalshi Fee Schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf), [Polymarket Fee Schedule](https://nextpredict.io/market-news/industry/polymarket-cuts-fees-takers-makers/), [Polymarket US Fees](https://docs.polymarket.us/fees)) |
| `edge_finder/orderbook.py` | In-memory sorted `L2OrderBook` + `CrossVenueBookPair` with sequence-gap detection and multi-level VWAP walk |
| `edge_finder/bus.py` | `UnifiedEventBus` guaranteeing `Live == Replay` parity across live WebSockets and historical Parquet files |
| `edge_finder/storage.py` | Partitioned Zstd-compressed `ParquetTickRecorder` / `ParquetReplayReader` (~15–40 MB/slate) + SQLite WAL `LedgerStore` |
| `edge_finder/live_ingestor.py` | Dual `asyncio` WebSockets for [Kalshi WS v2](https://docs.kalshi.com/websockets/orderbook-updates) (`Ed25519` + `RSA-PSS`) and [Polymarket CLOB WS](https://medium.com/mountain-movers/how-to-build-and-host-a-24-7-polymarket-trading-infrastructure-e165f528a7e2) |
| `edge_finder/hist_backfill.py` | Historical L2 & trade backfiller combining [PMXT `fetchOrderBook`](https://pmxt.dev/docs/api-reference/fetch-order-book) reconstructed L2 snapshots with Polymarket `/v2/trades` and Kalshi `/markets/trades` |
| `edge_finder/strategies.py` | `StaticGapNullStrategy` (Phase 1 null-hypothesis audit) and `LeadLagImpulseStrategy` (Phase 2 stale-quote sniping) |
| `edge_finder/server.py` | Local FastAPI HTTP + WebSocket server (`ws://127.0.0.1:8000/ws`) streaming live L2 & paper trades into `ui/index.html` |
| `schema.sql` | SQLite 3 WAL schema enforcing `UNIQUE(idempotency_key)` on paper trades plus ex-ante Brier score tracking ([Gneiting & Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)) |
| `tests/` | 31 offline unit & integration tests (`test_architecture.py`, `test_pair_matcher.py`, `test_alpha_models.py`, `test_niche_exploits.py`, `test_meta_allocator.py`, `test_position_dynamics.py`) |

## Quickstart on Your Laptop

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all 31 unit & integration tests across every subsystem
python3 -m unittest discover -s tests -v

# 2. Compute optimal strategy & category allocation for your bankroll and hours
python3 run_cockpit.py allocate --bankroll 10000 --hours 400

# 3. Run Big-Mover, 60s TWAP Lock-In, Bond Recycle & Tail Convexity Lab
python3 run_cockpit.py lab

# 4. Discover & align live Kalshi + Polymarket Gamma pairs into SQLite
python3 run_cockpit.py match

# 5. Run offline Parquet benchmark (Phase 1 Null Audit vs. Phase 2 Lead-Lag)
python3 run_cockpit.py demo --serve
```
