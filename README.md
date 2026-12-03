> **Where to Start (IC Voters · $100 Canary Operators · Student Analysts)**
> - **IC Voters (5-Min Audit)**: Run `python run_cockpit.py validate` & `python run_cockpit.py security-audit`, then inspect `http://127.0.0.1:8000` (`Pod OMS & Queue` + `Compounding & 0DTE` + Sister Equities Desk `http://127.0.0.1:8001`).
> - **$100 Canary Operators**: Open `$100 Niches & FastCore` (`python run_cockpit.py kalshi-niches --bankroll-usd 100` & `altdata-niches`), enforce `C ≡ 0 (mod 4)` `$0`-maker-fee quotes, and deploy via `docs/CLOUD_DEPLOYMENT_US_EAST_1.md`.
> - **Student Analysts**: Read `docs/STUDENT_QUANT_FIELD_GUIDE.md` first for intuition & worked proofs, then `docs/QUANT_FIRM_PLAYBOOKS_AND_EXECUTION_RUNBOOK.md` and `docs/QUANT_LITERATURE_AND_STRATEGY_DATABASE.md`.

# MFAMS Edge Finder v4.5 — Native Rust `PyO3` `mfams_fastcore v0.9.0`, Fused Bitset Queue-Hazard Shield, Online Shadow Platt–PAVA + Murphy Calibration, Zero-Dict Deci-Cent L2 Books, `Pod6AltDataAndCliffMaker` (`P1-14..24`), `LIP` `1/5th` Shield & 24/7 `us-east-1` Cloud Trader

End-to-end market-microstructure research, **Rust `PyO3` `mfams_fastcore v0.9.0` (building on `v4.4` / `mfams_fastcore v0.8.0`: `O(1)` 10,000-slot `[f64; 10000]` + 157-word bitset zero-dict deci-cent order book with fused register-only `queue_ahead_contracts`, `< 75 ns` zero-dict `evaluate_queue_hazard_ev`, and `evaluate_lip_reference`; stateful `FastVpinRing` circular buffer; zero-allocation 1Hz CF Benchmarks `FastBrtiBipowerKernel` with uniform in-TWAP jump arrival moments & elapsed-window filter; Baker–McHale + discrete Kalshi `ceil` sawtooth `fast_kelly_slate_waterfill`; Centered-Prior L2 Platt + Weighted PAVA + Murphy 3-term Brier decomposition `fast_platt_pava_calibrate_and_murphy`; log-space Mills-ratio `erfcx` Inverse-Gaussian queue-depletion & VPIN sweep `fast_maker_queue_fill_hazard`; GIL-free `Xoshiro256++` bootstrap; Bregman/PAVA slate projection & Student-t copula parlay MC)**, Kalshi `tapered_deci_cent` (`0.1¢–99.9¢`) & cross-channel deduplicated OMS execution, `$100`-viable `$0`-maker-fee niche/alt-data engines & queue-hazard-shielded `Pod6AltDataAndCliffMaker` (`P1-14..P1-24`), Kalshi Rule 3.13(f) `LIP` `1/5th Target Size` queue-shielded complete-set rebate making, Port-8001 Cross-Desk Digital Jump-Tail Hedge Solver (`MV`, `Kelly`, `CVaR_99` + `/api/sister-bridge` `EVENT_CLUSTER_REPLAY_V1`), Dockerized 24/7 `us-east-1` cloud trading daemon (`mfams-shared-net` bridge + `/api/healthz` `503` zombie guard) with `1x` atomic SQLite WAL transactions & priority-partitioned Discord alerts, and **CFTC-regulated Kalshi Trade API v2** execution engine for MFAMS.

> **Plain-English Wave 5–6 Microstructure Guarantees:**
> - **Platt–PAVA Calibration & Murphy `BSS`**: Raw weather/alt-data probabilities are recalibrated online (`l2_reg = 0.05`, `65% / 35%` Platt–PAVA blend at `>= 25` settled markets, pure Platt below `25` with `min(n_pos, n_neg) >= 2` non-inversion guard) and audited per deduplicated `(strategy_id, pair_id)` market by Murphy's exact 3-term Brier partition plus continuous within-bin residual ($\text{BS} = \text{REL} - \text{RES} + \text{UNC} + \text{WBIN}$, where $\text{WBIN}$ captures continuous intra-bin forecast dispersion), inflating epistemic standard error via nonlinear sigmoid Hessian $H^{-1}$ intervals whenever forecast reliability drifts (`Brier Skill Score > 0` beats market mid).
> - **Fused Bitset `erfcx` Inverse-Gaussian Queue-Hazard Shield**: Before resting any passive `post_only` quote, `FastDeciCentBook.evaluate_queue_hazard_ev` scans the `[u64; 157]` order-book bitset in `< 75 ns` to count exact cannon-fodder contracts ahead and evaluates Cont–Kukanov depletion + VPIN toxic sweep first-passage EV via cancellation-free Cody `erfcx` — automatically stepping back `1¢` at `50%` `mod 4` clip size or pulling quotes before toxic flow sweeps the queue.

## System Architecture (Wave 1–Wave 6 v4.5 Rust FastCore & Cross-Desk Stack)

| Module | Layer & Responsibility |
| :--- | :--- |
| `rust_fastcore/` & `edge_finder/fastcore_bridge.py` | **v4.5 Native Rust `PyO3 0.22.6` Extension (`mfams_fastcore v0.9.0`) + `0.000000`-Parity Bridge**: `FastDeciCentBook` (`0.01¢..99.99¢` fixed-array + `[u64; 157]` bitset `O(1)` zero-dict BBO, `walk_vwap`, fused zero-alloc `evaluate_lip_reference`, `queue_ahead_contracts`, and `< 75 ns` zero-dict `evaluate_queue_hazard_ev`), stateful `FastVpinRing` (`O(1)` whale-sweep fast-forward), zero-alloc 1Hz `FastBrtiBipowerKernel`, `fast_kelly_slate_waterfill` (40x40 KKT Envelope-Theorem bisection + `{1, 2, 3, 4}` `ceil` fee sawtooth ascent), `fast_platt_pava_calibrate_and_murphy` (Centered-Prior L2 Platt + Weighted PAVA + Hessian epistemic SEs + exact Murphy 1973 Brier decomposition), `fast_maker_queue_fill_hazard` (Cont–Kukanov + VPIN Inverse-Gaussian hitting probability with `erfcx` Mills-ratio stability), `fast_project_coherent_slate_probs`, `fast_student_t_copula_parlay`, `fast_vpin_bvc_eval`, and `fast_cluster_bootstrap_sharpe` |
| `edge_finder/kalshi_macro_sports_niches.py` | **v3.2 Macro, Civic & Sports Niches (`P1-14..P1-17`)**: `InflationRoundingCliffEngine` (`0.05%` BLS half-up cliff), `CalendarHazardTermStructureScanner` (`By Date` monotonicity), `GolfCutLineWavePricer` (36h cut + AM/PM wind Markov), `LegislativeProceduralClockEngine` (Rule XXII `30h` clock), and `MicroBankrollFeeGuard` (`$100` `C ≡ 0 mod 4` + `LIP $1.00` cliff guard) |
| `edge_finder/kalshi_zero_fee_altdata.py` | **v3.2 Seven `$0`-Maker-Fee Alt-Data Oracles (`P1-18..P1-24`)**: `KXMORTGAGE` (Freddie Mac Wed lock close), `KXAAAGAS` (Chesnes rack asymmetry + GasBuddy `14h` lead), `KXBILLBOARD` (`84h` Luminate lag), `KXHURCAT` (NOAA `HDOB`/`SFMR` 5-kt lattice), `KXEIACRUDEW` (Tue `4:30pm` API `-62%` variance), `KXMEASLES` (state portals), and `KXSPACEXSTARSHIP` / `KXTARIFFREVENUE` (FAA TFR + `4pm` Treasury `DTS`) |
| `edge_finder/models.py` | Canonical domain events (`L2SnapshotEvent`, `L2DeltaEvent`, `TradePrintEvent`, zero-lookahead `TelemetryEvent`, `ResolutionEvent`), deci-cent `[0.1¢, 99.9¢]` `OrderIntent`, and Nov 2026 quadratic `FeeEngine` with stateful per-order `incremental_order_fill_fee_usd` |
| `edge_finder/orderbook.py` | Authoritative in-memory `L2OrderBook` backed by `FastDeciCentBook` (`O(1)` BBO/spread/mid, `99.9¢` deci-cent `walk_vwap`, bitset `queue_ahead_contracts` & `evaluate_maker_queue_hazard`) + multi-topology containers (`CrossVenueBookPair`, `SingleMarketState`, `EventSlateState`) |
| `edge_finder/bus.py` | Deterministic state-first `UnifiedEventBus` enforcing `Live == Replay` parity across paired cross-venue books, single-venue Kalshi markets, multi-strike slates, external telemetry, and resolutions |
| `edge_finder/storage.py` & `schema.sql` | Hybrid persistence: Zstd-compressed columnar `ParquetTickRecorder` / `ParquetReplayReader` + SQLite 3 WAL `LedgerStore` & double-entry `PortfolioLedger` (`orders`, `fills`, `positions`, `market_resolutions`, `equity_snapshots`, `pod_forecasts`) |
| `edge_finder/pair_matcher.py` | Deterministic cross-venue `PairMatcher` & `CanonicalTeamRegistry` aligning Kalshi V2 and Polymarket Gamma markets with rule verification & quarantine diagnostics |
| `edge_finder/market_scanner.py` | **Wave 2** — Kalshi V2 REST (`*_dollars`/`*_fp`, `mve_*`, `mutually_exclusive`) & Polymarket Gamma/CLOB (`negRisk`, `umaResolutionStatus`) auto-discovery, 4-family classifier, 5-dimension `RuleTrapAuditor` (`[0, 1]` hazard score), and bankroll-aware velocity ranker |
| `edge_finder/live_ingestor.py` | Concurrent Kalshi WS v2 + Polymarket CLOB WS (`SingleMarketState`, `EventSlateState`, `MatchedPair`) with `"ticker"` frame support, `"1.0000"` dollar-string parsing, `use_yes_price` NO-leg inversion, `ts_ms` normalization, and Ed25519/RSA signing |
| `edge_finder/live_oracles.py` | **Wave 2** — Anti-lookahead (`published_ts_ms >= observed_ts_ms`) external oracles: `MetarAsosDecoder` (`METAR`/`SPECI`/`RMK` `T`-groups/`1snTTT`/`DSM`/`NWS_5MIN`), `SyntheticBrtiAggregator` (Coinbase + Binance USDS-M Perp 1Hz synthetic `BRTI` + OBI + RBV/RJ), `TranscriptAndNcaabNormalizer`, and `LiveOraclePoller` |
| `edge_finder/hist_backfill.py` | **Step 1.4** — Keyless Kalshi 1m candlesticks (`BAR_1M_SYNTH`), Predexon tick-level L2 (`L2_TICK`), HF/Zenodo Parquet import, seeded log-normal `WireLatencyJitterModel`, coarse `1s` timestamp auditor, and official Kalshi resolution ingestion |
| `edge_finder/strategies.py` | Phase 1 `StaticGapNullStrategy` equilibrium audit & Phase 2 `LeadLagImpulseStrategy` shock capture on `UnifiedEventBus` |
| `edge_finder/maker_sim.py` | **Step 1.1** — Decoupled `BrokerPort` protocol & queue-aware `SimulatedBroker` modeling submit/cancel wire-flight exposure, `post_only` cross rejection, Cont–Kukanov (`eta = 0.5`) FIFO queue depletion, and `+10s` / `+5m` post-fill markouts |
| `edge_finder/pod_runners.py` | **Step 1.2 + v4.5** — Six stateful zero-lookahead strategy pod runners (`Pod1CounterSlateStrategy`, `Pod2NcaabPortalMakerStrategy`, `Pod3EarningsMentionStrategy`, `Pod4WeatherAsosStrategy`, `Pod5TwapAndLadderLagStrategy`, `Pod6AltDataAndCliffMaker` with online `calibrator` hook & closed-loop `erfcx` queue-hazard `1¢`/`50%` `mod 4` step-down shield) |
| `edge_finder/validator.py` | **Step 1.5** — `BacktestValidator`: expanding walk-forward splits with embargo, `5,000x` event-cluster block bootstrap (`MDD_99` & `95% CI`), `2x` wire-latency stress test, and Bailey–López de Prado Deflated Sharpe Ratio (`DSR`) |
| `edge_finder/kalshi_executor.py` | **Step 2 + v4.2** — Authenticated Kalshi Trade API v2 gateway (`DEMO` & `PROD`: `/portfolio/events/orders`, `/amend`, `/batched` `<= 20` guard, `/portfolio/order_groups`), Basic-Tier `WriteTokenBucketScheduler` (`P0` emergency reserve + `>= 0.75¢` hysteresis), `KalshiOrderManager` (cross-channel REST/`user_orders`/`fill` WS deduplication, IOC price-improvement VWAP, in-flight `amend_order` fills, `STP`, `order_group_triggered` brake & `URLError` fallback), and `PromotionStageController` |
| `edge_finder/risk_guardian.py` | **Step 3 + Wave 2 + v4.2** — Multi-layer `RiskGuardian` firewall: `2.0%` single-market cap, `6.0%` correlated-slate cap, Quarter-Kelly (`kappa = 0.25`) + `allocate_slate_kelly_waterfill`, `3.0%` daily MTM drawdown kill switch, `120s` NTM pin-risk quote pulls, `99¢` pre-settlement auto-recycle, and `VPIN` quote-pull / spread-widening guard |
| `edge_finder/liquidity_pool.py` | **Step 4** — `LiquidityPoolArchitect` 3-tranche working-capital sizing (`Active & Resting Margin`, `<2h Intraday Burst`, `Untouched MDD_99 Reserve`), `~2.16x` single-venue clearing float model, and `$100` Personal Canary + Stage 1 (`$1k`) / Stage 2 (`$10k`) / Stage 3 (`$35k`) presets |
| `edge_finder/meta_allocator.py` | Epistemic-Microstructure Meta-Allocator solving optimal `(Category, Strategy)` clip sizes under bankroll `W`, latency `l_team`, engineering hours `H_team`, Kyle slippage, and collateral lockup velocity |
| `edge_finder/alpha_models.py` | Logit Avellaneda–Stoikov (`DR-AS` variance), Polygon V2 wash-ring filter, CME FedWatch `ZQ` / Breeden–Litzenberger skew / Shin devig / NegRisk bundles, and `EMOS+` / BartTorvik / Kelly (1956) water-filling |
| `edge_finder/niche_exploits.py` | Rotten Tomatoes `KXRT` critic dilution, Diurnal Hawkes `KXTSA` / `XTracker` counters, ASOS `F-C-F` de-rounding & running-max truncation, Earnings mention silence decay + strict morphology, and Nov–Jan NCAAB portal blend + final-10m Prelec fade |
| `edge_finder/position_dynamics.py` | Layer 10 Dual-Space Binary Greeks, Glosten–Harris + Whale `SCI` Jump Classifier, `Above K` Monotonicity Scanner, 60s BRTI/TWAP Partial-Sum Lock-In, `96¢–99¢` Bond Carry Recycle, and Tail Convexity Optimizer |
| `edge_finder/parlay_pricer.py` | **Wave 1** — `ParlayCorrelationPricer`: Fréchet–Hoeffding bounds, Gaussian & Student-t (`df=5`) copulas, Moshrefi cross-game overpricing haircut, and Kalshi `CLIFF` combo maker fee rebates |
| `edge_finder/crypto_futures_equities.py` | **Layer 11 Cross-Asset Engine**: `Btc15mExactKernelPricer` (Bipower vol + Stoikov Spot/Perp Microprice + Kim–Hansen Quarter-Hour burst + 60s TWAP bridge), `FuturesOfiAndBasisEngine` (`ML-OFI` & cash-and-carry), `EquityEarningsVrpAndPeadEngine` (wing-capped Iron Butterfly & `PEAD`), `CrossAssetVelocityRanker`, and `BankrollTierComparisonEngine` |
| `edge_finder/microstructure_toxicity.py` | **Wave 2** — `VpinToxicityEngine` (BVC / direct aggressor / blended volume-bucketed `VPIN`, empirical CDF alerts, dynamic Logit spread multiplier), `MultiStrikeCompletenessScanner` (sum-to-100¢ Dutch books, monotonicity, butterfly convexity), and `SpilloverDispersionAndFomcEngine` (`rho_imp` ETF earnings dispersion & CME `ZQ` FOMC jump extractor) |
| `edge_finder/shadow_desk.py` | **Wave 3 + v4.5** — `AutonomousShadowDesk` closed-loop orchestrator (`LIVE_SHADOW` & `KALSHI_DEMO`): filters `MarketAutoDiscoveryScanner` candidates (`hazard_score <= max_hazard_score`), provisions `CrossVenueBookPair`/`EventSlateState`/`SingleMarketState` books on `UnifiedEventBus`, wires `VpinToxicityEngine`, `MultiStrikeCompletenessScanner`, `Pod1..Pod6`, online Platt–PAVA/Murphy recalibration (`calibrate_pod_forecast`), `_VpinSpreadWideningProxy`, `RiskGuardian(vpin_guard_enabled=True)`, `SimulatedBroker`/`KalshiOrderManager`, and `PortfolioLedger` into `PromotionReadinessCard` (+ opt-in `murphy_forecast_reliability` gate) |
| `edge_finder/compounding_sim.py` | **Wave 3** — `ShortHorizonCompoundingOptimizer`: Grossman–Zhou drawdown-controlled fractional Kelly (`f_eff = kappa * max(0, 1 - dd / max_dd) * f_kelly`), MacLean–Ziemba–Blazenko first-passage hit probabilities, two-pass Kyle-cap waterfall reallocation across `_TIER_STRATEGY_TEMPLATES` (`$5k` futures margin & `$25k` FINRA Rule 4210 PDT / Reg Notice `26-10` toggle), seeded MC `30d`/`90d`/`180d`/`365d` quantiles (`P5..P95`), milestone hit-day distributions (`$10k`/`$25k`/`$100k`), and head-to-head failure-mode benchmarks |
| `edge_finder/equities_spillover.py` | **Wave 3** — `EquitiesAnd0dteSpilloverEngine`: `KXINX` vs. `SPXW` 0DTE Breeden–Litzenberger digital call-spread wedge (`+(C(K - dK) - C(K + dK)) / (2 dK) * exp(rT)`) + skew-adjusted Black-76 & dealer `GEX`/`Charm` classifier, Lou–Polk–Skouras overnight-vs-intraday decomposition, Zarattini–Barbon–Aziz `MES`/`MNQ`/`MBT` 5m ORB (`RVOL`, `0.10 * ATR` stop, CME fees), and Kalshi macro-to-ETF (`TLT`, `KRE`, `IWM`, `SMH`) beta mapper |
| `edge_finder/lip_rebate_maker.py` | **v3.1 + v4.5 LIP & Rebate Maker** — `LipOptimalPlacementEngine` & `LipQueueShieldedMakerStrategy`: walks real L2 depth to Kalshi's `1/5th Target Size` Reference Price (Rule 3.13(f)) behind top-of-book cannon fodder, integrates closed-loop `enable_queue_hazard_ev_shield` (`1`-tick `prev_valid_tick` retreat + `50%` clip step-down), prices dual-bid complete sets (`BUY YES + BUY NO < 100¢`) across 4 fee/rebate regimes, and generates 60-day `MarketMakerApplicationScorecard` packets |
| `edge_finder/discord_notifier.py` | **v3.1 Priority Discord Telemetry** — `DiscordAlertNotifier`: `25 msg / 60s` rolling token bucket reserving `5` emergency `@here` slots strictly for `P0_CRITICAL` kill-switch latches (`P1_WARNING` for `VPIN` pulls, `P2_INFO` for fills & `DMM` digests), plus zero-network `dry_run` outbox capture |
| `edge_finder/cloud_daemon.py`, `Dockerfile` & `docker-compose.yml` | **v4.5 Hybrid `us-east-1` Cloud Daemon** — `CloudTraderDaemon` (`SHADOW_PAPER`, `KALSHI_DEMO`, and `KALSHI_ALLOW_LIVE_MONEY`-gated `KALSHI_LIVE_CANARY`), live `VPIN` pull/recovery unlatching, crash-safe SQLite WAL state recovery preserving double-entry parity, deferred SQLite HTTP drain, and loopback-only (`127.0.0.1:8000`) SSH Cockpit tunnel |
| `edge_finder/security_guard.py` | **v4.5 Real-Money Cybersecurity & Auth Firewall**: `Host` DNS-rebinding & `Origin`/`Sec-Fetch-Site` `CSRF`/`CSWSH` shield, constant-time `hmac.compare_digest` `X-MFAMS-Token` / `Bearer` / `MFAMS_SISTER_KALSHI_TOKEN` auth, `assert_safe_bind_host` (`0.0.0.0` unauthenticated bind lock), segment-scoped `validate_kalshi_subpath` anti-withdrawal allowlist, `TLSv1.2+` `NoRedirectHandler` + `socket.getaddrinfo` DNS-rebinding guard (`open_hardened_https`), `RSA >= 2048`-bit / `0600` `.pem` & SQLite checks, SSRF webhook guard, and secret redaction |
| `edge_finder/server.py` & `ui/index.html` | **Cockpit UI v4.5** (Cloud-Light & Slate-Dark, zero external CDN dependencies): `$100`-friendly sliders across all stages, topbar `#topbar-reserve-chip` / `#topbar-bss-chip` / 2-step `#btn-topbar-kill-arm`, Port 8001 Sister Equities Desk bridge (`/api/sister-bridge` `< 16 KiB` `EVENT_CLUSTER_REPLAY_V1`) + Cross-Desk Tail Hedge quotes, Portfolio curve, 5-level VWAP book, Multi-Pod OMS / 5-Gate Validator, Edge & Tiers + Parlay Copula Explorer, **Scanner & VPIN** tab (`/api/scanner`, `/api/toxicity`), **Compounding, 0DTE & LIP Cloud** view, **Niche Alpha + FastCore (`P1-14..24`)** stage (`#viz-niches`), Execution Desk, and `/api/security-status` + `/api/healthz` |
| `run_cockpit.py` | Unified **23-subcommand** CLI entrypoint (`allocate`, `lab`, `demo`, `match`, `backfill`, `live`, `backtest`, `validate`, `pool`, `record`, `kalshi-demo`, `quant-radar`, `scan`, `toxicity`, `shadow`, `compound`, `equities`, `lip-backtest`, `cloud-daemon`, `kalshi-niches`, `altdata-niches`, `fastcore-bench`, `security-audit`) |
| `docs/CLOUD_DEPLOYMENT_US_EAST_1.md` | **v4.5 Hybrid Cloud & DMM Runbook**: Ashburn `us-east-1` (\$0–\$10/mo) Docker deployment, `$100` personal canary `.env` override, side-by-side Port `8000 + 8001` `mfams-shared-net` dual-desk setup, Port 8000/8001 topbar safety chip telemetry, read-only `Ed25519` key mounting, Discord webhook setup, SSH Cockpit port-forwarding, and 60-day Kalshi `DMM` application workflow |
| `docs/QUANT_FIRM_PLAYBOOKS_AND_EXECUTION_RUNBOOK.md` | **Wave 2–Wave 6 Institutional Playbook**: Operational & mathematical playbook across Kalshi/Poly MM & `NegRisk`, SGP/Kalshi combos, `VPIN`/Kyle/Roll/Glosten–Milgrom/perp cascades, ETF earnings dispersion, CME `ZQ`/SOFR jumps, 0DTE dealer gamma/charm, Wave 3 Grossman–Zhou compounding / `KXINX`–`SPXW` / micro-futures ORB, and Wave 4–6 Platt–PAVA/Murphy calibration, `erfcx` Inverse-Gaussian queue-hazard shielding & cross-desk replay (`§9`) |
| `docs/QUANT_LITERATURE_AND_STRATEGY_DATABASE.md` | **Master Research Database (74 Verified Papers)**: Primary-source verified Wave 1–6 citations (`#1–#74`, adding Murphy 1973, Platt 1999 / Lin–Lin–Weng 2007, Ayer et al. 1955 PAVA, Cody 1969 `erfcx`, Engle–Granger 1987, Wald 1945 `SPRT`, and Mertens 2002), open-source Rust/Python repos, 23 CLI workflows, and bankroll-phased `$100`–`$100k` compounding roadmap |
| `docs/STUDENT_QUANT_FIELD_GUIDE.md` | **Plain-English College Quant Guide**: Intuition-first `$100`-canary-to-`$100k` walkthrough + Section `3.1b` (`Pod6AltDataAndCliffMaker` + queue-hazard shield), all 23 CLI workflows, and **15 worked numerical examples** (`VPIN`, `METAR T-group`, multi-strike completeness, Grossman–Zhou compounding, MacLean first-passage, `KXINX`–`SPXW` digital wedge, micro-futures ORB, Platt–PAVA/Murphy `BSS`, and `erfcx` Inverse-Gaussian queue fill-hazard) with `0.00 bps` code parity |

---

## Quickstart & All 23 CLI Workflows

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt

# Optional: Compile Native Rust PyO3 Extension (`mfams_fastcore`)
# cd rust_fastcore && maturin develop --release && cd ..

# 0. Pre-Flight Real-Money Cybersecurity Audit (Key perms, Anti-Withdrawal Gate, Token & TLS)
python run_cockpit.py security-audit
python run_cockpit.py security-audit --json

# 1. Run the full offline unit, microstructure & adversarial cybersecurity test suite
python -m unittest discover -s tests -v

# 1a. v4.5 Rust/Python FastCore Benchmark & $0-Maker Niche Alpha (`P1-14..24`)
python run_cockpit.py fastcore-bench --iterations 2000
python run_cockpit.py kalshi-niches --bankroll-usd 100
python run_cockpit.py altdata-niches --bankroll-usd 100

# 1b. v3.1 Kalshi LIP 1/5th Queue-Shielded Maker Backtest & 24/7 Cloud Self-Check
python run_cockpit.py lip-backtest --bankroll-usd 10000 --target-size 1000 --daily-pool-usd 180
python run_cockpit.py cloud-daemon --check
# Deploy 24/7 in Ashburn (us-east-1) via Docker Compose + Laptop SSH Tunnel:
# docker compose up -d --build
# ssh -N -L 8000:127.0.0.1:8000 ubuntu@<us-east-1-ip>

# 2. Wave 3 Closed-Loop Autonomous Shadow Desk & 7-Gate Canary Readiness
python run_cockpit.py shadow --bankroll-usd 10000
python run_cockpit.py shadow --bankroll-usd 10000 --json

# 3. Wave 3 Short-Horizon Multi-Pod Compounding & Wealth-Target Simulator
python run_cockpit.py compound --bankroll-usd 2500 --max-dd 0.20 --kappa 0.25
python run_cockpit.py compound --bankroll-usd 2500 --no-pdt --json

# 4. Wave 3 Equities, 0DTE Dealer Gamma (KXINX/SPXW), Micro-ORB & ETF Spillover
python run_cockpit.py equities --equity-usd 15000
python run_cockpit.py equities --equity-usd 15000 --json

# 5. Wave 2 Market Auto-Discovery, Settlement-Rule Hazard Audit & Velocity Ranker
python run_cockpit.py scan --bankroll-usd 2500
python run_cockpit.py scan --bankroll-usd 2500 --json
# Live REST discovery (Kalshi V2 + Polymarket Gamma):
python run_cockpit.py scan --bankroll-usd 2500 --live --limit 50

# 6. Wave 2 VPIN Flow-Toxicity, Multi-Strike Completeness & CME ZQ FOMC Jump
python run_cockpit.py toxicity --vpin-cdf 0.92 --bucket-volume 500 --zq-price 95.54
python run_cockpit.py toxicity --vpin-cdf 0.92 --bucket-volume 500 --zq-price 95.54 --json

# 7. Step 1: Run queue-aware multi-pod backtest (+ optional --serve for Cockpit UI)
python run_cockpit.py backtest --bankroll 10000 --latency-ms 50 --serve --port 8000

# 8. Step 1.5: Run 5,000x cluster bootstrap, 2x latency stress & Deflated Sharpe promotion gate
python run_cockpit.py validate --bankroll 10000 --trials 5

# 9. Step 4: Compute 3-tranche Liquidity Pool breakdown, Stage 1/2/3 presets & 2.16x float audit
python run_cockpit.py pool --bankroll 10000 --hours 400

# 10. Cross-Asset Quant Velocity Radar, Epistemic Meta-Allocator & Layer-10 Lab
python run_cockpit.py quant-radar --bankroll 10000
python run_cockpit.py allocate --bankroll 10000 --hours 400 --latency-ms 350
python run_cockpit.py lab

# 11. Classic Phase 1 Equilibrium Null vs. Phase 2 Lead-Lag Replay + Cockpit UI
python run_cockpit.py demo --serve --port 8000

# 12. Live Cross-Venue Pair Matching & Zero-Wait Historical Backfill
python run_cockpit.py match --series KXNCAAMBGAME KXNCAAMBSPREAD KXNCAAMBTOTAL --tag ncaa-basketball
python run_cockpit.py backfill --days 3
```

## FastAPI REST & WebSocket Endpoints

| Route | Purpose |
| :--- | :--- |
| `GET /` | Serves progressive-disclosure Cockpit UI (`ui/index.html`, works both live via FastAPI and offline via `file://` parity calculators) |
| `GET /api/state` | Full L2 cross-venue & single-venue state (`kalshi_ticker`, `yes_ask_usd`, `prob_change_24h`), OMS orders/fills/positions + `murphy_decomposition`, double-entry equity, risk firewall, pool, tiers, 15m BTC, parlay & `KXNFP`-inclusive cross-desk tail hedges |
| `GET /api/sister-bridge` | Compact (`< 16 KiB`) cross-desk wire snapshot for sister `MFAMS-Equities-Desk` (`Port 8001`) with live L2 asks, `prob_change_24h`, `cross_desk_hedge_quotes` & `EVENT_CLUSTER_REPLAY_V1` `event_cluster_replay` |
| `GET /api/pool?pool_usd=10000` | Dynamic 3-tranche Liquidity Pool blueprint & starting strategy recommendation |
| `GET /api/tiers?bankroll_usd=2500` | Bankroll-tier edge decomposition & optimal starting strategy comparison |
| `GET /api/scanner?bankroll_usd=2500` | Multi-venue market/combo discovery, 5-dimension rule-hazard audit & velocity rankings |
| `GET /api/toxicity?vpin_cdf=0.92&bucket_volume=500&zq_price=95.54` | VPIN flow-toxicity, EventSlateState completeness/butterfly, ETF dispersion & CME `ZQ` FOMC jump |
| `GET /api/shadow?bankroll_usd=10000` | Closed-loop `AutonomousShadowDesk` session report & 7-gate canary promotion readiness |
| `GET /api/compound?bankroll_usd=2500&max_dd=0.20&kappa=0.25&enforce_pdt=true` | Grossman–Zhou drawdown-controlled multi-pod compounding, MacLean milestones & failure-mode comparisons |
| `GET /api/equities?equity_usd=15000` | `KXINX` vs. `SPXW` 0DTE Breeden–Litzenberger wedge + `GEX`, overnight/intraday decomposition, `MES`/`MNQ`/`MBT` ORB & ETF spillover |
| `GET /api/lip-maker?bankroll_usd=10000&target_size=1000&daily_pool_usd=180&regime=KALSHI_CLIFF_COMBO_LEG` | Kalshi Rule 3.13(f) `1/5th` Reference-Price queue shield, dual-bid complete-set rebate simulation & `DMM` scorecard |
| `GET /api/cloud-status?bankroll_usd=2500&region=us-east-1` | 24/7 `CloudTraderDaemon` status, reconciliation state, SSH tunnel command & `DMM` readiness |
| `GET /api/kalshi-niches?bankroll_usd=100` | `P1-14..P1-17` CPI rounding cliff, cross-date hazard, PGA cut/wind Markov, Senate `30h` clock & `$100` Fee Guard |
| `GET /api/altdata-niches?bankroll_usd=100` | `P1-18..P1-24` `$0`-maker-fee Kalshi alt-data suite (`PMMS`, `AAA Gas`, `Billboard`, `NHC`, `EIA`, `CDC`, `SpaceX`/`DTS`) |
| `GET /api/fastcore-bench?iterations=2000` | Live micro-benchmark of `FastDeciCentBook` (+ `evaluate_lip_reference` & `< 75 ns` `evaluate_queue_hazard_ev`), `FastVpinRing`, `FastBrtiBipowerKernel`, `fast_kelly_slate_waterfill`, `fast_platt_pava_calibrate_and_murphy`, `fast_maker_queue_fill_hazard`, & `Xoshiro256++` bootstrap (`0.000000` parity check) |
| `GET /api/healthz` | Unauthenticated Docker `HEALTHCHECK` liveness probe (`200 {"ok": true, "status": "active" \| "halted_safe"}` or `503 {"ok": false, "status": "degraded_daemon_crashed"}` if the background daemon task exits/crashes) |
| `GET /api/security-status` | Live cybersecurity posture audit (`Host`/CSRF/CSWSH shield, anti-withdrawal allowlist, `0600` `.pem` check & warnings) |
| `POST /api/discord-test` | Dispatches a test Discord webhook alert embed (or captures in `dry_run` outbox; CSRF + token protected) |
| `POST /api/kill-switch` | Atomic operator emergency stop canceling all active orders & latching `RiskGuardian` (CSRF + token protected) |
| `WS /ws` | Live push stream (`50ms` coalesced, `16`-client cap, `Origin`/`Host`/token `CSWSH`-guarded) |

## Test Suites (21 Suites)

- `tests/test_v45_queue_shield_shadow_calibration.py` — **v4.5** `mfams_fastcore v0.9.0` fused bitset queue-ahead & zero-dict `evaluate_queue_hazard_ev` `0.000000`-parity (`YES` bid `s > s0`, `YES` ask `s < s0`, ex-self `own_resting_at_price`, & `L2OrderBook.evaluate_maker_queue_hazard`), closed-loop `Pod6AltDataAndCliffMaker(enable_queue_hazard_shield=True)` & `LipQueueShieldedMakerStrategy(enable_queue_hazard_ev_shield=True)` `1¢`/`1`-tick `50%` `mod 4` step-down vs. high-`VPIN` toxic-queue cancel, `AutonomousShadowDesk` online Platt–PAVA recalibration (`>= 8` resolved events -> `online_calibrations_applied > 0`, Hessian $H^{-1}$ + `REL` epistemic SE inflation) & `enforce_murphy_promotion_gate=True` (`murphy_forecast_reliability`), and full Wave 4–6 documentation/package invariant checks
- `tests/test_v44_platt_pava_murphy_hazard.py` — **v4.4** `mfams_fastcore v0.8.0` `0.000000`-parity, calibration, queue-hazard, cross-desk replay & Cockpit topbar safety suite: `fast_platt_pava_calibrate_and_murphy` (Centered-Prior L2 Platt + Lin–Lin–Weng targets + Weighted PAVA blend + `0/1` perfect-separation bounds + exact Murphy 3-term Brier identity + Hessian epistemic SE shrinkage in `fast_kelly_slate_waterfill`), `fast_maker_queue_fill_hazard` (`a_exp > 100` & `a_exp > 1,000` log-space Mills-ratio stability without `NaN` + Cont–Kukanov depletion + VPIN toxic sweep gate), `LedgerStore.compute_murphy_brier_decomposition`, `BacktestValidator.export_event_cluster_envelope` (`EVENT_CLUSTER_REPLAY_V1`), `/api/state` `murphy_decomposition` & `< 16 KiB` `/api/sister-bridge` `event_cluster_replay`, and Cockpit topbar `#topbar-reserve-chip` / `#topbar-bss-chip` / 2-step `#btn-topbar-kill-arm`
- `tests/test_v43_pod6_altdata_wire_bridge.py` — **v4.3** mathematical exactness, `NaN`-firewall, `Pod6AltDataAndCliffMaker` & cross-repo wire bridge suite: `FastBrtiBipowerKernel` uniform in-TWAP jump moments `(j_w1, j_w2)` + `use_internal_twap=True` elapsed-window filter (`0.000000` parity), `allocate_slate_kelly_waterfill` `mutually_exclusive` guard, `clamp_prob`/`inv_std_norm_cdf`/`ParlayCorrelationPricer` `NaN` firewall, Treasury `DTS` `transaction_catg` & post-PMS non-double-counting, NHC `5-kt` half-up rounding, non-crossing `1c`-spread `post_only` maker quotes across `P1-14..24`, Senate `30h` Cabinet override, `Pod6AltDataAndCliffMaker` end-to-end execution, `GET /api/state` + `GET /api/sister-bridge` (`kalshi_ticker`, `yes_ask_usd`, `prob_change_24h`, `KXNFP` hedges), immediate `POST /api/kill-switch` `P0_CRITICAL` Discord alert, and cross-port CSRF protection
- `tests/test_v42_kalshi_exec_brti_kelly.py` — **v4.2** adversarial & `0.000000`-parity suite: `KalshiOrderManager` cross-channel REST/`user_orders` vs `"fill"` WS deduplication, IOC price-improvement VWAP, in-flight `amend_order` partial fills, `order_group_triggered` brake, `amend_order` STP, `URLError`/`TimeoutError` fallback in `cancel_all`, segment-scoped `validate_kalshi_subpath` (`KXCOACH`/`KXCRYPTO` vs `/portfolio/ach`), `Btc15mExactKernelPricer` `sec_rem -> 0+` continuity / unlocked `tot_n = 60` TWAP variance / `NO`-maker symmetry, `FastBrtiBipowerKernel` 1Hz `BRTI` ring & FFI hardening, and `fast_kelly_slate_waterfill` + `RiskGuardian.allocate_slate_kelly_waterfill` (`$100`-bankroll `ceil` sawtooth & KKT caps)
- `tests/test_v41_fastcore_appsec_ops.py` — **v4.1** adversarial & parity tests: Rust/Python FFI input hardening (`NaN`/`Inf`/negative/bounds across `fast_vpin_bvc_eval`, `fast_student_t_copula_parlay`, `fast_project_coherent_slate_probs`, `benchmark_fastcore`), `ParquetTickRecorder`/`ParquetReplayReader` symlink escape rejection, malformed WS `seq`/`clock` quarantine handling, hardened `LiveOraclePoller` ad-hoc HTTPS/SSRF/stream limits, `LedgerStore` `limit` bounds, Docker `mfams-shared-net` host allowlist & `/api/healthz` `503` zombie daemon guard, fused `evaluate_lip_reference` `0.000000` parity (including `279`-tick tapered books), `FastVpinRing` `> 2,500`-bucket circular wrap-around `0.000000` parity, and `CrossVenueBookPair.evaluate_arb` `O(1)` fast-exit parity
- `tests/test_v4_overnight_microstructure.py` — **v4.0** adversarial tests: `monotonic_epoch_ns()` live WS/oracle clock-domain unity, `RiskGuardian` auto-recovery on authoritative `L2_TICK` snapshots & quiet-book pin/stale guards, `ParquetTickRecorder` `part-XXXXXXXX` atomic writes/quota/fault-isolation & k-way replay merge, `LedgerStore.transaction()` & `PortfolioLedger.record_fill` RAM rollback, `LipOptimalPlacementEngine` directional `tapered_deci_cent` ticks, `500ms`/`2s` shield hazard latch & inventory-unwind unclamping, `100ms` Trade/Delta commutative queue depletion, `true_slate_risk_usd` + `discrete_slate_kelly_contracts`, `CrossDeskTailHedgeSolver` (`MV`, `Kelly`, `CVaR_99`), `mfams_fastcore v0.5.0` Bregman/PAVA/Student-t copula `0.000000` parity, and zero-dict `L2OrderBook`
- `tests/test_cybersecurity_hardening.py` — **v3.3** adversarial AppSec tests: DNS rebinding (`Host`), `CSRF` & `CSWSH` (`Origin`/`Sec-Fetch-Site`), constant-time `MFAMS_COCKPIT_API_TOKEN` auth, `0.0.0.0` bind refusal, Kalshi anti-withdrawal/path-traversal firewall, `<2048`-bit RSA & symlink `.pem` rejection, Discord SSRF block, `redact_secrets`, and Rust `FastDeciCentBook` `NaN`/`Inf`/`i64::MAX` guards
- `tests/test_fastcore_decicent_resilience.py` — **v3.2** adversarial & parity tests for `FastDeciCentBook` (`0.1¢..99.9¢`), `Xoshiro256++`, deci-cent `yes_price_dollars` & `amend_order`, stateful Fee Accumulator, per-market seq quarantine/resync, crash-before-snapshot SQLite recovery, and Treasury `DTS` / NOAA `NHC` live pollers
- `tests/test_kalshi_niches_and_altdata.py` — **v3.2** unit tests for `kalshi_macro_sports_niches.py` (`P1-14..17`) and `kalshi_zero_fee_altdata.py` (`P1-18..24`)
- `tests/test_lip_cloud_discord.py` — **v3.1** unit & integration tests for `LipOptimalPlacementEngine`, `LipQueueShieldedMakerStrategy`, `DiscordAlertNotifier` priority token bucket, and `CloudTraderDaemon` SQLite WAL crash recovery
- `tests/test_shadow_compounding_equities.py` — Unit tests for `AutonomousShadowDesk`, `ShortHorizonCompoundingOptimizer`, and `EquitiesAnd0dteSpilloverEngine`
- `tests/test_ui_server.py` — FastAPI REST/WebSocket endpoint tests, query sanitization, CLI subcommands, package exports (`edge_finder.__all__`), and UI DOM/JS parity checks
- `tests/test_wave3_e2e.py` — End-to-end integration tests across Wave 3 engines, server routes, CLI workflows, and UI parity
- `tests/test_scanner_oracles_toxicity.py` — Wave 2 market scanner (`RuleTrapAuditor`), live oracles (`METAR`, `BRTI`, transcripts/NCAAB), `VPIN` flow toxicity, completeness/butterfly, dispersion/`ZQ`, and `RiskGuardian` tests
- `tests/test_parlay_and_tiers.py` — Polymarket/Kalshi fee formulas, `ParlayCorrelationPricer` Gaussian/Student-t copula & Moshrefi haircut, and `BankrollTierComparisonEngine` tests
- `tests/test_pair_matcher.py` — Cross-venue `PairMatcher` polarity, homograph collision, Eastern tip-off date alignment, hook rejection, and Protocol V2 `positionIds` tests
- `tests/test_crypto_futures_equities.py` — Layer 11 15m BTC kernel, futures OFI/basis, earnings VRP/PEAD, and cross-asset ranker tests
- `tests/test_position_dynamics.py` — Layer 10 Dual-Space Binary Greeks, Big-Mover Jump Classifier, TWAP Lock-In, Bond Carry & Tail Convexity tests
- `tests/test_meta_allocator.py` — Epistemic-Microstructure Meta-Allocator KKT dual, dead-zone & Kyle saturation tests
- `tests/test_alpha_models.py` — Layer 1–4 Logit Avellaneda–Stoikov, Poly liquidity rewards, Columbia wash filter, `ZQ` FedWatch, Breeden–Litzenberger skew, and Kelly (1956) tests
- `tests/test_niche_exploits.py` — Layer 5 Rotten Tomatoes half-up wedge, Hawkes dead-`NO` harvester, `ASOS` F–C–F truncation, and earnings mention silence decay tests

## Live Streaming, Recording & Kalshi Demo -> Canary Promotion Runbook

```bash
# Concurrent live Kalshi WS v2 + Polymarket CLOB WS + local Cockpit UI server
export KALSHI_API_KEY_ID="your-prod-read-key-id"
export KALSHI_PRIVATE_KEY_PATH="./keys/kalshi_read_ed25519.pem"
python run_cockpit.py live --port 8000

# Headless overnight L2 + trade Zstd Parquet recorder (zero UI overhead)
python run_cockpit.py record --duration-sec 28800

# Stage 3 Gate: Verify Kalshi Sandbox (`demo.kalshi.co`), bind 15s server-side order_group & reconcile
export KALSHI_DEMO_KEY_ID="your-demo-key-id"
export KALSHI_DEMO_PRIVATE_KEY_PATH="./keys/kalshi_demo_ed25519.pem"
python run_cockpit.py kalshi-demo --contracts-limit-15s 150
```
