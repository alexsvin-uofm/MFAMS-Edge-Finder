# MFAMS Master Backlog — To Be Implemented (`TO_BE_IMPLEMENTED.md`)

Living reference checklist compiled from our full 58-turn chat history across **Project 1 (`MFAMS-Edge-Finder` · Port `8000`)**, **Project 2 (`MFAMS-Equities-Desk` · Port `8001`)**, and the **Fast-Track $1,500 -> ~$100,000 Playbook (`edge_finder/fast_track_wealth.py`)**.

> **Current GitHub vs. Local Status (`2026-12-04`)**
> - **All 24+ Kalshi Strategy & Pricing Engines (`Pod1..Pod6`, `P1-01..P1-24`, `LIP` Shield, `VPIN`, `FastCore` Rust, `Fast-Track` Simulator)**: **100% in GitHub** (`https://github.com/alexsvin-uofm/MFAMS-Edge-Finder`, branch `main`). *However*, only **4** external oracles currently poll live over HTTP/WS in `edge_finder/live_oracles.py` (`AviationWeather METAR`, `Coinbase + Binance 1Hz BRTI`, `Treasury DTS Customs`, and `NHC CurrentStorms.json`) — the remaining upstream scrapers below are still to be wired.
> - **All 20 Stock / ETF / Options / Micro-Futures Sleeves (`P2-01..P2-20` in `MFAMS-Equities-Desk`)**: **Implemented locally on laptop, NOT in GitHub yet** (no `.git` initialized in `MFAMS-Equities-Desk`, and live broker execution is currently wired only to **Alpaca `1x` Stocks/ETFs**, not CME/IBKR futures or options).

---

## 1. Priority Execution Tools for the `$1,500 -> ~$100,000` Fast-Track Plan
*(Simulated in `edge_finder/fast_track_wealth.py`; live scanners and execution routers not yet built — Turns 51, 52, 54)*

- [x] **`FT-01` Michigan MGCB 12-Book Promo Hedge & Live `+EV` Steam Scanner + IRS Session Logger** *(wired in `edge_finder/mgcb_ev_session_scanner.py`, `GET /api/mgcb-scanner`, and `run_cockpit.py mgcb-scan`; live polling activates automatically when `ODDS_API_KEY` is provided)*
  - Pull live Michigan sportsbook lines (`DraftKings`, `FanDuel`, `bet365`, `Fanatics`, `Four Winds`, `Caesars`, `BetMGM`, `theScore Bet`, `Hard Rock`, `BetRivers`, `FireKeepers`, `Eagle`) via `the-odds-api.com` alongside de-vigged **Pinnacle + read-only Kalshi/Polymarket L2** fair probabilities (`0` sports orders placed on Kalshi/Poly inside MI).
  - Output exact **MGCB cross-book welcome bonus hedges** (`>72%` locked cash conversion for Stage 0) and **`$10`/`$25`-rounded single-sided `+EV` wagers** passing the 2026 `OBBBA §70114` (`90%` loss-cap) after-tax filter (`e >= +4.8%`).
  - Persist per-operator login/logout timestamps + start/end wallet balances (`Michigan RAB 2022-22` session accounting) and `32%` quarterly tax escrow (`1040-ES` + `MI-1040ES`) into SQLite.
- [x] **`FT-02` Local-PC `MNQ`/`MES` `15m ORB` Bot + `TopstepX (ProjectX)` / `CrossTrade` 8-Account EOD Copy-Router** *(wired in `edge_finder/prop_orb_copy_router.py`, `GET /api/prop-orb`, and `run_cockpit.py prop-orb`)*
  - Local desktop execution runner (complying with Topstep's Personal Device Rule — `0` VPS/VPN) mirroring `15m ORB` signals across up to `5x Topstep + 3x MyFundedFutures` End-of-Day (`EOD`) `$100k` evaluations.
  - Enforce **atomic server-side OCO stop-losses**, `±5 min` `CPI`/`FOMC`/`NFP` flat blackouts, `>= 5s` minimum hold, `50%` consistency cap, two-regime HJB volatility step-down (`$340/day` Combine -> `$210/day` XFA), and the `+$4,500-$5,000` Payout #1 gate (protecting a `$2,500+` buffer above the `$0` MLL lock).
- [x] **`FT-03` Sub-Second Non-Sports Primary-Source Catalyst Pollers -> Kalshi `IOC <= 60c` Sniper** *(keyless SEC EDGAR `8-K`/`EFFECT`, SCOTUS syllabus, EIA surprise parsers & `IOC <= 60c` + `15-30s` `90c+` resale ladder wired in `edge_finder/catalyst_sniper.py`, `GET /api/catalyst-sniper`, and `run_cockpit.py catalyst-sniper`; Twilio SIP + Deepgram Nova-3 + `>= 1.2s` / `>= 0.82` cosine executive voiceprint gate wired in `edge_finder/earnings_audio_voiceprint.py`, activating when `TWILIO_ACCOUNT_SID`/`DEEPGRAM_API_KEY` are supplied)*
  - Wire live `SEC EDGAR PDS / WebSocket` (`Item 1.01` M&A, `Item 5.02` CEO, `EFFECT` notices; filter out procedural `S-1/A`), `10:00 AM ET` `SCOTUS` slip-opinion syllabus poller, and `10:30 AM ET` `EIA` release poller directly into `KalshiOrderManager` (`IOC <= 60c` hard cap + `15-30s` resale into `90c+` bids).
  - Build `Twilio PSTN SIP` -> `Deepgram Nova-3` streaming ASR + **`>= 1.2s` `pyannote`/`WeSpeaker` executive voiceprint match (`>= 0.82` cosine similarity)** so analyst Q&A mentions never trigger false CEO-mention buys.

---

## 2. Missing Live Upstream Data Feeds for Existing Kalshi Pods (`Port 8000`)
*(Pricing math & `TelemetryEvent` normalizers are already in `edge_finder/niche_exploits.py`, `edge_finder/kalshi_macro_sports_niches.py`, and `edge_finder/kalshi_zero_fee_altdata.py`, but `edge_finder/live_oracles.py` needs live HTTP/WS fetchers for these sources — Turns 5, 9, 27-30)*

- [x] **`OR-01` `Pod1` Live Counter & Critic Pollers (`KXTSA`, `XTracker`, `KXRT`)**: Async HTTP scrapers & normalizers wired in `edge_finder/live_oracles.py` for `tsa.gov` daily checkpoint passenger tables (`parse_tsa_passenger_html`), `rottentomatoes.com` critic review counts / Tomatometer scores (`parse_rotten_tomatoes_html`), and mock-verified `xtracker.polymarket.com` post counts (`parse_xtracker_payload`).
- [x] **`OR-02` `Pod2` Live NCAAB Ratings & Clock Feed (`KXNCAAMB*`)**: Keyless `BartTorvik` efficiency parser & poller (`edge_finder/live_oracles.py`) plus keyless `ESPN`/`NCAA` live scoreboard & game-clock poller (`edge_finder/ncaab_and_transcript_feeds.py`, `GET /api/ncaab-transcripts`, `run_cockpit.py ncaab-transcripts`; read-only oracle inside MI; paid `EvanMiya` remains optional).
- [x] **`OR-03` `Pod3` Live Earnings Call Audio/Transcript Stream + Base-Rate DB (`KXEARN-*`)**: 12-quarter SQLite `EarningsBaseRateStore` + streaming `EarningsTranscriptChunker` (separating `EXEC_PREPARED`/`EXEC_QA` from `ANALYST_QA`) wired in `edge_finder/ncaab_and_transcript_feeds.py`, `GET /api/ncaab-transcripts`, and `run_cockpit.py ncaab-transcripts`.
- [x] **`OR-04` `Pod6` (`P1-16..P1-24`) Remaining `$0`-Maker-Fee Alt-Data Pollers** *(keyless public parsers + SSRF/TLS `LiveOraclePoller` methods wired in `edge_finder/live_oracles.py`; paid CME RBOB / OBMMI terminals fall back to keyless feeds)*:
  - `P1-16` (`KXPGA*`): Live PGA Tour 36-hole cut-line & AM/PM tee-time wind-wave poller.
  - `P1-18` (`KXMORTGAGE`): Wednesday-close `Optimal Blue OBMMIC30YF` / `Mortgage News Daily` rate-lock poller.
  - `P1-19` (`KXAAAGAS`): Live `GasBuddy` intraday national pump average + CME `RBOB` wholesale rack poller.
  - `P1-20` (`KXBILLBOARD`): Daily `charts.spotify.com` + `kworb.net` radio Fri-Thu Luminate tracking aggregator.
  - `P1-21` (`KXHURCAT` upgrade): Raw NOAA aircraft `URNT12` / `HDOB` / `SFMR` vortex packet parser (`nhc.noaa.gov/recon.php`, gated `Aug 1 - Oct 31`) ahead of `CurrentStorms.json`.
  - `P1-22` (`KXEIACRUDEW`): Tuesday `4:30 PM ET` API crude bulletin ingestion + `api.eia.gov` v2 poller.
  - `P1-23` (`KXMEASLES`): State health portal (`TX DSHS`, `NM DOH`) + `WastewaterSCAN` lower-bound poller.
  - `P1-24` (`KXSPACEXSTARSHIP`): Live `tfr.faa.gov` `91.143` Space Operations TFR + Cameron County Hwy 4 road-closure poller.
- [x] **`OR-05` Live `Cboe SPXW` 0DTE Chain & CME `ZQ` Fed Funds Feed**: Pure parsers, Breeden-Litzenberger digital extractor, CME `ZQ` FOMC jump bridge, and SSRF/TLS-hardened pollers wired in `edge_finder/cboe_cme_feeds.py`, `GET /api/cboe-cme`, and `run_cockpit.py cboe-cme` feeding `equities_spillover.py` (`KXINX`) and `microstructure_toxicity.py` (`KXFED`).

---

## 3. Teammate Collaboration, Git & Repo Hygiene
*(Discussed in Turns 27, 43, 53, 55 — Note CI-pinned invariant: NEVER modify `edge_finder/__init__.py` `len(__all__) == 227` or `ui/index.html` line `874`)*

- [x] **`DX-01` Drop-In `strategies_custom/` Auto-Loader + `docs/TEAMMATE_ONBOARDING.md` (`Turn 55`)**: Standalone `strategies_custom/*.py` pod discovery & circuit-breaker adapter (`edge_finder/custom_pod_loader.py` + `strategies_custom/_template_custom_pod.py`) wired into `run_cockpit.py`, `edge_finder/shadow_desk.py`, and `edge_finder/cloud_daemon.py` without modifying `edge_finder/__init__.py` (`227` exports).
- [ ] **`DX-02` Initialize Git & Push Sister Repo `MFAMS-Equities-Desk` (`Port 8001`, `Turns 27, 53`)**: Run `git init`, add GitHub Actions CI, and push `MFAMS-Equities-Desk` to a private GitHub repo (`https://github.com/alexsvin-uofm/MFAMS-Equities-Desk`) + create a matching Desktop `.lnk` shortcut for Port `8001`.
- [x] **`DX-03` Commit Strategy Blueprints into `docs/` (`Turn 53`)**: Copied `docs/fast_wealth_optimal_strategy_blueprint.md` and `docs/mfams_dual_desk_strategy_catalog.md` into `docs/` so teammates cloning from GitHub have all playbooks in-repo.

---

## 4. Brainstormed Alpha, ML & "Undiscovered Telemetry" Strategies (`Not Yet Coded`)
*(High-conviction ideas we analyzed and validated in chat, awaiting implementation — Turns 11, 15, 16, 17, 18)*

### 4A. Prediction Markets & Crypto Microstructure
- [x] **`AL-01` Polymarket On-Chain Polygon "Fresh-Wallet / Insider Sweep" Radar -> Kalshi Cross-Fire (`Turns 15, 16`)**: Wired in `edge_finder/polymarket_whale_crossfire.py`, `GET /api/whale-crossfire`, and `run_cockpit.py whale-crossfire` (decoding Polygon RPC USDC funding + Polymarket Data API sweeps `< 48h` / `>= $10k`, joining via `PairMatcher` with MI sports injunction guard).
- [x] **`AL-02` Crypto Liquidation Cascade Telemetry (`Binance @forceOrder` + `Hyperliquid` Liquidation Pockets, `Turn 18`)**: Wired in `edge_finder/causal_telemetry_and_cascades.py` (`CryptoLiquidationCascadeEngine`), `GET /api/telemetry-radar`, and `run_cockpit.py telemetry-radar` to ride forced `KXBTC15M` short-squeeze cascades and emit pre-emptive `PULL_QUOTES` / spread-widen directives before liquidation sweeps.
- [x] **`AL-03` Station-Level Airport Weather `EMOS / Quantile LightGBM` Pipeline (`Model 1, Turn 11`)**: `AirportWeatherEmosModel` + `IEM` 5-min `METAR` CSV parser wired in `edge_finder/ml_alpha_models.py` (`KMDW`, `KNYC`, `KMIA`, `KAUS`, `KLAX`), `GET /api/ml-alpha`, and `run_cockpit.py ml-alpha`.
- [x] **`AL-04` CEO Habit Priors + Same-Week Sector Analyst Contagion NLP (`Model 2, Turn 11`)**: `CeoHabitAndContagionModel` (Beta-Binomial habit persistence + log-odds sector Q&A contagion) wired in `edge_finder/ml_alpha_models.py`, `GET /api/ml-alpha`, and `run_cockpit.py ml-alpha`.
- [x] **`AL-05` Political Poll-Aggregator Formula Aging & Rotten Tomatoes Critic `IRT` (`Model 3, Turn 11`)**: `PollAgingAndCriticIrtModel` (RCP/Silver/538 drop-off window engine + logistic Rasch Critic IRT Newton solver) wired in `edge_finder/ml_alpha_models.py`, `GET /api/ml-alpha`, and `run_cockpit.py ml-alpha`.
- [x] **`AL-06` Election-Night County-Residual Spatial Gaussian Process & Mid-Major `NCAAB` `hoopR` Player `RAPM` (`Model 4, Turn 11`)**: `SpatialCountyGpAndNcaabRapm` (RBF Spatial GP Cholesky solver + weighted Ridge RAPM) wired in `edge_finder/ml_alpha_models.py`, `GET /api/ml-alpha`, and `run_cockpit.py ml-alpha`.
- [x] **`AL-07` Four "Weird Causal Telemetry" Undiscovered Niches (`Turn 17`)**: All 4 keyless parsers & SSRF/TLS-safe async pollers wired in `edge_finder/causal_telemetry_and_cascades.py`, `GET /api/telemetry-radar`, and `run_cockpit.py telemetry-radar`:
  1. **`FAA ATCSCC` Hub Ground-Stop XMLs -> `KXTSA` Passenger Drop** (`18h` lead ahead of next-morning `9:00 AM` TSA print).
  2. **NOAA `GOES-East` 5-Min Satellite Cloud-Shadow Pixels over Airport Runway GPS -> `KXHIGH*` Early Peak Detector** (`25m` lead before tarmac thermometer stalls).
  3. **SSL Certificate Transparency Logs (`crt.sh`) & Package Registries -> Tech/AI Launch Contracts** (spotting new `*.openai.com` / `*.apple.com` certs before product press releases).
  4. **CFTC Self-Certification Filing Watcher (`cftc.gov`)** for Day-1 alerts when Kalshi files brand-new contract categories.
- [x] **`AL-08` Live `UnifiedEventBus` Pod Wrappers for `S-NEW-1..S-NEW-6` (`docs/KALSHI_STRATEGY_AND_MATH_BLUEPRINT.md`)**:
  - Pricing, quadrature, Surplus Quarter-Kelly sizing, FastAPI `/api/kalshi-alpha-parlays`, CLI `kalshi-parlays`, and the Cockpit **New Alpha & Parlays** WebApp tab are **implemented** in `edge_finder/kalshi_new_alpha_parlays.py`.
  - Live/replay `UnifiedEventBus` pods (`SNew1CollateralReturnPod`, `SNew2SubpennyTailPod`, `SNew3NonSportsMveRfqPod` with `3s` RFQ confirm gate & MI sports geofence, and cross-event `SNew6RangeParityPod`) + live scanners (`price_ranges` `0.1c`, `/events/multivariate`, cross-event Range parity) are wired in `edge_finder/al08_pods.py`, `edge_finder/market_scanner.py`, `edge_finder/shadow_desk.py`, `edge_finder/server.py`, and `#parlaylab-stage` (`AL08_LIVE`).

### 4B. Equities, Options, Futures & Multi-Agent Research (`Port 8001` & Stage 3)
- [x] **`EQ-01` Interactive Brokers (`IBKR`) Live Connector for CME Micro-Futures & `§1256` Options (`Turns 25, 27, 41, 51, 52`)**: Wired in `MFAMS-Equities-Desk/equities_desk/ibkr_futures_and_1256_options.py` (`IbkrClientPortalAdapter`, loopback/anti-withdrawal guard, CME `MES`/`MNQ`/`MBT` OCO brackets, `SPY` Earnings Iron Butterflies, and `XSP`/`SPX`/`NDX` `§1256` `35Δ/15Δ` Verticals).
- [x] **`EQ-02` Production Stocks-In-Play `5m ORB` Scanner (`0.22 * ATR` Stop-Limit Upgrade, `Turns 51, 52`)**: Wired in `MFAMS-Equities-Desk/equities_desk/wave2_catalyst_and_microstructure.py` (`ProductionStocksInPlayOrbScanner`) with pre-market catalyst filter, `0.22 * ATR` stops, Stop-Limit bands, `NBBO <= 0.12 * stop_dist`, and `SEC Rule 201 SSR` passive-peg routing.
- [x] **`EQ-03` `3:45 PM ET` Single-Stock `2x`/`-2x` Leveraged-ETF Forced Rebalance Squeeze Engine (`Turn 18`)**: Wired in `MFAMS-Equities-Desk/equities_desk/wave2_catalyst_and_microstructure.py` (`LeveragedEtfRebalanceSqueezeEngine`: `Flow = AUM * L * (L - 1) * r_day` on `NVDL`, `MSTU`/`MSTX`, `CONL`, `TSLL`, `SOXL`/`SOXS`).
- [x] **`EQ-04` US `SEC EDGAR` Toxic-Dilution (`S-3`/`424B5`/Warrant Wall) & "4-Lock" Squeeze Screener (`Turns 12, 14, 15, 18`)**: Wired in `MFAMS-Equities-Desk/equities_desk/wave2_catalyst_and_microstructure.py` (`SecEdgarDilutionAndFourLockScreener`, hard-blacklisting `F-1` Cayman/HK float-locks and routing 4-Lock US squeezes strictly to Call Debit Spreads).
- [x] **`EQ-05` Multi-Agent Fundamental Catalyst Swarm ("Scout + Thesis + Red-Team Bear + Options Structurer", `Turns 15, 16`)**: Wired in `MFAMS-Equities-Desk/equities_desk/fundamental_catalyst_swarm.py` (`FundamentalCatalystSwarmPipeline`: `10-K` `NVDA`/`TSMC` supplier-footnote scout, Bear kill-flags, and `< 3%` spread-gated `45-90 DTE` vertical vs. shares structurer).
- [x] **`EQ-06` Live `3:50 PM ET` NYSE/Nasdaq `MOC` Imbalance Feed & Late-Dec Small-Cap Tax-Loss Rebound Overlay (`Turn 15`)**: Wired in `MFAMS-Equities-Desk/equities_desk/wave2_catalyst_and_microstructure.py` (`MocImbalanceAndTaxLossOverlay`).

---

## 5. Infrastructure, Validation & Real-Money Rollout Checklist
*(Operational steps still pending on your machine / cloud / broker accounts — Turns 1, 9, 20, 21, 30, 41-44, 52-57)*

- [ ] **`OP-01` Compile Native Rust `PyO3` Extensions Locally (`mfams_fastcore` & `equities_fastcore`)**: Run `maturin develop --release` in both repos so local backtests use compiled `.pyd` wheels (`rust_pyo3_native`) instead of Python parity fallback.
- [ ] **`OP-02` Provision 24/7 `us-east-1` Virginia Cloud Host (`$0/mo` `Azure for Students` or `$5/mo` `Lightsail`) + `Tailscale` (`Turns 20, 21, 24, 57`)**: Deploy `docker-compose.yml` so WebSocket L2 recording and `SHADOW_PAPER` quoting run continuously while your laptop is closed, with private Tailscale / SSH loopback access (`127.0.0.1:8000` & `8001`).
- [ ] **`OP-03` Record `7-14+` Days of Real `L2_TICK` Parquet Data & Calibrate `SimulatedBroker` Queue Decay (`eta`) (`Turns 1, 2, 9, 47`)**: Populate `data/ticks/` with live-recorded Kalshi + Polymarket L2 + `METAR`/`BRTI` tapes, tune `eta = 0.50` against real `demo.kalshi.co` fill rates, and pass `python run_cockpit.py validate` (`>= 150` real settled event clusters, `BSS > 0`, positive `+10s`/`+5m` markouts).
- [ ] **`OP-04` Configure `.env` Keys, Discord Webhook & Complete 3-Stage Canary -> MFAMS `$25k` Pitch -> 60-Day Kalshi `DMM` Application (`Turns 1, 19, 20, 41, 55`)**:
  1. Add trade-only `KALSHI_DEMO_KEY_ID`, `KALSHI_API_KEY_ID`, `APCA_API_KEY_ID`, `DISCORD_WEBHOOK_URL`, and `>= 24`-char `MFAMS_COCKPIT_API_TOKEN`; verify `security-audit` passes.
  2. Run `SHADOW_PAPER` (7d) -> `KALSHI_DEMO` (14d) -> **`$100-$1,500` Personal Live Canary** (`30+` real trades until `python run_equities.py graduation-check` certifies `SPRT_ACCEPT_H1`).
  3. Confirm MFAMS `501(c)(3)` / LLC entity sub-account structure, present `MFAMS_25K_IC_INVESTMENT_MEMORANDUM.md`, and submit the 60-day `MarketMakerApplicationScorecard` to Kalshi's Liquidity Desk for formal **Designated Market Maker (`DMM`)** `100%` fee waivers.
- [ ] **`OP-05` Banking Airgap, `IRC §475(f)` Calendar & Clean-Room Recruiting Hygiene (`Turns 51, 52, 54`)**:
  - Open secondary checking account + Tax Escrow bucket before MGCB sportsbook ACH activity.
  - Calendar **April 15, 2027 `IRC §475(f)` Mark-to-Market election** review with a CPA once crossing `$22,500` Stage 3 equities, and observe Dec 15 - Jan 16 31-day loss-ticker cooldown before then.
  - Keep a 100% clean-room GitHub profile for **IMC Prosperity (April 2027)** / Citadel Datathons / prop interviews (never upload MFAMS bot code to WorldQuant BRAIN, and freeze personal bots during any `FINRA Rule 3210` broker-dealer summer internship).

---

## 6. Permanently Rejected Ideas (Do NOT Implement)
- **Chinese / Cayman `F-1` Low-Float Pump-and-Dumps (Long or Short)**: Locked nominee floats (`LULD` halt squeezes), `300%-800%` borrow fees, zero put options, stop-loss gapping across `T12`/`LULD` halts, and SEC `CAT` / broker AML account-freeze risk.
- **Two-Sided `1%-2%` Sportsbook Cash Arbitrage**: `136.1%`-`720%` effective tax rate (`-$3,610` to `-$62,038` net after-tax loss on `+$10k` pre-tax) under the Jan 1, 2026 `OBBBA §70114` `90%` gambling-loss cap + Michigan `PA 168`.
- **Placing Sports Orders on Kalshi, Polymarket US, or Offshore Polymarket Inside Michigan**: Enjoined under *KalshiEX LLC v. Schuler* (6th Cir., Sept 25, 2026); use strictly as read-only L2 probability feeds inside MI.
- **Polymarket 5-Minute BTC Binaries, `2-5s` Lagged Whale Market-Order Copy-Bots, `98c` Subjective `UMA` Bonds (`f* = -25%`), Naked `0DTE` Options, `Pump.fun` Memecoin Sniping (`96%` MEV / `98.6%` rug), Intraday Unrealized Trailing Prop Combines (`Apex`), and Online RNG/CSM Blackjack.**
