# MFAMS Project Handoff (`HANDOFF.md`)

 Drop-in context file for starting a **new Antigravity chat** inside `C:\Users\alexa\MFAMS-Edge-Finder` with zero lost context. Read this file + `TO_BE_IMPLEMENTED.md` first before making edits.

---

## 1. Operator, Club & Goal Context
- **Operator**: `alexsvin-uofm` (University of Michigan, **MFAMS** student quant club; located in **Michigan**; age `< 24`, filing **independently & self-supported** — exempt from `IRC §1(g)` Kiddie Tax provided earned income + `1099-NEC` > `50%` of support).
- **Dual Capital Tracks**:
  1. **MFAMS Club Track (`$100 Canary -> $25,000 501(c)(3) Mandate`)**: Institutional-grade market-making & alt-data pods on **Kalshi** (`Port 8000`) paired `35% / 65%` with commission-free ETF/pairs sleeves on **Alpaca** (`Port 8001`), governed by a hard `$23,125` (`92.5%`) principal floor.
  2. **Personal Fast-Track (`$1,500 -> ~$70k P50 / $96k P75` in 12 Months)**: Stage 0-1 Michigan 12-book MGCB promo conversion + single-sided `+4.8% EV` steam (using Kalshi/Polymarket/Pinnacle **read-only**) -> Stage 2 `8x $100k` `EOD` sim-prop evaluations (`Topstep` / `MFFU`) + CFTC non-sports primary catalyst sniping -> Stage 3 `$22,500+` crossover into `IRC §1256` `60/40` CME `MNQ`/`MES` futures, cash-settled `XSP`/`SPX` verticals, and `0.22*ATR` `5m ORB` (`edge_finder/fast_track_wealth.py`).
- **Teammate Context**: Teammates (Sofi & Kyle Kaplan — see `c:\Users\alexa\Downloads\MFAMS_Research_6.md`) analyzed `5,451` 2025-2026 NCAA basketball games (`~3.0 GB` of Kalshi/PM trades + ESPN play-by-play) and confirmed naive 2-leg CBB taker arb drops from `$97,863` (phantom stale 1m chart prices) to `$543.07` (`0.62%` ROI, negative past `0.62c` slippage) when trade-backed (`Model B`), and showed Polymarket moves toward Kalshi `3.5x` more often than vice versa (`7.17%` vs `2.07%` at 1m).
- **Communication Style**: Keep explanations concise, direct, grounded in verified facts, and plain-English enough for all undergraduate teammates to follow immediately.

---

## 2. Two-Repository & Artifact Map

| Asset | Path / Location | Current State (`2026-12-07`) |
| :--- | :--- | :--- |
| **Project 1: Prediction Markets** (`Port 8000`, `v4.5` + Fast-Track + Waves 1–5) | `C:\Users\alexa\MFAMS-Edge-Finder` | **100% synced on GitHub** (`https://github.com/alexsvin-uofm/MFAMS-Edge-Finder.git`, `main`, CI & hostile-critic hardened). All `FT-01..03`, `OR-01..05`, `DX-01`, `DX-03`, and `AL-01..08` engines, API routes, CLI subcommands, and offline test suites are implemented & verified. Virtualenv: `.\.venv\Scripts\python.exe`. Desktop shortcut: `C:\Users\alexa\OneDrive\Desktop\MFAMS Edge Finder (Prediction Markets).lnk` -> `C:\Users\alexa\.gemini\antigravity\scratch\mfams-launchers\launch_prediction_markets.ps1`. |
| **Project 2: Stocks, ETFs, Options & Futures** (`Port 8001`, `v3.5` + `EQ-01..06`) | `C:\Users\alexa\.gemini\antigravity\scratch\MFAMS-Equities-Desk` | **Initialized on local Git `main` (`83b7975`) with GitHub Actions CI (`95/95` tests passing, 0 failures, critic-hardened)**; all `EQ-01..06` engines (`IBKR` `§1256` + CME futures, `5m ORB`, Leveraged-ETF rebalance, `F-1` blacklist & 4-Lock squeeze, 4-stage Fundamental Catalyst Swarm, `MOC`/tax-loss overlay) complete. Only remote GitHub repo push (`DX-02`) remains. |
| **Master Backlog Checklist** | `C:\Users\alexa\MFAMS-Edge-Finder\TO_BE_IMPLEMENTED.md` | **24/24 software items checked `[x]`** (`FT-01..03`, `OR-01..05`, `DX-01`, `DX-03`, `AL-01..08`, `EQ-01..06`); only `DX-02` remote push + physical/account ops (`OP-01..05`) remain. |
| **Prior Chat Artifacts** *(Conv `f09c63fd-6a57-4c09-b04d-22a2ca0bbc02`)* | `C:\Users\alexa\.gemini\antigravity\brain\f09c63fd-6a57-4c09-b04d-22a2ca0bbc02\` | `fast_wealth_optimal_strategy_blueprint.md`, `mfams_dual_desk_strategy_catalog.md`, `mfams_master_roadmap.md`, `overnight_critic_engineering_log.md`, `to_be_implemented.md`. |

---

## 3. STRICT Test-Pinned Invariants in `MFAMS-Edge-Finder` (DO NOT VIOLATE)
GitHub Actions CI (`tests/test_ui_server.py`, `tests/test_v44_platt_pava_murphy_hazard.py`, `tests/test_v45_queue_shield_shadow_calibration.py`, `tests/test_cybersecurity_hardening.py`) enforces these exact invariants:

1. **`edge_finder/__init__.py` Export Count Lock**: `len(edge_finder.__all__) == 227` is strictly asserted. **NEVER modify `edge_finder/__init__.py`** — import new modules/classes directly where consumed.
2. **`ui/index.html` Line `874` & Offline Purity Lock**:
   - `ui/index.html` line `874` (`splitlines()[873]`) **MUST** remain `<span class="brand-title">Edge Finder <span style="font-size: 12px; font-weight: 600; color: var(--ink-3);">v4.0 · FastCore</span></span>` — place all HTML/CSS/JS edits strictly **below line `875`**.
   - Zero duplicate static `id="..."` attributes anywhere in `ui/index.html`.
   - Zero external `http(s)://` `<script>` or `<link>` CDN tags (100% offline `file://` compatible). Always validate inline JS syntax (`node --check`) after UI edits.
3. **Pinned Documentation Substrings**: Do not remove Line 1 router callout or `"21 Suites"` in `README.md`, `"All 23"` in `docs/STUDENT_QUANT_FIELD_GUIDE.md`, or `"74 Papers"` / `"23 subcommands"` in `docs/QUANT_LITERATURE_AND_STRATEGY_DATABASE.md`.
4. **Windows Python Runner**: Always invoke `C:\Users\alexa\MFAMS-Edge-Finder\.venv\Scripts\python.exe -m unittest ...` (the global Miniconda `python` lacks `pytest` and `httpx`).
5. **Real-Money Security Firewalls (`edge_finder/security_guard.py`)**:
   - Never weaken `validate_kalshi_subpath` (blocks `/withdraw`, `/transfer`, `/ach`, `/crypto`, `/api_keys`), `open_hardened_https` (`TLSv1.2+`, no redirects, DNS-rebinding check), `Host`/`Origin` CSRF/CSWSH checks, or `KALSHI_ALLOW_LIVE_MONEY=false` default.
   - Never read, commit, or print `.env*` or `*.pem` files.

---

## 4. Architecture & Strategy Summary (`MFAMS-Edge-Finder`)
- **Core Bus & Queue Sim**: `UnifiedEventBus` (`Live == Replay` across `CrossVenueBookPair`, `SingleMarketState`, `EventSlateState`), `FastDeciCentBook` (`rust_fastcore/src/lib.rs` `[f64; 10000]` + `[u64; 157]` bitset `< 75 ns` `evaluate_queue_hazard_ev` with Python parity fallback in `edge_finder/fastcore_bridge.py`), `SimulatedBroker` (`edge_finder/maker_sim.py`), SQLite WAL double-entry `PortfolioLedger` + Zstd `ParquetTickRecorder` (`edge_finder/storage.py`), and `RiskGuardian` (`2%` market cap, `6%` slate cap, `3%` daily DD stop, `VPIN` pulls, `15s` Kalshi `order_groups` hardware brake).
- **Kalshi Strategies Implemented**:
  - **6 Live/Shadow Pods (`edge_finder/pod_runners.py`)**: `Pod1CounterSlateStrategy` (`KXTSA`, `XTracker`, `KXRT`), `Pod2NcaabPortalMakerStrategy` (*MI sports geofenced*), `Pod3EarningsMentionStrategy` (`KXEARN-*` silence hazard + morphology filter), `Pod4WeatherAsosStrategy` (`KXHIGH*` `METAR` `T`-group tenths-of-`C` + running max), `Pod5TwapAndLadderLagStrategy` (`KXBTC15M` 60s `BRTI` lock-in + ladder monotonicity), and `Pod6AltDataAndCliffMaker` (`P1-14..24` with online Platt-PAVA calibration & `erfcx` queue shield).
  - **7 `$0`-Maker-Fee Alt-Data Oracles (`edge_finder/kalshi_zero_fee_altdata.py`)**: `P1-18` `KXMORTGAGE`, `P1-19` `KXAAAGAS`, `P1-20` `KXBILLBOARD`, `P1-21` `KXHURCAT`, `P1-22` `KXEIACRUDEW`, `P1-23` `KXMEASLES`, `P1-24` `KXSPACEXSTARSHIP` / `KXTARIFFREVENUE`.
  - **4 Macro/Sports/Civic Niches (`edge_finder/kalshi_macro_sports_niches.py`)**: `P1-14` `KXCPI` `0.05%` half-up cliff, `P1-15` `By Date` hazard monotonicity, `P1-16` PGA Golf cut/wind (*MI sports geofenced*), `P1-17` Senate `30h` Rule XXII & SCOTUS clocks.
  - **Rebate, Cross-Venue, Fast-Track & Tail-Parlay Engines**: `LipQueueShieldedMakerStrategy` (`edge_finder/lip_rebate_maker.py` `1/5th Target Size` Reference Price + `CLIFF` rebates -> 60d `DMM`), `MultiStrikeCompletenessScanner` + `VpinToxicityEngine` (`edge_finder/microstructure_toxicity.py`), `LeadLagImpulseStrategy` (`edge_finder/strategies.py`), `Btc15mExactKernelPricer` (`edge_finder/crypto_futures_equities.py`), `KXINX`-`SPXW` wedge (`edge_finder/equities_spillover.py`), 4-Stage Fast-Track Wealth Simulator (`edge_finder/fast_track_wealth.py`, CLI `fast-track`), and **Net-New Kalshi Alpha (`S-NEW-1..7`) + Directional Winner's Curse + Student-t5 Tail-Parlay & Surplus Quarter-Kelly Club Floor Engine** (`edge_finder/kalshi_new_alpha_parlays.py`, `docs/KALSHI_STRATEGY_AND_MATH_BLUEPRINT.md`, CLI `kalshi-parlays`, API `/api/kalshi-alpha-parlays`, and Cockpit `#viz-parlaylab`).
- **Live Upstream Oracles Currently Wired (`edge_finder/live_oracles.py`)**:
  - **Wired live today (4)**: `AviationWeather METAR` (`Pod4`), `Coinbase + Binance 1Hz BRTI` (`Pod5`), `US Treasury DTS Customs` (`P1-24`), and `NOAA NHC CurrentStorms.json` (`P1-21`).
  - **Pending live scrapers (`OR-01..05` in `TO_BE_IMPLEMENTED.md`)**: `TSA.gov`, `Rotten Tomatoes`, `BartTorvik`/`ESPN` clock, live earnings `ASR`, `Optimal Blue`, `GasBuddy`, `Spotify`/`Kworb`, `EIA`, `CDC`, `FAA TFR`.

---

## 5. Michigan Legal & 2026 Tax Guardrails
1. **Sept 2026 Michigan Sports Injunction (*KalshiEX LLC v. Schuler*, 6th Cir.)**: Never execute sports contracts (`Pod2`, `P1-16`, sports combos) on Kalshi or Polymarket from Michigan. Non-sports Kalshi series (`Weather`, `Alt-Data`, `CPI`, `Mentions`, `BTC15M`, `KXINX`, `Civic`) are **100% legal in MI**; sports feeds are used **read-only** to price legal MGCB sportsbooks (or run by out-of-state teammates).
2. **2026 `OBBBA §70114` (`IRC §165(d)`) `90%` Gambling Loss Cap + MI `PA 168`**: Two-sided `1%-2%` sportsbook cash arbitrage loses money after tax (`136.1%+` effective tax rate). Only run MGCB welcome promos + single-sided `+4.8% EV` bets with per-operator session logging.

---

## 6. Quick Verification Commands for New Session
```powershell
Set-Location C:\Users\alexa\MFAMS-Edge-Finder
.\.venv\Scripts\python.exe run_cockpit.py security-audit
.\.venv\Scripts\python.exe run_cockpit.py fast-track --bankroll-usd 1500
.\.venv\Scripts\python.exe -m unittest tests.test_fast_track_wealth tests.test_v45_queue_shield_shadow_calibration -v
```
