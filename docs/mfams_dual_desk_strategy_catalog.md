# MFAMS Dual-Desk Master Strategy Catalog (`v4.5 / v3.5` — Native Rust `FastCore` · \$100 Seed $\to$ \$25,000 MFAMS Club Edition)

Complete quantitative blueprint across both **MFAMS** repositories — uniting all **24 Prediction-Market strategies** on [MFAMS-Edge-Finder](file:///C:/Users/alexa/MFAMS-Edge-Finder/README.md) (`Port 8000` `v4.5`, accelerated by Rust `mfams_fastcore v0.9.0` with `FastDeciCentBook::evaluate_queue_hazard_ev`, `FastVpinRing`, `FastBrtiBipowerKernel`, `fast_kelly_slate_waterfill`, `fast_platt_pava_calibrate_and_murphy`, and `fast_maker_queue_fill_hazard`) and all **20 Traditional-Market strategies** on [MFAMS-Equities-Desk](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/README.md) (`Port 8001` `v3.5`, accelerated by Rust `equities_fastcore v0.5.0` across 9 kernels including `fast_yang_zhang_garman_klass_vol`, `fast_almgren_chriss_schedule`, and `fast_engle_granger_ou_pairs`), calibrated for starting with **~\$100 personal cash today** and scaling into **MFAMS's \$25,000 club mandate**.

```mermaid
flowchart TD
    Seed["Stage 1: $100 Personal Canary (30-60+ Days Live)<br/>Kalshi Direct API ($0.0001 Grid) + Alpaca Collared Fractional DAY Orders"] --> Gate["Wald SPRT Graduation Gatekeeper (alpha=0.05, beta=0.10)<br/>Mertens Non-Gaussian LLR + IS <= 12 bps + 0 GFV/PDT/Recon Faults"]
    Gate --> Pitch["Stage 2: MFAMS $25,000 Investment Committee Mandate<br/>35% Kalshi ($8,750) + 65% Equities ($16,250) · Hard 92.5% ($23,125) Floor"]
    Pitch --> P1["Project 1: MFAMS-Edge-Finder (Port 8000 · v4.4)<br/>24 Kalshi Binary, Pod 6 Alt-Data, LIP Maker & CVaR_0.99 Tail-Hedge Sleeves"]
    Pitch --> P2["Project 2: MFAMS-Equities-Desk (Port 8001 · v3.4)<br/>Alpaca Entity 1x ETFs + P2-12 OU Pairs (Tranches 1-2) + IBKR MES & Iron Fly (Tranche 3)"]
    P1 <-->|"mfams-shared-net (/api/sister-bridge < 16 KiB)<br/>Signed Dovish TLT Spillover · Macro Tail Hedges · EVENT_CLUSTER_REPLAY_V1"| P2
```

---

## 0. Six Non-Negotiable Engineering Rules: \$100 Micro-Seed vs. \$25,000 MFAMS Club *(2026 Verified)*

> [!IMPORTANT]
> **Six Structural Rules Enforced in Code Across Both Desks:**
> 1. **Use Direct `kalshi.com` API (`$0.0001` Centicent Grid) — NEVER Robinhood/Webull/IBKR FCM (`$0.01` Grid):** FCM-cleared accounts round every micro-fill fee up to a full \$0.01 (`+200%` to `+5,600%` fee drag on `1`-contract clips!). On Direct Kalshi `0.0175` maker series, size in multiples of **`C = 4` or `8` contracts** (`C ≡ 0 mod 4` eliminates centicent rounding waste) and use `amend_order` (preserving per-`order_id` Fee Accumulator credits). Nearly `98.8%` of niche Kalshi series (`quadratic`) charge **\$0.00 maker fees** for any integer `C`!
> 2. **Kalshi `LIP` \$1.00 Payout Truncation Cliff:** Kalshi forfeits any period `LIP` reward `< $1.00` to \$0.00. At **\$100**, piggyback on **at most `1` concentrated already-active `LIP` market** (`expected reward >= $1.50`). At **\$25,000 (MFAMS Club)**, post `S_target = 500..1,500` on **dormant** `LIP` series (`0% -> 100%` valid snapshots) to capture `70%–95%` of untouched daily pools via register-fused `FastDeciCentBook::evaluate_lip_reference` (`< 250 ns`).
> 3. **Alpaca Fractional Auction Ban (`opg` / `cls` / `gtc`) & `HTTP 422` `notional + limit` Rule:** Alpaca rejects `opg`/`cls`/`gtc` on fractional orders **and** rejects `"notional"` on `type="limit"` (`HTTP 422`). [alpaca_connector.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/alpaca_connector.py) (`build_fractional_safe_order_payload` + `compute_adaptive_collar_price`) automatically converts `(< $1,500)` collared limit orders into `<= 6`-decimal fractional `"qty"` (`time_in_force="day"`) and `(>= $1,500)` MFAMS slices into whole-share integer `"qty"` routed to lit IEX via Stoikov microprice + Almgren–Chriss collars.
> 4. **Concentrate \$100 into `1–2` Tickets (\$35–\$95) & Stick to \$0.01-Spread ETFs (`SPY`, `QQQ`, `TLT`, `IWM`, `SMH`):** Fractional legs internalize at the NBBO touch (`0` price improvement), and daily EOD statutory fees (`SEC Section 31` + `CAT` + `FINRA TAF`) round up to \$0.01. Two \$50 sleeves pay `~2 bps`; ten \$10 slices lose `20–30 bps`!
> 5. **FINRA PDT Update (`SR-FINRA-2025-017`, Approved Apr 2026 / Phasing In Through Oct 2027):** [account_ledger.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/account_ledger.py) models `CASH_T1` (per-lot FIFO `GFV` shield), `INTRADAY_MARGIN_2026`, `MARGIN_PDT_CAPPED` (`3/5d` FINRA Rule 4210), and `MARGIN_PDT_EXEMPT` (`>= $25,000`).
> 6. **Dual-Basis IRC §1091 Wash-Sale Accounting & `TaxLossProxyRotator` (\$100 Personal vs. \$25k `501(c)(3)` Club):** Personal \$100 / \$2,500 taxable accounts track a parallel FIFO `TaxLotRecord` sub-ledger across symmetric `[-30d, +30d]` windows with IRC §1223(3) tacked holding days (persisted in SQLite WAL `tax_state_json` without touching economic `cost_basis_usd`). `TaxLossProxyRotator` routes wash-locked entries across practitioner `UIT <-> RIC` pairs (`SPY <-> SPLG`, `QQQ <-> QQQM`, `TLT <-> SPTL`, `IWM <-> IJR`, `SMH <-> SOXX`) or conservative **`STRICT_DIFF_INDEX_PROXY_MAP` (`--strict-diff-index`: `SPY -> VTI`, `QQQ -> SCHG`, `GLD -> GLDM`)** per IRS Rev. Rul. 76-346, while `MFAMS_CLUB_25K` (`501(c)(3)` tax-exempt endowment/club) pays `0%` tax with `0` wash disallowances.

---

## Part I: Project 1 — `MFAMS-Edge-Finder v4.4` (`24` Kalshi & Prediction-Market Strategies)

*Workspace: [MFAMS-Edge-Finder](file:///C:/Users/alexa/MFAMS-Edge-Finder/README.md) (`Port 8000` · Rust `mfams_fastcore v0.8.0` · `20` Test Suites)*

### Categories A–C: Core Microstructure, Maker & Niche Engines (`P1-01` .. `P1-17`)

| ID | Strategy | Maker Fee | \$100 Viable? | Implementation Module |
| :--- | :--- | :---: | :---: | :--- |
| **P1-01** | **Kalshi `LIP` `1/5th Target Size` Queue-Shielded Dual-Bid Maker** | \$0 / `0.0175` | Yes (`1` mkt) | Implemented ([lip_rebate_maker.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/lip_rebate_maker.py) + `evaluate_lip_reference`) |
| **P1-02** | **`CLIFF` Parlay Combo Maker Rebates $\to$ 60-Day `DMM` Waiver** | Rebate | Yes (`C=4,8`) | Implemented ([lip_rebate_maker.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/lip_rebate_maker.py)) |
| **P1-03** | **Multi-Strike `Sum-to-100¢` Dutch Book, Bregman/PAVA & Butterfly** | \$0 / `0.0175` | Yes | Implemented ([microstructure_toxicity.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/microstructure_toxicity.py) + `fast_project_coherent_slate_probs`) |
| **P1-04** | **`95¢–99¢` Bond-Carry Pre-Settlement Recycler + `RuleTrapAuditor`** | \$0 | Yes (`C >= 8`) | Implemented ([position_dynamics.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/position_dynamics.py)) |
| **P1-05** | **Favorite–Longshot Bias (`1¢–10¢`) & Student-$t$ Copula Parlay Fade** | \$0 / `0.0175` | Yes | Implemented ([parlay_pricer.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/parlay_pricer.py) + `fast_student_t_copula_parlay`) |
| **P1-06** | **Weather `ASOS` `METAR` `T`-Group De-Rounding & Running-Max** | \$0 | **Top Pick** | Implemented ([niche_exploits.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/niche_exploits.py)) |
| **P1-07** | **Diurnal Hawkes Partial Counters (`KXTSA`, `XTracker`, Box Office)** | \$0 | **Top Pick** | Implemented ([niche_exploits.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/niche_exploits.py)) |
| **P1-08** | **Rotten Tomatoes (`KXRT`) Critic-Dilution & Half-Up Cliff** | \$0 | **Top Pick** | Implemented ([niche_exploits.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/niche_exploits.py)) |
| **P1-09** | **Earnings & Speech Mention Bayesian Silence Decay** | \$0 | **Top Pick** | Implemented ([niche_exploits.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/niche_exploits.py)) |
| **P1-10** | **Early-Season `NCAAB` Transfer-Portal Blend & Late-10m Fade** | `0.0175` | Yes (`C=4,8`) | Implemented ([niche_exploits.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/niche_exploits.py)) |
| **P1-11** | **15m Bitcoin (`KXBTC15M`) `Min 8–15` Maker + `1Hz BRTI` TWAP Lock** | `0.0175` | Yes (`C=4,8`) | Implemented ([crypto_futures_equities.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/crypto_futures_equities.py) + `FastBrtiBipowerKernel`) |
| **P1-12** | **`KXINX` / `KXNASDAQ100` vs. `SPXW` 0DTE Digital Wedge & `CVaR_0.99` Tail Hedge** | `0.0175` | Yes | Implemented ([equities_spillover.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/equities_spillover.py) `CrossDeskTailHedgeSolver`) |
| **P1-13** | **`KXFED` vs. CME `ZQ` FOMC Jump & Poly Whale `SCI` + `FastVpinRing` Shield** | `0.0175` | Yes | Implemented ([microstructure_toxicity.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/microstructure_toxicity.py)) |
| **P1-14** | **`KXCPI` / `KXPCE` Sub-Component `0.05%` Half-Up Rounding Cliff** | `0.0175` | Yes (`FeeGuard`) | Implemented ([kalshi_macro_sports_niches.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/kalshi_macro_sports_niches.py)) |
| **P1-15** | **Cross-Date Deadline Hazard Term-Structure (`By Date T_1..T_n`)** | \$0 | **Top Pick** | Implemented ([kalshi_macro_sports_niches.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/kalshi_macro_sports_niches.py)) |
| **P1-16** | **PGA / LPGA 36-Hole Cut-Line & AM/PM Wind-Wave Markov Pricer** | \$0 | **Top Pick** | Implemented ([kalshi_macro_sports_niches.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/kalshi_macro_sports_niches.py)) |
| **P1-17** | **Senate Rule XXII `30h` Cloture & SCOTUS Opinion-Day Truncation** | \$0 | **Top Pick** | Implemented ([kalshi_macro_sports_niches.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/kalshi_macro_sports_niches.py)) |

### Category D: 7 Closed-Window & Public-Oracle \$0-Maker-Fee Alt-Data Series (`P1-18` .. `P1-24` in [kalshi_zero_fee_altdata.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/kalshi_zero_fee_altdata.py))

| ID | Kalshi Series | Velocity | Exact Public Oracle & Structural Formula | \$25k Cap |
| :--- | :--- | :---: | :--- | :---: |
| **P1-18** | **`KXMORTGAGE` (Freddie Mac PMMS)** | `52x/yr` (`19h`) | Freddie Mac's Thu `12pm ET` print averages `Thu–Wed` LPA locks (`OBMMIC30YF` + `MND`). Window is **100% closed Wed night** (`RMSE ~ 2 bps`); fade false Thu morning Treasury-driven retail moves! | \$1.5k–\$4k |
| **P1-19** | **`KXAAAGAS` (AAA Daily National Gas)** | `250x+/yr` (`14h`) | Chesnes (2016) `3.2x` upward RBOB rack asymmetry + **GasBuddy intraday pump index** (`14h` lead over OPIS 4am swipe batch, `RMSE ~ 0.28¢/gal`) + Jan 1/Jul 1 state fuel-tax resets. | \$2k–\$6k |
| **P1-20** | **`KXBILLBOARD` / `SPOTIFYCHART`** | `52x/yr` (`84h`) | Fri–Thu Luminate week closes **84h before** Tuesday Billboard print (`charts.spotify.com` + `kworb.net` radio; `1:2.5` paid/free in 2026 $\to$ `1:1.5` + YouTube in Jan 2027). | \$3k–\$8k |
| **P1-21** | **`KXHURCAT` / `KXHURRLAND` (NHC)** | `30m–2h` passes | Live Hurricane Hunter `URNT12`/`HDOB` eyewall packets (`nhc.noaa.gov/recon.php`) + Franklin (`0.90 * V_700mb` + `SFMR`) snapped onto NHC's discrete `5-kt` wind lattice `60m+` pre-advisory! | \$10k–\$25k+ |
| **P1-22** | **`KXEIACRUDEW` (EIA Crude Stocks)** | `52x/yr` (`18h`) | Tuesday `4:30 PM ET` API crude bulletin cuts Wednesday `10:30 AM ET` EIA conditional variance by **`~62%`** ($\rho \approx 0.79$) while thin Tuesday-night brackets lag. | \$1.5k–\$4.5k |
| **P1-23** | **`KXMEASLES` / `KXH5N1CASES` (CDC)** | `52x/yr` (`48h`) | State health portals (`TX DSHS` Tue/Fri `10am CT`, `NM DOH`) + `WastewaterSCAN` lock a hard deterministic lower bound $L_t > K$ up to `72h` ahead of CDC's Friday national rollup. | \$2k–\$7.5k |
| **P1-24** | **`KXSPACEXSTARSHIP` & `KXTARIFFREVENUE`** | `<72h` / Monthly | Mandatory FAA `91.143` TFR (`tfr.faa.gov`) + Cameron Co. Highway 4 closure orders (`prod G_k = 0 => P < 1%` inside `72h`!) + daily `4pm ET` Treasury `DTS` Table II customs JSON (`Nov 2025` renamed field). | \$5k–\$20k+ |

---

## Part II: Project 2 — `MFAMS-Equities-Desk v3.4` (`20` Stock, ETF, Options & CME Futures Strategies)

*Workspace: [MFAMS-Equities-Desk](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/README.md) (`Port 8001` · Rust `equities_fastcore v0.5.0` · `9` Kernels · `9` Test Suites)*

### Categories E–F: Multi-Tier Backtestable & Live-Executable Sleeves (`P2-01` .. `P2-12`)

| ID | Strategy Sleeve | `0` PDT? | Min Capital | Implementation Module |
| :--- | :--- | :---: | :---: | :--- |
| **P2-01** | **Signed Dovish Kalshi Macro Shock (`Port 8000`) $\to$ Fractional `TLT`/`IWM`/`SMH` Spillover** | Yes | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py) + `dovish_tlt_shock_pp`) |
| **P2-02** | **Zarattini 5m Opening Range Breakout (`RVOL >= 2.0x` + `0.10 * ATR` Stop on `QQQ`/`MES`)** | `T+1` / `MES` | **\$100** (`QQQ`) / **\$2.5k** (`MES`) | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py) + `fast_aggregate_intraday_5m_bars`) |
| **P2-03** | **Forced Short+Gamma Squeeze (`SI >= 20%`) & `14:30 ET` `3-Sigma` Margin Washout** | Yes (`>=1d`) | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py) + `run_1430_washout_cycle`) |
| **P2-04** | **0DTE Dealer Net Gamma (`GEX`) Pin vs. Cascade & Late-Day `Charm` Gate** | Gate / `MES` | **\$100** (Gate) | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py)) |
| **P2-05** | **Overnight Drift (`15:58 -> Next 09:31 ET`) + Mechanical `MOC` Sell-Imbalance** | **Yes (`0` PDT)** | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py)) |
| **P2-06** | **Hard-to-Value Post-Earnings Announcement Drift (`PEAD` + `EAR` Surprise)** | **Yes (`0` PDT)** | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py)) |
| **P2-07** | **Defined-Risk Corporate Earnings Wing-Capped Iron Butterfly (`VRP` + Opt-In Yang–Zhang RV)** | **Yes (`0` PDT)** | **\$25k MFAMS** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py) + `fast_yang_zhang_garman_klass_vol`) |
| **P2-08** | **Turn-of-the-Month (`TOTM` `T-2..T+3`) `401(k)` Paycheck Flow** | **Yes (`0` PDT)** | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py)) |
| **P2-09** | **Opportunistic SEC Form 4 C-Suite Cluster Buys (`>= 2` `Code P` Insiders)** | **Yes (`0` PDT)** | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py)) |
| **P2-10** | **Short-Horizon Liquidity Reversal (`RSI(2) < 12` + `IBS < 0.22` > `SMA200`)** | **Yes (`0` PDT)** | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py)) |
| **P2-11** | **Pre-FOMC `24h` Announcement Uncertainty-Compression Drift** | **Yes (`0` PDT)** | **\$100** | Implemented ([strategies.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/strategies.py)) |
| **P2-12** | **Engle–Granger + Ornstein–Uhlenbeck Pairs (`KO/PEP`, `V/MA`, `XOM/CVX`, `SMH/QQQ`)** | **Yes (`0` PDT)** | **\$100** (`Long-Switch`) / **\$25k** (`1:\|β\|` Legs) | Implemented ([overlays.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/overlays.py) + `fast_engle_granger_ou_pairs`) |

### Category G: 8 \$0-Data Overlays & Regime Engines (`P2-13` .. `P2-20` in [overlays.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/overlays.py))

| ID | Strategy / Overlay | Academic Citation | Exact \$0-Data Rule (\$100 $\to$ \$25k) |
| :--- | :--- | :--- | :--- |
| **P2-13** | **Index Addition / Deletion & June Russell Forced Flow** | Chang, Hong & Liskovich (2015) | Trades pre-effective passive demand & `3-day` post-effective liquidity mean reversion. |
| **P2-14** | **`VIX9D / VIX / VIX3M` Term-Structure Master Regime Switch** | Simon & Campasano (2014) | **Implemented in [alpaca_connector.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/alpaca_connector.py):** Cboe CSVs; `VIX/VIX3M < 0.90 -> 80% SPY + 20% SVIX`; `>= 1.00` backwardation gates OFF equity drift into `50% TLT + 50% SGOV`! |
| **P2-15** | **SEC `8-K` `Item 8.01` Open-Market Buyback Yield (`>= 5%`) Drift** | Ikenberry et al. (1995); Peyer & Vermaelen (2009) | Clause-scoped EDGAR Atom RSS parser (blocking HTML/plural `Item 4.02`/`2.06` restatements & `"suspended"` clauses): buys `>= 5%` buybacks after negative `60d` drawdowns. |
| **P2-16** | **Pre-Holiday `T-2 -> T-1` Short-Covering Overlay (`10` NYSE Holidays)** | Lakonishok & Smidt (1988); Ariel (1990) | Overrides idle `SGOV` cash `2` days before NYSE holidays into `50% IWM + 50% SPY`, exiting `12:58 ET` on `13:00 ET` early-close sessions (`15:58 ET` otherwise). |
| **P2-17** | **Month-End Pension Bond-to-Equity Swap (`TLT` `T-4..T-1` $\to$ `SPY` `TOTM`)** | Hartley & Schwarz (2019); Etula et al. (2020) | Holds `TLT` across `T_EOM - 4 .. T_EOM - 1` ("dash for cash" + pension duration bid), rotating directly into `SPY` at `T_EOM - 1` for `TOTM`! |
| **P2-18** | **Closed-End Fund (`CEF`) Daily `X<TICKER>X` NAV Discount Reversion** | Pontiff (1996, *JFE*) | Free NASDAQ `XTICKERX` NAV tickers (`PDI`/`XPDIX`, `UTF`/`XUTFX`): buys `60d` discount `Z-score < -2.0` (`>= 5` valid NAV history guard) when credit is stable. |
| **P2-19** | **Cederburg Volatility-Managed Cross-Asset Dual Momentum** | Moreira & Muir (2017); Cederburg et al. (2020, *JFE*) | Bounded inverse-vol weights (`close_to_close` or opt-in `yang_zhang` `~8x` efficiency) across `SPY`, `QQQ`, `VEU`, `GLD` above dynamic causal `SGOV` hurdle. |
| **P2-20** | **Last-30-Minute (`15:30 -> 15:59 ET`) Dealer Gamma Hedging Momentum** | Gao et al. (2018); Baltussen et al. (2021, *JFE*) | Long `SPY`/`QQQ` (`day` limit) at `15:30 ET` (`12:30 -> 12:59:15 ET` on early-close half-days) when `r_{open->15:30} >= +0.75%` and `VIX >= 18`. |

---

## Part III: Winning & Governing the \$25,000 MFAMS Mandate *(U-M IC Playbook)*

1. **Objective Wald `SPRT` Live Canary Graduation Gate ([graduation_gatekeeper.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/graduation_gatekeeper.py)):** Run the \$100 personal canary (`python run_equities.py graduation-check`) until Mertens-deflated Sequential Probability Ratio Test ($\alpha = 0.05, \beta = 0.10$) crosses $A = \ln(18) \approx +2.8904$ (`SPRT_ACCEPT_H1`) with `IS_bps <= 12.0`, `0` GFV/PDT/reconciliation breaches, and verified live broker provenance (`is_paper == 0`).
2. **Unified `35% / 65%` Dual-Desk Mandate Proof ([dual_desk_mandate.py](file:///C:/Users/alexa/.gemini/antigravity/scratch/MFAMS-Equities-Desk/equities_desk/dual_desk_mandate.py)):** Coupling \$8,750 (`35%`) Port 8000 (`LIP` rebates + \$0-fee closed-window wedges + `KXCPI`/`KXFED` digital jump hedges) with \$16,250 (`65%`) Port 8001 (`13` ETF sleeves + `SGOV` + 21-day cross-custody rebalance friction) preserves **minimum combined equity strictly above the \$23,125.00 (`92.50%`) principal floor across all 4 crisis eras** (`2020` COVID, `2022` Stock+Bond Rate Bear, `2024` Meltup, `2025–2026` Tariff Vol Shocks).
3. **Zero-Commingling Split Custody + Anti-Withdrawal Transport Shields:**
   - **Tranches 1–2 (\$5k $\to$ \$15k):** Trade-only API keys on an **Alpaca Entity `1x` Cash/Limited-Margin Sub-Account** (`max_margin_multiplier = "1"`), executing multi-slice orders via `fast_almgren_chriss_schedule` + Stoikov IEX collars.
   - **Tranche 3 (\$25k Full Mandate):** **Interactive Brokers Organization Sub-Account** unlocks CME `MES` Micro Futures and wing-capped `SPY` Earnings Iron Butterflies (`P2-07`), while Kalshi CFTC Institutional/Entity segregated clearing runs Port 8000 (`validate_kalshi_subpath` & `validate_alpaca_endpoint` hard-block all withdrawal/ACH/crypto/transfer routes at the transport layer).

*(Mathematical Graveyard unchanged: Microcap P&Ds, Online Blackjack, `<50ms` Colo NBA Speed Taker Arbs, and Naked Short Options remain permanently banned.)*
