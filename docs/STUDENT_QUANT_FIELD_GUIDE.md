# MFAMS Edge Finder — The Student Quant Field Guide (Zero Jargon, Full Math)

> **Who this guide is for:** Any smart college student (Calc 1 + Intro Stats is plenty) joining MFAMS who wants to understand **how Kalshi and Polymarket (single markets, `$0`-maker-fee alt-data niches, 15-minute crypto binaries, and parlays/combos), regulated futures, and stock options actually work**, why 95% of retail trading bots bleed out, how a small student team survives adverse selection against billion-dollar market makers like Susquehanna (`SIG`), and **what exact strategy to start with at a `$100` personal canary, `$2,500`, `$15,000`, and `$100,000`**.

---

## 1. Market Microstructure in 10 Minutes (No Prior Finance Needed)

### 1.1 What Is a Binary Contract?
On **Kalshi** (a US CFTC-regulated exchange) or **Polymarket** (a blockchain CLOB + Polygon Conditional Token Framework exchange), a binary event contract asks a Yes/No question:
- *"Will Michigan beat Villanova?"*
- *"Will Chicago's high temperature at O'Hare hit 70°F–74°F today?"*
- *"Will Bitcoin's 60-second average at 2:15 PM be >= \$95,000?"*

Every contract settles to **\$1.00 (`100¢`)** if true and **\$0.00 (`0¢`)** if false.
- If a contract trades at **`62¢`**, the market implies roughly a **62% probability** before fees and behavioral bias.
- **The Fundamental Identity (`YES + NO = 100¢`)**: Holding 1 `YES` share plus 1 `NO` share on the *same event* guarantees a **\$1.00 payout** no matter what happens.

### 1.2 Why a `NO Bid @ 43¢` Is Secretly a `YES Ask @ 57¢`
Beginners get tripped up because exchanges display both `YES` and `NO` prices. Suppose Alice posts: *"I will buy `NO` for `43¢`."* If Bob wants to buy `YES`, the clearinghouse matches Bob and Alice as long as Bob pays `100¢ - 43¢ = 57¢` (`57¢ + 43¢ = $1.00` collateral locked!).
- **Translation**: Alice's resting **`NO Bid @ 43¢`** is mathematically identical to offering to **sell `YES` at `57¢`** (`YES Ask @ 57¢`).
- **In our codebase (`edge_finder/models.py`, `orderbook.py`)**: Every incoming quote is normalized onto one unified scale — **`YES cents (1..99)`** — via `OrderIntent.to_yes_book_level()`, and every message tracks dual timestamps (`exchange_ts_ms` vs. local arrival `recv_ns`) so sign flips and clock skew cannot corrupt signals.

### 1.3 Level-1 ("Top of Book") vs. Level-2 ("Full Ladder") & `VWAP`
Think of airline tickets: *"1 seat left at \$199"*, and the next 20 seats cost *\$349*. If your team needs 10 seats, your average cost is **not** \$199!
- **Level 1 (Best Bid / Ask)**: Shows only the top quote (e.g., `10 contracts @ 52¢`).
- **Level 2 (Full Depth Ladder)**: Shows *every* resting price level (`10 @ 52¢`, `25 @ 54¢`, `100 @ 57¢`).
- **VWAP (Volume-Weighted Average Price)**: Buying `50` contracts against that ladder actually costs:
  $$\text{VWAP} = \frac{10(52) + 25(54) + 15(57)}{50} = 54.5\text{¢ per contract}$$
- **Kyle's Lambda ($\lambda$)**: Measures how steeply `VWAP` worsens per extra dollar you push into the book. `L2OrderBook.walk_vwap()` (`edge_finder/orderbook.py`) walks the real Level-2 ladder on every trade (and applies a `+3¢` exhausted-depth penalty if your order size clears the whole visible book!).

### 1.4 Maker vs. Taker — Updated Quadratic Fee Math & Why `50/50` Markets Are a Fee Trap
There are two ways to trade on an order book:
1. **Taker (Aggressive / `IOC` — Immediate-Or-Cancel)**: You cross the spread and buy *immediately* from someone else's resting offer. You pay full **Taker Fees**.
2. **Maker (Passive / `GTC` + `post_only=True`)**: You post a *Good-Till-Cancelled* limit order (`"I'll buy YES at 53¢"`) with `post_only=True` (rejecting the order rather than letting it cross the spread by accident). You wait in line and pay **4x lower Maker Fees on Kalshi** (often `$0`) and **`$0.00` plus daily USDC Maker Rebates on Polymarket**!

**Current 2026 Quadratic Fee Formula (`FeeEngine` in `edge_finder/models.py`)**:
$$\text{Fee} = C \cdot \text{feeRate} \cdot P \cdot (1 - P)$$
where $C$ is contract count and $P \in (0, 1)$ is the dollar price:
- **Kalshi Standard**: `feeRate = 0.07` taker (`1.75¢` max at `50¢`), `0.00` or `0.0175` maker (`0¢–0.44¢` max at `50¢`), plus the **Liquidity Incentive Program** (1/s random book snapshots paying rewards through Jan 1, 2027).
- **Kalshi Combos / Parlays (RFQ)**: Taker `0.07`; **Combo Maker pays 50% of taker (`0.035`)** minus ~25% **CLIFF** component-leg fee rebates (`FeeEngine.kalshi_combo_maker_fee_usd`).
- **Polymarket Global V2**: Standardized **`C * feeRate * P * (1 - P)`**, where **`feeRate = 0.05`** on **5m/15m Crypto and Weather** (`1.25¢` at `50¢`), `0.01` on standard crypto, `0.03` on CBB/sports, and `0.00` on politics/macro. Makers pay **`$0.00`** and earn **daily USDC Maker Rebates** funded out of taker fees on 5m/15m crypto!
- **Polymarket US API**: Effective taker coefficient `0.0695 * (1 - 0.70) = 0.02085` (`~0.52¢` at `50¢`), `$0.00` maker.

Because $P(1 - P)$ peaks at $0.25$ when $P = 0.50$ and drops to $0.09$ at $P = 0.90$ or $0.10$ (**64% cheaper!**), `50/50` markets punish takers mercilessly:

> **Takeaway #1 (The `54¢ + 44¢` Illusion):** Suppose Kalshi shows `YES @ 54¢` and Polymarket (`feeRate = 0.03` sports) shows `NO @ 44¢`. `54¢ + 44¢ = 98¢` looks like a "guaranteed `2.0¢` profit" on \$1.00! Check the taker fees: Kalshi charges $0.07 \times 0.54 \times 0.46 = \mathbf{1.74\text{¢}}$, and Polymarket charges $0.03 \times 0.44 \times 0.56 = \mathbf{0.74\text{¢}}$ (**`2.48¢` total fees** — or **`2.97¢`** if `feeRate = 0.05`!). Your "risk-free arbitrage" is an instant **`-0.48¢` to `-0.97¢` guaranteed loss**! (`StaticGapNullStrategy` in `edge_finder/strategies.py` demonstrates this exact trap.)

---

## 2. Why 95% of Student Backtests Lie (And Our 5 Fixes)

| Classic Student Bug | Why It Lies | How `MFAMS-Edge-Finder` Fixes It |
|---|---|---|
| **1. Separate Pandas Backtest vs. Live Script** | A Pandas script easily leaks future prices (`df.shift(-1)`) or skips fee rounding. | **`UnifiedEventBus` (`bus.py`)**: Historical ticks and live WebSockets run through the *exact same* `on_event()` handler (`Live == Replay`). |
| **2. Sensor Timestamp Lookahead** | Airport sensors measure weather at `:53`, while FAA/NWS wires publish at `:58`. Using `:53` fakes 5 minutes of time travel. | **`TelemetryEvent` (`models.py`)**: Enforces `published_ts_ms >= observed_ts_ms` and sorts strictly by arrival `recv_ns`. |
| **3. "Price Touched My Bid = Instant Fill"** | If 300 contracts sit ahead of your 20-contract order and 50 trade, you get **0 fills**. Worse, you *always* fill when breaking news crashes price straight through your bid! | **`SimulatedBroker` (`maker_sim.py`)**: Models exact FIFO `queue_ahead_contracts`, `50–100ms` cancel wire-flight exposure, and logs **`+10s` / `+5m` markouts** (if mid-price drops right after your buy fills, sharp flow just picked you off!). |
| **4. 1-Minute Bars & 10Hz TWAP Corruption** | 1-minute candlesticks hide intra-minute sweeps; raw 10Hz ticks overcount a 60-second 1Hz settlement window by `10x`! | **`FidelityTier` (`models.py`)** blocks `BAR_1M_SYNTH` from maker strategies, and **`Pod5` / `Btc15mExactKernelPricer`** deduplicate ticks into **1Hz integer-second buckets (`ts_ns // 1_000_000_000`)**. |
| **5. Ignoring Locked Cash (`Velocity`)** | Holding a `96¢` contract 14 days for `4¢` starves daily `4%–5%` edge trades. | **`PortfolioLedger` (`storage.py`)** + **`RiskGuardian.scan_99c_exit_opportunities`** stage **`SELL @ 99¢`** early exits to recycle cash immediately. |

---

## 3. Plain-English Guide to Every Alpha Engine

### 3.1 Niche Prediction-Market Pods 1–4 (`pod_runners.py` + `niche_exploits.py`)
- **Pod 1 — Partially-Observed Counters & Rotten Tomatoes (`DiurnalHawkesCounterPricer`, `RottenTomatoesNowcaster`)**:
  - On weekly TSA passengers (`KXTSA`) or social post counts (`XTracker`), half the week has already happened! Once running counts pass `121`, the `100–119` bracket has **exact `0.00%` probability**, yet stale brackets still trade—letting us sweep dead `NO`s and model remaining arrivals with a self-exciting Hawkes process.
  - On Rotten Tomatoes (`KXRT`), friendly early festival critics inflate scores (`95%` Fresh) before hundreds of wide-release critics drag scores down. `RottenTomatoesNowcaster` models exact Beta-Binomial dilution plus Kalshi's strict `Above K` (`>= K+1`) vs. Polymarket's inclusive `K+` (`>= K`) 1-point boundary wedge.
- **Pod 2 — Early-Season College Basketball & Late-Game Fade (`Pod2NcaabPortalMakerStrategy`)**:
  - Early-season NCAA rosters change dramatically via the transfer portal while sticky preseason priors lag; we blend player-transfer ratings with prior-free ratings and quote two-sided passive orders in **Logit (log-odds) space** (`LogitAvellanedaStoikovMaker`):
    $$x = \ln\!\left(\frac{p}{1 - p}\right) \implies \frac{dp}{dx} = p(1 - p)$$
    By Calc 1 chain rule, a uniform cushion in $x$ automatically gives a wide `~2.5¢` spread near `50¢` and a tight `~0.5¢` spread near `5¢` or `95¢`!
  - In the final 10 minutes of close games, **Moshrefi (`arXiv:2607.14430`)** proves across `~23M` Kalshi trades that losing favorite-holders panic-hedge by overpaying for underdog insurance (`Prelec` distortion), letting patient makers sell `NO` into emotional demand.
- **Pod 3 — Corporate Earnings Mention Markets (`EarningsMentionHazardEngine`)**:
  - Retail livestreamers bid up buzzwords (`"AI"`, `"tariff"`, `"recession"`), creating a documented **`+8.7%` edge (`6.70` Sharpe, `$40,469` simulated PnL, `63.9%` win rate)** in `DanMcInerney/kalshi-analysis`. Combining market priors with LLM transcript context (`MixMCP`, `arXiv:2602.21229`), tracking steep silence decay as Prepared Remarks pass without the word, and enforcing strict morphology regexes (`"inflationary" != "inflation"`, `"Warner Brothers" != "Warner Bros"`) avoids speech-to-text traps.
- **Pod 4 — Airport Weather Physics (`AsosRunningMaxWeatherEngine`)**:
  - Public 5-minute NWS web feeds apply a `°F -> °C -> round -> °F` (`F-C-F`) conversion where both `69°F` and `70°F` print as `70°F`, while official 6-hour **`METAR` `1sTTT`** remarks and **`DSM`** bulletins expose true integer highs (`Le 2026`, `arXiv:2602.19520`, weather calibration slope `0.69–0.97`). Once the confirmed daytime max hits `72°F`, every `< 72°F` bracket is dead (`0.00%`).

### 3.1b Pod 6 — `$100`-Viable `$0`-Maker-Fee Alt-Data Niches & Closed-Loop Queue-Hazard Shield (`Pod6AltDataAndCliffMaker`, `P1-14..P1-24`)
- **Why `$100` Canary Accounts Need `C ≡ 0 (mod 4)` & `M = 0` Series (`kalshi_macro_sports_niches.py`, `kalshi_zero_fee_altdata.py`)**:
  - On standard `M = 1` Kalshi contracts, maker fees use `ceil_0.01(0.0175 * C * P * (1 - P))` cents—meaning a `1`-contract order at `50¢` rounds `0.4375¢` up to a full `1.00¢` (`4x` effective fee penalty!), whereas quoting in multiples of **4 contracts (`4, 8, 12, ...`)** or trading **`$0`-maker-fee (`M = 0`) alt-data series** (`KXMORTGAGE` Freddie Mac Wed lock close, `KXAAAGAS` GasBuddy `14h` rack lead, `KXBILLBOARD` Luminate lag, `KXHURCAT` NOAA `5-kt` half-up lattice, `KXEIACRUDEW` Tue API inventories, `KXMEASLES`, and `KXSPACEXSTARSHIP` / `KXTARIFFREVENUE` Treasury `4pm` `DTS`) eliminates cent-rounding bleed completely.
- **Closed-Loop Fused Bitset Queue-Hazard Shield (`FastDeciCentBook.evaluate_queue_hazard_ev`)**:
  - Before `Pod6AltDataAndCliffMaker` (or `LipQueueShieldedMakerStrategy`) posts a passive `post_only` order, it scans the Rust `[u64; 157]` order-book bitset in `< 75 ns` to count exact rival contracts resting ahead and scores Inverse-Gaussian fill probability vs. `VPIN` toxic sweep share. If top-of-book net EV turns `<= 0¢`, the pod automatically tests a **`1¢` passive retreat at `50%` `mod 4` clip size** behind top-of-book cannon fodder—adopting the safer level if net EV turns positive, or canceling immediately (`POD6_QUEUE_HAZARD_SHIELD`) if `VPIN` toxicity makes even the retreated level negative-EV!

### 3.2 Pod 5 — 15-Minute Crypto (`Kalshi KXBTC15M` vs. `Polymarket 15m`)
*Quick glossary*: **Spot** = real-time BTC on Coinbase/Kraken; **Perp** = leveraged perpetual futures; **`TWAP`** = simple average over time; **`BRTI`** = CF Benchmarks 1-second Bitcoin Real-Time Index.
1. **Why Taker Latency Sniping Dies**: At `50¢`, Polymarket's `0.05` 15m crypto taker fee costs `1.25¢` and Kalshi's `0.07` costs `1.75¢`. Spot-to-CLOB latency edges are smaller than `1.25¢`, so naive takers bleed out (`MACRO_MAINLINE_TAKER_VS_SIG` / naive taker profile).
2. **Why `15m` Beats `5m` (`arXiv:2606.31675`)**: Dai, Jia & Yu (2026) analyzed `~16,000` Polymarket **5-minute** BTC contracts and found `~$8.2M` extracted from retail via final-10s Binance spot-push manipulation and post-settlement reversals—whereas **manipulation is largely absent in 15-minute contracts** because sustaining spot distortion across 15m/TWAP horizons is far costlier.
3. **Kalshi (`KXBTC15M`) vs. Polymarket 15m (`Btc15mExactKernelPricer`)**:
   - **Minutes 0–6**: Coin-flip fee trap—skip unless extreme dislocation!
   - **Minutes 8–14**: Quote **passively** (`$0` Polymarket maker fee + daily USDC Maker Rebates, or Kalshi low/zero maker fee + LIP), pricing with **Realized Bipower Variation (`RBV`)** (separates calm continuous volatility from past jumps), **Stoikov Microprice** (spot + perp order-book imbalance), and **Kim & Hansen's `:00/:15/:30/:45` Quarter-Hour Multiplier (`arXiv:2607.09426`)**.
   - **Final 60s BRTI TWAP (`3x` Variance Drop)**: Kalshi `KXBTC15M` settles on the average of **60 consecutive 1Hz BRTI prints** (Polymarket 15m uses Chainlink streams). Averaging a random walk over 60 seconds cuts remaining variance by **`~3x`** (`~20.5/60`). Once `>= 38` 1Hz prints lock in above strike, retail panic during a 5-second perp wick lets us buy discounted `YES` (`TwapPartialSumLockInEngine`).

### 3.3 Parlays & Multi-Leg Combos (`edge_finder/parlay_pricer.py`)
Students lose huge amounts of money on parlays for two mathematical reasons:
1. **Compounding Vig**: If each leg costs a `4%` spread/fee (`v = 0.04`), a 4-leg independent parlay retains only $(1 - 0.04)^4 = 84.9\%$ of fair value (`15.1%` structural drag!). On `~23M` Kalshi sports trades, **Moshrefi (`arXiv:2607.14430`)** proves cross-game combos are **systematically overpriced geometrically as leg count grows**.
2. **Correlation vs. Naive Multiplication (`p1 * p2`)**: Multiplying $P(A) \cdot P(B)$ assumes the legs are unrelated! If Leg A (*"QB throws > 275 yds"*, $p_1 = 0.60$) and Leg B (*"Team wins"*, $p_2 = 0.55$) move together ($\rho > 0$), true joint probability can be much higher than $0.60 \times 0.55 = 33\%$.
   - **Fréchet–Hoeffding Sanity Bounds**: Regardless of model, any joint probability MUST lie inside $[\max(0, \sum p_i - (k-1)),\; \min_i p_i]$ (`[15%, 55%]` here).
   - **Gaussian vs. Student-$t$ Copula (`ParlayCorrelationPricer`)**: A Gaussian copula models linear correlation $\rho$, but assigns **zero tail dependence** ($\lambda_U = \lambda_L = 0$) to extreme joint blowouts. A **Student-$t$ copula** ($\nu = 5$) captures simultaneous tail events—letting you spot mispriced correlated parlays *and* quote `NO` on overpriced cross-game combos as a **Kalshi Combo Maker** (`0.035 * p * (1-p)` minus ~25% **CLIFF** rebate via `FeeEngine.kalshi_combo_maker_fee_usd`).

### 3.4 Spillover to CME Micro-Futures, 0DTE Options & Stock Equities (`crypto_futures_equities.py`, `equities_spillover.py`, `compounding_sim.py`)
Why doesn't a student with a `$100` personal canary or `$2,500` pod start in US stocks or CME futures?
- **FINRA `$25,000` Pattern Day Trader (`PDT`) Rule & the 2026 `Reg Notice 26-10` Transition**: Historically, US margin equity accounts below `$25,000` were restricted to **3 day trades per 5 business days** (`$125,000` for Portfolio Margin). Under SEC Release `34-105226` (`SR-FINRA-2025-017` / Regulatory Notice `26-10`, effective **June 4, 2026**), FINRA is replacing the `$25,000` / 4-in-5 count with real-time risk-based intraday margin—**but** brokers have an **18-month phase-in through October 20, 2027** and may keep house minimums. Therefore, `ShortHorizonCompoundingOptimizer` (`compounding_sim.py`) conservatively defaults to `enforce_pdt_gate=True` (`$25,000` gate), while letting you flip `enforce_pdt_gate=False` to model a relaxed `$5,000` defined-risk options pool (`EQUITY_EARNINGS_VRP_PEAD`: Defined-Risk Earnings Iron Butterflies from `Bali, Kelly & Mörke 2026, NBER 35500` `-5.14%/mo` + Low-Coverage `PEAD`).
- **Grossman–Zhou Drawdown Throttle & Kyle-Cap Waterfall (`compounding_sim.py`)**: Imagine driving with an automatic speed limiter as fog gets thicker. `ShortHorizonCompoundingOptimizer` keeps Quarter-Kelly (`kappa = 0.25`) at full speed when you are at an all-time equity high, **shrinks your stake linearly** as drawdown approaches your `20%` pain limit (halting completely at `20%`), and routes capital through a two-pass waterfall so once niche Kalshi boards saturate at their **`$28,000`** Kyle ceiling, overflow spills cleanly into deeper crypto, equity, and futures pools.
- **CME Micro Futures (`MES`, `MNQ`, `MBT`, `ZQ` — `FuturesOfiAndBasisEngine`)**: Futures are exempt from equity PDT, *but* `BankrollTierComparisonEngine` gates `CME_MICRO_FUTURES_OFI` at **`$5,000`** minimum operating capital and `CASH_AND_CARRY_BASIS` at **`$15,000`** (`CROSS_ASSET_PLAYBOOKS` uses a **`$10,000`** practical multi-contract variation-margin buffer, and `0ms` CME Aurora BBO scalping is dominated by HFT per `Takahashi 2025`). At `$15,000–$100,000+`, multi-level `OFI` around `:00/:15/:30/:45` rebalances and **Cash-and-Carry Basis** (`buy Spot + short Future`, earning `>= +400 bps` net over T-bills) scale cleanly up to millions.
- **Equities, 0DTE Gamma & Intraday Spillover (`EquitiesAnd0dteSpilloverEngine` in `equities_spillover.py`)**: Adds four live cross-market bridges: (1) pricing Kalshi **`KXINX`** against S&P 500 **`SPXW` 0DTE vertical call spreads** via Breeden–Litzenberger while banning passive maker quoting whenever dealer gamma (`GEX`) flips negative (pro-cyclical cascades), (2) decomposing **overnight vs. intraday** stock returns (`Lou, Polk & Skouras 2019`) to fade overextended opening gaps, (3) sizing **`MES` / `MNQ` / `MBT` 5-minute Opening Range Breakouts (`ORB`)** strictly gated by `RVOL >= 100%` and `0.10 * ATR` stops (`Zarattini, Barbon & Aziz 2024`), and (4) mapping Kalshi **`KXFED` / macro** shocks onto **`TLT`, `KRE`, `IWM`, and `SMH`** sector ETFs.

---

## 4. Adverse Selection & How a Student Team Beats SIG

### Why Getting Filled Immediately on a Limit Order Often Means You Lost Money
Suppose you post a resting limit order: *"Buy `YES` at `50¢`."* Five minutes later, breaking injury news drops the fair value to `35¢`. Who fills your `50¢` bid? Not a friendly casual trader—a fast institutional bot like **Susquehanna (`SIG`)** instantly slams your stale `50¢` bid before your `50–100ms` cancel message reaches the server!
- **The Free-Option Trap (`Glosten & Milgrom 1985`, `Copeland & Galai 1983`)**: Every resting limit order is a **free short-dated option sold to faster traders**. When news is quiet, you wait in queue; when toxic news hits, you get 100% filled at the worst possible price (`SimulatedBroker` measures this via **`+10s` / `+5m` markouts** and `VPIN` toxicity).

### The 4-Rule Student Survival Playbook
1. **Exploit Grossman–Stiglitz Economics (`meta_allocator.py`)**: An institutional SIG/Citadel desk costs **`$500,000–$1,500,000+/yr`** (`$300k/yr` conservative floor in code). If a niche board (TSA counters, Rotten Tomatoes dilution, ASOS airport highs, earnings mention `NO`s) only holds **`$80,000/yr`** of total profit, SIG *mathematically cannot afford* to staff engineers on it.
2. **Never Fight `<100ms` Latency Wars**: Skip CPI/FOMC `0ms` wire sniping (`meta_allocator.py`: `S10_MACRO_BLS_WIRE_TAKER`) and mainline NBA/NFL cross-venue taker arb (`S9_MAINLINE_NBA_TAKER_ARB` / `MACRO_MAINLINE_TAKER_VS_SIG`).
3. **Protect Every Passive Quote**: Always use `post_only=True`, widen/pull quotes inside `0.75¢` amend hysteresis and `<= 120s` NTM `[35¢, 65¢]` pin windows, and bind Kalshi server-side **`order_groups`** (`15s` rolling fill brake cancelling quotes in `<1ms` on the exchange itself).
4. **Watch `+10s / +5m` Markouts**: If your passive fills consistently lose value 10 seconds later, widen spread or move to a slower niche pod.

---

## 5. Optimal Starting Strategy, 3-Tranche Pool & 15 Worked Examples

### 5.1 What Strategy Should You Actually Start With?
- **At `$100–$749` Personal Canary**: Start with **`Pod6AltDataAndCliffMaker` (`P1-14..P1-24` `$0`-maker-fee Kalshi alt-data & rounding-cliff niches)** using strict `C ≡ 0 (mod 4)` clips (`4` or `8` contracts, `$2` max per market) via `python run_cockpit.py kalshi-niches --bankroll-usd 100` and `altdata-niches --bankroll-usd 100`.
- **At `$750–$95,000` Multi-Pod Pool**: Start with **`KALSHI_NICHE_MAKER`** *(Prediction-Market Niche Maker / Calibration across Kalshi Pods 1, 3, 2, and 6)*, complemented by **`CRYPTO_15M_MAKER_TWAP`** (`#2` at `$2.5k` & `$15k`), **`WEATHER_ASOS_EMOS`** (`#3`), and **`PARLAY_COMBO_NEGRISK`** (`#4` at `$2.5k`):
- Accessible at **`$750–$2,500`** with **zero PDT restrictions**, lowest SIG exposure (`LOW_UNCROWDED`), highest per-turn net edge (`+478.43 bps` at `$2.5k`, `+470.60 bps` at `$15k`, `+453.00 bps` at `$100k` model-calibrated), and fast `99¢` cash recycling.
- It remains `#1` across all bankrolls up to `~$95,000`. As your pool grows through `$15,000` and `$100,000`, `KALSHI_NICHE_MAKER` saturates at its **`$28,000` Kyle depth ceiling**—so a smart allocator fills that `$28,000` core first and routes the remaining **`$37,000`** deployable overflow into newly PDT-unlocked **`EQUITY_EARNINGS_VRP_PEAD`** (`$25k+` PDT, `$500k` cap, `#1` standalone whole-pool CAGR at `$100k`), **`CRYPTO_15M_MAKER_TWAP`** (`$45k` cap), **`CME_MICRO_FUTURES_OFI`** (`$5k+` engine gate / `$10k+` practical buffer, `$1.5M` cap), and **`CASH_AND_CARRY_BASIS`** (`$15k+`, `$2.5M` cap).

### 5.2 Risk Firewall & Corrected 3-Tranche Liquidity Pool (`risk_guardian.py`, `liquidity_pool.py`)
1. **Quarter-Kelly (`kappa = 0.25`) + Baker–McHale Shrinkage**: Cuts 50%-drawdown probability from `50%` (Full Kelly) down to `0.78%`.
2. **Hard Firewall (`RiskLimits`)**: `2.0%` max per market, `6.0%` max correlated slate, `$250` max single order, `3.0%` daily drawdown stop, `<= 120s` NTM `[35¢, 65¢]` pin pull, and `SELL @ 99¢` auto-recycling.
3. **Corrected 3-Tranche Pool Formula (`LiquidityPoolArchitect.compute_tranches`)**:
   - **Tranche C — Untouched Drawdown Reserve (`30%–55%`, `30%` floor)**: Defined by $\text{Tranche C} = \min(0.55W,\; \max(0.30W,\; 1.5 \times \text{MDD}_{99}))$. *(For example, if `MDD_99 = 24%`, Tranche C rises to `36%`; at the `30%` floor, `70%` of the pool is deployable.)*
   - That deployable `70%` splits `(1 + 0.25) : 0.55` (`1.25 : 0.55`):
     - **Tranche A (`~48.6%` of total pool at floor)**: Active positions + resting `post_only` margin (`70% * 1.25 / 1.80 = 48.61%`).
     - **Tranche B (`~21.4%` of total pool at floor)**: `<2h` intraday burst & settlement clearing buffer (`70% * 0.55 / 1.80 = 21.39%`).
   - *(Model assumption note: `LiquidityPoolArchitect` estimates dual-venue unmerged Kalshi+Polymarket float requires `2.16x–2.35x` capital vs. single-venue Kalshi netting + `99¢` exits.)*

### 5.3 Bankroll-Tier Comparison Table *(Calibrated Model Assumptions)*
> **Important Note**: Every ID, edge component (`bps`), saturation-scaled slippage (`base_slippage_bps * (1 + 1.5 * deployable / cap)`), monthly return, CAGR, and analytical `MDD_95`/`MDD_99` below matches `BankrollTierComparisonEngine` (`edge_finder/crypto_futures_equities.py:950–1244`) 1-to-1 (**calibrated model assumptions**, not guaranteed returns). *(Note: `DEFAULT_BANKROLL_TIERS[0]` marks `futures_margin_eligible=True` at `$2.5k` while `required_pool_usd` gates `CME_MICRO_FUTURES_OFI` at `$5k` and `CASH_AND_CARRY_BASIS` at `$15k`; `recommend_starting_strategy(w)` additionally enforces `futures_margin_eligible = (w >= 5_000)`.)* For dynamic multi-pod capital splitting across Kyle depth ceilings (`$28k` Kalshi cap + automatic overflow) and toggling the 2026 FINRA Reg Notice `26-10` intraday-margin transition (`enforce_pdt_gate`), see `ShortHorizonCompoundingOptimizer` (`edge_finder/compounding_sim.py`, Examples `10.`–`11.` below).

| Tier ($W$) | Canonical Strategy ID | Elig. (Rank) | Deployable | Gross (bps) | Fee (bps) | Half-Sprd (bps) | Slip (bps) | AS (bps) | **Net Edge (bps)** | **Mo. Ret** | **CAGR** | **MDD_95 / MDD_99** | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`$2,500`** | `KALSHI_NICHE_MAKER` *(Opt #1)* | YES (`#1`) | `$1,625` | 620.00 | 45.00 | 35.00 | 19.57 | 42.00 | **+478.43** | **+5.42%** | **+88.30%** | 23.27% / 33.45% | **#1 Best Start** |
| **`$2,500`** | `CRYPTO_15M_MAKER_TWAP` | YES (`#2`) | `$1,625` | 440.00 | 20.00 | 25.00 | 21.08 | 65.00 | **+308.92** | **+3.34%** | **+48.35%** | 23.27% / 33.45% | **#2** Min 8–14 TWAP |
| **`$2,500`** | `WEATHER_ASOS_EMOS` | YES (`#3`) | `$1,625` | 540.00 | 55.00 | 40.00 | 24.44 | 38.00 | **+382.56** | **+2.55%** | **+35.34%** | 23.27% / 33.45% | **#3** ASOS METAR |
| **`$2,500`** | `PARLAY_COMBO_NEGRISK` | YES (`#4`) | `$1,625` | 480.00 | 50.00 | 45.00 | 32.09 | 75.00 | **+277.91** | **+1.09%** | **+13.85%** | 23.27% / 33.45% | **#4** Copula / NegRisk |
| **`$2,500`** | `EQUITY_EARNINGS_VRP_PEAD` | LOCK | `$0` | 780.00 | 18.00 | 45.00 | 35.00 | 40.00 | **+642.00** | 0.00% | 0.00% | 0.00% / 0.00% | **LOCKED** (`<$25k` PDT) |
| **`$2,500`** | `CASH_AND_CARRY_BASIS` | LOCK | `$0` | 185.00 | 8.00 | 6.00 | 8.00 | 6.00 | **+157.00** | 0.00% | 0.00% | 0.00% / 0.00% | **LOCKED** (`<$15k` Pool) |
| **`$2,500`** | `CME_MICRO_FUTURES_OFI` | LOCK | `$0` | 125.00 | 6.00 | 10.00 | 9.00 | 18.00 | **+82.00** | 0.00% | 0.00% | 0.00% / 0.00% | **LOCKED** (`<$5k` Margin) |
| **`$2,500`** | `MACRO_MAINLINE_TAKER_VS_SIG` | AVOID | `$0` | 220.00 | 175.00 | 50.00 | 40.00 | 125.00 | **-170.00** | 0.00% | 0.00% | 0.00% / 0.00% | **KILL ZONE** (vs SIG) |
| **`$15,000`** | `KALSHI_NICHE_MAKER` *(Opt #1)* | YES (`#1`) | `$9,750` | 620.00 | 45.00 | 35.00 | 27.40 | 42.00 | **+470.60** | **+5.24%** | **+84.47%** | 23.27% / 33.45% | **#1 Sweet Spot** |
| **`$15,000`** | `CRYPTO_15M_MAKER_TWAP` | YES (`#2`) | `$9,750` | 440.00 | 20.00 | 25.00 | 26.50 | 65.00 | **+303.50** | **+3.22%** | **+46.33%** | 23.27% / 33.45% | **#2** Complement |
| **`$15,000`** | `WEATHER_ASOS_EMOS` | YES (`#3`) | `$9,750` | 540.00 | 55.00 | 40.00 | 36.62 | 38.00 | **+370.38** | **+2.39%** | **+32.80%** | 23.27% / 33.45% | **#3** ASOS METAR |
| **`$15,000`** | `CME_MICRO_FUTURES_OFI` | YES (`#4`) | `$9,750` | 125.00 | 6.00 | 10.00 | 9.09 | 18.00 | **+81.91** | **+1.10%** | **+13.99%** | 19.79% / 28.75% | **#4** Unlocked (`>=$5k`) |
| **`$15,000`** | `PARLAY_COMBO_NEGRISK` | YES (`#5`) | `$9,750` | 480.00 | 50.00 | 45.00 | 42.54 | 75.00 | **+267.46** | **+1.01%** | **+12.77%** | 23.27% / 33.45% | **#5** Copula RFQ |
| **`$15,000`** | `CASH_AND_CARRY_BASIS` | YES (`#6`) | `$9,750` | 185.00 | 8.00 | 6.00 | 8.05 | 6.00 | **+156.95** | **+0.50%** | **+6.23%** | 3.78% / 5.74% | **#6** Delta-Neutral |
| **`$15,000`** | `EQUITY_EARNINGS_VRP_PEAD` | LOCK | `$0` | 780.00 | 18.00 | 45.00 | 35.00 | 40.00 | **+642.00** | 0.00% | 0.00% | 0.00% / 0.00% | **LOCKED** (`<$25k` PDT) |
| **`$15,000`** | `MACRO_MAINLINE_TAKER_VS_SIG` | AVOID | `$0` | 220.00 | 175.00 | 50.00 | 40.00 | 125.00 | **-170.00** | 0.00% | 0.00% | 0.00% / 0.00% | **KILL ZONE** (vs SIG) |
| **`$100,000`** | `EQUITY_EARNINGS_VRP_PEAD` | YES (`#1`) | `$65,000` | 780.00 | 18.00 | 45.00 | 41.83 | 40.00 | **+635.17** | **+2.28%** | **+31.14%** | 23.27% / 33.45% | **#1** Scale (`>=$25k` PDT) |
| **`$100,000`** | `KALSHI_NICHE_MAKER` *(Cap)* | YES (`#2`) | `$28,000` | 620.00 | 45.00 | 35.00 | 45.00 | 42.00 | **+453.00** | **+2.16%** | **+29.27%** | 10.30% / 15.38% | **#2** Cap `$28k`; spill `$37k` |
| **`$100,000`** | `CRYPTO_15M_MAKER_TWAP` *(Cap)* | YES (`#3`) | `$45,000` | 440.00 | 20.00 | 25.00 | 50.00 | 65.00 | **+280.00** | **+1.94%** | **+25.91%** | 16.35% / 24.00% | **#3** Cap `$45k` |
| **`$100,000`** | `CME_MICRO_FUTURES_OFI` | YES (`#4`) | `$65,000` | 125.00 | 6.00 | 10.00 | 9.58 | 18.00 | **+81.42** | **+1.09%** | **+13.89%** | 19.90% / 28.91% | **#4** Deep `$1.5M` cap |
| **`$100,000`** | `WEATHER_ASOS_EMOS` *(Cap)* | YES (`#5`) | `$22,000` | 540.00 | 55.00 | 40.00 | 55.00 | 38.00 | **+352.00** | **+0.77%** | **+9.61%** | 8.12% / 12.21% | **#5** Cap `$22k` |
| **`$100,000`** | `CASH_AND_CARRY_BASIS` | YES (`#6`) | `$65,000` | 185.00 | 8.00 | 6.00 | 8.31 | 6.00 | **+156.69** | **+0.50%** | **+6.22%** | 3.78% / 5.75% | **#6** Deep `$2.5M` cap |
| **`$100,000`** | `PARLAY_COMBO_NEGRISK` *(Cap)* | YES (`#7`) | `$35,000` | 480.00 | 50.00 | 45.00 | 75.00 | 75.00 | **+235.00** | **+0.43%** | **+5.34%** | 12.81% / 19.00% | **#7** Cap `$35k` |
| **`$100,000`** | `MACRO_MAINLINE_TAKER_VS_SIG` | AVOID | `$0` | 220.00 | 175.00 | 50.00 | 40.00 | 125.00 | **-170.00** | 0.00% | 0.00% | 0.00% / 0.00% | **KILL ZONE** (`-230` @ sat.) |

### 5.4 Five Concrete Worked Numerical Examples

1. **Example 1 (`$100` 15-Minute Crypto Trade — Why Taker Sniping Fails vs. Maker + Rebate)**:
   - Trade: `200` YES contracts at `P = $0.50` (`$100.00` notional outlay).
   - **Naive Taker (Polymarket 15m `feeRate = 0.05`; same trap as `MACRO_MAINLINE_TAKER_VS_SIG`)**: Signal has `p_true = 0.508` (`+0.8¢/contract` = `+$1.60` gross = `+160 bps`). Taker pays `200 * 0.05 * 0.50 * 0.50 = $2.50` fee (`250 bps`), crosses `0.5¢` half-spread (`$1.00` = `100 bps`), plus `$0.20` slippage (`20 bps`) and `$0.80` adverse selection (`80 bps`). **Net PnL = `+$1.60 - $2.50 - $1.00 - $0.20 - $0.80 = -$2.90` (`-290 bps`)**! *(On Kalshi `0.07` taker, fee is `$3.50`, making Net PnL `-$3.90`.)*
   - **Patient Maker (`CRYPTO_15M_MAKER_TWAP`, Minutes 8–14 single-trade illustration)**: Quotes passively at `$0.50` when `p_true = 0.5155` (`+1.55¢/contract` = `+$3.10` gross = `+310 bps`). Pays `$0` maker fee and earns `+$0.10` USDC rebate (`-10 bps` fee drag), `$0` spread cross, `$0.15` slippage (`15 bps`), and `$0.65` adverse selection (`65 bps`). **Net PnL = `+$3.10 + $0.10 - $0.15 - $0.65 = +$2.40` (`+240 bps`)**! *(In `BankrollTierComparisonEngine`, the blended Kalshi/Polymarket `CRYPTO_15M_MAKER_TWAP` template requires a `$1,000` pool and yields `+308.92 bps` net at `$2,500`.)*

2. **Example 2 (`$2,500` Small Retail Starter — `KALSHI_NICHE_MAKER` #1)**:
   - **Pool Split**: `$875` (`35%`) untouched reserve, `$1,625` (`65%`) working pool, `$50` (`2%`) max per market, `$150` (`6%`) max correlated slate, `$75` (`3%`) daily stop. *(Reserve note: `$875` / `35%` exceeds `LiquidityPoolArchitect`'s `30%` minimum `Tranche C` floor—which applies when portfolio `MDD_99 <= 20%`, e.g., `1.5 * 16% = 24%`—whereas standalone single-strategy `KALSHI_NICHE_MAKER` `MDD_99 = 33.45%` pushes `Tranche C` toward its `55%` cap (`1.5 * 33.45% = 50.18%`) unless diversified across uncorrelated pods.)*
   - **Trade (`Pod 3` Earnings `NO`-Maker + `MixMCP`)**: Retail bids a buzzword `YES` contract to `42¢` (`NO = 58¢`). Model estimates `P(NO) = 61.60%` (`+3.596¢/contract` on `$0.58` = `+620.00 bps` gross). Resting `BUY NO @ 58¢` for `86` contracts (`$49.88 <= $50` cap) gives `+$3.09` gross (`+620.00 bps`, `$3.0926` unrounded) minus `$0.22` fee (`45.00 bps`, `$0.2245`) minus `$0.17` half-spread (`35.00 bps`, `$0.1746`) minus `$0.10` capacity-scaled slippage (`19.57 bps`, `$0.0976`) minus `$0.21` adverse selection (`42.00 bps`, `$0.2095`) = **`+$2.39` net expected profit (`+478.43 bps`, `$2.3864` unrounded)**—both rounded components and exact unrounded net round cleanly to `+$2.39`! Over `240` turns/yr (`20/mo`) at `9.23%` Quarter-Kelly of `$1,625` (`$149.97` across ~3 concurrent events), `BankrollTierComparisonEngine` projects **`+5.42%/mo` (`+88.30% CAGR`)**.

3. **Example 3 (`$15,000` Mid-Size Pod + Correlated Parlay Copula & Combo Fee Math)**:
   - **Pool Split**: `$5,250` (`35%`) reserve, `$9,750` (`65%`) deployable (`$300` market cap, `$900` slate cap, `$450` daily stop), allocated across `KALSHI_NICHE_MAKER` (`$5,250`, `+470.60 bps` at `$15k`), `CRYPTO_15M_MAKER_TWAP` (`$2,750`, `+303.50 bps`), and `PARLAY_COMBO_NEGRISK` (`$1,750`, `+267.46 bps`), with `WEATHER_ASOS_EMOS`, `CME_MICRO_FUTURES_OFI` (`$5k` floor), and `CASH_AND_CARRY_BASIS` (`$15k` floor) also unlocked.
   - **Parlay Copula Calculation**: Leg A (`P(A) = 0.60`), Leg B (`P(B) = 0.55`). Independent product gives `0.60 * 0.55 = 33.00%`. Fréchet–Hoeffding bounds are `[max(0, 0.60+0.55-1), min(0.60, 0.55)] = [15.00%, 55.00%]`. With positive latent correlation $\rho = 0.35$, exact Gaussian copula gives **`38.49%`** (`+5.49¢` above naive product!), and Student-$t$ ($\nu=5$) adds symmetric tail dependence (`~38.9%–39.2%`). Conversely, quoting `NO` on an overpriced cross-game combo (`63.6¢` `NO` vs. fair `67.0¢`) pays Kalshi's `50%` combo maker fee `0.035 * 0.636 * 0.364 = 0.81¢` minus `~0.20¢` CLIFF leg rebate = **`0.61¢` (`~96 bps`)** net fee.

4. **Example 4 (`$100,000` Larger Pool Spillover — Niche Saturation to `EQUITY_EARNINGS_VRP_PEAD`, `CRYPTO_15M_MAKER_TWAP` & Futures)**:
   - **Pool Split**: `$35,000` (`35%`) reserve, `$65,000` (`65%`) deployable (`$2,000` market cap, `$6,000` slate cap, `$3,000` daily stop).
   - **Mandatory Spillover**: `KALSHI_NICHE_MAKER` saturates at its `$28,000` Kyle ceiling (`+453.00 bps` net; `8.74% * $28,000 = $2,447.20` avg stake × `240` turns × `4.53%` `≈ $26,606/yr`, or `29.27%` standalone whole-pool CAGR). Because `$100k >= $25k` FINRA PDT and `>= $15k` futures basis floors, the remaining `$37,000` deployable capital spills into newly unlocked **`EQUITY_EARNINGS_VRP_PEAD`** (`$20,000` active: `11.00% * $20,000 = $2,200` max-loss per Iron Fly × `65` turns × `6.3517%` `≈ $9,083/yr`; `#1` standalone whole-pool CAGR `31.14%` at full `$65k` deployable), **`CRYPTO_15M_MAKER_TWAP`** (`$9,000` active: `6.06% * $9,000 = $545.40` × `320` × `2.80%` `≈ $4,887/yr`), and **`CME_MICRO_FUTURES_OFI`** (`$8,000` active: `12.00% * $8,000 = $960` × `220` × `0.8142%` `≈ $1,720/yr`; or delta-neutral `CASH_AND_CARRY_BASIS` `≈ $752/yr` at `3.78%/5.75%` MDD).

5. **Example 5 (`99¢` Pre-Settlement Recycling vs. Holding to Payout)**:
   - Holding `1,000` ITM `YES` contracts worth `$0.99` (`$990` cash value vs. `$1,000` payout in `2.0` days) ties up `$990` for `$10` (`+1.01%` gross) while exposed to dispute/delay risk (`Gebele & Matthes 2026`). Selling passively at `99¢` frees `$990` immediately to re-deploy into `KALSHI_NICHE_MAKER` (`+478.43 bps` at `$2.5k` tier = **`+$47.36`** expected net over the same window)—beating bond carry by `~4.7x`!

### 5.5 Four Wave 2 Worked Numerical Examples (`0.00 bps` Code Parity)

6. **Example 6 (`VPIN` Flow Toxicity & Dynamic Logit Spread Multiplier — `VpinToxicityEngine`)**:
   - **Part A — Mental-Math Warm-Up (`classification_mode="direct_aggressor"`)**: When exchange feeds label every trade's aggressor side (`V_bar = 500`, `window_n = 5`), VPIN is pure integer arithmetic. Suppose 5 buckets have `(V_buy, V_sell)` taker splits `(450, 50)`, `(475, 25)`, `(350, 150)`, `(200, 300)`, `(115, 385)` $\implies$ exact imbalances `400 + 450 + 200 + 100 + 270 = 1,420`, giving `VPIN = 1,420 / 2,500 = 0.568000` (`56.80%`).
   - **Part B — Exact `build_default_toxicity_snapshot()` BVC Fixture (`classification_mode="bvc"`)**: When feeds omit taker side, `build_default_toxicity_snapshot()` runs `BVC` on 7 trades `(price_cents, size)`: `(50.0, 250)`, `(50.5, 250)`, `(51.5, 500)`, `(52.8, 625)`, `(53.2, 375)`, `(53.0, 500)`, `(52.4, 500)`. With $\bar{V} = 500$ (`window_n = 5`), `(52.8, 625)` fills Bucket 2 with `500` contracts and rolls `125` contracts into Bucket 3 (closed by `(53.2, 375)`), creating 6 completed buckets (`Bucket 0..5`). Over the trailing `5` buckets (`Bucket 1..5`), inter-bucket price changes are $\Delta P = [+1.0,\; +1.3,\; +0.4,\; -0.2,\; -0.6]$ cents:
     - Sample mean $\overline{\Delta P} = +0.38$, sample variance $= \frac{(0.62)^2 + (0.92)^2 + (0.02)^2 + (-0.58)^2 + (-0.98)^2}{5 - 1} = \frac{2.5280}{4} = 0.6320 \implies \sigma_{\Delta P} = \sqrt{0.6320} = \mathbf{0.794984}$.
     - Using Bulk Volume Classification $V_{\text{buy}} = 500 \cdot \Phi(\Delta P / \sigma_{\Delta P})$ and $|V_{\text{buy}} - V_{\text{sell}}| = 500 \cdot |2\Phi(z) - 1|$ (with exact 6-decimal `VpinBucket.imbalance` in parentheses):
       - Bucket 1 ($\Delta P = +1.0$, $z = +1.2579$): $\Phi = 0.8958 \implies V_{\text{buy}} = 447.89,\; |V_B - V_S| = 395.78$ (`395.783599` at 6 dec)
       - Bucket 2 ($\Delta P = +1.3$, $z = +1.6353$): $\Phi = 0.9490 \implies V_{\text{buy}} = 474.50,\; |V_B - V_S| = 449.00$ (`449.001933` at 6 dec)
       - Bucket 3 ($\Delta P = +0.4$, $z = +0.5032$): $\Phi = 0.6926 \implies V_{\text{buy}} = 346.29,\; |V_B - V_S| = 192.57$ (`192.572211` at 6 dec)
       - Bucket 4 ($\Delta P = -0.2$, $z = -0.2516$): $\Phi = 0.4007 \implies V_{\text{buy}} = 200.34,\; |V_B - V_S| = 99.32$ (`99.316098` at 6 dec)
       - Bucket 5 ($\Delta P = -0.6$, $z = -0.7547$): $\Phi = 0.2252 \implies V_{\text{buy}} = 112.60,\; |V_B - V_S| = 274.80$ (`274.795071` at 6 dec)
     - Sum of 6-decimal `VpinBucket.imbalance`: `395.783599 + 449.001933 + 192.572211 + 99.316098 + 274.795071 = 1,411.468912` (`1,411.47` at 2 decimals, matching `395.78 + 449.00 + 192.57 + 99.32 + 274.80 = 1,411.47`).
     - $\text{VPIN} = \frac{1{,}411.468912}{5 \times 500} = 0.564587565\ldots \implies \mathbf{0.5646}$ (`0.564588` at 6 decimals, matching `build_default_toxicity_snapshot()` and `VpinToxicityEngine.evaluate().vpin` to `0.00 bps`; $\ge 0.55 \implies$ **`"WIDEN_SPREADS"`**).
     - *Precision-Cliff Note*: Because `0.564587565` sits only `6.5e-8` above the 6-decimal rounding boundary `0.5645875`, hand-rounding $\sqrt{2}$ or $\Phi(z)$ can flip the 6th decimal to `0.564587` unless evaluated via exact `math.erf(delta_P / sqrt(1.264))`.
   - **Part C — Dynamic Logit Spread Widening**: At `vpin_cdf = 0.92` (`/api/toxicity` default):
     $$\text{spread\_multiplier} = \min\!\left(3.5,\; 1.0 + \max(0.0,\; (0.92 - 0.70) \times 5.0)\right) = \mathbf{2.10\times}$$
     Applied to a `48¢ / 52¢` quote centered at `50¢` ($\text{logit}(0.52) = \ln(13/12) = 0.080043$): multiplying log-odds half-spread by `2.10` gives $0.168090 \implies \text{sigmoid}(\pm 0.168090) = \mathbf{45.81\text{¢} / 54.19\text{¢}}$ (`8.38¢` wide vs. `4.00¢`). Once `vpin_cdf >= 0.95` (or `VPIN >= 0.70`), `VpinToxicityEngine` signals **`PULL_QUOTES`** and an armed `RiskGuardian(RiskLimits(vpin_guard_enabled=True))` cancels all resting `post_only` maker orders (`"VPIN_TOXIC_FLOW_PULL"`) while still allowing risk-reducing exits.

7. **Example 7 (`METAR` `T`-Group, `1snTTT` & NWS `F->C->F` Double-Rounding — `MetarAsosDecoder`)**:
   - Raw FAA/ICAO weather report (`live_oracles.py`):
     `METAR KORD 291951Z 24010KT 10SM FEW045 21/10 A3002 RMK AO2 SLP168 T02060100 10222`
   - **Step 1 — Main Body `21/10` Trap**: Federal Meteorological Handbook No. 1 (`FMH-1 Ch. 10`) rounds `20.6°C` to the warmer whole degree (`floor(20.6 + 0.5) = 21°C`), which naively converts to `21 * 1.8 + 32 = 69.8°F -> 70°F`.
   - **Step 2 — Exact `RMK` `T`-Group (`TsnTTTsnTTT`)**: Sign bit `0` means `+` (`1` means `-`, e.g., `T02440117` = `+24.4°C / +11.7°C`, `T10150100` = `-1.5°C / +10.0°C`). So `T02060100` = **`+20.6°C`** (`+10.0°C` dewpoint). Converting exactly gives `20.6 * 9/5 + 32 = 69.08°F` $\implies$ `round_half_up_int(69.08)` = **`69°F`** (not `70°F`!).
   - **Step 3 — NWS 5-Minute `F -> C -> F` Double-Rounding Illusion**: Public NWS 5-minute web feeds round `°F -> whole °C -> °F`:
     $$c_{\text{round}} = \lfloor \tfrac{5}{9}(69 - 32) + 0.5 \rfloor = \lfloor 20.5556 + 0.5 \rfloor = 21^\circ\text{C} \implies F_{\text{disp}} = \lfloor \tfrac{9}{5}(21) + 32 + 0.5 \rfloor = \lfloor 69.8 + 0.5 \rfloor = \mathbf{70^\circ\text{F}}$$
     Public viewers see **`70°F`** (`nws_fcf_delta_f = +1°F`), hiding whether true ASOS is `69°F` or `70°F` (`possible_true_temps_f = (69, 70)`).
   - **Step 4 — `RMK` `10222` (6-Hour Maximum)**: `1` + sign `0` (`+`) + `222` tenths = **`+22.2°C`** $= 22.2 \times 1.8 + 32 = 71.96^\circ\text{F} \implies \mathbf{72^\circ\text{F}}$ (`exact_running_high_f = 72`). Every `< 72°F` daily-high bracket (e.g., `70°F–71°F`) immediately drops to **`0.00%`** settlement probability!

8. **Example 8 (Multi-Strike Sum-to-100¢ Completeness vs. Why `BUTTERFLY_CONVEXITY` Is NOT Arbitrage — `MultiStrikeCompletenessScanner`)**:
   - **Part A — 3-Leg Mutually-Exclusive Dutch Book (`KXTSA-DEMO-SLATE`)**: Top YES asks are `24.0¢` (`sz 150`), `46.0¢` (`sz 120`), and `27.0¢` (`sz 200`).
     - Sum of asks $= 24.0 + 46.0 + 27.0 = \mathbf{97.00\text{¢}} \implies$ `gross_edge_cents` $= 100.00 - 97.00 = \mathbf{3.0000\text{¢}}$ across `min(150, 120, 200) = 120` contracts.
     - Exact Kalshi maker fees (`clip = 100`, `ceil_0.0001(0.0175 * 100 * p * (1-p))` USD = cents/contract):
       - Leg 1 (`24¢`): `1.75 * 0.24 * 0.76 = 0.3192¢`
       - Leg 2 (`46¢`): `1.75 * 0.46 * 0.54 = 0.4347¢`
       - Leg 3 (`27¢`): `1.75 * 0.27 * 0.73 = 0.344925 -> 0.3450¢`
       - Total fees $= 0.3192 + 0.4347 + 0.3450 = \mathbf{1.0989\text{¢}} \implies$ **`net_edge_cents = +1.9011¢`** (`LONG_ALL_YES`, `is_arbitrage = True`).
   - **Part B — Why `BUTTERFLY_CONVEXITY` on Threshold Markets Has `net_edge_cents = 0.0`**: On cumulative `BTC >= K` markets ($K_1 = 94\text{k},\; K_2 = 95\text{k},\; K_3 = 96\text{k}$), prices equal survival probabilities $p(K) = P(S \ge K) = 1 - F(K)$. If fair prices are `93.3¢`, `69.1¢`, and `30.9¢`, the butterfly sum is $B = 93.3 - 2(69.1) + 30.9 = \mathbf{-14.0\text{¢}} < 0$. Selling $2\times K_2$ and buying $K_1 + K_3$ collects `+14.0¢` upfront, **but loses `-$1.00` (`-86¢` net) whenever $S \in [95{,}000,\; 96{,}000)$**! Because binary contracts pay discontinuous steps (not linear call spreads), `MultiStrikeCompletenessScanner` logs `BUTTERFLY_CONVEXITY` strictly as a density-slope warning (`net_edge_cents = 0.0`, `executable_contracts = 0.0`), reserving `is_arbitrage = True` for `LONG_ALL_YES`, `SHORT_ALL_YES`, and `MONOTONICITY_INVERSION` (`bid(K_high) - ask(K_low) - fees > 0`).

9. **Example 9 (Settlement-Rule & Oracle Hazard Scoring — `RuleTrapAuditor`)**:
   - `RuleTrapAuditor` (`market_scanner.py`) scores every contract across 5 deterministic rules: **Timezone Mismatch (`+0.25`)**, **Strict `>` vs. Inclusive `>=` (`+0.20`)**, **Oracle / TWAP Divergence (`+0.25`)**, **UMA Dispute Exposure (`+0.45` active / `+0.30` pending or explicit OO / `+0.18` Poly baseline)**, and **Non-Stemming Mention Rules (`+0.15`)**, gating `< 0.25 -> ALLOW`, `[0.25, 0.55) -> CAUTION_WIDEN`, `>= 0.55 -> REJECT_TRAP`:
     - **Clean Kalshi Weather (`KXHIGHCHI-26NOV29-T46`)**: Single NWS `CLI` at `KMDW`, `"46°F or higher"` $\implies$ `0.00` $\implies$ **`ALLOW`**.
     - **Pending UMA Weather (`0xcond_nyc_pending`)**: `umaResolutionStatus="proposed"` ("Pending 2-hour challenge liveness window") $\implies$ `+0.30` $\implies$ **`CAUTION_WIDEN`**.
     - **Multi-Trap 15m Crypto (`KXBTC15M-26NOV29-TRAP`)**: `"11:59 PM EST vs midnight UTC"` (`+0.25`) + `"strict > $95,500 despite >= $95,500"` (`+0.20`) + `"Binance 1m candle close vs CF BRTI 60s TWAP"` (`+0.25`) $\implies$ **`0.70`** $\implies$ **`REJECT_TRAP`** (`adjusted_velocity_annual_pct = 0.0`, `rank_score = -70.0`).
     - **Disputed Polymarket Trap (`0xcond_disputed_trap`)**: `umaResolutionStatus="disputed"` (`+0.45`) + `UTC vs EST` (`+0.25`) + `TWC vs NWS` (`+0.25`) $\implies$ **`0.95`** $\implies$ **`REJECT_TRAP`** (`rank_score = -95.0`).

### 5.6 Six Wave 3–6 Worked Numerical Examples (`0.00 bps` Code Parity)

10. **Example 10 (Grossman–Zhou Drawdown-Controlled Fractional Kelly at `$2,500` — `compounding_sim.py`)**:
    - **Plain-English Intuition**: Full Kelly assumes you never get rattled and never care about a 50% dip. **Grossman & Zhou (1993)** add a hard survival guardrail: pick a maximum drawdown you refuse to cross ($D_{\max} = 20\%$). As your current drawdown $d_t$ grows toward $20\%$, your bet size shrinks linearly down to zero:
      $$f_{\text{gz}} = \kappa \cdot \max\!\left(0,\; 1 - \frac{d_t}{D_{\max}}\right) \cdot f_{\text{kelly}}, \qquad f_{\text{eff}} = \alpha_{\text{pod}} \cdot f_{\text{gz}}$$
      where $\kappa = 0.25$ (Quarter-Kelly) and $\alpha_{\text{pod}} = \text{Pod\_Allocation} / W$.
    - **Exact Multi-Pod `$2,500` Allocation (`deployable = 0.65 * $2,500 = $1,625.00`)**: Because `n_elig = 4 >= 2` pods are unlocked (`KALSHI_NICHE_MAKER`, `CRYPTO_15M_MAKER_TWAP`, `WEATHER_ASOS_EMOS`, `PARLAY_COMBO_NEGRISK`), Pass 1 caps each pod at `0.55 * $1,625.00 = $893.75`:
      - **Pod 1 (`KALSHI_NICHE_MAKER`)**: `$893.75` (`alpha = 35.75%`, `sat = 893.75 / 28,000 = 0.031920`) $\implies$ `slip = round(18.0 * (1 + 1.5 * 0.031920), 2) = 18.86 bps` $\implies$ `net = 620 - 45 - 35 - 18.86 - 42 = +479.14 bps` ($\mu = 0.047914$, $\sigma = 0.36$, $\sigma^2 = 0.1296$) $\implies$ `f_kelly = min(0.48, 0.047914 / 0.1296) = 0.369707`.
      - **Pod 2 (`CRYPTO_15M_MAKER_TWAP`)**: Takes remaining `$731.25` (`alpha = 29.25%`, `sat = 731.25 / 45,000 = 0.016250`) $\implies$ `slip = round(20.0 * (1 + 1.5 * 0.016250), 2) = 20.49 bps` $\implies$ `net = 440 - 20 - 25 - 20.49 - 65 = +309.51 bps` ($\mu = 0.030951$, $\sigma = 0.34$, $\sigma^2 = 0.1156$) $\implies$ `f_kelly = min(0.48, 0.030951 / 0.1156) = 0.267742`.
      - **Pods 3 & 4 (`WEATHER_ASOS_EMOS`, `PARLAY_COMBO_NEGRISK`)**: `$0.00` (eligible, queued behind higher-velocity pods).
    - **Drawdown Brake Table (`waterfall_allocate(2500.0, current_dd)`)**:

      | Drawdown ($d_t$) | Cushion `1 - d_t/0.20` | GZ Mult `kappa * cushion` | Pod 1 `f_gz` | Pod 1 `f_eff` | Pod 1 Stake (`$2,500` base) | Pod 2 `f_gz` | Pod 2 `f_eff` | Pod 2 Stake (`$2,500` base) | Status |
      |---|---|---|---|---|---|---|---|---|---|
      | **`0%` (`0.00`)** | `1.00` | `0.250` | `0.092427` | `0.033043` | **`$82.61`** | `0.066936` | `0.019579` | **`$48.95`** | Full Quarter-Kelly |
      | **`10%` (`0.10`)** | `0.50` | `0.125` | `0.046213` | `0.016521` | **`$41.30`** *(or `$37.17` on `$2,250`)* | `0.033468` | `0.009789` | **`$24.47`** *(or `$22.03` on `$2,250`)* | **50% Risk Throttle** |
      | **`20%` (`0.20`)** | `0.00` | `0.000` | `0.000000` | `0.000000` | **`$0.00`** | `0.000000` | `0.000000` | **`$0.00`** | **`HALTED` (DD Brake)** |

      *(On a live account whose equity fell 10% from `$2,500` to `$2,250`, both the risk fraction halves AND the equity base shrinks by 10%, cutting dollar stake to `0.50 * 0.90 = 45%` of peak—preventing a spiral to zero! Holding `f_eff` fixed on `$2,250` gives `$37.17` / `$22.03`, while re-running `waterfall_allocate(2250.0, 0.10)` directly at slightly lower Kyle saturation yields `$37.18` / `$22.03`.)*

11. **Example 11 (`90d` / `180d` / `365d` Multi-Pod Waterfall Compounding, First-Passage & Failure Modes — `compounding_sim.py`)**:
    - **Part A — Daily Drift & Closed-Form Medians (`$2,500`, `dd = 0%`)**:
      - Pod 1 (`240/365` turns/day): $\mu_{\text{day},1} = \frac{240}{365}(0.03304254)(0.047914) = 0.00104101$, $\text{Var}_{\text{day},1} = \mu_{\text{day},1}(0.3575 \times 0.25) = 0.00009304$.
      - Pod 2 (`320/365` turns/day): $\mu_{\text{day},2} = \frac{320}{365}(0.01957865)(0.030951) = 0.00053127$, $\text{Var}_{\text{day},2} = \mu_{\text{day},2}(0.2925 \times 0.25) = 0.00003885$.
      - Portfolio: $\mu_{\text{day}} = 0.00157228$, $\text{Var}_{\text{day}} = 0.00013189 \implies$ **`g_day = 0.00150633`** (`54.98%` annualized log-growth, `21.94%` annualized vol).
      - Closed-form medians $W_0 \cdot e^{g_{\text{day}} \cdot h}$ across tiers (`enforce_pdt_gate = True`, `dd = 0%`):

        | Starting Equity | Waterfall Allocation (`allocated`, `slip`, `net`) | `g_ann` / `vol_ann` | `90d` Median | `180d` Median | `365d` Median |
        |---|---|---|---|---|---|
        | **`$2,500`** | `KALSHI`: `$893.75` (`18.86`, `+479.14`); `CRYPTO_15M`: `$731.25` (`20.49`, `+309.51`) | `54.98%` / `21.94%` | **`$2,862.97`** | **`$3,278.65`** | **`$4,332.32`** |
        | **`$25,000`** | `KALSHI`: `$8,937.50` (`26.62`, `+471.38`); `CRYPTO_15M`: `$7,312.50` (`24.88`, `+305.12`); `EQUITY_VRP` unlocked (`#3`) | `53.29%` / `21.60%` | **`$28,510.50`** | **`$32,513.96`** | **`$42,596.10`** |
        | **`$100,000`** | `EQUITY_VRP`: `$35,750.00` (`38.75`, `+638.25`); `KALSHI`: **`$28,000.00` (CAP SAT)** (`45.00`, `+453.00`); `CRYPTO_15M`: `$1,250.00` (`20.83`, `+309.17`) | `42.15%` / `18.25%` | **`$110,953.00`** | **`$123,105.67`** | **`$152,427.68`** |

        *(At `$2,500`, `30d` closed-form median is `$2,615.57`; toggling `enforce_pdt_gate=False` for Reg Notice `26-10` leaves `$2,500` and `$25,000+` unchanged while unlocking `EQUITY_EARNINGS_VRP_PEAD` early for `$5,000–$24,999` accounts.)*
    - **Part B — MacLean–Ziemba–Blazenko First-Passage (`$2,500`, $\lambda = 0.80$ Floor)**:
      - $\theta = \frac{2 \times 0.549812}{0.219407^2} = 22.8424$. Probability of hitting `$10,000` ($H = 4.0$) or `$25,000` ($H = 10.0$) before touching the `20%` drawdown wall ($\lambda = 0.80$) is $P = \frac{1 - 0.80^\theta}{1 - (0.80/H)^\theta} \approx 1 - 0.80^{22.8424} = \mathbf{99.39\%}$!
      - *Important Distinction*: `99.39%` is the **unbounded-time** barrier survival probability; reaching `$10k` takes `ln(4) / 0.00150633 = 920.3` expected days (`~2.5 yr`) and `$25k` takes `ln(10) / 0.00150633 = 1,528.6` expected days (`~4.2 yr`), so the finite `3-year (1,095d)` Monte Carlo hit rate for `$25k` is naturally lower.
    - **Part C — Why Naive Baselines Lose (`compounding_sim.py` Failure Modes)**:
      - **`NAIVE_15M_CRYPTO_TAKER`** (`-170.00 bps/turn`, `400` turns, `45%` std, `3.25%` stake): $\mu_{\text{ann}} = -22.10\%$, $\frac{1}{2}\sigma_{\text{ann}}^2 = 4.28\% \implies$ **`-26.38%`** annual log-growth (exponential decay).
      - **`UNCAPPED_0DTE_BUYER`** (`-300.00 bps/turn`, `252` turns, `95%` std, `5%` stake): $\mu_{\text{ann}} = -37.80\%$, $\frac{1}{2}\sigma_{\text{ann}}^2 = 28.43\% \implies$ **`-66.23%`** annual log-growth (lottery ruin).
      - **`FULL_KELLY_1X`**: (`kappa = 1.0`, no DD brake) suffers frequent `>20%` and `>50%` drawdowns over short horizons.

12. **Example 12 (`KXINX` vs. `SPXW` 0DTE Breeden–Litzenberger Digital Wedge & `GEX` Gate — `equities_spillover.py`)**:
    - **Plain-English Intuition**: An `SPXW` vertical call spread ($10\text{ pts}$ wide centered at $K$) pays `$1` per point above $K - \Delta K$ up to $K + \Delta K$, mimicking a binary digital contract! Because call prices $C(K)$ **drop** as strike $K$ goes up, you MUST write **`+(C(K - dK) - C(K + dK)) / (2 * dK)`** (`+` sign, never `-`) so probabilities stay positive! Next, check **Dealer Gamma (`GEX`)**: when `GEX > 0`, market makers buy dips and sell rips (calm pinning market); when `GEX <= 0`, dealers chase the tape (momentum cascade—never rest passive maker bids!).
    - **Case A — Positive `GEX` Pin (`SPX = 6000`, `K = 6000`, `dK = 5`, `T = 1.0h`, `r = 4.5%`, `GEX = +$850M/1%`, `clip = 100`)**:
      - Call quotes: $C(5995) = 12.10$, $C(6005) = 6.90$, `IV = 16%`, `dIV/dK = -0.00025`, Kalshi `KXINX` `46¢ / 48¢`.
      - $e^{rT} = e^{0.045 / 1638} = 1.00002747 \implies p_{\text{spread}} = \frac{12.10 - 6.90}{2 \times 5} \times 1.00002747 = \mathbf{52.0014\text{¢}}$ (`Black-76` cross-check: naive `N(d_2) = 50.1984¢` + skew adjustment `-Vega * (-0.00025) = +1.4786¢` $\implies$ `51.6769¢`, `0.3245¢` model diff).
      - Kalshi `YES` taker fee at `48¢`: `0.07 * 100 * 0.48 * 0.52 = 1.7472¢` (`174.72 bps`).
      - Net taker edge $= (52.0014 - 48.00) - 1.7472 = \mathbf{+2.2542\text{¢}}$ (**`+225.42 bps`** $\ge 1.50\text{¢}$ threshold) $\implies$ **`BUY_KXINX_YES_TAKER`** (`+225.42 bps` actionable).
    - **Case B — Negative `GEX` Cascade Trap (`K = 6010`, `GEX = -$650M/1%`, `C(6005) = 7.60`, `C(6015) = 4.00`, Kalshi `37¢ / 39¢`)**:
      - $p_{\text{spread}} = \frac{7.60 - 4.00}{10} \times 1.00002747 = \mathbf{36.0010\text{¢}}$ (Black-76 skew `36.9342¢`).
      - Selling `YES` / buying `NO` as a taker at `NO Ask = 63¢`: taker fee $= 0.07 \times 100 \times 0.63 \times 0.37 = 1.6317\text{¢} \implies$ taker net edge $= (37.00 - 36.0010) - 1.6317 = \mathbf{-0.6327\text{¢}}$ (**`-63.27 bps`**).
      - Resting as a `NO` maker at `61¢` (`YES Ask = 39¢`) looks like `+2.5826¢` on paper (`39.00 - 36.0010 - 0.4164¢` fee)—**but because `GEX <= 0` (`NEGATIVE_GEX_CASCADE`), passive maker quoting is banned** (`Brogaard et al. 2023+`, `Barbon & Buraschi 2020/2021`). Since `best_taker = -0.6327¢ < 1.00¢`, the engine outputs **`HOLD_OFF_NEGATIVE_GEX_VOL_REGIME`** (**`0.00 bps`** actionable).

13. **Example 13 (Overnight/Intraday Tug-of-War, Micro-Futures `ORB` & `KXFED` -> ETF Spillover — `equities_spillover.py`)**:
    - **Part A — Lou–Polk–Skouras Overnight vs. Intraday Tug-of-War**: `prev_close = 500.00`, `open = 504.00` ($r_{\text{on}} = +80.00\text{ bps}$), `current = 501.48` ($r_{\text{id}} = -50.00\text{ bps}$), `auction_imbalance = +450,000` (`ADV = 50M` $\implies$ `+0.90%` ADV), `trailing_20d_overnight = +12.00 bps`:
      - Total return is **multiplicative** (not `+80 - 50 = +30.00 bps`): $(1.008)(0.995) - 1 = \mathbf{+29.60\text{ bps}}$ (`tug_of_war_spread = +130.00 bps`).
      - Reversal forecast $= -0.35(80.00) - 0.20(12.00) - 2500.0(0.009) = -28.00 - 2.40 - 22.50 = \mathbf{-52.90\text{ bps}} \implies$ **`TUG_OF_WAR_FADE_BEARISH` (`SHORT_INTRADAY_FADE`)**.
    - **Part B — Micro-Futures 5m `ORB` Sizing (`$15,000` Equity, `1%` Risk = `$150.00` Budget, `1 tick/side` Slippage)**:
      - **`MES`** (`$5`/pt, `0.25` tick = `$1.25`, `$0.52`/side fee; `OR 6002–6010`, `px = 6012` `LONG`, `ATR = 60`, `RVOL = 140% >= 100%`):
        - `stop_dist = max(0.25, 0.10 * 60) = 6.00 pts` (`$30.00`/ct), `rt_cost = 2($0.52) + 2(1)($1.25) = $3.54`/ct (`11.80%` of stop), `risk/ct = $33.54`.
        - `contracts = floor($150.00 / $33.54) = 4` (`$134.16` total risk, **`ENTER_LONG_ORB`**).
      - **`MNQ`** (`$2`/pt, `0.25` tick = `$0.50`, `$0.52`/side; `OR 21060–21120`, `px = 21128` `LONG`, `ATR = 280`, `RVOL = 135%`): `stop_dist = 28.0 pts` (`$56.00`), `rt_cost = $2.04` (`3.64%`), `risk/ct = $58.04` $\implies$ **`2` contracts** (`$116.08` risk, **`ENTER_LONG_ORB`**).
      - **`MBT`** (`0.10 BTC`, `5.0` tick = `$0.50`, `$1.32`/side; `OR 94950–95400`, `px = 94910` `SHORT`, `ATR = 3200`, `RVOL = 120%`): `stop_dist = 320.0 pts` (`$32.00`), `rt_cost = $3.64` (`11.38%`), `risk/ct = $35.64` $\implies$ **`4` contracts** (`$142.56` risk, **`ENTER_SHORT_ORB`**).
    - **Part C — Kalshi `KXFED` Probability Shock -> Sector ETF Beta Spillover**:
      - Event `KXFED-26DEC-T425` jumps `+20pp` (`+0.20`, `50% -> 70%`, `+2,000.00 bps`, logit surprise `+0.8473`). Multiplying `FED_POLICY` betas by `+0.20` yields: **`TLT` `-28.00 bps`** (`-140 * 0.20`, `SHORT`), **`IWM` `-22.00 bps`** (`-110 * 0.20`, `SHORT`), **`KRE` `-19.00 bps`** (`-95 * 0.20`, `SHORT`), and **`SMH` `-17.00 bps`** (`-85 * 0.20`, `SHORT`).

14. **Example 14 (Centered-Prior Platt–PAVA Calibration & Murphy 3-Term Brier `BSS` — `fast_platt_pava_calibrate_and_murphy`)**:
    - **Plain-English Intuition**: A model can be great at *ranking* which team or weather bracket is likelier (**Resolution**) yet terrible at *sizing bets* because it yells `"85% sure!"` on coin flips (**Reliability** / overconfidence). **Murphy (1973)** splits Brier Score $\text{BS} = \frac{1}{N}\sum(p_i - y_i)^2$ into **3 exact pieces plus the continuous within-bin residual `WBIN`** ($\text{BS} = \text{REL} - \text{RES} + \text{UNC} + \text{WBIN}$, where $\text{WBIN} = 0$ on discrete bin constants and captures continuous intra-bin forecast dispersion otherwise): you want **`REL -> 0`** (well-calibrated) and **`RES` large** (sharp sorting), yielding positive **Brier Skill Score (`BSS > 0`)** against the market mid-price!
    - **Step-by-Step Numerical Proof (`N = 4` Resolved Forecasts vs. `40¢` Market Mid)**:
      - Bin 1 (`15¢` forecasts): $p_1 = 0.15, y_1 = 0$ and $p_2 = 0.15, y_2 = 0 \implies n_1 = 2, \bar{p}_1 = 0.15, \bar{o}_1 = 0.00$.
      - Bin 2 (`85¢` overconfident forecasts): $p_3 = 0.85, y_3 = 1$ and $p_4 = 0.85, y_4 = 0 \implies n_2 = 2, \bar{p}_2 = 0.85, \bar{o}_2 = 0.50$.
      - Overall outcome rate $\bar{o} = \frac{1}{4} = \mathbf{0.25}$; market Brier $\text{BS}_{\text{mkt}} = \frac{1}{4}[3(0.40 - 0)^2 + (0.40 - 1)^2] = \mathbf{0.210000}$; raw model Brier $\text{BS}_{\text{raw}} = \frac{1}{4}[2(0.15)^2 + (-0.15)^2 + (0.85)^2] = \mathbf{0.197500}$ ($\text{BSS}_{\text{raw}} = 1 - \frac{0.197500}{0.210000} = \mathbf{+0.059524}$).
      - **Murphy Identity Check**:
        - $\text{UNC} = \bar{o}(1 - \bar{o}) = 0.25 \times 0.75 = \mathbf{0.187500}$.
        - $\text{REL} = \frac{2}{4}(0.15 - 0.00)^2 + \frac{2}{4}(0.85 - 0.50)^2 = 0.011250 + 0.061250 = \mathbf{0.072500}$.
        - $\text{RES} = \frac{2}{4}(0.00 - 0.25)^2 + \frac{2}{4}(0.50 - 0.25)^2 = 0.031250 + 0.031250 = \mathbf{0.062500}$, $\text{WBIN} = \mathbf{0.000000}$.
        - $\text{REL} - \text{RES} + \text{UNC} + \text{WBIN} = 0.072500 - 0.062500 + 0.187500 + 0 = \mathbf{0.197500}$ (**`0.000000` exact identity**!).
      - **Online Shadow Recalibration (`AutonomousShadowDesk.calibrate_pod_forecast`)**: Once a pod resolves $\ge 8$ distinct settled markets with both outcome classes observed ($\min(n_+, n_-) \ge 2$), `fast_platt_pava_calibrate_and_murphy` fits Centered-Prior L2 Platt (`l2_reg = 0.05`, `Lin–Lin–Weng 2007` smoothed targets centered at $(a, b) = (1, 0)$) blended `65% / 35%` (`isotonic_blend = 0.35` at $\ge 25$ samples, pure Platt `0.0` below `25` samples) with monotone **PAVA** (`Ayer et al. 1955`), pulling overconfident `85¢` calls down toward empirical truth while inflating Baker–McHale $\sigma_{\text{eff}} = \sqrt{\sigma_{\text{raw}}^2 + \sigma_{\text{Hess}}^2 + \max(0, \text{REL} - 0.02)}$ via nonlinear sigmoid Hessian $H^{-1}$ confidence half-width $\sigma_{\text{Hess}} = \frac{1}{2}|\sigma(z + s_z) - \sigma(z - s_z)|$!

15. **Example 15 (Fused Bitset Queue-Ahead & `erfcx` Inverse-Gaussian Fill-Hazard EV Shield — `FastDeciCentBook.evaluate_queue_hazard_ev`)**:
    - **Plain-English Intuition**: Resting a limit order behind `100` rival contracts has two opposite effects: (1) calm noise flow might run out of time before reaching you, whereas (2) an informed news sweep (`high VPIN`) blasts straight through all `100` contracts *and* fills you right before the price craters! Our Rust kernel scans `[u64; 157]` bitset words in `< 75 ns` to count exact contracts ahead and computes Inverse-Gaussian first-passage EV before submitting the order.
    - **Step-by-Step Numerical Proof (`BUY YES` `16` cts @ `47.0¢`, $p_{\text{yes}} = 0.492$, `M = 0` `$0` Fee)**:
      - **Bitset Queue-Ahead (`s > 4700` + ex-self `s = 4700`)**: `60` cts rest at `48.0¢` + `40` rival cts at `47.0¢` $\implies Q_a = \mathbf{100.0}$, $Q_{\text{eff}} = 100 + 0.5(16) = \mathbf{108.0}$. At `47.0¢`, gross maker edge is $(0.492 - 0.470)\times 100 = \mathbf{+2.20\text{¢}}$.
      - **Toxic Sweep Regime (`vpin = 0.75`, `vpin_warn = 0.55`, `psi = 2.0`, `lam_u = 4.0/s`, `toxic_jump = 4.0¢`)**:
        - $\text{excess\_vpin} = \frac{0.75 - 0.55}{1.0 - 0.55} = \frac{4}{9} = 0.444444 \implies \lambda_{\text{tox}} = 4.0(0.75)\big(1 + 2.0 \times \frac{4}{9}\big) = \mathbf{5.666667\text{/s}}$.
        - $\lambda_{\text{trade}} = 4.0 + 5.666667 = 9.666667\text{/s} \implies \text{toxic\_fill\_share} = \frac{5.666667}{9.666667} = \frac{17}{29} = \mathbf{0.586207}$ (`58.62%` toxic!).
        - Expected adverse-selection loss per filled contract $= \frac{17}{29} \times 4.0\text{¢} = \mathbf{2.344828\text{¢}} > 2.20\text{¢} \implies$ conditional per-fill net edge is **`-0.144828¢ < 0`** (`should_quote = False`!).
      - **Closed-Loop `1¢` Retreat + `50%` `mod 4` Step-Down (`Pod6AltDataAndCliffMaker`)**:
        - `Pod6` automatically probes `retreat_px = 46.0¢` at `step_cts = 8` (`50%` of `16`, still `C ≡ 0 mod 4`). At `46.0¢`, gross maker edge widens to **`+3.20¢ > 2.344828¢`** (`+0.855172¢` positive conditional margin per fill!), turning net EV strictly positive (`queue_hazard_stepdowns += 1`). If `VPIN` spikes to `0.95` where even `46.0¢` has `net_ev <= 0`, `Pod6` cancels its resting quote (`POD6_QUEUE_HAZARD_SHIELD`, `queue_hazard_blocks += 1`).
      - **Why Cody `erfcx` Prevents `NaN` Crashes**: Naive $\exp(2\mu Q/\sigma^2)\,\Phi(-z_2)$ overflows `float64` (`inf * 0 = NaN`) whenever $2\mu Q/\sigma^2 > 709$; factoring $\frac{1}{2}\exp(-\frac{1}{2}z_1^2)\,\text{erfcx}(z_2/\sqrt{2})$ via **Cody (1969)** rational Chebyshev polynomials stays finite across `1,000,000+` contract queues!

---

## 6. Complete CLI & Cockpit UI Walkthrough

### 6.1 All 23 `run_cockpit.py` Commands + 21-Suite Test Runner
```bash
# Run all 21 offline unit, microstructure, calibration & cybersecurity test suites
python -m unittest discover -s tests -v

# Wave 4–6 Pre-Flight Cybersecurity, Native Rust FastCore Benchmark, $100 Niches, LIP & Cloud Daemon
python run_cockpit.py security-audit --json                 # Host/CSRF/CSWSH, anti-withdrawal allowlist & 0600 key audit
python run_cockpit.py fastcore-bench --iterations 2000      # FastDeciCentBook (<75ns queue hazard), VPIN, BRTI, Kelly, Platt-PAVA
python run_cockpit.py kalshi-niches --bankroll-usd 100      # P1-14..P1-17 CPI cliff, By-Date hazard, PGA cut/wind, Senate 30h, $100 guard
python run_cockpit.py altdata-niches --bankroll-usd 100     # P1-18..P1-24 $0-maker-fee PMMS, AAA Gas, Billboard, NHC, EIA, CDC, DTS
python run_cockpit.py lip-backtest --bankroll-usd 10000     # Kalshi Rule 3.13(f) 1/5th Reference-Price shield & 60d DMM scorecard
python run_cockpit.py cloud-daemon --check                  # 24/7 us-east-1 hybrid Docker daemon pre-flight & SQLite WAL check

# Wave 3 Autonomous Shadow Desk, Short-Horizon Compounding & Equities/0DTE Spillover
python run_cockpit.py shadow --json                         # Closed-loop AutonomousShadowDesk (Pod1..Pod6 + online Platt-PAVA + canary gates)
python run_cockpit.py compound --json                       # Grossman-Zhou multi-pod waterfall & 30d/90d/180d/365d compounding trajectories
python run_cockpit.py equities --json                       # KXINX vs SPXW 0DTE wedge, overnight/intraday, MES/MNQ/MBT ORB & KXFED ETF betas

# Wave 2 Discovery, Rule-Trap Audit, Flow Toxicity & Cross-Asset Spillover
python run_cockpit.py scan --bankroll-usd 2500             # Multi-venue scanner + RuleTrapAuditor (add --live / --json)
python run_cockpit.py toxicity --vpin-cdf 0.92 --zq-price 95.54  # VPIN BVC + Slate Completeness + Dispersion + CME ZQ

# Research, Ranking & Allocation
python run_cockpit.py quant-radar --bankroll 10000          # Layer 11 15m BTC, Futures, Equities & 3-Tier Radar
python run_cockpit.py allocate --bankroll 10000 --hours 400 # Epistemic-Microstructure portfolio solver
python run_cockpit.py pool --bankroll 10000 --hours 400     # 3-tranche Liquidity Pool & readiness checklist
python run_cockpit.py lab                                   # Position Pathologies, Big-Mover & 60s TWAP diagnostics

# Data Discovery, Backfill & Overnight Recording
python run_cockpit.py match                                 # Align Kalshi + Polymarket Gamma pairs into SQLite
python run_cockpit.py backfill --days 3                     # Keyless Kalshi 1m + HF/Zenodo L2 Parquet backfill
python run_cockpit.py record --duration-sec 28800           # Headless overnight WS Zstd Parquet recorder

# Backtesting, 5-Gate Validation & Live/Demo Execution
python run_cockpit.py demo --serve --port 8000              # Offline replay benchmark + UI server
python run_cockpit.py backtest --bankroll 10000 --latency-ms 50 --serve  # Multi-pod queue-aware backtest + UI
python run_cockpit.py validate --bankroll 10000 --trials 5  # 5-Gate Validator (5,000x bootstrap + DSR >= 0.90)
python run_cockpit.py kalshi-demo --contracts-limit-15s 150 # Connect Kalshi Demo sandbox & bind order_group
python run_cockpit.py live --port 8000                      # Live Kalshi + Polymarket WS + Cockpit UI
```

### 6.2 Visual Tour of Cockpit UI (`ui/index.html` + `server.py`)
When you launch `--serve` and open `http://127.0.0.1:8000`:
- **Top Header & Live Safety Chips**: Shows live connection pill, `STAGE` promotion badge (`BACKTEST` → `LIVE_SHADOW` → `KALSHI_DEMO` → `MICRO_LIVE_CANARY`), live margin reservation chip **`#topbar-reserve-chip`** (`RESERVE: X%`), live Murphy calibration skill chip **`#topbar-bss-chip`** (`BSS: +X.XX` / `BSS: N/A`), 2-step **`#btn-topbar-kill-arm`** (`ARM HALT` → `CONFIRM HALT`) emergency order-group brake, `Slate Mode` theme toggle, **`Execution & Pool`** button, and **`Data Feeds`** button.
- **Stage Tabs** (backed by `GET /api/state`, `/api/sister-bridge`, `/api/pool`, `/api/tiers`, `/api/scanner`, `/api/toxicity`, `/api/shadow`, `/api/compound`, `/api/equities`, `/api/kalshi-niches`, `/api/altdata-niches`, `/api/fastcore-bench`, and `WS /ws`):
  1. **`Portfolio`**: Account equity curve and timeline scrubber (`Step +1` / `Play Replay`).
  2. **`Venue Prices`**: Dual-venue Kalshi vs. Polymarket `YES`/`NO` price overlays and fee-adjusted gaps.
  3. **`Order Book (L2)`**: Top-5 Level-2 bid/ask depth ladders showing real `VWAP` slippage and `poly_fee_rate`.
  4. **`Pod OMS & Queue`**: 5-Gate statistical validation strip, resting maker `queue_ahead_contracts`, Murphy Brier decomposition (`REL`, `RES`, `BSS`), and `oms.recent_fills` with `+10s`/`+5m` markouts.
  5. **`Edge & Tiers` (`#viz-tiers`)**: Displays (a) the **Optimal Starting Strategy** banner (`$100`–`$250k`), (b) the **3-Tier Bankroll Comparison Table** (`$2.5k` / `$15k` / `$100k`), (c) **15-Minute Crypto Kalshi vs. Polymarket** fee/rebate/TWAP diagnostics, and (d) the interactive **Parlay Correlation & Vig Explorer**.
  6. **`Scanner & VPIN` (`#viz-scanner` / `#scanner-stage`)**: Powered by `/api/scanner` and `/api/toxicity` (+ pure-JS `0.00 bps` offline mirrors), providing interactive controls for the **Rule-Trap Hazard Simulator**, **VPIN Toxicity Meter + Logit Spread Multiplier**, **Multi-Strike Sum-to-100¢ Completeness & Butterfly Checker**, and **CME `ZQ` FOMC Jump + ETF Dispersion Calculator**.
  7. **`Compounding & 0DTE` (`#viz-wave3` / `#wave3-stage`)**: Powered by `GET /api/shadow`, `GET /api/compound`, `GET /api/equities`, and `GET /api/lip-maker`, uniting Grossman–Zhou waterfall compounding, `AutonomousShadowDesk` canary gates, `KXINX`/`SPXW` `GEX` & micro-ORB sizing, and Kalshi `LIP` `1/5th` Cloud telemetry.
  8. **`$100 Niches & FastCore` (`#viz-niches`)**: Interactive explorer for `P1-14..P1-24` `$0`-maker-fee alt-data & rounding-cliff strategies (`C ≡ 0 mod 4` `$100` fee guard), Sister Equities Desk (`Port 8001`) Digital Jump-Tail Hedge quotes, and live `mfams_fastcore v0.9.0` nanosecond benchmarks (`/api/fastcore-bench`).
- **Pulled Markets & Paper Trades**: Click any market to inspect L2 depth or click `Paper Trade (50 contracts)` to simulate an execution; click any fill row to open the **Trade Receipt Drawer**.
- **3 Side Drawers**:
  1. **`Data Feeds` (`#drawer-feeds`)**: Switch between replay/backtest/live streams and inspect feed latency.
  2. **`Trade Receipt` (`#drawer-trade`)**: Itemized fill `VWAP`, quadratic fees, slippage, and markout audit.
  3. **`Execution & Pool Desk` (`#drawer-desk`)**: Interactive pool presets (`$100` / `$1k` / `$10k` / `$35k`) and slider updating the **3-tranche bar (`~48.6%` A / `~21.4%` B / `30%–55%` C)**, Risk Firewall caps, single- vs. dual-venue float efficiency, and the 1-click **`Kill Switch`** (`POST /api/kill-switch`).

### 6.3 Wave 3–6 Pitfalls & Pre-Flight Checklist
1. **Never quote passive `KXINX` in Negative `GEX`**: When `dealer_net_gex_usd_per_1pct <= 0` (`NEGATIVE_GEX_CASCADE`), pro-cyclical hedging picks off resting quotes—`equities_spillover.py` explicitly forbids passive maker credit (`HOLD_OFF_NEGATIVE_GEX_VOL_REGIME`).
2. **Never trust non-monotone `SPXW` call spreads**: Always verify `+(C(K - dK) - C(K + dK)) / (2 * dK) * exp(r*T) in [0, 1]` before pricing a digital wedge (`REJECT_NON_MONOTONE_SPXW_SPREAD`).
3. **Never confuse `closed_form_expected_days` with finite-horizon `MC` hit rate**: MacLean–Ziemba–Blazenko (`99.39%` at `$2,500`) measures barrier survival over *unbounded* time, whereas 3-year (`1,095d`) Monte Carlo hit probability depends on expected days to target (`~920d` for `$10k`, `~1,529d` for `$25k`).
4. **Verify all 7 default `AutonomousShadowDesk` Canary Promotion Gates (+ opt-in 8th `murphy_forecast_reliability` Gate)**: Before promoting out of `LIVE_SHADOW` / `KALSHI_DEMO`, confirm `PromotionReadinessCard.ready_for_canary == True` across all 7 default checks (`sequence_integrity` `== 0`, `zero_lookahead_invariance` `== 0`, `double_entry_ledger_parity` `True`, `execution_activity` `orders > 0 and fills > 0`, `positive_net_pnl` `> $0.00`, `positive_maker_markouts` `10s > 0 bps` and `5m > 0 bps`, and `vpin_toxic_flow_guard` `enabled=True and saves >= 1`), plus the opt-in 8th `murphy_forecast_reliability` gate (`enforce_murphy_promotion_gate=True`) once resolved pod forecasts accumulate.
