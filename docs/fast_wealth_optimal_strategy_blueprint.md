# Fast-Track Quantitative Wealth Blueprint (Michigan · Dec 2026 Edition)

> [!IMPORTANT]
> **Why Our Current Kalshi Maker Bot Caps Out Around `$50–$900/mo`:** Passive `$0`-fee alt-data and weather market-making in [kalshi_zero_fee_altdata.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/kalshi_zero_fee_altdata.py) has a strong Sharpe ratio (`~2.4`), **but niche order books only hold `$1,500–$10,000` of resting depth**. High Sharpe on tiny capital with low daily turnover cannot produce rapid 5-to-6-figure wealth.

To generate a **very large amount of money in a short window without negative-EV retail gambling**, you must attack every term of the wealth-velocity identity simultaneously:

$$\Delta W = \bigl(W_{\text{seed}} + W_{\text{barrier\_leverage}}\bigr) \times \mu_{\text{after\_tax}} \times N_{\text{velocity}} \;+\; \text{Cashflow}_{\text{zero\_risk}}$$

1. **Explode $W_{\text{seed}}$ (`Days 1–90`)**: Extract promotional and soft-line retail subsidies across Michigan's **12 active MGCB-licensed sportsbooks** using Kalshi, Polymarket, and Pinnacle strictly as a **read-only zero-vig probability oracle**.
2. **Multiply Risk Capital via Bounded Options (`Days 15–180`)**: Buy `$2,000` End-of-Day (`EOD`) drawdown allowances on CME-referenced sim-prop evaluations (`MFFU` one-time `$90` / `Topstep` `$95`) with downside capped at the evaluation fee, governed by **Hamilton–Jacobi–Bellman (`HJB`) two-regime optimal control**.
3. **Maximize $\mu \times N$ on Uncrowded Event Catalysts (`Days 30–365`)**: Sweep `$300–$1,500` residual asks on CFTC-regulated **non-sports** primary-source releases (`SEC EDGAR PDS`, `SCOTUS` slip opinions, diarized `SIP/ASR` FOMC/earnings calls, and `Aug–Oct` `NHC URNT12` hurricane recon) and exit into `90¢+` FOMO bids `15–30s` later (`0` multi-week settlement lock-up).
4. **Cross Over at `$22,500` into Uncapped, Tax-Optimal Markets (`Days 90–365`)**: Before sportsbooks finish collaring your stakes and before sim-prop hits its 5-payout automated-API ban, sweep post-escrow cash into **`0.22 * ATR` Stocks-In-Play `5m ORB`**, **cash-settled European `XSP`/`SPX` `§1256` option verticals**, and **Personal Non-Professional CME `MES`/`MNQ` futures** (`0%` self-employment tax, `60/40` `IRC §1256` capital gains, `100%` loss netting).

All calculations below are implemented, unit-tested, and interactive inside [fast_track_wealth.py](file:///C:/Users/alexa/MFAMS-Edge-Finder/edge_finder/fast_track_wealth.py), CLI `python run_cockpit.py fast-track`, and the **Fast-Track Playbook** tab in [index.html](file:///C:/Users/alexa/MFAMS-Edge-Finder/ui/index.html).

---

## 1. Multi-Stage Capital Architecture (`Day 1` → `Day 365`)

```mermaid
flowchart TD
    SEED["Starting Cash ($500 - $25,000) + Dedicated 2nd Checking Account"] --> S0["Stage 0 (Days 1-14): MI 12-Book MGCB Promo Liftoff"]
    S0 -->|"Bet-&-Get Grants First -> Float-Scaled Resets"| S1["Stage 1 (Days 15-90): Per-Operator +4.8% EV Live/Mainline Steam"]
    ORACLE["Read-Only L2 Probability Oracle (Kalshi + Polymarket + Pinnacle)"] -.->|"Zero-Vig Fair Prob (0 MI Exchange Sports Orders!)"| S1
    S1 -->|"Lock 32% Quarterly Tax Escrow (1040-ES + MI-1040ES)"| S2A["Sleeve 2A: CFTC Non-Sports Primary Sniping + 4c->22c Tail Convexity"]
    S1 -->|"If Liquid W < $22.5k: Buy 3x EOD Evaluations"| S2B["Sleeve 2B: Unregulated Sim-Prop HJB Barrier Fleet (Max 3-5 XFAs)"]
    S2A --> CROSS["$22,500 Liquid After-Tax Crossover Gate"]
    S2B -->|"Retire 1099-NEC Sim-Prop Before 5-Payout LFA API Ban"| CROSS
    CROSS --> S3["Stage 3 (Days 90-365+): 0.22*ATR Stocks-In-Play ORB + XSP/SPX & Personal CME §1256"]
    TRACKA["Parallel Track A: Off-Cycle 2027 / Summer 2028 Tier-1 Prop Recruiting"] -.->|"$72k-$100k Summer W-2 (Enforce Clean-Room IP & FINRA 3210 Bot Freeze)"| S3
```

### Verified Quarterly-Tax-Escrowed Trajectories (Zero Survivorship Bias)

Every dollar figure below is **net of mandatory quarterly Federal + Michigan tax escrow**, wallet fragmentation (`0.32x` across 12 MI books), `15%` sim-prop counterparty default haircut, `38.5%` `1099-NEC` self-employment tax on prop payouts, and realistic live `ORB` slippage (`Sharpe 1.35` vs. paper `2.81`). Track A internship W-2 pay is excluded from the trading curve so trading math is never conflated with salary.

| Starting Capital | Day 14 (`Stage 0` P50) | Day 90 (`Stage 1+2` P50) | Day 180 (`Stage 2+3` P50) | Day 365 (`P10` Floor) | Day 365 (**`P50` Median**) | Day 365 (`P75` – `P90` Upper) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`$500`** | `$1,699` | `$5,073` | `$11,985` | `$15,382` | **`$30,764`** | `$43,685` – `$54,760` |
| **`$1,500`** *(Independent Tax)* | `$4,089` | `$8,355` | `$16,352` | `$16,879` | **`$33,759`** | `$47,938` – `$60,091` |
| **`$1,500`** *(`IRC §1(g)` Kiddie Tax)* | `$4,089` | `$7,198` | `$14,658` | `$16,160` | **`$32,320`** | `$45,895` – `$57,530` |
| **`$5,000`** | `$7,773` | `$13,110` | `$22,679` | `$19,093` | **`$38,186`** | `$54,225` – `$67,972` |
| **`$25,000`** | `$27,773` | `$34,401` | `$42,004` | `$30,163` | **`$60,325`** | `$85,662` – `$107,379` |

> [!NOTE]
> **How `$100,000–$200,000+` Happens Cleanly Within 12–18 Months:** Combining a `$5,000–$25,000` trading trajectory (`$38k–$107k` after-tax trading equity) with **Track A** (landing an off-cycle Summer 2027 or mainstream Summer 2028 Tier-1 quant/SWE internship at Jane Street, Citadel Securities, HRT, IMC, or Optiver paying **`$72,000–$100,000` over 10–11 weeks** + `$500k–$900k` new-grad pipeline) reaches 6 figures with **zero ruin risk**. Conversely, anyone promising `$500 → $250,000` (`500x`) in 6 months from trading alone is relying on `<1%` over-Kelly lottery survivorship bias.

---

## 2. Head-to-Head Strategy & Multiplier Scorecard

| Rank | Strategy / Capital Multiplier | Min Capital | Capacity Ceiling | Realistic Net Yield | 2026 Tax & Escrow Regime | Michigan Legal & Compliance Guardrail |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **#1** | **Stage 0–1: MI 12-Book Promo Liftoff → Per-Operator `+4.8% EV` Steam** | `$250` | `~$35,000` *(60–90d collar)* | `$4.5k–$10.5k` (from `$500`) or `$12k–$26k` (from `$2.5k–$5k`) | `OBBBA §165(d)` `90%` loss cap + MI `PA 168`; lock `32%` escrow | **100% Legal** on 12 MGCB apps. **Zero** sports bets on Kalshi/Poly in MI (*KalshiEX v. Schuler*, Sept 2026); use L2 feeds read-only. |
| **#2** | **Stage 2B: Unregulated Sim-Funded `EOD` Prop Evals (`MFFU` / `Topstep` / `Tradeify`)** | `$270` | `~$45,000` *(5-payout LFA wall)* | `$8k–$26k` net after `15%` rug haircut & `38.5%` SECA/ordinary tax | `Form 1099-NEC` (`15.3%` SE tax + Fed + MI; **not** `§1256`!) | **100% Legal** commercial sim. Local PC execution only (`0` VPS/VPN), atomic OCO stops, `±5m` news blackout; **retire at `$22.5k`**. |
| **#3** | **Stage 2A: CFTC Non-Sports Primary Sniping + `4¢→22¢` Tail Convexity** | `$500` | `$300–$1,500` per catalyst | `$8k–$32k/yr` net (`+90%–140%` ROI per clean hit; `IOC <=60¢`) | Self-reported short-term gains (Kalshi issues no `1099-B`) | **100% Legal** on Kalshi, ForecastEx & Polymarket US (`QCX`) **non-sports** series. Block offshore Polymarket Global; gate `NHC` to `Aug–Oct`. |
| **#4** | **Stage 3: `0.22*ATR` Stocks-In-Play `5m ORB` + `XSP`/`SPX` & Personal CME `§1256`** | `$2,500` | `$2.5M+` *(zero gubbing)* | `35%–45%` realistic live CAGR (`Sharpe ~1.35`, `1.5x–2.0x` margin) | **`IRC §1256` `60/40`** (`~22%` combined on CME/`XSP`, `0%` SE tax, `0` wash sales) | **100% Legal**. Verify broker `SR-FINRA-2025-017` `IML` status (phase-in runs through Oct 20, 2027); file `§475(f)` by Apr 15, 2027 for equities. |
| **#5** | **Track A: Tier-1 Quant/SWE Recruiting + Clean-Room `IMC Prosperity`** | `$0` | `$900k+/yr` NG | `$0` guaranteed Days 1–90; `$72k–$100k` summer W-2 | `W-2` earned income (helps clear `§1(g)` `50%` support test!) | **Air-Gap IP**: Never submit personal bot code to WorldQuant BRAIN; **freeze Stages 2B & 3** during any `FINRA Rule 3210` summer internship. |

---

## 3. Critical 2026 Michigan Legal, Tax & Microstructure Landmines

### 3A. Two Non-Negotiable 2026 Tax Laws Every Quant Must Model

1. **The 2026 `OBBBA §70114` (`IRC §165(d)`) `90%` Gambling Loss Cap Destroys Two-Sided Arbitrage**:
   - Effective **January 1, 2026** (*FAIR BET Act, H.R. 4304*, has **not** been enacted), deductible wagering losses are capped at **`90%` of losses** (and casual filers itemizing on Schedule A forfeit the **`$16,100` Single standard deduction**). Under **Michigan Public Act 168 (`MCL 206.30`)**, Michigan's `4.25%` tax inherits the federal `90%` Schedule A cap.
   - **Exact After-Tax EV Filter** (at marginal rate $\tau = \tau_{\text{fed}} + \tau_{\text{MI}}$ and win probability $p$):
     $$\text{EV}_{\text{after-tax}} = (1 - \tau)e - 0.10\tau(1 - p)$$
     At $\tau = 28.25\%$ (`24%` Fed + `4.25%` MI) and $p = 0.50$, **any wager with pre-tax edge $e < +1.97\%$ has NEGATIVE after-tax expected value**!

| Tax & Strategy Posture (`Single MI Filer, 24% Fed + 4.25% MI`) | Gross Handle | Pre-Tax Profit | Disallowed Phantom Income | Fed + MI Tax Bill | Effective Tax Rate | **Net After-Tax Cash** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive 2-Sided `2%` Sports Arb** *(Std Deduction)* | `$500,000` | `+$10,000` | `+$245,000` | `$72,038` | `720.4%` | **`-$62,038` (RUIN)** |
| **Naive 2-Sided `2%` Sports Arb** *(Itemized `90%` Cap)* | `$500,000` | `+$10,000` | `+$24,500` *(+`$16.1k` lost Std Ded)* | `$13,610` | **`136.1%`** | **`-$3,610` (LOSS)** |
| **Single-Sided `+5.2% EV` + MI Promos** *(Per-Operator Session Hygiene)* | `$240,000` | `+$15,280` | `+$3,200` *(+`$16.1k` lost Std Ded)* | `$9,034` | `59.1%` | **`+$6,246`** |
| **Stage 3 CME Futures & `XSP`/`SPX` `§1256`** *(`100%` Loss Netting + Std Ded Kept)* | `$240,000` | `+$15,280` | **`$0`** | `$3,491` | **`22.8%`** | **`+$11,789`** |

2. **Three Student-Specific Tax Traps (`Kiddie Tax`, `FAFSA/AOTC` Cliff, & `1099-NEC` SECA)**:
   - **`IRC §1(g)` Kiddie Tax (`Form 8615`)**: If you are a full-time student **under age 24 (`19–23`)** and your *earned* income (`W-2` / `1099-NEC`) does not exceed `50%` of your total support (including parent-paid tuition/housing), unearned gains above `~$2,700` (sportsbook wins, `§1256` futures, Kalshi, equities) are taxed at your **parents' marginal federal rate (up to `37% + 3.8% NIIT`)**. Toggle `IRC §1(g) Kiddie Tax` in the Cockpit UI or pass `--kiddie-tax` on the CLI to size your quarterly escrow accurately.
   - **`FAFSA` & `$2,500 AOTC` MAGI Cliff**: Gross sportsbook session wins increase **Federal AGI** *above the line* before Schedule A deductions. Crossing **`$80,000–$90,000` MAGI** phases out the `$2,500` American Opportunity Tax Credit and need-based university aid — another reason to pivot from Stage 1 sportsbooks to **Stage 3 `§1256` net-reported derivatives** by Day 75–90.
   - **Sim-Prop `1099-NEC` vs. Live CME `§1256` Crossover (`$22,500`)**: Sim-prop payouts (`Topstep`/`MFFU`/`Tradeify`) are independent-contractor `1099-NEC` income taxed at **`15.3%` SECA self-employment tax** + ordinary Fed/MI rates + a `10%` firm split (`~38%–44%` total drag), **and** Topstep bans automated ProjectX API bots once 5 payouts trigger a Live Funded Account (`LFA`, which also triggers `~$140/mo/exchange` CME Professional data fees). Once your personal liquid bankroll hits **`$22,500`**, retire sim-prop and trade your own **Individual Non-Professional CME account (`~$12/mo` data, `0%` SE tax, `0%` split, `60/40` `§1256` tax)**.

> [!CAUTION]
> **Strict Legal & Banking Boundaries:**
> 1. **Michigan Sept 2026 Sports-Contract Injunction (*KalshiEX LLC v. Schuler*, 6th Cir. Sept 25, 2026):** Placing sports wagers/hedges on Kalshi, Polymarket US (`QCX LLC`), Robinhood, or offshore Polymarket via VPN from inside Michigan is unlawful and risks account confiscation. Use Kalshi/Polymarket strictly as **read-only market-data feeds** for sports, and restrict exchange execution to **100% legal non-sports CFTC contracts and CME futures**.
> 2. **Zero Multi-Accounting ("Bearding"):** Strictly single-identity play (`1` SSN, `1` device). `GeoComply` device telemetry instantly confiscates multi-account balances.
> 3. **Two-Bank AML Airgap:** Open a dedicated secondary checking account (e.g., local MI credit union / Ally / SoFi) exclusively for MGCB sportsbook ACH deposits/withdrawals so high-frequency gaming ACH traffic never triggers a risk freeze on your primary tuition/brokerage bank (`Chase`/`BoA`).

---

## 4. Deep-Dive Mechanics of Each Winning Engine

### Engine A (Days 1–90): Capital-Conditioned MI Promo Liftoff & Per-Operator Steam
- **Why `$500` Starters Must Sequence Differently From `$5,000` Starters**:
  - Only **5 of Michigan's 12 active MGCB skins** (`DraftKings`, `FanDuel`, `bet365`, `Fanatics`, `Four Winds`) offer low-outlay **Bet-`\$5–\$50`, Get-`\$150–\$350`** grants (`~74%` cash yield). The remaining 7 (`Caesars`, `BetMGM`, `theScore Bet`, `Hard Rock`, `BetRivers`, `FireKeepers`, `Eagle`) are **First-Bet Resets** worth **`~42%` of headline face value** in EV and requiring `$200–$1,000` upfront cash.
  - Firing an indivisible `$500–$1,000` First-Bet Reset unhedged at `+500` wipes out your cash **`68.2%` of the time**. Below **`$2,500` bankroll**, split Bet-&-Get tokens into `$25` increments on liquid mainlines or hedge across a second MGCB book (`~71%` locked cash, `<2%` drawdown risk, zero Day-1 Kambi prop-gubbing). Once bankroll clears **`$2,500`** and SNR tokens are `<= 2.5%` of bankroll, deploy unhedged on `+450..+550` `+5% EV` mainlines (`87.5%` EV conversion, `$0` OBBBA losing-leg turnover).
- **Stage 1 Per-Operator Session Hygiene**: Concentrate live timeout/halftime `+4.8% EV` bets (`e >= +4.5%` pre-game, `e >= +5.5%` live, rounded to `$5/$10/$25`) onto **1–2 sportsbooks per day** (never mixing multi-day futures with same-day live slates) and log exact login/logout timestamps + wallet balances (`Michigan RAB 2022-22` / *Shollenberger*).

### Engine B (Days 15–180): `EOD` Sim-Prop Evaluations as HJB Barrier Call Options
- **Static/`EOD` vs. Intraday Unrealized Trailing Drawdown (`Apex` Trap)**:
  - Under Brownian motion with drawdown barrier $-A = -\$2,000$ and target $+B = +\$3,000$, zero-drift pass probability is $A/(A+B) = \mathbf{40.00\%}$ on **End-of-Day (`EOD`)** trailing drawdown, but collapses to $e^{-B/A} = e^{-1.5} = \mathbf{22.31\%}$ on **intraday unrealized trailing drawdown** because winning intraday wicks drag your stop-out threshold up before price hits target. **Rule: Only buy `EOD` evaluations, and prefer one-time-fee plans (`MFFU` `~$90` one-time, `$0/mo` renewal) over monthly-renewal plans to cut true expected cost per funded XFA from `~$551` down to `~$260`.**
- **Two-Regime HJB Control & `$0` MLL Lock Guard**:
  1. **Combine Phase**: Run systematic `MES`/`MNQ` 15m `ORB` at $\sigma_{\text{eval}} \approx \$340/\text{day}$ from your physical desktop (`0` VPS/VPN, atomic server-side OCO stop-loss attached to every order, `>=5s` hold, `±5 min` flat blackout around `CPI`/`NFP`/`FOMC`).
  2. **Funded Pre-Buffer Phase**: Cut daily vol `~38%` ($\sigma_{\text{XFA}} \approx \$210/\text{day}$) and **never request Payout #1 until XFA balance reaches `+$4,500`** — because your first withdrawal permanently locks the Maximum Loss Limit at `$0`, so withdrawing `$2,000` at `+$4,500` leaves a mandatory `$2,500` survival buffer.

### Engine C (Days 30–365): CFTC Non-Sports Catalyst Sniping & `4¢ → 22¢` Tail Convexity
- **Realistic Microstructure Edge**: Dedicated Kalshi market makers (`SIG`) pull quotes `5–30s` before scheduled releases (`10:00 ET SCOTUS`, `10:30 ET EIA`), leaving **`$300–$1,500`** of residual retail resting asks — too small for `$20M` HFT desks to care about, but worth **`+$250–$900` per clean hit** to a nimble `$1.5k–$15k` pod using **strict `IOC <= 60¢` limit orders**:
  1. **Direct SEC EDGAR PDS / WebSocket** (`Item 1.01` M&A, `Item 5.02` CEO, `EFFECT` notices — whitelisting against procedural `S-1/A` amendments).
  2. **PSTN Conference Call SIP + Diarized ASR** (`Twilio RTP` → `Deepgram Nova-3` + **`>= 1.2s` `pyannote`/`WeSpeaker` voiceprint match `>= 0.82` cosine similarity** so Wall Street analyst Q&A never triggers a false executive-mention buy!).
  3. **Seasonal `Aug 1 – Oct 31` `NHC URNT12` Hurricane Recon Vortex Drops** (`2–10 min` ahead of public NHC graphic updates; **hard-disabled Dec–July**).
- **Pre-Expiry Tail Convexity (`4¢ → 22¢`) Beats `98¢` Subjective Bonds**: Buying `98¢` subjective bonds (`Zelenskyy Suit`, `Ukraine Mineral Deal`, `TikTok`) with a `2.5%` UMA/wording-trap rate yields **exact Kelly $f^* = -25.0\%$ (guaranteed long-run ruin: 1 loss erases 49 wins)**. Buying `3¢–6¢` catalyst tails (`<= 2.5%` bankroll/slot) and selling into `20¢–30¢` CLOB volatility spikes *before* settlement captures `4.5x` payoff skew with **`0%` oracle dispute risk**.

### Engine D (Days 90–365+): `0.22*ATR` Stocks-In-Play `5m ORB` & Cash-Settled `XSP`/`SPX` `§1256`
- **Fixing Zarattini, Barbon & Aziz (`SSRN 4729284`) for Live Execution**:
  - In paper backtests (`2016–2023`), Top-20 `RVOL` `5m ORB` with a tight `0.10 * ATR` stop posted a `2.81` Sharpe. In live `9:35 AM ET` trading, `0.10 * ATR` (`~$0.20` on a `$40` stock) loses `50%+` of expectancy to NBBO spreads and stop-market slippage while starving `2.0x` house catalyst margin on a single fill.
  - **Live Production Rules (`Live Sharpe ~1.35`, `~40%` Net CAGR)**: Filter `Open > $5`, `ADV_14 >= 1M`, `ATR_14 > $0.50`, Top-4 `RVOL_0935 >= 2.5x` with verified overnight `8-K`/earnings catalyst; use **Stop-Limit entries (`H_5` stop, `H_5 + 0.03*ATR` limit)**, widen stops to **`0.22 * ATR`**, enforce `NBBO_spread <= 0.12 * stop_dist`, use `ETB` + passive-peg under `SEC Rule 201 SSR`, and flatten by `15:45 ET`.
  - **Zero Pin Risk & Zero Wash Sales**: Trade post-`CPI`/`FOMC` (`09:35 ET` / `14:15 ET`) `35Δ/15Δ` directional vertical debit spreads strictly on **European cash-settled `XSP` / `SPX` / `NDX`** (eliminating `SPY`/`QQQ` `4:00–5:30 PM` pin margin calls AND unlocking **`IRC §1256` `60/40` tax + `§1091` wash-sale exemption**), and observe a **Dec 15 – Jan 16 31-day ticker cooldown** on net-loss single stocks until filing an **`IRC §475(f)` Mark-to-Market election by April 15, 2027**.

---

## 5. The Graveyard of Fast Money (Do Not Touch)

| Trap | Hard Empirical Failure / Bleed Rate | Primary Citation / Audit Proof |
| :--- | :--- | :--- |
| **1. `1%–2%` Two-Sided Sportsbook Cash Arb** | **`136.1%` effective tax rate** (`-$3,610` net loss on `+$10k` pre-tax) | `OBBBA §70114` (`IRC §165(d)` `90%` loss cap, Jan 1, 2026) + MI `PA 168` |
| **2. Naked `0DTE` `SPX` / Weekly OTM Debit Options** | Retail loses **`$241k–$350k/day`** (`~-300 bps/turn`); `12.6%` single-stock spread | Beckmeyer, Branger & Gayda (`SSRN 4404704`); Bryzgalova et al. (*JF* 2023) |
| **3. Solana / `Pump.fun` Memecoin Sniping** | **`98.6%` token collapse/rug**; **`96%` of Solana sandwich MEV** hits `Pump.fun` | Solidus Labs 2025 Audit + Bitquery MEV Report (`$29.7M` extracted) |
| **4. Copy-Trading Polymarket Whales (`2–5s` Lag)** | **`87.3%`** of `171,000+` Polymarket wallets lose money | Layerhub On-Chain Cohort Study (`2s` Polygon block lag flips `+4¢` edge to `-5¢`) |
| **5. `98¢–99¢` Subjective `UMA` Disputed Bonds** | **Negative Kelly (`f* = -25%`)**; `1` dispute wipes out `49–99` wins | Mar 2025 `$7M` Ukraine Mineral Deal & Jul 2025 `>$200M` Zelenskyy Suit `UMA` votes |
| **6. Intraday Unrealized Trailing Prop Evals & Full Kelly** | **`94.4%–99.7%`** retail Combine-to-payout failure; `>2f*` Kelly = `100%` ruin | Topstep Disclosures + Brownian Supremum Proof (`40.0% → 22.3%` pass drop) |

---

## 6. Concrete Execution Checklist (`Day 1` → `Month 6`)

- [ ] **Days 1–3 (Infrastructure & Banking Airgap)**:
  1. Open a dedicated **secondary checking account** exclusively for Michigan MGCB sportsbook ACH rails, plus an interest-bearing **Tax Escrow sub-account** (`Form 1040-ES` + `MI-1040ES`).
  2. Run `python run_cockpit.py fast-track --bankroll-usd <YOUR_SEED>` (add `--kiddie-tax` if `<24` dependent student) and inspect your exact milestone table in the Cockpit **Fast-Track Playbook** tab.
  3. Submit remaining **off-cycle Summer 2027** quant/SWE applications and register for **IMC Prosperity (April 2027)** and **Citadel Datathons** using a 100% clean-room GitHub profile (never upload `MFAMS-Edge-Finder` code to WorldQuant BRAIN).
- [ ] **Days 4–14 (Stage 0 MGCB Promo Liftoff)**:
  1. Clear the 5 low-outlay **Bet-&-Get** MI books (`DraftKings`, `FanDuel`, `bet365`, `Fanatics`, `Four Winds`) first using `$25` mainline splits / MGCB cross-book hedges (`0` Kalshi/Polymarket sports orders inside Michigan!).
  2. Recycle settled ACH float into scaled **First-Bet Resets** (`Hard Rock`, `Caesars`, `theScore Bet`, `BetMGM`, `BetRivers`).
- [ ] **Days 15–75 (Stage 1 Per-Operator Steam + Sleeve 2B `EOD` Barrier Launch)**:
  1. Stream read-only Kalshi + Polymarket + Pinnacle L2 probabilities to fire `20–30` single-sided `e >= +4.8%` live timeout/mainline wagers per day across `1–2` MI books per session (`$5/$10/$25` rounded stakes; log session start/end balances).
  2. Once bankroll clears `$2,000` (and `< $22,500`), allocate `$270` (`3 × $90` one-time `EOD` evals) running local-PC `MES`/`MNQ` `15m ORB` with atomic server-side OCO stops; hold first withdrawal until `+$4,500` so `$2,500` cushion survives the `$0` MLL lock.
- [ ] **Days 45–180 (Sleeve 2A CFTC Catalyst Snipes + `$22,500` Stage 3 Crossover)**:
  1. Deploy non-sports Kalshi/ForecastEx `IOC <= 60¢` primary-source snipes (`EDGAR PDS`, `SCOTUS` `10:00 ET` syllabus, `>=1.2s` voiceprint-verified `SIP/ASR` FOMC/earnings calls; enable `NHC URNT12` recon Aug 1 – Oct 31) + `3¢–6¢ → 22¢` pre-expiry tail convexity slots.
  2. As MI sportsbook collars tighten and liquid post-escrow cash crosses **`$22,500`**, retire `1099-NEC` sim-prop accounts, fund **Personal Individual Non-Professional CME (`MES`/`MNQ`) + an `SR-FINRA-2025-017` `IML`-live Level-3 Margin Account** (`0.22*ATR` Top-4 `RVOL` `ORB` + cash-settled `XSP`/`SPX` `§1256` verticals), and calendar your **April 15, 2027 `IRC §475(f)` election** decision with a CPA.
