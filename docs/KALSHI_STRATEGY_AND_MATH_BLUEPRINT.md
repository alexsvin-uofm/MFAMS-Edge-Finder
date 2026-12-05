# Kalshi Net-New Strategy, Directional Prediction & Tail-Parlay Math Blueprint

**Scope:** Research & Quantitative Math Blueprint for `C:\Users\alexa\MFAMS-Edge-Finder` (strictly **read-only**; zero repository files modified)  
**Tracks:** Track 1 (`$1,500` Personal High-Growth) & Track 2 (`$25,000` MFAMS Club Mandate, `$23,125` Hard Principal Floor)  
**Jurisdiction:** University of Michigan (Ann Arbor, MI) — *KalshiEX LLC v. Schuler* (6th Cir., Sept 25, 2026) & `OBBBA §70114` compliant  
**Numerical Verification:** Every table, fee, copula value, Lundberg root, and Monte Carlo breach rate below was computed in Python using Kalshi's exact centicent ceiling (`ceil(raw * 10000 - 1e-11) / 10000`) and exact deterministic numerical quadrature (20-point Drezner–Wesolowsky Gauss–Legendre for bivariate Gaussian; chi-square/Gaussian mixture quadrature for Student-$t_5$, eliminating the `~3–8 bps` Monte Carlo variance of `ParlayCorrelationPricer`'s default `samples=20000` mode).

---

## 1. Executive Summary & Novelty / Exclusion Audit Matrix

This blueprint isolates **7 genuinely net-new Kalshi monetization strategies (`S-NEW-1..S-NEW-7`)** that have zero overlap with the 24+ implemented pods/engines or backlogged research items in `HANDOFF.md` and `TO_BE_IMPLEMENTED.md`, paired with rigorous mathematical evaluation frameworks for **directional prediction (R2)** and **low-probability parlays/combos (R3)** across both MFAMS capital tracks **(R4)**.

### Key Quantitative Conclusions
1. **Six Actionable Non-Sports Edges (`S-NEW-1..S-NEW-6`) `[NON-SPORTS — MI LEGAL]` + One Out-of-State Sports Model (`S-NEW-7`)**: Exploiting Kalshi-native rules omitted from existing pods—specifically **Collateral Return velocity**, **`tapered_deci_cent` (`$0.001`) tail-zone micro-spreads**, **non-sports MVE synthetic replication & 3s HVM RFQ gating**, **Settlement-Bound floor vacuums**, **Kalshi `3.50%` APY vs. Polymarket `0%` USDC `ASW` arbitrage**, and **Range vs. Above-$K$ 3-leg parity**.
2. **Directional Prediction Reality Check (R2)**: At `$0.50` (`M=1`), taker break-even edge is **`2.749c`** per contract (`1.0c` half-spread + `1.749c` fee), meaning a statistically calibrated signal (`BSS > 0`) still bleeds money if $|\Delta p| < \Delta p^*_{\text{taker}}$. Furthermore, **directional `post_only` orders suffer a Winner's Curse** (filling `90%` on toxic reversals and `10%` on rallies, turning `+1.251c` `IOC` alpha into `-0.900c` maker loss), and Tier-1 Fee Rebates (`2M` eff vol = `$4.0M` notional / `$140k` gross fees) are unreachable at `$1.5k`/`$25k` scale.
3. **Tail-Parlay Asymmetry (R3)**: Below `10c`, Kalshi's quadratic fee approaches a **`7.00%` taker / `3.50%` un-rebated combo maker** flat tax on stake (or **`50%–200%`** on `C=1` legacy `$0.01` FCM displays). Naive uncorrelated multi-leg lottos lose **`-22.0%` to `-26.1%` ROI**, whereas `+EV` tail combos require **unpriced positive copula dependence ($\rho \ge 0.50$, Student-$t$ $\nu=5$)** on **non-SGP cross-domain MVEs** or **passive `NO` RFQ quoting** (`+1.70%` ROC) against retail Moshrefi overpricing.
4. **Principal-Floor Math (R4)**: Standard Quarter-Kelly ($\kappa = 0.25$) on `$25,000` yields a **`57.94%` continuous (`63.62%` discrete skewed-binary MC)** breach of the `$23,125` club floor. Enforcing **Busseti–Ryu–Boyd (2016)** (`<= 5%` breach) requires **$\kappa_{\text{principal}} \le 0.05$** or **Surplus-Capital Quarter-Kelly** (`0.25` on the `$1,875` surplus = `1.875%` effective Kelly, `0.0264%` continuous / `0.27%` Kalshi-only seq MC breach) plus strict **`<= $7.50–$25.00` total correlated-slate caps** and **surplus-throttled / `<= 6%` vol Alpaca** (`0.00%–0.07%` joint 1-yr breach).

### Novelty & Exclusion Audit Matrix
| Excluded Category (`HANDOFF.md` / `TO_BE_IMPLEMENTED.md`) | Existing Coverage (Not Re-Proposed) | How `S-NEW-1..S-NEW-7` Are Strictly Disjoint |
| :--- | :--- | :--- |
| **Implemented Pods (`Pod1..Pod6`)** | `KXTSA`, `XTracker`, `KXRT`, NCAAB portal/Prelec (`Pod2`), `KXEARN-*` (`Pod3`), `KXHIGH*` `METAR` (`Pod4`), `KXBTC15M` TWAP & ladder (`Pod5`), `P1-14..24` + `erfcx` (`Pod6`). | None of `S-NEW-1..7` rely on `METAR`, `BRTI`, `MixMCP` silence, `BartTorvik`/Prelec, or `P1-14..24` alt-data feeds. |
| **Implemented Niche & Cross-Asset (`P1-14..24`, `SPXW`/`ZQ`)** | `KXCPI` `0.05%` cliff, `By Date` single-trigger monotonicity (`P1-15`), PGA cut (`P1-16`), Senate/SCOTUS clocks (`P1-17`), `KXMORTGAGE`..`KXTARIFFREVENUE` (`P1-18..24`), `KXINX`-`SPXW` wedge, ETF dispersion, `ZQ` FOMC jump. | `S-NEW-4` uses multi-period **Settlement Floors** (auto-cancel & early cash release), not `By Date` (`P1-15`); `S-NEW-6` bridges **separate Range vs. Above-$K$ events**, omitted by `MultiStrikeCompletenessScanner`. |
| **Implemented Rebate, Parlay & Toxicity Engines** | `LipQueueShieldedMakerStrategy` (`1/5th` ref price, dual-bid complete-set, `CLIFF`, `60d DMM`), `MultiStrikeCompletenessScanner`, `BondCarryWipeoutAnalyzer`, `TailConvexityResaleOptimizer`, `ParlayCorrelationPricer` (sports SGP/Moshrefi `NO`), `fast_track_wealth.py`. | `S-NEW-1` exploits Kalshi's native **Collateral Return** rule; `S-NEW-2` exploits **`0.1c` subpenny micro-spreads & centicent rounding**; `S-NEW-3` adds **non-sports MVE LP replication + 3s RFQ confirm gating**; `S-NEW-5` exploits **Kalshi `3.50%` APY vs. Polymarket `0%` USDC `ASW`** on 60–180d status-quo `NO`s; `S-NEW-7` models **alternate-line sports derivatives & Skellam zero-mass**. |
| **Backlogged (`OR-01..05`, `AL-01..07`, `FT/EQ/DX/OP`)** | Live pollers (`OR-01..05`), Polygon fresh-wallet (`AL-01`), liquidation cascades (`AL-02`), airport EMOS (`AL-03`), CEO/IRT/GP (`AL-04..06`), FAA/GOES/crt.sh/CFTC (`AL-07`), equities/sim-prop (`FT/EQ`). | Zero overlap with any `OR`, `AL`, `FT`, `EQ`, `DX`, or `OP` backlog item. |
| **Permanently Rejected (`TO_BE_IMPLEMENTED.md` §6)** | `F-1` pump-and-dumps, 2-sided `1–2%` sportsbook arb under `OBBBA §70114`, MI-side Kalshi/Poly sports orders, Poly 5m BTC, lagged copy-bots, `98c` UMA bonds, naked `0DTE`, `Pump.fun`, `Apex` trailing combines, online blackjack. | Every rejected idea stays **permanently banned**; all sports execution (`S-NEW-7`, sports parlays) is tagged out-of-state / read-only MI. |

---

## 2. Verified Kalshi Rules, Contract Specifications & Fee Schedule

All mechanics below were cross-verified against Kalshi API/Help documentation (`kalshi.com/fee-schedule`, `docs.kalshi.com`) and `edge_finder/models.py` (`FeeEngine`).

### 2.1 Core Contract, Settlement, Interest & Incentive Specifications
| Mechanism | Verified Rule / Formula | Exact Operational & Quantitative Details |
| :--- | :--- | :--- |
| **Standard Taker Fee** | $\text{Fee}_{\text{taker}} = \lceil M \cdot 0.07 \cdot C \cdot P(1-P) \rceil_{0.0001}$ | $P \in (0,1)$ in USD, $C$ contracts, $M \in \{1.0, 0.5\}$ series multiplier. Direct Kalshi accounts round up to the **centicent (`$0.0001`)**; legacy/external FCM displays may round to `$0.01`. Peaks at `$0.50` (`$1.75` / 100 cts when $M=1$). |
| **Standard Maker Fee** | `$0.00` (`M_{\text{mk}} = 0`) on standard series; $\lceil M \cdot 0.0175 \cdot C \cdot P(1-P) \rceil_{0.0001}$ on designated series | Standard weather, politics, alt-data, cultural, and long-dated series use `fee_type = "quadratic"` (`$0.00` maker). ~160+ high-volume series (CPI, Fed, S&P/Nasdaq, major sports, crypto) use `fee_type = "quadratic_with_maker_fees"` (`0.0175`, 25% of taker, peak `$0.4375` / 100 cts). Query `GET /trade-api/v2/series/{series_ticker}` and `/series/fee_changes` dynamically. Cancels are `$0`. |
| **Multivariate Events (`MVE` / Combos) & RFQ** | Payout $\le \$1.00$; Taker `0.07`; Combo Maker `0.035` (`50%` of taker, excl. uncorr. NFL) | Listed via `/events/multivariate` (`mve_collection_ticker`, `mve_selected_legs`), executed mainly via two-step RFQ (`Accept` -> maker `Confirm`, ~3s HVM confirm window). **Non-sports MVEs** exist across politics, elections, macro, and international affairs. **`CLIFF` (25%) applies exclusively to Sports Prop Combo Component Legs**—never to non-sports MVEs and never as a discount on combo-book maker fees. |
| **Price Grids & Subpenny Precision** | `linear_cent` (`$0.01`), `deci_cent` (`$0.001`), `tapered_deci_cent` | `tapered_deci_cent` uses **`$0.001` (`0.1c`) ticks inside `[0.00, 0.10]` and `[0.90, 1.00]`**, and `$0.01` ticks inside `(0.10, 0.90)`. API v2 exposes 4-decimal `*_dollars` strings and 2-decimal `*_fp` quantities. Always parse `price_ranges` per market. |
| **Settlement & Collateral Return** | `$0` settlement fee; ~3h settlement; **Collateral Return** on mutually exclusive groups | Same-market `YES + NO` nets automatically. **Collateral Return** (opt-in) immediately releases $(k-1)\cdot\$1.00$ excess collateral on $k$ mutually exclusive `NO` positions ($\text{Net\_Locked} = 1 - \sum p_i$), subject to: **(a)** freed cash **cannot** be reused in the *same* event, **(b)** exit/sell orders are **rejected** if freed cash is deployed elsewhere, and **(c)** setting locks per-event on the **first order** (including resting/canceled orders; use a separate API subaccount to switch). **Settlement Bounds/Floors** auto-cancel `YES <= floor` and `NO >= 1 - floor` when raised (**FCM clearing members** do *not* get dynamic cash release). |
| **Resting Cash & Open Collateral APY** | **`3.50%` APY** (variable) on cash **AND** open-position collateral | Requires average monthly portfolio balance (cash + positions) **`>= $250`**. Accrues daily at 12:00 AM ET on **both** cash and open collateral. Therefore, **intra-Kalshi incremental APY between cash and open positions is `0.00%` (`3.50% - 3.50%`)**; `3.50%` APY is strictly an *external* carry advantage over `0%` USDC venues (Polymarket). |
| **Incentives (`LIP`, `DLP/DMM`, `Fee Rebate`)** | `LIP` `1/s` snapshots; `Fee Rebate` `15%/30%/50%+` | `LIP` (Rule 3.13(f)): `1/s` snapshots vs `1/5th Target Size` ref price; `<$1.00` period payout truncates to `$0`. **Fee Rebate Program**: monthly `Effective Volume = sum(P*(1-P)*C) >= 2,000,000` (Tier 1 `15%`) requires **`8,000,000` contracts / `$4,000,000` notional @ `50c`** and **`$140,000` gross `M=1` taker fees** (**`5.60x`** a `$25,000` bankroll), plus liquidity share—**non-actionable at `$1.5k`/`$25k` scale**. |
| **Rate Limits & Safety Brakes** | `Basic` `200R/100W`, `Advanced` `300R/300W` tokens/s | Default REST call = `10` tokens (`HTTP 429` on burst exhaustion). Supports `GTC`/`IOC`/`FOK`, `post_only`, `reduce_only`, `STP`, and rolling 15s `order_groups` auto-cancel brake. |

### 2.2 Python-Verified Kalshi Exact Fee Table
| Contract Price $P$ | Taker `C=1` (`M=1`, Direct `$0.0001`) | Taker `C=1` Stake % | Legacy FCM `C=1` (`$0.01` Ceil) | Taker `C=100` (`M=1`) | Taker `C=100` (`M=0.5`) | Desig. Maker `C=100` (`0.0175`) | Combo Maker `C=100` (`0.035`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$0.005** | `$0.0004` | `8.00%` | `$0.01` (`200.00%`) | `$0.0349` | `$0.0175` | `$0.0088` | `$0.0175` |
| **$0.010** | `$0.0007` | `7.00%` | `$0.01` (`100.00%`) | `$0.0693` | `$0.0347` | `$0.0174` | `$0.0347` |
| **$0.020** | `$0.0014` | `7.00%` | `$0.01` (`50.00%`) | `$0.1372` | `$0.0686` | `$0.0343` | `$0.0686` |
| **$0.050** | `$0.0034` | `6.80%` | `$0.01` (`20.00%`) | `$0.3325` | `$0.1663` | `$0.0832` | `$0.1663` |
| **$0.100** | `$0.0063` | `6.30%` | `$0.01` (`10.00%`) | `$0.6300` | `$0.3150` | `$0.1575` | `$0.3150` |
| **$0.250** | `$0.0132` | `5.28%` | `$0.02` (`8.00%`) | `$1.3125` | `$0.6563` | `$0.3282` | `$0.6563` |
| **$0.500** | `$0.0175` | `3.50%` | `$0.02` (`4.00%`) | `$1.7500` | `$0.8750` | `$0.4375` | `$0.8750` |
| **$0.750** | `$0.0132` | `1.76%` | `$0.02` (`2.67%`) | `$1.3125` | `$0.6563` | `$0.3282` | `$0.6563` |
| **$0.900** | `$0.0063` | `0.70%` | `$0.01` (`1.11%`) | `$0.6300` | `$0.3150` | `$0.1575` | `$0.3150` |
| **$0.950** | `$0.0034` | `0.36%` | `$0.01` (`1.05%`) | `$0.3325` | `$0.1663` | `$0.0832` | `$0.1663` |

---

## 3. R1: Seven Net-New Kalshi Monetization Strategies (`S-NEW-1..S-NEW-7`)

### `S-NEW-1` `[NON-SPORTS — MI LEGAL]` — Mutually-Exclusive Group `NO`-Basket "Collateral Return" Velocity Harvester
* **Kalshi Rule Exploited:** Native **Collateral Return** toggle on $m$-outcome mutually exclusive non-sports slates (multi-candidate elections, Oscar/Grammy awards, Fed/CPI multi-bracket distributions, multi-city events) where standard maker fees are **`M = 0` (`$0.00`)**.
* **Mathematical Edge & Velocity Equation:** Buying $k = |S| \ge 2$ uniform `NO` contracts across distinct mutually exclusive outcomes guarantees at least $k - 1$ of those `NO`s settle to `$1.00`. Thus excess collateral $(k-1)\cdot \$1.00$ is immediately released, leaving:
  $$\text{Net\_Locked} = \sum_{i \in S}(1 - p_i) - (k - 1) = 1 - \sum_{i \in S} p_i, \qquad V_m = \frac{\sum_{i \in S}(1 - p_i)}{\max(\varepsilon,\, 1 - \sum_{i \in S} p_i)}$$
  For non-uniform leg sizes $q_i \ge 0$, $\text{Net\_Locked} = \max\!\left(0,\, \max_{j \in S} q_j - \sum_{i \in S} q_i p_i\right)$. Because Kalshi already pays `3.50%` APY on open collateral, the net return on locked capital equals the `NO`-side optimism edge plus the **external redeployment wedge** $(r_{\text{opp}} - 3.50\%)$ earned by deploying the freed cash into *other* `+EV` non-event Kalshi pods:
  $$\mathbb{E}[\text{ROC}_{\text{basket}}] = \frac{\sum_{i \in S}(p_i - p_i^{\text{true}}) - \text{Fees}_{\text{mk}}}{\text{Net\_Locked}} + \frac{(r_{\text{opp}} - 0.035)\cdot \frac{T}{365} \cdot (k - 1)}{\text{Net\_Locked}}$$
* **Worked Python Example:**
  - *2-leg slate* ($p_1 = 0.40, p_2 = 0.35$): `NO` outlay = `$0.60 + $0.65 = $1.25`; Collateral Return = `$1.00`; $\text{Net\_Locked} = \mathbf{\$0.25}$; **$V_m = 5.00\times$**.
  - *4-leg slate* ($p = [0.30, 0.25, 0.20, 0.15]$, $\sum p_i = 0.90$): Gross `NO` outlay = **`$3.10`**; Collateral Return = **`$3.00`**; $\text{Net\_Locked} = \mathbf{\$0.10}$; **$V_m = 31.00\times$**. Note that on a complete $m$-outcome slate this payoff is economically equivalent to buying `1 YES` on the unbought `10c` complement; the **`$0.0530` (`+53.01%` at 30d)** / **`$0.1590` (`+159.04%` at 90d)** wedge on `$3.00` freed cash (at `r_opp = 25%` vs `3.50%`) measures **avoided lockup drag relative to an un-netted 4-leg `NO` basket** (not excess alpha over holding cash directly in the `25%` pod + `$0.10` complement).
* **Capacity & Operational Traps:** Capacity `$2k–$15k` per major political/award slate. **Mandatory Kalshi rules & traps:** (1) freed cash **cannot** be reused inside the *same* event, (2) selling/exiting any `NO` leg is **rejected** if freed cash is deployed elsewhere, (3) Collateral Return locks per-event on the **very first order** (even if canceled)—isolate into a dedicated API subaccount, (4) **Gross Initial Outlay Constraint:** you must hold full **gross outlay** (`$3.10/set`) *before* Collateral Return settles—e.g., `$60`/`$350` `Net_Locked` on a `31.00x` slate would demand `$1,860`/`$10,850` (`124%` of track capital), so size by **gross outlay** first, and (5) **Partial-Fill $V_m$ Collapse:** filling `q = [100, 10]` instead of `[100, 100]` on `[0.40, 0.35]` leaves `$66.50` outlay and `$56.50` locked, collapsing $V_m$ from `5.00x` to **`1.18x`** with unbalanced directional exposure.
* **Track Sizing:** Track 1 (`$1,500`): max **`$300–$600` Gross Initial Outlay** AND max `$30–$60` **Net\_Locked** per slate (`<= $10–$20` `Net_Locked` on `31x` slates), `<= 2` slates. Track 2 (`$25,000` / `$8,750` Kalshi sleeve): max **`$2,500–$4,000` Gross Initial Outlay** AND max `$150–$350` **Net\_Locked** (`<= $80–$130` `Net_Locked` on `31x` slates), within the `$656` Kalshi drawdown risk budget.

### `S-NEW-2` `[NON-SPORTS — MI LEGAL]` — `tapered_deci_cent` (`$0.001`) Tail-Zone Micro-Spread & Fee-Rounding Arbitrage
* **Kalshi Rule Exploited:** Kalshi's `tapered_deci_cent` tick grid (`$0.001` ticks inside `[0.00, 0.10]` and `[0.90, 1.00]`, `$0.01` inside `(0.10, 0.90)`) paired with centicent fee rounding (`$0.0001`). Distinct from `LipOptimalPlacementEngine` (`1/5th` LIP target snapping) and `TailConvexityResaleOptimizer` (directional 2x resale).
* **Mathematical Edge & Fee Equation:** On books where retail/UI orders rest on integer cents (e.g., `2.0c` bid / `3.0c` ask, or `99.0c` bid wall / `100c`), posting `post_only` subpenny quotes `0.1c` inside captures `0.7c–0.8c` spreads at negligible quadratic fees. Let $\text{Net\_Spread} = (P_{\text{ask}} - P_{\text{bid}}) - \frac{\text{Fee}_{\text{mk}}(C, P_{\text{bid}}) + \text{Fee}_{\text{mk}}(C, P_{\text{ask}})}{C}$:
  $$\mathbb{E}[\text{RT\_PnL}_{\text{subpenny}}] = (1 - q_{\text{jump}})\cdot \text{Net\_Spread} - q_{\text{jump}} \cdot L_{\text{jump}} \implies q^*_{\text{jump}} = \frac{\text{Net\_Spread}}{\text{Net\_Spread} + L_{\text{jump}}}$$
  *(Note: integer-cent retail UI resting assumptions must be verified empirically per L2 book via `price_ranges` and live depth snapshots; also watch the **`0.100 <-> 0.11` / `0.900 <-> 0.89` `10x` tick discontinuity**, where tick size jumps abruptly from `$0.001` to `$0.01`.)*
* **Worked Python Example:**
  - *Lower tail (`2.1c` bid / `2.9c` ask, `0.8c` gross spread)*: On `M=0` series, round-trip fee = **`$0.00`**, net capture = **`$0.0080/ct`** (`38.1%` on `2.1c` bid). On `0.0175` designated-maker series, round-trip fee = **`$0.0009` (`C=1`)**, **`$0.0086` (`C=10`)**, **`$0.0853` (`C=100`)**, leaving **`$0.007147/ct`** (`$0.0071/ct` at `C=1`, **`33.81%–34.03%`** return on `2.1c` capital).
  - *Upper tail (`99.1c` queue-jump ahead of `99.0c` wall / `99.8c` ask, `0.7c` spread)*: Designated-maker round-trip fee = `$0.0003` (`C=1`), `$0.0020` (`C=10`), `$0.0192` (`C=100`), netting **`$0.0067–$0.006808/ct`**.
  - *Adverse-Selection Jump Bounds:* On `2.1c/2.9c`, a toxic news jump to `20.0c` (`L = $0.1710/ct`) gives breakeven $q^*_{\text{jump}} = \mathbf{4.47\%}$ (`M=0`) or **`4.01%`** (`0.0175` maker, `C=100`); a worst-case `0.1c -> 20.0c` gap (`L = $0.1990/ct`) drops $q^*_{\text{jump}}$ to **`3.86%`** (`M=0`) / **`3.47%`** (`0.0175`). **Upper-Tail Crash Bound (`99.1c -> 0c` wipeout):** $L_{\text{jump}} = \$0.9910/\text{ct}$ (`145.6x` capture!), yielding **$q^*_{\text{jump}} = 0.682\%$ (`< 1 in 146.6` fills)**; a `200`-contract upper-tail fill wiping out loses **`$198.20`** (`30.2%` of Track 2's `$656` Kalshi risk budget), so cap upper-tail resting size unless pre-dispute recycled.
* **Capacity & Failure Modes:** Capacity `$500–$3,000` per tail book; fails when HFT subpenny penny-jumpers race the `0.1c` inside tick or before scheduled binary catalysts (pull quotes `120s` pre-event).
* **Track Sizing:** Track 1 (`$1,500`): `10–50` contracts on `2c–9c` legs (`$0.21–$4.50` risk) or `10–25` contracts on `99.1c+` (`$10–$25`). Track 2 (`$8,750` Kalshi): `50–200` contracts per verified non-sports `tapered_deci_cent` book (`<= $200` max tail-jump exposure).

### `S-NEW-3` `[NON-SPORTS — MI LEGAL]` — Non-Sports Multivariate Event (`MVE`) Synthetic Replication & 3s HVM RFQ Adverse-Selection Arbitrage
* **Kalshi Rule Exploited:** Non-sports MVEs (`/events/multivariate`, politics/elections/macro/world events) settled via two-step RFQ (`Accept` -> `Confirm` with ~3s HVM confirm window). Explicitly extends `ParlayCorrelationPricer` (`S12_PARLAY_COMBO_NEGRISK`) with **(a) LP/Fréchet super-replication against single-event `M=0` CLOBs**, **(b) 3s RFQ confirm-window toxic-flow gating**, and **(c) political/macro latent correlation ($\rho \in [0.40, 0.85]$)**.
* **Mathematical Edge & Fee Equation:** Let single-event marginal `NO` prices be $1 - p_1, 1 - p_2$ on `M=0` books, and combo price be $P_{\text{MVE}}$.
  1. *Model-Free Fréchet Super-Replication:* Because $\mathbf{1}_{A \cap B} + \mathbf{1}_{A^c} + \mathbf{1}_{B^c} \ge 1$ identically ($\mathbf{=2}$ when $(0,0)$), buying `MVE YES` + `Leg1 NO` + `Leg2 NO` is guaranteed `>= $1.00` whenever:
     $$P_{\text{MVE,ask}} + (1 - p_1)_{\text{bid}} + (1 - p_2)_{\text{bid}} + \text{Fee}_{\text{MVE,taker}} < \$1.00$$
  2. *3s HVM RFQ Maker Gate:* Combo maker fee is the **un-rebated** `0.035 * C * P * (1 - P)` (`CLIFF` = `0%` on non-sports MVEs). During the 3s `Confirm` window, re-evaluate $\Delta_{\text{leg}} = \max_i |p_i(t_{\text{conf}}) - p_i(t_{\text{acc}})|$ and cancel if legs moved adversely.
* **Worked Python Example:**
  - *Fréchet Replication (`p1=0.55` Senate, `p2=0.60` House, `rho=0.75`)*: Fréchet bounds = **`[0.1500, 0.5500]`** (Indep = `0.3300`, Gauss = `0.4604` [`0.460429`], Student-$t_5$ = **`0.4605`** [`0.460473`]). Buying `MVE YES @ 12.0c` (taker `C=100` fee `$0.7392` = `$0.0074/ct`) + `NO1 @ 45.0c` (`M=0`) + `NO2 @ 40.0c` (`M=0`) costs **`$0.9700 + $0.0074 = $0.9774`** for `>= $1.00` payout = **`+$0.0226/ct`** minimum locked arb (`+$1.0226` if both lose).
  - *3s RFQ Confirm Gate (`NO @ 50.0c`, un-rebated `0.035` fee = `$0.0088/ct`)*: Unchecked RFQ where `35%` of fills are toxic news shifts (`E[NO]=0.38`) vs `65%` retail (`0.54`) yields `E[NO|fill] = 0.4840` -> **`-$0.0248/ct` loss**. Filtering toxic leg moves during the 3s confirm window cuts toxic fills to `5%`, lifting `E[NO|confirm] = 0.5320` -> **`+$0.0233/ct` net profit**.
* **Capacity & Failure Modes:** Capacity `$1k–$10k` per political/macro MVE; primary risk is partial-fill leg risk on single-event CLOBs and forgetting that `CLIFF` does **not** apply to non-sports MVEs.
* **Track Sizing:** Track 1 (`$1,500`): `<= $30–$60` per MVE lock (`2–4%`). Track 2 (`$8,750` Kalshi): `<= $200` per Fréchet lock; `<= $25` unhedged directional MVE quote (`0.10%` of `$25k`).

### `S-NEW-4` `[NON-SPORTS — MI LEGAL]` — Incremental Settlement-Bound / Milestone-Floor Liquidation-Wedge & Redeployment Float
* **Kalshi Rule Exploited:** Kalshi's **Settlement Bounds / Floors** on multi-period milestone contracts (disjoint from `P1-15` single-trigger `By Date`). When Kalshi raises settlement floor $F$, it **auto-cancels** all resting `YES <= F` and `NO >= 1 - F` orders and releases floor collateral on direct Kalshi accounts (**FCM clearing accounts do NOT release floor cash dynamically**).
* **Mathematical Edge & Fee Equation:** Two distinct monetization legs: (a) **post-floor-raise liquidity vacuum** (resting `post_only` bids at $F + \delta$ immediately after Exchange auto-cancel wipes retail maker queues), and (b) **redeployment opportunity wedge** on early released cash $C_{\text{rel}} = C \cdot F$:
  $$\text{Float\_Value} = (r_{\text{opp}} - 0.035) \cdot \frac{T_{\text{rem}}}{365} \cdot (C \cdot F)$$
  *(Strictly avoids double-counting Kalshi's `3.50%` APY, which already accrues on open collateral.)*
* **Worked Python Example:** Holding `1,000` `YES` @ `40c` (`$400` outlay) when floor raises from `0c` to `25c` releases **`$250`** cash early. Redeploying `$250` into `r_opp = 25%` active Kalshi pods over $T_{\text{rem}} = 30\text{d} / 60\text{d} / 90\text{d}$ yields **`$4.42` / `$8.84` / `$13.25`** incremental alpha above Kalshi's `3.50%` baseline, while posting `post_only` at `25.5c–26.0c` captures post-cancel spread vacuums.
* **Capacity & Failure Modes:** **Scarce eligible-series liquidity risk**—very few non-sports Kalshi series enable dynamic Settlement Floors, and FCM accounts receive zero early cash release. Never deploy without verifying live series `settlement_floor` metadata.
* **Track Sizing:** Opportunistic only (`<= 2%` Track 1 `$30`, `<= $150` Track 2) gated on confirmed direct Kalshi clearing and live L2 depth.

### `S-NEW-5` `[NON-SPORTS — MI LEGAL]` — Cross-Venue Capital-Lockup Arbitrage (Kalshi `3.50%` APY vs. Polymarket `0%` USDC `ASW` Wedge) on Objective Status-Quo `NO`s
* **Kalshi Rule Exploited:** Kalshi pays **`3.50%` APY** on open-position collateral (`>= $250` avg balance) with `$0` maker fees (`M=0`) and CFTC objective settlement (`$0` dispute bond), whereas Polymarket pays **`0%` APY** on locked USDC and exposes `60–180d` positions to `48–96h` UMA DVM lag + `$500–$750` dispute risk (**Gebele & Matthes 2026 `ASW`**). Disjoint from single-venue `BondCarryWipeoutAnalyzer` (`92c–99.5c` hold vs `99c` recycle).
* **Mathematical Edge & Fee Equation:** Funded **strictly from idle Tranche-C / low-velocity reserve** (never displacing active `25%+` working-capital pods where $r_{\text{opp}} \gg 3.50\%$), deploy into `60–180d` objective status-quo `NO`s whenever:
  $$\mathbb{E}[\alpha_{\text{raw}}] + 0.035 \cdot \frac{T}{365} > r_{\text{hurdle}} \cdot \frac{T}{365}$$
* **Worked Python Example:** `120`-day objective status-quo `NO` (`M=0` maker @ `94.0c`, $P_{\text{true,NO}} = 96.0\%$):
  - **Kalshi:** Raw alpha = `+2.13%` + `3.50%` APY carry (`+1.15%` over 120d) = **`+3.28%` (`9.97%` annualized)** with `$0` UMA lag.
  - **Polymarket:** Raw alpha `+2.13%` minus `0.50%` expected UMA dispute/DVM friction (`123d` lockup) at `0%` APY = **`+1.63%` (`4.83%` annualized)**—less than half Kalshi's net annualized yield!
* **Capacity & Failure Modes:** Capacity `$5k–$25k+`. Fails if funded from high-turnover pod capital (`r_opp = 30%+` creates negative opportunity cost) or if `3.50%` variable APY drops or average balance falls below `$250`.
* **Track Sizing:** Track 1 (`$1,500`): **Skip** during active compounding (use `$1,500` in fast-turn pods; only park idle weekend/waiting cash >= `$250`). Track 2 (`$8,750` Kalshi): Park `15–25%` (`$1,300–$2,200`) idle Tranche-C reserve into verified objective `M=0` status-quo `NO`s when active pod capacity is saturated.

### `S-NEW-6` `[NON-SPORTS — MI LEGAL]` — Cross-Product Range vs. Cumulative Above-$K$ 3-Leg Parity
* **Kalshi Rule Exploited:** Kalshi often lists **separate** Range events ($R = \{a < S \le b\}$) and Threshold events ($T_a = \{S > a\}$, $T_b = \{S > b\}$) on the same underlying (`KXINX`, `KXFED`, `KXCPI`, `KXBTC`, `KXHIGH`), which `MultiStrikeCompletenessScanner` (single-slate only) does not cross-check.
* **Mathematical Edge & Fee Equation:** Exact indicator identities (assuming strict `>` on thresholds and `(a, b]` on ranges):
  1. **Lower-Bound 3-Leg Lock ($\equiv \$1.00$):** $\mathbf{1}_R + \mathbf{1}_{\text{NO}_a} + \mathbf{1}_{T_b} \equiv 1 \implies \text{Ask}(R) + \text{Ask}(\text{NO}_a) + \text{Ask}(T_b) + \text{Fees}_3 < \$1.00$
  2. **Upper-Bound 3-Leg Lock ($\equiv \$2.00$):** $\mathbf{1}_{\text{NO}_R} + \mathbf{1}_{T_a} + \mathbf{1}_{\text{NO}_b} \equiv 2 \implies \text{Ask}(\text{NO}_R) + \text{Ask}(T_a) + \text{Ask}(\text{NO}_b) + \text{Fees}_3 < \$2.00$
* **Worked Python Example (`C=100`):**
  - *Trade 1 (`Ask(R)=28c`, `Ask(NO_a)=38c`, `Ask(T_b)=31c`, Sum = `$97.00`)*: At `M=1.0` all-taker, 3-leg fees = `$4.5577` -> **Net `-$1.5577` (`-1.53%` ROC)**! Trade 1 only clears `+EV` when **`M=0.5`** (`Fees = $2.2789`, **Net `+$0.7211` / `+0.73%` ROC**), when **Sum `<= $94.00`** at `M=1.0` (e.g., `27c + 37c + 30c = $94.00`, `Fees3 = $4.4814`, **Net `+$1.5186` / `+1.54%` ROC**), or via **Hybrid Execution** (`2` passive legs @ `38c`, `31c` + `1` taker leg @ `28c` on `28c+38c+31c=$97.00`): on **`M=0` weather (`KXHIGH`)**, `Fee = $1.4112` (**Net `+$1.5888` / `+1.61%` ROC**); on **`0.0175` designated index/macro/crypto (`KXCPI`/`KXFED`/`KXINX`/`KXBTC`)**, `mk@38c ($0.4123) + mk@31c ($0.3744) + tk@28c ($1.4112) = $2.1979` (**Net `+$0.8021` / `+0.81%` ROC**).
  - *Trade 2 (`Ask(NO_R)=70c`, `Ask(T_a)=60c`, `Ask(NO_b)=64c`, Sum = `$194.00`)*: At `M=1.0`, `Fees = $4.7628`, **Net `+$1.2372` (`+0.62%` ROC)**; at `M=0.5`, `Fees = $2.3814`, **Net `+$3.6186` (`+1.84%` ROC)**.
* **Capacity & Failure Modes:** Capacity `$1k–$8k` per macro/index release. **Three critical traps:** (1) **Zero cross-event Collateral Return netting** across separate Range vs. Above-$K$ events (requires full `$97–$194` cash lockup until settlement), (2) **Boundary tie-equality** (`>` vs `>=` at $a$ and $b$—if both $R$ and $T_a$ include $S=a$, payout can drop or double-count, creating false `BUTTERFLY_CONVEXITY` alerts), and (3) **Non-Atomic 3-Leg Legging Risk**—if 1 passive leg fills at `38c`, the remaining leg misses, and you flatten via taker after a `-2c` move (`36c`), realized loss is **`-$3.61` (`M=0`) to `-$4.03` (`0.0175`)** per 100-contract leg (wiping out `2–5` successful locks).
* **Track Sizing:** Track 1 (`$1,500`): `<= $100` locked per 3-leg arb (`1–2` trades on short `<24h` `KXINX`/`KXBTC` cycles). Track 2 (`$8,750` Kalshi): `<= $500` locked per verified boundary-exact parity trade.

### `S-NEW-7` `[SPORTS — OUT-OF-STATE / READ-ONLY MI]` — Cross-Market Sports Derivative Consistency & Alternative-Line Interpolation
* **Jurisdictional Tag:** **`[SPORTS — OUT-OF-STATE / READ-ONLY MI]`** (*KalshiEX LLC v. Schuler* prohibits executing sports orders from Michigan; strictly for out-of-state teammates or read-only MGCB pricing). Disjoint from `Pod2` (portal/Prelec) and `ParlayCorrelationPricer` (combos).
* **Kalshi Rule Exploited:** Native Kalshi alternate spreads, totals, team totals, and moneyline (`KXNCAAMB*`, `KXNBA*`, `KXNFL*`, `KXNHL*`) priced across a single latent game-scoring distribution $(\mu_A, \mu_B, \sigma_{\text{diff}}, \sigma_{\text{total}})$, quoted passively via `post_only`.
* **Mathematical Edge & Discrete Parity Equations:**
  1. *Discrete Skellam Zero-Mass:* For low-scoring/regulation sports ($X \sim \text{Pois}(\lambda_A), Y \sim \text{Pois}(\lambda_B)$, margin $M = X - Y$), $P(M = 0) > 0$ violates continuous Gaussian assumptions. Regulation win vs. Overtime-inclusive ML satisfies:
     $$P(\text{A OT-Incl}) = P(M \ge 1) + p_{\text{OT}}(A)\cdot P(M = 0)$$
  2. *Half-Point `.5` Hook vs. Integer Push:* On discrete score margins, $P(\text{Cover } -3.0\text{ win}) = P(M \ge 4) = P(\text{Cover } -3.5)$, while Kalshi integer-vs-hook markets differ by push/settlement rules ($P(M=3)$).
* **Worked Python Example:**
  - *Skellam Regulation vs. OT (`lambda_A = 1.6`, `lambda_B = 1.2`, $\sigma = \sqrt{2.8} = 1.6733$)*: Exact Skellam gives **$P(M=0) = 24.71\%$**, **$P(A\text{ reg}) = 46.66\%$**, and (with $p_{\text{OT}}=0.54$) **$P(A\text{ OT-incl}) = 60.00\%$**. A naive continuous Gaussian quotes `P(M > 0) = 59.45%` (**`12.78 pp` mispricing** on regulation markets; even half-corrected `47.62%` still errs by `0.96 pp`).
  - *NCAAB Hook (`mu_diff = +3.2`, `sigma_diff = 11.0`)*: $P(M=3\text{ push}) = \mathbf{3.62\%}$, $P(M \ge 4) = \mathbf{48.91\%}$—bounding mispriced alternate-spread rungs.
* **Capacity & Failure Modes:** Capacity `$3k–$20k` out-of-state; fails on **OT-parity mismatches** (confusing 60m/90m regulation contracts with OT-inclusive ML), stale alternate-rung quotes during live injury/lineup scratches, and `0.0175` designated maker fees on major sports.
* **Track Sizing:** **Michigan Operator (`$1,500` & `$25,000` MI): `$0` on Kalshi** (read-only oracle feeding legal MGCB books). Out-of-state teammates: `0.25 * f*` capped at `2%` per game (`<= $175` on `$8,750` sleeve).

---

## 4. R2: Directional Market Prediction Evaluation Framework

### 4.1 Exact Break-Even Edge Equations (`Δp*`) & Dynamic Series Verification
For a directional taker buying at $P_{\text{ask}} = P_{\text{mid}} + s_{\text{half}}$ with series multiplier $M$ (`c_taker = 0.07 * M`) and expected slippage $\alpha_{\text{slip}}$, positive EV requires:
$$\Delta p^*_{\text{taker}} = P_{\text{true}} - P_{\text{mid}} > s_{\text{half}} + \frac{\lceil M \cdot 0.07 \cdot C \cdot P_{\text{ask}}(1 - P_{\text{ask}}) \rceil_{0.0001}}{C} + \alpha_{\text{slip}}$$
**Mandatory API Guard:** Never hardcode `M` or maker fees by category—query `GET /trade-api/v2/series/{series_ticker}` (`fee_type`, `fee_multiplier`) and `/series/fee_changes` dynamically before sizing.

| $P_{\text{mid}}$ | $P_{\text{ask}}$ (`1.0c` half-spread) | Taker Fee (`M=1, C=100`) | Taker Fee (`C=1`) | $\Delta p^*_{\text{taker}}$ (`M=1, 1c hs`) | $\Delta p^*_{\text{taker}}$ (`M=0.5, 1c hs`) | Desig. Maker Fee (`0.0175, C=100` @ $P_{\text{bid}}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.05** | `0.06` | `0.395c` | `0.40c` | **`1.395c`** | `1.197c` | `0.067c` |
| **0.10** | `0.11` | `0.685c` | `0.69c` | **`1.685c`** | `1.343c` | `0.143c` |
| **0.25** | `0.26` | `1.347c` | `1.35c` | **`2.347c`** | `1.673c` | `0.319c` |
| **0.50** | `0.51` | `1.749c` | `1.75c` | **`2.749c`** | `1.875c` | `0.437c` |
| **0.75** | `0.76` | `1.277c` | `1.28c` | **`2.277c`** | `1.638c` | `0.337c` |
| **0.90** | `0.91` | `0.573c` | `0.58c` | **`1.573c`** | `1.287c` | `0.171c` |
| **0.95** | `0.96` | `0.269c` | `0.27c` | **`1.269c`** | `1.134c` | `0.099c` |

*(With a wider `2.0c` half-spread at `50c`, $\Delta p^*_{\text{taker}}$ reaches **`3.749c`** (`M=1`) before slippage!)*

### 4.2 Directional Maker Winner's Curse (`post_only` vs. `IOC`)
Attempting to "save the spread" by resting a directional `post_only` bid at $P_{\text{bid}} = P_{\text{mid}} - s_{\text{half}}$ induces severe **conditional adverse selection**: fills $F \in \{0,1\}$ occur disproportionately when toxic news pushes true value *below* your bid ($\mathbb{E}[P_{\text{true}} \mid F=1] < P_{\text{true}}$):
$$\mathbb{E}[\text{PnL}_{\text{dir\_maker}}] = \pi_{\text{fill}} \cdot \Big(\mathbb{E}[P_{\text{true}} \mid F = 1] - P_{\text{bid}} - c_{\text{maker}} P_{\text{bid}}(1 - P_{\text{bid}})\Big) + \text{LIP}_{\text{credit}}$$
**Worked Python Example (`P_mid = 50c`, `Bid = 49c`, `Ask = 51c`, `C=100`):**  
Suppose our model signals a genuine `+4.0c` edge ($\mathbb{E}[P_{\text{true}}] = 0.540$): `75%` of the time fair value jumps to `0.580` (our resting `49c` bid only fills `10%` of the time before repricing), and `25%` of the time a surprise reversal drops fair value to `0.420` (our bid is run over `90%` of the time).
- **Directional `IOC` Taker @ `51c` (`M=1`):** Pays `1.749c` fee, captures full unconditional edge: **`EV = 54.0c - 51.0c - 1.749c = +1.251c/contract`**.
- **Directional `post_only` Maker @ `49c`:** $\pi_{\text{fill}} = 0.75(0.10) + 0.25(0.90) = \mathbf{0.300}$, but $\mathbb{E}[P_{\text{true}} \mid F=1] = \frac{0.075(0.58)+0.225(0.42)}{0.300} = \mathbf{0.4600}$! Result: **`-0.900c/contract` (`M=0`)** or **`-1.031c/contract` (`0.0175` maker)**—a `2.15c–2.28c` swing from Winner's Curse alone!

### 4.3 Fee Rebate Scale Bound (Institutional Negative Result)
Kalshi's **Fee Rebate Program** (`15% / 30% / 50%+`) cannot subsidize directional taker alpha at `$1,500` or `$25,000`:
$$\text{Effective Volume} = \sum P(1-P)C \ge 2{,}000{,}000 \implies C_{50\text{¢}} = \frac{2{,}000{,}000}{0.25} = 8{,}000{,}000\text{ cts} = \$4{,}000{,}000/\text{mo notional}$$
Gross `M=1` taker fees paid to hit Tier-1 equal $0.07 \times 2{,}000{,}000 = \mathbf{\$140{,}000/\text{mo}}$ (**`5.60x`** a `$25,000` bankroll), before series liquidity-share gates.

### 4.4 Calibration vs. Economic Profit (`Murphy 1973` Counterexample)
By **Murphy (1973)**, Brier Score decomposes into $\text{BS} = \text{REL} - \text{RES} + \text{UNC}$, with Brier Skill Score $\text{BSS} = 1 - \text{BS}_{\text{model}} / \text{BS}_{\text{mkt}}$. Positive predictive skill ($\text{BSS} > 0$) is **necessary but NOT sufficient** for taker profitability:
- **Python Counterexample:** Across 1,000 symmetric binary markets with true probabilities equally split between `{0.48, 0.52}`, the market mid sits at `0.50` ($\text{BS}_{\text{mkt}} = 0.2500$). Our model predicts `{0.48, 0.52}` perfectly ($\text{BS}_{\text{model}} = 0.48 \times 0.52 = 0.2496$), achieving **`BSS = +0.1600%`** and **`2.0c`** directional edge vs. mid. Yet crossing the `51c` ask (`1.0c` half-spread + `1.7493c` taker fee) yields **`EV = -0.7493c/contract`**!

### 4.5 Empirical Microstructure Synthesis (`MFAMS_Research_6.md` & Literature)
- **Sofi & Kyle `5,451`-Game NCAAB Study (`MFAMS_Research_6.md`):** Optimistic 1m chart arbitrage (`$97,863.05`, `25,110` trades, `4.06%` ROI) collapses under strict trade-backed execution (`Model B`) to **`$543.07`** (`755` trades, `0.62%` ROI, breakeven extra cost **`0.612c`/contract**). Critically, **Polymarket moves toward Kalshi `3.5x` more often than Kalshi moves toward Polymarket (`7.17%` vs `2.07%` at 1m; `13.90%` vs `5.83%` at 5m)**—proving Kalshi leads price discovery and punishes slow directional chasers.
- **Bartlett & O'Hara (2026, `41.6M` Kalshi trades):** Market makers earn `~2x` profit per contract on retail-`YES`-skewed boards; VPIN toxic flow concentrates in **single-name idiosyncratic contracts** and stays low in broad macro books.
- **Bürgi, Deng & Whelan (2025, `>300k` Kalshi contracts):** Passive **makers systematically outperform takers**, and the Favorite–Longshot Bias (`FLB`) erodes longshot taker returns after fees.

### 4.6 Quantitative Decision Matrix: Directional Taker vs. Passive Market Maker
| Edge Regime | Best Execution Mode | Key Threshold / Hurdle | Turnover & Capital Velocity | Adverse Selection Profile | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Informational (Closed-Window Physical/Stat Oracles)** | **Directional `IOC` Taker** (`<= 60c` cap) | $\Delta p > \Delta p^*_{\text{taker}}$ (`>= 3c–10c` instant mispricing) | Event-driven, `50–250` turns/yr | Low (you *are* the informed flow on `METAR`/`DTS`/SCOTUS) | **Directional Wins** (Maker misses fills via Winner's Curse) |
| **Structural / Rounding (`0.05%` cliffs, `3`-leg parity)** | **Hybrid / `IOC` Lock** | $\text{Edge} > \text{Fees} + \text{Leg Risk}$ | `20–100` turns/yr | Near-zero once boundary parity verified | **Directional/Lock Wins** when spread+fees clear |
| **Mid-Life Continuous (`T > 15m`, Broad Macro/Retail `YES` Skew)** | **Passive `post_only` MM** (`M=0` + `LIP`) | `Spread/2 + LIP > MakerFee + AS` | High (`500–5,000+` turns/yr) | Manageable via `VPIN` + `1/5th` queue shield | **Passive MM Wins** (`~2x` retail-YES edge, zero taker drag) |
| **Latency / Lagged Cross-Venue Chasing** | **Neither (Do Not Trade)** | `0.612c` extra-cost cliff (`Model B`) | Phantom volume only | Extreme (Kalshi leads PM `3.5x`) | **Reject** unless first-mover sub-second |

---

## 5. R3: Low-Probability Parlay & Combo Payoff Analysis

### 5.1 Kalshi Combo Pricing, Tail Fee Drag & FCM Rounding Cliffs
On Kalshi Multivariate Events (`MVE`), payouts are `<= $1.00`, tail ticks below `10c` use `tapered_deci_cent` (`$0.001`), taker fee uses `0.07`, and combo maker fee uses **un-rebated `0.035`** (excluding uncorrelated NFL). **`CLIFF` (`25%`) rewards Sports Prop component-leg makers ONLY and does NOT discount combo-book maker fees.**

Relative fee drag as a percentage of stake $P$:
$$\text{Fee\_Pct\_of\_Stake}(P) = \frac{\lceil c_{\text{fee}} C P(1-P) \rceil_{0.0001} / C}{P} \ge c_{\text{fee}}(1 - P) \xrightarrow{P \to 0^+} c_{\text{fee}} \in \{7.00\%\text{ taker},\; 3.50\%\text{ combo maker}\}$$

| Combo Price $P$ | Taker Drag (`C=100`) | Combo Maker Drag (`0.035, C=100`) | Direct `C=1` Taker Fee (% Stake) | Legacy FCM `$0.01` `C=1` Fee (% Stake) |
| :---: | :---: | :---: | :---: | :---: |
| **$0.005$ (`0.5c`)** | `6.98%` (`$0.0349/100`) | `3.50%` (`$0.0175/100`) | `$0.0004` (`8.00%`) | `$0.01` (**`200.00%`**) |
| **$0.010$ (`1.0c`)** | `6.93%` (`$0.0693/100`) | `3.47%` (`$0.0347/100`) | `$0.0007` (`7.00%`) | `$0.01` (**`100.00%`**) |
| **$0.020$ (`2.0c`)** | `6.86%` (`$0.1372/100`) | `3.43%` (`$0.0686/100`) | `$0.0014` (`7.00%`) | `$0.01` (**`50.00%`**) |
| **$0.050$ (`5.0c`)** | `6.65%` (`$0.3325/100`) | `3.33%` (`$0.1663/100`) | `$0.0034` (`6.80%`) | `$0.01` (**`20.00%`**) |
| **$0.100$ (`10.0c`)** | `6.30%` (`$0.6300/100`) | `3.15%` (`$0.3150/100`) | `$0.0063` (`6.30%`) | `$0.01` (**`10.00%`**) |

### 5.2 Joint Probability, Correlation Bounds & Compounded Vig
- **Fréchet–Hoeffding Bounds:** $\max(0, \sum_{i=1}^n p_i - (n - 1)) \le \mathbb{P}(\bigcap_{i=1}^n A_i) \le \min_i p_i$.
- **Gaussian vs. Student-$t$ Copula ($\nu = 5$):** For $n=2$, Drezner–Wesolowsky integrates $\Phi_2(a, b; \rho)$; for $n \ge 3$ or heavy-tailed joint shocks, the Student-$t$ copula adds positive upper/lower tail dependence $\lambda_U > 0$, lifting joint tail probabilities above Gaussian when latent shocks are fat-tailed.
- **Compounded Leg-Spread + Moshrefi Drag:** Asking spreads compound multiplicatively ($\prod (p_i + s_i) - \prod p_i$), and **Moshrefi (2026, `arXiv:2607.14430`)** documents geometric cross-game parlay overpricing (`~1.5%` calibrated haircut per added independent leg).

### 5.3 Exact Necessary & Sufficient `+EV` Condition & Python-Verified Cases
Let $P_{\text{eff}} = P_{\text{mkt}} + \frac{\text{Fee}}{C} + \text{slip}$. A low-probability combo has strictly positive expected value if and only if:
$$P_{\text{true}} > P_{\text{eff}} \iff \frac{P_{\text{true}}}{P_{\text{mkt}}} > 1 + c_{\text{fee}}(1 - P_{\text{mkt}}) + \frac{\text{slip} + \text{rounding\_drag}}{P_{\text{mkt}}}$$

1. **Case A (Negative-EV 4-Leg Uncorrelated Lotto):** 4 independent legs at $p_i = 0.35$ ($P_{\text{ind}} = 0.015006$ = `1.501c`), `1.5c` half-spread per leg ($\prod(0.365) = 1.775\text{c}$), quoted at **`1.8c`** (`1.9c` with Moshrefi `4.43%` 3-added-leg overpricing). With `0.07` taker fee (`$0.0012` at `1.8c`, `$0.0013` at `1.9c`), $P_{\text{eff}} = \$0.0192$ (`$0.0203`), yielding **`-22.00%` ROI** (or **`-26.10%` ROI** at `1.9c`).
2. **Case B (Positive-EV Correlated 2–3 Leg Tail Combo — Explicit RFQ Failure Condition):**
   *When RFQ Makers Fail to Price Correlation:* Institutional RFQ makers on **liquid NFL SGPs** already price $\rho$ accurately via internal correlation engines (`EV <= 0`). Mispricing persists primarily on **cross-domain political/macro MVEs** (e.g., Senate + House + macro tariff/Fed splits) where naive RFQ pricers default to near-independent leg multiplication or miss Student-$t$ ($\nu=5$) joint tail clustering.
   - *2-Leg Example (`p1 = p2 = 0.15`, `rho = 0.60`, `nu = 5`)*: Independent product = `2.25c`; naive MVE quote = **`2.30c`** (`0.023`). Exact Gaussian copula = **`6.724c`** (`0.067240`); exact quadrature Student-$t_5$ = **`7.155c`** (`0.071551`).
     - *Taker (`0.07`, `C=100`)*: Fee = `$0.1573/100` (**`$0.001573/ct`**), $P_{\text{eff}} = \mathbf{\$0.024573}$, **`EV = +$0.0470/ct` (`+191.18%` ROI)**, full Kelly $f^* = \mathbf{4.82\%}$ (`4.8162%`), Quarter-Kelly = **`1.20%`** (`1.2040%`).
     - *Combo Maker (`0.035`, `C=100`)*: Fee = `$0.0787/100` (**`$0.000787/ct`**), $P_{\text{eff}} = \mathbf{\$0.023787}$, **`EV = +$0.0478/ct` (`+200.80%` ROI)**, $f^* = \mathbf{4.89\%}$ (`4.8928%`).
   - *3-Leg Macro/Political Example (`p1=p2=p3=0.20`, `rho=0.65`, `nu=5`)*: Independent = `0.80c`; market = `1.00c`; exact Gaussian = **`7.155c`** (`0.071551`); exact quadrature Student-$t_5$ = **`7.561c`** (`0.075610`); Taker (`C=100`) fee = `$0.0693/100` (`$0.000693/ct`), $P_{\text{eff}} = \$0.010693$, **`EV = +$0.0649/ct` (`+607.10%` ROI)**, $f^* = \mathbf{6.56\%}$ (`6.5624%`).
3. **Case C (Positive-EV `NO` Combo Maker on Overpriced Cross-Game Lotto via RFQ):** `[SPORTS — OUT-OF-STATE / READ-ONLY MI]` (or cross-event MVE). Quoting **`NO` @ `94.0c`** where retail Moshrefi+FLB overpricing pushes `YES` from `4.2c` true to `6.0c` (`P_true,NO = 95.8%`). Paying the exact **un-rebated `0.035` combo maker fee** (`$0.0020/ct`), $P_{\text{eff}} = \$0.9420$, yielding **`EV = +$0.0160/ct` (`+1.70%` ROC)**, $f^* = \mathbf{27.62\%}$, Quarter-Kelly = **`6.90%`**.

### 5.4 Skewed-Binary Kelly, Streak Risk, Lundberg $r^*$, Slate Clustering & Monte Carlo
- **Skewed-Binary Kelly:** $f^* = \frac{P_{\text{true}} - P_{\text{eff}}}{1 - P_{\text{eff}}}$, with odds $b = \frac{1 - P_{\text{eff}}}{P_{\text{eff}}}$.
- **Losing-Streak Probabilities $\mathbb{P}(0\text{ wins in } N) = (1 - P_{\text{true}})^N$:**
  - $P_{\text{true}} = 2.0\%$: `20` losses = `66.76%`; `40` = `44.57%`; `60` = `29.76%`; `100` = `13.26%`.
  - $P_{\text{true}} = 5.0\%$: `20` losses = `35.85%`; `40` = **`12.85%`**; `60` = **`4.61%`**; `100` = `0.59%`.
  - $P_{\text{true}} = 7.25\%$: `20` losses = `22.20%`; `40` = `4.93%`; `60` = `1.09%`; `100` = `0.05%`.
- **Lundberg Barrier & Why Skewed Combos Are More Dangerous Than Continuous Kelly:** Solving $P_{\text{true}}(1+bf)^{-r^*} + (1-P_{\text{true}})(1-f)^{-r^*} = 1$ gives barrier bound $\mathbb{P}(\inf_t W_t \le \alpha W_0) \le \alpha^{r^*}$ ($\alpha = 1 - D_{\max}$). On Case B2 ($P_{\text{true}} = 0.071551, P_{\text{eff}} = 0.024573, f^* = 4.8162\%$):
  - **Continuous approximation** ($r^* = 2/\kappa - 1$) predicts $r^* = 7.00$ at $\kappa = 0.25$ (`57.94%` breach on `$23,125` / `20.97%` on `$1,200`), **$r^* = 39.00$ at $\kappa = 0.05$ (`4.78%` breach)**, and **$r^* = 105.67$ at Surplus Quarter-Kelly $\kappa_{\text{eff}} = 0.01875$ (`0.0264%` breach)**.
  - **Exact Discrete Skewed-Binary Lundberg** is *harsher* because large discrete jumps (`39.69x`) leave larger downside variance: Quarter-Kelly ($\kappa = 0.25$) drops to **$r^* = 5.4127$**, giving **`29.89%`** breach on `$1,500` (`$1,200` floor) and **`65.57%`** on `$25,000` (`$23,125` floor); `0.05 * f*` gives $r^* = 28.6080$ (`10.75%`); Surplus Quarter-Kelly (`0.01875 * f*`) lifts $r^*$ to **`76.88` (`0.2494%` bound)**.
- **Concurrent Correlated Slate Clustering & 1-Contract Quantization (20,000-Path Seeded MC on Case B2):**
  - *Track 1 (`$1,500`, `$1,200` floor, 300 bets):* Sequential `0.25 * f*` = **`29.20%` breach** (`$124,804` median). When `k=5` correlated parlays ($\rho = 0.60$) settle simultaneously on the same election/macro slate at full `0.25 * f*` each, breach explodes to **`49.74%`** (`$1,871` median)! Dividing per-bet stake by $\sqrt{k_{\text{corr}}}$ (`/sqrt(5)`) leaves **`18.84%` breach** (`$11,558` median), whereas dividing by `k_corr = 5` (total-slate budget cap) cuts clustered breach to **`2.44%`** (`$4,809` median).
  - *Track 2 (`$25,000`, `$23,125` hard floor, **Kalshi Case B2 alone** with `$0` Alpaca drawdown, 500 bets):* Naive `0.25 * f*` (`$301.01/bet`) breaches `$23,125` **`63.62%`** of the time (`$22,968` median); `0.05 * f*` (`$60.20/bet`) still breaches **`10.24%`** (`$198,938` median); **Surplus Quarter-Kelly (`$22.58/bet`)** achieves **`0.27%` sequential breach (`$58,413` median)** and **`2.96%` breach** under `k=5, rho=0.60` (`$55,117` median)—but an **uncapped `k=10, rho=0.80` dense cluster** (`$22.58 x 10 = $225.80/slate`) jumps to **`22.28%` breach** unless bounded by a **`<= $22.58` Total Correlated-Slate Cluster Cap** (`/k_cluster` -> **`0.00%` breach**, `$27,140` median).
  - *Joint `35%/65%` Portfolio & Model-Error Stress Check (252d / 1-yr MC):* The `$16,250` (`65%`) Alpaca sleeve *alone* cannot run unthrottled `12%–15%` equity volatility (`14.95%–27.94%` 1-yr breach of `$23,125`); pairing unthrottled `12%` Alpaca with realistic `+22%` ROI parlays ($P_{\text{true}} = 3.0\%, P_{\text{eff}} = 2.4573\%, \rho_{\text{cross}} = 0.50$) breaches **`23.44%`** in 1 year. Enforcing **Surplus-Throttled or `<= 6%` Market-Neutral Alpaca** (`0.00%–0.14%` standalone) + **haircutted `P_true` (`4.8%`, `0.5 * model_edge` buffer)** + **`<= $15–$22.58` Total Correlated-Slate Cluster Cap** holds the **joint `35%/65%` portfolio** to **`0.00%–0.07%` 1-yr breach (`< 5%` lifetime)** (`$26,500–$27,051` 1-yr median).
  - *1-Contract Integer Quantization:* On `$1,500`, Case C (`94c` `NO`, `0.25 * f* = $103.57`) clears `109` contracts cleanly, but on a tight edge (`94.3%` true vs `94.20c` cost, `0.25 * f* = 0.431%`) a `$100` canary sub-sleeve (`$0.43` target vs `$0.9420` 1-ct cost) suffers a **`2.19x` forced over-bet**—skip any `90c+` trade where `1` contract exceeds `2x` continuous Kelly.

---

## 6. R4: Dual-Track Capital Allocation & Regulatory Execution Matrix

### 6.1 Track 1 (`$1,500` Personal High-Growth) vs. Track 2 (`$25,000` MFAMS Club Mandate)
| Parameter / Rule | Track 1: `$1,500` Personal High-Growth | Track 2: `$25,000` MFAMS Club (`501(c)(3)` Mandate) |
| :--- | :--- | :--- |
| **Hard / Soft Drawdown Floor** | `$1,200` soft throttle ($D_{\max} = 0.20$, `$300` risk cushion) | **`$23,125` HARD principal floor (`92.5%`, `$1,875` total budget)** |
| **Desk Split (`HANDOFF.md` §1)** | `100%` active pods (`>= $250` Kalshi balance for `3.50%` APY) | **`35%` Kalshi (`$8,750`) / `65%` Alpaca (`$16,250`)** sharing the single **`$1,875` total budget** (Alpaca MUST be **surplus-throttled or `<= 6%` market-neutral**, never unthrottled `12%–15%` equity vol which breaches `$23,125` `14.95%–27.94%` alone) |
| **Kelly Sizing Regime** | Quarter-Kelly ($\kappa = 0.25$) w/ `Grossman–Zhou` cushion; divide per-bet stake by **$k_{\text{corr}}$** (or `>= sqrt(k_corr)`) on correlated slates | **Surplus-Capital Quarter-Kelly** ($\kappa_{\text{surplus}} = 0.25$ on `$1,875` surplus = **`1.875%` effective Kelly** on `$25k`, `r* = 105.7` cont. / `76.9` discrete -> **`0.27%` Kalshi-only seq / `0.00%–0.07%` joint 1-yr breach** with `0.5 * model_edge` haircut). Naive `0.25 * f*` is **BANNED** (`57.9%–63.6%` breach). |
| **Single-Bet / Parlay Cap** | `2%–4%` (`$30–$60`); `C % 4 == 0` above quantization; concentrate `LIP` in `1–2` books to clear `$1.00` truncation | **`<= $7.50–$25.00` TOTAL across an entire correlated slate (`<= $22.58 / k_cluster` per leg)** (`0.03%–0.10%` of `$25k`) so even a `k=10, rho=0.80` sweep cannot breach `$23,125` |
| **Primary Kalshi Sleeves** | `S-NEW-1` (Collateral Return), `S-NEW-2` (Subpenny tails), `S-NEW-6` (`M=0.5` / Hybrid 3-leg parity), `Pod1/3/4/5/6` | `S-NEW-1` (Collateral Return), `S-NEW-3` (Fréchet MVE locks), `S-NEW-5` (Tranche-C `3.50%` APY `NO`s), `S-NEW-6`, `LIP`/`DMM` pods |

### 6.2 Michigan Jurisdictional & 2026 Tax Compliance Tagging Matrix
* **Sept 25, 2026 *KalshiEX LLC v. Schuler* (6th Cir.):** Zero sports orders on Kalshi or Polymarket from inside Michigan.
* **Jan 1, 2026 `OBBBA §70114` (`IRC §165(d)` 90% loss cap) + MI `PA 168`:** Two-sided `1%–2%` sportsbook cash arbitrage suffers `136.1%+` effective tax rates and stays permanently banned; only MGCB promos + single-sided `>= +4.8% EV` bets with session logs are permitted locally.

| Strategy / Parlay | Regulatory Tag | Execution Rules from Michigan | Out-of-State Teammate Rules |
| :--- | :--- | :--- | :--- |
| **`S-NEW-1..S-NEW-6`** | **`[NON-SPORTS — MI LEGAL]`** | **100% Legal & Executable** on Kalshi (`M=0` / non-sports MVEs / `KXINX` / `KXFED`) | **100% Executable** |
| **Non-Sports MVEs (Cases A/B non-sports)** | **`[NON-SPORTS — MI LEGAL]`** | **100% Legal** (avoid Case A `-22%` lotto; run Case B only on verified unpriced cross-domain $\rho$) | **100% Executable** |
| **`S-NEW-7` (Alt-Line / Skellam)** | **`[SPORTS — OUT-OF-STATE / READ-ONLY MI]`** | **READ-ONLY on Kalshi** (feed MGCB books passing `OBBBA` `+4.8% EV` filter only) | **Executable on Kalshi** (`0.0175` maker, OT parity verified) |
| **Sports Combos / Case C Sports `NO` RFQ** | **`[SPORTS — OUT-OF-STATE / READ-ONLY MI]`** | **BANNED inside Michigan** on Kalshi/Poly | **Executable on Kalshi** (`0.035` combo maker fee, `CLIFF` only on prop legs) |
