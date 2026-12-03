# MFAMS Institutional Quant-Firm Playbooks & Execution Runbook

> **Epistemic Integrity Notice**: Every section below explicitly separates **(A) Verified Primary-Source External Facts** (academic journals, CFTC filings, exchange API specs, NOAA/FMH-1 manuals), **(B) MFAMS Calibrated Model Parameters** (explicit heuristic thresholds/weights implemented in `edge_finder/`), and **(C) Unverifiable Proprietary Desk Internals** (private parameters of SIG, Jane Street, Citadel Securities, Jump Trading, and Wintermute that are not publicly disclosed).

---

## Section 1: Kalshi & Polymarket Market-Making Programs, `NegRisk` Conversions, Completeness & Binary Pin Risk

### 1.1 Kalshi Rule 3.13(f), Liquidity Incentive Program (`LIP`) & Institutional Market Makers (`SIG`)

1. **Kalshi Rule 3.13(f) & Liquidity Incentive Program (`LIP`) — *Verified Primary-Source Spec***:
   - Kalshi Rule 3.13 (*"Fees and Incentive Programs"* / Rule 3.13(f)) authorizes the CFTC-designated contract market (`DCM`) to self-certify member, liquidity, and volume incentive programs.
   - Under Kalshi's **Liquidity Incentive Program (`LIP`)** (active through Jan 1, 2027), the exchange captures **1 random snapshot per second** of resting limit orders across eligible books:
     - **Reference Price**: Computed at the price level where cumulative resting depth reaches **`1/5` of Target Size**, where Target Size ranges from **`>100` to `<20,000` contracts**.
     - **Discount Factor (`<= 1.00`)**: Resting size near the Reference Price receives full weight while deeper orders decay monotonically per the program's Discount Factor schedule (`<= 1.00`), incentivizing tight top-of-book two-sided liquidity rather than far-away stub orders.
     - **CFTC Self-Match / Wash Exclusions**: Self-matched or wash-traded volume is excluded from incentive payouts and monitored under CFTC wash-trade rules (`kalshi_executor.py` binds Kalshi's self-trade prevention `STP` and `order_groups`).
2. **Susquehanna (`SIG`) Institutional Market Making — *Verified Onboarding vs. Proprietary Unknowns***:
   - **Verified Fact**: In **April 2024**, Kalshi onboarded **Susquehanna Government Products, LLLP** (an affiliate of Susquehanna International Group / `SIG`, later joined by Jump Trading and Wintermute) as its first dedicated institutional market maker providing continuous two-sided quotes across macro, weather, and event contracts.
   - **Proprietary / Non-Public Unknowns**: SIG's internal inventory-aversion coefficient $\gamma$, bilateral fee waivers or volume quotas, cancel-latency hardware budgets, and cross-desk hedging ratios are **strictly proprietary and non-public**. Never treat conjectured SIG desk spreads or internal PnL figures as external fact.
3. **Institutional Quoting Mechanics (`LogitAvellanedaStoikovMaker`) & Grossman–Stiglitz Survival Basin**:
   - Standard equity `Avellaneda & Stoikov (2008)` assumes unbounded arithmetic Brownian motion $dS_t = \sigma dW_t$, which breaks near $p \in \{0, 1\}$. Following **Dalen (2025, `arXiv:2510.15205`)**, **Feil & Nendel (2026, `arXiv:2607.17991`)**, and **Xi, Moallemi, Pai & Wang (2026, `arXiv:2607.08199`)**, institutional prediction-market makers transform probability into unconstrained log-odds $x_t = \ln(p_t / (1 - p_t))$:
     $$\frac{dp}{dx} = p(1 - p), \qquad r_x(x, q, \tau) = x - q\,\gamma\,\sigma_{\text{DR+AS}}^2\,\tau$$
     where $\sigma_{\text{DR+AS}}^2$ blends Deadline-Resolution variance with Glosten–Milgrom Adverse-Selection variance (`edge_finder/alpha_models.py`).
   - **Why Small Teams Survive (`meta_allocator.py`)**: Under **Grossman & Stiglitz (1980)**, an institutional HFT pod incurs annual fixed engineering, colocation, and compliance overhead $F_{\text{HFT}}$ (**MFAMS calibrated conservative floor: `$300,000/yr`**; real prop desks run `$500k–$1.5M+/yr`). Whenever a niche board's maximum extractable revenue $\Pi_s^{\text{ceiling}} = \frac{B_s (\delta_s^{\text{HFT}})^2}{2 P_s \lambda_s} < F_{\text{HFT}}$, SIG cannot allocate a quant pod—protecting our `KALSHI_NICHE_MAKER` (`$28k` Kyle cap), `WEATHER_ASOS_EMOS` (`$22k` cap), and `PARLAY_COMBO_NEGRISK` (`$35k` cap) survival basin.

---

### 1.2 Polymarket Liquidity Rewards (`S(v,s)`, `Q_min`, `c=3`) & Complete-Set Dual-Bid Merging

1. **Polymarket Quadratic Liquidity Rewards — *Verified Primary-Source Formula***:
   - Polymarket samples resting CLOB orders once per epoch (**~1/minute, 1,440 samples/day**) around a size-cutoff-adjusted midpoint. An order at distance $s \le v$ cents from midpoint (with max reward spread $v$ and market multiplier $b$) earns quadratic score:
     $$S(v, s) = \left(\frac{v - s}{v}\right)^2 \cdot b$$
   - Let $Q_{\text{one}} = \sum_{i \in \text{YES bid / NO ask}} S(v, s_i)\cdot \text{size}_i$ and $Q_{\text{two}} = \sum_{j \in \text{YES ask / NO bid}} S(v, s_j)\cdot \text{size}_j$:
     - **Interior Zone (`p in [0.10, 0.90]`)**: With balancing factor **`c = 3`**, Polymarket rewards asymmetric or one-sided quotes at a `3x` penalty via:
       $$Q_{\min} = \max\!\left(\min(Q_{\text{one}}, Q_{\text{two}}),\; \max\!\left(\frac{Q_{\text{one}}}{c}, \frac{Q_{\text{two}}}{c}\right)\right)$$
     - **Boundary Zones (`p in [0, 0.10)` or `(0.90, 1.0]`)**: Two-sided quoting is **strictly mandatory**; single-sided quoting drops to zero via:
       $$Q_{\min} = \min(Q_{\text{one}}, Q_{\text{two}})$$
2. **Dual-Bid Complete-Set Merge (`warproxxx/poly-maker`, `LogitAvellanedaStoikovMaker`)**:
   - On Polymarket's Polygon Conditional Token Framework (`CTF`), posting `SELL YES @ ask_yes` is economically identical to posting `BUY NO @ bid_no = 100 - ask_yes`. When a maker fills both `BUY YES @ bid_yes` and `BUY NO @ bid_no` with `bid_yes + bid_no < 100¢`, calling `mergePositions` redeems the pair directly for `$1.00` USDC (`100 - bid_yes - bid_no` locked cents, `$0.00` protocol maker fee + daily USDC Maker Rebates on 5m/15m crypto).

---

### 1.3 Polymarket `NegRiskAdapter.convertPositions` & UMA Optimistic Oracle Hazard

1. **On-Chain `NegRiskAdapter` Collateral Release — *Verified Contract ABI & Address***:
   - For $k$-outcome mutually-exclusive Polymarket events (`negRisk = True`, `negRiskMarketID`), holding `NO` shares across a subset $S$ of outcomes is economically equivalent to holding complementary `YES` shares in the remaining outcomes plus locked USDC collateral.
   - Calling **`NegRiskAdapter.convertPositions(bytes32 _marketId, uint256 _indexSet, uint256 _amount)`** at Polygon address **`0xd91E80cF2E7be2e162c6513ceD06f1dD0dA35296`** (emitting `PositionsConverted`) atomically converts `|S|` `NO` positions into `(k - |S|)` complementary `YES` positions plus **`(|S| - 1) * _amount`** wrapped USDC collateral (**Saguillo et al. 2025, `arXiv:2508.03474`**).
   - **Operational Trap (`py-clob-client-v2`)**: Official `Polymarket/py-clob-client-v2` wraps off-chain CLOB EIP-712 order signing only and **omits** on-chain `NegRiskAdapter.convertPositions`; automated `NegRisk` market makers must submit the Polygon contract transaction directly or account for locked capital drag.
2. **UMA Optimistic Oracle (`OO`) & Annualized Settlement Wedge (`Gebele & Matthes 2026`)**:
   - **Verified UMA OO Spec**: Polymarket outcomes are proposed on-chain with a **`$500`–`$750` USDC proposer bond** (`$750` standard in current Polymarket configurations), enter a **2-hour liveness challenge window**, and—if disputed—escalate to a **48–96 hour UMA DVM** commit-reveal tokenholder vote.
   - **Capital Lock-Up Impact**: **Gebele & Matthes (2026, `arXiv:2605.31431`)** show that capital lock-up and dispute lag impose an Annualized Settlement Wedge (`ASW`) cutting horizon discount gradients by **`48%–88%`** on `95¢–99¢` near-certain bonds.
   - **MFAMS Mapping**: `RuleTrapAuditor` (`edge_finder/market_scanner.py`) prices UMA exposure using MFAMS-calibrated penalties: `+0.18` baseline Polymarket Global UMA exposure, `+0.30` pending liveness / explicit OO terms, and `+0.45` active dispute/DVM escalation (`0.00` once `umaResolutionStatus` is `"resolved"`/`"final"`/`"settled"`).

---

### 1.4 Multi-Strike Bracket Completeness vs. `BUTTERFLY_CONVEXITY` & Binary Pin Risk

1. **Mutually-Exclusive Complete-Set Dutch Books (`MultiStrikeCompletenessScanner`)**:
   - On an $m$-leg mutually-exclusive exhaustive slate (`EventSlateState` with `mutually_exclusive=True`, all legs synced):
     - **Long-All-YES (`LONG_ALL_YES`, `is_arbitrage=True`)**: If $\sum_{i=1}^m \text{YES\_ask}_i < 100 - \sum_{i=1}^m \text{fee}_i$, buying 1 contract of every leg locks riskless net edge $100 - \sum \text{YES\_ask}_i - \sum \text{fee}_i$ across `min(size_i)` contracts.
     - **Short-All-YES (`SHORT_ALL_YES`, `is_arbitrage=True`)**: If $\sum_{i=1}^m \text{YES\_bid}_i > 100 + \sum_{i=1}^m \text{fee}_i$, minting/selling 1 contract of every leg locks $\sum \text{YES\_bid}_i - 100 - \sum \text{fee}_i$.
     - **Residual Overround (`NEGATIVE_IMPLIED_DENSITY`, `is_arbitrage=False`)**: $100 < \sum \text{YES\_bid}_i \le 100 + \sum \text{fee}_i$ (overround absorbed by fees).
   - *Fee Exactness*: `MultiStrikeCompletenessScanner` evaluates `FeeEngine.maker_fee_usd(..., clip_contracts=100) * 100 / 100` per leg (at `100` clip, Kalshi's `ceil_0.0001(0.0175 * 100 * p * (1 - p))` USD equals exact cents per contract to 4 decimals).
2. **Threshold Survival Monotonicity vs. Why `BUTTERFLY_CONVEXITY` Is NOT Riskless Arbitrage**:
   - On cumulative threshold markets (`S >= K_1 < K_2 < K_3`, `mutually_exclusive=False`), prices represent a **survival function** $p(K) = P(S \ge K) = 1 - F(K)$, NOT European call prices $\mathbb{E}[(S - K)^+]$:
     - **True Arbitrage (`MONOTONICITY_INVERSION`)**: Because $S \ge K_{\text{high}} \implies S \ge K_{\text{low}}$, $p(K)$ must be non-increasing. Executable $\text{bid}(K_{\text{high}}) - \text{ask}(K_{\text{low}}) - \text{pair\_fees} > 0$ is genuine riskless arbitrage.
     - **Non-Arbitrage Diagnostic (`BUTTERFLY_CONVEXITY`, `is_arbitrage=False`, `net_edge_cents=0.0`, `executable_contracts=0.0`)**: For non-uniform strikes $K_1 < K_2 < K_3$ with $w = \frac{K_2 - K_1}{K_3 - K_2}$, the discrete second difference $B = p(K_1) - (1 + w)p(K_2) + w\,p(K_3)$ measures the *slope change of the CDF* (density derivative), which is **naturally negative below the mode of any unimodal distribution**!
     - **Counterexample (`94k / 95k / 96k`)**: If $S \sim \mathcal{N}(95{,}500, 1{,}000^2)$ (`w = 1`), survival prices are $p(94\text{k}) = 93.3\text{¢}$, $p(95\text{k}) = 69.1\text{¢}$, $p(96\text{k}) = 30.9\text{¢}$. Then $B = 93.3 - 2(69.1) + 30.9 = -14.0\text{¢} < 0$. Buying $1\times K_1$, buying $1\times K_3$, and selling $2\times K_2$ collects `+14.0¢` upfront—yet whenever $S \in [95{,}000, 96{,}000)$, leg $K_1$ pays `+$1`, $K_3$ pays `$0`, and $2\times K_2$ owes `-$2`, suffering a **`-$1.00` (`-86¢` net) cash loss**! Therefore `MultiStrikeCompletenessScanner` strictly logs `BUTTERFLY_CONVEXITY` as a structural density-slope warning (`net_edge_cents=0.0`), never as arbitrage.
3. **Binary Pin Risk & Logit-Space Quoting (`RiskGuardian`, `DualSpaceBinaryGreeks`)**:
   - Near expiry ($\tau \to 0$) when spot sits near strike (`p in [35¢, 65¢]`), digital spot Gamma $\Gamma_S = \partial^2 p / \partial S^2$ explodes and flips sign at the strike (`Natenberg 2014`, `Dalen 2025`), making raw-price quoting lethal against informed flow.
   - Institutional desks pull near-the-money passive quotes inside the final minutes and express skew in log-odds $x$. In MFAMS, **`RiskGuardian`** enforces **`ntm_pin_pull_window_sec = 120.0`** (MFAMS calibrated) on `[35¢, 65¢]` resting `post_only` orders (`"NTM_PIN_RISK_WINDOW"`) while staging **`SELL @ 99¢`** (`auto_recycle_price_cents = 99.0`) on resolved-certain inventory to escape settlement lock-up.

---

## Section 2: Same-Game Parlays (`SGP`) & Kalshi Combos (`MVE` / `CLIFF`)

### 2.1 Multiplicative Vig vs. Joint Distribution Modeling (`Fréchet`, Copulas & `Moshrefi` Haircut)

1. **Multiplicative Vig Drag & Cross-Game Overpricing (`Moshrefi 2026, arXiv:2607.14430`)**:
   - Crossing a symmetric spread/vig $v$ on $n$ independent legs scales expected value by $(1 - v)^n$ (e.g., `4%` vig across 4 legs leaves only $0.96^4 = 84.93\%$ of fair value).
   - Across `~23 million` Kalshi sports trades, **Moshrefi (2026)** proves that while mid-life (`30–240m`) single games are well calibrated, **cross-game combos are systematically overpriced geometrically in leg count $n$**, and final-10-minute single games show Prelec underdog insurance distortion.
   - **MFAMS Model Implementation (`ParlayCorrelationPricer`)**: Applies an MFAMS-calibrated per-leg geometric overpricing haircut **`MOSHREFI_CALIBRATED_PER_LEG_HAIRCUT = 0.015`** weighted by lack of correlation (`uncorr_weight = max(0.0, 1.0 - min(1.0, mean_abs_rho / 0.25))`, `moshrefi_haircut = uncorr_weight * (1 - (1 - 0.015)^(n - 1))`).
2. **Fréchet–Hoeffding Bounds & Gaussian vs. Student-$t$ Copulas (`Sklar 1959`, `Drezner–Wesolowsky 1990`)**:
   - Model-free Fréchet bounds (`Fréchet 1951`):
     $$\max\!\left(0,\; \sum_{i=1}^n p_i - (n - 1)\right) \;\le\; P\!\left(\bigcap_{i=1}^n A_i\right) \;\le\; \min_{i=1,\dots,n} p_i$$
   - **Gaussian Copula**: $C_R^{\text{Ga}}(u_1, \dots, u_n) = \Phi_R(\Phi^{-1}(u_1), \dots, \Phi^{-1}(u_n))$ (evaluated via **Drezner & Wesolowsky (1990)** 20-point Gauss–Legendre quadrature for $n=2$ and adaptive-jitter Cholesky + 20,000 antithetic Monte Carlo paths for $n \ge 3$ in `parlay_pricer.py`). Because Gaussian copulas have **zero tail dependence** ($\lambda_U = \lambda_L = 0$), they systematically underprice joint extreme outcomes in correlated SGPs (e.g., QB passing yards + WR receiving yards + team blowout).
   - **Student-$t$ Copula ($\nu = 5.0$, MFAMS calibrated)**: $C_{\nu, R}^t(u) = t_{\nu, R}(t_\nu^{-1}(u_1), \dots, t_\nu^{-1}(u_n))$ introduces strictly positive symmetric tail dependence $\lambda_U = \lambda_L > 0$, lifting joint tail probability above Gaussian whenever $\rho > 0$ and protecting combo market makers against correlated blowout skew.

---

### 2.2 Sports Score Models & Combinatorial AMMs (`Dixon–Coles`, `Karlis–Ntzoufras`, `ParlayMarket`)

1. **Dixon & Coles (1997, *JRSS-C* 46(2):265–280) Low-Score Dependence $\tau(x,y)$**:
   - Independent Poisson goals $X \sim \text{Pois}(\lambda)$, $Y \sim \text{Pois}(\mu)$ underpredict `0-0` and `1-1` draws. Dixon & Coles multiply low-score cells $(x, y) \in \{0, 1\}^2$ by $\tau_{\lambda, \mu, \rho}(x, y)$:
     $$\tau(0, 0) = 1 - \lambda\mu\rho, \qquad \tau(1, 0) = 1 + \mu\rho, \qquad \tau(0, 1) = 1 + \lambda\rho, \qquad \tau(1, 1) = 1 - \rho$$
     and $\tau(x, y) = 1$ for all other $(x, y)$.
   - **Exact Probability Conservation Proof**: Notice carefully why $\mu$ multiplies $\rho$ in $\tau(1, 0)$ while $\lambda$ multiplies $\rho$ in $\tau(0, 1)$! Factoring $e^{-\lambda - \mu}$:
     $$\Delta P = e^{-\lambda-\mu}\Big[1\cdot(-\lambda\mu\rho) + \lambda\cdot(+\mu\rho) + \mu\cdot(+\lambda\rho) + \lambda\mu\cdot(-\rho)\Big] = e^{-\lambda-\mu}(-1 + 1 + 1 - 1)\lambda\mu\rho \equiv 0$$
     Swapping $\lambda$ and $\mu$ in $(1, 0)$ vs. $(0, 1)$ violates $\sum_{x,y} P(X=x, Y=y) = 1$ whenever $\lambda \neq \mu$.
2. **Karlis & Ntzoufras (2003, *JRSS-D* 52(3):381–393) Bivariate Poisson**:
   - Models correlated match scoring via a shared latent Poisson component $Z_3 \sim \text{Pois}(\lambda_3)$:
     $$X = Z_1 + Z_3, \qquad Y = Z_2 + Z_3, \qquad \text{Cov}(X, Y) = \lambda_3$$
     plus **diagonal-inflated bivariate Poisson** terms $P_{\text{DI}}(x,y) = (1 - p) P_{\text{BP}}(x,y) + p\, D(x)\,\mathbf{1}_{x=y}$ to capture sports draw inflation and overdispersion directly inside SGP outcome tables.
3. **`ParlayMarket` Exponential-Family AMM (`Rana, Nadkarni, Moshrefi & Viswanath 2026`, `arXiv:2603.22596`)**:
   - Naive enumeration over $M$ binary legs requires $O(2^M)$ state space (`Kroer et al. 2016` integer-programming Bregman projection). `ParlayMarket` maintains a compact **$O(M^2)$ pairwise exponential-family belief state** capturing marginal probabilities and pairwise log-odds interactions, bounding worst-case market-maker loss to **$O(M^2)$** while remaining tractable on live Kalshi combo boards.

---

### 2.3 Kalshi Multivariate Events (`mve_*`), `CLIFF` Rebates & Systematic Correlation Mispricings

1. **Kalshi `mve_*` Wire Contract & `CLIFF` Incentive Program**:
   - Kalshi REST `/trade-api/v2/markets` identifies combo contracts via `mve_collection_ticker` and `mve_selected_legs` (`[{event_ticker, market_ticker, side, yes_settlement_value_dollars}]`, normalized automatically by `MarketAutoDiscoveryScanner.parse_kalshi_markets_payload`), alongside `GET /events/multivariate`.
   - Under Kalshi's CFTC-filed **`CLIFF`** combo program, combo makers pay a **`0.035` fee coefficient** (50% of the `0.07` taker coefficient, excluding uncorrelated NFL) and qualifying component-leg liquidity providers receive monthly trading credits pooled from a capped percentage of exchange combo fees (`FeeEngine.kalshi_combo_maker_fee_usd` models `cliff_rebate_share = 0.25` as an **MFAMS-calibrated parameter**, since exact future monthly CFTC pool allocations vary by filing).
2. **Where Negative & Conditional Correlations Are Systematically Mispriced**:
   - **Positive SGP Tail Underpricing**: Casual calculators that price `QB Over Pass Yards` ($p_1 = 0.55$) and `WR Over Rec Yards` ($p_2 = 0.55$) near $0.55^2 = 30.25\%$ ignore $\rho \approx 0.65$ and Student-$t$ tail dependence ($\approx 42.1\%$ joint fair prob in `ParlayCorrelationPricer`).
   - **Negative / Conditional Correlation Traps**:
     1. *Game-Script Inversion*: Pairing `Underdog ML` with `Star RB Over Rushing Attempts` or `Favorite QB Over Pass Attempts` in a blowout ignores conditional game-script reversal (trailing teams pass aggressively, abandoning the run).
     2. *Mutually-Compressing Team Share*: Pairing two high-usage receivers on the same team without adjusting for finite target share ($\rho_{\text{target}} < 0$ conditional on team pass volume).
     3. *Cross-Game Geometric Overpricing (`Moshrefi 2026`)*: Independent cross-game combos on Kalshi RFQ trade rich to fair $\prod p_i$; quoting passive `NO` as a `CLIFF` maker extracts both geometric overpricing and maker-fee halving.

---

## Section 3: Short-Horizon 5m/15m Crypto Prediction Markets & Flow Toxicity

### 3.1 Microstructure Flow-Toxicity & Spread-Decomposition Stack

1. **`VPIN` & Bulk Volume Classification (`Easley, López de Prado & O'Hara 2012`, *RFS* 25(5):1457–1493)**:
   - Trades are aggregated into equal **volume-clock buckets** of size $\bar{V}$ (`bucket_volume`), eliminating clock-time distortion during bursts. In **`VpinToxicityEngine`** (`edge_finder/microstructure_toxicity.py`), each bucket $\tau$ computes inter-bucket price change $\Delta P_\tau = P_\tau^{\text{close}} - P_{\tau-1}^{\text{close}}$ and trailing sample standard deviation $\sigma_{\Delta P}$ (floored at `sigma_floor = 1e-4`), classifying buy/sell volume via Bulk Volume Classification (`BVC`):
     $$V_\tau^B = \bar{V} \cdot \Phi\!\left(\frac{\Delta P_\tau}{\sigma_{\Delta P}}\right), \qquad V_\tau^S = \bar{V} - V_\tau^B, \qquad \text{VPIN} = \frac{\sum_{\tau=1}^n |V_\tau^B - V_\tau^S|}{n \bar{V}} \in [0, 1]$$
   - `VpinToxicityEngine` also supports `"direct_aggressor"` (using exchange `taker_side` / Binance `aggTrade.m`) and `"blended"` modes. On Polymarket CLOB WebSockets, **Dubach (2026, `arXiv:2604.24366`)** proved raw WS `change_side` matches true on-chain Polygon `OrderFilled` aggressor only **`~59%`** of the time—making BVC or `"blended"` essential on Polymarket feeds.
2. **Core Adverse-Selection & Effective-Spread Estimators**:
   - **Roll (1984, *JF* 39(4):1127–1139)**: Extracts implicit effective bid-ask spread solely from transaction price autocovariance:
     $$s = 2\sqrt{-\text{Cov}(\Delta P_t, \Delta P_{t-1})} \qquad (\text{defined when } \text{Cov} < 0)$$
   - **Kyle (1985, *Econometrica* 53(6):1315–1335)**: Informed-to-noise volatility ratio $\lambda = \frac{\sqrt{\Sigma_0}}{2\sigma_u}$ governing linear permanent impact $\Delta P = \lambda \cdot \text{Flow}$.
   - **Glosten & Harris (1988, *JFE* 21(1):123–142)**: Separates bid-ask spread into **transitory order-processing/inventory cost** ($c_0 + c_1 q_t$) and **permanent adverse-selection impact** ($z_0 + z_1 q_t$).
   - **Hasbrouck (1991, *JF* 46(1):179–207)**: Structural VAR of quote revisions $r_t$ and signed trade innovations $x_t$; permanent information content is the long-run impulse-response sum $\psi_\infty$, isolating genuine information share from temporary inventory bounce.
   - **Madhavan, Richardson & Roomans (1997, *RFS* 10(4):1035–1064)**: Structural GMM transaction-price equation with trade-sign autocorrelation $E[Q_t \mid Q_{t-1}] = \rho Q_{t-1}$, order-processing $\phi$, and adverse-selection $\theta$:
     $$\Delta p_t = (\phi + \theta) Q_t - (\phi + \rho\theta) Q_{t-1} + u_t, \qquad \text{Implied Spread} = 2(\phi + \theta)$$

---

### 3.2 Empirical Prediction-Market Toxicity, 5m vs. 15m Crypto & `RiskGuardian` Defense

1. **Bartlett & O'Hara (2026, `SSRN 6615739`) — *41.6 Million Kalshi Trades***:
   - Adapting Kyle's $\lambda$, Glosten–Harris, and VPIN across **41.6 million Kalshi trades**, Bartlett & O'Hara show that adverse selection is **highly asymmetric across market categories**: VPIN strongly predicts market-maker losses in **single-name / idiosyncratic** contracts, whereas broad macro contracts exhibit minimal toxic-flow predictability. Crucially, market makers earn **~2x profit per contract** in markets dominated by retail `YES`-overbetting where contracts disproportionately settle `NO`.
2. **5-Minute Settlement Manipulation vs. 15-Minute TWAP Resilience (`Dai, Jia & Yu 2026`)**:
   - **Dai, Jia & Yu (2026, `arXiv:2606.31675`)** analyze `~16,000` Polymarket **5-minute** BTC contracts and document `~$8.2M` extracted via final-10-second Binance spot order-flow pushes and immediate post-settlement reversals. This manipulation is **largely absent in 15-minute contracts** (`KXBTC15M` settles on the 60-tick 1Hz **CF Benchmarks `BRTI` TWAP** across `XX:59:00`–`XX:00:00`), because sustaining spot distortion across 60 seconds against deep global liquidity is prohibitively expensive.
3. **Perp Liquidation Cascades & `SyntheticBrtiAggregator` (`edge_finder/live_oracles.py`)**:
   - Short-horizon crypto makers must separate continuous diffusive volatility from liquidation-cascade jumps (`Barndorff-Nielsen & Shephard 2004` $RV = RBV + RJ$) and account for **Kim & Hansen (2026, `arXiv:2607.09426`)** `:00/:15/:30/:45` algorithmic rebalance spikes.
   - `SyntheticBrtiAggregator` normalizes Coinbase Spot (`ticker` / `l2update`) and Binance USDS-M Perp (`bookTicker` / `aggTrade`, `m=True -> SELL`) into **1Hz integer-second `BRTI`-proxy ticks** (`0.5%` deviation band, `1 BTC` cumulative depth spacing, MFAMS-calibrated `decay_lambda = 0.10`), computes **Stoikov (2018) OBI microprice**, and emits `"CF_BRTI_TICK"` `TelemetryEvent`s carrying both USD/√s `sigma_per_sqrt_sec = brti_px * cont_sigma` (for `Pod5`) and dimensionless `cont_sigma_per_sqrt_sec` (for `Btc15mExactKernelPricer`).
4. **Defensive Quoting in `VpinToxicityEngine` & `RiskGuardian` (*MFAMS Calibrated Controls*)**:
   - Dynamic Logit spread multiplier (`VpinToxicityEngine.spread_multiplier_from_cdf`):
     $$\text{spread\_multiplier} = \min\!\left(3.5,\; 1.0 + \max\!\left(0.0,\; (\text{VPIN\_CDF} - 0.70) \times 5.0\right)\right)$$
     Applied symmetrically in log-odds space around `reservation_yes_cents` (`widen_logit_quotes`), preserving `[1¢, 99¢]` bounds.
   - **Opt-In `RiskGuardian` Hook (`risk_guardian.py`)**: `RiskLimits.vpin_guard_enabled` defaults to `False` for Wave 1 backward compatibility. When enabled (`vpin_guard_enabled=True`), `vpin_cdf >= 0.90` or `vpin >= 0.55` triggers `"WIDEN_SPREADS"` (`2.00x` at `cdf=0.90`, `2.10x` at `0.92`); `vpin_cdf >= 0.95` or `vpin >= 0.70` triggers `"PULL_QUOTES"`, immediately cancelling resting `post_only` orders (`"VPIN_TOXIC_FLOW_PULL"`) across the market or entire `EventSlateState` while still allowing risk-reducing closing trades (`_is_risk_reducing_close`).

---

## Section 4: Futures & Equity Spillovers (`>=$25k` / `>=$75k` Tiers)

Once niche prediction boards hit Kyle depth ceilings (`$22k–$45k`), pools `>= $25k` (clearing FINRA's `$25k` PDT rule) and `>= $75k–$100k+` spill into equity dispersion, CME rates futures, and SPX 0DTE hedging flows.

### 4A. ETF-vs-Single-Name Earnings Dispersion (`Cboe COR1M/COR3M`, `DM&V 2009`)

1. **Cboe Implied Correlation Methodology (`COR1M` / `COR3M`) — *Verified Primary-Source Formula***:
   - Cboe's 30-day (`COR1M`) and 90-day (`COR3M`) Implied Correlation Indices measure market-expected average pairwise correlation across the top-50 value-weighted S&P 500 constituents:
     $$\rho_{\text{imp}} = \frac{\sigma_{\text{idx}}^2 - \sum_{i=1}^N w_i^2 \sigma_i^2}{\sum_{i \neq j} w_i w_j \sigma_i \sigma_j} = \frac{\sigma_{\text{idx}}^2 - \sum_{i=1}^N (w_i \sigma_i)^2}{\left(\sum_{i=1}^N w_i \sigma_i\right)^2 - \sum_{i=1}^N (w_i \sigma_i)^2}$$
     (quoted as $100 \times \rho_{\text{imp}}$ on `0..100`).
2. **Correlation Risk Premium & Idiosyncratic Variance Isolation (`Driessen, Maenhout & Vilkov 2009`)**:
   - **Driessen, Maenhout & Vilkov (2009, *JF* 64(3):1377–1406)** prove that index options carry a large **negative correlation risk premium** ($\rho_{\text{imp}} > \rho_{\text{realized}}$): investors pay up for index crash protection when correlations spike toward $1$, making index variance expensive relative to single-stock variance.
   - Combined with **Bali, Kelly & Mörke (2026, `NBER WP 35500`)** (`-5.14%/mo` long-short delta-hedged straddle sort), institutional dispersion desks isolate a target stock's idiosyncratic earnings variance from macro index beta risk via:
     $$\sigma_{\text{idio}}^2 = \max\!\left(0,\; \sigma_i^2 - \beta_i^2 \sigma_{\text{idx}}^2\right), \qquad \text{Idio\_Share} = \frac{\sigma_{\text{idio}}^2}{\sigma_i^2}, \qquad \text{CRP} = \rho_{\text{imp}} - \rho_{\text{realized}}$$
   - **MFAMS Execution (`SpilloverDispersionAndFomcEngine.evaluate_etf_earnings_dispersion`)**: Flags **`"SELL_INDEX_CORR_BUY_SINGLE_IDIO"`** when `CRP > 0.05` and `Idio_Share >= 0.40` (MFAMS-calibrated cutoffs), pairing short index variance (or wing-capped `SPY`/`QQQ` iron condors) against defined-risk single-name earnings positions (`EquityEarningsVrpAndPeadEngine`).

---

### 4B. CME Fed Funds (`ZQ`) & SOFR Meeting-Date Jump Extraction

1. **Academic Foundations (`GSS 2005/2007`, `Piazzesi & Swanson 2008`)**:
   - **Gürkaynak, Sack & Swanson (2005 *IJCB* 1(1):55–93; 2007 *JBES* 25(2):201–212)** prove 30-Day Federal Funds futures (`ZQ`) dominate short-horizon (`<= 6m`) policy rate forecasting and decompose FOMC surprises into **target** (immediate rate move) and **path** (forward-guidance shift in SOFR/Eurodollar strips) factors.
   - **Piazzesi & Swanson (2008, *JME* 55(4):677–691)** demonstrate that `ZQ` and SOFR futures contain **positive, countercyclical risk premia**; therefore raw multi-month futures levels overstate expected hikes/understate expected cuts, whereas **narrow intraday FOMC-window price differences** purge the risk premium.
2. **Exact CME FedWatch `(M, N)` Day-Count Chain (`extract_cme_zq_fomc_jump`)**:
   - `ZQ` settles against the calendar-month simple arithmetic average of the NY Fed Effective Federal Funds Rate (`EFFR`): $\text{EFFR}_{\text{avg}} = 100.0 - \text{ZQ}$.
   - For a meeting month with $D = M + N$ calendar days ($M$ days before the new rate takes effect at $\text{EFFR}_{\text{start}}$, $N$ days after at $\text{EFFR}_{\text{end}}$):
     $$\text{EFFR}_{\text{end}} = \frac{(M + N)\cdot \text{EFFR}_{\text{avg}} - M\cdot \text{EFFR}_{\text{start}}}{N}, \qquad \Delta_{\text{bps}} = (\text{EFFR}_{\text{end}} - \text{EFFR}_{\text{start}}) \times 100$$
   - Under the CME FedWatch single-step / mantissa decomposition (`step = 25 bps`): $P(\text{25bp move}) = \Delta_{\text{bps}} / 25.0$ (and for multi-step moves $h = |\Delta_{\text{bps}}| / 25$, $k = \lfloor h \rfloor$, $\alpha = h - k$, weight $1 - \alpha$ on $k\cdot 25\text{ bp}$ and $\alpha$ on $(k+1)\cdot 25\text{ bp}$).
   - **Multi-Month Chaining**: For meetings later in the calendar, $\text{EFFR}_{\text{end}}$ from month $t$ becomes $\text{EFFR}_{\text{start}}$ for month $t+1$, while 3M SOFR (`SR3`) spreads cross-check the forward path factor against Kalshi `KXFED` contracts.

---

### 4C. 0DTE Dealer Dollar-Gamma & Dollar-Charm Hedging Flows

1. **Negative-Gamma Fragility (`Barbon & Buraschi 2020/2021`, `SSRN 3725454`)**:
   - When aggregate option dealers sit **short gamma** ($\Gamma_{\text{dealer}} < 0$), an index drop forces dealers to *sell* delta-equivalent futures (`ES`/`MES`) into falling liquidity, amplifying intraday momentum and flash-crash tails.
2. **0DTE Positive-Gamma Dampening & Intraday Charm (`Dim, Eraker & Vilkov 2024`, `Adams et al. 2025/2026`)**:
   - Contrary to retail narratives that 0DTE options always destabilize markets, **Dim, Eraker & Vilkov (2024, `SSRN 4692190`)** and **Adams, Dim, Eraker, Fontaine, Ornthanalai & Vilkov (2025/2026, `SSRN 5641974`)** construct 10-minute dealer **dollar gamma** ($S \cdot \partial\Delta/\partial S$) and **dollar charm** ($S \cdot \partial\Delta/\partial t$) across S&P 500 `SPX` options:
     - **Verified Finding**: Option market makers (`OMMs`) hold **positive net 0DTE gamma on average** (primarily inherited from rolled longer-dated inventory rather than pure same-day retail flow). Mechanically rebalancing against positive gamma (buying dips, selling rips) **reduces SPX 10-minute intraday volatility by ~61 annualized bps on average**.
     - **Regime Flip & Late-Day Charm**: When dealer net gamma flips negative, hedging flips pro-cyclical (amplifying moves). As $t \to T$ (15:00–16:00 ET), **dollar charm** $\partial\Delta/\partial t$ accelerates rapidly on near-ATM strikes, forcing mechanical afternoon delta unwinds (`ES`/`MES` flows) independent of spot movement.

---

## Section 5: Operational Execution Runbook, Rule-Trap Pre-Flight & Telemetry Integrity

### 5.1 `RuleTrapAuditor` Pre-Flight Gate (`edge_finder/market_scanner.py`)

Before any discovered Kalshi or Polymarket contract receives maker capital, `MarketAutoDiscoveryScanner` runs `RuleTrapAuditor.score_rules`:

| Dimension | Trigger Pattern (Verified Code Logic) | MFAMS Penalty |
|---|---|---|
| **Timezone Mismatch** | Mixed `EST`/`EDT`/`ET`/`PT` + `UTC`, or midnight/DST cutoff ambiguity | **`+0.25`** |
| **Strict `>` vs. Inclusive `>=`** | Conflicting `>` / `Above K` vs `>=` / `at or above`, or strict `>` without explicit tie rule | **`+0.20`** |
| **Oracle / TWAP Divergence** | `BRTI 60s TWAP` vs single-exchange `1m` close, `TWC` vs `NWS`, multi-ICAO, or `F-C-F` | **`+0.25`** |
| **UMA Optimistic Oracle Exposure** | Active dispute/DVM (`+0.45`) > pending liveness/explicit OO (`+0.30`) > Poly Global baseline (`+0.18`) *(0.00 if `"resolved"`/`"final"`/`"settled"`)* | **`+0.18 / +0.30 / +0.45`** |
| **Non-Stemming Mention Rules** | Exact-word match, plurals/possessives, homonyms, Prepared Remarks vs. Q&A | **`+0.15`** |

- **Action Gate**: `hazard_score = min(1.0, sum(penalties))`:
  - `< 0.25` $\implies$ **`ALLOW`**
  - `[0.25, 0.55)` $\implies$ **`CAUTION_WIDEN`** (velocity penalized by `max(0.10, 1 - 0.65 * hazard_score)`)
  - `>= 0.55` $\implies$ **`REJECT_TRAP`** (`adjusted_velocity_annual_pct = 0.0`, `rank_score = -100 * hazard_score`)

### 5.2 Zero-Lookahead Oracles & Kalshi WS v2 Wire Traps (`live_oracles.py`, `live_ingestor.py`)

1. **Zero-Lookahead Enforcer (`clamp_zero_lookahead`)**: Every `TelemetryEvent` enforces `published_ts_ms >= observed_ts_ms` and sequences replays strictly by local arrival `recv_ns`.
2. **Aviation Weather `METAR` / `DSM` (`MetarAsosDecoder`, FMH-1 Ch. 10)**:
   - Main-body `TT/Td` rounds `0.5°C` to the **warmer whole degree** (`M00` for `[-0.5, 0.0)`), hiding up to `1°F` of precision; NWS 5-min feeds double-round `°F -> whole °C -> °F` (e.g., `69°F -> 21°C -> 70°F`).
   - Always decode `RMK` `TsnTTTsnTTT` (tenths °C), `1snTTT` (6h max), `2snTTT` (6h min), and `4snTTTsnTTT` (`sn=0` $\ge 0$, `sn=1` $< 0$), rounding exact Fahrenheit half-up (`floor(F + 0.5)`).
3. **Kalshi WS v2 & REST Wire Traps (`live_ingestor.py`, `market_scanner.py`)**:
   - **Fixed-Point Dollar Strings**: `_to_cents("1.0000") -> 100.0`, `_to_cents("0.0000") -> 0.0` (never assume `(0, 1)` exclusive or use `val or fallback` on `0.0`).
   - **Seconds vs. Milliseconds**: `_extract_kalshi_ts_ms` checks `ts_ms`/`sending_ts_ms`/ISO `time` before scaling Unix seconds `ts < 1e12` by `1000`.
   - **NO-Leg Price Space**: On `orderbook_snapshot`/`orderbook_delta`, when `side == "no"` and `use_yes_price=False`, invert `100.0 - p_no` into `BookSide.ASK`.
   - **L1 `"ticker"` Isolation**: `_publish_kalshi_event` prevents L1 `"ticker"` frames from overwriting synced L2 book depth or `last_seq`.
4. **Preflight Checklist**: Run `python run_cockpit.py scan --bankroll-usd 2500`, inspect `python run_cockpit.py toxicity --vpin-cdf 0.92`, verify `order_groups` 15s fill brake (`kalshi-demo`), and confirm `vpin_guard_enabled=True` when quoting 15m crypto or single-name boards.

### 5.3 Mandatory Fact vs. Calibrated Parameter vs. Proprietary Unknown Ledger

| Domain | Verified Primary-Source External Facts | MFAMS Calibrated Parameters | Unverifiable Proprietary Internals |
|---|---|---|---|
| **Kalshi / Poly MM** | Rule 3.13(f), LIP `1/s` snapshots, `1/5` Target Size (`100..20k`), Discount `<= 1.00`; SIG April 2024 onboarding; Poly `S(v,s)=((v-s)/v)^2 b`, `c=3` in `[0.10, 0.90]`, strict `min` outside; `NegRiskAdapter` `0xd91E...` `convertPositions`; UMA `$500–$750` bond, `2h` liveness, `48–96h` DVM. | `RuleTrapAuditor` weights (`0.25 / 0.20 / 0.25 / 0.45, 0.30, 0.18 / 0.15`) & cutoffs (`0.25`, `0.55`); `RiskLimits` (`2%/6%/3%/$250`, `120s` NTM `[35c, 65c]`, `99c` recycle); `$300k/yr` HFT overhead floor. | SIG/Jump/Wintermute internal $\gamma$, cancel latency, bilateral fee waivers, and per-market Poly `b` multipliers. |
| **SGP & Kalshi Combos** | Fréchet bounds; Drezner–Wesolowsky (1990); Dixon–Coles (1997) `tau`; Karlis–Ntzoufras (2003); Moshrefi (`arXiv:2607.14430`, `~23M` trades); `ParlayMarket` (`arXiv:2603.22596`); Kalshi `mve_*`, `CLIFF` `0.035` coeff. | `MOSHREFI_CALIBRATED_PER_LEG_HAIRCUT = 0.015`, `df_t = 5.0`, `cliff_rebate_share = 0.25`, `mean_abs_rho / 0.25` blend, AS/slippage bps curves. | Proprietary sportsbook/exchange margin & internal correlation matrices of sharp syndicates. |
| **VPIN & 15m Crypto** | Easley et al. (2012) `VPIN` & BVC; Roll (1984); GH (1988); Hasbrouck (1991); MRR (1997); Bartlett–O'Hara (2026, `41.6M` trades); Dai et al. (`arXiv:2606.31675`, `~$8.2M` 5m); CF BRTI (`0.5%`, `1 BTC`, 60s 1Hz TWAP). | `bucket_volume=500`, `window_n=10` (`5` in demo), `widen_cdf=0.90`, `pull_cdf=0.95`, `pull_raw=0.70`, `spread_multiplier = min(3.5, 1 + max(0, (cdf-0.70)*5))`, `vpin_guard_enabled=False`, `decay_lambda=0.10`. | Proprietary HFT queue-jump heuristics and internal cross-exchange inventory limits. |
| **Dispersion, `ZQ` & 0DTE** | Cboe `COR1M/3M` `rho_imp`; DM&V (2009) negative CRP; CME `ZQ` `(M,N)` chain; GSS (2005/2007); Piazzesi–Swanson (2008); Barbon–Buraschi (`SSRN 3725454`); Dim et al. (`SSRN 4692190`); Adams et al. (`SSRN 5641974`, ~61 ann. bps vol reduction). | `corr_rp > 0.05` & `idio_share >= 0.40` dispersion triggers; `MetarAsosDecoder` `remaining_peak_sd_f = 1.8`; `_TIER_STRATEGY_TEMPLATES` (`$2.5k/$15k/$100k`). | Live dealer exact intraday gamma/charm inventory books across SPX/ES market makers. |
| **Autonomous Shadow Desk (`R2`, `shadow_desk.py`)** | Zero-lookahead causality (`published_ts_ms >= observed_ts_ms`, `settlement_ts_ms >= close_ts_ms`); double-entry ledger balance invariant; Kalshi Trade API v2 `/portfolio/events/orders`, `/amend`, `/batched`, `/order_groups/create`, `/trigger`, `/balance`, `/positions` endpoints; `1¢ = 100 bps` binary markout scaling. | `max_hazard_score = 0.25` (`shadow_desk.py:173`), `initial_cash_usd = 10_000.0` (`172`), `vpin_guard_enabled = True` (`174`), `max_events = 200` (`175`), `vpin_bucket_volume = 250.0` (`180`), `vpin_window_n = 10` (`181`), `vpin_classification_mode = "bvc"` (`182`); 7 default promotion gates (`sequence_gaps == 0`, `lookahead == 0`, `double_entry_ok`, `orders > 0 & fills > 0`, `net_pnl > 0`, `10s & 5m markouts > 0 bps`, `vpin_saves >= 1`, `lines 1773–1827`) + opt-in 8th `murphy_forecast_reliability` gate (`lines 1833–1881`); `build_default_shadow_snapshot` clip scaling `int(safe_bankroll * 0.006 / 0.55)` clamped `[1, 20]`. | Live production fill-rate probability vs. queue-position slippage on Kalshi/Polymarket books and institutional counterparties' cancel reaction distributions. |
| **Short-Horizon Compounding (`R3`, `compounding_sim.py`)** | Grossman & Zhou (1993) CRRA drawdown floor $W_t \ge \alpha M_t$ (`DOI 10.1111/j.1467-9965.1993.tb00044.x`); Thorp (2006) Kelly growth $g(f) = r + f(m-r) - \frac{1}{2}f^2 s^2$; MacLean, Ziemba & Blazenko (1992) first-passage probability (`DOI 10.1287/mnsc.38.11.1562`); Busseti, Ryu & Boyd (2016) convex tail bound (`DOI 10.3905/joi.2016.25.3.118`); FINRA Rule 4210 `$25k` PDT rule & SEC `SR-FINRA-2025-017` / Reg Notice `26-10` (effective Jun 4, 2026; 18-mo phase-in to Oct 20, 2027). | `kappa = 0.25`, `max_allowed_dd = 0.20`, `pdt_threshold_usd = 25_000.0`, `enforce_pdt_gate = True`, `num_paths = 500`, `seed = 42` (`compounding_sim.py:61–68`); `_DEPLOYABLE_FRACTION = 0.65` (`50`), `_PASS1_DIVERSIFICATION_CAP = 0.55` (`51`), `_FUTURES_MARGIN_MIN_USD = 5_000.0` (`52`), `_PDT_RELAXED_EQUITY_POOL_USD = 5_000.0` (`53`), `_MILESTONE_SIM_FLOOR_DAYS = 1095` (`54`), `f_kelly_cap = 2.00` (delta-neutral) / `0.48` (`171`); `_TIER_STRATEGY_TEMPLATES` gross/fee/spread/slip/AS/std/turns/caps (`crypto_futures_equities.py:975–1108`); failure-mode priors (`NAIVE_15M_CRYPTO_TAKER` `f_eff=0.0325`, `UNCAPPED_0DTE_BUYER` `-300 bps`, `95%` std, `f_eff=0.05`, `252` turns/yr, `compounding_sim.py:948, 989–992`). | Exact broker-by-broker transition dates & house intraday margin minimums during the Oct 20, 2027 `26-10` phase-in; exact live capacity decay curves (`kyle lambda`) past `$28k–$45k` on Kalshi niche boards. |
| **Equities, 0DTE & Micro-Futures Spillover (`R4`, `equities_spillover.py`)** | Breeden & Litzenberger (1978) digital survival `+(C(K-dK)-C(K+dK))/(2*dK)*exp(rT)` (`DOI 10.1086/296025`); Lou, Polk & Skouras (2019) `(1+r_on)*(1+r_id)-1` (`DOI 10.1016/j.jfineco.2019.03.011`); Barbon & Buraschi (`SSRN 3725454`), Dim et al. (`SSRN 4692190`), Adams et al. (`SSRN 5641974`), Brogaard et al. (`SSRN 4426358`, `+15.1%` vol per 1-SD 0DTE); Zarattini et al. (`SSRN 4729284`, `RVOL >= 100%`, `0.10*ATR` stop, `1%` risk, Sharpe `2.81`); CME `MES` (`$5`, `0.25=$1.25`), `MNQ` (`$2`, `0.25=$0.50`), `MBT` (`0.10 BTC`, `5.0=$0.50`) contract specs & `~$0.35`/`$1.15` non-member base exchange fees; Kalshi `FeeEngine` quadratic formula. | `default_fee_per_side_usd` (`MES=$0.52`, `MNQ=$0.52`, `MBT=$1.32`, `equities_spillover.py:89–114` exchange+NFA+clearing prior); `_MACRO_ETF_BETAS` (`FED_POLICY`, `TARIFF_TRADE`, `CPI_INFLATION`, `MACRO_GENERIC` bps/unit prob across `TLT/KRE/IWM/SMH`, `lines 252–277`); `KXINX` action gates (`neg_gex_taker >= 1.0c`, `pos_gex_taker >= 1.5c`, `pos_gex_maker >= 1.0c`, `late_day_charm <= 1.5h`, `gex == 0.0 -> NEGATIVE_GEX_CASCADE`, `lines 431–480`); overnight/intraday reversal weights (`-0.35*on - 0.20*trail - 2500*imb_ratio`) & regime thresholds (`+-25/+-10/+-15 bps`, `+-0.002` ADV, `lines 604–629`); default `risk_free_rate=0.045`, `slippage_ticks=1.0`, `risk_frac=0.01` (`lines 305, 666–667`). | Live real-time OMM SPX/ES dollar-gamma & dollar-charm inventory books (`SIG`/Citadel/Wolverine), exact institutional ETF cross-impact covariance matrices, and broker-specific FCM commission tiers. |
| **Platt–PAVA & Murphy Calibration (`v4.4–v4.5`, `lib.rs`, `storage.py`, `shadow_desk.py`)** | Murphy (1973) exact 3-term Brier partition $\text{BS} = \text{REL} - \text{RES} + \text{UNC} + \text{WBIN}$ (*J. Appl. Meteorol.* 12:595–600); Platt (1999) / Lin, Lin & Weng (2007, *Mach. Learn.* 68:267–276) target smoothing $t_+ = \frac{N_++1}{N_++2}, t_- = \frac{1}{N_-+2}$; Ayer et al. (1955) monotone Pool-Adjacent-Violators (`PAVA`); Mertens (2002) non-normal Sharpe SE. | `l2_reg = 0.05` centered at `(a=1.0, b=0.0)`, `isotonic_blend = 0.35` (`65% / 35%` at `>= 25` samples, `0.0` below `25` online samples), `n_bins = 10`, box bounds `a in [0.10, 5.0]`, `b in [-4.0, 4.0]`; `(strategy_id, pair_id)` deduplication & `CHRONOLOGICAL_OOS_SPLIT` at `>= 20` distinct settled markets; `calibration_min_resolved_samples = 8` with `min(n_pos, n_neg) >= 2` non-inversion guard, `max_murphy_reliability = 0.040`, `min_murphy_brier_skill_score = 0.0`, `murphy_gate_min_samples = 6`, nonlinear sigmoid Hessian SE + `REL - 0.02` floor. | Institutional market makers' private ensemble feature weights, live non-public poll/satellite feeds, and proprietary real-time Bayesian prior half-lives. |
| **Bitset Queue-Hazard Shield & Alt-Data (`v4.3–v4.5`, `lib.rs`, `pod_runners.py`, `lip_rebate_maker.py`)** | Cont, Kukanov & Stoikov (2014) queue depletion; Inverse-Gaussian first-passage barrier hitting law; Cody (1969, *Math. Comp.* 23:631–637) rational Chebyshev `erf`/`erfcx` avoiding $\exp(2\mu Q/\sigma^2)\Phi(-z_2)$ overflow; Kalshi `C * 0.0175 * P(1-P)` centicent ceiling (`C ≡ 0 mod 4` `$0`-rounding cliff) & `$0`-maker-fee `M=0` series (`PMMS`, `AAA`, `NHC`, `EIA`, `DTS`). | `ck_depletion_eta = 0.5`, `vpin_warn_threshold = 0.55`, `toxic_arrival_psi = 2.0`; `Pod6`: `horizon_sec = 30.0`, `uninformed_rate = 3.5/s`, `cancel_rate = 0.8/s`, `toxic_jump = 4.0c`, `min_maker_edge = 2.0c`; `LipQueueShieldedMakerStrategy`: `horizon_sec = 20.0`, `uninformed_rate = 4.0/s`, `toxic_jump = 3.5c`; ex-self `own_resting_price_cents` deduction + `1c` / `1`-tick retreat + `50%` `mod 4` step-down; `< 16 KiB` `/api/sister-bridge` wire cap. | Counterparty L3 order-by-order queue priority IDs (Kalshi exposes aggregated L2 depth, not individual L3 queue timestamps) and HFT cancel-to-fill burst distributions. |

---

## Section 6: Autonomous Closed-Loop Shadow Desk & Canary Promotion Gates (`R2` — `edge_finder/shadow_desk.py`)

### 6.1 Strict Mode Isolation, Hazard Filtering & Book Provisioning

1. **Strict `LIVE_SHADOW` / `KALSHI_DEMO` Isolation (`shadow_desk.py:103, 191–204`)**:
   - `AutonomousShadowDesk` strictly restricts `ShadowSessionConfig.mode` to `_VALID_SHADOW_MODES = (PromotionStage.LIVE_SHADOW, PromotionStage.KALSHI_DEMO)` and rejects `MICRO_LIVE_CANARY` at construction time.
   - In `LIVE_SHADOW`, execution routes to `SimulatedBroker`; in `KALSHI_DEMO`, execution routes to `KalshiOrderManager` (falling back to `_OfflineDemoKalshiOrderManager` / `_OfflineKalshiDemoTransport` whenever `KALSHI_DEMO_KEY_ID` / `KALSHI_DEMO_PRIVATE_KEY_PATH` are unset, `lines 901–945`).
   - `db_path=None` maps to `Path(":memory:")` (`line 863`), and `desk.close()` cleanly closes `LedgerStore` SQLite handles on Windows without leaving WAL file locks.
2. **Hazard-Gated Discovery Provisioning (`provision_from_opportunities`, `lines 1320–1495`)**:
   - Every candidate `ScannedMarketOpportunity` from `MarketAutoDiscoveryScanner` must clear **`hazard.hazard_score <= max_hazard_score`** (`0.25` MFAMS calibrated default).
   - Admitted candidates are routed into `CrossVenueBookPair`, `EventSlateState` (adding every constituent leg prior to `bus.register_slate`), or `SingleMarketState`, while disambiguating cross-venue `event_ticker` collisions and promoting prior standalone legs cleanly.

### 6.2 Deterministic 4-Layer Bus Pipeline & `_VpinSpreadWideningProxy`

`AutonomousShadowDesk.__init__` (`shadow_desk.py:853–1008`) registers subscribers onto `UnifiedEventBus` in strict deterministic order:
1. **Layer 1 — Inner Broker (`attach_to_bus`)**: `SimulatedBroker` (`LIVE_SHADOW`) or demo `KalshiOrderManager` (`KALSHI_DEMO`).
2. **Layer 2 — `RiskGuardian(vpin_guard_enabled=True)`**: Enforces drawdown limits, sequence-gap checks, `<= 120s` NTM `[35¢, 65¢]` pin pulls, `99¢` capital recycling, and `VPIN` spread/pull state.
3. **Layer 3 — Desk Observer (`_on_bus_event`, `lines 1220–1255`)**: Feeds `TradePrintEvent` into per-pair `VpinToxicityEngine` (`bucket_volume=250.0`, `window_n=10`, `"bvc"`), calls `route_vpin_update()` on bucket completion (`RiskGuardian.update_vpin_state` + `TelemetryEvent(source="VPIN_TOXICITY")`), triggers `MultiStrikeCompletenessScanner.scan_event_slate(state)` on synced `EventSlateState` L2 updates, and applies `ResolutionEvent` settlement + bounded causal online pod recalibration (`_maybe_refit_pod_calibrators`).
4. **Layer 4 — `Pod1..Pod6` via `_VpinSpreadWideningProxy` (`lines 680–839, 981–1075`)**:
   - Intercepts `post_only=True` orders whenever `RiskGuardian.active_spread_multiplier(pair_id) > 1.0`, symmetrically widening bids/asks in logit space via `VpinToxicityEngine.widen_logit_quotes` around `book.mid_yes_cents`.
   - Suppresses no-op `amend_order` hysteresis loops (`lines 805–823`) and enforces **Kalshi-only pod isolation** on `Pod2`, `Pod3`, `Pod5`, and `Pod6` (blocking non-Kalshi `SingleMarketState` or empty `kalshi_ticker` cross-venue pairs).

### 6.3 The 7 Default `PromotionReadinessCard` Gates (+ Opt-In 8th Murphy Calibration Gate)

Before promoting any strategy to `MICRO_LIVE_CANARY`, `_finalize_report()` (`shadow_desk.py:1750–1918`) evaluates all **7** default mandatory gates (plus the opt-in 8th `murphy_forecast_reliability` gate when `enforce_murphy_promotion_gate=True`; `ready_for_canary = (len(blocking_reasons) == 0)`):

| # | Gate Name (`PromotionGateCheck.name`) | Exact Pass Condition | Threshold String | Source Line |
|---|---|---|---|---|
| 1 | `sequence_integrity` | `len(bus.sequence_gaps) == 0` | `"== 0"` | `1774–1779` |
| 2 | `zero_lookahead_invariance` | `self._lookahead_violations == 0` (`published_ts_ms >= observed_ts_ms`, `settlement_ts_ms >= close_ts_ms`) | `"== 0"` | `1780–1785` |
| 3 | `double_entry_ledger_parity` | `portfolio.assert_double_entry_invariant()` passes (`True`) | `"True"` | `1786–1791` |
| 4 | `execution_activity` | `orders_submitted > 0 and fills_count > 0` | `"orders > 0 and fills > 0"` | `1792–1797` |
| 5 | `positive_net_pnl` | `net_pnl_usd > 0.0` | `"> $0.00"` | `1798–1803` |
| 6 | `positive_maker_markouts` | `len(m10_bps) > 0 and len(m5m_bps) > 0 and markout_10s_avg_bps > 0.0 and markout_5m_avg_bps > 0.0` (`1¢ = 100 bps`) | `"10s > 0 bps and 5m > 0 bps (n >= 1)"` | `1804–1817` |
| 7 | `vpin_toxic_flow_guard` | `config.vpin_guard_enabled and vpin_saves > 0` (`vpin_pulls + VPIN_TOXIC_FLOW_PULL rejects`) | `"enabled=True and saves >= 1"` | `1818–1826` |
| 8 *(opt-in)* | `murphy_forecast_reliability` | `distinct_pair_count >= murphy_gate_min_samples`, `REL <= max_murphy_reliability`, `BSS >= min_murphy_brier_skill_score` (using raw metrics unless online calibration + `>= 20` OOS split, and enforced per pod) | `"distinct_pairs >= 6, REL <= 0.040, BSS >= +0.000 (all pods)"` | `1833–1881` |

- **Default Verification Fixture (`build_default_shadow_snapshot(10_000.0)`)**: Discovers **`14`** opportunities (`12` scanner + `2` partner legs), rejects **`3`** traps (`0.70`, `0.30`, `0.95` > `0.25`), admits **`11`**, exercises `Pod1..Pod6`, trips `VPIN` `PULL_QUOTES` on `Pod3`, blocks the `"inflationary" != "inflation"` stem trap, and clears all 7 default gates. Run `python run_cockpit.py shadow --json` or `GET /api/shadow` to verify.

---

## Section 7: Short-Horizon Compounding, Grossman–Zhou Drawdown Control & Kyle-Cap Waterfall (`R3` — `edge_finder/compounding_sim.py`)

### 7.1 Exact Grossman–Zhou vs. Normalized Drawdown-Controlled Fractional Kelly

1. **Primary-Source Formula (`Grossman & Zhou 1993`, *Math. Finance* 3(3):241–276)**:
   - Under floor $W_t \ge \alpha M_t$ ($M_t = \max_{0 \le s \le t} W_s$, $D_{\max} = 1 - \alpha$), CRRA optimal risky fraction is $w_t^* = \frac{\mu - r}{\gamma \sigma^2}\left(1 - \alpha \frac{M_t}{W_t}\right)$.
2. **MFAMS Normalized Linear Cushion (`grossman_zhou_effective_fraction`, `compounding_sim.py:499–537`)**:
   $$f_{\text{eff}} = \kappa \cdot \max\!\left(0.0,\; 1.0 - \frac{\max(0.0, d_t)}{D_{\max}}\right) \cdot f_{\text{kelly}}, \qquad f_{\text{kelly}} = \min\!\left(f_{\text{kelly\_cap}},\; \frac{\mu}{\sigma^2}\right)$$
   - Default Quarter-Kelly $\kappa = 0.25$, max allowed drawdown $D_{\max} = 0.20$, and `f_kelly_cap = 0.48` (`2.00` delta-neutral) so $\kappa \cdot f_{\text{kelly\_cap}} = 0.12$ (`0.50` delta-neutral) matches `BankrollTierComparisonEngine` at $d_t = 0$ (`0.00 bps` parity). When $d_t \ge D_{\max}$, `waterfall_allocate` enters `"HALTED (Grossman-Zhou DD Brake)"` and clamps all risk fractions to `0.0`.

### 7.2 MacLean–Ziemba–Blazenko First-Passage & Busseti–Ryu–Boyd Tail Guarantee

1. **Overflow-Free First-Passage Probability (`maclean_first_passage_prob`, `compounding_sim.py:540–608`)**:
   - Probability of hitting upper wealth multiple $H > 1$ before lower drawdown barrier $\lambda = 1 - D_{\max} \in (0, 1)$ under drift $g$ and vol $s$ ($\theta = \frac{2g}{s^2}$):
     $$P(\text{hit } H \text{ before } \lambda) = \frac{\lambda^{-\theta} - 1}{\lambda^{-\theta} - H^{-\theta}}, \qquad \lim_{g \to 0} P = \frac{-\ln \lambda}{\ln H - \ln \lambda}$$
   - Evaluated strictly using negative exponents (`-expm1(theta * ln(lam))`) to prevent IEEE-754 float64 overflow when $\theta \gg 1$ (e.g., $\theta \approx 22.84$ at `$2,500` multi-pod Quarter-Kelly gives $P = 99.39\%$ for both `$10k` and `$25k`).
2. **Convex Tail-Risk Benchmark (`Busseti, Ryu & Boyd 2016`, `DOI 10.3905/joi.2016.25.3.118`)**:
   - Solving $\max_b \mathbb{E}[\log(r^T b)]$ s.t. $\mathbb{E}[(r^T b)^{-\lambda}] \le 1$ guarantees $\mathbb{P}(\inf_t W_t < \alpha) \le \alpha^\lambda = \beta$ ($\lambda = \frac{\log \beta}{\log \alpha}$), providing the theoretical upper benchmark against ad-hoc Kelly overbetting.

### 7.3 Two-Pass Multi-Pod Waterfall, 2026 FINRA Rule 4210 (`26-10`) Transition & Failure Modes

1. **Two-Pass Capital Waterfall (`compounding_sim.py:752–773`)**:
   - **Budget**: `deployable_budget = 0.65 * W` (`_DEPLOYABLE_FRACTION = 0.65`).
   - **Pass 1**: Ranks eligible `_TIER_STRATEGY_TEMPLATES` by `(cagr_pct, net_bps, -req_pool)` and caps each pod at `min(0.55 * deployable_budget, capacity_ceiling)` whenever `n_elig >= 2` (`_PASS1_DIVERSIFICATION_CAP = 0.55`), preventing single-pod concentration.
   - **Pass 2**: Spills any remaining budget down the ranked queue up to each pod's Kyle ceiling (`$28k` Kalshi niche -> `$45k` crypto 15m -> `$500k` equity VRP/PEAD -> `$1.5M` CME micros -> `$2.5M` cash-and-carry).
2. **Regulatory Gates & `SR-FINRA-2025-017` / Reg Notice `26-10` Toggle (`compounding_sim.py:316–329, 394, 689`)**:
   - `futures_margin_unlocked`: unlocks at `W >= $5,000.0` (`_FUTURES_MARGIN_MIN_USD`).
   - `pdt_unlocked`: with `enforce_pdt_gate=True` (conservative house/legacy Rule 4210 default), `EQUITY_EARNINGS_VRP_PEAD` requires `W >= $25,000.0`. Setting `enforce_pdt_gate=False` models SEC Release `34-105226` (`SR-FINRA-2025-017` / Regulatory Notice `26-10`, effective **June 4, 2026**, **18-month broker phase-in through October 20, 2027**), relaxing the equity defined-risk options pool to `_PDT_RELAXED_EQUITY_POOL_USD = $5,000.0`.
3. **Failure-Mode Baselines (`compounding_sim.py:861–1046`)**:
   - **`FULL_KELLY_1X`**: `kappa=1.0`, `f_kelly_cap=1.0`, no Grossman–Zhou DD brake -> severe `>20%` and `>50%` drawdown traps.
   - **`NAIVE_15M_CRYPTO_TAKER`**: `MACRO_MAINLINE_TAKER_VS_SIG` (`-170.00 bps/turn`, `400 turns/yr`, `f_eff = 0.0325`) -> `-26.38%` annual log-growth.
   - **`UNCAPPED_0DTE_BUYER`**: `-300.00 bps/turn`, `95%` std, `252 turns/yr`, `f_eff = 0.05` (`Beckmeyer, Branger & Gayda 2023`) -> `-66.23%` annual log-growth.

---

## Section 8: Equities, 0DTE Gamma/Charm & Micro-Futures ORB Execution (`R4` — `edge_finder/equities_spillover.py`)

### 8.1 `KXINX` vs. `SPXW` 0DTE Breeden–Litzenberger Digital Wedge & `GEX`/Charm Gate

1. **Exact Finite-Difference Sign & Black-76 Skew Cross-Check (`evaluate_kxinx_vs_spxw_digital_wedge`, `lines 292–533`)**:
   - Because European call prices $C(K)$ decrease strictly in strike $K$, the Breeden–Litzenberger digital call survival probability $\mathbb{Q}(S_T > K) = -e^{rT}\frac{\partial C}{\partial K}$ uses the **positive** difference `(C(K - dK) - C(K + dK))`:
     $$p_{\text{spread}} = e^{rT}\,\frac{C(K - \Delta K) - C(K + \Delta K)}{2\Delta K}$$
     (`equities_spillover.py:374`). Non-monotone spreads (`raw_p_spread < 0` or `> 1`) immediately trigger `REJECT_NON_MONOTONE_SPXW_SPREAD` (`0.00 bps`).
   - Cross-checked against `CrossAssetBasisEngine.breeden_litzenberger_digital_call(forward_price=S*exp(r*T), ..., risk_free_rate=0.0)` (`D(K,T) = N(d_2) - \text{Vega}\cdot \frac{d\sigma}{dK}`), deducting exact Kalshi `FeeEngine` taker/maker fees at `clip_contracts = 100`.
2. **Dealer `GEX` Regime Classification & Late-Day Charm Gate (`lines 431–480`)**:
   - **`POSITIVE_GEX_PIN` (`GEX > 0`, `Adams et al. 2025/2026`)**: Dealer hedging dampens spot volatility (`~61` ann. bps reduction on average). Allows `BUY_KXINX_{YES,NO}_TAKER` at `best_taker >= 1.5¢` and `POST_KXINX_{YES,NO}_MAKER` at `best_maker >= 1.0¢` (else `NO_TRADE_INSIDE_FEE_BAND`).
   - **`NEGATIVE_GEX_CASCADE` (`GEX <= 0`, `Barbon & Buraschi 2020/2021`, `Brogaard et al. 2023+`)**: Pro-cyclical dealer hedging amplifies spot velocity and retail 0DTE noise (`+15.1%` vol per 1-SD 0DTE surge). **Passive maker quoting is strictly banned** (`maker_net_edge` is never credited); requires `best_taker >= 1.0¢`, else `HOLD_OFF_NEGATIVE_GEX_VOL_REGIME` (`action_net_edge = 0.00 bps`).
   - **Late-Day Charm Flag**: `is_late_day_charm_window = (t * 252.0 * 6.5) <= 1.5` hours (14:30–16:00 ET mechanical `ES`/`MES` delta-unwind window).

### 8.2 Overnight vs. Intraday Tug-of-War (`Lou, Polk & Skouras 2019`)

- `decompose_overnight_vs_intraday` (`lines 536–655`) enforces multiplicative compounding $(1 + r_{\text{total}}) = (1 + r_{\text{on}})(1 + r_{\text{id}})$ and scores opening auction imbalance + tug-of-war reversal pressure:
  $$\text{expected\_intraday\_reversal\_bps} = -0.35\, r_{\text{on,bps}} - 0.20\, r_{\text{on,20d,bps}} - 2500.0 \cdot \frac{\text{Auction\_Imbalance}}{\text{ADV}}$$
- Classifies regimes at `+-25 bps` overnight / `-+10 bps` intraday (`TUG_OF_WAR_FADE_BEARISH`, `TUG_OF_WAR_BOUNCE_BULLISH`), `+-0.002` (`0.2%` ADV) auction imbalance (`OPENING_IMBALANCE_OVEREXTENSION`, `OPENING_IMBALANCE_CAPITULATION`), and `+-15 bps` aligned continuation (`ALIGNED_CONTINUATION`).

### 8.3 CME Micro-Futures (`MES`/`MNQ`/`MBT`) 5m ORB (`Zarattini, Barbon & Aziz 2024`)

- `evaluate_micro_futures_orb` (`lines 658–803`) enforces `RVOL >= 100.0%` ("Stocks in Play" volume gate), `stop_distance = max(tick_size, 0.10 * ATR_14d)`, and friction-inclusive contract sizing:
  $$\text{round\_turn\_cost} = 2 \cdot \text{fee\_per\_side} + 2 \cdot \text{slippage\_ticks} \cdot \text{tick\_value}, \qquad \text{contracts} = \left\lfloor \frac{\text{equity} \cdot \text{risk\_frac}}{\text{stop\_usd} + \text{round\_turn\_cost}} \right\rfloor$$
- Default specs (`MICRO_FUTURES_SPECS`): **`MES`** (`$5`, `0.25` tick = `$1.25`, `$0.52`/side), **`MNQ`** (`$2`, `0.25` tick = `$0.50`, `$0.52`/side), **`MBT`** (`0.10 BTC`, `$5.00` tick = `$0.50`, `$1.32`/side). If `round_turn_cost >= stop_usd`, trade is rejected via `PASS_FRICTION_EXCEEDS_STOP` (`contracts = 0`).

### 8.4 Kalshi Macro Shock -> Sector ETF Betas (`TLT`, `KRE`, `IWM`, `SMH`)

- `map_kalshi_macro_to_etf_betas` (`lines 252–277, 806–874`) routes event tickers across `FED_POLICY`, `TARIFF_TRADE`, `CPI_INFLATION`, and `MACRO_GENERIC`, scaling calibrated ETF beta priors (`FED_POLICY`: `TLT -140`, `KRE -95`, `IWM -110`, `SMH -85` bps per `+1.0` prob shock) and sorting by `(-|expected_etf_move_bps|, _ETF_ORDER)`. Run `python run_cockpit.py equities --json` or `GET /api/equities` to inspect all four Section 8 engines end-to-end.

---

## Section 9: Wave 4–6 Online Calibration, Fused Bitset `erfcx` Queue-Hazard Shield & Cross-Desk Wire Replay (`v4.3–v4.5` · `mfams_fastcore v0.9.0`)

### 9.1 Centered-Prior Platt–PAVA Calibration & Exact Murphy (1973) Brier Decomposition

1. **Verified Primary-Source Calibration & Scoring Theory (`Murphy 1973`, `Platt 1999`, `Lin–Lin–Weng 2007`, `Ayer et al. 1955`)**:
   - **Exact Brier Vector Partition (`Murphy 1973`, *J. Appl. Meteorol.* 12(4):595–600)**: Partitioning $N$ binary forecasts $p_i \in [0, 1]$ and outcomes $y_i \in \{0, 1\}$ into $K$ bins with counts $n_k$, bin means $(\bar{p}_k, \bar{o}_k)$, and overall base rate $\bar{o} = \frac{1}{N}\sum y_i$:
     $$\text{BS} = \underbrace{\frac{1}{N}\sum_{k=1}^K n_k(\bar{p}_k - \bar{o}_k)^2}_{\text{REL (Reliability)}} \;-\; \underbrace{\frac{1}{N}\sum_{k=1}^K n_k(\bar{o}_k - \bar{o})^2}_{\text{RES (Resolution)}} \;+\; \underbrace{\bar{o}(1 - \bar{o})}_{\text{UNC (Uncertainty)}} \;+\; \underbrace{\frac{1}{N}\sum_{k=1}^K \sum_{i \in B_k}(p_i - \bar{p}_k)(p_i + \bar{p}_k - 2y_i)}_{\text{WBIN (Within-Bin Continuous Correction)}}$$
     Including `within_bin_term` makes the identity hold to machine precision (`< 1e-12`) even for continuous unbinned probabilities.
   - **Bayesian Target Smoothing & Monotone Isotonic Pooling**: Following **Platt (1999)** and **Lin, Lin & Weng (2007, *Mach. Learn.* 68:267–276)**, replacing raw $\{0, 1\}$ targets with $t_+ = \frac{N_+ + 1}{N_+ + 2}$ and $t_- = \frac{1}{N_- + 2}$ prevents Newton-Raphson divergence under perfect separation, while **Ayer et al. (1955)** Pool-Adjacent-Violators (`PAVA`) enforces exact non-decreasing monotonicity in $O(N)$ stack passes.
2. **MFAMS Calibrated Implementation (`fast_platt_pava_calibrate_and_murphy`, `AutonomousShadowDesk`)**:
   - Regularizes log-odds parameters $(a, b)$ toward the identity prior $(1.0, 0.0)$ (`l2_reg = 0.05`, box `[0.10, 5.0] x [-4.0, 4.0]`) with Armijo directional-derivative line search, blends `(1 - 0.35) * Platt + 0.35 * PAVA` (`65% / 35%`, using pure Platt `0.0` below `25` online samples), deduplicates resolved rows per `(strategy_id, pair_id)`, and switches `LedgerStore.compute_murphy_brier_decomposition` automatically from `"REGULARIZED_BAYES_FIT"` to `"CHRONOLOGICAL_OOS_SPLIT"` at `>= 20` distinct settled markets.
   - Inside `AutonomousShadowDesk`, once `>= calibration_min_resolved_samples` (`8` default) distinct settled markets with both outcome classes (`min(n_pos, n_neg) >= 2`) resolve for a pod, `calibrate_pod_forecast` maps raw probability to `p_cal` and inflates epistemic standard error via nonlinear sigmoid Hessian $H^{-1}$ intervals `0.5 * |sigmoid(z + s_z) - sigmoid(z - s_z)|` plus $\sqrt{\max(0, \text{REL} - 0.02)}$ (`enforce_murphy_promotion_gate=True` gates canary promotion on `REL <= 0.040` and `BSS >= 0.0` across all pods).

### 9.2 Fused `[u64; 157]` Bitset Queue-Ahead & `erfcx` Inverse-Gaussian Maker Shield (`mfams_fastcore v0.9.0`)

1. **Zero-Allocation Bitset Queue-Ahead (`FastDeciCentBook::queue_ahead_contracts`, `< 40 ns`)**:
   - Scans the 157-word `u64` occupancy bitset directly in registers using hardware `trailing_zeros()` bit-clearing (`word &= word - 1`):
     - `BUY YES @ p` (`is_yes_bid = true`): sums `yes_bids[s]` for all occupied slots at or better (`s >= s0`), subtracting $\min(\text{bids}[s_{\text{own}}],\; \text{own\_resting})$ whenever our resting quote at `own_resting_price_cents` sits at or better than `p` ($s_{\text{own}} \ge s_0$, eliminating phantom self-shield on `1¢` retreats).
     - `BUY NO @ p_no` (`is_yes_bid = false`, mapped to `YES Ask @ 100 - p_no`): sums `yes_asks[s]` for all occupied slots at or better (`s <= s0`), subtracting ex-self resting depth whenever $s_{\text{own}} \le s_0$.
2. **Cancellation-Free Cody (1969) `erfcx` Inverse-Gaussian Hitting Kernel (`evaluate_queue_hazard_ev`, `< 75 ns`)**:
   - Models effective queue barrier $Q_{\text{eff}} = Q_a + \frac{1}{2}q$ under Cont–Kukanov cancellation fraction $\eta_{\text{CK}} = 0.5$ and VPIN-modulated toxic sweep intensity $\lambda_{\text{tox}} = \lambda_u \cdot \text{VPIN}\cdot \big(1 + \psi \frac{\max(0, \text{VPIN} - v_{\text{warn}})}{1 - v_{\text{warn}}}\big)$:
     $$P(\tau_{\text{hit}} \le T) = \Phi(z_1) + \frac{1}{2}\exp\!\left(-\frac{1}{2}z_1^2\right)\operatorname{erfcx}\!\left(\frac{z_2}{\sqrt{2}}\right), \qquad z_{1,2} = \frac{\mu_Q T \mp Q_{\text{eff}}}{\sigma_Q\sqrt{T}}$$
     capped by self-slice trade-flow passage (`min(p_ig_queue, p_ig_self)` so passive cancellations alone never synthesize phantom fills when $\lambda_{\text{trade}} \to 0$).
   - **Closed-Loop `1¢` / `1`-Tick Passive Step-Down (`Pod6AltDataAndCliffMaker`, `LipQueueShieldedMakerStrategy`)**: Whenever top-of-book `expected_net_ev_cents_per_ct <= 0`, both makers probe a `1¢` (`prev_valid_tick`) retreat at `50%` `mod 4` clip size; if retreated net EV is `> 0`, they amend/submit at the shielded level (`queue_hazard_stepdowns += 1`), else cancel immediately (`POD6_QUEUE_HAZARD_SHIELD` / `LIP_QUEUE_HAZARD_SHIELD`).

### 9.3 Cross-Desk `EVENT_CLUSTER_REPLAY_V1` Wire Bridge & Port 8000/8001 Safety Controls

- `GET /api/sister-bridge` (`edge_finder/server.py`) exports live Kalshi L2 asks (`yes_ask_usd`, `prob_change_24h`), 6-contract `cross_desk_hedge_quotes` (including `KXNFP -> DIA`), and `BacktestValidator.export_event_cluster_envelope` (`EVENT_CLUSTER_REPLAY_V1`) inside a two-stage `< 16 KiB` (`15,872`-byte ceiling) JSON payload consumed by `MFAMS-Equities-Desk` (`Port 8001`, cointegration/SPRT/CVaR cross-desk risk).
- Operator Cockpits expose topbar safety chips (`#topbar-reserve-chip`, `#topbar-bss-chip`, 2-step `#btn-topbar-kill-arm` on Port `8000`; `#floor-cushion-badge` and `#recon-provenance-badge` on Port `8001`) backed by `/api/healthz` `HTTP 503` zombie-daemon detection.
