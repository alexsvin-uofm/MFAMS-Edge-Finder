# MFAMS Project H — Edge Finder
## Backtest handoff: completed research analysis
**Data:** Sofi's original matched-game metadata and historical raw archive, November 2025–November 2026. **Fee assumptions:** the supplied `fees.py` (rates dated December 3, 2026); historical fee schedules were not independently verified. This is a historical, read-only study, not a recommendation to trade.

### 1. Sample cleaning and data audit

| Item | Count |
|---|---:|
| Original matched Kalshi game records | 6,103 |
| Keep result yes/no and high match confidence | 5,451 |
| Original 3-cent episodes | 21,298 |
| Cleaned original 3-cent episodes | 18,480 |
| Cleaned games in original game_summary | 5,449 |
| Cleaned games with original 3-cent gaps | 2,630 |
| Missing required raw price files (excluded) | 2 |
| Duplicate Polymarket condition rows (both excluded) | 2 |
| ESPN final score comparable to Kalshi result | 5,305 |
| ESPN/Kalshi final-score disagreements (excluded) | 2 |
| Eligible modeling candidates | 5,445 |
| Scanned with a nonempty analysis window | 5,415 |
| No analysis window | 30 |
| Scanned with at least one valid gap-analysis price observation | 5,066 |
| Games with ≥1-cent episodes | 4,944 |

The requested cleaned sample is retained separately; the additional exclusions apply to the causal analysis and the comparable legacy benchmarks. The duplicate pair is Loyola Chicago–Cleveland State, Nov 3, 2025; neither record is arbitrarily chosen. Missing events and all file checks are in `file_audit.csv`. `espn_disagreements.csv` records the two score discrepancies. The raw pairs.csv and original handoff pairs.csv are byte-identical. Each required folder contained 5,977 Parquet files, with 5,449 eligible records present in each. Header/footer magic was checked for those eligible files. The concatenated six-part archive was successfully listed end-to-end using tar (exit 0); the previously partially extracted box-score folder is not needed for any requested calculation. The data do not supply authoritative Polymarket settlement outcomes; the ESPN check is not a substitute for that information.

### 2. 1-cent gap funnel

| Stage | Episodes | % of all |
|---|---:|---:|
| Gross gap ≥ 1c | 73,343 | 100.00% |
| Ever net positive | 25,110 | 34.24% |
| Continuously profitable at +1 minute | 14,162 | 19.31% |
| Continuously profitable at +2 minutes | 10,590 | 14.44% |
| Continuously profitable at +5 minutes | 6,931 | 9.45% |

22,831 episodes are net positive at their opening minute. 755 have qualifying strict trade evidence. Count one episode per uninterrupted run of valid minutes with gross gap ≥1c in the same direction. Anchor persistence at the FIRST fee-positive minute of that episode, not its retrospective peak. Persistence requires all intervening minutes to meet the threshold and remain net positive in the same direction. A 100-contract order is used for fee calculations in the funnel. The window is 24 hours before scheduled tip through strictly less than four hours after scheduled tip; the source loader also ends at Kalshi close. The handoff's original `gaps.build` is reused (Kalshi minute-end data and conservative within-minute quote extrema, forward fill up to 60 minutes; trailing Polymarket observation within 75 seconds). The synthetic price of the other PM outcome is the complement of the team-A history price; this is NOT an executable ask. Zero/one PM proxy prices are excluded from signal detection.

### 3. Causal-entry backtesting

| Model | Trades | Games | Paired contracts | Aggregate cost | P&L | Mean P&L | ROI |
|---|---:|---:|---:|---:|---:|---:|---:|
| A optimistic | 25,110 | 3,783 | 2,511,000 | $2,413,136.95 | $97,863.05 | $3.90 | 4.06% |
| B strict trade-backed | 755 | 518 | 88,800 | $88,256.93 | $543.07 | $0.72 | 0.62% |
| C delayed | 14,162 | 2,733 | 1,416,200 | $1,355,847.19 | $60,352.81 | $4.26 | 4.45% |

All three have 100% conditional modeled win rate because only fee-positive paired purchases are admitted, and the modeled combined payout equals the paired contract count. This is mechanical, NOT an empirical win probability or a guarantee. Aggregate purchase cost is not peak simultaneous capital or annualized return.

**A:** At the first fee-positive observation in a 1c episode, buy the cheap outcome on one venue and opposite outcome on the other. Fixed 100 contracts on each leg. The Kalshi price uses the conservative minute quote extrema; the PM price is a proxy. This is an optimistic paired-fill scenario, not an upper bound on all possible policies.

**B:** Start searching at the first fee-positive observation. Require a PM BUY print of the actual desired token during the episode, at or after the latest completed qualifying minute and strictly before the next minute, within half a cent of the implied PM purchase price. Use its actual printed price and floor its actual printed shares to an equal integer contract count on both venues. Enter on the first qualifying profitable print per episode, with exact order-size fees. No episode-end volume is used. The recorded print is an evidence proxy, not proof that the same shares could be bought by another trader; the Kalshi quote is historical and has no matching depth or fill guarantee. A separate evidence CSV contains the source trade timestamps, token, size, and matching transaction hashes. All 755 were rechecked against source BUY prints. This more conservative version is intentionally different from Sofi's literal episode-volume specification; the original benchmark is preserved below.

**C:** Enter exactly one minute after A's first fee-positive observation, only if continuously positive at that point. Fixed 100 contracts, contemporaneous observed price proxies. This does not model actual legging risk.

**Fee and payout:** For n paired contracts, cost = n*(K price + PM price) + ceil(100*0.07*n*K*(1-K))/100 + 0.05*n*PM*(1-PM). The original fee function implements rounding tolerance. P&L = n - cost, conditional on consistent binary resolution and both legs filling. Kalshi payout is determined from its recorded result; Polymarket payout is inferred from consistent resolution. Neither leg's actual execution nor independent Polymarket settlement is established. No capital, position, spread slippage, market impact, fill probability or inventory constraints are applied. Model B's largest modeled order is 5,484 contracts. Order-size stress tests are supplied.

#### Original handoff A/B benchmark (3c episodes, retrospective peak)

To reproduce the handoff's supplied episode-level method, reconstruct the exact original peak from raw minute data (rather than using the close bid/ask in the CSV, which need not equal the conservative extrema). Retain the original 3c episodes on the modeling sample. A uses 100 contracts; B requires `pm_trades_at_gap > 0` and uses floor(`pm_shares_at_gap`) contracts. 18,463 comparable original peak episodes were checked; all match their raw peak direction and gross gap to the CSV's rounding precision.

| Model | Trades | Paired contracts | P&L | ROI |
|---|---:|---:|---:|---:|
| Legacy A peak | 18,425 | 1,842,500 | $132,546.65 | 7.75% |
| Legacy B episode volume | 816 | 1,026,856 | $42,074.30 | 4.27% |

These figures are **NOT causal and should not be presented as achievable profits**: the peak is selected using future information and full episode volume is not necessarily available at the peak, at the same price, or on the correct side. The strict B model has a different threshold and selection rule, so the difference is not a controlled estimate of the isolated effect of one modeling change. For the presentation, label the legacy estimates as optimistic retrospective benchmarks and use strict B as a more defensible conditional scenario.

#### Monthly and volume breakdowns

See `pnl_by_month.csv`, `pnl_by_kalshi_volume.csv` for A, B, C and the corresponding legacy tables for original A/B. Month is Eastern time of entry (not settlement); volume bins are <10k, 10k–<100k, 100k–<1m, ≥1m lifetime Kalshi contracts. Volume buckets are retrospective stratification, NOT trade-time features. Model B monthly P&L: Nov 2025 $86.93; Dec $138.94; Jan 2026 $200.86; Feb $83.00; Mar $22.59; Nov 2026 $10.74. No B trades in Apr 2026.

#### Sensitivity (strict B)

A fixed added execution cost per paired contract, holding original selections, quantities, and fee dollars unchanged, yields: 0c $543.07; 0.25c $321.07; 0.5c $99.07; 0.75c −$122.93; 1c −$344.93; 2c −$1,232.93. Break-even extra cost is $543.070289 / 88,800 = $0.0061156564 per pair = 0.6116c. A 100-contract cap, recomputing fees without reselecting trades, produces $223.58 on 33,084 pairs (0.68% ROI). Size-capped and cost-stressed scenarios retain all original trades, including any resulting losses. These are sensitivities, not measured slippage or available depth.

### 4. Lead-lag

For every valid gross ≥1c gap minute, examine exact elapsed 1, 2 and 5 minute endpoints within the analysis window. Let s be +1 if PM is high and −1 if PM is low relative to the conservative Kalshi quotes at t. Kalshi movement toward PM is s*(K midpoint[t+h]−K midpoint[t]); PM movement toward K is −s*(PM[t+h]−PM[t]). Positive movement means toward, zero or negative means not toward. "Neither" includes movements away from the other venue as well as no change. Only valid source-loader endpoints are included; missing intermediate endpoints are permitted for this lead-lag calculation (unlike persistence). Count overlapping minutes descriptively, not as independent statistical observations.

| Horizon | Observations | K only | PM only | Both | Neither |
|---|---:|---:|---:|---:|---:|
| 1 minute | 1,176,802 | 2.07% | 7.17% | 0.82% | 89.93% |
| 2 minutes | 1,172,322 | 3.25% | 9.57% | 1.04% | 86.14% |
| 5 minutes | 1,164,061 | 5.83% | 13.90% | 1.60% | 78.67% |

The equal-game-weighted results have the same ordering: at one minute, average per-game PM-only share 13.49% versus K-only 3.62%; at five minutes 22.19% versus 10.15%. These observations are consistent with Kalshi leading observed PM prices, not proof of informational leadership or causality. PM history is not a midpoint/ask, timestamps and update rates differ, and the 60-minute Kalshi forward-fill convention and repeated PM values may amplify apparent lag. Further live bid/ask data and activity/staleness-filtered analysis are needed before a causal interpretation. No p-values are claimed for serially correlated observations.

### Validation and limitations

- All 5,415 comparable scanned games reproduce Sofi's original per-game 3c episode count exactly (18,463 episodes); all 18,463 original peak reconstructions pass. No analysis errors or failed PM trade reads in the completed scan. 349 of the scanned games have no valid observations; 30 more lack a window.
- Six unit tests pass; `validate_results.py` independently reconstructs both fees, costs and payouts, verifies episode uniqueness, directional and entry-time constraints, monotonic funnel counts, and monthly/volume reconciliation. 40,027 causal simulated trade rows and 73,343 episode rows validated. `verify_trade_evidence.py` checked every strict B row against a source BUY print.
- The execution runtime lacked PyArrow, and installing it failed. The included `parquet_fallback.py` is a narrowly scoped reader for flat Snappy Parquet with plain/dictionary encoding; it checks row counts, null counts and numeric extrema against file metadata, fails on unsupported formats, and reproduced every comparable original 3c count. It has NOT been cross-validated against PyArrow in this runtime. Use standard PyArrow on the Mac to rerun and compare. This limitation is explicitly recorded; exact replication of prior outputs reduces but does not eliminate reader risk.
- Historical fees, independent PM outcomes, contemporaneous market depth and the ability to fill both legs remain unverified; no live trading has occurred. The reported P&L is conditional, not realized. The original handoff's look-ahead-prone peak benchmark is preserved separately rather than silently substituted.

### Reproduce locally

This ZIP includes the original source and metadata plus all new analysis scripts and results. It intentionally does not duplicate the multi-gigabyte raw archive already on your Mac. Unzip to a new folder; original data files are not modified. Open a terminal in the extracted folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest test_backtest -v
python3 backtest.py --data "$HOME/Downloads/data" --out reproduced --workers 4
python3 handoff_benchmark.py --data "$HOME/Downloads/data" --results reproduced --workers 4
python3 sensitivity.py --results reproduced
python3 validate_results.py --results reproduced
python3 verify_trade_evidence.py --data "$HOME/Downloads/data" --results reproduced --workers 4
```

Use the normal PyArrow reader (do not pass `--fallback` on Mac). The provided `results/` are the completed historical run; `reproduced/` preserves that run for comparison. Adjust the data path only if your folder was moved. All scripts are read-only with respect to the raw data.

### Suggested presentation conclusion

Across 73,343 gross gaps, 25,110 (34.24%) become net-positive under the supplied fee model, 6,931 (9.45%) remain continuously profitable for five minutes, and only 755 have strict same-side trade-print support. The strict conditional paired-fill estimate is $543.07 on $88,256.93 aggregate costs (0.62%); about 0.61c per pair of extra costs erases it. PM price history more frequently moves toward Kalshi than the reverse. The retrospective episode-volume estimate is substantially more optimistic and is not an achievable return estimate. The next step is to use the group's live order book data to establish actual fillability, paired-leg execution, and settlement agreement.
