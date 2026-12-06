# edge finder: backtester handoff

paste the prompt below into claude (or just follow it yourself) with this folder attached.

## what's in this folder
- README.md: how the whole data pipeline works
- fees.py: both venues' fee formulas
- gaps.py: the gap scan (reuse its loading code)
- common.py, match.py, backfill.py: needed to re-pull the raw minute data
- data/pairs.csv: one row per matched game (k_result_a = kalshi result, match_conf = match quality)
- data/gaps/episodes.csv: one row per gap (direction, max_gap_c, fees_at_peak_c, net_at_peak_c, pm_trades_at_gap, pm_shares_at_gap, ...)
- data/gaps/game_summary.csv: one row per game

## what's NOT in this folder (too big to email, ~2 GB)
data/kalshi_candles/, data/pm_prices/, data/pm_trades/. you need them for steps 2, 3c and 4.
either get them from sofi, or rebuild them (slow, no api keys needed):

    pip install requests pandas pyarrow
    py match.py
    py backfill.py --all --trades

(`py` is the windows launcher; use `python` on mac/linux)

## the prompt

```
i'm picking up part of a team project (MFAMS Project H: Edge Finder). we compare
kalshi vs polymarket prices on men's college basketball game-winner markets,
nov 2025 -> nov 2026, ~5,900 matched games. everything here is historical data.

already done:
- match.py pairs games across the two venues -> data/pairs.csv (has a match_conf column)
- backfill.py pulled 1-min kalshi candles (bid/ask), ~1-min polymarket prices
  (one price, no bid/ask), and every trade on both
- gaps.py marks every minute where the polymarket price sits >= 3c outside
  kalshi's bid/ask -> data/gaps/episodes.csv (one row per gap) and
  data/gaps/game_summary.csv (one row per game)
- fees.py has both fee formulas: kalshi taker = 0.07 x P x (1-P) per contract,
  rounded up to the cent on the whole order; polymarket taker = 0.05 x p x (1-p).
  net edge = gap - kalshi fee - polymarket fee. holding to settlement costs nothing.

what i need, in this order:
1. clean the sample: drop voided games (keep only games where k_result_a in
   pairs.csv is yes or no) and games where match_conf isn't "high". report how
   many games and episodes are left.
2. funnel from a 1c threshold: gaps found -> gaps net positive after fees ->
   gaps still open 1, 2 and 5 minutes later.
3. backtester (new file, backtest.py): for each gap, buy the cheap side on one
   venue and the opposite side on the other, subtract fees using fees.py, hold
   to settlement, log p&l per trade. run it under three fill assumptions:
   a) optimistic: filled at the gap price every time
   b) trade-backed: only gaps where a polymarket trade actually printed at
      that price (pm_trades_at_gap > 0), sized to pm_shares_at_gap
   c) delayed: enter 1 minute late, only if the gap is still open
   output: one csv row per trade, plus a summary for each assumption (number of
   trades, total and mean p&l, win rate, p&l by month, p&l by kalshi volume bucket).
4. lead-lag: in the gap minutes, which venue moves toward the other afterward?

things to know:
- polymarket history is a single price, not a real ask, so (a) is an upper
  bound. (b) is the number we'll defend when we present.
- kalshi volume = contracts, polymarket volume = shares, not dollars.
- minutes can be missing in the kalshi candles; forward-fill bid/ask.
- read README.md and the csv headers before writing anything, and reuse
  fees.py and the loading code in gaps.py instead of rewriting them.
- steps 1, 3a and 3b only need the csvs in this folder. steps 2, 3c and 4 need
  the raw minute data (see HANDOFF.md).
- we present in about a week, so simple and correct beats fancy.
```
