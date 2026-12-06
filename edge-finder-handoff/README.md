# edge finder — data pipeline (college basketball, game winner)

setup (once):  `pip install requests pandas pyarrow`
no api keys needed, everything here is public read-only market data.

| step | command | output |
|---|---|---|
| 1. match games across platforms | `py match.py` | `data/pairs.csv`, `data/unmatched_kalshi.csv` |
| 2. historical backfill | `py backfill.py --team michigan --exact --trades` or `--all` | `data/kalshi_candles/`, `data/pm_prices/`, `data/*_trades/` (parquet, one file per game) |
| 3. live capture | `py collect.py` (leave running) | `data/live.sqlite`, table `snaps` |

| 4. play-by-play | `py pbp.py --team michigan --exact` or `--all` | `data/pbp/` (one row per play), `data/espn_games.csv` |
| 4b. box scores + game context | `py box.py` (after pbp.py) | `data/box/` (one row per player), `data/game_context.csv`, `data/espn_schedule.csv` |
| 4c. master index | `py games.py` (any time) | `data/games.csv`: one row per game with its ids on kalshi, polymarket and espn, game context, and which datasets exist for it. start here |
| 5. look at one game | `py plot_game.py MARQMICH` | `data/plots/<event>.png` (needs `pip install matplotlib`) |

## what each dataset actually is
- **pbp**: espn play-by-play for finished games. every play has `ts` (real-world unix time, so it joins to prices), score for both teams (`score_a`/`score_b` in pairs.csv team order), game clock, play type (shots, rebounds, fouls, timeouts, substitutions), player ids, shot location, and espn's own win probability (`espn_wp_a`). ~1% of espn's timestamps are wrong; those are interpolated and flagged `ts_fixed` (original kept in `ts_raw`).
- **kalshi_candles**: 1-min bars per team market: yes bid / yes ask (close + high/low in the bar), last trade, volume, open interest. minutes with no bar exist -> forward-fill bid/ask when resampling.
- **pm_prices**: ~1 point/min per outcome token, ONE price (no bid/ask, polymarket doesn't say if it's mid or last). fine for correlation / lead-lag, not for "could i have bought at this".
- **trades**: every print on both. polymarket trades are the only historical *executed* prices there.
- **live snaps**: best bid/ask + size on both, same loop (~0.5s apart). polymarket rows also keep top 5 levels in `depth`. this is the only source of real polymarket asks, and it can't be backfilled.

- **box**: per player per game: starter flag, minutes, points, fouls, shooting splits, rebounds, assists, turnovers. players who didn't play have blank stats.
- **game_context.csv**: per game: home team (a / b / neutral), venue + city, conference game, rank of each team at the time, wins/losses and days of rest going INTO the game (computed from the full schedule, so the game itself is not counted). caveats: `rank` is the poll ranking in the regular season but the SEED during the ncaa tournament; rest days are blank for a team's first game; records only count games espn lists.

## coverage
- `py match.py` covers last season (nov 2025 – apr 2026) and this season: ~6,000 matched games.
- last season lives in kalshi's archive endpoints; the scripts route there automatically.
- polymarket minute prices still come back for games a year old.
- `collect.py` keeps its own `data/pairs_live.csv` (next few days of games) and never touches `pairs.csv`.
- volumes: kalshi = contracts, polymarket = shares (not dollars). trade sizes sum exactly to the reported volume on both.

## known gaps / todo
- matcher is name-based (kalshi "Michigan" vs polymarket "Michigan Wolverines", same date). misses go to `unmatched_kalshi.csv`; fix by adding to `ALIASES` in match.py. check rows where `match_conf != high`.
- moneyline only. both platforms also list spreads + totals (lines differ per platform, so matching needs the line too).
- fees not applied anywhere yet.
- both team markets are stored per platform: buying team A = min(ask_A, 1 - bid_B) on the same venue.
