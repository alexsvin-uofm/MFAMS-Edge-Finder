"""pull historical data for matched games. run match.py first.

    py backfill.py --team michigan          # just games with "michigan" as a kalshi team name
    py backfill.py --team michigan --exact  # U-M only (not michigan st / central michigan ...)
    py backfill.py --all                    # every matched game (slow: ~10-20s per game)
    py backfill.py --all --trades           # also every trade print on both sides

per game it writes (and skips next time if the game is final + file exists):
    data/kalshi_candles/<k_event>.parquet   1-min bars w/ yes bid, yes ask, last price, volume, OI, for BOTH team markets
    data/pm_prices/<k_event>.parquet        ~1-min polymarket price series for both outcome tokens (one price, no bid/ask)
    data/kalshi_trades/, data/pm_trades/    with --trades
"""
import argparse, datetime as dt
import pandas as pd
from common import *

def ts(s):
    return int(pd.Timestamp(s).tz_convert("UTC").timestamp()) if pd.Timestamp(s).tzinfo else int(pd.Timestamp(s, tz="UTC").timestamp())

_cut = None
def cutoff():
    global _cut
    if _cut is None: _cut = get(KALSHI + "/historical/cutoff") or {}
    return _cut

def kalshi_candles(ticker, start, end, settled):
    """1-min candles. kalshi moves old markets to /historical once they settle before the cutoff."""
    old = bool(settled) and "market_settled_ts" in cutoff() and ts(settled) < ts(cutoff()["market_settled_ts"])
    url = (KALSHI + f"/historical/markets/{ticker}/candlesticks") if old else \
          (KALSHI + f"/series/{K_SERIES}/markets/{ticker}/candlesticks")
    rows, step = [], 3 * 86400   # 4320 one-minute bars per call
    for s in range(start, end, step):
        d = get(url, {"start_ts": s, "end_ts": min(s + step, end), "period_interval": 1})
        for c in (d or {}).get("candlesticks", []):
            # live endpoint names fields "close_dollars"/"volume_fp"; the archive uses "close"/"volume"
            def f(grp, k):
                g = c.get(grp) or {}
                return pd.to_numeric(g.get(k + "_dollars", g.get(k)), errors="coerce")
            rows.append(dict(ts=c["end_period_ts"], ticker=ticker,
                             yes_bid=f("yes_bid", "close"), yes_ask=f("yes_ask", "close"),
                             yes_bid_low=f("yes_bid", "low"), yes_ask_low=f("yes_ask", "low"),
                             yes_bid_high=f("yes_bid", "high"), yes_ask_high=f("yes_ask", "high"),
                             last=f("price", "close"), vwap=f("price", "mean"),
                             volume=float(c.get("volume_fp", c.get("volume")) or 0),
                             open_interest=float(c.get("open_interest_fp", c.get("open_interest")) or 0)))
    df = pd.DataFrame(rows)
    return df.drop_duplicates("ts", keep="last") if len(df) else df   # 3-day chunks share a boundary bar

def pm_prices(token, start, end):
    rows = []
    for s in range(start, end, 86400):   # 1-min fidelity only comes back in ~1-day windows
        d = get(CLOB + "/prices-history", {"market": token, "startTs": s, "endTs": min(s + 86400, end), "fidelity": 1}, quiet=True)
        rows += [dict(ts=h["t"], token=token, price=h["p"]) for h in (d or {}).get("history", [])]
    return pd.DataFrame(rows).drop_duplicates("ts") if rows else pd.DataFrame(columns=["ts", "token", "price"])

def kalshi_trades(ticker, settled):
    old = bool(settled) and "trades_created_ts" in cutoff() and ts(settled) < ts(cutoff()["trades_created_ts"])
    url, rows, cur = KALSHI + ("/historical/trades" if old else "/markets/trades"), [], None
    while True:
        d = get(url, {"ticker": ticker, "limit": 1000, **({"cursor": cur} if cur else {})})
        if not d: break
        rows += [dict(ts=t["created_time"], ticker=ticker, yes_price=float(t["yes_price_dollars"]),
                      size=float(t["count_fp"]), taker_side=t.get("taker_side"), trade_id=t["trade_id"]) for t in d["trades"]]
        cur = d.get("cursor")
        if not cur or not d["trades"]: break
    return pd.DataFrame(rows)

def pm_trades(condition):
    rows, cur = [], None
    while True:
        d = get(PMDATA + "/trades", {"condition_id": condition, "limit": 500, **({"cursor": cur} if cur else {})})
        if not d: break
        rows += [dict(ts=t["timestamp"], token=t["token_id"], outcome=t["outcome"], side=t["side"],
                      price=t["price"], size=t["size"], tx=t["transaction_hash"]) for t in d["data"]]
        pg = d.get("pagination", {})
        cur = pg.get("next_cursor")
        if not pg.get("has_more") or not cur: break
    return pd.DataFrame(rows)

def save(df, sub, name):
    p = DATA / sub; p.mkdir(exist_ok=True)
    df.to_parquet(p / f"{name}.parquet", index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team"); ap.add_argument("--exact", action="store_true")
    ap.add_argument("--all", action="store_true"); ap.add_argument("--trades", action="store_true")
    ap.add_argument("--redo", action="store_true", help="re-pull even if files exist")
    a = ap.parse_args()
    pairs = pd.read_csv(DATA / "pairs.csv", dtype={"pm_token_a": str, "pm_token_b": str})
    if not a.all:
        if not a.team: ap.error("give --team NAME or --all")
        t = a.team.lower()
        hit = (lambda s: s.str.lower() == t) if a.exact else (lambda s: s.str.lower().str.contains(t, regex=False))
        pairs = pairs[hit(pairs.team_a) | hit(pairs.team_b)]
    now = int(dt.datetime.now(dt.timezone.utc).timestamp())
    for i, r in enumerate(pairs.to_dict("records")):
        name, final = r["k_event"], r["k_status"] in ("finalized", "settled")
        if final and not a.redo and (DATA / "kalshi_candles" / f"{name}.parquet").exists() and (DATA / "pm_prices" / f"{name}.parquet").exists() \
           and (not a.trades or (DATA / "pm_trades" / f"{name}.parquet").exists()):
            continue
        start = min(ts(r["k_open"]), ts(r["pm_created"]) if isinstance(r["pm_created"], str) else now)
        end = min(ts(r["k_close"]), now)
        settled = r["k_settled"] if isinstance(r["k_settled"], str) else None
        kc = pd.concat([kalshi_candles(r[c], ts(r["k_open"]), end, settled) for c in ("k_ticker_a", "k_ticker_b")], ignore_index=True)
        pp = pd.concat([pm_prices(r[c], start, end) for c in ("pm_token_a", "pm_token_b")], ignore_index=True)
        save(kc, "kalshi_candles", name); save(pp, "pm_prices", name)
        msg = f"[{i+1}/{len(pairs)}] {r['date']} {r['team_a']} v {r['team_b']}: kalshi bars {len(kc)}, pm points {len(pp)}"
        if a.trades:
            kt = pd.concat([kalshi_trades(r[c], settled) for c in ("k_ticker_a", "k_ticker_b")], ignore_index=True)
            pt = pm_trades(r["pm_condition"])
            save(kt, "kalshi_trades", name); save(pt, "pm_trades", name)
            msg += f", kalshi trades {len(kt)}, pm trades {len(pt)}"
        print(msg, flush=True)

if __name__ == "__main__":
    main()
