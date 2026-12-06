"""build the matched-pair table: one row per game that exists on BOTH kalshi and polymarket.

    py match.py                     # all men's college bball, last season + this season (~2 min)
    py match.py --since 2026-11-01  # this season only

writes data/pairs.csv (matched) and data/unmatched_kalshi.csv (for eyeballing misses).
moneyline (game winner) only for now. team_a / team_b order follows kalshi.
"""
import argparse, json, re, datetime as dt
import pandas as pd
from common import *

MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}

def norm(name):
    s = re.sub(r"[^a-z0-9 ()&]", "", name.lower().replace("-", " ")).split()
    out = []
    for i, w in enumerate(s):
        if w == "st": w = "saint" if i == 0 else "state"
        out.append(w)
    return " ".join(out)

def k_date(event_ticker):
    m = re.match(r"(\d\d)([A-Z]{3})(\d\d)", event_ticker.split("-")[1])
    return dt.date(2000 + int(m[1]), MON[m[2]], int(m[3])) if m else None

def _k_row(ev, a, b, title=None):
    return dict(
        date=k_date(ev), k_event=ev, k_title=title or f"{a['yes_sub_title']} vs {b['yes_sub_title']}",
        team_a=a["yes_sub_title"], team_b=b["yes_sub_title"],
        k_ticker_a=a["ticker"], k_ticker_b=b["ticker"],
        k_open=a["open_time"], k_close=a["close_time"], k_status=a["status"],
        k_result_a=a.get("result"), k_settled=a.get("settlement_ts"),
        k_volume=float(a.get("volume_fp") or 0) + float(b.get("volume_fp") or 0),
        k_rules=a.get("rules_primary"))

def kalshi_games(since):
    """current-season games come from /events. games that settled before kalshi's archive
    cutoff (see /historical/cutoff) only exist under /historical/markets, so pull both."""
    rows, cur = [], None
    while True:   # live tier
        p = {"series_ticker": K_SERIES, "limit": 200, "with_nested_markets": "true"}
        if cur: p["cursor"] = cur
        d = get(KALSHI + "/events", p)
        if not d: break
        for e in d["events"]:
            day, ms = k_date(e["event_ticker"]), e.get("markets") or []
            if day and day >= since and len(ms) == 2:
                rows.append(_k_row(e["event_ticker"], ms[0], ms[1], e["title"]))
        cur = d.get("cursor")
        if not cur: break
    cut = (get(KALSHI + "/historical/cutoff") or {}).get("market_settled_ts")
    if cut and since < dt.date.fromisoformat(cut[:10]):   # archive tier
        by_ev, cur = {}, None
        while True:
            p = {"series_ticker": K_SERIES, "limit": 1000}
            if cur: p["cursor"] = cur
            d = get(KALSHI + "/historical/markets", p)
            if not d or not d["markets"]: break
            for m in d["markets"]:
                by_ev.setdefault(m["event_ticker"], []).append(m)
            cur = d.get("cursor")
            days = [k_date(m["event_ticker"]) for m in d["markets"]]
            if not cur or all(x and x < since for x in days): break   # newest-first
        for ev, ms in by_ev.items():
            day = k_date(ev)
            if day and day >= since and len(ms) == 2:
                rows.append(_k_row(ev, ms[0], ms[1]))
    return pd.DataFrame(rows).drop_duplicates("k_event")

def pm_games(since):
    """gamma caps offset paging at ~2100 rows, so walk the season one week at a time."""
    rows, lo, today = [], since, dt.date.today() + dt.timedelta(days=30)
    while lo < today:
        hi, off = lo + dt.timedelta(days=7), 0
        while True:
            d = get(GAMMA + "/events", {"series_id": PM_SERIES, "limit": 100, "offset": off,
                                        "end_date_min": lo.isoformat() + "T00:00:00Z",
                                        "end_date_max": hi.isoformat() + "T00:00:00Z"})
            if not d: break
            for e in d:
                ml = [m for m in e.get("markets", []) if m.get("sportsMarketType") == "moneyline"]
                if not ml: continue
                m = ml[0]
                try:
                    outs, toks = json.loads(m["outcomes"]), json.loads(m["clobTokenIds"])
                    day = dt.date.fromisoformat(e["slug"][-10:])
                except (ValueError, KeyError, TypeError): continue
                rows.append(dict(pm_date=day, pm_slug=e["slug"], pm_condition=m["conditionId"],
                                 pm_out0=outs[0], pm_out1=outs[1], pm_tok0=toks[0], pm_tok1=toks[1],
                                 pm_game_start=m.get("gameStartTime"), pm_closed=m.get("closed"),
                                 pm_prices=m.get("outcomePrices"), pm_volume=float(m.get("volume") or 0),
                                 pm_created=m.get("startDate"), pm_rules=m.get("description")))
            off += 100
            if len(d) < 100: break
        lo = hi
    return pd.DataFrame(rows).drop_duplicates("pm_slug")

# kalshi name -> how polymarket spells it (both normalized). add to this as you find misses
# in data/unmatched_kalshi.csv
ALIASES = {
    "uconn": "connecticut", "miami (fl)": "miami hurricanes", "university at albany": "albany",
    "queens university": "queens (nc)", "fdu": "fairleigh dickinson", "umass": "massachusetts minutemen",
    "nc state": "north carolina state", "uc san diego": "california san diego",
    "tennessee martin": "ut martin", "southern university": "southern jaguars",
    "cal state bakersfield": "bakersfield", "detroit mercy": "detroit", "louisiana": "louisiana lafayette",
}

def is_team(k_name, pm_name):
    k, p = norm(k_name), norm(pm_name)
    k = ALIASES.get(k, k)
    return p == k or p.startswith(k + " ")

def match(kg, pg):
    by_date = {d: g for d, g in pg.groupby("pm_date")}
    out, miss = [], []
    for r in kg.to_dict("records"):
        cands = []
        for off in (0, 1, -1):   # late tipoffs can land on the next UTC day
            g = by_date.get(r["date"] + dt.timedelta(days=off))
            if g is None: continue
            for p in g.to_dict("records"):
                for ia, ib in ((0, 1), (1, 0)):
                    if is_team(r["team_a"], p[f"pm_out{ia}"]) and is_team(r["team_b"], p[f"pm_out{ib}"]):
                        extra = len(norm(p["pm_out0"])) + len(norm(p["pm_out1"])) - len(norm(r["team_a"])) - len(norm(r["team_b"]))
                        cands.append((abs(off), extra, ia, ib, p))
        if not cands: miss.append(r); continue
        cands.sort(key=lambda c: c[:2])
        off, extra, ia, ib, p = cands[0]
        conf = "high" if len(cands) == 1 and off == 0 else ("date_shift" if len(cands) == 1 else "ambiguous")
        out.append({**r, "pm_slug": p["pm_slug"], "pm_condition": p["pm_condition"],
                    "pm_team_a": p[f"pm_out{ia}"], "pm_team_b": p[f"pm_out{ib}"],
                    "pm_token_a": p[f"pm_tok{ia}"], "pm_token_b": p[f"pm_tok{ib}"],
                    "game_start": p["pm_game_start"], "pm_closed": p["pm_closed"],
                    "pm_created": p["pm_created"], "pm_volume": p["pm_volume"],
                    "pm_rules": p["pm_rules"], "match_conf": conf})
    return pd.DataFrame(out), pd.DataFrame(miss)

def build(since, name="pairs.csv"):
    kg, pg = kalshi_games(since), pm_games(since)
    pairs, miss = match(kg, pg)
    if len(pairs): pairs = pairs.sort_values("game_start")
    pairs.to_csv(DATA / name, index=False)
    if name == "pairs.csv": miss.to_csv(DATA / "unmatched_kalshi.csv", index=False)
    return kg, pg, pairs, miss

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2025-11-01", help="first game date to include (default: start of last season)")
    a = ap.parse_args()
    kg, pg, pairs, miss = build(dt.date.fromisoformat(a.since))
    print(f"kalshi games: {len(kg)} | polymarket games: {len(pg)} | matched: {len(pairs)} | kalshi unmatched: {len(miss)}")
    print(pairs.match_conf.value_counts().to_string())
