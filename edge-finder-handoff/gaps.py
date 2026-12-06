"""cross-venue gap scan: where does polymarket's price sit outside kalshi's bid/ask?

    py gaps.py                 scan every finished game in pairs.csv  (few minutes)
    py gaps.py --min-gap 0.05  change the episode threshold (default 0.03 = 3 cents)

outputs (data/gaps/):
    game_summary.csv   one row per game: valid minutes + gap minutes per time bucket, at 1/2/3/5/10c
    episodes.csv       one row per gap episode (run of consecutive gap minutes, same direction)

how a gap is measured, per 1-minute bar, team A's side of the market:
    kalshi   best bid/ask for team A using BOTH team markets (bid = max(bid_A, 1-ask_B), ask = min(ask_A, 1-bid_B)).
             we use the LOWEST bid and HIGHEST ask seen inside the bar, so a gap has to clear the whole
             range kalshi quoted that minute (protects against the two feeds being up to a minute out of sync).
    polymkt  the single price from prices-history (a midpoint, NOT a tradable quote), sampled inside that minute.
    gap      pm above kalshi's ask  -> "pm_high" (buy kalshi, sell polymarket)
             pm below kalshi's bid  -> "pm_low"  (buy polymarket, sell kalshi)
    minutes where kalshi is one-sided, or already at <=3c / >=97c (game decided), are skipped.
    pm active:      polymarket had a trade in the previous 10 minutes (so its price isn't just a stale/empty book).
    pm trade check: a polymarket trade that actually PRINTED >= min-gap through kalshi's quote in the same minute.
after fees:     net = gap - kalshi taker fee - polymarket taker fee (see fees.py; per contract on a 100-contract order).
                netNc_* columns in game_summary = active gap minutes whose net is above N cents.
times are utc unix seconds; *_et columns are eastern.
"""
import argparse, pathlib, tempfile, types
import numpy as np, pandas as pd
import fees
from multiprocessing import Pool

DATA = pathlib.Path(__file__).parent / "data"
THRS = [0.01, 0.02, 0.03, 0.05, 0.10]
BUCKETS = ["early", "day", "pre", "live"]   # >24h before tip | 24-6h | last 6h | scheduled tip to +4h (later = postponed/mis-dated, skipped)
ACTIVE_SECS = 600   # polymarket counts as "active" in a minute if it had a trade in the previous 10 min
EPS = 1e-9

def build(r):
    """1-min frame for one game: kalshi best quote for team A, polymarket price, gap. None if no overlap."""
    ev = r.k_event
    prate = fees.pm_rate_for(getattr(r, "pm_created", None))   # dated Polymarket fee for this market
    kc = pd.read_parquet(DATA / "kalshi_candles" / f"{ev}.parquet")
    pm = pd.read_parquet(DATA / "pm_prices" / f"{ev}.parquet")
    gs = pd.Timestamp(r.game_start).timestamp(); kcl = pd.Timestamp(r.k_close).timestamp()
    ka = kc[kc.ticker == r.k_ticker_a].drop_duplicates("ts").set_index("ts").sort_index()
    kb = kc[kc.ticker == r.k_ticker_b].drop_duplicates("ts").set_index("ts").sort_index()
    pa = pm[pm.token == r.pm_token_a].sort_values("ts")
    if not len(ka) or not len(kb) or not len(pa): return None
    t0 = int(max(min(ka.index.min(), kb.index.min()), pa.ts.min()) // 60 * 60 + 60)
    t1 = int(min(kcl, max(ka.index.max(), kb.index.max())) // 60 * 60)
    if t1 <= t0: return None
    g = np.arange(t0, t1 + 60, 60)
    def rs(k):   # missing minutes: carry the last close forward (max 60 min)
        full = k[["yes_bid", "yes_ask", "yes_bid_low", "yes_ask_high"]].reindex(g)
        miss = full.yes_bid.isna().values
        cl = k[["yes_bid", "yes_ask"]].reindex(g, method="ffill", limit=60)
        for c, s in [("yes_bid", "yes_bid"), ("yes_ask", "yes_ask"), ("yes_bid_low", "yes_bid"), ("yes_ask_high", "yes_ask")]:
            v = full[c].values.copy(); v[miss] = cl[s].values[miss]; full[c] = v
        return full
    A, B = rs(ka), rs(kb)
    df = pd.DataFrame({"ts": g})
    df["bid"] = np.fmax(A.yes_bid.values, 1 - B.yes_ask.values)
    df["ask"] = np.fmin(A.yes_ask.values, 1 - B.yes_bid.values)
    df["bid_lo"] = np.fmax(A.yes_bid_low.values, 1 - B.yes_ask_high.values)
    df["ask_hi"] = np.fmin(A.yes_ask_high.values, 1 - B.yes_bid_low.values)
    m = pd.merge_asof(df[["ts"]], pa[["ts", "price"]].rename(columns={"ts": "pts"}), left_on="ts", right_on="pts", tolerance=75)
    df["pm"] = m.price.values
    mid = (df.bid + df.ask) / 2
    df["ok"] = (df.bid > 0) & (df.ask < 1) & (df.ask >= df.bid) & (df.bid_lo > 0) & (df.ask_hi < 1) & df.pm.notna() & (mid > 0.03) & (mid < 0.97)
    hi = df.pm - df.ask_hi; lo = df.bid_lo - df.pm
    df["gap"] = np.where(df.ok, np.maximum(hi, lo), np.nan)
    df["dir"] = np.where(hi > 0, 1, np.where(lo > 0, -1, 0))
    # after fees: taker on both legs. kalshi leg trades at the ask if pm is higher (buy kalshi), the bid if pm is lower (sell kalshi)
    kpx = np.where(hi > 0, df.ask_hi, df.bid_lo)
    df["fee"] = np.where(df.ok, fees.kalshi_fee_per(np.nan_to_num(kpx, nan=0.5)) + fees.polymarket_fee_per(np.nan_to_num(df.pm.values, nan=0.5), rate=prate), np.nan)
    df["net"] = df.gap - df.fee
    df["h"] = (df.ts - gs) / 3600
    df["bucket"] = np.select([df.h < -24, df.h < -6, df.h < 0, df.h < 4], ["early", "day", "pre", "live"], "late")
    return df

def trades_on(df, r):
    """polymarket trades as team-A prices, with the kalshi quote of the minute they printed in."""
    try: pt = pd.read_parquet(DATA / "pm_trades" / f"{r.k_event}.parquet")
    except Exception: return None
    if not len(pt): return None
    pt = pt[pt.token.isin([r.pm_token_a, r.pm_token_b])].copy()
    tts = np.sort(pt.ts.values); j = np.searchsorted(tts, df.ts.values, side="right") - 1
    df["active"] = (j >= 0) & ((df.ts.values - tts[np.clip(j, 0, None)]) <= ACTIVE_SECS)
    pt["pa"] = np.where(pt.token == r.pm_token_a, pt.price, 1 - pt.price)
    pt["T"] = (np.ceil(pt.ts / 60) * 60).astype("int64")
    pt = pt.merge(df[["ts", "bid_lo", "ask_hi", "ok", "bucket"]], left_on="T", right_on="ts", how="inner", suffixes=("", "_g"))
    pt = pt[pt.ok]
    pt["tgap"] = np.maximum(pt.pa - pt.ask_hi, pt.bid_lo - pt.pa)
    kpx = np.where(pt.pa > pt.ask_hi, pt.ask_hi, pt.bid_lo)
    pt["tnet"] = pt.tgap - fees.kalshi_fee_per(kpx) - fees.polymarket_fee_per(pt.pa.values, rate=fees.pm_rate_for(getattr(r, "pm_created", None)))
    return pt

def scan(args):
    r, min_gap = args
    try:
        df = build(r)
        if df is None: return None
        df["active"] = False
        pt = trades_on(df, r)
        ok = df[df.ok]
        s = dict(k_event=r.k_event, date=r.date, team_a=r.team_a, team_b=r.team_b, match_conf=r.match_conf,
                 k_volume=float(r.k_volume or 0), pm_volume=float(r.pm_volume or 0), game_start=r.game_start)
        for b in BUCKETS:
            x = ok[ok.bucket == b]
            s[f"min_{b}"] = len(x); s[f"minact_{b}"] = int(x.active.sum())
            for t in THRS:
                s[f"gap{int(round(t*100))}c_{b}"] = int((x.gap >= t - EPS).sum())
                s[f"act{int(round(t*100))}c_{b}"] = int(((x.gap >= t - EPS) & x.active).sum())
            g = x[(x.gap >= min_gap - EPS) & x.active]     # gap minutes -> how many still pay after both taker fees
            for n in (0, 1, 2): s[f"net{n}c_{b}"] = int((g.net > n / 100 + EPS).sum())
        df["tr_n"] = 0; df["tr_sh"] = 0.0
        for b in BUCKETS:
            s[f"pmtr_{b}"] = 0; s[f"pmtr_gap_{b}"] = 0; s[f"pmtr_gap_sh_{b}"] = 0.0; s[f"pmtr_net_{b}"] = 0; s[f"pmtr_net_sh_{b}"] = 0.0; s[f"pmtr_net_usd_{b}"] = 0.0
        if pt is not None and len(pt):
            c = pt[pt.tgap >= min_gap - EPS]
            for b in BUCKETS:
                s[f"pmtr_{b}"] = int((pt.bucket == b).sum())
                cb = c[c.bucket == b]; s[f"pmtr_gap_{b}"] = len(cb); s[f"pmtr_gap_sh_{b}"] = float(cb["size"].sum())
                cn = cb[cb.tnet > EPS]; s[f"pmtr_net_{b}"] = len(cn); s[f"pmtr_net_sh_{b}"] = float(cn["size"].sum()); s[f"pmtr_net_usd_{b}"] = float((cn["size"] * cn.tnet).sum())
            if len(c):
                agg = c.groupby("T").agg(n=("size", "size"), sh=("size", "sum"))
                df = df.set_index("ts"); df.loc[agg.index, "tr_n"] = agg.n.values; df.loc[agg.index, "tr_sh"] = agg.sh.values; df = df.reset_index()
        # episodes: consecutive gap minutes, same direction. only from 24h before tip onward.
        d = df[(df.h >= -24) & (df.h < 4)].copy()
        d["on"] = (d.gap >= min_gap - EPS) & d.ok
        key = np.where(d.on, d.dir, 0)
        grp = (pd.Series(key).ne(pd.Series(key).shift()) | (pd.Series(d.ts.values).diff() != 60)).cumsum().values
        d["grp"] = grp
        eps = []
        for _, e in d[d.on].groupby("grp"):
            k = e.gap.values.argmax(); pk = e.iloc[k]
            eps.append(dict(k_event=r.k_event, date=r.date, team_a=r.team_a, team_b=r.team_b,
                            start_ts=int(e.ts.iloc[0]) - 60, end_ts=int(e.ts.iloc[-1]), minutes=len(e), pm_active_minutes=int(e.active.sum()),
                            direction="pm_high" if pk.dir > 0 else "pm_low", phase=e.bucket.iloc[0],
                            hrs_from_tip=round(float(e.h.iloc[0]), 2),
                            max_gap_c=round(float(pk.gap) * 100, 1), mean_gap_c=round(float(e.gap.mean()) * 100, 1),
                            fees_at_peak_c=round(float(pk.fee) * 100, 2), net_at_peak_c=round(float(pk.net) * 100, 2), minutes_net_positive=int((e.net > EPS).sum()),
                            peak_ts=int(pk.ts), pm_at_peak=round(float(pk.pm), 4), k_bid_at_peak=float(pk.bid), k_ask_at_peak=float(pk.ask),
                            pm_trades_at_gap=int(e.tr_n.sum()), pm_shares_at_gap=round(float(e.tr_sh.sum()), 1)))
        s["episodes"] = len(eps)
        return s, eps
    except Exception as ex:
        return ("ERR", r.k_event, repr(ex))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-gap", type=float, default=0.03)
    ap.add_argument("--chunk", default=None, help="i/n: only do slice i of n (for running in pieces)")
    ap.add_argument("--parts", default=None, help="folder for partial results when using --chunk")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    parts = pathlib.Path(a.parts or tempfile.gettempdir()) / "gaps_parts"; parts.mkdir(parents=True, exist_ok=True)
    out = DATA / "gaps"; out.mkdir(exist_ok=True)
    if not a.combine:
        p = pd.read_csv(DATA / "pairs.csv", dtype=str)
        p = p[(p.k_status == "finalized")].reset_index(drop=True)
        have = {f.stem for f in (DATA / "kalshi_candles").glob("*.parquet")}
        p = p[p.k_event.isin(have)]
        i, n = (map(int, a.chunk.split("/")) if a.chunk else (0, 1))
        p = p.iloc[i::n]
        rows = [(types.SimpleNamespace(**d), a.min_gap) for d in p.fillna('').to_dict('records')]
        with Pool() as pool: res = pool.map(scan, rows, chunksize=20)
        errs = [x for x in res if x and x[0] == "ERR"]
        good = [x for x in res if x and x[0] != "ERR"]
        print(f"chunk {i}/{n}: {len(rows)} games, {len(good)} scanned, {len(errs)} errors, {sum(1 for x in res if x is None)} no overlap"); print(errs[:5])
        pd.DataFrame([g[0] for g in good]).to_parquet(parts / f"sum_{i}_{n}.parquet")
        pd.DataFrame([e for g in good for e in g[1]]).to_parquet(parts / f"eps_{i}_{n}.parquet")
        if a.chunk: return
    S = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("sum_*.parquet"))]).sort_values(["date", "k_event"])
    E = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("eps_*.parquet"))]).sort_values(["start_ts", "k_event"])
    et = lambda s: pd.to_datetime(s, unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d %H:%M")
    E.insert(4, "start_et", et(E.start_ts)); E.insert(5, "end_et", et(E.end_ts))
    S.to_csv(out / "game_summary.csv", index=False); E.to_csv(out / "episodes.csv", index=False)
    print(f"{len(S)} games, {len(E)} episodes -> {out}")

if __name__ == "__main__":
    main()