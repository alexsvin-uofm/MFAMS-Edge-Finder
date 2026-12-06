"""Edge Finder: causal episode analysis, conditional paired-fill P&L, and lead/lag.
Run python backtest.py --data /path/to/data --out results --workers 4.
Original gaps.py and fees.py are intentionally preserved. No network or orders.
"""
import argparse, json, math, pathlib, types, traceback, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import gaps, fees
EPS=1e-9
THRESH=.01
Q=100
TOL=.005 # price-match tolerance in dollars, half a cent
HORIZONS=(1,2,5)
BUCKET_EDGES=[0,10000,100000,1000000,np.inf]
BUCKET_LABELS=['<10k','10k–<100k','100k–<1m','1m+']

def profit(k,p,n,rate=None):
    """rate=None -> flat Polymarket rate (legacy); pass fees.pm_rate_for(market_created) for the dated fee."""
    if not (0<=k<=1 and 0<=p<=1 and n>=1 and int(n)==n): raise ValueError('invalid order')
    kfee=fees.kalshi_fee(k,n); pfee=fees.polymarket_fee(p,n,rate=rate)
    cost=n*(k+p)+kfee+pfee
    return cost, n-cost, kfee, pfee

def runs(mask, direction, ts):
    """Half-open slices; no bridging false minutes, direction flips, or missing timestamps."""
    key=np.where(mask,direction,0)
    cut=np.r_[0,np.flatnonzero((key[1:]!=key[:-1]) | (np.diff(ts)!=60))+1,len(key)]
    return [(int(a),int(b)) for a,b in zip(cut[:-1],cut[1:]) if a<b and key[a]!=0]

def clean(data,legacy,out):
    p=pd.read_csv(data/'pairs.csv',dtype=str)
    assert p.k_event.is_unique,'duplicate Kalshi event IDs'
    good=p.k_result_a.isin(['yes','no']) & p.match_conf.eq('high')
    q=p[good].copy(); q.to_csv(out/'clean_pairs.csv',index=False)
    e=pd.read_csv(legacy/'episodes.csv'); s=pd.read_csv(legacy/'game_summary.csv')
    ec=e[e.k_event.isin(q.k_event)].copy(); sc=s[s.k_event.isin(q.k_event)].copy()
    ec.to_csv(out/'clean_legacy_episodes.csv',index=False);sc.to_csv(out/'clean_legacy_game_summary.csv',index=False)
    dup=q.pm_condition.duplicated(False)|q.pm_condition.isna()
    audit=[]
    dup_events=set(q.loc[dup,'k_event'])
    for r in q.itertuples(index=False):
        entry={'k_event':r.k_event,'pm_condition':r.pm_condition,'duplicate_pm_condition':r.k_event in dup_events}
        for folder in ('kalshi_candles','pm_prices','pm_trades','kalshi_trades'):
            f=data/folder/(r.k_event+'.parquet'); status='missing'
            if f.exists():
                try:
                    with f.open('rb') as h:
                        magic=h.read(4);h.seek(-4,2);end=h.read(4)
                    status='present' if magic==end==b'PAR1' else 'invalid_magic'
                except OSError:status='unreadable'
            entry[folder]=status
        audit.append(entry)
    a=pd.DataFrame(audit); a.to_csv(out/'file_audit.csv',index=False)
    # Exclude BOTH ambiguous duplicates, not an arbitrary first occurrence.
    use=q.merge(a,on=['k_event','pm_condition'],validate='one_to_one')
    use=use[~use.duplicate_pm_condition & use.kalshi_candles.eq('present') & use.pm_prices.eq('present')]
    summary=dict(original_games=len(p),clean_games=len(q),original_episodes=len(e),clean_legacy_episodes=len(ec),clean_legacy_scanned_games=len(sc),clean_legacy_games_with_gaps=ec.k_event.nunique(),duplicate_pm_rows=int(dup.sum()),missing_or_bad_price_file_games=int((~(a.kalshi_candles.eq('present')&a.pm_prices.eq('present'))).sum()),analysis_candidates=len(use))
    # Independent ESPN final-score agreement check (not proof of Polymarket settlement).
    if (data/'espn_games.csv').exists():
        es=pd.read_csv(data/'espn_games.csv'); z=q.merge(es[['k_event','final_a','final_b']],on='k_event',how='left',validate='one_to_one')
        aa=pd.to_numeric(z.final_a,errors='coerce'); bb=pd.to_numeric(z.final_b,errors='coerce'); valid=aa.notna()&bb.notna()&(aa!=bb)
        bad=valid & ((aa>bb)!=z.k_result_a.eq('yes')); summary.update(espn_score_comparable=int(valid.sum()),espn_kalshi_disagreements=int(bad.sum()))
        z.loc[bad,['k_event','team_a','team_b','k_result_a','final_a','final_b']].to_csv(out/'espn_disagreements.csv',index=False)
        # Flag, do not silently drop from requested clean sample; exclude disagreement from research candidates.
        use=use[~use.k_event.isin(z.loc[bad,'k_event'])];summary['analysis_candidates_after_score_check']=len(use)
    (out/'cleaning.json').write_text(json.dumps(summary,indent=2))
    return use,summary

def init(data,fallback=False):
    gaps.DATA=pathlib.Path(data)
    if fallback:
        from parquet_fallback import read_parquet
        pd.read_parquet=read_parquet

def analyze(row):
    r=types.SimpleNamespace(**row); ev=r.k_event
    prate=fees.pm_rate_for(row.get('pm_created'))   # dated Polymarket taker rate for this market
    try:
        df=gaps.build(r)
        if df is None or not len(df): return {'k_event':ev,'status':'no_overlap'},[],[],[]
        # Source build uses minute-end Kalshi quotes, trailing PM history (<=75s),
        # conservative within-minute quote extrema and up to 60-minute forward fills.
        # Keep the original window. Treat only observed valid rows as signals.
        d=df[(df.h>=-24)&(df.h<4)].reset_index(drop=True)
        if not len(d):return {'k_event':ev,'status':'no_window'},[],[],[]
        ts=d.ts.to_numpy(np.int64); direction=d.dir.to_numpy(); gp=d.gap.to_numpy(); net=d.net.to_numpy(); pm=d.pm.to_numpy(); bid=d.bid_lo.to_numpy(); ask=d.ask_hi.to_numpy(); mid=(d.bid.to_numpy()+d.ask.to_numpy())/2
        ok=d.ok.to_numpy() & np.isfinite(pm)&(pm>0)&(pm<1)&np.isfinite(gp)&(gp<=1)&(direction!=0)
        mask=ok&(gp>=THRESH-EPS)
        positive=mask&(net>EPS)
        ep=runs(mask,direction,ts)
        legacy=runs(ok&(gp>=.03-EPS),direction,ts)
        # Trade-backed: correct token + BUY print, actual price, observed at or after signal.
        # Trade event uses the most recent completed minute quote (not its future minute-end).
        trade_status='present'; pt=None
        f=gaps.DATA/'pm_trades'/f'{ev}.parquet'
        try:
            if not f.exists():raise FileNotFoundError(str(f))
            pt=pd.read_parquet(f)
            if len(pt):
                required={'ts','token','side','price','size'}
                if not required.issubset(pt.columns):raise ValueError('missing trade fields')
                pt=pt[pt.token.isin([r.pm_token_a,r.pm_token_b])&pt.side.astype(str).str.upper().eq('BUY')].copy()
                pt=pt[(pt.price>0)&(pt.price<1)&(pt['size']>0)&np.isfinite(pt['size'])&np.isfinite(pt.price)&np.isfinite(pt.ts)]
                pt=pt.sort_values('ts',kind='stable').reset_index(drop=True)
        except Exception as ex:trade_status=f'ERROR: {type(ex).__name__}: {ex}';pt=None
        tt=pt.ts.to_numpy() if pt is not None and len(pt) else np.array([])
        eps=[]; trades=[]; lead=[]
        vol=float(r.k_volume) if r.k_volume else np.nan
        def prices(i):return (float(ask[i]),float(1-pm[i])) if direction[i]>0 else (float(1-bid[i]),float(pm[i]))
        def add(model,eid,i,n,p_actual=None,trade_ts=None,observed_shares=None):
            k,p=prices(i); p=p if p_actual is None else float(p_actual)
            cost,pnl,kfee,pfee=profit(k,p,n,prate)
            if pnl<=EPS:return False
            kside='A' if direction[i]>0 else 'B';pside='B' if direction[i]>0 else 'A'
            # Conditional on consistent binary resolution; explicitly separate legs.
            ka_win=r.k_result_a=='yes'; kpay=n*int(ka_win==(kside=='A')); ppay=n-kpay
            trades.append(dict(model=model,episode_id=eid,k_event=ev,date=r.date,team_a=r.team_a,team_b=r.team_b,signal_ts=int(ts[i]),entry_ts=int(ts[i] if trade_ts is None else trade_ts),direction='pm_high' if direction[i]>0 else 'pm_low',phase=d.bucket.iloc[i],kalshi_side=kside,pm_side=pside,kalshi_price=k,pm_price=p,contracts=n,pm_observed_shares=observed_shares,kalshi_fee=kfee,pm_fee=pfee,pm_rate=prate,cost=cost,kalshi_payout=kpay,pm_payout_assumed=ppay,payout=n,pnl=pnl,roi=pnl/cost,k_volume=vol,k_result_a=r.k_result_a,settlement_assumption='consistent_binary_resolution'))
            return True
        for a,b in ep:
            eid=f'{ev}:{ts[a]}:{direction[a]}'
            inds=np.flatnonzero(positive[a:b]); i=a+int(inds[0]) if len(inds) else -1
            res=dict(episode_id=eid,k_event=ev,date=r.date,start_ts=int(ts[a]),end_ts=int(ts[b-1]),minutes=b-a,direction='pm_high' if direction[a]>0 else 'pm_low',phase=d.bucket.iloc[a],gross_open_c=100*gp[a],net_open_c=100*net[a],peak_gross_c=100*np.max(gp[a:b]),positive_at_open=bool(positive[a]),ever_positive=i>=0,first_positive_ts=int(ts[i]) if i>=0 else None)
            for h in HORIZONS:res[f'persist_{h}m']=bool(i>=0 and i+h<b and positive[i:i+h+1].all())
            res['model_b_fill']=False
            if i>=0:
                add('A_optimistic',eid,i,Q)
                if res['persist_1m']:add('C_delayed',eid,i+1,Q)
                # At most one paired order per episode. Use first qualifying print; size from its actual shares.
                # A historical print is not a guaranteed fill; no order-book depth is available.
                if len(tt):
                    j0=np.searchsorted(tt,ts[i],side='left'); j1=np.searchsorted(tt,ts[b-1]+60,side='left')
                    for j in range(j0,j1):
                        t=int(tt[j]); idx=int(np.searchsorted(ts,t,side='right')-1)
                        if idx<i or idx>=b or not positive[idx] or t-ts[idx]>=60:continue
                        target=r.pm_token_b if direction[idx]>0 else r.pm_token_a
                        pr=float(pt.price.iloc[j]); k,p=prices(idx)
                        if pt.token.iloc[j]!=target or abs(pr-p)>TOL+EPS:continue
                        size=float(pt['size'].iloc[j]); n=math.floor(size+EPS)
                        if n<1:continue
                        # Avoid assuming future aggregate episode volume was available at entry.
                        if add('B_trade_backed',eid,idx,n,pr,t,size):res['model_b_fill']=True;break
            eps.append(res)
        # Lead-lag: movement toward the other venue from each eligible gap minute.
        # Same-direction sign at t, midpoint for K, history for PM. No inferred causality.
        for h in HORIZONS:
            if len(ts)<=h:continue
            idx=np.flatnonzero(mask[:-h] & d.ok.to_numpy()[h:] & np.isfinite(mid[h:]) & np.isfinite(pm[h:]) & (ts[h:]-ts[:-h]==60*h))
            if not len(idx):continue
            sign=direction[idx]; km=sign*(mid[idx+h]-mid[idx]); pp=-sign*(pm[idx+h]-pm[idx]); kyes=km>EPS; pyes=pp>EPS
            lead.append(dict(k_event=ev,horizon_min=h,n=len(idx),kalshi_only=int((kyes&~pyes).sum()),pm_only=int((pyes&~kyes).sum()),both=int((kyes&pyes).sum()),neither=int((~kyes&~pyes).sum()),kalshi_toward_c_sum=float(km.sum()*100),pm_toward_c_sum=float(pp.sum()*100),abs_gap_narrowed=int((np.abs(pm[idx+h]-mid[idx+h])<np.abs(pm[idx]-mid[idx])-EPS).sum())))
        return dict(k_event=ev,status='ok',trade_status=trade_status,minutes=len(d),valid_minutes=int(ok.sum()),gap_minutes=int(mask.sum()),legacy_3c_episodes=len(legacy),episodes=len(eps)),eps,trades,lead
    except Exception as ex:return dict(k_event=ev,status='ERROR',error=f'{type(ex).__name__}: {ex}'),[],[],[]

def summaries(t):
    if t.empty:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    t=t.copy(); t['month']=pd.to_datetime(t.entry_ts,unit='s',utc=True).dt.tz_convert('America/New_York').dt.strftime('%Y-%m')
    t['volume_bucket']=pd.cut(t.k_volume,BUCKET_EDGES,labels=BUCKET_LABELS,right=False).astype(object).fillna('unknown')
    t['win']=t.pnl>EPS
    def ag(keys):
        x=t.groupby(keys,dropna=False,observed=True).agg(trades=('pnl','size'),games=('k_event','nunique'),contracts=('contracts','sum'),total_pnl=('pnl','sum'),mean_pnl=('pnl','mean'),win_rate=('win','mean'),total_cost=('cost','sum'),total_fees_k=('kalshi_fee','sum'),total_fees_pm=('pm_fee','sum')).reset_index(); x['roi']=x.total_pnl/x.total_cost; return x
    return ag(['model']),ag(['model','month']),ag(['model','volume_bucket'])

def write_results(out,status,episodes,trades,lead):
    s=pd.DataFrame(status);e=pd.DataFrame(episodes);t=pd.DataFrame(trades);l=pd.DataFrame(lead)
    for name,table in [('game_audit',s),('episodes_1c',e),('trades',t),('lead_lag_by_game',l)]:table.to_csv(out/(name+'.csv'),index=False)
    if not e.empty:
        n=len(e); stages=[('All gross gaps >= 1c',n),('Ever net positive',int(e.ever_positive.sum()))]+[(f'Continuously positive {h}m after first positive',int(e[f'persist_{h}m'].sum())) for h in HORIZONS]
        f=pd.DataFrame(stages,columns=['stage','episodes']);f['fraction_of_all']=f.episodes/n; assert f.episodes.is_monotonic_decreasing;f.to_csv(out/'funnel.csv',index=False)
        pd.DataFrame([{'positive_at_open':int(e.positive_at_open.sum()),'trade_backed_episodes':int(e.model_b_fill.sum()),'games_with_gaps':e.k_event.nunique()}]).to_csv(out/'funnel_additional.csv',index=False)
    if not t.empty:
        assert not t.duplicated(['model','episode_id']).any()
        assert (t.contracts>=1).all() and (t.pnl>0).all()
        assert np.allclose(t.pnl,t.payout-t.cost) and np.allclose(t.kalshi_payout+t.pm_payout_assumed,t.payout)
        a,b,c=summaries(t)
        for name,table in [('model_summary',a),('pnl_by_month',b),('pnl_by_kalshi_volume',c)]:table.to_csv(out/(name+'.csv'),index=False)
    if not l.empty:
        a=l.drop(columns='k_event').groupby('horizon_min').sum(numeric_only=True).reset_index()
        assert (a[['kalshi_only','pm_only','both','neither']].sum(axis=1)==a.n).all()
        for c in ['kalshi_only','pm_only','both','neither','abs_gap_narrowed']:a[c+'_pct']=a[c]/a.n
        a['mean_kalshi_toward_c']=a.kalshi_toward_c_sum/a.n;a['mean_pm_toward_c']=a.pm_toward_c_sum/a.n
        a.to_csv(out/'lead_lag_summary.csv',index=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--legacy',type=pathlib.Path,default=pathlib.Path(__file__).parent/'data/gaps');p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('results'));p.add_argument('--workers',type=int,default=4);p.add_argument('--fallback',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--clean-only',action='store_true');p.add_argument('--start',type=int,default=0);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    use,sm=clean(a.data,a.legacy,a.out); print(json.dumps(sm),flush=True)
    if a.clean_only:return
    if not a.fallback:
        import pyarrow # fail explicitly before expensive scan
    rows=use.fillna('').to_dict('records')[a.start:];rows=rows[:a.limit] if a.limit is not None else rows
    status=[];episodes=[];trades=[];lead=[]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.data,a.fallback)) as pool:
        for i,(s,e,t,l) in enumerate(pool.map(analyze,rows,chunksize=8),1):
            status.append(s);episodes.extend(e);trades.extend(t);lead.extend(l)
            if i%250==0:print(f'{i}/{len(rows)} games processed; {len(episodes)} episodes',flush=True)
    write_results(a.out,status,episodes,trades,lead)
    print(pd.Series([x['status'] for x in status]).value_counts().to_string(),flush=True)
    if (a.out/'model_summary.csv').exists():print(pd.read_csv(a.out/'model_summary.csv').to_string(index=False),flush=True)
if __name__=='__main__':main()
