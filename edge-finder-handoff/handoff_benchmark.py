"""Reconstruct Sofi's original 3c peak/episode-volume A/B benchmark.
This is retrospective and NOT a causal fill simulation. See ANALYSIS.md.
"""
import argparse, pathlib, types
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import gaps, fees, backtest as bt

def reconstruct(arg):
    row, episodes=arg;r=types.SimpleNamespace(**row);out=[];checks=[]
    try:
        df=gaps.build(r)
        if df is None:return out,{'k_event':r.k_event,'status':'no_overlap'}
        df=df.set_index('ts')
        for e in episodes:
            t=e['peak_ts']; direction=e['direction']; n=int(np.floor(e['pm_shares_at_gap']+bt.EPS))
            if t not in df.index:checks.append('missing_peak');continue
            d=df.loc[t]
            if not d.ok:checks.append('invalid_peak');continue
            k,p=(float(d.ask_hi),1-float(d.pm)) if direction=='pm_high' else (1-float(d.bid_lo),float(d.pm))
            gross=1-k-p
            if int(d.dir)!=(1 if direction=='pm_high' else -1) or abs(gross*100-e['max_gap_c'])>.051:
                checks.append('peak_mismatch');continue
            if not (0<=k<=1 and 0<=p<=1):checks.append('bad_prices');continue
            for model,size in [('legacy_A_peak',100),('legacy_B_episode_volume',n if e['pm_trades_at_gap']>0 else 0)]:
                if size<1:continue
                cost,pnl,kfee,pfee=bt.profit(k,p,size)
                if pnl<=bt.EPS:continue
                ka_win=r.k_result_a=='yes'; kside='A' if direction=='pm_high' else 'B';ksize=size*int(ka_win==(kside=='A'))
                out.append(dict(model=model,episode_id=f"{r.k_event}:{e['start_ts']}:{direction}",k_event=r.k_event,date=r.date,entry_ts=t,contracts=size,kalshi_price=k,pm_price=p,kalshi_fee=kfee,pm_fee=pfee,cost=cost,payout=size,pnl=pnl,k_volume=float(r.k_volume or 0),kalshi_payout=ksize,pm_payout_assumed=size-ksize,pm_trades_at_gap=e['pm_trades_at_gap'],pm_shares_at_gap=e['pm_shares_at_gap'],caveat='retrospective peak and episode volume; not causal'))
        return out,{'k_event':r.k_event,'status':'ok','episode_count':len(episodes),'mismatches':len(checks),'reasons':';'.join(checks)}
    except Exception as ex:return out,{'k_event':r.k_event,'status':'ERROR','error':repr(ex)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--results',type=pathlib.Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--fallback',action='store_true');a=p.parse_args()
    # Use same extra exclusions as causal analysis; original filtered counts are still separately saved.
    pairs=pd.read_csv(a.results/'clean_pairs.csv',dtype=str);g=pd.read_csv(a.results/'game_audit.csv');pairs=pairs[pairs.k_event.isin(g.loc[g.status.eq('ok'),'k_event'])]
    episodes=pd.read_csv(a.results/'clean_legacy_episodes.csv');groups={ev:x.to_dict('records') for ev,x in episodes.groupby('k_event')};rows=[(r,groups[r['k_event']]) for r in pairs.fillna('').to_dict('records') if r['k_event'] in groups]
    ts=[];checks=[]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=bt.init,initargs=(a.data,a.fallback)) as pool:
        for i,(tr,ch) in enumerate(pool.map(reconstruct,rows,chunksize=8),1):
            ts.extend(tr);checks.append(ch)
            if i%500==0:print(i,len(rows),flush=True)
    t=pd.DataFrame(ts);c=pd.DataFrame(checks);t.to_csv(a.results/'legacy_peak_trades.csv',index=False);c.to_csv(a.results/'legacy_peak_audit.csv',index=False)
    if not t.empty:
        s,m,v=bt.summaries(t);s.to_csv(a.results/'legacy_peak_summary.csv',index=False);m.to_csv(a.results/'legacy_peak_month.csv',index=False);v.to_csv(a.results/'legacy_peak_volume.csv',index=False);print(s.to_string(index=False))
    print(c.status.value_counts().to_string());print('mismatches:',c.mismatches.sum())
if __name__=='__main__':main()
