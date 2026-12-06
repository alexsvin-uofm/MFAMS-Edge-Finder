"""Audit Model B fills against actual trade records, including transaction hashes."""
import argparse, pathlib, types
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest as bt, gaps

def check(arg):
 r,rows=arg;r=types.SimpleNamespace(**r);d=gaps.build(r).set_index('ts');pt=pd.read_parquet(gaps.DATA/'pm_trades'/f'{r.k_event}.parquet');result=[]
 for x in rows:
  v=d.loc[x['signal_ts']];target=r.pm_token_b if x['pm_side']=='B' else r.pm_token_a
  k=float(v.ask_hi) if x['kalshi_side']=='A' else 1-float(v.bid_lo)
  p=1-float(v.pm) if x['pm_side']=='B' else float(v.pm)
  assert abs(k-x['kalshi_price'])<1e-9 and abs(p-x['pm_price'])<=bt.TOL+bt.EPS
  assert v.ok and v.gap>=bt.THRESH-bt.EPS and v.net>bt.EPS
  hits=pt[(pt.ts==x['entry_ts'])&(pt.token==target)&pt.side.astype(str).str.upper().eq('BUY')&np.isclose(pt.price,x['pm_price'],atol=1e-10,rtol=0)&np.isclose(pt['size'],x['pm_observed_shares'],atol=1e-8,rtol=0)]
  assert len(hits)>0,(r.k_event,x['episode_id'])
  txs=';'.join(sorted(set(hits.tx.astype(str)))) if 'tx' in hits else ''
  result.append(dict(episode_id=x['episode_id'],k_event=r.k_event,quote_ts=x['signal_ts'],print_ts=x['entry_ts'],pm_token=target,pm_side='BUY',pm_price=x['pm_price'],pm_history_proxy=p,price_difference=x['pm_price']-p,pm_print_shares=x['pm_observed_shares'],modeled_contracts=x['contracts'],kalshi_price=k,matching_print_rows=len(hits),matching_transaction_hashes=txs))
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--results',type=pathlib.Path,default=pathlib.Path('results'));p.add_argument('--workers',type=int,default=4);p.add_argument('--fallback',action='store_true');a=p.parse_args()
 t=pd.read_csv(a.results/'trades.csv');b=t[t.model.eq('B_trade_backed')];pairs=pd.read_csv(a.results/'clean_pairs.csv',dtype=str).set_index('k_event',drop=False);args=[(pairs.loc[ev].fillna('').to_dict(),x.to_dict('records')) for ev,x in b.groupby('k_event')];out=[]
 with ProcessPoolExecutor(max_workers=a.workers,initializer=bt.init,initargs=(a.data,a.fallback)) as pool:
  for rows in pool.map(check,args,chunksize=8):out.extend(rows)
 d=pd.DataFrame(out);assert len(d)==len(b) and d.episode_id.is_unique;d.to_csv(a.results/'trade_backed_evidence.csv',index=False);print(f'PASS: {len(d)} trades matched source BUY prints in {d.k_event.nunique()} games')
if __name__=='__main__':main()
