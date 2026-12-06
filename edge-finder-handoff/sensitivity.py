"""Post-trade stress tests (no re-selection) and equal-game-weight lead/lag."""
import argparse, pathlib
import pandas as pd, numpy as np
import backtest as bt

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=pathlib.Path,default=pathlib.Path('results'));a=p.parse_args();r=a.results
 t=pd.read_csv(r/'trades.csv');b=t[t.model.eq('B_trade_backed')].copy()
 stress=[]
 for c in [0,.25,.5,.75,1,2]:
  # Flat extra cost per paired contract; original fees held fixed. Not a new fill model.
  cost=b.cost+b.contracts*c/100; pnl=b.payout-cost
  stress.append(dict(extra_cost_per_pair_cents=c,trades=len(b),contracts=b.contracts.sum(),total_cost=cost.sum(),total_pnl=pnl.sum(),roi=pnl.sum()/cost.sum(),win_rate=(pnl>bt.EPS).mean()))
 pd.DataFrame(stress).to_csv(r/'trade_backed_cost_stress.csv',index=False)
 caps=[]
 for cap in [10,25,50,100,250,1000,None]:
  q=b.contracts.to_numpy() if cap is None else np.minimum(b.contracts.to_numpy(),cap)
  rates=b.pm_rate.to_numpy() if 'pm_rate' in b else [None]*len(b)
  vals=np.array([bt.profit(k,p,int(n),r) for k,p,n,r in zip(b.kalshi_price,b.pm_price,q,rates)])
  caps.append(dict(cap='none' if cap is None else cap,trades=len(b),contracts=int(q.sum()),total_cost=vals[:,0].sum(),total_pnl=vals[:,1].sum(),roi=vals[:,1].sum()/vals[:,0].sum(),win_rate=(vals[:,1]>bt.EPS).mean()))
 pd.DataFrame(caps).to_csv(r/'trade_backed_size_stress.csv',index=False)
 l=pd.read_csv(r/'lead_lag_by_game.csv');results=[]
 for h,x in l.groupby('horizon_min'):
  results.append(dict(horizon_min=h,games=len(x),mean_game_pm_only_pct=(x.pm_only/x.n).mean(),mean_game_kalshi_only_pct=(x.kalshi_only/x.n).mean(),mean_game_both_pct=(x.both/x.n).mean(),mean_game_neither_pct=(x.neither/x.n).mean(),games_pm_only_more=int((x.pm_only>x.kalshi_only).sum()),games_kalshi_only_more=int((x.kalshi_only>x.pm_only).sum()),games_tied=int((x.kalshi_only==x.pm_only).sum())))
 pd.DataFrame(results).to_csv(r/'lead_lag_equal_game_weight.csv',index=False)
if __name__=='__main__':main()
