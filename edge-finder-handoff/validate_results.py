"""Independent checks of CSV outputs, using the documented fee equations."""
import argparse, pathlib, json
import numpy as np, pandas as pd

def close(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-12)
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=pathlib.Path,default=pathlib.Path('results'));a=p.parse_args();r=a.results
 s=pd.read_csv(r/'game_audit.csv');e=pd.read_csv(r/'episodes_1c.csv');t=pd.read_csv(r/'trades.csv');f=pd.read_csv(r/'funnel.csv');l=pd.read_csv(r/'lead_lag_summary.csv');old=pd.read_csv(r/'clean_legacy_game_summary.csv');report={}
 assert s.k_event.is_unique and e.episode_id.is_unique and not t.duplicated(['model','episode_id']).any()
 assert set(t.k_event)<=set(s.loc[s.status.eq('ok'),'k_event'])
 assert len(e)==s.episodes.sum();assert f.episodes.tolist()==[len(e),int(e.ever_positive.sum()),int(e.persist_1m.sum()),int(e.persist_2m.sum()),int(e.persist_5m.sum())]
 assert (e.persist_5m<=e.persist_2m).all() and (e.persist_2m<=e.persist_1m).all() and (e.persist_1m<=e.ever_positive).all()
 for m,flag in [('A_optimistic','ever_positive'),('C_delayed','persist_1m'),('B_trade_backed','model_b_fill')]:
  assert set(t.loc[t.model.eq(m),'episode_id'])==set(e.loc[e[flag],'episode_id'])
 z=t.merge(e[['episode_id','start_ts','end_ts','first_positive_ts']],on='episode_id',validate='many_to_one')
 A=z.model.eq('A_optimistic');C=z.model.eq('C_delayed');B=z.model.eq('B_trade_backed')
 assert (z.loc[A,'entry_ts']==z.loc[A,'first_positive_ts']).all();assert (z.loc[C,'entry_ts']==z.loc[C,'first_positive_ts']+60).all()
 assert (z.loc[B,'entry_ts']>=z.loc[B,'first_positive_ts']).all();assert (z.loc[B,'entry_ts']>=z.loc[B,'signal_ts']).all();assert (z.loc[B,'entry_ts']<z.loc[B,'signal_ts']+60).all()
 assert (z.loc[B,'contracts']==np.floor(z.loc[B,'pm_observed_shares']+1e-9)).all()
 assert (z.signal_ts>=z.start_ts).all() and (z.signal_ts<=z.end_ts).all()
 assert (t.kalshi_side!=t.pm_side).all() and (t.contracts>0).all() and (t.contracts==np.floor(t.contracts)).all()
 assert t.kalshi_price.between(0,1).all() and t.pm_price.between(0,1).all()
 # Independent reconstruction of original fee formulas, including order-level cent rounding.
 n=t.contracts; k=t.kalshi_price;p=t.pm_price
 rate=t['pm_rate'] if 'pm_rate' in t else .05   # dated rate is stored per trade
 kfee=np.ceil(np.round(.07*n*k*(1-k)*100,9))/100; pfee=rate*n*p*(1-p)
 close(t.kalshi_fee,kfee);close(t.pm_fee,pfee);close(t.cost,n*(k+p)+kfee+pfee);close(t.payout,n);close(t.pnl,n-t.cost)
 close(t.kalshi_payout+t.pm_payout_assumed,t.payout)
 for name in ['model_summary','pnl_by_month','pnl_by_kalshi_volume']:
  tab=pd.read_csv(r/(name+'.csv'));a1=tab.groupby('model').total_pnl.sum().sort_index();b1=t.groupby('model').pnl.sum().sort_index();assert list(a1.index)==list(b1.index);close(a1,b1)
  assert tab.trades.sum()==len(t)
 assert (l[['kalshi_only','pm_only','both','neither']].sum(axis=1)==l.n).all()
 m=s[s.status.eq('ok')].merge(old[['k_event','episodes']],on='k_event',suffixes=('','_legacy'),validate='one_to_one')
 report.update(causal_games_scanned=int(s.status.eq('ok').sum()),comparable_legacy_games=len(m),matching_legacy_counts=int((m.legacy_3c_episodes==m.episodes_legacy).sum()),raw_3c_episodes=int(m.legacy_3c_episodes.sum()),legacy_3c_episodes=int(m.episodes_legacy.sum()),trade_rows=len(t),episode_rows=len(e),error_games=int(s.status.eq('ERROR').sum()),failed_trade_reads=int(s.trade_status.fillna('').str.startswith('ERROR').sum()),csv_checks='PASS')
 if (r/'legacy_peak_audit.csv').exists():
  c=pd.read_csv(r/'legacy_peak_audit.csv');report.update(legacy_peak_games=int(c.status.eq('ok').sum()),legacy_peak_mismatches=int(c.mismatches.sum()),legacy_peak_rows_checked=int(c.episode_count.sum()))
 (r/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
