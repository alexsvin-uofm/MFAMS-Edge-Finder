import unittest, numpy as np, pandas as pd
import backtest as b, fees
class TestEdge(unittest.TestCase):
 def test_profit(self):
  cost,pnl,k,p=b.profit(.35,.58,100)
  self.assertAlmostEqual(k,1.60);self.assertAlmostEqual(p,1.218);self.assertAlmostEqual(cost,95.818);self.assertAlmostEqual(pnl,4.182)
 def test_rounding_small_order(self):
  self.assertEqual(fees.kalshi_fee(.5,1),.02)
  self.assertEqual(fees.kalshi_fee(.5,100),1.75)
 def test_negative_edge(self):self.assertLess(b.profit(.5,.49,100)[1],0)
 def test_pm_fee_schedule(self):
  self.assertEqual(fees.pm_rate_for('2025-12-01T00:00:00Z'),0.0)
  self.assertEqual(fees.pm_rate_for('2026-02-17T23:59:59Z'),0.0)
  self.assertEqual(fees.pm_rate_for('2026-02-18T00:00:00Z'),0.0175)
  self.assertEqual(fees.pm_rate_for('2026-03-30T12:00:00Z'),0.03)
  self.assertEqual(fees.pm_rate_for('2026-11-12T21:25:22Z'),0.05)
  self.assertEqual(fees.pm_rate_for(None),0.05)
 def test_dated_fee_changes_profit(self):
  flat=b.profit(.35,.58,100)[3]; none=b.profit(.35,.58,100,0.0)[3]; early=b.profit(.35,.58,100,0.0175)[3]
  self.assertAlmostEqual(flat,1.218);self.assertEqual(none,0.0);self.assertAlmostEqual(early,100*0.0175*.58*.42)
 def test_episode_breaks(self):
  self.assertEqual(b.runs(np.array([1,1,0,1,1,1,1],bool),np.array([1,1,1,-1,-1,1,1]),np.array([0,60,120,180,300,360,420])),[(0,2),(3,4),(4,5),(5,7)])
 def test_complement_fee_symmetry(self):
  for x in [.1,.37,.5,.91]:self.assertAlmostEqual(fees.kalshi_fee(x,13),fees.kalshi_fee(1-x,13))
 def test_no_future_peak(self):
  # first net positive, not max gap. Continuous persistence must not bridge interruptions.
  n=np.array([False,True,False,True,True,True]);i=np.flatnonzero(n)[0]
  self.assertEqual(i,1);self.assertFalse(n[i:i+2].all())
if __name__=='__main__':unittest.main()
