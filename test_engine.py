import unittest
import numpy as np
from engine import demo, trace, apply_policy, compare, las_text, overlay
class Tests(unittest.TestCase):
 def test_demo(self):
  for damaged in (False,True):
   im,ref,roi=demo(damaged=damaged); result=apply_policy(trace(im,roi,1500,1650,0,150)); _,m=compare(result,ref)
   coverage=(result.Status=='Recovered').mean(); print(f'damaged={damaged}: coverage={coverage:.2%}, MAE={m["mae"]:.3f}, RMSE={m["rmse"]:.3f}, R2={m["r2"]:.5f}')
   self.assertGreater(coverage,.90); self.assertLess(m['rmse'],1.5); self.assertEqual(overlay(im,roi,result).size,im.size)
   if damaged: self.assertTrue(result.Value.isna().any()); self.assertIn('-999.25000000',las_text(result))
 def test_reverse_scale(self):
  im,_,roi=demo(damaged=False); a=trace(im,roi,1500,1650,0,150); b=trace(im,roi,1500,1650,150,0); np.testing.assert_allclose(a.Value+b.Value,150)
 def test_gap_policy(self):
  im,_,roi=demo(); a=trace(im,roi,1500,1650,0,150); b=apply_policy(a,gap=30); self.assertGreater((b.Status=='Interpolated').sum(),0); self.assertTrue((a.Status=='Missing').any())
if __name__=='__main__': unittest.main()
