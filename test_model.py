import unittest
import numpy as np
from model import build,simulate,features,event

class TestFiber(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=build()
    def test_replay(self):
        np.testing.assert_equal(simulate(10,41)[0],simulate(10,41)[0])
    def test_shapes(self):
        x,y,k=simulate(40,7)
        self.assertEqual((x.shape,y.shape,features(x).shape),((40,24),(40,6),(40,6)))
    def test_history_only(self):
        x,y,k=simulate(100,9)
        with self.assertRaises(ValueError): features(np.column_stack([x,y]))
    def test_missing(self):
        with self.assertRaises(ValueError): features(np.full((1,24),np.nan))
    def test_limit(self):
        self.assertEqual(event(np.array([[-26,-27],[-26,-25]])).tolist(),[1,0])
    def test_separate_samples(self):
        a={tuple(x) for x in simulate(6000,41)[0]}
        self.assertFalse(any(tuple(r['x']) in a for r in self.d['rows']))
    def test_counts(self):
        for name in ['model','baseline']:
            cm=self.d['report'][name]
            self.assertEqual(sum(cm.values()),1500)
            self.assertEqual(cm['tp']+cm['fn'],self.d['report']['events'])
    def test_recompute(self):
        d=self.d
        z=(features(np.array([r['x'] for r in d['rows']]))-d['mean'])/d['scale']
        def calc(k):return z@np.array(d[k]['w']).T+d[k]['b']
        np.testing.assert_allclose(calc('reg'),[r['forecast'] for r in d['rows']])
        np.testing.assert_equal(calc('pattern').argmax(1),[r['guess'] for r in d['rows']])
        np.testing.assert_allclose(1/(1+np.exp(-calc('risk').ravel())),[r['prob'] for r in d['rows']])
if __name__=='__main__':unittest.main()
