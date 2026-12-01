import unittest
from fractions import Fraction as F
from recursive19 import *
from resource17 import Event

class TestRecursive(unittest.TestCase):
    def test_return_and_no_mutation(self):
        a=make(8);old=(a.parts,a.bound,a.turn,dict(a.routes));es=[Event('replace',3,F(1)),Event('reset',1,F(1)),Event('intersect',1,F(1))]
        out=rollout_labels(a,es,100000)
        self.assertEqual(len(out),6)
        for r in out:
            self.assertEqual(len(r['q']),3)
            v=0
            for i,s in enumerate(r['steps']):
                v+=GAMMA**i*utility(s['ok'],s['ticks'],s['mix']);self.assertAlmostEqual(v,r['q'][i]);self.assertTrue(s['ok'])
        self.assertEqual(old,(a.parts,a.bound,a.turn,a.routes))
    def test_absorbing_failure(self):
        a=Mixture(8,F(0),components=1,cells=8)
        es=[Event('replace',1,F(1,2)),Event('reset',1,F(1))]
        out=rollout_labels(a,es,0)
        for r in out[:-1]:self.assertEqual([s['ok'] for s in r['steps']],[0,0]);self.assertEqual(r['steps'][1]['ticks'],0)
    def test_portable_scores(self):
        net={'inp.weight':[[0.]*16],'inp.bias':[.2],'block.weight':[[.3]],'block.bias':[.4],'out.weight':[[1.]]*6,'out.bias':[0.]*6}
        a=math.tanh(.2);b=a+.5*math.tanh(.3*a+.4);c=b+.5*math.tanh(.3*b+.4)
        self.assertAlmostEqual(infer(net,[0.]*15,2)[0],c)
    def test_mixture_shortcut_and_budget(self):
        a=make(8);b,l,rows,d=decide(a,Event('replace',3,F(1)),0,8,{},4,0)
        self.assertEqual(b.explicit(),{3:F(1)});self.assertEqual((l.used,d,a.turn),(0,0,0))
    def test_fallback_and_certificate(self):
        a=Mixture(8,F(0),components=1,cells=8)
        e=Event('replace',1,F(1,2));b,l,rows,d=decide(a,e,100000,8,{},4,0)
        self.assertIsNotNone(b);self.assertEqual(b.explicit(),{255:F(1,2),1:F(1,2)});self.assertEqual(d,0);self.assertEqual(a.turn,0);self.assertLessEqual(l.used,STEP_TICKS)
    def test_no_future_events(self):
        # Only the declared remaining length is available to the ranking.
        a=make(8);e=Event('replace',3,F(1));r=run(8,[e],'progressive_4',{'progressive':{}},[],None)
        self.assertEqual((r['completed'],r['audits'],r['refinements']),(1,1,0))
    def test_zero_refinement_budget(self):
        a=Mixture(8,F(0),components=1,cells=16)
        for i in range(7):a.step(Event('intersect',a.full^(1<<i),F(1,2)))
        e=Event('replace',1,F(1,2));b,l,rows,d=decide(a,e,0,8,{},4,0)
        self.assertIsNone(b);self.assertEqual(d,0);self.assertEqual(l.used,0)

if __name__=='__main__':unittest.main()
