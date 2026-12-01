import unittest
from voc18 import *
from resource17 import Event


def outcome(ok,t=0,reason='capacity',future=0):return [int(ok),t,0,'ok' if ok else reason,future]

class TestVoC(unittest.TestCase):
    def test_joint_redundancy(self):
        a=[outcome(True,1000),outcome(True,1000),outcome(False,1000)]
        b=[outcome(False,1000),outcome(False,1000),outcome(True,1000)]
        score,seq=plan([(.5,a),(.5,b)],(0,1,2),120000,6,10,1500000)
        self.assertGreater(score,.99); self.assertIn(2,seq);self.assertFalse(0 in seq and 1 in seq)
    def test_failure_cost_and_stop(self):
        y=[outcome(False,80000)]*6
        self.assertEqual(plan([(1.,y)],(0,1,2),120000,6,10,1500000),(0.,()))
    def test_clipped_success_not_counted(self):
        y=[outcome(True,10000)]*6
        self.assertEqual(plan([(1.,y)],(0,),9999,6,10,1500000),(0.,()))
    def test_continuation_changes_preference(self):
        y=[outcome(True,1000,future=0),outcome(True,1500,future=2)]
        self.assertEqual(plan([(1.,y)],(0,1),120000,6,10,1500000,future=False)[1],(0,))
        self.assertEqual(plan([(1.,y)],(0,1),120000,6,10,1500000,future=True)[1],(1,))
        self.assertEqual(plan([(1.,y)],(0,1),120000,6,1,1500000,future=True)[1],(0,))
    def test_failure_conditioning(self):
        x=[0.]*15; y=[outcome(True,1000)]*6; z=[outcome(False,1000)]*6
        model=[dict(x=x,actions=y),dict(x=x,actions=z)]
        p=neighbors(model,x,[(0,dict(reason='DD retained node cap',ticks=1000))]);self.assertLess(p[0][0],.1)
        self.assertAlmostEqual(sum(w for w,_ in p),1)
    def test_mixture_and_ledger(self):
        a=make(8); b,l,rows,status=decide(a,Event('replace',3,F(1)),0,10,[],'voc_joint')
        self.assertEqual(b.explicit(),{3:F(1)});self.assertEqual(l.used,0);self.assertEqual(a.turn,0);self.assertEqual(status,'committed')
    def test_offline_labels_no_mutation(self):
        a=make(8);old=(a.parts,a.bound,a.turn,dict(a.routes));es=[Event('replace',3,F(1)),Event('reset',1,F(1)),Event('intersect',1,F(1))]
        y=labels(a,es,100000);self.assertEqual(len(y),6);self.assertTrue(all(v[0] and v[4]==2 for v in y));self.assertEqual((a.parts,a.bound,a.turn,a.routes),old)
    def test_regression_audit(self):
        es=[Event('intersect',254,F(1,2)),Event('replace',4,F(1,2)),Event('reset',1,F(1))]
        r=run(8,es,'voc_joint',[],episode_ticks=1000);self.assertEqual((r['completed'],r['audits'],r['max_tv']),(3,3,0))
if __name__=='__main__':unittest.main()
