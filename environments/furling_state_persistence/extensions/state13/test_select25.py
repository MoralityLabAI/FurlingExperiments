import unittest
from copy import copy
from fractions import Fraction as F
from resource17 import Diagram, Event, push, tv
from select25 import Selector, action_features, predict, relative_features
from group24 import Grouped
from gym25 import fixture, run, counterfactual

class TestSelect25(unittest.TestCase):
    def test_greedy_parity(self):
        for seed,n in ((197000,12),(197001,16),(198000,12)):
            a,p,es,budget=fixture(seed,n);x=Grouped(a);y=Selector(a,'greedy');tx=ty=0
            for e in es:
                b,l,_,r=x.step(e,budget-tx);c,k,_,s=y.step(e,budget-ty);tx+=l.used;ty+=k.used
                self.assertEqual((b is None,tx,x.reads,r['kind']),(c is None,ty,y.reads,s['kind']))
                if b is None:break
                self.assertEqual((b.explicit(),b.bound,x.pending),(c.explicit(),c.bound,y.pending))
    def test_arbitrary_scores_are_shielded(self):
        # Prefer materializing to deferring, even when defer is permitted.
        model={'left':[1,-1,-1],'right':[2,-1,-1],'feature':[8,-2,-2],'threshold':[.5,-2,-2],'value':[0,1,-1]}
        a,p,es,budget=fixture(197000,12);c=Selector(a,'learned',model);ticks=checks=0
        for e in es:
            b,l,_,info=c.step(e,budget-ticks);ticks+=l.used
            if b is None:break
            p=push(p,e,a.full);self.assertLessEqual(tv(p,b.explicit()),b.bound);self.assertLessEqual(b.bound,b.budget);self.assertLessEqual(ticks,budget);checks+=1
        self.assertGreater(checks,1)
    def test_offline_proposals_are_transactional(self):
        a,p,es,budget=fixture(197000,12);seen=[]
        def hook(c,e,actions,xs,proposal,lg,rd,order):
            before=(c.state,c.pending,c.reads,lg.used,rd.used)
            vals=counterfactual(c,[e],budget,actions,xs,proposal,lg,rd)
            self.assertEqual((c.state,c.pending,c.reads,lg.used,rd.used),before)
            self.assertEqual({v['action'] for v in vals},set(actions));seen.append(1)
            return order
        c=Selector(a,'greedy',hook=hook);ticks=0
        for e in es:
            b,l,_,_=c.step(e,budget-ticks);ticks+=l.used
            if b is None:break
        self.assertTrue(seen)
    def test_feature_zero_budget(self):
        a=Diagram(4,F(0));e=Event('intersect',14,F(1,2));x=action_features(a,e,F(0),{14:F(1,2)},{14:F(1)},14,100,F(1,2))
        self.assertEqual(len(x),16);self.assertEqual(len(relative_features(x,x)),48)
    def test_guarded_defaults_to_greedy(self):
        model={'tree':{'left':[-1],'right':[-1],'feature':[-2],'threshold':[-2],'value':[0]},'threshold':10}
        r=run(199000,16,'guarded',model);g=run(199000,16,'greedy')
        self.assertEqual((r['completed'],r['ticks'],r['reads'],r['counts']),(g['completed'],g['ticks'],g['reads'],g['counts']))
    def test_read_failure_preserves_state(self):
        a=Diagram(16)
        for bit in range(12):a.step(Event('intersect',a.full^(1<<bit),F(1,2)))
        c=Selector(a,'greedy',read_cap=0);b,l,_,_=c.step(Event('intersect',a.full^1,F(1,2)),0)
        self.assertIsNone(b);self.assertIs(c.state,a);self.assertIsNone(c.pending)
    def test_prediction(self):
        t={'left':[1,-1,-1],'right':[2,-1,-1],'feature':[0,-2,-2],'threshold':[.5,-2,-2],'value':[0,1,2]}
        self.assertEqual((predict(t,[.1]),predict(t,[.6])),(1,2))

if __name__=='__main__':unittest.main()
