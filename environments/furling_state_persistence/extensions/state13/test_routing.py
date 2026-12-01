import unittest
from routing import *

class Tests(unittest.TestCase):
    def test_actions_preserve_original(self):
        a=make(8);e=Event('intersect',254,F(1,2));old=(a.parts,a.bound,a.turn,dict(a.routes),a.route)
        for action in ACTIONS:
            b,c=attempt(a,e,action);self.assertEqual(b.explicit(),push({255:F(1)},e,255));self.assertGreater(c,0)
        self.assertEqual((a.parts,a.bound,a.turn,a.routes,a.route),old)
    def test_teacher_uses_two_steps(self):
        a=make(8);es=list(stream(8,99,2,'burst')); cost=teacher(a,es)
        for i,k in enumerate(ACTIONS):
            b,c=attempt(a,es[0],k);self.assertEqual(cost[i],c+min(attempt(b,es[1],j)[1] for j in ACTIONS))
        self.assertEqual(a.turn,0)
    def test_tree_export(self):
        X=[[0],[1],[2],[3]]*8;Y=[[1,3,2],[1,3,2],[3,1,2],[3,1,2]]*8
        t=fit(X,Y,11);self.assertEqual(predict(t,[0]),[1,3,2]);self.assertEqual(predict(t,[3]),[3,1,2])
    def test_rejected_action_preserves_state(self):
        a=Mixture(8,F(0),components=1,cells=8);e=Event('replace',1,F(1,2));old=(a.parts,a.turn,a.bound,dict(a.routes))
        for k in ('hybrid','branch'):self.assertEqual(attempt(a,e,k),(None,None))
        b,c=attempt(a,e,'adaptive');self.assertEqual(b.explicit(),{255:F(1,2),1:F(1,2)})
        self.assertEqual((a.parts,a.turn,a.bound,a.routes),old)
    def test_offline_audits(self):
        es=list(stream(8,123,20,'mixed'));r,s=run(8,es,'greedy');z=audit(8,es,s);self.assertEqual(z['audits'],r['completed']);self.assertEqual(z['unavailable'],0)
    def test_safe_fixed_order(self):
        a=make(8);e=Event('replace',1,F(1,2))
        for k in ACTIONS:self.assertEqual(order(a,[e],'safe_'+k),(k,)+tuple(j for j in ACTIONS if j!=k))
    def test_features_no_future(self):
        a=make(8);e=Event('replace',1,F(1,2));tree={'left':[-1],'right':[-1],'value':[[3,1,2]]}
        self.assertEqual(order(a,[e,Event('reset',1,F(1))],'learned',tree),order(a,[e],'learned',tree))
if __name__=='__main__':unittest.main()
