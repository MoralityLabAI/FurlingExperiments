import unittest,random
from fractions import Fraction as F
from mixture import Mixture,Event,ResourceLimit
from hybrid import push,role_report
from hybrid16 import to_diagram,to_mixture,step
from ordering16 import reorder,cluster_step
from weighted_dd import Diagram

class Tests(unittest.TestCase):
    def test_conversion_roundtrip(self):
        checks=0
        for seed in range(8):
            rng=random.Random(seed);a=Mixture(6,F(0),components=256,cells=4096,route='adaptive');p={a.full:F(1)}
            for _ in range(20):
                e=Event(rng.choice(('replace','intersect','reset')),rng.randrange(1,a.full+1),F(rng.randrange(5),4));a.step(e);p=push(p,e,a.full)
                d=to_diagram(a,node_cap=1024);m=to_mixture(d,cell_cap=4096);self.assertEqual(d.explicit(),p);self.assertEqual(m.explicit(),p);self.assertEqual(d.report(),role_report(p,6));self.assertEqual((d.bound,d.turn),(a.bound,a.turn));self.assertEqual((m.cap,m.merge_cap),(a.cap,a.merge_cap));checks+=1
        self.assertEqual(checks,160)
    def test_large_product_conversion(self):
        a=Mixture(48,F(0))
        for i in range(47):a.step(Event('intersect',a.full^(1<<i),F(1,2)))
        d=to_diagram(a);self.assertEqual(d.nodes(),48);self.assertEqual(d.supports(),1<<47);self.assertEqual(d.report(),a.report())
        with self.assertRaises(ResourceLimit):to_mixture(d)
    def test_reorder_transaction(self):
        a=Diagram(8,F(0));a.step(Event('intersect',238,F(1,2)));old=(a.m,a.root,a.turn,a.bound)
        b,s=reorder(a,(0,4,1,5,2,6,3,7));self.assertEqual(b.explicit(),a.explicit());self.assertGreater(s,0);self.assertEqual(old,(a.m,a.root,a.turn,a.bound))
        with self.assertRaises(ResourceLimit):reorder(a,tuple(reversed(range(8))),0)
    def test_fallback(self):
        a=Mixture(8,F(0),components=1,cells=8);old=(a.parts,a.turn,a.bound)
        # Three routes may refuse when there are too many retained cells. DD
        # conversion itself is exact and the original object is untouched.
        b,route=step(a,Event('replace',1,F(1,2)));self.assertEqual(b.explicit(),{255:F(1,2),1:F(1,2)});self.assertEqual(old,(a.parts,a.turn,a.bound))
        self.assertTrue(route.startswith('mixture'))
    def test_grouped_online(self):
        a=Diagram(12,F(0))
        for i in range(5):a,_,_,_=cluster_step(a,Event('intersect',a.full^((1<<i)|(1<<(i+6))),F(1,2)))
        self.assertEqual(a.nodes(),17);self.assertEqual(a.supports(),32)
if __name__=='__main__':unittest.main()
