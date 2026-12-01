import random, unittest
from fractions import Fraction as F
from weighted_dd import Diagram, Manager, ResourceLimit, Event
from hybrid import push, role_report, tv, OPS

class TestDD(unittest.TestCase):
    def test_random_exact(self):
        checks=0
        for seed in range(12):
            rng=random.Random(seed); n=5; order=list(range(n));rng.shuffle(order); a=Diagram(n,F(0),order=order);ref={a.full:F(1)}
            for _ in range(32):
                e=Event(rng.choice(OPS),rng.randrange(1,a.full+1),F(rng.randrange(5),4));a.step(e);ref=push(ref,e,a.full)
                self.assertEqual(a.explicit(),ref);self.assertEqual(a.report(),role_report(ref,n));checks+=1
        self.assertEqual(checks,384)
    def test_empty_intersection_fallback(self):
        a=Diagram(4,F(0));a.step(Event('replace',3,F(1)));a.step(Event('replace',12,F(1,2)));a.step(Event('intersect',1,F(1)))
        self.assertEqual(a.explicit(),{1:F(1,2),12:F(1,2)})
    def test_shared_coin_and_exponential(self):
        a=Diagram(64,F(0))
        for i in range(63):a.step(Event('intersect',a.full^(1<<i),F(1,2)))
        self.assertEqual(a.supports(),1<<63);self.assertEqual(a.nodes(),64)
        q=a.report();a.step(Event('replace',1,F(1,2)));self.assertEqual(a.report(),[v/2+(F(1,2) if i==0 else 0) for i,v in enumerate(q)])
    def test_rounding_coupling(self):
        # Two nearly identical suffix laws share nodes after quantization.
        m=Manager(range(3)); tail=m.mk(2,F(1),0,1)
        lo=m.mk(1,F(127,256),tail,tail);hi=m.mk(1,F(129,256),tail,tail)
        root=m.mk(0,F(1,2),lo,hi);dst,r,b=m.round_edges(root,4,100,1000)
        self.assertLess(len(dst.reachable(r)),len(m.reachable(root)));self.assertEqual(b,F(1,256));self.assertEqual(tv(m.explicit(root),dst.explicit(r)),b)
    def test_approximate_random(self):
        checks=0; rounds=0; stops=0
        for seed in range(12):
            rng=random.Random(seed+900);a=Diagram(6,F(1,10),node_cap=24);ref={a.full:F(1)}
            for _ in range(40):
                e=Event(rng.choice(OPS),rng.randrange(1,a.full+1),F(rng.randrange(5),4));old=(a.m,a.root,a.bound,a.turn)
                try:r=a.step(e)
                except ResourceLimit:
                    self.assertEqual(old,(a.m,a.root,a.bound,a.turn));stops+=1;break
                ref=push(ref,e,a.full);self.assertLessEqual(tv(ref,a.explicit()),a.bound);self.assertLessEqual(a.bound,a.budget);checks+=1;rounds+=r['quantized_bits'] is not None
        print('approx_checks',checks,'rounds',rounds,'stops',stops);self.assertGreater(checks,100)
    def test_swap_and_optimization(self):
        a=Diagram(6,F(0));full=a.full
        for i in (0,1,2):a.step(Event('intersect',full^((1<<i)|(1<<(i+3))),F(1,2)))
        p=a.explicit();old=a.nodes()
        for j in (0,3,2,1,4):
            dst,r=a.m.swap(a.root,j,10000,10000);self.assertEqual(dst.explicit(r),p);self.assertEqual(dst.report(r),a.report())
        a.improve_order(range(5));self.assertLessEqual(a.nodes(),old);self.assertEqual(a.explicit(),p)
    def test_order_effect(self):
        a=Diagram(8,F(0));b=Diagram(8,F(0),order=(0,4,1,5,2,6,3,7))
        for i in range(3):
            e=Event('intersect',255^((1<<i)|(1<<(i+4))),F(1,2));a.step(e);b.step(e)
        self.assertEqual(a.explicit(),b.explicit());self.assertLess(b.nodes(),a.nodes())
    def test_fail_closed(self):
        a=Diagram(6,F(0),node_cap=6,approx=False);old=(a.m,a.root,a.bound,a.turn)
        with self.assertRaises(ResourceLimit):a.step(Event('intersect',a.full^3,F(1,2)))
        self.assertEqual(old,(a.m,a.root,a.bound,a.turn))
        b=Diagram(6,F(1,100),node_cap=6,alloc_cap=6,work_cap=100);old=(b.m,b.root,b.bound,b.turn)
        with self.assertRaises(ResourceLimit):b.step(Event('intersect',b.full^3,F(1,2)))
        self.assertEqual(old,(b.m,b.root,b.bound,b.turn))

if __name__=='__main__':unittest.main()
