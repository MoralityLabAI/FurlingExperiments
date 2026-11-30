import random
import unittest
from fractions import Fraction as F
from hybrid import *

class Tests(unittest.TestCase):
    def test_shared_coin(self):
        a=Hybrid(6,F(0)); full=a.full
        a.step(Event('intersect',full^3,F(1,2)))
        self.assertEqual(a.mode(),'blocks')
        self.assertEqual(a.exact_representation(),{full:F(1,2),full^3:F(1,2)})
        self.assertEqual(a.report(),role_report(a.exact_representation(),6))
        a.step(Event('intersect',full^12,F(1,2)))
        self.assertEqual(a.support_count(),4)
        a.step(Event('intersect',full^5,F(1,2)))
        self.assertEqual(a.mode(),'blocks')
        self.assertTrue(any(b.mask==15 for b in a.state.factors))
        a.state.validate()

    def test_random_exact(self):
        checks=0; routes=set()
        for seed in range(12):
            rng=random.Random(seed); a=Hybrid(5,F(0),128,128,256); ref={a.full:F(1)}
            for i in range(32):
                e=Event(rng.choice(OPS),rng.randrange(1,a.full+1),F(rng.randrange(5),4))
                routes.add(a.step(e)); ref=push(ref,e,a.full)
                self.assertEqual(a.exact_representation(),ref)
                self.assertEqual(a.report(),role_report(ref,5)); self.assertEqual(a.bound,0)
                if isinstance(a.state,Blocks): a.state.validate()
                checks+=1
        self.assertEqual(checks,384); self.assertIn('block_update',routes); self.assertIn('sparse_update',routes)

    def test_top_k(self):
        a=Hybrid(8,F(0)); full=a.full
        for i in range(7): a.step(Event('intersect',full^(1<<i),F(i+1,10)))
        exact=a.exact_representation(); sorted_weights=sorted(exact.values(),reverse=True)
        for k in (1,4,16,40,128):
            budget=1-sum(sorted_weights[:k]); p,tail,_=a.state.top(k,budget)
            self.assertLessEqual(len(p),k); self.assertEqual(tail,budget); self.assertEqual(tv(exact,p),tail)
        with self.assertRaises(ResourceLimit): a.state.top(1,F(0))

    def test_certified_conversion(self):
        a=Hybrid(12,F(1,20),sparse_cap=20,merge_cap=16); ref={a.full:F(1)}
        for i in range(10):
            e=Event('intersect',a.full^(1<<i),F(1,100)); a.step(e); ref=push(ref,e,a.full)
        e=Event('replace',7,F(1,2)); route=a.step(e); ref=push(ref,e,a.full)
        self.assertTrue(route.startswith('fallback')); self.assertGreater(a.bound,0)
        self.assertLessEqual(tv(ref,a.exact_representation()),a.bound)
        self.assertLessEqual(a.bound,a.budget)
        a.step(Event('reset',1,F(1))); self.assertEqual(a.bound,0); self.assertEqual(a.mode(),'independent')

    def test_failure_transaction(self):
        a=Hybrid(20,F(1,100),sparse_cap=32,merge_cap=16)
        for i in range(12): a.step(Event('intersect',a.full^(1<<i),F(1,2)))
        old=(a.state,a.bound,a.turn,dict(a.routes))
        with self.assertRaises(ResourceLimit):a.step(Event('intersect',1<<19,F(1,2)))
        self.assertEqual((a.state,a.bound,a.turn,a.routes),old)

    def test_random_approx(self):
        checks=failures=0
        for seed in range(12):
            rng=random.Random(seed+500); a=Hybrid(7,F(1,10),sparse_cap=16,merge_cap=16); ref={a.full:F(1)}
            for i in range(48):
                e=Event(rng.choice(OPS),rng.randrange(1,a.full+1),F(rng.randrange(5),4))
                before=(a.state,a.bound,a.turn,dict(a.routes))
                try: a.step(e)
                except ResourceLimit:
                    self.assertEqual((a.state,a.bound,a.turn,a.routes),before); failures+=1; break
                ref=push(ref,e,a.full)
                self.assertLessEqual(tv(ref,a.exact_representation()),a.bound); self.assertLessEqual(a.bound,a.budget); checks+=1
        self.assertGreater(checks,100); print('approx_checks',checks,'resource_stops',failures)

    def test_independence(self):
        p={4:F(1,4),5:F(1,4),6:F(1,4),7:F(1,4)}
        b=independent_blocks(p,3); self.assertEqual(b.exact(4),p)
        self.assertIsNone(independent_blocks({4:F(1,2),7:F(1,2)},3))
        self.assertIsNone(independent_blocks({1:F(1,2),2:F(1,2)},3))

    def test_boundary(self):
        a=Hybrid(3,F(0)); a.step(Event('replace',3,F(1))); a.step(Event('intersect',4,F(1)))
        self.assertEqual(a.exact_representation(),{3:F(1)})
        with self.assertRaises(ValueError): a.step(Event('reset',1,F(2)))

if __name__=='__main__': unittest.main()
