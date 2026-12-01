from fractions import Fraction
import random
import unittest
from sparse_memory import *

class TestSparse(unittest.TestCase):
    def test_exact_fraction_trajectories(self):
        checks=0
        for seed in range(12):
            rng=random.Random(seed); width=6; full=(1<<width)-1
            states=[SparseMemory(width,D//20,contraction=c) for c in (False,True)]
            ref={full:Fraction(1)}
            for _ in range(40):
                e=Event(rng.choice(('replace','intersect','reset')),rng.randrange(1,full+1),rng.randrange(Q+1)); ref=exact_step(ref,e,full)
                for a in states:
                    a.step(e); self.assertLessEqual(exact_tv(ref,a.mass),Fraction(a.bound,D)); checks+=1
        self.assertEqual(checks,960)
    def test_full_reset_recovers_budget(self):
        a=SparseMemory(8,D//10)
        for i in range(10): a.step(Event('replace',i+1,50))
        self.assertGreater(a.bound,0)
        a.step(Event('reset',1,Q)); self.assertEqual(a.bound,0); self.assertEqual(a.mass,{255:D})
    def test_transactional_failure(self):
        a=SparseMemory(12,D//100,cap=4); full=a.full
        for i in range(2): a.step(Event('intersect',full^(1<<i),Q//2))
        old=(dict(a.mass),a.bound,a.turn)
        with self.assertRaises(CapacityError): a.step(Event('intersect',full^4,Q//2))
        self.assertEqual((a.mass,a.bound,a.turn),old)
    def test_branching_bound(self):
        for width in range(2,9):
            full=(1<<width)-1; p={full:Fraction(1)}
            for i in range(width-1): p=exact_step(p,Event('intersect',full^(1<<i),Q//2),full)
            self.assertEqual(len(p),1<<(width-1)); self.assertEqual(set(p.values()),{Fraction(1,len(p))})
            self.assertEqual(uniform_branching_lower_bound(width,len(p)//2),Fraction(1,2))
    def test_endpoints_and_validation(self):
        a=SparseMemory(4,0)
        a.step(Event('intersect',1,0)); self.assertEqual(a.mass,{15:D}); self.assertEqual(a.bound,0)
        a.step(Event('replace',2,Q)); self.assertEqual(a.mass,{2:D})
        for e in (Event('bad',1,0),Event('replace',0,Q),Event('replace',16,Q),Event('reset',1,Q+1)):
            with self.assertRaises(ValueError): a.step(e)
    def test_rounding_and_tie(self):
        a=SparseMemory(5,D,prune=False); ref={31:Fraction(1)}
        for i in range(40):
            e=Event('replace',1+(i%31),341); a.step(e); ref=exact_step(ref,e,31)
            self.assertLessEqual(exact_tv(ref,a.mass),Fraction(a.bound,D))


class TestProduct(unittest.TestCase):
    def test_product_matches_exact(self):
        from factorized import AnchoredProduct
        for width in range(2,9):
            a=AnchoredProduct(width); p={a.full:Fraction(1)}
            for i in range(width-1):
                e=Event('intersect',a.full^(1<<i),[256,512,768][i%3]); a.step(e); p=exact_step(p,e,a.full)
                report=[sum(v/s.bit_count() for s,v in p.items() if s&(1<<j)) for j in range(width)]
                self.assertEqual(report,a.role_report()); self.assertEqual(a.support_count(),len(p))
            prev=list(a.p)
            with self.assertRaises(ValueError):a.step(Event('replace',1,Q//2))
            self.assertEqual(a.p,prev)
            a.step(Event('reset',1,Q));self.assertEqual(a.support_count(),1)
            self.assertEqual(a.role_report(),[Fraction(1,width)]*width)

if __name__=='__main__': unittest.main()
