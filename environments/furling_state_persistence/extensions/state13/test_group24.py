import random,unittest
from fractions import Fraction as F
from group24 import *
from resource17 import push,tv

class TestGrouped(unittest.TestCase):
    def test_mass_and_joint_coupling(self):
        checks=0
        for cls in (Diagram,Mixture):
            for seed in range(8):
                rng=random.Random(seed);a=cls(7,F(0));p=a.explicit()
                for _ in range(8):
                    m=a.full^sum(1<<i for i in rng.sample(range(6),2));e=Event('intersect',m,F(1,4));a.step(e);p=push(p,e,a.full)
                    miss,sub=mass(a,m,Reads());self.assertEqual(miss,sum(w for s,w in p.items() if not s&m));self.assertEqual(sub,sum(w for s,w in p.items() if not s&~m));checks+=1
                rates={a.full^1:F(1,2),a.full^2:F(3,4),a.full^3:F(1,4)}
                q=p
                for m,r in rates.items():q=push(q,Event('intersect',m,r),a.full)
                moved=joint_movement(a,rates,Reads(),{});bound,_=certify(a,rates,Reads(),{})
                self.assertLessEqual(tv(p,q),moved);self.assertLessEqual(moved,bound)
                q2=p
                for m,r in reversed(list(rates.items())):q2=push(q2,Event('intersect',m,r),a.full)
                self.assertEqual(q,q2)
        self.assertEqual(checks,128)
    def test_noncommuting_counterexample(self):
        a=Diagram(3,F(0));a.step(Event('replace',3,F(1)))
        p=a.explicit();e=Event('intersect',1,F(1));f=Event('intersect',2,F(1))
        self.assertNotEqual(push(push(p,e,7),f,7),push(push(p,f,7),e,7))
        with self.assertRaises(ResourceLimit):certify(a,{1:F(1),2:F(1)},Reads(),{})
    def test_alternating_selective_flush(self):
        a=Diagram(24)
        for bit in range(12):a.step(Event('intersect',a.full^(1<<bit),F(127,128) if bit<2 else F(1,2)))
        p=a.explicit();c=Grouped(a);ticks=flushes=0
        for i in range(24):
            e=Event('intersect',a.full^(1<<(i%2)),F(1,2));b,l,_,r=c.step(e,1800-ticks);ticks+=l.used
            self.assertIsNotNone(b);p=push(p,e,a.full);self.assertLessEqual(tv(p,b.explicit()),b.bound);flushes+=r['kind']=='selective_flush'
        self.assertGreater(flushes,0);self.assertLessEqual(ticks,1800)
    def test_zero_read_failure_transaction(self):
        a=Diagram(16)
        for bit in range(12):a.step(Event('intersect',a.full^(1<<bit),F(1,2)))
        c=Grouped(a,0);b,l,_,_=c.step(Event('intersect',a.full^1,F(1,2)),0)
        self.assertIsNone(b);self.assertIs(c.state,a);self.assertIsNone(c.pending)
    def test_inherited_error_and_reset(self):
        a=Diagram(5);a.step(Event('intersect',30,F(127,128)));a.bound=F(1,1024)
        p=a.explicit();p[31]+=F(1,1024);p[30]-=F(1,1024);c=Grouped(a)
        for i in range(12):
            e=Event('intersect',30,F(1,2));b,_,_,_=c.step(e,10000);p=push(p,e,31);self.assertLessEqual(tv(p,b.explicit()),b.bound)
        e=Event('reset',1,F(1));b,_,_,_=c.step(e,10000);self.assertEqual(b.explicit(),push(p,e,31));self.assertEqual(b.bound,0);self.assertIsNone(c.pending)
    def test_random_oracle_and_ledgers(self):
        checks=0
        for mode in ('union','selective'):
            for seed in range(12):
                rng=random.Random(seed);a=Diagram(6);c=Grouped(a,mode=mode);p=a.explicit();es=[]
                for i in range(40):
                    if i%5==0:es=[Event(rng.choice(('intersect','intersect','replace','reset')),rng.randrange(1,64),F(rng.choice((1,4,64,128,256)),256)) for _ in range(2)]
                    e=es[i%2];b,l,_,_=c.step(e,100000);self.assertIsNotNone(b);p=push(p,e,63)
                    self.assertLessEqual(tv(p,b.explicit()),b.bound);self.assertLessEqual(b.bound,b.budget);self.assertLessEqual(l.used,STEP_TICKS);self.assertLessEqual(l.mixture_attempts,6);checks+=1
        self.assertEqual(checks,960)
    def test_common_hit_joint_smaller(self):
        a=Diagram(4,F(0));a.step(Event('intersect',14,F(1,2)))
        rates={14:F(1,2),12:F(1,2)}
        upper,_=certify(a,rates,Reads(),{});j=joint_movement(a,rates,Reads(),{});self.assertLess(j,upper)
if __name__=='__main__':unittest.main()
