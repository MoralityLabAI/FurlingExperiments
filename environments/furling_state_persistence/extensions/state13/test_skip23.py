import random, unittest
from fractions import Fraction as F
from resource17 import Diagram, Mixture, Event, push, tv
from probe22 import probabilities, Reads
from skip23 import Controller, charge, canonical

class Tests(unittest.TestCase):
    def test_local_tv_exact(self):
        checks=0
        for kind in (Diagram,Mixture):
            for seed in range(8):
                a=kind(6,F(0));rng=random.Random(seed)
                for _ in range(16):
                    e=Event(rng.choice(('replace','intersect','reset')),rng.randrange(1,64),F(rng.randrange(5),4));p=a.explicit();_,change=probabilities(a,e,Reads())
                    self.assertEqual(tv(p,push(p,e,63)),e.rate*change);a.step(e);checks+=1
        self.assertEqual(checks,256)
    def test_repeated_kernel_composition(self):
        a=Diagram(6,F(0));a.step(Event('intersect',62,F(1,2)));p=a.explicit()
        for op in ('replace','reset','intersect'):
            for m in (1,3,62,63):
                q=p;eff=F(0)
                for r in (F(1,8),F(1,2),F(0),F(3,4)):
                    q=push(q,Event(op,m,r),63);eff=1-(1-eff)*(1-r)
                    self.assertEqual(q,push(p,Event(op,m,eff),63))
    def test_greedy_bound_and_transaction(self):
        a=Diagram(16);a.step(Event('intersect',a.full^1,F(127,128)))
        for i in range(1,12):a.step(Event('intersect',a.full^(1<<i),F(1,2)))
        c=Controller(a,'greedy');p=a.explicit();e=Event('intersect',a.full^1,F(1,2))
        for _ in range(2):
            b,l,_,d=c.step(e,0);p=push(p,e,a.full);self.assertEqual(d['kind'],'skip');self.assertLessEqual(tv(p,b.explicit()),b.bound)
        old=c.state; b,l,_,d=c.step(e,0);self.assertIsNone(b);self.assertIs(c.state,old)
    def test_lazy_exact_streak_and_cache(self):
        a=Diagram(8);a.step(Event('intersect',254,F(127,128)));c=Controller(a,'lazy');p=a.explicit();e=Event('intersect',254,F(1,2));checks=0
        for i in range(30):
            b,l,_,d=c.step(e,0);p=push(p,e,255);self.assertEqual(d['kind'],'skip');self.assertEqual(tv(p,b.explicit()),b.bound);self.assertEqual(d['cache_hit'],i>0);self.assertEqual(d['reads'],a.nodes() if i==0 else 0);checks+=1
        self.assertEqual(checks,30)
    def test_fused_flush_recovers_anchor_bound(self):
        a=Diagram(8);a.step(Event('intersect',254,F(63,64)));c=Controller(a,'lazy');p=a.explicit();e=Event('intersect',254,F(1,2))
        b,l,_,d=c.step(e,100000);p=push(p,e,255);self.assertEqual(d['kind'],'skip')
        b,l,_,d=c.step(e,100000);p=push(p,e,255);self.assertEqual(d['kind'],'fused_execute');self.assertEqual(d['fused_count'],2);self.assertEqual(b.explicit(),p);self.assertEqual(b.bound,0)
    def test_changed_map_discards_pending(self):
        a=Diagram(8);a.step(Event('intersect',254,F(127,128)));c=Controller(a,'lazy');p=a.explicit();e=Event('intersect',254,F(1,2));c.step(e,0);p=push(p,e,255)
        e=Event('reset',1,F(1));b,l,_,d=c.step(e,100000);p=push(p,e,255);self.assertEqual(b.explicit(),p);self.assertEqual(b.bound,0);self.assertIsNone(c._pending)
    def test_exhausted_read_cap(self):
        a=Diagram(16)
        for i in range(12):a.step(Event('intersect',a.full^(1<<i),F(1,2)))
        c=Controller(a,'lazy',read_cap=1);b,l,_,d=c.step(Event('intersect',a.full^1,F(1,2)),0)
        self.assertIsNone(b);self.assertIs(c.state,a);self.assertEqual(c.reads,1);self.assertIsNone(c._pending)
    def test_reset_replace_canonical(self):
        a=Diagram(8);a.step(Event('replace',1,F(1,128)));c=Controller(a,'lazy');p=a.explicit()
        for op,mask in [('reset',1),('replace',255),('reset',2)]:
            e=Event(op,mask,F(1,2));b,l,_,d=c.step(e,0);p=push(p,e,255);self.assertEqual(tv(p,b.explicit()),b.bound);self.assertEqual(d['kind'],'skip')
    def test_random_oracle_bounds(self):
        checks=0
        for policy in ('identity','greedy','reserve','lazy','lazy_reserve'):
            for seed in range(6):
                rng=random.Random(seed);a=Diagram(6);c=Controller(a,policy);p=a.explicit();e=None
                for i in range(36):
                    if e is None or i%4==0:e=Event(rng.choice(('replace','intersect','reset')),rng.randrange(1,64),F(rng.choice((0,1,16,128,256)),256))
                    b,l,_,d=c.step(e,100000);self.assertIsNotNone(b);p=push(p,e,63);self.assertLessEqual(tv(p,b.explicit()),b.bound);self.assertLessEqual(b.bound,b.budget);checks+=1
        self.assertEqual(checks,1080)
    def test_inherited_error(self):
        a=Diagram(4);a.step(Event('replace',1,F(1)));a.bound=F(1,100);p={1:F(99,100),2:F(1,100)};c=Controller(a,'lazy')
        for _ in range(8):
            e=Event('replace',1,F(1,2));b,_,_,_=c.step(e,0);p=push(p,e,15);self.assertEqual(tv(p,b.explicit()),b.bound)

if __name__=='__main__':unittest.main()
