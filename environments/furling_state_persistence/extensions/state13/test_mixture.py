import random, unittest
from mixture import *
from hybrid import Hybrid

class TestMixture(unittest.TestCase):
    def test_large_replacement(self):
        a=Mixture(64,F(0)); h=Hybrid(64,F(0)); full=a.full
        for i in range(63):
            e=Event('intersect',full^(1<<i),F(1,2)); a.step(e); h.step(e)
        self.assertEqual(len(a.parts),1); self.assertEqual(a.parts[0][1].support_count(),1<<63)
        q=a.report(); e=Event('replace',1,F(1,2)); a.step(e)
        with self.assertRaises(ResourceLimit): h.step(e)
        self.assertEqual(a.report(),[v/2+(F(1,2) if i==0 else 0) for i,v in enumerate(q)])
        self.assertEqual(len(a.parts),2); self.assertEqual(a.bound,0)

    def test_first_hit_no_anchor(self):
        b=Blocks(4,(Block(3,{1:F(1,2),2:F(1,2)}),Block(12,{4:F(1,2),8:F(1,2)})))
        valid(b); self.assertEqual(b.guaranteed(),0)
        p=b.exact(4); e=Event('intersect',5,F(1)); pieces=list(accepted_intersection(b,e.mask)); self.assertEqual(sum(w for w,_ in pieces),1)
        out=defaultdict(F)
        for w,c in pieces:
            valid(c)
            for s,v in c.exact(16).items():out[s]+=w*v
        self.assertEqual(out,push(p,e,15)); self.assertEqual(len(pieces),3)

    def test_exact_random(self):
        checks=0
        for route in ('branch','hybrid','adaptive'):
            for seed in range(10):
                rng=random.Random(seed); a=Mixture(5,F(0),components=1024,cells=65536,route=route); p={31:F(1)}
                for _ in range(25):
                    e=Event(rng.choice(OPS),rng.randrange(1,32),F(rng.randrange(5),4)); a.step(e); p=push(p,e,31)
                    self.assertEqual(a.explicit(100000),p); self.assertEqual(a.report(),role_report(p,5)); checks+=1
        self.assertEqual(checks,750)

    def test_approx_random(self):
        checks=stops=0
        for seed in range(12):
            rng=random.Random(seed+50); a=Mixture(6,F(1,10),components=8,cells=64); p={63:F(1)}
            for _ in range(50):
                e=Event(rng.choice(OPS),rng.randrange(1,64),F(rng.randrange(5),4)); old=(a.parts,a.bound,a.turn,dict(a.routes),a.peak_candidates)
                try:a.step(e)
                except ResourceLimit:
                    self.assertEqual((a.parts,a.bound,a.turn,a.routes,a.peak_candidates),old); stops+=1; break
                p=push(p,e,63); self.assertLessEqual(tv(a.explicit(),p),a.bound); self.assertLessEqual(a.bound,a.budget); checks+=1
        print('approx_checks',checks,'stops',stops); self.assertGreater(checks,100)

    def test_prune_reset(self):
        a=Mixture(4,F(1,10),components=1); p={15:F(1)}
        e=Event('replace',1,F(1,20)); a.step(e); p=push(p,e,15); self.assertEqual(a.bound,F(1,20)); self.assertEqual(tv(a.explicit(),p),a.bound)
        a.step(Event('reset',1,F(1))); self.assertEqual(a.bound,0); self.assertEqual(a.explicit(),{15:F(1)})

    def test_failed_step_transaction(self):
        a=Mixture(4,F(0),components=1); old=(a.parts,a.bound,a.turn,dict(a.routes),a.peak_candidates)
        with self.assertRaises(ResourceLimit): a.step(Event('replace',1,F(1,2)))
        self.assertEqual((a.parts,a.bound,a.turn,a.routes,a.peak_candidates),old)

    def test_shared_coin(self):
        a=Mixture(4,F(0)); a.step(Event('intersect',12,F(1,2)))
        self.assertEqual(a.explicit(),{15:F(1,2),12:F(1,2)}); self.assertEqual(len(a.parts),1)
        b=Mixture(4,F(0),route='branch'); b.step(Event('intersect',12,F(1,2))); self.assertEqual(a.explicit(),b.explicit())

    def test_exact_recode(self):
        a=Mixture(12,F(0),route='adaptive');p={a.full:F(1)}
        for i in range(8):
            e=Event('replace',i+1,F(1,2));a.step(e);p=push(p,e,a.full)
        self.assertEqual(a.explicit(),p);self.assertGreater(a.routes.get('exact_recode',0),0)
        self.assertEqual(a.bound,0)

    def test_duplicate_merge(self):
        a=Mixture(5,F(0),components=1); a.step(Event('replace',31,F(1,2))); self.assertEqual(len(a.parts),1); self.assertEqual(a.bound,0)

if __name__=='__main__':unittest.main()
