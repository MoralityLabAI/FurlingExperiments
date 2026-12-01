import unittest,random,json
from fractions import Fraction as F
from pathlib import Path
from probe22 import *
from resource17 import Event,push,tv,make
from collect22 import paired
from refine21 import correct,inputs,base_scores
from eval22 import choose,run
ROOT=Path(__file__).resolve().parent

class TestProbes(unittest.TestCase):
    def test_exact_probability_queries(self):
        checks=0
        for kind in (Diagram,Mixture):
            for seed in range(8):
                rng=random.Random(seed);a=kind(6,F(0));ref={a.full:F(1)}
                for _ in range(12):
                    e=Event(rng.choice(('intersect','replace','reset')),rng.randrange(1,a.full+1),F(rng.randrange(5),4))
                    p=a.explicit();self.assertEqual(p,ref);m=a.full if e.op=='reset' else e.mask
                    r=Reads();v,c=probabilities(a,e,r)
                    miss=sum(w for s,w in p.items() if not s&m);sub=sum(w for s,w in p.items() if not s&~m);point=p.get(m,F(0));outside=sum(w*(s&~m).bit_count() for s,w in p.items())
                    target=1-miss-sub if e.op=='intersect' else 1-point
                    self.assertEqual(c,target);self.assertEqual(v,[float(miss),float(sub),float(point),float(outside/a.width),float(target),float(target*e.rate)])
                    self.assertEqual(r.used,a.nodes() if isinstance(a,Diagram) else a.cells());a.step(e);ref=push(ref,e,a.full);checks+=1
        self.assertEqual(checks,192)
    def test_structural_cap_and_failed_probe(self):
        a=Diagram(16);e=Event('intersect',254,F(1,2));old=(a.m,a.root,a.turn,a.bound)
        r=Reads(3);d,c=acquire(a,e,r,1);self.assertEqual((d,c,r.used),([0.]*9,None,3))
        b,d,c=certified_identity(a,e,r);self.assertEqual((b,d,c,r.used),(None,[0.]*7,None,3));self.assertEqual(old,(a.m,a.root,a.turn,a.bound))
    def test_exact_identity_and_mutation(self):
        a=Diagram(8);a.step(Event('replace',252,F(1)));e=Event('intersect',252,F(1,2));old=(a.m,a.root,a.turn,a.bound)
        b,d,c=certified_identity(a,e,Reads());self.assertEqual(c,0);self.assertEqual(b.explicit(),a.explicit());self.assertEqual(b.turn,a.turn+1);self.assertEqual(old,(a.m,a.root,a.turn,a.bound))
        b,d,c=certified_identity(a,Event('intersect',253^4,F(1,2)),Reads());self.assertIsNone(b);self.assertGreater(c,0)
    def test_no_hit_is_identity(self):
        a=Diagram(4);a.step(Event('replace',1,F(1)));a.step(Event('replace',2,F(1,2)))
        b,d,c=certified_identity(a,Event('intersect',12,F(1,2)),Reads());self.assertEqual(c,0);self.assertEqual(b.explicit(),a.explicit())
    def test_mixed_miss_subset_identity(self):
        a=Diagram(4);a.step(Event('replace',3,F(1)));a.step(Event('replace',12,F(1,2)))
        b,d,c=certified_identity(a,Event('intersect',3,F(1,2)),Reads());self.assertEqual(c,0);self.assertEqual(b.explicit(),a.explicit())
    def test_inherited_bound_contraction(self):
        a=Diagram(4);a.step(Event('replace',3,F(1)));a.bound=F(1,100)
        oracle={3:F(99,100),15:F(1,100)};e=Event('replace',3,F(1,2));b,_,_=certified_identity(a,e,Reads())
        self.assertEqual(b.bound,F(1,200));self.assertEqual(tv(push(oracle,e,a.full),b.explicit()),b.bound)
    def test_matched_fixture_alias(self):
        x,y=paired(191000,16);self.assertEqual(x['x'],y['x']);self.assertNotEqual(x['diag'],y['diag']);self.assertEqual(x['diag'][1][5],0);self.assertGreater(y['diag'][1][5],0)
    def test_payload_prefix_mask(self):
        d=[[1.]*9,[2.]*7];self.assertEqual(payload([0.]*23,d,1),[0.]*23+[1.]*9+[0.]*8);self.assertEqual(len(payload([0.]*23,d,2)),40)
    def test_runtime_proof_no_learned_prediction(self):
        a=Diagram(8);a.step(Event('replace',252,F(1)));e=Event('intersect',252,F(1,2));b,l,rows,m=choose(a,e,0,3,'identity_only',{}, {},0,100)
        self.assertEqual((b.turn,l.used,m['passes'],m['identity']),(a.turn+1,0,0,True));self.assertGreater(m['reads'],0);self.assertEqual(rows,[])
    def test_runtime_certificate_smoke(self):
        r=run(8,[Event('replace',3,F(1)),Event('reset',1,F(1))],'evidence_2',10000,{}, {},[])
        self.assertEqual((r['completed'],r['audits'],r['max_tv']),(2,2,0))

if __name__=='__main__':unittest.main()
