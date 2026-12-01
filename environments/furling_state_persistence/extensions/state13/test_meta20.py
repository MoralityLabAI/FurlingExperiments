import unittest,json
from pathlib import Path
from unittest.mock import patch
from meta20 import *
from recursive19 import infer
from resource17 import Event
from train20 import fit,make_samples
from collect20 import labels,workload
ROOT=Path(__file__).resolve().parent
class TestMeta(unittest.TestCase):
    def test_incremental_equivalence(self):
        net=json.loads((ROOT/'models19.json').read_text())['progressive'];x=[.1]*15;h=encode(net,x,8)
        for d in range(1,5):
            h,q=refine(net,h);self.assertEqual(q,infer(net,x,d,8))
    def test_early_exit_executes_one_pass(self):
        net=json.loads((ROOT/'models19.json').read_text())['progressive'];g={'early':{'1':{'options':[]}}}
        with patch('meta20.refine',wraps=refine) as p:
            r,d,j=decide_rank(net,g,'early',[.1]*15,8,[0,1,2],4)
            self.assertEqual((p.call_count,d,j),(1,1,1));self.assertEqual(set(r),{0,1,2})
    def test_recall_charges_exploration(self):
        net=json.loads((ROOT/'models19.json').read_text())['progressive']
        with patch('meta20.choose',side_effect=[0,1]),patch('meta20.refine',wraps=refine) as p:
            r,d,j=decide_rank(net,{},'recall',[.1]*15,8,[0,1,2],4)
            self.assertEqual((p.call_count,d,j),(2,2,1));self.assertEqual(r,rank(infer(net,[.1]*15,1,8),[0,1,2]))
    def test_limit_masks_continue(self):
        model={'options':[0],'mean':[0]*29,'scale':[1]*29,'coef':[[0]*29],'bias':[1.]}
        self.assertEqual(choose({'early':{'1':model}},'early',[0]*15,8,[0,1],[[0]*6],1),1)
    def test_mixture_shortcut(self):
        a=make(8);b,l,rows,d,j=decide(a,Event('replace',3,F(1)),0,8,{}, {},'recall',4,Random(0));self.assertEqual(b.explicit(),{3:F(1)});self.assertEqual((d,j,l.used,a.turn),(0,0,0,0))
    def test_eligible_masks_and_zero_cap(self):
        r,d,j=decide_rank({}, {},'recall',[0]*15,8,[0,3],0);self.assertEqual((r,d,j),([3,0],0,0))
    def test_labels_residual_ledger(self):
        a=make(8);l=Ledger(0,mixture_attempts=2);old=(a.parts,a.turn,a.bound,l.used,l.mixture_attempts);r=labels(a,[Event('replace',3,F(1))],0,l,[5]);self.assertEqual(r[0]['j'],5);self.assertTrue(r[0]['steps'][0]['ok']);self.assertEqual((a.parts,a.turn,a.bound,l.used,l.mixture_attempts),old)
    def test_workload_deterministic(self):
        self.assertEqual(workload(24,181003,48,'paired'),workload(24,181003,48,'paired'))
    def test_runtime_certificate(self):
        net=json.loads((ROOT/'models19.json').read_text())['progressive'];g=json.loads((ROOT/'gates20.json').read_text());r=run(8,[Event('replace',3,F(1)),Event('intersect',1,F(1))],'recall',net,g,[],None,1);self.assertEqual((r['completed'],r['audits'],r['max_tv']),(2,2,0))
if __name__=='__main__':unittest.main()
