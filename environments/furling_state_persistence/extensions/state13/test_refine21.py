import json,unittest
from fractions import Fraction as F
from pathlib import Path
from refine21 import *
from collect21 import fixture,label
from resource17 import Event,make,STEP_TICKS
from eval21 import learned_decision,run
ROOT=Path(__file__).resolve().parent

class TestRefinement(unittest.TestCase):
    def test_residual_is_identity_when_delta_zero(self):
        model={'inp.weight':[[0.]*29],'inp.bias':[0.],'out.weight':[[0.]]*6,'out.bias':[0.]*6}
        q=[-.2,0,.2,.4,.6,.8]
        self.assertEqual(correct(model,[0.]*23,q,'residual'),q)
        self.assertEqual(correct(model,[0.]*23,q,'direct'),[0.]*6)
    def test_budget_feature(self):
        a=[0.]*15;b=a.copy();a[9]=100/1500000;b[9]=10000/1500000
        self.assertEqual(len(inputs(a,4,[0,2])),23)
        self.assertLess(inputs(a,4,[0,2])[-1],inputs(b,4,[0,2])[-1])
    def test_fixture_determinism_and_reference(self):
        a,p,prefix,e,fs,budget,family=fixture(182000,12)
        b,q,other,e2,gs,budget2,family2=fixture(182000,12)
        self.assertEqual((p,prefix,e,fs,budget,family),(q,other,e2,gs,budget2,family2));self.assertEqual(a.explicit(),p)
    def test_counterfactual_labels(self):
        r=label(182000,12)
        self.assertEqual(len(r['actions']),6)
        for a in r['actions']:
            self.assertEqual(len(a['paths']),3)
            self.assertEqual(a['q'],[sum(x['q'][h] for x in a['paths'])/3 for h in range(4)])
            self.assertTrue(all(len(x['steps'])==4 for x in a['paths']))
    def test_portable_correction(self):
        import torch
        from train21 import Net
        torch.manual_seed(4);m=Net();x=[.1]*23;q=[.2]*6
        model={k:v.detach().tolist() for k,v in m.state_dict().items()}
        z=m(torch.tensor([x]),torch.tensor([q]))[0].detach()
        self.assertTrue(torch.allclose(torch.tensor(correct(model,x,q,'residual')),z+torch.tensor(q),atol=1e-6))
    def test_mixture_shortcut(self):
        a=make(8);b,l,r,d=learned_decision(a,Event('replace',3,F(1)),0,8,'residual_4',{}, {},0)
        self.assertEqual((a.turn,b.turn,l.used,d),(0,1,0,0));self.assertEqual(b.explicit(),{3:F(1)})
    def test_shield_and_pass_cap(self):
        a=make(8);b,l,rows,d=learned_decision(a,Event('intersect',254,F(1,2)),10000,8,'residual_4',{}, {},1)
        self.assertIsNotNone(b);self.assertLessEqual(d,1);self.assertLessEqual(b.bound,b.budget);self.assertLessEqual(l.used,STEP_TICKS)
    def test_runtime_smoke(self):
        es=[Event('intersect',254,F(1,2)),Event('replace',3,F(1)),Event('reset',1,F(1))]
        r=run(8,es,'residual_2',50000,{}, {},[]);self.assertEqual((r['completed'],r['audits'],r['max_tv']),(3,3,0))

if __name__=='__main__':unittest.main()
