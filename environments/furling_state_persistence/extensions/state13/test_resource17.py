import unittest
from fractions import Fraction as F
from resource17 import *
from hybrid import role_report

class Tests(unittest.TestCase):
    def test_global_counter_includes_failure_and_restores(self):
        l=Ledger(7);original=Manager.tick
        with self.assertRaises(ResourceLimit):
            with metered(l,7):
                m=Manager(range(8));m.point(255)
        self.assertEqual(l.used,7);self.assertIs(Manager.tick,original)
    def test_attempt_limit_is_shared_across_managers(self):
        l=Ledger(100)
        with self.assertRaises(ResourceLimit):
            with metered(l,12):
                Manager(range(8)).point(255);Manager(range(8)).point(255)
        self.assertEqual(l.used,12)
    def test_failed_proposal_debits_without_mutation(self):
        a=make(8);old=(a.parts,a.turn,a.bound,dict(a.routes));l=Ledger(1)
        b,r=propose(a,Event('intersect',254,F(1,2)),'L/direct',l)
        self.assertIsNone(b);self.assertEqual(r['ticks'],1);self.assertEqual(old,(a.parts,a.turn,a.bound,a.routes))
    def test_exact_all_routes(self):
        a=make(8);p={255:F(1)};e=Event('intersect',252,F(1,2))
        for action in ACTIONS:
            b,r=propose(a,e,action,Ledger(STEP_TICKS));self.assertTrue(r['ok']);self.assertEqual(b.explicit(),push(p,e,255));self.assertEqual(b.report(),role_report(push(p,e,255),8));self.assertEqual(a.turn,0)
    def test_no_budget_still_allows_mixture(self):
        a=make(8);b,l,rows=decision(a,Event('replace',3,F(1)),'escalate',0)
        self.assertEqual(b.explicit(),{3:F(1)});self.assertEqual(l.used,0)
    def test_shared_step_budget_and_failed_receipt(self):
        a=Mixture(8,F(0),components=1,cells=16)
        for i in range(7): a.step(Event('intersect',a.full^(1<<i),F(1,2)))
        e=Event('replace',1,F(1,2));b,l,rows=decision(a,e,'escalate',1)
        self.assertIsNone(b);self.assertEqual(l.used,1);self.assertEqual(a.turn,7);self.assertEqual(sum(r['ticks'] for r in rows),l.used)
    def test_teacher_no_state_mutation(self):
        a=make(8);old=(a.parts,a.turn,a.bound,dict(a.routes));cost,rows=teacher(a,Event('replace',1,F(1,2)),1000)
        self.assertEqual(len(cost),len(ACTIONS));self.assertEqual(old,(a.parts,a.turn,a.bound,a.routes));self.assertTrue(any(r['ok'] for r in rows))
    def test_episode_audit(self):
        es=[Event('intersect',254,F(1,2)),Event('replace',4,F(1,2)),Event('reset',1,F(1))]
        r=run(8,es,'escalate',episode_ticks=1000);self.assertEqual(r['completed'],3);self.assertEqual(r['audits'],3);self.assertEqual(r['max_tv'],0);self.assertLessEqual(r['ticks'],1000)

if __name__=='__main__':unittest.main()
