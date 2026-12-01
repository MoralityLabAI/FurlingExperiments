"""Exact identity certificate at small DD budgets; paired no-op/change events."""
import json,random,time
from pathlib import Path
from fractions import Fraction as F
from resource17 import Diagram,Event,ACTIONS,Ledger,propose,features,push,tv
from probe22 import Reads,certified_identity
ROOT=Path(__file__).resolve().parent


def fixture(n,seed):
    rng=random.Random(seed);a=Diagram(n,F(1,100));bits=list(range(n-1));rng.shuffle(bits);dead=bits[:2];var=bits[2:14];ref={a.full:F(1)}
    es=[Event('intersect',a.full^sum(1<<i for i in dead),F(1))]+[Event('intersect',a.full^(1<<i),F(rng.choice((1,2,3)),4)) for i in var]
    for e in es:a.step(e);ref=push(ref,e,a.full)
    assert a.supports()==4096 and a.explicit(4096)==ref
    return a,ref,[Event('intersect',a.full^sum(1<<i for i in b),F(1,2)) for b in (dead,var[:2])]


def main():
    rows=[]
    for n in (24,48,64):
        for seed in range(193000,193004):
            a,ref,events=fixture(n,seed)
            for budget in (0,32,128):
                assert features(a,events[0],budget)==features(a,events[1],budget)
                for arm,e in enumerate(events):
                    t=time.perf_counter();r=Reads();b,d,change=certified_identity(a,e,r);sec=time.perf_counter()-t
                    oracle=push(ref,e,a.full);assert d[0] and bool(change)==bool(arm)
                    if b is not None:assert b.explicit(4096)==oracle and b.bound==0 and b.turn==a.turn+1
                    trials=[]
                    for action in ACTIONS:
                        l=Ledger(budget);v,z=propose(a,e,action,l);trials.append(z)
                        if v is not None:assert tv(oracle,v.explicit(8192))<=v.bound
                    rows.append(dict(width=n,seed=seed,budget=budget,arm=arm,reads=r.used,seconds=sec,change=str(change),identity=b is not None,action_feasible=any(z['ok'] for z in trials),min_success_ticks=min((z['ticks'] for z in trials if z['ok']),default=None),trials=trials))
            print(n,seed,'done',flush=True)
    (ROOT/'identity22.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
