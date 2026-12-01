"""Replay STATE-23 and test fresh correlated-mask streams with exact audits."""
import json,random,time,argparse
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from resource17 import Diagram,Event,push,tv,ResourceLimit,STEP_TICKS,STEP_MIX_ATTEMPTS
from benchmark23 import ROOTS as OLD, fixture as old_fixture
from skip23 import Controller
from group24 import Grouped
ROOT=Path(__file__).resolve().parent
POLICIES=('fixed_high','lazy','union','selective')
ROOTS=list(OLD)+[(n,196000+i,f,2400,36) for i,(n,f) in enumerate(( (24,'triple'),(48,'triple'),(64,'triple'),(24,'overlap'),(48,'overlap'),(64,'overlap'),(24,'conflict'),(48,'conflict'),(64,'conflict')))]


def fixture(i):
    n,seed,family,budget,length=ROOTS[i]
    if i<len(OLD):return old_fixture(n,seed,family,length)
    rng=random.Random(seed);a=Diagram(n);bits=list(range(n-1));rng.shuffle(bits);var=bits[:12];p={a.full:F(1)}
    for j,k in enumerate(var):
        r=F(255,256) if j<3 else F(rng.choice((1,2,3)),4)
        e=Event('intersect',a.full^(1<<k),r);a.step(e);p=push(p,e,a.full)
    assert a.explicit(4096)==p and a.bound==0
    a.turn=0
    if family=='triple':masks=[a.full^(1<<k) for k in var[:3]]
    elif family=='overlap':masks=[a.full^((1<<var[j])|(1<<var[(j+1)%3])) for j in range(3)]
    else:
        # Two incompatible masks (no common hit); each alone is permitted.
        masks=[1<<var[0],a.full^(1<<var[0])]
    es=[Event('intersect',masks[j%len(masks)],F(1,2)) for j in range(length)]
    return a,p,es


def run(i,policy):
    n,seed,family,budget,length=ROOTS[i];a,p,es=fixture(i)
    c=Grouped(a,mode=policy) if policy in ('union','selective') else Controller(a,policy)
    ticks=mix=audits=missing=0;max_tv=max_bound=F(0);seconds=0.;counts=Counter();trace=[];live=True;cached=None;old_key=None
    for j,e in enumerate(es):
        t=time.perf_counter();b,l,rows,d=c.step(e,budget-ticks);seconds+=time.perf_counter()-t
        ticks+=l.used;mix+=l.mixture_attempts
        assert ticks<=budget and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS and c.reads<=c.read_cap
        trace.append(dict(turn=j+1,committed=b is not None,ticks=l.used,**d));counts[d['kind']]+=1;counts['joint_checks']+=bool(d.get('joint'))
        if b is None:break
        assert b.turn==j+1 and b.bound<=b.budget;max_bound=max(max_bound,b.bound)
        if live:
            q=push(p,e,b.full)
            if len(q)>4096:live=False
            else:p=q
        if live:
            key=(b.m,b.root) if isinstance(b,Diagram) else b.parts
            if key!=old_key:
                try:cached=b.explicit(4096)
                except ResourceLimit:cached=None
                old_key=key
            if cached is not None:
                err=tv(p,cached);assert err<=b.bound,(i,policy,j,err,b.bound);max_tv=max(max_tv,err);audits+=1
            else:missing+=1
        else:missing+=1
    return dict(root=i,width=n,seed=seed,family=family,policy=policy,total=length,completed=c.state.turn,ticks=ticks,reads=c.reads,mixture_attempts=mix,audits=audits,missing=missing,max_tv=float(max_tv),max_bound=float(max_bound),seconds=seconds,counts=dict(counts),trace=trace)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('i',type=int);p.add_argument('policy',choices=POLICIES);a=p.parse_args();r=run(a.i,a.policy);(ROOT/f'eval24_{a.i}_{a.policy}.json').write_text(json.dumps(r,separators=(',',':')));print(a.i,a.policy,r['completed'],r['ticks'],r['reads'],r['counts'],flush=True)
