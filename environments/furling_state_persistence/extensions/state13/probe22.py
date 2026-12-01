"""STATE-22: bounded read-only acquisition from the represented law."""
from collections import Counter
from copy import copy
from fractions import Fraction as F
from math import log1p, log2
from resource17 import Diagram, Mixture, ResourceLimit

PROBE_CAP=8192
EPISODE_READ_CAP=100000

class Reads:
    def __init__(self,limit=PROBE_CAP):
        self.limit=max(0,min(PROBE_CAP,limit));self.used=0
    def take(self):
        if self.used>=self.limit:raise ResourceLimit('diagnostic read cap')
        self.used+=1


def structural(a,e,r):
    """Eight summaries; count each inspected node or factor atom once."""
    n=a.width; excluded=a.full^e.mask
    if isinstance(a,Diagram):
        levels=Counter();affected=Counter();seen=set();stack=[a.root];branch=diverge=bits=0
        while stack:
            v=stack.pop()
            if v<2 or v in seen:continue
            r.take();seen.add(v);l,p,lo,hi=a.m.nodes[v];levels[l]+=1
            if excluded&(1<<a.m.order[l]):affected[l]+=1
            branch+=0<p<1;diverge+=bool(lo and hi and lo!=hi)
            bits=max(bits,p.denominator.bit_length());stack.extend((lo,hi))
        pos=sorted(i for i,k in enumerate(a.m.order) if excluded&(1<<k));span=(pos[-1]-pos[0]+1) if pos else 0
        return [log1p(max(levels.values(),default=0)),sum(affected.values())/len(seen),branch/len(seen),diverge/len(seen),log1p(max(affected.values(),default=0)),span/n,log1p(max(0,span-len(pos))),log1p(bits)]
    cells=affected=branch=diverge=largest=bits=0;pressure=0.;max_aff=0
    for _,b in a.parts:
        z=0.
        for f in b.factors:
            k=len(f.p);largest=max(largest,k);touched=False
            for s,p in f.p.items():
                r.take();cells+=1;branch+=k>1;diverge+=k>1 and f.mask.bit_count()>1
                bits=max(bits,p.denominator.bit_length());touched|=bool(s&excluded)
            if touched:affected+=k;max_aff=max(max_aff,k);z+=log2(k)
        pressure=max(pressure,z)
    return [log1p(largest),affected/max(1,cells),branch/max(1,cells),diverge/max(1,cells),log1p(max_aff),excluded.bit_count()/n,log1p(pressure),log1p(bits)]


def probabilities(a,e,r):
    """Exact mass of miss, subset, point, plus E[number outside]."""
    mask=a.full if e.op=='reset' else e.mask;n=a.width
    if isinstance(a,Diagram):
        memo={0:(F(0),)*4,1:(F(1),F(1),F(1),F(0))}
        def visit(v):
            if v in memo:return memo[v]
            r.take();l,p,lo,hi=a.m.nodes[v];x=visit(lo);y=visit(hi);inside=bool(mask&(1<<a.m.order[l]));z=1-p
            ans=((z*x[0] if inside else z*x[0]+p*y[0]),(z*x[1]+p*y[1] if inside else z*x[1]),p*y[2] if inside else z*x[2],z*x[3]+p*y[3]+(p if not inside else 0))
            memo[v]=ans;return ans
        miss,sub,point,outside=visit(a.root)
    else:
        miss=sub=point=outside=F(0)
        for w,b in a.parts:
            bm=bs=bp=F(1);bo=F(0)
            for f in b.factors:
                fm=fs=fp=fo=F(0)
                for s,p in f.p.items():
                    r.take();fm+=p*(not bool(s&mask));fs+=p*(not bool(s&~mask));fp+=p*(s==(mask&f.mask));fo+=p*(s&~mask).bit_count()
                bm*=fm;bs*=fs;bp*=fp;bo+=fo
            miss+=w*bm;sub+=w*bs;point+=w*bp;outside+=w*bo
    assert 0<=miss<=1 and 0<=sub<=1 and 0<=point<=1 and miss+sub<=1
    change=1-miss-sub if e.op=='intersect' else 1-point
    return [float(miss),float(sub),float(point),float(outside/n),float(change),float(change*e.rate)],change


def acquire(a,e,r,stage):
    """Availability flag is explicit; partial probes never return a claim."""
    try:
        if stage==1:return [1.]+structural(a,e,r),None
        values,change=probabilities(a,e,r);return [1.]+values,change
    except ResourceLimit:return [0.]*(9 if stage==1 else 7),None


def payload(x,diag,stage):
    return x+diag[0]+(diag[1] if stage==2 else [0.]*7)+[float(stage==2)]


def certified_identity(a,e,r):
    """Compute exact evidence and commit only a fresh identity proof."""
    e.validate(a.full)
    d,change=acquire(a,e,r,2)
    if not isinstance(change,F) or change!=0:return None,d,change
    b=copy(a);b.turn=a.turn+1
    b.bound=a.bound*(1-e.rate) if e.op in ('replace','reset') else a.bound
    assert b.bound<=a.budget
    return b,d,change
