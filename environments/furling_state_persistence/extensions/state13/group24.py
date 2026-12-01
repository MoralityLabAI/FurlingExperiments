"""STATE-24: bounded multi-map deferral and selective materialization."""
from copy import copy
from dataclasses import dataclass
from fractions import Fraction as F
from functools import reduce
from probe22 import Reads, probabilities, EPISODE_READ_CAP
from resource17 import Diagram, Mixture, Ledger, Event, ResourceLimit, STEP_TICKS, propose
from skip23 import canonical, charge

MAX_MAPS=4
MAX_BITS=4096


def mass(a,mask,reads):
    """Exact probabilities of miss and subset; one charge per inspected cell."""
    if isinstance(a,Diagram):
        memo={0:(F(0),F(0)),1:(F(1),F(1))}
        def visit(v):
            if v in memo:return memo[v]
            reads.take();level,p,lo,hi=a.m.nodes[v];x,y=visit(lo),visit(hi)
            z=1-p;inside=bool(mask&(1<<a.m.order[level]))
            ans=(z*x[0]+(0 if inside else p*y[0]),z*x[1]+(p*y[1] if inside else 0))
            memo[v]=ans;return ans
        return visit(a.root)
    miss=sub=F(0)
    for w,b in a.parts:
        bm=bs=F(1)
        for f in b.factors:
            fm=fs=F(0)
            for s,p in f.p.items():
                reads.take();fm+=p*(not bool(s&mask));fs+=p*(not bool(s&~mask))
            bm*=fm;bs*=fs
        miss+=w*bm;sub+=w*bs
    return miss,sub


def query(a,m,reads,cache):
    if m==0:return F(1),F(0)
    if m==a.full:return F(0),F(1)
    if m not in cache:
        v=mass(a,m,reads)
        if len(cache)<64:cache[m]=v
        return v
    return cache[m]


def certify(a,rates,reads,cache):
    """Return a movement bound and per-map change masses; require common hit."""
    if not rates:return F(0),{}
    if len(rates)>1:
        common=reduce(int.__and__,rates,a.full)
        if query(a,common,reads,cache)[0]:raise ResourceLimit('common-hit proof failed')
    changes={}
    for m in rates:
        miss,sub=query(a,m,reads,cache);changes[m]=1-miss-sub
    return min(F(1),sum((r*changes[m] for m,r in rates.items()),F(0))),changes


def joint_movement(a,rates,reads,cache):
    """Exact coupling movement probability, conditional on a common-hit proof."""
    if len(rates)==1:
        m,r=next(iter(rates.items()));miss,sub=query(a,m,reads,cache)
        return r*(1-miss-sub)
    if not rates:return F(0)
    if query(a,reduce(int.__and__,rates,a.full),reads,cache)[0]:
        raise ResourceLimit('common-hit proof failed')
    weights={a.full:F(1)}
    for m,r in rates.items():
        nxt={}
        for k,w in weights.items():
            for j,p in ((k,w*(1-r)),(k&m,w*r)):
                if p:nxt[j]=nxt.get(j,F(0))+p
        weights=nxt
    return 1-sum((w*query(a,m,reads,cache)[1] for m,w in weights.items()),F(0))


def execute(a,e,ledger):
    """Fixed-high proposals, sharing one event ledger across all retries."""
    rows=[]
    for action in (('mixture','H/cluster') if isinstance(a,Mixture) else ('H/cluster','mixture')):
        if action!='mixture' and not ledger.remaining():continue
        b,r=propose(a,e,action,ledger);rows.append(r)
        if b is not None:return b,rows
    return None,rows


@dataclass(frozen=True)
class Pending:
    anchor: F
    rates: tuple
    cache: tuple


class Grouped:
    """Own the immutable-by-convention represented law and cached provenance.

    True law is within anchor of represented law followed by pending kernels.
    Published bound also covers all omitted pending work. Failed proposals
    consume the shared ledgers but never replace committed state/provenance.
    """
    def __init__(self,a,read_cap=EPISODE_READ_CAP,mode='selective'):
        if mode not in ('selective','union') or type(read_cap) is not int or read_cap<0:
            raise ValueError('configuration')
        self.state=a;self.pending=None;self.read_cap=read_cap;self.reads=0;self.mode=mode

    def step(self,e,remaining):
        a=self.state;e.validate(a.full);rd=Reads(self.read_cap-self.reads)
        ledger=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[];info={'kind':'execute','group_size':0,'joint':False}
        def finish(b,pending,kind):
            self.reads+=rd.used;info.update(kind=kind,reads=rd.used,group_size=len(pending.rates) if pending else 0)
            if b is not None:
                assert b.turn==a.turn+1 and b.bound<=a.budget
                self.state=b;self.pending=pending
            return b,ledger,rows,info
        def commit_same(bound,pending,kind):
            b=copy(a);b.turn+=1;b.bound=bound;return finish(b,pending,kind)
        if not e.rate:return commit_same(a.bound,self.pending,'identity')
        if e.op=='intersect':
            base=self.pending.anchor if self.pending else a.bound
            rates=dict(self.pending.rates) if self.pending else {}
            cache=dict(self.pending.cache) if self.pending else {}
            rates[e.mask]=1-(1-rates.get(e.mask,F(0)))*(1-e.rate)
            if len(rates)<=MAX_MAPS and all(r.denominator.bit_length()<=MAX_BITS for r in rates.values()):
                try:
                    move,changes=certify(a,rates,rd,cache)
                    if base+move>a.budget and len(rates)>1:
                        move=joint_movement(a,rates,rd,cache);info['joint']=True
                    if base+move<=a.budget:
                        pending=Pending(base,tuple(sorted(rates.items())),tuple(cache.items())) if move else None
                        return commit_same(base+move,pending,'group_skip' if move else 'identity')
                    if self.mode=='selective' and self.pending is not None:
                        # Commit one effective kernel; keep all other kernels deferred.
                        # Nonexpansiveness transfers its approximation error to anchor.
                        m=max(rates,key=lambda k:(rates[k]*changes[k],k))
                        source=copy(a);source.bound=F(0);source.budget=a.budget-base
                        b,rs=execute(source,Event('intersect',m,rates[m]),ledger);rows.extend(rs)
                        if b is not None:
                            anchor=base+b.bound;b.budget=a.budget;rest=dict(rates);del rest[m];new_cache={}
                            tail,_=certify(b,rest,rd,new_cache)
                            if anchor+tail>a.budget and len(rest)>1:
                                tail=joint_movement(b,rest,rd,new_cache);info['joint']=True
                            if anchor+tail<=a.budget:
                                b.bound=anchor+tail
                                pending=Pending(anchor,tuple(sorted(rest.items())),tuple(new_cache.items())) if tail else None
                                return finish(b,pending,'selective_flush')
                except ResourceLimit:
                    pass
        # Drop pending provenance on successful ordinary action only. Its
        # accumulated error is already in a.bound. All attempted work remains charged.
        try:
            if e.op=='intersect':
                miss,sub=query(a,e.mask,rd,cache);change=1-miss-sub
            else:_,change=probabilities(a,e,rd)
            bound=charge(a.bound,canonical(e,a.full),e.rate,change)
            if bound<=a.budget:return commit_same(bound,None,'identity' if not change else 'local_skip')
        except ResourceLimit:
            pass
        b,rs=execute(a,e,ledger);rows.extend(rs)
        return finish(b,None,'execute' if b is not None else 'stop')
