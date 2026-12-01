"""STATE-25: scored selective materialization, with optional early flush.

Certificate checks and counters are shared with STATE-24. Prediction ranks
candidate actions; only the exact gate commits them. No lookahead at runtime.
"""
from copy import copy
from fractions import Fraction as F
from math import log1p
from group24 import (Grouped, Pending, certify, joint_movement, query, execute,
                     MAX_MAPS, MAX_BITS, Reads, EPISODE_READ_CAP, charge, canonical,
                     probabilities)
from resource17 import Diagram, Ledger, Event, ResourceLimit, STEP_TICKS


def action_features(a,e,base,rates,changes,m,remaining,move):
    n=a.width; scale=a.budget or F(1)
    cells=a.nodes() if isinstance(a,Diagram) else a.cells()
    excluded=a.full^m if m else 0
    order=a.m.order if isinstance(a,Diagram) else tuple(range(n))
    pos=[i for i,b in enumerate(order) if excluded&(1<<b)]
    span=(pos[-1]-pos[0]+1) if pos else 0
    rate=rates[m] if m else F(0); change=changes[m] if m else F(0)
    overlap=sum((excluded&(a.full^k)).bit_count() for k in rates if k!=m)
    return [float(isinstance(a,Diagram)),n/32,log1p(cells),log1p(max(0,remaining)),
            len(rates),float(base/scale),float(move/scale),float(a.bound/scale),
            float(m==0),float(m==e.mask),excluded.bit_count()/n,span/n,overlap/n,
            float(rate),float(change/scale),float(rate*change/scale)]


def relative_features(x,g):
    return x+g+[a-b for a,b in zip(x,g)]

def predict(tree,x):
    j=0
    while tree['left'][j]!=-1:
        j=tree['left'][j] if x[tree['feature'][j]]<=tree['threshold'][j] else tree['right'][j]
    return tree['value'][j]


class Selector(Grouped):
    def __init__(self,a,policy='greedy',model=None,read_cap=EPISODE_READ_CAP,hook=None):
        super().__init__(a,read_cap=read_cap); self.policy=policy;self.model=model;self.hook=hook
        if policy not in ('greedy','small','learned','guarded','teacher'):raise ValueError('policy')

    def step(self,e,remaining):
        a=self.state;e.validate(a.full);rd=Reads(self.read_cap-self.reads)
        ledger=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[];info={'kind':'execute','group_size':0,'joint':False,'decision':False,'chosen':None,'legal':[]}
        cache={}
        def finish(b,pending,kind):
            self.reads+=rd.used;info.update(kind=kind,reads=rd.used,group_size=len(pending.rates) if pending else 0)
            if b is not None:
                assert b.turn==a.turn+1 and b.bound<=a.budget
                self.state=b;self.pending=pending
            return b,ledger,rows,info
        def same(bound,pending,kind):
            b=copy(a);b.turn+=1;b.bound=bound;return finish(b,pending,kind)
        if not e.rate:return same(a.bound,self.pending,'identity')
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
                    legal=base+move<=a.budget
                    # Opportunity: at least two masks and a pending group, or a
                    # forced single-map materialization as in the original.
                    # Early flush is offered only above half the error budget.
                    opportunity=self.pending is not None and (not legal or (len(rates)>1 and base+move>=a.budget/2))
                    masks=list(rates) if opportunity else []
                    actions=([0] if legal else [])+masks
                    def greedy_order():
                        return ([0] if legal else [])+sorted(masks,key=lambda m:(rates[m]*changes[m],m),reverse=True)
                    def proposal(m,lg,read):
                        """Private tentative state. No change to source or provenance."""
                        if m==0:
                            if not legal:return None,None,[]
                            b=copy(a);b.turn+=1;b.bound=base+move
                            p=Pending(base,tuple(sorted(rates.items())),tuple(cache.items())) if move else None
                            return b,p,[]
                        src=copy(a);src.bound=F(0);src.budget=a.budget-base
                        b,rs=execute(src,Event('intersect',m,rates[m]),lg)
                        if b is None:return None,None,rs
                        anchor=base+b.bound;b.budget=a.budget;rest=dict(rates);del rest[m];nc={}
                        try:
                            tail,_=certify(b,rest,read,nc)
                            if anchor+tail>a.budget and len(rest)>1:tail=joint_movement(b,rest,read,nc)
                        except ResourceLimit:return None,None,rs
                        if anchor+tail>a.budget:return None,None,rs
                        b.bound=anchor+tail
                        return b,Pending(anchor,tuple(sorted(rest.items())),tuple(nc.items())) if tail else None,rs
                    if opportunity:
                        info['decision']=True;info['legal']=actions
                        xs={m:action_features(a,e,base,rates,changes,m,remaining-ledger.used,move) for m in actions}
                        order=greedy_order()
                        if self.policy=='small' and not legal:
                            order=sorted(masks,key=lambda m:((a.full^m).bit_count(),-rates[m]*changes[m],m))
                        if self.policy=='learned':order=sorted(actions,key=lambda m:(-predict(self.model,xs[m]),order.index(m)))
                        if self.policy=='guarded':
                            g=order[0]; alternatives=order[1:]
                            if alternatives:
                                scored=[(predict(self.model['tree'],relative_features(xs[m],xs[g])),m) for m in alternatives]
                                val,m=max(scored,key=lambda z:(z[0],-order.index(z[1])))
                                if val>self.model['threshold']:order=[m]+[k for k in order if k!=m]
                        if self.hook is not None:
                            preferred=self.hook(self,e,actions,xs,proposal,ledger,rd,order)
                            if self.policy=='teacher':order=preferred
                        # All controllers try exactly one candidate, then use
                        # identical ordinary fallback. Offline teacher tries
                        # alternatives on private ledgers; deployment does not.
                        if order:
                            m=order[0];info['chosen']=m
                            b,p,rs=proposal(m,ledger,rd);rows.extend(rs)
                            if b is not None:return finish(b,p,'group_skip' if not m and move else 'identity' if not m else 'selective_flush')
                    elif legal:
                        b,p,_=proposal(0,ledger,rd);return finish(b,p,'group_skip' if move else 'identity')
                except ResourceLimit:pass
        try:
            if e.op=='intersect':miss,sub=query(a,e.mask,rd,cache);change=1-miss-sub
            else:_,change=probabilities(a,e,rd)
            bound=charge(a.bound,canonical(e,a.full),e.rate,change)
            if bound<=a.budget:return same(bound,None,'identity' if not change else 'local_skip')
        except ResourceLimit:pass
        b,rs=execute(a,e,ledger);rows.extend(rs)
        return finish(b,None,'execute' if b is not None else 'stop')
