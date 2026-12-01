"""STATE-23: certified local skipping and repeated-kernel coalescing.
Use only exact rational change mass; never a learned estimate. Single owner
of the state/optional pending run. Underlying representations are read-only
across steps, as in STATE-17 proposal transactions.
"""
from copy import copy
from dataclasses import dataclass
from fractions import Fraction as F
from probe22 import Reads, probabilities, EPISODE_READ_CAP
from resource17 import decision, Ledger, STEP_TICKS, Event, ResourceLimit

POLICIES=('fixed_high','identity','greedy','reserve','lazy','lazy_reserve')

def canonical(e,full):
    return ('replace',full if e.op=='reset' else e.mask) if e.op in ('replace','reset') else ('intersect',e.mask)


def contraction(key,r):
    return 1-r if key[0]=='replace' else F(1)


def charge(bound,key,r,change):
    return min(F(1),contraction(key,r)*bound+r*change)


@dataclass(frozen=True)
class Pending:
    key: tuple
    rate: F
    anchor_bound: F
    change: F
    count: int


class Controller:
    """A skip commits a certified approximant, not a delayed unreported turn.
    Pending is private provenance for consecutive skipped identical kernels.
    Dropping it loses an opportunity to tighten the bound, never correctness.
    A fused materialization replays the whole pending run plus the new event
    in one kernel. It advances the public turn only once.
    """
    def __init__(self,state,policy,read_cap=EPISODE_READ_CAP):
        if policy not in POLICIES or type(read_cap) is not int or read_cap<0:raise ValueError('configuration')
        self.state=state;self.policy=policy;self.read_cap=read_cap;self.reads=0;self._pending=None

    def step(self,e,remaining):
        a=self.state;e.validate(a.full)
        r=e.rate;key=canonical(e,a.full);pending=self._pending
        lazy=self.policy.startswith('lazy');probe=self.policy!='fixed_high';reserve=self.policy in ('reserve','lazy_reserve')
        ledger=Reads(self.read_cap-self.reads);change=None;combined=r;base=a.bound;count=1;cached=False
        # Reuse a proof only for the same unchanged representation and map,
        # tracked internally from the immediately preceding skip. Bound exact
        # rational growth by materializing/discarding provenance at 4096 bits.
        if lazy and pending and pending.key==key:
            effective=1-(1-pending.rate)*(1-r)
            if effective.denominator.bit_length()<=4096:
                combined=effective;base=pending.anchor_bound;change=pending.change;count=pending.count+1;cached=True
        if probe and change is None and r:
            try:_,change=probabilities(a,e,ledger)
            except ResourceLimit:pass
        if probe and not r and not cached:change=F(0)
        self.reads+=ledger.used
        detail={'reads':ledger.used,'cache_hit':cached,'change':str(change) if change is not None else None,
                'effective_rate':str(combined),'candidate_bound':None,'kind':'execute','fused_count':1}
        if probe and change is not None:
            local=combined*change;new_bound=charge(base,key,combined,change);detail['candidate_bound']=str(new_bound)
            # A true identity may use the full bound even in reserve mode.
            limit=a.budget/2 if reserve and local else a.budget
            permitted=(not local if self.policy=='identity' else True) and new_bound<=limit
            if permitted:
                b=copy(a);b.turn=a.turn+1;b.bound=new_bound
                self.state=b
                self._pending=Pending(key,combined,base,change,count) if lazy and local else None
                detail.update(kind='identity' if not local else 'skip',fused_count=count)
                return b,Ledger(0),[],detail
        # A same-kernel run can be materialized in one exact transition from
        # its original approximation anchor. Use the pre-run certificate.
        # Otherwise apply the current event with the current certified bound.
        source=a;event=e
        if cached:
            source=copy(a);source.bound=base;event=Event(key[0],key[1],combined)
            detail.update(kind='fused_execute',fused_count=count)
        b,l,rows=decision(source,event,'fixed_high',remaining)
        if b is not None:
            assert b.turn==a.turn+1 and b.bound<=b.budget
            self.state=b;self._pending=None
        # Failure leaves state and pending provenance intact. Read costs remain.
        return b,l,rows,detail
