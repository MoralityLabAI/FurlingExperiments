"""STATE-12: integer-certified sparse support propagation; stdlib only."""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction

D = 1 << 40       # mass and certificate denominator
Q = 1024          # acceptance denominator


def ceildiv(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class Event:
    op: str
    mask: int
    rate: int

    def validate(self, full):
        if self.op not in ('replace','intersect','reset') or type(self.mask) is not int or not 1 <= self.mask <= full or type(self.rate) is not int or not 0 <= self.rate <= Q:
            raise ValueError('invalid event')


def candidate(s, e, full):
    if e.op == 'replace': return e.mask
    if e.op == 'reset': return full
    return (s & e.mask) or s


class CapacityError(RuntimeError):
    pass


class SparseMemory:
    def __init__(self, width, budget_units=D, cap=None, prune=True, contraction=True):
        if type(width) is not int or width < 1 or type(budget_units) is not int or not 0 <= budget_units <= D or (cap is not None and (type(cap) is not int or cap < 1)):
            raise ValueError('invalid configuration')
        self.full = (1 << width) - 1
        self.mass = {self.full: D}; self.bound = 0
        self.budget = budget_units; self.cap = cap; self.prune = prune; self.contraction = contraction
        self.turn = 0; self.peak = 1; self.peak_pre = 1; self.discarded_units = 0

    def step(self, e):
        e.validate(self.full)
        # Exact integer numerators, denominator D*Q. No floating-point math.
        raw = defaultdict(int)
        for s, m in self.mass.items():
            if e.rate < Q: raw[s] += m * (Q-e.rate)
            if e.rate: raw[candidate(s,e,self.full)] += m * e.rate
        assert sum(raw.values()) == D*Q
        prev = ceildiv(self.bound*(Q-e.rate),Q) if self.contraction and e.op in ('replace','reset') else self.bound
        room = self.budget-prev
        if room < 0: raise CapacityError('inherited bound exceeds budget')
        order = sorted(raw.items(), key=lambda kv:(-kv[1],kv[0]))
        retained = 0; count = 0
        if self.prune:
            # Reserve count integer units for largest-remainder rounding (a
            # conservative bound). Find smallest count meeting this bound.
            for count, (_,weight) in enumerate(order,1):
                retained += weight
                tail = ceildiv(D*Q-retained,Q)
                if tail + count <= room:
                    break
            else:
                # A full exact rounding audit may pass even when conservative
                # reserve does not. Try full support (subject to cap).
                count=len(order); retained=D*Q
        else:
            count=len(order); retained=D*Q
        if self.cap is not None and count > self.cap:
            raise CapacityError(f'certified selection needs {count} supports, cap {self.cap}; turn {self.turn+1}')
        keep=order[:count]
        # Round normalized retained probabilities to units of 1/D.
        entries=[(s,*divmod(w*D,retained),w) for s,w in keep]
        missing=D-sum(m for _,m,_,_ in entries)
        assert 0 <= missing < count
        bonus={s for s,_,_,_ in sorted(entries,key=lambda row:(-row[2],row[0]))[:missing]}
        nxt={s:m+(s in bonus) for s,m,_,_ in entries}
        rounding=ceildiv(sum(abs(nxt[s]*retained-w*D) for s,_,_,w in entries),2*retained)
        tail=ceildiv(D*Q-retained,Q)
        new_bound=min(D,prev+tail+rounding)
        if new_bound>self.budget:
            raise CapacityError(f'rounding/selection cannot meet budget at turn {self.turn+1}')
        # Transactional: no state mutation until every certificate gate passes.
        self.mass={s:m for s,m in nxt.items() if m}; self.bound=new_bound
        self.turn+=1; self.peak=max(self.peak,len(self.mass)); self.peak_pre=max(self.peak_pre,len(raw)); self.discarded_units+=tail
        assert sum(self.mass.values())==D
        return {'supports':len(self.mass),'bound_units':self.bound,'tail_units':tail,'rounding_units':rounding,'pre_supports':len(raw)}


def tv(a,b):
    return sum(abs(a.get(s,0)-b.get(s,0)) for s in a.keys()|b.keys())/(2*D)


def exact_step(p,e,full):
    out=defaultdict(Fraction); r=Fraction(e.rate,Q)
    for s,v in p.items():
        out[s]+=v*(1-r); out[candidate(s,e,full)]+=v*r
    return {s:v for s,v in out.items() if v}


def exact_tv(p, q):
    return sum(abs(p.get(s,0)-Fraction(q.get(s,0),D)) for s in p.keys()|q.keys())/2


def uniform_branching_lower_bound(width,cap):
    # Hold one anchor bit and independently retain/remove each other bit.
    return max(Fraction(0),1-Fraction(cap,1<<(width-1)))
